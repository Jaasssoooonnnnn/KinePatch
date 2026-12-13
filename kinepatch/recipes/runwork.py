"""Phase and reach controllers applied to clean predictions of Kimodo SOMA RP."""

import math

import numpy as np
import torch
from kimodo.geometry import axis_angle_to_matrix as exp
from kimodo.geometry import matrix_to_axis_angle as log
from kimodo.skeleton import global_rots_to_local_rots
from scipy.interpolate import CubicSpline
from torch.nn.functional import normalize

from .phase import table

R = math.pi / 180
cache = {}


def rot(axis, angle):
    v = torch.zeros((*angle.shape, 3), device=angle.device)
    v[..., axis] = angle * R
    return exp(v)


def rx(x):
    return rot(0, x)


def ry(x):
    return rot(1, x)


def rz(x):
    return rot(2, x)


def vec(x, y, z):
    return torch.stack(torch.broadcast_tensors(x, y, z), -1)


def normalize3(x):
    return normalize(x, dim=-1)


def basis(x, y):
    x = normalize3(x)
    z = normalize3(torch.cross(x, y, dim=-1))
    return torch.stack([x, torch.cross(z, x, dim=-1), z], -1)


def smooth(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def carry(g, j, Rw, n):
    rel = g[:, :, j, None].mT @ g[:, :, j : j + n]
    g[:, :, j : j + n] = Rw[:, :, None] @ rel


def sprint(d, sk, wide):
    p = d["posed_joints"]
    g = d["global_rot_mats"].clone()
    B, T = p.shape[:2]
    t = torch.arange(T, device=p.device, dtype=p.dtype)[None, :]
    root = d["root_positions"].clone()
    # Use the original dominant knee cycle to set initial phase and travel heading.
    delta = p[:, :, 23, 2] - p[:, :, 27, 2]
    harmonic = (delta * torch.exp(-2j * math.pi * t / 19)).mean(1, keepdim=True)
    start = torch.angle(harmonic) * 15 / (2 * math.pi) + 10
    yaw = torch.atan2(
        root[:, -1:, 0] - root[:, :1, 0], root[:, -1:, 2] - root[:, :1, 2]
    ).clamp(-0.24, 0.24)
    direction = ry(yaw / R)
    phase = t * 1.10 + start
    phi = (phase - 10.4) * 2 * math.pi / 15
    drive = phi.cos()
    z = t * 7.92 / 30
    root[:, :, 0] = root[:, :1, 0] + yaw.sin() * z + 0.011 * phi.sin()
    root[:, :, 2] = root[:, :1, 2] + yaw.cos() * z
    root[:, :, 1] = 0.938 + 0.072 * torch.sin((phase - 0.25) * math.pi / 7.5) ** 2
    lean0 = torch.atan2(
        p[:, :, 4, 2] - p[:, :, 0, 2], p[:, :, 4, 1] - p[:, :, 0, 1]
    ).mean(1, keepdim=True)
    lean = 28 + (lean0 / R * 0.35).clamp(-3, 4) + 1.8 * torch.sin(2 * phi)
    # Opposing pelvic and shoulder yaw; retain the per-sample head details.
    g[:, :, 0] = ry(-5 * drive) @ rx(0.52 * lean)
    g[:, :, 1] = ry(-2 * drive) @ rx(0.8 * lean)
    g[:, :, 2] = ry(3 * drive) @ rx(lean)
    g[:, :, 3] = ry(14 * drive) @ rx(lean + 5) @ rz(-3 * drive)
    g[:, :, 4] = ry(6 * drive) @ rx(lean + 9)
    g[:, :, 5] = ry(3 * drive) @ rx(0.72 * lean)
    carry(g, 6, ry(2 * drive) @ rx(5 + 0.11 * lean), 4)
    q = table()
    curve = CubicSpline(np.arange(16), np.vstack([q, q[:1]]), bc_type="periodic")
    for sign, leg, arm in [(1, 22, 10), (-1, 26, 16)]:
        ph = (phase + (0 if sign == 1 else 7.5)) % 15
        a, b, c, _ = torch.as_tensor(
            curve(ph.cpu().numpy()), dtype=g.dtype, device=g.device
        ).unbind(-1)
        g[:, :, leg] = rz(-2.5 * sign + 0 * a) @ rx(-a - 1)
        g[:, :, leg + 1] = rz(-1.3 * sign + 0 * a) @ rx(-b - 4.8)
        g[:, :, leg + 2] = ry(sign * 3 + 0 * a) @ rx(c)
        g[:, :, leg + 3] = rx(0.40 * c)
        swing = -sign * torch.cos(phi - 0.25)
        g[:, :, arm] = ry(14 * drive) @ rx(lean + 3) @ rz(-sign * (5 - 4 * swing))
        upper = (-22 + 70 * swing) if wide else (-7 + 53 * swing)
        fore = upper + (82 - 2 * swing if wide else 87 - 6 * swing)
        g[:, :, arm + 1] = (
            rz(sign * 9 + 0 * phi) @ rx(-upper) @ rz(-sign * 90 + 0 * phi)
        )
        g[:, :, arm + 2] = (
            ry(-sign * (9 + 6 * swing)) @ rx(-fore) @ rz(-sign * 90 + 0 * phi)
        )
        carry(
            g,
            arm + 3,
            ry(-sign * (10 + 5 * swing)) @ rx(-fore + 4) @ rz(-sign * 90 + 0 * phi),
            3,
        )
    g = direction[:, :, None] @ g
    return g, root


def arm_ik(g, shoulder, wrist, side, arm, hand_dir):
    # Solve shoulder/elbow triangle with a down-and-out pole.
    d = wrist - shoulder
    a, b = 0.287, 0.271
    dist = d.norm(dim=-1, keepdim=True).clamp(0.12, a + b - 0.003)
    ray = normalize3(d)
    pole = torch.tensor([side * 0.54, -1.0, -0.46], device=d.device).expand_as(d)
    tangent = normalize3(pole - (ray * pole).sum(-1, keepdim=True) * ray)
    along = (a * a - b * b + dist * dist) / (2 * dist)
    upper = ray * along + tangent * (a * a - along * along).clamp_min(0.0001).sqrt()
    lower = ray * dist - upper
    outward = torch.tensor([side, 0.0, 0.0], device=d.device).expand_as(d)
    g[:, :, arm + 1] = basis(side * upper, outward)
    g[:, :, arm + 2] = basis(side * lower, outward)
    carry(g, arm + 3, basis(side * hand_dir, outward), 3)


def standing(d, sk, case):
    p = d["posed_joints"]
    g = d["global_rot_mats"].clone()
    B, T = p.shape[:2]
    t = torch.arange(T, device=p.device, dtype=p.dtype)[None, :].expand(B, -1) / 30
    zero = t * 0
    root = d["root_positions"].clone()
    # Stationary feet from this candidate's initial stance.
    anchor = root[:, :1].clone()
    root = anchor + 0.065 * (root - anchor)
    root[:, :, 1] = anchor[:, :, 1] + 0.1 * (root[:, :, 1] - anchor[:, :, 1])
    g[:, :, :1] = g[:, :1, :1].clone()
    g[:, :, 22:] = g[:, :1, 22:].clone()
    smith = case == "smith"
    if smith:
        # Unequal upstroke/downstroke, follow-through and recovery after each contact.
        w = zero
        impact = zero
        for c in (1.065, 2.235, 3.44, 4.815):
            w = w + smooth((t - c + 0.96) / 0.62) * smooth((c - t) / 0.158)
            impact = impact + torch.exp(-(((t - c - 0.015) / 0.065) ** 2))
        active = smooth(t / 0.30) * smooth((5.90 - t) / 0.52)
        lag = sum(
            torch.exp(-(((t - c - 0.076) / 0.102) ** 2))
            for c in (1.065, 2.235, 3.44, 4.815)
        )
        spring = sum(
            torch.exp(-(((t - c - 0.167) / 0.082) ** 2))
            for c in (1.065, 2.235, 3.44, 4.815)
        )
        bend = 7 + active * 9 - 13 * w + 8 * lag + 3 * impact - 2.3 * spring
        turn = 12 * w - 8 * lag - 4 * impact
    else:
        w = sum(
            smooth((t - c + 0.38) / 0.35) * smooth((c + 0.41 - t) / 0.38)
            for c in (1.12, 2.45, 3.78)
        )
        active = smooth((t - 0.05) / 0.60) * smooth((4.89 - t) / 0.66)
        bend = 4 + 2 * w
        turn = zero
    for j, frac in [(1, 0.45), (2, 0.85), (3, 1.2), (4, 1.25), (5, 1.05)]:
        g[:, :, j] = ry(frac * turn) @ rx(frac * bend)
    carry(g, 6, rx((14 + active * 9 + impact * 4 - 5 * w) if smith else (1 + 3 * w)), 4)
    for sign, j in [(1, 10), (-1, 16)]:
        g[:, :, j] = (
            ry(turn - sign * (6 * active if smith else 4 * active + 11 * w))
            @ rx(bend)
            @ rz(-sign * (5 - 4 * w))
        )
    # Shoulder endpoints after the torso edit.
    local = global_rots_to_local_rots(g, sk)
    _, points, _ = sk.fk(local, root)
    for sign, j in [(1, 10), (-1, 16)]:
        shoulder = points[:, :, j + 1]
        rest = shoulder + vec(zero + sign * 0.066, zero - 0.521, zero + 0.120)
        if smith and sign == -1:
            q = anchor + vec(
                -0.155 - 0.047 * w,
                0.129 + 0.424 * w - 0.067 * impact + 0.078 * spring,
                0.405 - 0.069 * w + 0.015 * impact,
            )
            aim = vec(zero + 0.09, 0.72 * w - 0.24 * impact, zero + 1)
        elif smith:
            q = anchor + vec(0.25 + 0.025 * w, 0.06 + 0.02 * w, 0.31 + 0.04 * impact)
            aim = vec(zero - 0.13, zero - 0.36, zero + 1)
        else:
            q = anchor + vec(
                sign * (0.264 - 0.233 * w), 0.25 + 0.028 * w, 0.365 + 0.038 * w
            )
            aim = vec(-sign * (0.10 - 0.10 * w), 0.35 + 0.19 * w, zero + 1)
        wrist = rest + active[..., None] * (q - rest)
        hand_dir = active[..., None] * aim + (1 - active[..., None]) * vec(
            zero, zero - 1, zero + 0.28
        )
        arm_ik(g, shoulder, wrist, sign, j, hand_dir)
    return g, root


def edit(pred, rep, case, mode, k):
    d = rep.inverse(pred, is_normalized=True)
    g = d["global_rot_mats"]
    B, T, J = g.shape[:3]
    assert J == 30 and pred.shape[-1] == 369
    if k == 65:
        ref, xyz = (
            sprint(d, rep.skeleton, mode in ["refine", "track"])
            if case == "sprint"
            else standing(d, rep.skeleton, case)
        )
        cache[case] = (ref, xyz)
    ref, xyz = cache[case]
    if k == 65:
        new, root = ref, xyz
    else:
        gain = {77: 0.52, 87: 0.61, 94: 0.69, 97: 0.85}[k]
        new = exp(log(ref @ g.mT) * gain) @ g
        root = d["root_positions"].lerp(xyz, gain)
    local = global_rots_to_local_rots(new, rep.skeleton)
    x = rep(
        local,
        root,
        to_normalize=True,
        lengths=torch.full((B,), T, device=g.device, dtype=torch.long),
    )
    assert torch.isfinite(x).all()
    return x
