"""Offline joint-space animation layer for SOMA-RP."""

import math

import torch
from kimodo.geometry import axis_angle_to_matrix as exp
from kimodo.geometry import matrix_to_axis_angle as log
from kimodo.skeleton import global_rots_to_local_rots
from torch.nn.functional import normalize

R = math.pi / 180
ref = {}


def rot(axis, a):
    v = torch.zeros((*a.shape, 3), device=a.device)
    v[..., axis] = a * R
    return exp(v)


def X(a):
    return rot(0, a)


def Y(a):
    return rot(1, a)


def Z(a):
    return rot(2, a)


def xyz(a, b, c):
    return torch.stack(torch.broadcast_tensors(a, b, c), -1)


def norm(a):
    return normalize(a, dim=-1)


def basis(a, b):
    x = norm(a)
    z = norm(torch.cross(x, b, dim=-1))
    return torch.stack((x, torch.cross(z, x, dim=-1), z), -1)


def mul(a, v):
    return (a @ v[..., None])[..., 0]


def two(u, v, pole, a, b):
    ray = norm(v - u)
    d = (v - u).norm(dim=-1, keepdim=True).clamp(0.11, a + b - 0.004)
    axis = norm(pole - ray * (ray * pole).sum(-1, keepdim=True))
    s = (a * a - b * b + d * d) / (2 * d)
    first = ray * s + axis * (a * a - s * s).clamp_min(1e-5).sqrt()
    return first, ray * d - first


def carry(g, j, rot, n):
    g[:, :, j : j + n] = rot[:, :, None] @ g[:, :, j, None].mT @ g[:, :, j : j + n]


def arm_ik(g, shoulder, wrist, side, arm, hand_dir):
    # Solve shoulder/elbow triangle with a down-and-out pole.
    d = wrist - shoulder
    a, b = 0.287, 0.271
    dist = d.norm(dim=-1, keepdim=True).clamp(0.12, a + b - 0.003)
    ray = norm(d)
    pole = torch.tensor([side * 0.54, -1.0, -0.46], device=d.device).expand_as(d)
    tangent = norm(pole - (ray * pole).sum(-1, keepdim=True) * ray)
    along = (a * a - b * b + dist * dist) / (2 * dist)
    upper = ray * along + tangent * (a * a - along * along).clamp_min(0.0001).sqrt()
    lower = ray * dist - upper
    outward = torch.tensor([side, 0.0, 0.0], device=d.device).expand_as(d)
    g[:, :, arm + 1] = basis(side * upper, outward)
    g[:, :, arm + 2] = basis(side * lower, outward)
    carry(g, arm + 3, basis(side * hand_dir, outward), 3)


def stage(d, sk):
    p = d["posed_joints"]
    g = d["global_rot_mats"].clone()
    B, T = p.shape[:2]
    t = torch.arange(T, device=p.device, dtype=p.dtype)[None, :].expand(B, -1)
    offset = ((p[:, 0, 0, 1] - 0.94) * 9).clamp(-1.0, 1.0)[:, None]
    variation = (p[:, 0, 18, 0] - p[:, 0, 0, 0]).clamp(-0.4, 0.4)[:, None]
    t = t + (offset * 2 + variation * 4) * torch.sin(t * math.pi / (T - 1))
    z = t * 0

    def ramp(a, b):
        x = ((t - a) / (b - a)).clamp(0, 1)
        return x * x * (3 - 2 * x)

    def bump(a, b):
        x = ramp(a, b)
        return 4 * x * (1 - x)

    def pulse(a, b):
        return torch.exp(-(((t - a) / b) ** 2))

    R1, L1, R2, L2, R3 = (
        ramp(9, 34),
        ramp(42, 60),
        ramp(67, 95),
        ramp(104, 122),
        ramp(130, 160),
    )
    drag = bump(9, 34) + bump(67, 95) + bump(130, 160)
    lift = bump(42, 60) + bump(104, 122)
    pain = pulse(43, 6) + pulse(105, 6) + pulse(164, 6)
    sit = ramp(170, 192)
    slump = ramp(198, 222)
    fall = ramp(177, 191)
    brace = ramp(170, 191)
    recoil = pulse(194, 4)
    stride = 1 + 0.055 * offset
    lz = (0.115 + 0.515 * L1 + 0.515 * L2) * stride
    rz = (-0.32 + 0.365 * R1 + 0.51 * R2 + 0.52 * R3) * stride
    x = 0.072 * drag - 0.057 * lift + 0.04 * pain + 0.074 * sit - 0.038 * slump
    walkz = (
        -0.058
        + 0.16 * ramp(4, 37)
        + 0.26 * ramp(35, 64)
        + 0.26 * ramp(63, 97)
        + 0.265 * ramp(98, 127)
        + 0.235 * ramp(126, 164)
    ) * stride
    height = (
        0.931
        + 0.014 * offset
        + 0.025 * drag
        - 0.047 * lift
        - 0.049 * pain
        - 0.075 * ramp(162, 176)
    )
    height = (
        height * (1 - sit) + 0.177 * sit + 0.034 * recoil - 0.022 * pulse(191, 1.75)
    )
    root = xyz(x, height, walkz - (0.21 * sit + 0.238 * fall) * stride + 0.016 * recoil)
    lean = (
        16
        + 5 * drag
        + 13 * pain
        + 3 * offset
        + 15 * pulse(174, 7)
        - 32 * ramp(176, 191)
        + 43 * slump
        + 7 * recoil
    )
    roll = -6 * drag + 8 * lift + 6 * pain - 11 * sit + 4 * slump
    yaw = -7 * drag + 9 * lift - 8 * brace + 3 * slump
    for i, f in enumerate([0.15, 0.55, 0.81, 1.05, 1.20, 1.18, 1.05]):
        ang = f * lean + (9 if i >= 4 else 0) + (0.6 * variation * 9)
        if i == 0:
            ang = ang - 10 * sit
        g[:, :, i] = Y(yaw * (0.7 if i < 2 else 1.0)) @ X(ang) @ Z(roll * f)
    g[:, :, 6] = (
        Y(yaw * 0.7) @ X(0.76 * lean + 6 + 14 * slump + 6 * pulse(193, 3)) @ Z(roll)
    )
    g[:, :, 7:10] = g[:, :, 6, None]
    for s, j in [(1, 10), (-1, 16)]:
        g[:, :, j] = Y(yaw - s * (7 + 3 * drag)) @ X(lean) @ Z(-s * (6 + 3 * lift))
    _, posed, _ = sk.fk(global_rots_to_local_rots(g, sk), root)
    for side, j in [(1, 22), (-1, 26)]:
        hip = posed[:, :, j]
        if side == 1:
            foot = xyz(
                0.121 + 0.036 * lift + 0.073 * sit,
                0.078 + 0.116 * lift,
                lz + 0.078 * fall,
            )
            tilt = 10 * lift - 12 * sit
        else:
            foot = xyz(
                -0.14 - 0.04 * drag - 0.11 * fall,
                0.08 + 0.03 * drag + 0.007 * sit,
                rz + 0.357 * fall,
            )
            tilt = 11.5 * drag - 41 * sit
        pole = xyz(side * (0.19 + 0.3 * sit), sit, z + 1)
        u, v = two(hip, foot, pole, 0.433, 0.423)
        sideaxis = mul(Y(z + side * (9 + 12 * sit)), xyz(z + 1, z, z))

        def frame(seg):
            up = -norm(seg)
            forward = norm(torch.cross(sideaxis, up, dim=-1))
            return torch.stack((torch.cross(up, forward, dim=-1), up, forward), -1)

        g[:, :, j] = frame(u) @ X(z - 1.1)
        g[:, :, j + 1] = frame(v) @ X(z - 4.8)
        g[:, :, j + 2] = g[:, :, j + 3] = Y(z + side * (9 + 13 * sit)) @ X(tilt)
    for s, j in [(1, 10), (-1, 16)]:
        shoulder = posed[:, :, j + 1]
        if s == 1:
            moving = shoulder + xyz(
                0.14 + 0.105 * lift + 0.06 * pain,
                -0.459 + 0.099 * pain,
                0.11 + 0.17 * drag - 0.16 * lift + 0.13 * variation,
            )
            stop = xyz(0.406 + z, 0.086 + z, 0.501 * stride + z)
            wrist = moving.lerp(stop, brace[..., None])
            aim = xyz(0.12 + 0.57 * sit, -1 + 0.91 * sit, 0.26 + 0.56 * sit)
        else:
            moving = root + xyz(
                -0.157 - 0.044 * lift, 0.042 - 0.073 * pain, 0.235 + 0.04 * drag
            )
            stop = root + xyz(-0.223 + z, 0.139 + z, 0.424 + z)
            wrist = moving.lerp(stop, ramp(174, 201)[..., None]) + xyz(
                -0.15 * pulse(181, 6), 0.224 * pulse(184, 7), 0.039 * pulse(183, 8)
            )
            aim = xyz(-0.065 + z, -1 + 0.73 * sit, 0.45 + 0.65 * sit)
        arm_ik(g, shoulder, wrist, s, j, aim)
    return g, root


ref = {}


def edit(pred, rep, k):
    d = rep.inverse(pred, is_normalized=True)
    g = d["global_rot_mats"]
    if k == 65:
        ref["g"], ref["root"] = stage(d, rep.skeleton)
    gain = {65: 1.0, 77: 0.61, 87: 0.69, 94: 0.77, 97: 0.88}[k]
    new = ref["g"] if k == 65 else exp(log(ref["g"] @ g.mT) * gain) @ g
    root = d["root_positions"].lerp(ref["root"], gain)
    x = rep(
        global_rots_to_local_rots(new, rep.skeleton),
        root,
        to_normalize=True,
        lengths=torch.full((len(g),), g.shape[1], device=g.device, dtype=torch.long),
    )
    assert x.isfinite().all()
    return x
