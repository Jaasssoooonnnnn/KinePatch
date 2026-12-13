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
    root = d["root_positions"].clone()
    ids = torch.arange(B, device=g.device)
    trough = root[:, 32:110, 1].argmin(1) + 32
    t = torch.arange(T, device=p.device, dtype=p.dtype)[None, :] - trough[:, None]
    z = t * 0

    def ramp(a, b):
        x = ((t - a) / (b - a)).clamp(0, 1)
        return x * x * (3 - 2 * x)

    def pulse(c, w):
        return torch.exp(-(((t - c) / w) ** 2))

    def phase(i, v):
        return v[ids, trough + i][:, None]

    # Measure initial facing and existing travel from each real intermediate prediction.
    side = p[:, :, 11] - p[:, :, 17]
    heading = torch.atan2(-side[..., 2], side[..., 0]) / R
    start = heading[:, :5].mean(1, keepdim=True)
    delta = phase(14, root) - root[:, :1]
    direction = torch.atan2(delta[..., 0], delta[..., 2]) / R
    # Redirect the approach gently. Keep the original shoulder roll, limb poses and timing.
    adjust = torch.clamp((start - 33) - direction, -39, 12)
    yaw = adjust * ramp(-47, -22)
    rot = Y(yaw)
    origin = root[:, :1].clone()
    root = origin + mul(rot, root - origin)
    g = rot[:, :, None] @ g
    left = origin + mul(Y(adjust), phase(17, p[:, :, 24]) - origin)
    left = xyz(left[:, :, 0], left[:, :, 1] * 0 + 0.079, left[:, :, 2])
    begin = (phase(17, heading) + adjust).clamp(-72, 32)
    progress = ramp(13, 47)
    theta = begin + (start - 180 - begin) * progress
    world = Y(theta)
    # The pivot stays on one support while the opposite foot steps around.
    lift = ramp(17, 32) * (1 - ramp(33, 46))
    land = ramp(32, 50)
    wide = 0.155 + 0.133 * land
    offset = xyz(wide, z, 0.085 + 0.13 * land)
    center = left - mul(world, offset)
    sy = (
        0.442
        + 0.476 * ramp(14, 33)
        - 0.195 * ramp(32, 49)
        + 0.028 * ramp(50, 59)
        - 0.037 * pulse(49, 3.7)
        + 0.007 * torch.sin(t * 0.19)
    )
    center[:, :, 1] = sy
    w = ramp(11, 24)
    placed = root.lerp(center, w[..., None])
    desired = g.clone()
    tilt = 33 - 19 * ramp(15, 33) + 9 * ramp(35, 50) + 2 * pulse(51, 4)
    lag = (start - 180 - begin) * (ramp(11, 43) - progress)
    for i, f in enumerate([0.3, 0.52, 0.86, 1.0, 1.15, 0.95, 0.45]):
        desired[:, :, i] = (
            Y(theta + lag * min(1.25, 0.25 + i * 0.20)) @ X(f * tilt) @ Z(3 * lift)
        )
    desired[:, :, 7:10] = desired[:, :, 6, None]
    for s, j in [(1, 10), (-1, 16)]:
        desired[:, :, j] = Y(theta + lag - s * 14) @ X(tilt) @ Z(z - s * 3)
    _, pose, _ = sk.fk(global_rots_to_local_rots(desired, sk), center)
    for s, j in [(1, 22), (-1, 26)]:
        hip = pose[:, :, j]
        foot = (
            left + xyz(z, z, z)
            if s == 1
            else center + mul(world, xyz(-wide - 0.059 * lift, z, -0.09 - 0.108 * land))
        )
        foot[:, :, 1] = 0.079 + (0.165 * lift if s == -1 else 0)
        pole = mul(world, xyz(z + s * 0.53, z, z + 1))
        u, v = two(hip, foot, pole, 0.433, 0.423)
        sa = mul(Y(theta + s * 19), xyz(z + 1, z, z))

        def frame(seg):
            up = -norm(seg)
            fw = norm(torch.cross(sa, up, dim=-1))
            return torch.stack((torch.cross(up, fw, dim=-1), up, fw), -1)

        desired[:, :, j] = frame(u) @ X(z - 1.1)
        desired[:, :, j + 1] = frame(v) @ X(z - 4.8)
        desired[:, :, j + 2] = desired[:, :, j + 3] = Y(theta + s * 18) @ X(
            (18 if s == -1 else 2) * lift
        )
    # Solve the arm arcs in the turning frame and retain a little shoulder asymmetry.
    raised = ramp(28, 47)
    for s, j in [(1, 10), (-1, 16)]:
        shoulder = pose[:, :, j + 1]
        local = xyz(
            s * (0.13 + 0.20 * lift - 0.16 * raised),
            -0.13 + 0.265 * raised + 0.021 * s + 0.02 * torch.sin(t * 0.145),
            0.315 + 0.058 * s - 0.117 * lift,
        )
        arm_ik(
            desired,
            mul(world.mT, shoulder - center),
            mul(world.mT, shoulder - center) + local,
            s,
            j,
            xyz(z - 0.2 * s, 0.36 + 0.64 * raised, z + 0.43),
        )
        desired[:, :, j + 1 : j + 6] = world[:, :, None] @ desired[:, :, j + 1 : j + 6]
    a = ramp(12, 23)
    blended = exp(log(desired @ g.mT) * a[:, :, None, None]) @ g
    blended = torch.where((t >= 23)[:, :, None, None, None], desired, blended)
    return blended, placed, t


ref = {}


def edit(pred, rep, k):
    d = rep.inverse(pred, is_normalized=True)
    g = d["global_rot_mats"]
    if k == 65:
        ref["g"], ref["root"], ref["t"] = stage(d, rep.skeleton)
    strength = {65: 1.0, 77: 0.52, 87: 0.62, 94: 0.78, 97: 0.86}[k]
    mask = ((ref["t"] + 48) / 14).clamp(0, 1)
    w = (
        strength * (0.14 + 0.86 * ((ref["t"] - 9) / 10).clamp(0, 1))
        if k != 65
        else torch.ones_like(mask)
    )
    new = ref["g"] if k == 65 else exp(log(ref["g"] @ g.mT) * w[:, :, None, None]) @ g
    root = d["root_positions"].lerp(ref["root"], w[..., None])
    # Project the shoulders, head, chest and hips clear of the floor in the rolling phase.
    # The preceding projection is included in the current x0; apply only the residual.
    if k in (87, 94, 97):
        F = torch.nn.functional
        _, world, _ = rep.skeleton.fk(
            global_rots_to_local_rots(new, rep.skeleton), root
        )
        minima = root.new_tensor(
            [0.128, 0.102, 0.09, 0.095, 0.086, 0.086, 0.056, 0.056, 0.055, 0.055]
        )
        need = (minima - world[:, :, [0, 3, 4, 6, 11, 17, 12, 18, 24, 28], 1]).amax(-1)
        crown = world[:, :, 6, 1] + (
            new[:, :, 6, 1, :] * root.new_tensor([0.0, 0.161, -0.018])
        ).sum(-1)
        need = torch.maximum(need, 0.024 - crown).clamp(0, 0.17)
        smooth = F.avg_pool1d(F.max_pool1d(need[:, None], 5, 1, 2), 5, 1, 2)[:, 0]
        root[:, :, 1] += smooth * {87: 0.55, 94: 0.82, 97: 1.14}[k]
    out = rep(
        global_rots_to_local_rots(new, rep.skeleton),
        root,
        to_normalize=True,
        lengths=torch.full((len(g),), g.shape[1], device=g.device, dtype=torch.long),
    )
    out = pred.lerp(out, mask[..., None])
    assert out.isfinite().all()
    return out
