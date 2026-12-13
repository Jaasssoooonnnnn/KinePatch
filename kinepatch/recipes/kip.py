"""Offline joint-space animation layer for SOMA-RP."""

import math

import torch
from kimodo.geometry import axis_angle_to_matrix as exp
from kimodo.geometry import matrix_to_axis_angle as log
from kimodo.skeleton import global_rots_to_local_rots
from scipy.interpolate import PchipInterpolator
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


def stage(d, sk):
    p = d["posed_joints"]
    g0 = d["global_rot_mats"]
    g = g0.clone()
    B, T = p.shape[:2]
    # Time relative to a pair-specific wind-up detected in the noisy prediction.
    center = p[:, 24:64, [24, 28], 1].mean(-1).argmax(1) + 27
    center = center.clamp(39, 56)
    t = torch.arange(T, device=p.device)[None, :] - center[:, None]
    z = t.float() * 0

    def curve(*knots):
        a, b = zip(*knots)
        return p.new_tensor(PchipInterpolator(a, b)(t.cpu().numpy().clip(a[0], a[-1])))

    def ramp(a, b):
        x = ((t - a) / (b - a)).clamp(0, 1)
        return x * x * (3 - 2 * x)

    def blend(a, b, w):
        return exp(log(b @ a.mT) * w[..., None]) @ a

    # Preserve the initial center, heading and variation in the end stance.
    start = p[:, :5, 0].mean(1, keepdim=True)
    side = (p[:, :6, 22] - p[:, :6, 26]).mean(1, keepdim=True)
    face = torch.atan2(-side[..., 2], side[..., 0]) / R
    face = face.clamp(-9, 9)
    effort = (
        (p[:, 24:64, [24, 28], 1].mean(-1).amax(1, keepdim=True) - 0.425) / 0.2
    ).clamp(-1, 1)
    world = Y(face + z)
    landing = 0.49 + (
        (p[:, -6:, [24, 28], 2].mean((1, 2))[:, None] - 0.32) * 0.3
    ).clamp(-0.05, 0.055)
    h = curve(
        (-30, 0.119),
        (-19, 0.126),
        (-11, 0.182),
        (-5, 0.31),
        (0, 0.423),
        (3, 0.526),
        (6, 0.659),
        (8, 0.759),
        (10, 0.812),
        (12, 0.77),
        (15, 0.58),
        (19, 0.43),
        (22, 0.466),
        (30, 0.82),
        (36, 0.976),
        (41, 0.993),
        (49, 0.985),
    )
    travel = curve(
        (-28, 0),
        (-15, -0.015),
        (-6, -0.11),
        (0, -0.185),
        (2, -0.163),
        (5, -0.042),
        (8, 0.085),
        (11, 0.279),
        (15, 0.35),
        (20, 0.395),
        (27, 0.48),
        (36, 0.54),
        (46, 0.526),
    )
    h += effort * (
        0.036 * torch.exp(-(((t - 9) / 4.8) ** 2))
        - 0.044 * torch.exp(-(((t - 20) / 6.1) ** 2))
    )
    travel += (landing - 0.49) * ramp(3, 19)
    root = mul(world, xyz(z, h, travel)) + start * start.new_tensor([1, 0, 1])
    # Global spine pitches, from pelvis to neck. The chest lags behind the rising pelvis.
    keys = [-26, -15, -7, 0, 4, 7, 9, 12, 15, 19, 23, 30, 37, 46]
    poses = [
        [-90, -90, -90, -88, -94, -94, -93],
        [-101, -96, -94, -88, -85, -81, -75],
        [-140, -121, -107, -96, -77, -71, -63],
        [-163, -148, -130, -116, -78, -69, -57],
        [-141, -147, -147, -131, -99, -93, -71],
        [-101, -115, -124, -131, -116, -105, -92],
        [-73, -87, -101, -111, -97, -85, -62],
        [-36, -44, -54, -61, -41, -28, -13],
        [-8, -9, -9, -13, 7, 13, 12],
        [8, 17, 25, 32, 37, 34, 12],
        [13, 20, 25, 32, 36, 32, 9],
        [8, 10, 12, 17, 21, 19, 5],
        [-2, 0, 1, 3, 11, 8, -2],
        [-4, -3, -3, 2, 12, 10, -2],
    ]
    pitch = [curve(*zip(keys, vals)) for vals in zip(*poses)]
    for j in range(7):
        g[:, :, j] = X(pitch[j])
    g[:, :, 7:10] = g[:, :, 6, None]
    for s, j in [(1, 10), (-1, 16)]:
        g[:, :, j] = X(pitch[3]) @ Y(z - 6 * s)

    def fk():
        return sk.fk(global_rots_to_local_rots(g, sk), xyz(z, h, travel))[1]

    q = fk()
    # Keep the upper back near the floor until takeoff.
    shift = (0.102 - q[:, :, [3, 4, 6, 11, 17], 1].amin(-1)) * (1 - ramp(2, 6))
    h += shift
    root[:, :, 1] = h
    q = fk()
    # Leg swing in free flight followed by a planted two-link solution.
    thigh = curve(
        (-27, -90),
        (-21, -101),
        (-14, -148),
        (-7, -214),
        (0, -264),
        (2, -247),
        (5, -188),
        (7, -141),
        (9, -103),
        (11, -78),
        (14, -63),
        (18, -83),
    )
    shin = curve(
        (-27, -84),
        (-21, -71),
        (-14, -78),
        (-7, -111),
        (0, -157),
        (3, -177),
        (5, -170),
        (7, -134),
        (9, -94),
        (11, -48),
        (13, -13),
        (16, 35),
    )
    foot = curve(
        (-27, -74),
        (-10, -85),
        (0, -141),
        (4, -156),
        (8, -96),
        (11, -16),
        (14, 9),
        (15, 8),
        (18, 0),
        (20, -1),
        (24, 0),
    )
    width = (p[:, -5:, 24, 0] - p[:, -5:, 28, 0]).mean(1, keepdim=True).abs().clamp(
        0.28, 0.48
    ) * 0.36 + 0.064
    swing = effort * 6 * torch.exp(-(((t - 6) / 4.5) ** 2))
    thigh -= swing
    shin -= swing
    for s, j in [(1, 22), (-1, 26)]:
        base = Y(z + 8 * s)
        g[:, :, j] = base @ X(thigh - 1.1)
        g[:, :, j + 1] = base @ X(shin - 4.7)
        yaw = Y(z + 13 * s)
        g[:, :, j + 2] = g[:, :, j + 3] = yaw @ X(foot)
        ankle = xyz(
            width * s + z,
            curve(
                (9, 0.92),
                (10, 0.62),
                (11, 0.365),
                (12, 0.208),
                (13, 0.132),
                (14, 0.095),
                (17, 0.073),
            ),
            landing
            + curve(
                (9, 0.71), (10, 0.595), (11, 0.415), (12, 0.193), (13, 0.044), (14, 0)
            ),
        )
        u, v = two(q[:, :, j], ankle, xyz(z + 0.49 * s, z, z + 1), 0.4329, 0.4229)
        ax = mul(yaw, xyz(z + 1, z, z))

        def frame(seg):
            up = -norm(seg)
            fw = norm(torch.cross(ax, up, dim=-1))
            return torch.stack((torch.cross(up, fw, dim=-1), up, fw), -1)

        g[:, :, j] = blend(g[:, :, j], frame(u) @ X(z - 1.06), ramp(9, 12))
        g[:, :, j + 1] = blend(g[:, :, j + 1], frame(v) @ X(z - 4.72), ramp(9, 12))
    # Fold arms to the ears, press down, then reach forward for balance.
    for s, j in [(1, 10), (-1, 16)]:
        sh = q[:, :, j + 1]
        a = curve(
            (-28, 0.295),
            (-20, 0.34),
            (-14, 0.374),
            (-8, 0.27),
            (5, 0.27),
            (10, 0.395),
            (15, 0.43),
            (22, 0.323),
            (32, 0.304),
            (40, 0.273),
        )
        b = curve(
            (-25, 0.071),
            (-19, 0.225),
            (-14, 0.382),
            (-8, 0.059),
            (4, 0.054),
            (7, 0.135),
            (10, 0.38),
            (14, 0.91),
            (17, 1.21),
            (22, 1.235),
            (29, 1.25),
            (38, 0.85),
            (45, 0.877),
        )
        c = curve(
            (-26, 0.104),
            (-20, 0.034),
            (-15, -0.32),
            (-8, -0.595),
            (4, -0.595),
            (8, -0.422),
            (12, 0.12),
            (17, 0.792),
            (22, 1.092),
            (29, 1.094),
            (38, 0.584),
            (44, 0.64),
        )
        v0 = ramp(6, 15)
        press = ramp(-10, -7) * (1 - ramp(4, 9))
        wrist = xyz(
            s * a,
            b - 0.020 * press - 0.024 * ramp(0, 3) * (1 - ramp(4, 6)),
            c + (landing - 0.49) * v0,
        )
        pole = xyz(
            s * (0.42 + 0.99 * ramp(-23, -13) - 0.83 * v0),
            -0.28 + 1.42 * ramp(-23, -12) - 2.15 * v0,
            -0.16 + 1.24 * ramp(-22, -15) - 0.70 * ramp(-11, -7) - 1.04 * v0,
        )
        u, v = two(sh, wrist, pole, 0.2874, 0.2709)
        # Build orthogonal frames with the elbow bend axis, and keep hands in the sagittal plane.
        for m, seg in [(1, u), (2, v)]:
            g[:, :, j + m] = basis(s * seg, xyz(s + z, z, z))
        palm = curve(
            (-26, -10),
            (-19, -58),
            (-14, -105),
            (-8, 0),
            (4, 0),
            (9, 48),
            (14, -14),
            (20, -8),
            (29, 16),
            (36, 87),
            (41, 94),
        )
        g[:, :, j + 3 : j + 6] = (X(palm + 7 * press) @ Y(z - s * 90))[:, :, None]
    g = world[:, :, None] @ g
    # Bring initial body variation and the model's actual final posture back into the estimate.
    idx = (t + 69).clamp(104, 119)
    ids = torch.arange(B, device=p.device)[:, None]
    end = g0[ids, idx]
    alpha = ramp(31, 44)
    rel = p[ids, idx, 0] - p[:, -6:, [24, 28]].mean((1, 2))[:, None]
    rel[:, :, 1] -= 0.01
    endpos = (
        start * start.new_tensor([1, 0, 1])
        + mul(world, xyz(z, z + 0.073, landing + z))
        + rel
    )
    # Preserve the mass shift but keep the planted ankle targets reachable.
    root = root.lerp(endpos, (alpha * 0.16)[..., None])
    for j in range(30):
        weight = alpha if 3 <= j < 22 else alpha * 0.06
        g[:, :, j] = blend(g[:, :, j], end[:, :, j], weight)
    return g, root, t


def edit(pred, rep, k):
    d = rep.inverse(pred, is_normalized=True)
    if k == 65:
        ref["g"], ref["root"], ref["t"] = stage(d, rep.skeleton)
    g = d["global_rot_mats"]
    strength = {65: 1.0, 77: 0.43, 87: 0.52, 94: 0.67, 97: 0.79}[k]
    t = ref["t"]
    w = (
        strength * (1 - 0.14 * ((t - 28) / 15).clamp(0, 1))
        if k != 65
        else torch.ones_like(t).float()
    )
    wj = w[:, :, None].expand(-1, -1, 30).clone()
    wj[:, :, 3:22] *= 1 - 0.54 * ((t - 29) / 14).clamp(0, 1)[:, :, None]
    new = ref["g"] if k == 65 else exp(log(ref["g"] @ g.mT) * wj[:, :, :, None]) @ g
    root = d["root_positions"].lerp(ref["root"], w[..., None])
    out = rep(
        global_rots_to_local_rots(new, rep.skeleton),
        root,
        to_normalize=True,
        lengths=torch.full((len(g),), g.shape[1], device=g.device, dtype=torch.long),
    )
    assert out.isfinite().all()
    return out
