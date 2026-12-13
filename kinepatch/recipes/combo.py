"""Offline joint-space animation layer for SOMA-RP."""

import math

import numpy as np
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


# Exaggerated authored animation keys and asymmetric pauses, in clip frames.
keys = np.array(
    [
        [0, -0.04, 0.28, 0.435, -10, 30, -6, 6, 0, 0],
        [12, -0.075, 0.315, 0.433, -17, 39, -9, 4, -0.01, -0.01],
        [27, -0.335, 0.517, 0.235, -84, 63, -49, 5, -0.065, -0.04],
        [33, -0.37, 0.55, 0.21, -111, 55, -52, 6, -0.073, -0.06],
        [37, -0.25, 0.495, 0.37, -75, 49, -27, 12, -0.023, -0.049],
        [41, 0.028, 0.345, 0.576, 1, 12, 10, 17, 0.045, -0.083],
        [46, 0.335, 0.139, 0.357, 70, -31, 43, 19, 0.084, -0.108],
        [51, 0.391, 0.12, 0.232, 97, -39, 53, 15, 0.093, -0.083],
        [61, 0.34, 0.145, 0.26, 81, -31, 42, 12, 0.072, -0.066],
        [71, 0.358, 0.114, 0.236, 99, -40, 47, 16, 0.079, -0.105],
        [77, 0.25, 0.164, 0.435, 69, -33, 25, 15, 0.037, -0.11],
        [82, -0.03, 0.348, 0.561, -6, 3, -10, 8, -0.04, -0.056],
        [87, -0.338, 0.564, 0.29, -78, 45, -45, -2, -0.085, -0.01],
        [93, -0.372, 0.607, 0.19, -102, 56, -51, -4, -0.075, 0.005],
        [104, -0.322, 0.482, 0.285, -78, 38, -41, 2, -0.056, -0.035],
        [114, -0.411, 0.347, 0.194, -100, 9, -56, 6, -0.071, -0.07],
        [120, -0.317, 0.325, 0.4, -76, 0, -33, 11, -0.025, -0.08],
        [125, 0.013, 0.316, 0.595, 0, -3, 9, 13, 0.034, -0.094],
        [130, 0.369, 0.304, 0.344, 83, -5, 45, 13, 0.087, -0.1],
        [136, 0.42, 0.29, 0.169, 113, -2, 59, 11, 0.103, -0.073],
        [146, 0.35, 0.277, 0.238, 90, 5, 43, 9, 0.077, -0.055],
        [165, 0.063, 0.263, 0.444, 25, 20, 8, 7, 0.013, -0.027],
        [179, -0.044, 0.286, 0.432, -8, 29, -5, 7, 0, -0.008],
    ]
)


def stage(d, sk):
    p = d["posed_joints"]
    B, T = p.shape[:2]
    g = d["global_rot_mats"].clone()
    t = torch.arange(T, device=g.device, dtype=g.dtype)[None].expand(B, -1)
    z = t * 0
    shift = (p[:, 0, 22, 0] - p[:, 0, 26, 0] - 0.6).clamp(-0.15, 0.3)[:, None]
    jitter = (p[:, 0, 0, 1] - 0.96).clamp(-0.04, 0.04)[:, None]
    sample = t + torch.sin(t * math.pi / 179) * (shift * 2 + jitter * 11)

    # Animate on separate time curves. Retain the original start and end timestamps.
    def curve(x, stamps, data):
        return torch.as_tensor(
            PchipInterpolator(stamps, data)(x.cpu().numpy()),
            device=t.device,
            dtype=t.dtype,
        )

    clip_t = sample
    sample = curve(
        clip_t,
        [
            0,
            9,
            26,
            31,
            34,
            36,
            38,
            40,
            43,
            46,
            49,
            55,
            60,
            63,
            65,
            67,
            69,
            71,
            74,
            78,
            87,
            94,
            99,
            102,
            104,
            106,
            108,
            110,
            113,
            118,
            127,
            142,
            166,
            179,
        ],
        [
            0,
            10,
            24,
            31,
            33,
            36,
            41,
            46,
            51,
            51.4,
            55,
            61,
            68,
            71,
            76,
            82,
            87,
            91,
            93,
            96,
            104,
            111,
            114,
            118,
            125,
            131,
            136,
            136.3,
            139,
            142,
            146,
            158,
            175,
            179,
        ],
    )
    q = torch.as_tensor(
        PchipInterpolator(keys[:, 0], keys[:, 1:])(sample.cpu().numpy()),
        device=t.device,
        dtype=t.dtype,
    )
    cx, cy, cz, az, el, turn, bend, sway, bob = q.unbind(-1)
    root = xyz(sway, 0.957 + bob + jitter * 0.36, z + 0.025 - 0.44 * bob)

    def pulse(start, duration):
        v = ((clip_t - start) / duration).clamp(0, 1)
        return v * v * (3 - 2 * v)

    def ring(frame, width):
        return torch.exp(-(((clip_t - frame) / width) ** 2))

    beats = ring(41, 3.1) + 0.78 * ring(70, 3.4) + 1.25 * ring(108, 3.8)
    compress = ring(32, 5) + 0.85 * ring(62, 5) + 1.1 * ring(97, 6)
    recoil = ring(47, 3.6) + ring(76, 3.6) + ring(115, 4.4)
    # Let the centre-of-mass change lead the silhouette and settle after it.
    turn0 = turn
    turn = (turn + 0.35 * torch.gradient(turn, dim=1)[0]) * 1.09
    leanLag = torch.gradient(turn0, dim=1)[0]
    bend = bend + 5 * beats + 3 * compress - 3 * recoil
    travel = 0.26 * pulse(29, 12) + 0.17 * pulse(58, 12) + 0.25 * pulse(96, 13)
    recover = 0.19 * pulse(138, 17) + 0.22 * pulse(152, 18) + 0.27 * pulse(162, 17)
    root = xyz(
        sway * 1.13 + 0.0013 * leanLag,
        0.932
        + bob * 1.06
        + jitter * 0.25
        - 0.045 * compress
        - 0.035 * beats
        + 0.015 * recoil,
        z + 0.024 - 0.5 * bob + travel - recover,
    )
    # Stagger the two support tracks; interpolate the lifts separately.
    strideA = pulse(28, 13)
    strideB = pulse(54, 15)
    strideC = pulse(94, 14)
    exitA = pulse(134, 15)
    exitB = pulse(149, 14)
    exitC = pulse(162, 17)

    def lift(u):
        return 4 * u * (1 - u)

    left = 0.075 + 0.32 * strideA + 0.39 * strideC - 0.46 * exitA - 0.25 * exitC
    right = -0.075 + 0.44 * strideB - 0.44 * exitB
    ankleL = (
        0.078
        + 0.117 * lift(strideA)
        + 0.134 * lift(strideC)
        + 0.09 * lift(exitA)
        + 0.056 * lift(exitC)
    )
    ankleR = 0.078 + 0.111 * lift(strideB) + 0.095 * lift(exitB)
    for i, f in enumerate([0.34, 0.54, 0.82, 1.0, 0.62, 0.42, 0.27]):
        g[:, :, i] = (
            Y(turn * f - (0.34 * leanLag if i >= 4 else 0))
            @ X(bend * (f if i < 4 else 0.55))
            @ Z(-turn * 0.12)
        )
    g[:, :, 7:10] = g[:, :, 6, None]
    for s, j in [(1, 10), (-1, 16)]:
        g[:, :, j] = Y(turn - s * 15) @ X(bend) @ Z(z - s * 1)

    def fk():
        return sk.fk(global_rots_to_local_rots(g, sk), root)[1]

    posed = fk()
    for side, j in [(1, 22), (-1, 26)]:
        hip = posed[:, :, j]
        foot = xyz(
            side * (0.235 + 0.07 * shift) + z,
            ankleL if side == 1 else ankleR,
            left if side == 1 else right,
        )
        pole = xyz(z + side * 0.35, z, z + 1)
        u, v = two(hip, foot, pole, 0.433, 0.423)
        sideaxis = mul(Y(turn * 0.14 + side * 15), xyz(z + 1, z, z))

        def legframe(segment):
            y = -norm(segment)
            forward = norm(torch.cross(sideaxis, y, dim=-1))
            return torch.stack((torch.cross(y, forward, dim=-1), y, forward), -1)

        g[:, :, j] = legframe(u) @ X(z - 1.1)
        g[:, :, j + 1] = legframe(v) @ X(z - 4.8)
        g[:, :, j + 2] = g[:, :, j + 3] = Y(
            z
            + side * 14
            + (
                14 * lift(strideA) + 18 * lift(strideC)
                if side == 1
                else -13 * lift(strideB)
            )
        )
    # Shared animated object frame; both hand controls read the same animation channels.
    axis = xyz(
        torch.sin(az * R) * torch.cos(el * R),
        torch.sin(el * R),
        torch.cos(az * R) * torch.cos(el * R),
    )
    center = root + xyz(cx, cy, cz)
    for s, j in [(1, 10), (-1, 16)]:
        shoulder = posed[:, :, j + 1]
        target = center - s * 0.054 * axis
        lateral = mul(Y(turn * 0.72), xyz(z + s, z, z))
        palm = norm(target - shoulder - lateral * 0.115 + xyz(z, 0.14 + z, 0.08 + z))
        wrist = target - palm * 0.078
        pole = mul(Y(turn * 0.63), xyz(z + s * 0.73, z - 0.92, z - 0.51))
        u, v = two(shoulder, wrist, pole, 0.287, 0.271)
        g[:, :, j + 1] = basis(s * u, lateral)
        g[:, :, j + 2] = basis(s * v, lateral)
        for b in (j + 3, j + 4, j + 5):
            g[:, :, b] = basis(s * palm, lateral)
    return g, root, axis, center


def edit(pred, rep, case, mode, k):
    d = rep.inverse(pred, is_normalized=True)
    g = d["global_rot_mats"]
    if k == 65:
        ref["g"], ref["r"], axis, center = stage(d, rep.skeleton)
        ref["axis"] = axis
        ref["center"] = center
    w = {65: 1.0, 77: 0.59, 87: 0.66, 94: 0.74, 97: 0.85}[k]
    if k == 65:
        r = ref["g"]
    else:
        r = exp(log(ref["g"] @ g.mT) * w) @ g
    root = d["root_positions"].lerp(ref["r"], w)
    out = rep(
        global_rots_to_local_rots(r, rep.skeleton),
        root,
        to_normalize=True,
        lengths=torch.full((len(g),), g.shape[1], device=g.device, dtype=torch.long),
    )
    assert out.isfinite().all()
    return out
