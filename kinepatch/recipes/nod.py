"""Intervene on a predicted clean 30-joint SOMA motion, never the exported clip."""

import math

import torch


def envelope(t, accent, arms):
    # Controlled three cycles with different attack, hold, and recovery.
    def ease(x):
        return 0.5 - 0.5 * torch.cos(math.pi * torch.clamp(x, 0.0, 1.0))

    peaks = [0.20, 0.48, 0.79] if accent else [0.19, 0.5, 0.81]
    result = t * 0
    for i, c in enumerate(peaks):
        if arms:
            up, hold, down = (0.093, 0.043, 0.124) if accent else (0.128, 0.012, 0.13)
        else:
            up, hold, down = (0.048, 0.036, 0.110) if accent else (0.087, 0.010, 0.105)
        amp = (
            ([0.81, 0.92, 1.12][i] if not arms else [0.91, 0.96, 1.03][i])
            if accent
            else 1.0
        )
        result += amp * ease((t - c + up) / up) * ease((c + hold + down - t) / down)
    return result


def nod(g, p, w, gain):
    chest = g[:, :, 3]
    rel = chest.mT @ g[:, :, 6]
    pitch = torch.atan2(rel[..., 2, 1], rel[..., 1, 1])
    neutral = pitch[:, :10].mean(1, keepdim=True).clamp(-0.15, 0.035)
    delta = gain * (neutral + 0.49 * w - pitch)
    # Distribute change in chest coordinates over both neck joints and the head.
    for j, f in [(4, 0.26), (5, 0.54), (6, 1.0), (7, 1.0), (8, 1.0), (9, 1.0)]:
        a = f * delta
        c, s = a.cos(), a.sin()
        z, o = torch.zeros_like(c), torch.ones_like(c)
        m = torch.stack([o, z, z, z, c, -s, z, s, c], -1).view(*a.shape, 3, 3)
        g[:, :, j] = chest @ m @ chest.mT @ g[:, :, j]
    return range(4, 10)
