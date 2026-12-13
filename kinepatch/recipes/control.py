import math

import torch
from kimodo.skeleton import global_rots_to_local_rots

from . import combo, runwork
from .nod import nod


def edit(pred, rep, case, mode, k):
    if case == "combo":
        return combo.edit(pred, rep, case, mode, k)
    if case != "nod":
        return runwork.edit(pred, rep, case, mode, k)
    d = rep.inverse(pred, is_normalized=True)
    g = d["global_rot_mats"].clone()
    t = torch.arange(pred.shape[1], device=pred.device)[None].float()
    w = 0

    def smooth(x):
        return 0.5 - 0.5 * torch.cos(math.pi * x.clamp(0, 1))

    for j, c in enumerate([33, 67, 108]):
        a = [0.92, 0.82, 1.16][j]
        w = (
            w
            + a * smooth((t - c + 6) / 6) * smooth((c + 14 - t) / 12)
            - 0.1 * torch.exp(-(((t - c + 7) / 3.5) ** 2))
            - 0.08 * torch.exp(-(((t - c - 16) / 4) ** 2))
        )
    nod(g, d["posed_joints"], w, {65: 0.97, 77: 0.65, 87: 0.7, 94: 0.8, 97: 0.7}[k])
    x = rep(
        global_rots_to_local_rots(g, rep.skeleton),
        d["root_positions"],
        to_normalize=True,
        lengths=torch.full(
            (pred.shape[0],), pred.shape[1], device=g.device, dtype=torch.long
        ),
    )
    mask = torch.zeros(pred.shape[-1], dtype=torch.bool, device=g.device)
    for start, width in [(5, 3), (95, 6), (275, 3)]:
        mask[start + 4 * width : start + 10 * width] = True
    return torch.where(mask, x, pred)
