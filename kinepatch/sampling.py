"""Short DDIM schedules for a single unconstrained, 100-step Kimodo prompt."""

import contextlib

import torch

EDITS = (65, 77, 87, 94, 97)
DEFAULT = (65, 69, 73, 77, 81, 84, 87, 90, 92, 94, 96, 97, 99, 100)
SCHEDULES = {
    "reference": tuple(range(65, 101)),
    "dense": tuple(range(65, 101)),
    "fast": DEFAULT,
    "draft": (65, 72, 77, 82, 87, 91, 94, 97, 100),
}


def schedule(preset, resume=False, short_prefix=False):
    if preset not in SCHEDULES:
        raise ValueError(preset)
    prefix = (
        ()
        if resume
        else (tuple(range(1, 65, 3)) if short_prefix else tuple(range(1, 65)))
    )
    selected = prefix + SCHEDULES[preset]
    return dict(zip(selected, selected[1:] + (101,)))


@contextlib.contextmanager
def intervention(
    model,
    edit,
    preset="fast",
    checkpoint=None,
    root_control=False,
    short_prefix=False,
    save_state=True,
):
    """Use within one serial model call. No global Kimodo class modifications."""
    steps = schedule(preset, checkpoint is not None, short_prefix)
    info = {"calls": 0, "roots": 0, "state": None, "preview": None}
    D = model.diffusion
    old_tf = torch.backends.cuda.matmul.allow_tf32
    had_override = "denoising_step" in vars(model)
    old_step = model.denoising_step

    def root_hook(module, inputs, result):
        if "path" not in info:
            return
        path = info["path"]
        assert result.shape[0] % path.shape[0] == 0
        result = result.clone()
        result[:, :, [0, 2]] = path.repeat(len(result) // len(path), 1, 1)
        info["roots"] += 1
        return result

    hook = (
        model.denoiser.model.root_model.register_forward_hook(root_hook)
        if root_control
        else None
    )

    def step(
        motion,
        pad,
        feat,
        feat_pad,
        t,
        heading,
        mask,
        observed,
        num_steps,
        cfg_weight,
        guide_masks=None,
        cfg_type=None,
    ):
        if "map" not in info:
            if (
                int(num_steps[0]) != 100
                or guide_masks is not None
                or (mask is not None and bool(mask.any()))
            ):
                raise ValueError(
                    "Requires 100 nominal steps and no external constraints."
                )
            ts, info["map"] = D.space_timesteps(num_steps[0])
            D.calc_diffusion_vars(ts)
        k = 100 - int(t[0])
        if k not in steps:
            return motion
        info["calls"] += 1
        if k == 65:
            if checkpoint is not None:
                if checkpoint.shape != motion.shape:
                    raise ValueError("Checkpoint shape differs")
                motion = checkpoint.to(motion)
            if save_state:
                info["state"] = motion.detach().clone()
        # Keep the shared prefix and first clean estimate in original precision.
        fast = preset != "reference" and (k > 65 or (short_prefix and k < 65))
        torch.backends.cuda.matmul.allow_tf32 = fast or old_tf
        try:
            pred = model.denoiser(
                cfg_weight,
                motion,
                pad,
                feat,
                feat_pad,
                info["map"][t],
                heading,
                mask,
                observed,
                cfg_type=cfg_type,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf
        if k == 65:
            info["preview"] = pred.detach().clone()
        eps = (
            D.sqrt_recip_alphas_cumprod[t, None, None] * motion - pred
        ) / D.sqrt_recipm1_alphas_cumprod[t, None, None]
        # Direct deterministic DDIM jump to the actual next selected noise level.
        alpha = D.alphas_cumprod_prev[101 - steps[k]]
        out = alpha.sqrt() * pred + (1 - alpha).sqrt() * eps
        if k in EDITS:
            new = edit(pred, model.motion_rep, k)
            if k == 65 and root_control:
                info["path"] = new[:, :, [0, 2]].clone()
            out = out + alpha.sqrt() * (new - pred)
        return out

    try:
        model.denoising_step = step
        yield info
        if info["calls"] != len(steps) or (
            root_control and info["roots"] != len(SCHEDULES[preset]) - 1
        ):
            raise RuntimeError("Incomplete or multi-prompt sampling")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf
        if hook:
            hook.remove()
        if had_override:
            model.denoising_step = old_step
        else:
            del model.denoising_step
