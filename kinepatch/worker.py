"""One persistent Kimodo model. stdin/stdout carry data, never shell commands."""

import base64
import hashlib
import io
import json
import pkgutil
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from .program import NAMES, POINTS, Motion

MODEL = "Kimodo-SOMA-RP-v1.2"

CASES = json.loads(pkgutil.get_data(__package__, "cases.json"))


def patcher(case, source, strength, prepared=None, once=False):
    import torch
    from kimodo.geometry import axis_angle_to_matrix as exp
    from kimodo.geometry import matrix_to_axis_angle as log
    from kimodo.skeleton import global_rots_to_local_rots

    target = {}
    if case:
        from importlib import import_module

        impl = import_module(
            ".recipes." + (case if case in ("roll", "limp", "kip") else "control"),
            __package__,
        )

    def apply(pred, rep, k):
        if case:
            pred = (
                impl.edit(pred, rep, k)
                if case in ("roll", "limp", "kip")
                else impl.edit(pred, rep, case, "refine", k)
            )
        if not source and prepared is None:
            return pred
        if once and k != 65:
            return pred
        d = rep.inverse(pred, is_normalized=True)
        g, root = d["global_rot_mats"], d["root_positions"]
        if k == 65:
            if prepared is None:
                result = Motion(d["posed_joints"].cpu().numpy(), g.cpu().numpy()).run(
                    source
                )
                rotations, positions = result.r, result.p[:, :, 0]
            else:
                from .runtime import unpack

                rotations, positions = unpack(prepared, *g.shape[:2])
            target["r"] = torch.as_tensor(rotations, device=g.device, dtype=g.dtype)
            target["p"] = torch.as_tensor(positions, device=g.device, dtype=g.dtype)
            target["mr"] = ((target["r"] - g).abs().amax((-2, -1)) > 1e-5)[..., None]
            target["mp"] = (target["p"] - root).abs() > 1e-6
        w = strength * {65: 1.0, 77: 0.43, 87: 0.52, 94: 0.67, 97: 0.79}[k]
        new = exp(log(target["r"] @ g.mT) * (w * target["mr"])) @ g
        path = torch.where(target["mp"], root.lerp(target["p"], w), root)
        res = rep(
            global_rots_to_local_rots(new, rep.skeleton),
            path,
            to_normalize=True,
            lengths=torch.full(
                (len(g),), g.shape[1], device=g.device, dtype=torch.long
            ),
        )
        if not torch.isfinite(res).all():
            raise ValueError("Invalid model input")
        return res

    return apply


def cpu(x):
    return x.detach().cpu().numpy()


class Engine:
    def __init__(self, cfg, folder):
        import torch
        from kimodo.model.load_model import load_model
        from kimodo.sanitize import sanitize_text
        from kimodo.tools import seed_everything

        self.cfg = cfg
        self.folder = folder
        self.seed = cfg["seed"]
        self.batch = cfg["samples"]
        self.frames = cfg["frames"]
        self.prompt = cfg["prompt"]
        self.short = cfg["preset"] != "reference"
        text = sanitize_text(self.prompt)
        cache = Path(cfg["cache"]) if cfg.get("cache") else folder
        fingerprint = hashlib.sha256(
            json.dumps(
                [
                    MODEL,
                    text,
                    self.batch,
                    self.frames,
                    self.seed,
                    self.short,
                    torch.__version__,
                    torch.cuda.get_device_name(0),
                ],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        self.key = fingerprint

        class Features(torch.nn.Module):
            def forward(module, texts):
                if list(texts) != [text] * self.batch:
                    raise ValueError("Unexpected prompts")
                return self.feat.clone(), list(self.lengths)

        reuse = cfg.get("cache") is not None
        if reuse:
            if (cache / "key").read_text() != fingerprint:
                raise ValueError("Incompatible cache")
            self.feat, self.lengths = torch.load(
                cache / "text.pt", weights_only=True, map_location="cuda"
            )
            self.cp = torch.load(
                cache / "state.pt", weights_only=True, map_location="cuda"
            )
            self.check = torch.load(
                cache / "check.pt", weights_only=True, map_location="cuda"
            )
        else:
            self.cp = self.check = None
        self.model = load_model(
            MODEL,
            device="cuda:0",
            default_family="Kimodo",
            text_encoder=Features() if reuse else None,
        )
        m = self.model
        if (
            m.motion_rep.motion_rep_dim != 369
            or m.fps != 30
            or any(m.skeleton.bone_index[k] != i for i, k in enumerate(NAMES))
        ):
            raise RuntimeError("Expected SOMA 30, 369 channels, 30 fps")
        if not reuse:
            seed_everything(self.seed)
            feat, lens = m.text_encoder([text] * self.batch)
            self.feat = feat.detach().clone()
            self.lengths = [int(n) for n in lens]
            m.text_encoder = Features()
            torch.cuda.empty_cache()
        torch.save((self.feat.cpu(), self.lengths), folder / "text.pt")

    def run(self, request):
        import torch
        from kimodo.exports.bvh import save_motion_bvh
        from kimodo.skeleton import global_rots_to_local_rots
        from kimodo.tools import seed_everything

        from .sampling import intervention

        base = request["action"] == "base"
        case = request.get("case")
        code = request.get("code", "")
        if case and CASES[case]["frames"] != self.frames:
            raise ValueError("Recipe frame mismatch")
        seed_everything(self.seed)
        model = self.model
        rep = model.motion_rep
        arrays = {}
        prepared = request.get("target")
        once = request.get("once", False)
        if prepared and (case or code):
            raise ValueError(
                "A generated target cannot be combined with a recipe or a local script"
            )
        edit = patcher(case, code, request.get("strength", 1), prepared, once)

        def callback(pred, rep, k):
            if base:
                return pred
            updated = edit(pred, rep, k)
            if k == 65:
                arrays["draft_raw"] = rep.inverse(updated, is_normalized=True)
            return updated

        locked = case in ("limp", "roll", "kip", "sprint") or bool(
            re.search(r"\b(?:move|retime)\s*\(", code)
        )
        locked = (locked or request.get("lock", False)) and not once
        preset = request.get("preset", self.cfg["preset"])
        start = time.perf_counter()
        with intervention(model, callback, preset, self.cp, locked, self.short) as info:
            result = model(
                [self.prompt],
                [self.frames],
                constraint_lst=[],
                num_denoising_steps=100,
                num_samples=self.batch,
                multi_prompt=True,
                num_transition_frames=5,
                post_processing=True,
                return_numpy=False,
            )
        delta = (
            0
            if self.check is None
            else float((self.check - info["preview"]).abs().max())
        )
        if not np.isfinite(delta) or delta >= 1e-4:
            raise RuntimeError(f"Paired x0 mismatch {delta}")
        if base:
            self.cp = info["state"]
            self.check = info["preview"]
            torch.save(self.cp.cpu(), self.folder / "state.pt")
            torch.save(self.check.cpu(), self.folder / "check.pt")
            (self.folder / "key").write_text(self.key)
            arrays["preview_raw"] = rep.inverse(self.check, is_normalized=True)
        sk = model.output_skeleton
        ix = [sk.bone_index[n] for n in POINTS]
        q = result["posed_joints"]
        r = result["global_rot_mats"]
        k = "base" if base else "refine"
        data = {k: cpu(q[:, :, ix]), k + "_r": cpu(r[:, :, ix[:7]])}
        for raw, inter in arrays.items():
            name = raw.split("_")[0]
            p, g = inter["posed_joints"], inter["global_rot_mats"]
            pts = []
            for marker in POINTS:
                if marker in NAMES:
                    pts.append(p[:, :, NAMES.index(marker)])
                else:
                    par = (
                        "Head"
                        if marker == "HeadEnd"
                        else marker.split("Hand")[0] + "Hand"
                    )
                    i, j = NAMES.index(par), sk.bone_index[par]
                    off = r[0, 0, j].T @ (q[0, 0, sk.bone_index[marker]] - q[0, 0, j])
                    pts.append(p[:, :, i] + g[:, :, i] @ off)
            data[name] = cpu(torch.stack(pts, 2))
            if base:
                data["p"] = cpu(p)
                data["r"] = cpu(g)
        if case == "combo":
            from .recipes.combo import ref

            for tag in ("axis", "center"):
                data[tag] = cpu(ref[tag])
        if not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError("Nonfinite motion")
        if self.cfg["bvh"]:
            local = global_rots_to_local_rots(r, sk)
            for i in range(self.batch):
                save_motion_bvh(
                    str(self.folder / f"{k}_{i:02}.bvh"),
                    local[i],
                    q[i, :, sk.root_idx],
                    skeleton=sk,
                    fps=30,
                    standard_tpose=True,
                )
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
            buf = io.BytesIO()
            np.savez(buf, **data)
            z.writestr("tracks.npz", buf.getvalue())
            for path in self.folder.glob(k + "_*.bvh"):
                z.write(path, path.name)
        return dict(
            seconds=round(time.perf_counter() - start, 3),
            paired_delta=delta,
            forward=info["calls"],
            root_hooks=info["roots"],
            cache=str(self.folder.resolve()),
            payload=base64.b64encode(stream.getvalue()).decode(),
        )


def main():
    import os
    import tempfile
    import traceback

    pipe = sys.stdout
    sys.stdout = sys.stderr
    import torch

    parent = Path(os.environ.get("KINEPATCH_CACHE", ".kinepatch"))
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=parent))
    engine = None
    with torch.inference_mode():
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if req["action"] == "quit":
                    break
                if engine is None:
                    engine = Engine(req["config"], folder)
                obj = engine.run(req)
            except Exception as exc:
                traceback.print_exc()
                obj = {"error": str(exc) or type(exc).__name__}
            print("KINEPATCH " + json.dumps(obj), file=pipe, flush=True)


if __name__ == "__main__":
    main()
