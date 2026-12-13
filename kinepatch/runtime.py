"""Bounded CPU process for the generated tensor language. Input and output are data."""

import base64
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


class ProgramError(ValueError):
    pass


def unpack(blob, batch, frames):
    with np.load(
        io.BytesIO(base64.b64decode(blob, validate=True)), allow_pickle=False
    ) as saved:
        r, root = saved["r"], saved["root"]
    if r.shape != (batch, frames, 30, 3, 3) or root.shape != (batch, frames, 3):
        raise ProgramError("Incorrect controller shape")
    if not np.isfinite(r).all() or not np.isfinite(root).all() or abs(root).max() > 300:
        raise ProgramError("Nonfinite or out-of-range output")
    if (
        np.max(abs(r @ r.swapaxes(-1, -2) - np.eye(3))) > 0.002
        or np.linalg.det(r).min() < 0.998
    ):
        raise ProgramError("Invalid joint rotations")
    return r, root


def prepare(code, data, timeout=30, *, audit=None):
    if not isinstance(code, str) or not 0 < len(code) <= 12000:
        raise ProgramError("Invalid program size")
    pack = io.BytesIO()
    np.savez(pack, p=data["p"], r=data["r"], source=code)
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "LD_LIBRARY_PATH", "SYSTEMDRIVE")
    }
    env.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    bootstrap = "import sys;sys.path.insert(0,sys.argv[1]);from kinepatch.runtime import child;child()"
    with tempfile.TemporaryDirectory() as tmp:
        env.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp, HOME=tmp, USERPROFILE=tmp)
        try:
            r = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-c",
                    bootstrap,
                    str(Path(__file__).resolve().parent.parent),
                ],
                input=pack.getvalue(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmp,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            raise ProgramError("Program timed out") from e
    if r.returncode == 2:
        raise ProgramError(r.stdout.decode("utf8", "replace")[:350])
    if r.returncode:
        if b"No module named 'torch'" in r.stderr:
            raise RuntimeError("Install PyTorch in the controller environment")
        raise RuntimeError(f"Tensor worker unavailable (exit {r.returncode})")
    blob = base64.b64encode(r.stdout).decode("ascii")
    rotations, root = unpack(blob, *data["p"].shape[:2])
    if audit is not None:
        with np.load(io.BytesIO(r.stdout), allow_pickle=False) as saved:
            for key in (
                "source_coverage",
                "all_limb_fraction",
                "hands_ik_fraction",
                "feet_ik_fraction",
            ):
                audit[key] = saved[key].tolist()
    if (
        np.max(abs(data["r"] - rotations)) < 1e-5
        and np.max(abs(data["p"][:, :, 0] - root)) < 1e-6
    ):
        raise ProgramError("No effective pose or path change")
    lock = bool(np.max(abs(data["p"][:, :, 0, ::2] - root[:, :, ::2])) > 1e-6)
    return {"target": blob, "lock": lock}


def child():
    from .tensor_program import Controller

    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as src:
        motion = Controller(src["p"], src["r"])
        code = str(src["source"])
    try:
        motion.run(code)
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError) as e:
        sys.stdout.buffer.write(str(e)[:350].encode("utf8"))
        raise SystemExit(2)
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        r=motion.r.astype("<f4"),
        root=motion.p[:, :, 0].astype("<f4"),
        **motion.preservation,
    )
    sys.stdout.buffer.write(buf.getvalue())
