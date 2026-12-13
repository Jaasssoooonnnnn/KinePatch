"""Run the model locally or over one authenticated SSH stdio session."""

import base64
import io
import json
import os
import re
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

BOOT = """import sys,tempfile,base64,os
from pathlib import Path
sys.path=[p for p in sys.path if p]
with tempfile.TemporaryDirectory(dir="/tmp") as d:
 p=Path(d)/'worker.zip'
 p.write_bytes(base64.b64decode(sys.stdin.buffer.readline()))
 sys.path.insert(0,str(p))
 from kinepatch.worker import main
 main()
"""


def package():
    root = Path(__file__).resolve().parent
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in root.rglob("*"):
            if (
                p.is_file()
                and (p.suffix == ".py" or p.name == "cases.json")
                and not p.is_symlink()
                and ".private" not in p.name
            ):
                archive.write(p, p.relative_to(root.parent).as_posix())
    return base64.b64encode(z.getvalue()) + b"\n"


class Worker:
    def __init__(self, args, out):
        self.out = out
        cmd = [sys.executable, "-u", "-m", "kinepatch.worker"]
        if args.ssh:
            if not re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9._@-]*", args.ssh):
                raise ValueError("Invalid SSH alias")
            cmd = (["wsl.exe", "-d", args.wsl, "-e"] if args.wsl else []) + [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ServerAliveInterval=20",
                args.ssh,
                "umask 077; cd "
                + shlex.quote(args.project)
                + " && OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 "
                + ("HF_HUB_OFFLINE=1 " if args.offline else "")
                + shlex.quote(args.python)
                + " -u -c "
                + shlex.quote(BOOT),
            ]
        self.log = (out / "worker.log").open("ab")
        env = os.environ.copy()
        if args.offline:
            env["HF_HUB_OFFLINE"] = "1"
        for key in ("KINEPATCH_API_KEY", "OPENAI_API_KEY"):
            env.pop(key, None)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env
        )
        if args.ssh:
            self.proc.stdin.write(package())
            self.proc.stdin.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc.stdout.close()
            self.log.close()

    def run(self, request, folder):
        p = self.proc
        p.stdin.write(json.dumps(request).encode() + b"\n")
        p.stdin.flush()
        for line in p.stdout:
            if not line.startswith(b"KINEPATCH "):
                continue
            info = json.loads(line[10:])
            if "error" in info:
                raise RuntimeError(info["error"])
            with zipfile.ZipFile(
                io.BytesIO(base64.b64decode(info.pop("payload")))
            ) as z:
                with np.load(
                    io.BytesIO(z.read("tracks.npz")), allow_pickle=False
                ) as tracks:
                    arrays = dict(tracks)
                for name in z.namelist():
                    if re.fullmatch("(base|refine)_[0-9]+[.]bvh", name):
                        (folder / name).write_bytes(z.read(name))
            return info, arrays
        raise RuntimeError("Worker stopped. See " + str(self.out / "worker.log"))
