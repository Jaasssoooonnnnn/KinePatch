"""Small loopback-only dashboard. Only the CLI owner can set paths/backends."""

import json
import pkgutil
import re
import secrets
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .worker import CASES


def serve(args):
    root = args.dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(20)
    lock = threading.Lock()
    job = {"id": None, "state": "idle"}
    origin = f"http://127.0.0.1:{args.port}"

    def launch(name, opts):
        from .cli import main

        try:
            main(opts)
            job["state"] = "done"
        except Exception:
            job["state"] = "failed"
            (root / (name + ".log")).write_text(traceback.format_exc(), encoding="utf8")
        finally:
            lock.release()

    class UI(BaseHTTPRequestHandler):
        def send(self, status, content, typ="application/json"):
            body = (
                content if isinstance(content, bytes) else json.dumps(content).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", typ)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            self.wfile.write(body)

        def valid(self):
            return self.headers.get("Host") == "127.0.0.1:" + str(args.port)

        def do_GET(self):
            if not self.valid():
                return self.send(403, {})
            if self.path == "/":
                return self.send(
                    200,
                    pkgutil.get_data(__package__, "studio.tpl").replace(
                        b"__NONCE__", nonce.encode()
                    ),
                    "text/html; charset=utf-8",
                )
            if self.path == "/state":
                items = []
                for path in sorted(
                    root.glob("*/run.json"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                ):
                    if (
                        not re.fullmatch("[A-Za-z0-9_-]+", path.parent.name)
                        or path.resolve().parent.parent != root
                    ):
                        continue
                    try:
                        rec = json.loads(path.read_text(encoding="utf8"))
                    except (ValueError, OSError):
                        continue
                    items.append(
                        dict(
                            id=path.parent.name,
                            title=rec.get("recipe") or rec["prompt"][:50],
                            status=rec.get("status"),
                            ready=(path.parent / "index.html").exists(),
                            character=(path.parent / "character.html").exists(),
                            inspect=(path.parent / "inspect.png").exists(),
                            bvh=(path.parent / "base_00.bvh").exists(),
                            rounds=len(rec["rounds"]),
                            pick=rec.get("pick"),
                        )
                    )
                return self.send(
                    200, dict(job=job, runs=items, cases=CASES, agent=args.agent)
                )
            if re.fullmatch(
                r"/[A-Za-z0-9_-]+/(index[.]html|character[.]html|inspect[.]png|run[.]json|(?:base|refine)_\d+[.]bvh)",
                self.path,
            ):
                path = (root / self.path[1:]).resolve()
                if path.parent.parent == root and path.is_file():
                    return self.send(
                        200,
                        path.read_bytes(),
                        {
                            ".html": "text/html; charset=utf-8",
                            ".json": "application/json",
                            ".png": "image/png",
                        }.get(path.suffix, "application/octet-stream"),
                    )
            self.send(404, {})

        def do_POST(self):
            if (
                not self.valid()
                or self.headers.get("Origin") != origin
                or self.headers.get("X-Session") != nonce
                or self.path != "/run"
            ):
                return self.send(403, {})
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 16384:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                key = data["case"]
                name = "run-" + secrets.token_hex(5)
                dest = root / name
                opts = [
                    "run",
                    "--out",
                    str(dest),
                    "--samples",
                    str(int(data["samples"])),
                    "--seed",
                    str(int(data["seed"])),
                ]
                if (
                    not 1 <= int(data["samples"]) <= 32
                    or not 0 <= int(data["seed"]) < 2**31
                ):
                    raise ValueError
                if key in CASES:
                    opts += ["--case", key, "--agent", "rules"]
                else:
                    text = data["prompt"].strip()
                    seconds = float(data["seconds"])
                    if not text or len(text) > 2000 or not 1 <= seconds <= 20:
                        raise ValueError
                    opts += [
                        "--prompt=" + text,
                        "--seconds",
                        str(seconds),
                        "--agent",
                        args.agent,
                    ]
                if args.template:
                    opts += ["--template", str(args.template)]
                if args.model:
                    opts += ["--model", args.model]
                if args.offline:
                    opts += ["--offline"]
            except (TypeError, AttributeError, ValueError, KeyError, OverflowError):
                return self.send(400, {})
            if not lock.acquire(False):
                return self.send(409, {})
            job.update(id=name, state="running")
            threading.Thread(target=launch, args=(name, opts), daemon=True).start()
            self.send(202, job)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), UI)
    print(origin, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
