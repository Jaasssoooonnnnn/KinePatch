"""Portable viewer, optional personal character template and video rendering."""

import base64
import json
import os
import pkgutil
import re
import subprocess
from pathlib import Path

import numpy as np

STAGES = ("base", "refine", "preview", "draft")


def labels(p):
    delta = np.linalg.norm(p[-1, 0, [0, 2]] - p[0, 0, [0, 2]])
    ankle = p[:, [22, 26], 1].min(1).max()
    return [
        ["Travel", f"{delta:.2f} m"],
        ["Peak ankle height", f"{ankle:.2f} m"],
        ["Final hip height", f"{p[-1, 0, 1]:.2f} m"],
    ]


def enc(a):
    return base64.b64encode(a.tobytes()).decode()


def write(out, tracks, record, template=None):
    b, n = tracks["base"].shape[:2]
    pick = record["pick"]
    payload = dict(
        samples=b,
        frames=n,
        pick=pick,
        prompt=record["prompt"],
        state=record["status"],
        record=record,
        tracks=[enc(tracks[k][:, :, :28].astype("<f4")) for k in STAGES],
        stats=[
            ["   ·   ".join(a + " " + v for a, v in labels(q)) for q in tracks[k]]
            for k in STAGES
        ],
    )
    html = pkgutil.get_data(__package__, "view.tpl").decode()
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    (out / "index.html").write_text(html.replace("__DATA__", raw), encoding="utf8")
    if template:
        # Only load a trusted, locally supplied template; it already contains JS and a model.
        src = Path(template).read_text(encoding="utf8")
        pre, rest = src.split("const db=", 1)
        post = rest.split(", $=s=>", 1)[1]
        if "n=120,id=4" not in post or "const taskNames={kip:" not in post:
            raise ValueError("Expected the four-stage KipUp viewer template")
        entries = []
        for key in STAGES:
            p = tracks[key]
            root = p[:, :, :1].copy()
            root[..., 1] = 0
            entries.append(
                dict(
                    n=n,
                    p=enc(np.rint((p - root) * 10000).astype("<i2")),
                    path=enc(np.rint(root[..., ::2] * 1000).astype("<i4")),
                    lines=[labels(q) for q in p],
                    events=[
                        np.linspace(0, n - 1, 7).round().astype(int).tolist() for _ in p
                    ],
                )
            )
        post = (
            post.replace("n=120,id=4", f"n={n},id={pick}")
            .replace("i<16;i++)$('sample')", f"i<{b};i++)$('sample')")
            .replace("(v+16)%16", f"(v+{b})%{b}")
        )
        post = re.sub(
            r"btn[.]textContent=\[.*?\]\[j\]",
            "btn.textContent=(u/30).toFixed(2)+' s'",
            post,
        )
        post = post.replace(
            "mix(0)*.15+b.P[0]*.85,oz=mix(2)*.15+b.P[2]*.85+13", "mix(0),oz=mix(2)"
        )
        # Replace the legacy template UI, keeping its renderer, imports, and embedded assets.
        body = (
            pkgutil.get_data(__package__, "character.tpl")
            .decode()
            .replace("__SECONDS__", f"{n / 30:g}")
        )
        head, tail = pre.split("<main>", 1)
        head = re.sub(
            r"<title>.*?</title>", "<title>KinePatch · Motion review</title>", head
        )
        head = re.sub(r'<html lang="[^"]*">', '<html lang="en">', head)
        head = head.replace(
            "</style>",
            "nav{flex-wrap:wrap}.tabs{max-width:100%}#play{width:auto;min-width:68px}.opts{row-gap:6px}.labels small{display:none}@media(max-width:700px){.opts{display:flex}.opts label{flex-wrap:wrap}} </style>",
        )
        pre = head + "<main>" + body + "</main>" + tail.split("</main>", 1)[1]
        replacements = {
            "const taskNames=": "const taskNames={kip:'Motion review'}",
            "const notes=": "const notes={kip:'Source measurements · IK and smoothing affect the preview only.'}",
            "$('message').textContent=visible?": " $('message').textContent=visible?'SOMA-RP v1.2  /  369 channels  /  DDIM':rig?'Source skeleton':'Mannequin'",
            "console.error(e);$('who')": " console.error(e);$('who').value='simple';stateUI();$('message').textContent='Character unavailable. Showing mannequin.'",
            "$('lab'+i).innerHTML=": " $('lab'+i).textContent=['Baseline','Patched','Step 65 prediction','Patch draft'][idx]",
            "for(let i=0;i<"
            + str(b)
            + ";i++)$('sample')": f"for(let i=0;i<{b};i++)$('sample').add(new Option('Sample #'+String(i).padStart(2,'0'),i))",
            "function play(v)": "function play(v){playing=v;$('play').textContent=v?'Pause':'Play'}",
            "document.onfullscreenchange=": "document.onfullscreenchange=()=>{$('full').textContent=document.fullscreenElement?'Exit full screen':'Full screen'}",
            "$('hint').textContent=": "$('hint').textContent=web?'':'Compatibility view'",
        }
        post = "\n".join(
            next(
                (v for k, v in replacements.items() if line.strip().startswith(k)), line
            )
            for line in post.splitlines()
        )
        page = (
            pre
            + "const db="
            + json.dumps({"kip": entries}, separators=(",", ":"))
            + ", $=s=>"
            + post
        )
        (out / "character.html").write_text(page, encoding="utf8")


def movie(page, frames):
    import imageio_ffmpeg
    from playwright.sync_api import sync_playwright

    ff = os.environ.get("KINEPATCH_FFMPEG") or imageio_ffmpeg.get_ffmpeg_exe()
    with sync_playwright() as pl:
        browser = pl.chromium.launch(
            headless=True,
            executable_path=os.getenv("KINEPATCH_CHROME"),
            args=["--enable-unsafe-swiftshader"],
        )
        p = browser.new_page(viewport={"width": 1280, "height": 800})
        p.goto(page.resolve().as_uri())
        if page.name == "character.html":
            p.wait_for_function(
                "document.querySelector('#message').textContent.includes('369')"
            )
        p.wait_for_selector("#seek")
        with subprocess.Popen(
            [
                ff,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-framerate",
                "30",
                "-vcodec",
                "mjpeg",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
                str(page.with_suffix(".mp4")),
            ],
            stdin=subprocess.PIPE,
        ) as video:
            for i in range(frames):
                p.locator("#seek").evaluate(
                    """async (s,j)=>{s.value=j;s.dispatchEvent(new Event('input'));await new Promise(requestAnimationFrame)}""",
                    i,
                )
                video.stdin.write(p.screenshot(type="jpeg", quality=92))
        if video.returncode:
            raise RuntimeError("Video encoder failed")
        browser.close()
