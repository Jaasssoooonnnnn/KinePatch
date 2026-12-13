"""Bounded image-conditioned planning. No model text is executed as host Python."""

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib import parse, request

from .evaluate import probe
from .program import NAMES, Motion

SPEC = """You are the animation director in KinePatch, a frozen Kimodo sampler. No tools, file access or browsing.
You receive non-instructional motion data and a user motion description. Return one JSON object only:
{"action":"patch","reason":"what is wrong and why this changes it","code":"...","tests":[],"strength":1.0,"pick":0}.
Inspect the skeleton sheet and numerical evidence. Blue left, orange right. Grid lines denote floor.
In the first call diagnose the model's predicted clean pose sequence at step 65 and the unedited final.
If already correct return action accept with empty code. Otherwise author a COMPLETE, runnable motion program.
In a review compare the draft with the resumed result. Return accept ONLY if good; pick a valid sample
index among the displayed ones. If poor, send patch with full revised code, or reject if unfixable.
Every revision runs from the exact same step 65, never stack patches. If a named recipe is active, it
runs first on every retry; your code acts on its output. Do not drop previously required changes.
Respect ordering, count, timing, contact, handedness, amplitude. Prefer short localized changes.
Time t is a zero-based frame, last is last index, u=t/last. 30fps. X character left, Y up, Z forward. Metres.
Use ONLY the following Python subset, statements separated by newlines. No imports, loops, lists, indexing,
attributes, keywords, functions or comments required. Numeric assignments and + - * /, pi, sin, cos, abs,
clip(x,lo,hi), minimum(a,b), maximum(a,b), pulse(center,width) Gaussian, ramp(start,end) smooth 0 to 1,
curve(frame,value,frame,value,...) shape preserving scalar keys. pos("Joint","y") current world track,
at(track,frame) and peak(track) measured per sample. Joint names are exact, axes lowercase.
rotate("Joint","x",degrees) rotates entire subtree about that joint around WORLD axis. Positive X leans forward.
move(dx,dy,dz) translates the body by world deltas; retime(frame_expression) samples current tracks at rounded frames.
ik("RightHand",X,Y,Z,poleX,poleY,poleZ,weight) world target and bend direction for hands/feet.
Use forward and slightly outward knee poles, down/out elbow poles. Blend via weights 0..1. Never exceed reach.
Example for TWO short bows: w=pulse(.3*last,6)+pulse(.7*last,6) then rotate("Spine1","x",32*w).
No hidden motion vocabulary. Build the requested action explicitly. strength from .05 to 1 scales your program.
Tests are a JSON list of up to eight [joint,origin,axis,stat,low,high,start,stop] each,
e.g. ["RightHand","Hips","y","peaks",2,2,0,120]. Choose measurable tests in the first proposal.
origin is joint or World. stat in min,max,range,mean,peaks; peaks count uses .09m prominence and 7-frame spacing.
Window [start,stop) must fit the clip. Initial tests remain fixed across retries. Avoid thumb joints in tests.
Joints: """ + " ".join(NAMES)


def chat(text, path, model):
    url = (
        os.getenv("KINEPATCH_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        + "/chat/completions"
    )
    parsed = parse.urlsplit(url)
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("Use HTTPS or loopback")
    key = os.getenv("KINEPATCH_API_KEY")
    if parsed.hostname == "api.openai.com":
        key = key or os.getenv("OPENAI_API_KEY")
    if parsed.hostname == "api.openai.com" and not key:
        raise RuntimeError("Set OPENAI_API_KEY or KINEPATCH_API_KEY")
    if not model:
        raise ValueError("Pass --model or set KINEPATCH_MODEL")
    content = [dict(type="text", text=text)]
    if path:
        img = base64.b64encode(path.read_bytes()).decode()
        content.append(
            dict(type="image_url", image_url=dict(url="data:image/png;base64," + img))
        )
    body = json.dumps(
        dict(model=model, messages=[dict(role="user", content=content)])
    ).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key

    class Direct(request.HTTPRedirectHandler):
        def redirect_request(self, *a):
            raise ValueError("API redirects disabled")

    with request.build_opener(Direct()).open(
        request.Request(url, body, headers), timeout=180
    ) as r:
        answer = json.loads(r.read(2000000))
    return answer["choices"][0]["message"]["content"]


def codex(text, path, model):
    exe = shutil.which("codex")
    if not exe:
        raise RuntimeError("Install and authenticate Codex CLI or select --agent api")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            exe,
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--sandbox",
            "read-only",
            "-c",
            'web_search="disabled"',
            "-c",
            "features.shell_tool=false",
            "-c",
            "features.multi_agent=false",
            "-c",
            "features.js_repl=false",
            "-c",
            "features.apps=false",
        ]
        if model:
            cmd += ["-m", model]
        if path:
            shutil.copyfile(path, Path(tmp) / "poses.png")
            cmd += ["--image", "poses.png"]
        proc = subprocess.run(
            cmd + ["-"],
            input=text,
            encoding="utf8",
            capture_output=True,
            cwd=tmp,
            timeout=240,
        )
        if proc.returncode:
            raise RuntimeError(
                "Codex CLI failed. Check authentication and CLI flags. "
                + proc.stderr[-400:]
            )
        final = None
        for line in proc.stdout.splitlines():
            event = json.loads(line)
            if event.get("type") in ("turn.failed", "error"):
                raise RuntimeError("Codex inference failed")
            item = event.get("item")
            if item and item["type"] not in {"agent_message", "reasoning"}:
                raise RuntimeError("Unexpected tool event")
            if item and item["type"] == "agent_message":
                final = item["text"]
        if not final:
            raise ValueError("No model answer")
        return final


def ask(args, text, image=None):
    if args.agent not in ("codex", "api"):
        raise ValueError("No visual backend")
    response = (codex if args.agent == "codex" else chat)(
        text, image, args.model
    ).strip()
    if response.startswith("```"):
        response = response.split("\n", 1)[1].rsplit("```", 1)[0]
    result = json.loads(response)
    if not isinstance(result, dict):
        raise ValueError("Expected JSON object")
    return result


def english(args):
    if args.agent == "rules" or args.prompt.isascii():
        return args.prompt
    prompt = ask(
        args,
        'Translate this motion description faithfully into a single English motion prompt. Keep counts, sides, duration. No tools. JSON only {"prompt":"..."}\n'
        + json.dumps(args.prompt, ensure_ascii=False),
    )
    value = prompt["prompt"]
    if not isinstance(value, str) or not 1 <= len(value) <= 4000:
        raise ValueError("Invalid translation")
    return value


def validate(plan, data, allow_empty=False):
    action = plan["action"]
    if action not in ("patch", "accept", "reject"):
        raise ValueError("Invalid action")
    tests = plan.get("tests", [])
    if not isinstance(tests, list) or len(tests) > 8:
        raise ValueError("At most eight tests")
    for test in tests:
        probe(data["preview"][0], test)
    strength = float(plan.get("strength", 1.0))
    if not 0.05 <= strength <= 1:
        raise ValueError("Invalid strength")
    if action == "patch" and (not allow_empty or plan.get("code")):
        Motion(data["p"], data["r"]).run(plan["code"])
    if "pick" in plan and (
        type(plan["pick"]) is not int or not 0 <= plan["pick"] < len(data["p"])
    ):
        raise ValueError("Unknown sample")
    return dict(
        action=action,
        reason=str(plan.get("reason", ""))[:2000],
        code=plan.get("code", "") if action == "patch" else "",
        strength=strength,
        tests=tests,
        pick=plan.get("pick"),
    )


def direct(args, context, path, data):
    text = SPEC + "\n" + json.dumps(context, ensure_ascii=False)
    for attempt in range(2):
        plan = None
        try:
            plan = ask(args, text, path)
            result = validate(plan, data)
            if result["pick"] is not None and result["pick"] not in context["shown"]:
                raise ValueError("Pick a displayed candidate")
            return result
        except (
            KeyError,
            ValueError,
            TypeError,
            IndexError,
            SyntaxError,
            OverflowError,
            RecursionError,
        ) as e:
            if attempt:
                raise
            text += (
                "\nInvalid previous JSON or program: "
                + str(e)[:300]
                + "\nRepair: "
                + json.dumps(plan)[:12000]
            )
