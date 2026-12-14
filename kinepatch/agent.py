"""Bounded image-conditioned planning. No model text is executed as host Python."""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib import parse, request

from .evaluate import probe, save
from .program import NAMES, Motion
from .runtime import prepare

PRINCIPLES = """Preserve the model's moving pose sequence. Diagnose gaps and apply the smallest effective corrections around measured events.
Reuse moving intervals for timing and repetition. Never freeze the source to author a new animation or script whole-body trajectories.
Check sequence, contact, drift, balance and follow-through from each requested boundary. Review the draft and refinement across samples.
Prefer natural motion over speed. Preserve the source even when only part of the request is achievable."""
INTERFACE = """Read only the supplied motion data. No tools, browsing or files. Return one JSON object.
action: at stage base, use "accept" only for a displayed baseline that satisfies the full request and passes review.
Otherwise use "patch" for the most important correctable gap, even if the full action seems out of reach.
At stage refine, compare baseline, draft and resumed motion. Use "accept", "patch" or "reject".
Reserve rejection for an inadequate sampled edit. If rounds_left is zero, only accept or reject.
reason: short evidence-based diagnosis. pick: displayed sample index.
For patch, supply code (full replacement string), strength (0.05 to 1), tests (list).
Strength blends the target with the source. Use 1 for an exact time remapping. Lower values mix the two timelines.
In reason, identify the predicted motion you retain and the events you change. Keep unaffected joints and frames free.
Time maps are traced to the original prediction. Source collapse and sustained large edits to all limbs trigger repair.
Sustained bilateral IK requires review. Constrain only the relevant contacts and retain free swings.
Accept only a displayed candidate satisfying the request. Every revision restarts from the same prediction. Never stack patches.
Use one program for the batch. No per-sample IDs. Preserve tests. Blue left, orange right.
slide_mm measures frame-to-frame toe motion. ankle_excursion_mm is maximum horizontal travel from frame zero per foot.
jerk95_mm measures the upper tail of third differences. Check poor samples even when counts pass.
Units: metres, degrees, frames at 30 Hz. Y up, initially X left and Z forward.
heading() returns facing in degrees about world Y, wrapped to [-180,180]. support() gives 1 during upright two-foot contact, 0 otherwise.
support_windows lists [first frame,last frame,entry heading,exit heading] per two-foot interval. Evaluate sequence order and requested angle from the first relevant contact, including any extra recovery steps.
Write a script of assignments and standalone motion commands. End with a command, without a top-level return.
Only helper functions use a final return. Bounded for loops (range up to 32), arithmetic and comparisons are allowed.
No imports, attributes except torch calls, indexing, strings except joint and axis names, or tensor methods.
t is B by T, u=t/last, last is final frame index, pi. Scalars broadcast. Allowed torch operations:
sin cos abs tanh sigmoid exp sqrt log floor ceil round sign relu zeros_like ones_like minimum maximum
atan2 where clamp roll, and time reductions mean sum amin amax argmin argmax cumsum (dim=1, keepdim=True).
pos(joint,axis), at(track,frame), peak(track) returns argmax, ramp(start,end), pulse(center,width),
curve(frame0,value0,frame1,value1,...) evaluates on t automatically. Supply only scalar pairs in increasing frame order.
Use quoted joint names and quoted axes ("x", "y", "z") for pos and all motion commands.
Standalone commands:
rotate(joint,axis,degrees) rotates a subtree in world space. move(dx,dy,dz) adds root displacement.
ik(hand_or_foot,x,y,z,pole_x,pole_y,pole_z,weight) targets a world position with a bend direction.
retime(source_frames) interpolates the current pose sequence. smooth(track,sigma_frames) filters a numeric track.
plant(hand_or_foot,start,stop) applies IK for stationary contact over [start,stop) after other edits.
Tests: at most eight arrays of
[joint,reference joint or World,axis,stat,low,high,start,stop]. Half-open windows within the clip.
min, max, mean and range are measured in metres. Use max for height.
peaks and valleys count events within [start,stop). Supply whole-number count limits.
For a total count use the entire clip. For a subinterval count only events in that window.
Extrema prominence 0.09 m, separation 7 frames. No thumbs in tests.
Joints: """ + " ".join(NAMES)
SPEC = PRINCIPLES + "\n" + INTERFACE


def chat(text, path, model, usage):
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
    usage.update(answer.get("usage") or {})
    return answer["choices"][0]["message"]["content"]


def codex(text, path, model, usage):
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
            "-c",
            "features.memories=false",
            "-c",
            "features.skill_search=false",
            "-c",
            "features.plugins=false",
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
            if event.get("type") == "turn.completed":
                usage.update(event.get("usage") or {})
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
    usage = {}
    start = time.monotonic()
    try:
        response = (codex if args.agent == "codex" else chat)(
            text, image, args.model, usage
        ).strip()
    finally:
        if hasattr(args, "calls"):
            args.calls.append(
                dict(
                    seconds=time.monotonic() - start,
                    usage=usage or None,
                    prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    image_sha256=hashlib.sha256(image.read_bytes()).hexdigest()
                    if image
                    else None,
                )
            )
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


def validate(plan, data, tensor=False):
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

    if "pick" in plan and (
        type(plan["pick"]) is not int or not 0 <= plan["pick"] < len(data["p"])
    ):
        raise ValueError("Unknown sample")
    audit = {}
    if action == "patch":
        if tensor:
            data["_prepared"] = prepare(plan["code"], data, audit=audit)
        else:
            audit = Motion(data["p"], data["r"]).run(plan["code"]).preservation
    return dict(
        **({"preservation": audit} if audit else {}),
        action=action,
        reason=str(plan.get("reason", ""))[:2000],
        code=plan.get("code", "") if action == "patch" else "",
        strength=strength,
        tests=tests,
        pick=plan.get("pick"),
    )


def direct(args, context, path, data):
    """Repairs re-use the current image. They do not consume a diffusion round."""
    text = SPEC + "\n" + json.dumps(context, ensure_ascii=False)
    baseline = context["stage"] == "base"
    patch_required = False
    for attempt in range(args.repairs + 1):
        plan = None
        data.pop("_prepared", None)
        try:
            plan = ask(args, text, path if args.feedback == "visual" else None)
            # A repair cannot bypass a required trial by accepting the same baseline.
            action = plan.get("action")
            if baseline and action in ("patch", "reject"):
                patch_required = True
            if patch_required and action != "patch":
                raise ValueError(
                    "A local patch must run before rejection. Return action "
                    "patch targeting one measured gap, even if other gaps remain."
                )
            if context["stage"] == "refine" or context["initial_tests"]:
                plan["tests"] = context["initial_tests"]
            elif plan.get("action") == "patch":
                # Catch unit confusion before the agent's original checks are frozen.
                for test in plan.get("tests", []):
                    if (
                        isinstance(test, list)
                        and len(test) == 8
                        and test[3] in ("peaks", "valleys")
                    ):
                        if not all(
                            isinstance(v, (int, float))
                            and v >= 0
                            and float(v).is_integer()
                            for v in test[4:6]
                        ):
                            raise ValueError(
                                "peaks and valleys count events in the selected window. "
                                "Use nonnegative integer bounds. Use max or min for metres."
                            )
            if context["rounds_left"] == 0 and plan.get("action") == "patch":
                return dict(
                    action="budget",
                    reason=str(plan.get("reason", ""))[:2000],
                    tests=context["initial_tests"],
                    pick=None,
                )
            if plan.get("pick") is not None and plan["pick"] not in context["shown"]:
                raise ValueError("Pick a displayed candidate")
            result = validate(plan, data, tensor=True)
            if result["action"] == "accept":
                chosen = plan.get("pick", context["shown"][0])
                if baseline:
                    failed = context["report"]["rows"][chosen]["review"] or any(
                        not probe(data["base"][chosen], test)["passed"]
                        for test in result["tests"]
                    )
                    if failed:
                        patch_required = True
                        raise ValueError(
                            "The baseline failed checks. Return a local patch "
                            "for the failed event and preserve the rest of the motion."
                        )
                    result["pick"] = chosen
                elif context["report"]["rows"][chosen]["review"]:
                    raise ValueError(
                        "Candidate failed checks. Revise the code, choose a passing displayed candidate, or reject."
                    )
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
            error = str(e)[:350]
            save(
                path.with_suffix(f".error-{attempt + 1}.json"),
                dict(error=error, proposal=plan),
            )
            if attempt >= args.repairs:
                return dict(
                    action="budget",
                    reason="Repair budget exhausted: " + error,
                    tests=context["initial_tests"],
                    pick=None,
                )
            text = (
                SPEC
                + "\n"
                + json.dumps(context, ensure_ascii=False)
                + "\nRepair this failed proposal. Return a complete corrected program.\n"
                + json.dumps(dict(error=error, proposal=plan))[:16000]
            )
