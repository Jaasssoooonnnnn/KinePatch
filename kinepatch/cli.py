"""KinePatch controller. All provider calls originate here, never inside Kimodo."""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .agent import SPEC, direct, english, validate
from .evaluate import clean, evidence, filmstrip, probe, save, score
from .program import POINTS
from .transport import Worker
from .view import movie, write
from .worker import CASES


def infer(args):
    start = time.monotonic()
    args.calls = []
    case = args.case
    if args.agent == "auto":
        args.agent = (
            "rules"
            if case or args.program
            else (
                "api"
                if os.getenv("KINEPATCH_BASE_URL")
                or os.getenv("OPENAI_API_KEY")
                or os.getenv("KINEPATCH_API_KEY")
                else "codex"
            )
        )
    visual = args.agent != "rules"
    if visual and (case or args.program):
        raise ValueError(
            "Use --prompt alone for zero-shot review. Presets and supplied programs run with --agent rules."
        )
    if args.tensor and (case or not args.program):
        raise ValueError("--tensor requires --prompt and --program")
    if args.strength is not None and not args.program:
        raise ValueError("--strength is for replaying a supplied program")
    if args.once and case:
        raise ValueError("Single intervention requires a new prompt")
    if args.out.exists():
        raise FileExistsError("Select a new run directory")
    if not case and not args.prompt.strip():
        raise ValueError("Prompt required")
    if args.agent == "api" and not args.model:
        raise ValueError("Specify --model or KINEPATCH_MODEL")
    if not case and args.agent == "rules" and not args.program:
        raise ValueError("New prompts require --agent codex, --agent api or --program")
    if not case and (visual or args.tensor):
        import importlib.util

        if not importlib.util.find_spec("torch"):
            raise RuntimeError("Install torch on the controller for tensor programs")
    if case:
        cfg = CASES[case].copy()
        args.prompt = cfg["prompt"]
        if args.seconds is not None:
            raise ValueError("Recipes have fixed durations")
    else:
        cfg = dict(
            prompt=english(args),
            frames=round((args.seconds if args.seconds is not None else 4) * 30),
            seed=107,
        )
    if not 30 <= cfg["frames"] <= 600:
        raise ValueError("Duration must be 1 to 20 seconds")
    held = json.loads(args.holdout.read_text(encoding="utf8")) if args.holdout else []
    if (
        not isinstance(held, list)
        or (args.holdout and not held)
        or not isinstance(args.tests, list)
    ):
        raise ValueError("Checks must be JSON arrays, with at least one for --holdout")
    for check in args.tests + held:
        probe(np.zeros((cfg["frames"], len(POINTS), 3)), check)
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg.update(
        samples=args.samples, preset=args.preset, bvh=not args.no_bvh, cache=args.cache
    )
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    (out / ".gitignore").write_text("*\n")
    record = dict(
        prompt=args.prompt,
        model_prompt=cfg["prompt"],
        frames=cfg["frames"],
        seed=cfg["seed"],
        samples=args.samples,
        recipe=case,
        agent=args.agent,
        preset=args.preset,
        rounds=[],
        mode="zero-shot" if visual else ("recipe" if case else "program"),
        calls=args.calls,
        model=args.model if visual else None,
        once=args.once,
        prompt_sha256=hashlib.sha256(SPEC.encode()).hexdigest() if visual else None,
        repair_budget=args.repairs,
        feedback=args.feedback if visual else None,
        round_budget=args.rounds,
        status="started",
    )
    save(out / "run.json", record)
    with Worker(args, out) as worker:
        info, data = worker.run({"action": "base", "config": cfg}, out)
        (out / "cache.private.txt").write_text(info.pop("cache"), encoding="utf8")
        record["base"] = info
        print("Baseline ready", info, flush=True)
        np.savez_compressed(out / "source.npz", **data)
        base = score(case, data, "base", args.tests)
        shown = list(dict.fromkeys([base["order"][0], base["order"][-1]]))
        path = out / "inspect.png"
        filmstrip(path, data, ["preview", "base"], shown)
        trials = []
        tests = args.tests

        def inspect(stage, ids, sheet, report, previous=None):
            ctx = clean(
                dict(
                    prompt=args.prompt,
                    english=cfg["prompt"],
                    frames=cfg["frames"],
                    stage=stage,
                    rounds_left=args.rounds
                    - len(record["rounds"])
                    - int(stage == "refine"),
                    shown=ids,
                    evidence=[evidence(data, stage, i) for i in ids],
                    report=report,
                    draft_checks=score(None, data, "draft", tests)
                    if stage == "refine"
                    else None,
                    initial_tests=tests,
                    previous=previous,
                )
            )
            save(sheet.with_suffix(".json"), ctx)
            response = direct(args, ctx, sheet, data)
            save(out / "calls.json", args.calls)
            return response

        if args.program:
            code = args.program.read_text(encoding="utf8")
            plan = validate(
                dict(
                    action="patch",
                    code=code,
                    tests=args.tests,
                    strength=args.strength if args.strength is not None else 1.0,
                ),
                data,
                tensor=args.tensor,
            )
        elif case:
            plan = dict(
                action="patch",
                reason="Apply calibrated recipe",
                code="",
                tests=[],
                strength=1,
            )
        else:
            plan = inspect("base", shown, path, base)
        tests = args.tests or plan["tests"]
        plan["tests"] = tests
        base = score(case, data, "base", tests)
        save(out / "scores.json", base)
        save(out / "plan.json", plan)
        status = "needs_review"
        accepted = None
        if plan["action"] != "patch":
            status = "baseline_accepted" if plan["action"] == "accept" else "rejected"
        else:
            limit = args.rounds if visual or case else 1
            for step in range(1, limit + 1):
                folder = out / f"round-{step}"
                folder.mkdir()
                save(folder / "plan.json", plan)
                (folder / "program.kp").write_text(plan["code"], encoding="utf8")
                preset = (
                    "reference" if step > 1 and args.agent == "rules" else args.preset
                )
                req = dict(
                    action="patch",
                    case=case,
                    code=plan["code"],
                    strength=plan["strength"],
                    preset=preset,
                )
                if "_prepared" in data:
                    req.update(data.pop("_prepared"))
                    req["code"] = ""
                req["once"] = args.once
                stats, arr = worker.run(req, folder)
                stats.pop("cache")
                data.update(arr)
                report = score(case, data, "refine", tests)
                if "preservation" in plan:
                    # A long hold can be valid. Keep it available for review.
                    audit = plan["preservation"]
                    for i, row in enumerate(report["rows"]):
                        row["preservation"] = {k: v[i] for k, v in audit.items()}
                        if (
                            max(
                                audit["hands_ik_fraction"][i],
                                audit["feet_ik_fraction"][i],
                            )
                            > 0.8
                        ):
                            row["review"] = True
                            row["review_reason"] = "Sustained bilateral IK"
                    report["flagged"] = sum(row["review"] for row in report["rows"])
                    report["order"].sort(key=lambda i: report["rows"][i]["review"])
                save(folder / "scores.json", report)
                np.savez_compressed(folder / "tracks.npz", **arr)
                ids = list(dict.fromkeys([report["order"][0], report["order"][-1]]))
                filmstrip(folder / "review.png", data, ["base", "draft", "refine"], ids)
                if args.agent == "rules":
                    ok = report["passed"] == args.samples and not report["flagged"]
                    review = {
                        "action": "accept" if ok else "retry",
                        "reason": "task checks and ground diagnostics",
                    }
                    if report["passed"] is None:
                        review["action"] = "unscored"
                else:
                    review = inspect("refine", ids, folder / "review.png", report, plan)

                pick = review.get("pick")
                if pick is None or report["rows"][pick]["passed"] is False:
                    pick = report["order"][0]
                    if (
                        review["action"] == "accept"
                        and review.get("pick") is not None
                        and review["pick"] != pick
                    ):
                        review["action"] = "conflict"
                save(folder / "decision.json", review)
                entry = dict(
                    step=step,
                    preset=preset,
                    plan=plan,
                    review=review,
                    stats=stats,
                    pick=pick,
                    passed=report["passed"],
                    flagged=report["flagged"],
                )
                record["rounds"].append(entry)
                save(out / "run.json", record)
                print(
                    "Round",
                    step,
                    "passes",
                    report["passed"],
                    "decision",
                    review["action"],
                    stats,
                    flush=True,
                )
                trials.append((report["passed"] or 0, -report["flagged"], step))
                if review["action"] == "accept" and not report["rows"][pick]["review"]:
                    accepted = step
                    status = (
                        "checks_passed" if args.agent == "rules" else "vlm_accepted"
                    )
                    break
                if review["action"] == "reject":
                    status = "rejected"
                    break
                if review["action"] == "patch":
                    plan = review
                elif review["action"] != "retry":
                    break
        chosen = accepted or (max(trials)[2] if trials else 0)
        if chosen:
            selected = out / f"round-{chosen}"
            with np.load(selected / "tracks.npz", allow_pickle=False) as chosen_data:
                data.update(chosen_data)
            pick = record["rounds"][chosen - 1]["pick"]
            for file in selected.glob("refine_*.bvh"):
                shutil.copyfile(file, out / file.name)
        else:
            pick = plan.get("pick")
            if pick is None:
                pick = base["order"][0]
            if base["rows"][pick]["review"] and status == "baseline_accepted":
                status = "needs_review"
            data.update(draft=data["preview"], refine=data["base"])
        record.update(
            status=status,
            pick=pick,
            selected_round=chosen,
            elapsed_s=time.monotonic() - start,
            repairs=len(list(out.rglob("*.error-*.json"))),
        )
        if visual:
            (out / "system.txt").write_text(SPEC, encoding="utf8")
    if args.holdout:
        # Evaluate after selection. Neither the actor nor the ranker sees these tests.
        metrics = {
            key: score(None, data, key, held)
            for key in ("preview", "base", "draft", "refine")
        }
        save(
            out / "holdout.json",
            dict(tests=held, chosen=chosen, pick=pick, metrics=metrics),
        )
    data.pop("p")
    data.pop("r")
    data.pop("_prepared", None)
    np.savez_compressed(out / "tracks.npz", **data)
    save(out / "run.json", record)
    write(out, data, record, args.template)
    if args.movie:
        movie(
            out / ("character.html" if args.template else "index.html"), cfg["frames"]
        )
    print(status, out / "index.html")
    return record


def main(argv=None):
    p = argparse.ArgumentParser(prog="kinepatch")
    cmds = p.add_subparsers(dest="command", required=True)
    cmds.add_parser("cases")
    studio = cmds.add_parser("studio")
    studio.add_argument("--dir", type=Path, default=Path("runs"))
    studio.add_argument("--port", type=int, default=8765)
    studio.add_argument("--agent", choices=["api", "codex"], default="codex")
    studio.add_argument("--model", default=os.getenv("KINEPATCH_MODEL"))
    studio.add_argument("--template", type=Path)
    studio.add_argument("--offline", action="store_true")
    viewer = cmds.add_parser("view")
    viewer.add_argument("folder", type=Path)
    run = cmds.add_parser("run")
    for item in (run, viewer):
        item.add_argument(
            "--template", type=Path, help="Trusted local four-stage character template"
        )
        item.add_argument("--movie", action="store_true")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("--case", choices=sorted(CASES))
    src.add_argument("--prompt")
    run.add_argument("--seconds", type=float)
    run.add_argument("--seed", type=int)
    run.add_argument(
        "--samples", type=int, choices=range(1, 33), default=16, metavar="N"
    )
    run.add_argument("--rounds", type=int, choices=[1, 2, 3], default=2)
    run.add_argument("--program", type=Path)
    run.add_argument("--strength", type=float, help="Replay the saved plan's strength")
    run.add_argument(
        "--repairs",
        type=int,
        choices=range(4),
        default=2,
        help="Repair attempts per model decision",
    )
    run.add_argument(
        "--once",
        action="store_true",
        help="Edit once at step 65 without subsequent re-anchoring",
    )
    run.add_argument(
        "--tensor", action="store_true", help="Replay a local tensor program"
    )
    run.add_argument("--tests", type=json.loads, default=[])
    run.add_argument(
        "--holdout", type=Path, help="Score hidden checks after candidate selection"
    )
    run.add_argument(
        "--feedback",
        choices=["visual", "metrics"],
        default="visual",
        help="Withhold images for the metrics-only ablation",
    )
    run.add_argument(
        "--agent", choices=["auto", "api", "codex", "rules"], default="auto"
    )
    run.add_argument("--model", default=os.getenv("KINEPATCH_MODEL"))
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--no-bvh", action="store_true")
    run.add_argument("--cache", help="Existing worker cache path")
    run.add_argument(
        "--preset", choices=["fast", "draft", "dense", "reference"], default="fast"
    )
    run.add_argument("--ssh", default=os.getenv("KINEPATCH_SSH"))
    run.add_argument("--wsl", default=os.getenv("KINEPATCH_WSL"))
    run.add_argument("--project", default=os.getenv("KINEPATCH_PROJECT", "."))
    run.add_argument("--python", default=os.getenv("KINEPATCH_PYTHON", "python"))
    run.add_argument("--offline", action="store_true")
    args = p.parse_args(argv)
    if args.command == "studio":
        from .studio import serve

        serve(args)
    elif args.command == "cases":
        for key, c in CASES.items():
            print(key, c["frames"] / 30, c["prompt"])
    elif args.command == "view":
        record = json.loads((args.folder / "run.json").read_text(encoding="utf8"))
        with np.load(args.folder / "tracks.npz", allow_pickle=False) as data:
            write(args.folder, data, record, args.template)
        if args.movie:
            movie(
                args.folder / ("character.html" if args.template else "index.html"),
                record["frames"],
            )
    else:
        infer(args)
