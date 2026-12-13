import json

import pytest
from test_program import pose

from kinepatch import agent, cli
from kinepatch.program import COMPACT


def test_review_rewinds_and_retains_original_checks(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    p, r = pose()
    q = p[:, :, COMPACT].copy()
    q[:, :, [23, 27], 1] = 0.02
    history = []

    class Replay:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def run(self, req, folder):
            history.append(req)
            if req["action"] == "base":
                return {"cache": "opaque"}, dict(base=q, preview=q, p=p, r=r)
            result = q.copy()
            if len(history) == 2:
                result[1, :, 0, 1] += 0.5
            return {"cache": "opaque"}, dict(refine=result, draft=q)

    check = ["Hips", "World", "y", "max", 0.95, 1.05, 0, 60]
    answers = iter(
        [
            dict(action="patch", code="import os"),
            dict(action="patch", code="move(0,.1,0)", tests=[check]),
            # A revision can refer to the failed sample that motivated it.
            dict(action="patch", code="move(0,.2,0)", pick=1),
            dict(action="accept"),
        ]
    )

    def fake(args, text, image):
        assert image.read_bytes().startswith(b"\x89PNG")
        assert "1.234567" not in text and "active_recipe" not in text
        if "import os" in text:
            assert "Unsupported statement" in text
        if "refine" in image.name or "review" in image.name:
            assert '"draft_checks": {' in text
        return next(answers)

    monkeypatch.setattr(cli, "Worker", Replay)
    monkeypatch.setattr(agent, "ask", fake)
    out = tmp_path / "trial"
    hidden = tmp_path / "private.json"
    hidden.write_text(
        json.dumps([["LeftToeBase", "World", "y", "min", 1.234567, 2, 0, 60]])
    )
    cli.main(
        [
            "run",
            "--prompt",
            "try </script>",
            "--samples",
            "2",
            "--seconds",
            "2",
            "--agent",
            "api",
            "--model",
            "test-only",
            "--holdout",
            str(hidden),
            "--out",
            str(out),
        ]
    )
    report = json.loads((out / "run.json").read_text(encoding="utf8"))
    assert len(history) == 3 and history[-1]["code"] == ""
    assert history[1]["target"] != history[2]["target"]
    assert report["repairs"] == 1
    assert report["mode"] == "zero-shot"
    assert report["rounds"][-1]["plan"]["code"] == "move(0,.2,0)"
    assert report["selected_round"] == 2 and report["status"] == "vlm_accepted"
    assert (
        json.loads((out / "holdout.json").read_text())["metrics"]["refine"]["passed"]
        == 0
    )
    assert "try </script>" not in (out / "index.html").read_text(encoding="utf8")
    assert json.loads((out / "round-2" / "scores.json").read_text())["passed"] == 2
    assert report["rounds"][0]["plan"]["preservation"]["source_coverage"] == [1, 1]
    assert report["rounds"][0]["review"]["action"] == "patch"
    assert report["rounds"][0]["passed"] == 1


def test_collapsed_proposal_is_repaired_before_sampling(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    p, r = pose()
    data = dict(p=p, r=r, preview=p[:, :, COMPACT])
    replies = iter(["retime(0*t)", 'rotate("Chest","y",5*pulse(20,5))'])

    def answer(args, text, image):
        if "Repair this failed" in text:
            assert "Source collapse" in text
            assert "_prepared" not in data
        return dict(action="patch", code=next(replies))

    monkeypatch.setattr(agent, "ask", answer)
    from types import SimpleNamespace

    args = SimpleNamespace(repairs=1, feedback="visual")
    ctx = dict(stage="base", shown=[0], initial_tests=[], rounds_left=2)
    plan = agent.direct(args, ctx, tmp_path / "inspect.png", data)
    assert plan["action"] == "patch" and "_prepared" in data
    assert plan["preservation"]["source_coverage"] == [1, 1]
    assert "Source collapse" in (tmp_path / "inspect.error-1.json").read_text()


def test_count_units_checked_before_freezing_agent_tests(tmp_path, monkeypatch):
    from types import SimpleNamespace

    p, r = pose()
    data = dict(p=p, r=r, preview=p[:, :, COMPACT])
    args = SimpleNamespace(repairs=1, feedback="visual")
    ctx = dict(stage="base", shown=[0], initial_tests=[], rounds_left=2)
    test = ["LeftHand", "World", "y", "peaks", 1.8, 2.1, 0, 60]

    def answer(args, text, image):
        if "Repair this failed" in text:
            assert "Use max or min for metres" in text
            return dict(action="reject")
        return dict(action="patch", code="move(0,.1,0)", tests=[test])

    monkeypatch.setattr(agent, "ask", answer)
    result = agent.direct(args, ctx, tmp_path / "inspect.png", data)
    assert result["action"] == "reject"
    assert (tmp_path / "inspect.error-1.json").is_file()
    assert "_prepared" not in data
