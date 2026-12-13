import json

from test_program import pose

from kinepatch import agent, cli
from kinepatch.program import COMPACT


def test_review_rewinds_and_retains_original_checks(tmp_path, monkeypatch):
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
            return {"cache": "opaque"}, dict(refine=q, draft=q)

    check = ["Hips", "World", "y", "max", 0.95, 1.05, 0, 60]
    answers = iter(
        [
            dict(action="patch", code="import os"),
            dict(action="patch", code="move(0,.1,0)", tests=[check]),
            dict(action="patch", code="move(0,.2,0)"),
            dict(action="accept"),
        ]
    )

    def fake(args, text, image):
        assert image.read_bytes().startswith(b"\x89PNG")
        return next(answers)

    monkeypatch.setattr(cli, "Worker", Replay)
    monkeypatch.setattr(agent, "ask", fake)
    out = tmp_path / "trial"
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
            "--out",
            str(out),
        ]
    )
    report = json.loads((out / "run.json").read_text(encoding="utf8"))
    assert len(history) == 3 and history[-1]["code"] == "move(0,.2,0)"
    assert report["selected_round"] == 2 and report["status"] == "vlm_accepted"
    assert "try </script>" not in (out / "index.html").read_text(encoding="utf8")
    assert json.loads((out / "round-2" / "scores.json").read_text())["passed"] == 2
