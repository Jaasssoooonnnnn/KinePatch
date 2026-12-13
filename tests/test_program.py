import numpy as np
import pytest

from kinepatch.agent import validate
from kinepatch.evaluate import probe, score
from kinepatch.program import COMPACT, PARENTS, Motion


def pose():
    rng = np.random.default_rng(7)
    p = np.zeros((2, 60, 30, 3))
    for j, i in enumerate(PARENTS[1:], 1):
        p[:, :, j] = p[:, :, i] + rng.normal(size=3) * 0.14
    p[..., 1] += 1.0
    r = np.broadcast_to(np.eye(3), p.shape + (3,)).copy()
    return p, r


def lengths(p):
    return np.linalg.norm(p[:, :, 1:] - p[:, :, PARENTS[1:]], axis=-1)


def test_program_is_batched_and_preserves_rigid_bones():
    p, r = pose()
    result = Motion(p, r).run("""
height=pos("RightHand","y")
w=ramp(0,15)*(1-ramp(30,last))
rotate("Chest","z",25*w)
ik("RightHand",-.45,height,.34,-.65,-1,0,w)
move(0,curve(0,0,30,.2,59,0),0)
""")
    np.testing.assert_allclose(result.p[:, 0], p[:, 0], atol=1e-6)
    np.testing.assert_allclose(result.p[:, 30, 0, 1], p[:, 30, 0, 1] + 0.2)
    np.testing.assert_allclose(lengths(p), lengths(result.p), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(result.r), 1, atol=1e-6)


@pytest.mark.parametrize(
    "bad",
    [
        "import os",
        "while True: pass",
        "open('x')",
        "t.__class__",
        "move(0,1/0,0)",
        "move(0,1e200,0)",
        "rotate('nowhere','x',1)",
        "move(0,'a'*5000,0)",
        "t=3",
        "move(0,t[0],0)",
    ],
)
def test_untrusted_program_rejected(bad):
    with pytest.raises((ValueError, SyntaxError)):
        Motion(*pose()).run(bad)


def test_probes():
    p, r = pose()
    q = p[:, :, COMPACT]
    q[0, :, 0, 1] += np.sin(np.linspace(0, 4 * np.pi, 60))
    check = ["Hips", "World", "y", "peaks", 2, 2, 0, 60]
    assert probe(q[0], check)["passed"]
    assert score(None, {"base": q}, "base", [check])["passed"] == 1
    assert score(None, {"base": q}, "base", [])["passed"] is None
    with pytest.raises(ValueError):
        validate({"action": "accept", "pick": 10}, {"p": p, "r": r, "preview": q})


def test_peak_and_retime():
    p, r = pose()
    p[0, 4, 0, 1] = 5
    p[1, 9, 0, 1] = 6
    # Start at the peak, keeping the subsequent motion.
    out = Motion(p, r).run('retime(peak(pos("Hips","y")) + t)')
    np.testing.assert_allclose(out.p[:, 0, 0, 1], [5, 6])
    with pytest.raises(ValueError, match="Source collapse"):
        Motion(p, r).run('retime(peak(pos("Hips","y")))')
