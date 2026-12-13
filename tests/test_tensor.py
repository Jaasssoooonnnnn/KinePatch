import numpy as np
import pytest
from test_program import lengths, pose

from kinepatch.agent import PRINCIPLES, SPEC
from kinepatch.runtime import ProgramError, prepare, unpack
from kinepatch.worker import CASES


def test_no_demonstrations():
    assert len(PRINCIPLES.split()) < 80
    for case in CASES.values():
        assert case["prompt"] not in SPEC
    assert "example" not in SPEC.lower()
    assert "bow" not in SPEC.lower()


def test_tensor_algorithm():
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    p, r = pose()
    m = Controller(p, r).run("""
def blend(x):
    y=torch.clamp(x,0,1)
    return y*y*(3-2*y)
for j in range(2):
    a=torch.sin(t*pi/last)
    move(0,blend(a)*0.1,0)
rotate("Chest","y",20*torch.where(t>30,1,0))
retime(0.98*t)
""")
    np.testing.assert_allclose(lengths(m.p), lengths(p), atol=1e-6)
    assert np.allclose(m.p[:, 30, 0, 1], 1.2, atol=0.002)
    assert np.isfinite(m.r).all()


@pytest.mark.parametrize(
    "bad",
    [
        "torch.load('foo')",
        "import sys",
        "x = t.device",
        "for i in range(99):\n    move(0,0,1)",
        "move(0,torch.sqrt(-t),0)",
        "move(0,1e300,0)",
        "f = torch.empty(300000)",
        "def f(x):\n    return f(x)\nmove(0,f(t),0)",
    ],
)
def test_invalid_programs(bad):
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    with pytest.raises(ValueError):
        Controller(*pose()).run(bad)


def test_only_numeric_targets_cross_the_boundary():
    pytest.importorskip("torch")
    p, r = pose()
    data = dict(p=p, r=r)
    obj = prepare("move(0,0,0.1*torch.sin(t))", data)
    assert set(obj) == {"lock", "target"} and obj["lock"]
    a, b = unpack(obj["target"], 2, 60)
    np.testing.assert_allclose(a, r)
    np.testing.assert_allclose(
        b[:, :, 2], 0.1 * np.sin(np.arange(60))[None, :].repeat(2, axis=0), atol=1e-6
    )
    with pytest.raises(ProgramError):
        unpack(obj["target"], 1, 60)


def test_contact_interval_and_smoothing():
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    p, r = pose()
    p[:, :, :, 0] += np.linspace(0, 0.01, 60)[None, :, None]
    result = Controller(p, r).run("""
v=smooth(pulse(30,1),2)
plant("LeftFoot", 10, 50)
""")
    assert result.env["v"].max() < 0.6
    np.testing.assert_allclose(lengths(p), lengths(result.p), atol=1e-6)
    np.testing.assert_allclose(result.p[:, 0], p[:, 0], atol=1e-6)
    assert np.ptp(result.p[:, 10:50, 24, 0], axis=1).max() < 1e-6
    with pytest.raises(ValueError):
        Controller(p, r).run('plant("LeftFoot", 50, 10)')


def test_excursion_distinguishes_slow_sliding():
    from kinepatch.evaluate import score
    from kinepatch.program import COMPACT

    p = pose()[0][:, :, COMPACT].copy()
    p[:, :, [23, 27], 1] = 0.02
    p[:, :, [22, 23], 2] += np.linspace(0, 0.024, 60)[None, :, None]
    row = score(None, {"base": p}, "base", [])["rows"][0]
    np.testing.assert_allclose(row["ankle_excursion_mm"], [24, 0])
    assert row["slide_mm"] < 0.5


@pytest.mark.parametrize(
    "code",
    [
        "retime(0*t)",
        "retime(0.05*t)",
        "retime(t*0.4)\nretime(t*0.4)",
        "retime(torch.where(t<30,0,last))",
        "retime(torch.where(t<55,0,t))",
    ],
)
def test_trace_source_collapse(code):
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    with pytest.raises(ValueError, match="Source collapse"):
        Controller(*pose()).run(code)


def test_motion_intervals_and_local_changes():
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    c = Controller(*pose()).run("""
retime(t%20)
rotate("Hips","y",180*u)
rotate("LeftArm","x",70)
""")
    np.testing.assert_allclose(c.preservation["source_coverage"], 1 / 3)
    np.testing.assert_allclose(c.preservation["all_limb_fraction"], 0)
    c = Controller(*pose()).run("retime(torch.clamp(t,max=30))")
    np.testing.assert_allclose(c.preservation["source_coverage"], 31 / 60)


def test_replacing_limbs_with_intact_time_map():
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    code = "\n".join(
        f'rotate("{s}{part}","x",60)'
        for s in ("Left", "Right")
        for part in ("ForeArm", "Shin")
    )
    with pytest.raises(ValueError, match="four-limb replacement"):
        Controller(*pose()).run(code)


def test_paired_ik_exposure_follows_time_map():
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    c = Controller(*pose()).run("""
ik("LeftFoot",0,0,0,1,0,0,1)
ik("RightFoot",0,0,0,1,0,0,1*(t<30))
retime(0.5*t)
""")
    np.testing.assert_allclose(c.preservation["feet_ik_fraction"], 59 / 60)
    np.testing.assert_allclose(c.preservation["hands_ik_fraction"], 0)


def test_explicit_grid_and_final_motion_command():
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    p, r = pose()
    p[:, :, :, 2] += np.linspace(0, 1, 60)[None, :, None]
    expected = Controller(p, r).run("retime(curve(0,0,30,25,59,59))")
    actual = Controller(p, r).run("s=curve(t,0,0,30,25,59,59)\nreturn retime(s)")
    np.testing.assert_allclose(actual.p, expected.p)
    assert actual.preservation == expected.preservation
    for code in (
        "return retime(t*0)",
        "return torch.load('data')",
        "return retime(curve(t*0.5,0,0,59,59))",
        "def f(t):\n    return curve(t,0,0,59,59)\nretime(f(t*0.5))",
    ):
        with pytest.raises(ValueError):
            Controller(p, r).run(code)


def test_joint_name_resolution():
    pytest.importorskip("torch")
    from kinepatch.tensor_program import Controller

    p, r = pose()
    expected = Controller(p, r).run('rotate("LeftArm","z",10)')
    actual = Controller(p, r).run('rotate(LeftArm,"z",10)')
    np.testing.assert_allclose(actual.p, expected.p)
    with pytest.raises(ValueError, match="Quote joint and axis"):
        Controller(p, r).run('rotate(UnknownJoint,"z",10)')
