"""Fixed task metrics and prompt-specific probes. All lengths are metres."""

import json
from importlib import import_module

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import find_peaks

from .program import POINTS, body_signals


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, float):
        return round(o, 6) if np.isfinite(o) else None
    return o


def save(path, obj):
    path.write_text(
        json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )


def probe(q, test):
    """[joint, reference or World, axis, statistic, min, max, start, stop]."""
    if not isinstance(test, list) or len(test) != 8:
        raise ValueError("Expected 8 probe fields")
    name, origin, axis, kind, lo, hi, a, b = test
    if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(q):
        raise ValueError("Invalid probe window")
    if not (
        type(lo) in (float, int)
        and type(hi) in (float, int)
        and -1e4 <= lo <= hi <= 1e4
    ):
        raise ValueError("Invalid probe limits")
    i = ["x", "y", "z"].index(axis)
    x = q[a:b, POINTS.index(name), i].copy()
    if origin != "World":
        x -= q[a:b, POINTS.index(origin), i]
    val = {
        "min": np.min,
        "max": np.max,
        "mean": np.mean,
        "range": np.ptp,
        "valleys": lambda v: len(find_peaks(-v, prominence=0.09, distance=7)[0]),
        "peaks": lambda v: len(find_peaks(v, prominence=0.09, distance=7)[0]),
    }[kind](x)
    return dict(value=float(val), passed=bool(lo <= val <= hi))


def score(case, data, stage, tests):
    p = data[stage]
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite trajectory")
    if case in ("roll", "kip", "limp"):
        metric = import_module(".recipes." + case + "_metric", __package__).metrics
        rows = []
        for q in p:
            try:
                row = metric(q)
            except (IndexError, ValueError, ZeroDivisionError):
                row = {"ok": False, "reason": "missing phase"}
            rows.append(dict(row, passed=bool(row["ok"])))
    elif case:
        from .recipes.ranking import evaluate

        rows = evaluate(case, p, data[stage + "_r"])
    else:
        rows = [{} for _ in p]
    for i, (q, row) in enumerate(zip(p, rows)):
        feet = q[:, [23, 27]]
        down = (feet[:-1, :, 1] < 0.055) & (feet[1:, :, 1] < 0.055)
        slide = np.linalg.norm(np.diff(feet[:, :, [0, 2]], axis=0), axis=-1)[down]
        sink = max(0.0, -float(feet[:, :, 1].min()))
        jitter = float(
            np.median(
                np.linalg.norm(
                    np.diff(q[:, [6, 13, 18, 22, 26]] - q[:, :1], n=3, axis=0), axis=-1
                )
            )
        )
        checks = [probe(q, test) for test in tests]
        landmarks = q[:, [6, 13, 18, 22, 26]]
        speed = np.linalg.norm(np.diff(landmarks, axis=0), axis=-1)
        jerk = np.linalg.norm(np.diff(landmarks, n=3, axis=0), axis=-1)
        travel = np.linalg.norm(
            (q[:, [22, 26]] - q[:1, [22, 26]])[:, :, [0, 2]], axis=-1
        )
        yaw, contact = body_signals(q)
        segments = np.flatnonzero(np.diff(np.r_[0, contact, 0])).reshape(-1, 2)
        boundaries = [
            [int(a), int(b - 1), round(float(yaw[a]), 1), round(float(yaw[b - 1]), 1)]
            for a, b in segments
        ]
        row.update(
            support_windows=boundaries[:12],
            heading_start_end=np.round(yaw[[0, -1]], 1),
            sample=i,
            checks=checks,
            slide_mm=np.percentile(slide, 75) * 1000 if len(slide) else None,
            sink_mm=sink * 1000,
            jitter=jitter * 1000,
            ankle_excursion_mm=travel.max(axis=0) * 1000,
            jerk95_mm=np.percentile(jerk, 95) * 1000,
            max_step_mm=speed.max() * 1000,
            largest_step_frame=int(np.argmax(speed.max(axis=1))) + 1,
        )
        if checks:
            row["passed"] = bool(
                row.get("passed", True) and all(c["passed"] for c in checks)
            )
        elif not case:
            row["passed"] = None
        if row["passed"] is not None:
            row["passed"] = bool(row["passed"])
        row["review"] = bool(
            row.get("review")
            or sink > 0.015
            or row["passed"] is False
            or not len(slide)
        )
    order = sorted(
        range(len(rows)),
        key=lambda i: (
            rows[i]["passed"] is False,
            rows[i]["review"],
            rows[i].get(
                "rank",
                rows[i]["jitter"] + rows[i]["sink_mm"] + (rows[i]["slide_mm"] or 0),
            ),
        ),
    )
    return clean(
        dict(
            rows=rows,
            order=order,
            passed=sum(bool(x["passed"]) for x in rows) if case or tests else None,
            flagged=sum(x["review"] for x in rows),
            samples=len(p),
        )
    )


LINES = [
    ([0, 3, 4, 6], "#28364b"),
    ([3, 11, 12, 13, 14], "#2178bf"),
    ([0, 20, 21, 22, 23], "#2178bf"),
    ([3, 16, 17, 18, 19], "#c04d15"),
    ([0, 24, 25, 26, 27], "#c04d15"),
]


def filmstrip(path, data, stages, ids):
    """Fixed-size multiview evidence; adaptive extra columns for short impulses."""
    n = data[stages[0]].shape[1]
    im = Image.new("RGB", (1590, 26 + len(ids) * len(stages) * 2 * 134), "#f1f5fb")
    draw = ImageDraw.Draw(im)
    draw.text(
        (12, 5),
        "KinePatch   |   blue = character left    orange = right    +Y up    front and side views    30 fps    horizontal camera follows pelvis",
        fill="#28364b",
    )
    for k, idx in enumerate(ids):
        ref = data[stages[-1]][idx]
        speed = np.linalg.norm(
            np.diff(ref[:, [0, 13, 18, 22, 26]], axis=0), axis=-1
        ).max(-1)
        peak = int(np.argmax(speed)) + 1
        frames = np.unique(
            np.clip(
                [*np.linspace(0, n - 1, 10, dtype=int), peak - 3, peak, peak + 3],
                0,
                n - 1,
            )
        )
        for j, stage in enumerate(stages):
            q = data[stage][idx]
            for view in range(2):
                row = 2 * (k * len(stages) + j) + view
                y = 26 + row * 134
                draw.rectangle(
                    (0, y, 1589, y + 133), fill=("#f7f9fd" if row % 2 else "#e8eff8")
                )
                draw.text(
                    (8, y + 37),
                    f"#{idx:02} {stage}\n" + ("side" if view else "front"),
                    fill="#263449",
                )
                for c, t in enumerate(frames):
                    a = q[t].copy()
                    x = 144 + c * 115
                    a[:, [0, 2]] -= a[0, [0, 2]]

                    def xy(bone):
                        lateral, h, z = a[bone]
                        return x + int(51 * (z if view else -lateral)), y + 120 - int(
                            51 * h
                        )

                    draw.line((x - 55, y + 120, x + 55, y + 120), fill="#9caabb")
                    draw.text((x - 50, y + 3), str(t), fill="#536583")
                    for bones, col in LINES:
                        draw.line([xy(b) for b in bones], fill=col, width=3)
                    u, v = xy(6)
                    draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill="#28364b")
    im.save(path)


def evidence(data, stage, index):
    q = data[stage][index]
    frames = np.linspace(0, len(q) - 1, 12, dtype=int)
    return dict(
        sample=index,
        heading_deg=np.round(body_signals(q)[0][frames], 1).tolist(),
        frames=frames.tolist(),
        **{
            POINTS[j]: np.round(q[frames, j], 2).tolist()
            for j in (0, 6, 13, 18, 22, 26)
        },
    )
