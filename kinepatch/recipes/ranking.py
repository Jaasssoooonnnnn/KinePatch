"""Filter by requested motion first. Then compare residual jitter and ground contact within a batch."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import find_peaks

from .quality import analyze, assess


def check(case, p, r):
    if case == "nod":
        rel = r[:, 3].transpose(0, 2, 1) @ r[:, 6]
        a = gf(np.degrees(np.arctan2(rel[:, 2, 1], rel[:, 1, 1])), 1.5)
        idx = find_peaks(a, distance=15, prominence=12)[0]
        start = a[:8].mean()
        ok = (
            len(idx) == 3
            and min(a[idx]) >= start + 15
            and abs(a[-8:].mean() - start) < 8
            and all(a[u:v].min() <= start + 8 for u, v in zip(idx, idx[1:]))
        )
        return dict(
            passed=int(ok),
            count=len(idx),
            times=list(map(int, idx)),
            span=float(np.ptp(a)),
            speed=float(np.max(np.abs(np.diff(a))) * 30),
        )
    if case == "combo":
        m = analyze(p)
        m.update(
            passed=int(m["order"] == "DUH" and m["close_pct"] >= 95),
            count=m["peaks"],
            times=list(map(int, m["times"].split())),
        )
        return m
    if case in ("smith", "sprint"):
        m, _, idx = assess(case, p)
        m["times"] = idx
        return m
    raise ValueError("No motion-specific checks: " + case)


def evaluate(case, p, r, ref=None):
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError("Nonfinite output")
    rows = []
    for i, q in enumerate(p):
        m = check(case, q, r[i])
        feet = q[:, [23, 27]]
        # Displacement over a single pair of frames when both endpoints are near the floor.
        close = np.maximum(feet[:-1, :, 1], feet[1:, :, 1]) < 0.055
        slide = (
            np.linalg.norm(np.diff(feet[:, :, [0, 2]], axis=0), axis=-1)[close] * 1000
        )
        ground = float(np.percentile(slide, 75)) if len(slide) else 1000.0
        sink = max(0.0, float(-feet[..., 1].min() * 1000))
        rel = q[:, [6, 12, 13, 17, 18, 21, 22, 25, 26]] - q[:, 0:1]
        # Median third finite difference in mm/frame^3. Not a human realism score.
        jitter = float(
            np.median(np.linalg.norm(np.diff(rel, n=3, axis=0), axis=-1)) * 1000
        )
        m.update(
            sample=i,
            slide_mm=round(ground, 3),
            sink_mm=round(sink, 3),
            jitter=round(jitter, 3),
        )
        if ref is not None:
            # Body-relative and world-space deviation; keep raw world error.
            e = q - ref[i]
            m["world_mm"] = round(float(np.linalg.norm(e, axis=-1).mean() * 1000), 3)
            m["body_mm"] = round(
                float(np.linalg.norm(e - e[:, 0:1], axis=-1).mean() * 1000), 3
            )
        m["review"] = int(not m["passed"] or sink > 15 or not len(slide))
        rows.append(m)
    # Rank-sum is only used inside this 16-candidate group.
    for x in rows:
        x["rank_loss"] = 0.0
    keys = {"slide_mm": 0.45, "sink_mm": 0.20, "jitter": 0.35}
    if case == "smith":
        keys["spread_cm"] = 0.3
    if case == "sprint":
        keys["toe_shift_cm"] = 0.35
    for k, weight in keys.items():
        for x in rows:
            v = x[k]
            x["rank_loss"] += weight * (
                sum(other[k] < v for other in rows) if np.isfinite(v) else len(rows)
            )
    order = sorted(
        rows, key=lambda x: (not x["passed"], x["review"], x["rank_loss"], x["sample"])
    )
    for j, row in enumerate(order):
        row["rank"] = j + 1
        row["rank_loss"] = round(row["rank_loss"], 3)
    return rows
