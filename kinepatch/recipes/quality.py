"""Paired kinematic diagnostics, 30 fps. All thresholds are heuristic."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import find_peaks


def assess(k, p):
    case = k.split("_")[0].replace("65", "")
    a = p[:, 0]
    out = {}
    if case == "sprint":
        dz = (a[-1] - a[0]) * [1, 0, 1]
        forward = dz / max(np.linalg.norm(dz), 0.001)
        s = a @ forward
        v = gf(np.gradient(s) * 30, 2)
        mid = slice(30, -30)
        torso = p[:, 4] - a
        tilt = np.degrees(np.arctan2(torso @ forward, torso[:, 1]))
        knee = p[:, [21, 25]] - p[:, [20, 24]]
        lift = np.degrees(np.arctan2(knee @ forward, -knee[:, :, 1]))
        arm = (p[:, [13, 18]] - p[:, [11, 16]]) @ forward
        freq = []
        amps = []
        drift = []
        for i in [0, 1]:
            idx = find_peaks(gf(lift[:, i], 0.7), distance=10, prominence=24)[0]
            if len(idx) >= 3:
                freq.append(60 / np.median(np.diff(idx)))
            amps.extend(lift[idx, i])
            toe = p[:, 23 + 4 * i]
            idx = find_peaks(-toe[:, 1], distance=10, prominence=0.06)[0]
            for j in idx:
                if toe[j, 1] < 0.085:
                    drift.append(
                        100 * np.linalg.norm((toe[j + 1] - toe[j - 1])[[0, 2]])
                    )
        hz = np.mean(freq) if freq else 0.0
        sp = v[mid].mean()
        out = dict(
            speed_m_s=sp,
            whole_m_s=(s[-1] - s[0]) * 30 / (len(a) - 1),
            lean_deg=np.median(tilt[mid]),
            knee_deg=np.median(amps) if amps else 0,
            arm_range_cm=100 * np.mean(np.ptp(arm[mid], 0)),
            steps_s=hz,
            step_m=sp / hz if hz else 0,
            toe_shift_cm=np.median(drift) if drift else np.nan,
            toe_min_cm=p[:, [23, 27], 1].min() * 100,
        )
        passed = (
            sp >= 6
            and out["lean_deg"] >= 15
            and out["knee_deg"] >= 60
            and out["arm_range_cm"] >= 60
            and hz >= 3.5
            and out["step_m"] >= 1.45
        )
        curve = v
        idx = []
    elif case == "smith":
        wrist = p[:, 18]
        y = gf(wrist[:, 1] - a[:, 1], 1.15)
        highs = find_peaks(y, distance=17, prominence=0.17)[0]
        hits = []
        height = []
        err = []
        for i, j in enumerate(highs):
            end = min(highs[i + 1] if i + 1 < len(highs) else len(y), j + 24)
            if end <= j + 1:
                continue
            t = j + np.argmin(y[j:end])
            if (
                y[j] - y[t] >= 0.22
                and wrist[j, 1] >= p[j, 16, 1] - 0.085
                and -0.04 <= y[t] <= 0.22
                and wrist[t, 2] - a[t, 2] > 0.20
            ):
                hits.append(t)
                height.append(y[j] - y[t])
                err.append(wrist[j, 1] - p[j, 16, 1])
        idx = hits
        spread = (
            np.max(np.linalg.norm(wrist[idx] - wrist[idx].mean(0), axis=-1)) * 100
            if hits
            else np.nan
        )
        out = dict(
            raised=len(highs),
            count=len(idx),
            interval_sd_s=np.std(np.diff(idx) / 30) if len(idx) > 2 else np.nan,
            drop_cm=100 * np.mean(height) if hits else np.nan,
            spread_cm=spread,
            root_drift_cm=100 * np.linalg.norm((a - a[0])[:, [0, 2]], axis=1).max(),
        )
        passed = (
            len(highs) == len(idx) == 4
            and out["interval_sd_s"] < 0.18
            and spread <= 10
            and out["root_drift_cm"] <= 15
        )
        curve = 100 * y
    else:
        raise ValueError(case)
    out.update(passed=int(passed), times=" ".join("%.2f" % (i / 30) for i in idx))
    return (
        {
            k: float(np.round(v, 3)) if isinstance(v, (float, np.floating)) else v
            for k, v in out.items()
        },
        curve,
        list(map(int, idx)),
    )


def analyze(p):
    # Evaluate the source tracks, independent of the interactive scene.
    wrists = p[:, [13, 18]]
    palms = wrists * 0.6 + p[:, [14, 19]] * 0.4
    gap = np.linalg.norm(palms[:, 1] - palms[:, 0], axis=-1) * 100
    proxy = gf(palms.mean(1) - p[:, 0], 1.3, axis=0)
    speed = np.linalg.norm(np.gradient(proxy, axis=0) * 30, axis=1)
    peaks = find_peaks(speed, distance=19, prominence=0.85, height=1.18)[0]
    tags = []
    for j in peaks:
        dx, dy, _ = proxy[min(len(p) - 1, j + 7)] - proxy[max(0, j - 7)]
        if dx > 0.28 and dy < -0.19:
            tags.append("D")
        elif dx < -0.28 and dy > 0.19:
            tags.append("U")
        elif abs(dx) > 0.36 and abs(dy) < 0.14:
            tags.append("H")
        else:
            tags.append("?")
    return dict(
        peaks=len(peaks),
        order="".join(tags),
        times=" ".join(str(i) for i in peaks),
        palms_cm=round(float(np.median(gap)), 2),
        p95_cm=round(float(np.percentile(gap, 95)), 2),
        wrists_cm=round(
            float(
                np.median(np.linalg.norm(wrists[:, 1] - wrists[:, 0], axis=-1) * 100)
            ),
            2,
        ),
        close_pct=round(float(np.mean(gap <= 16) * 100), 1),
    )
