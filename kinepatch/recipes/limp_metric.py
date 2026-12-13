import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import find_peaks


def metrics(p):
    hip = gf(p[:, 0, 1], 1.3)
    f = np.flatnonzero(hip < 0.67)
    cut = int(f[0]) if len(f) else len(p)
    # Only include independent foot advancements before the onset of collapse.
    ahead = gf(p[:cut, 0][:, [0, 2]], 2, axis=0)
    forward = ahead[-1] - ahead[0] if len(ahead) > 1 else np.array([0.0, 1.0])
    forward = forward / max(0.001, np.linalg.norm(forward))
    events = []
    for foot, tag in [(22, "L"), (26, "R")]:
        z = gf(p[:cut, foot][:, [0, 2]] @ forward, 1.8)
        if len(z) < 4:
            continue
        v = np.gradient(z) * 30
        for i in find_peaks(v, height=0.20, prominence=0.14, distance=13)[0]:
            lo = i
            hi = i
            while lo > 0 and v[lo] > 0.10:
                lo -= 1
            while hi < len(z) - 1 and v[hi] > 0.10:
                hi += 1
            if z[hi] - z[lo] > 0.175:
                events.append((int(i), tag, int(hi), round(float(z[hi] - z[lo]), 3)))
    events.sort()
    gait = "".join(m[1] for m in events)

    def low(j):
        return np.percentile(p[: max(1, cut), j, 1], 5)

    rl, ll = [
        (np.percentile(p[: max(1, cut), j, 1], 95) - low(j)) * 100 for j in (27, 23)
    ]
    seat = np.median(hip[-25:]) * 100
    100 * np.median(p[-25:, 0, 1] - p[-25:, [22, 26], 1].mean(1))
    right = 100 * np.percentile(p[: max(1, cut), 27, 1], 95)
    left = 100 * np.percentile(p[: max(1, cut), 23, 1], 95)
    jitter = 100 * np.std(hip[-20:])
    ok = (
        gait == "RLRLR"
        and rl < 4.5
        and ll > 7
        and right < 8
        and seat < 28
        and seat > 10
        and jitter < 2
        and cut > events[-1][0]
        and cut < len(p) - 18
    )
    return dict(
        steps=len(events),
        gait=gait,
        peak=[a[0] for a in events],
        land=[a[2] for a in events],
        advance=[a[3] for a in events],
        cut=cut,
        right=round(right, 2),
        left=round(left, 2),
        r_span=round(rl, 2),
        l_span=round(ll, 2),
        seat=round(seat, 2),
        jitter=round(jitter, 2),
        ok=bool(ok),
    )
