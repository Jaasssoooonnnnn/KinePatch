import numpy as np


def metrics(p):
    hip = p[:, 0, 1]
    feet = p[:, [22, 26], 1]
    toe = p[:, [23, 27], 1]
    lower = feet.min(1)
    peak = int(np.argmax(lower[:90]))
    knee = np.linalg.norm(p[:, [21, 25]] - p[:, [11, 16]], axis=2).max(1)
    tuck = int(knee[: peak + 1].argmin())
    head = p[:, 6, 1]
    shoulder = p[:, [11, 16], 1].min(1)
    face = (p[:8, [8, 9], 1].mean(1) - head[:8]).mean()
    supine = bool(
        max(hip[:8].mean(), head[:8].mean(), feet[:8].mean()) < 0.235 and face > 0.038
    )

    def crossed(v):
        q = np.flatnonzero(v[peak:] < 0.112)
        return int(q[0] + peak) if len(q) else len(v) - 1

    contacts = list(map(crossed, feet.T))
    land = max(contacts)
    flight = (
        (shoulder > 0.18)
        & (head > 0.18)
        & (p[:, [13, 14, 18, 19], 1].min(1) > 0.075)
        & (hip > 0.34)
        & (lower > 0.115)
        & (toe.min(1) > 0.065)
    )
    x = flight[max(0, peak - 3) : land]
    run = max([len(i) for i in "".join(str(int(v)) for v in x).split("0")])
    ext = np.linalg.norm(p[peak, [22, 26]] - p[peak, [20, 24]], axis=-1).min()
    arch = float(np.max(hip[peak : land + 1] - shoulder[peak : land + 1]))
    low = int(land + np.argmin(hip[land : land + 14]))
    hold = np.linalg.norm(p[-15:, [22, 26]] - p[-15, [22, 26]], axis=2).max()
    stand = bool(
        min(hip[-15:]) > 0.885
        and min(head[-15:]) > 1.4
        and feet[-15:].max() < 0.116
        and hold < 0.055
    )
    action = bool(
        knee[tuck] < 0.47
        and lower[peak] > 1
        and ext > 0.735
        and arch > 0.15
        and run >= 3
        and abs(contacts[0] - contacts[1]) <= 2
        and hip[low] < 0.63
    )
    slide = np.linalg.norm(
        (p[low:, [22, 26]] - p[low, [22, 26]])[:, :, [0, 2]], axis=2
    ).max()
    return dict(
        supine=supine,
        tuck=tuck,
        peak=peak,
        land=land,
        low=low,
        knee_cm=round(float(knee[tuck] * 100), 1),
        kick_cm=round(float(lower[peak] * 100), 1),
        extension_cm=round(float(ext * 100), 1),
        arch_cm=round(arch * 100, 1),
        air_frames=run,
        contact_diff=abs(contacts[0] - contacts[1]),
        crouch_cm=round(float(hip[low] * 100), 1),
        drift_cm=round(float(hold * 100), 2),
        slide_cm=round(float(slide * 100), 2),
        stand=stand,
        ok=supine and action and stand,
    )
