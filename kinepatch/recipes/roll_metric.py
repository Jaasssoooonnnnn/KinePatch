import numpy as np


def metrics(p):
    a = p[:, 0]
    m = int(a[:, 1].argmin())
    side = p[:, 11] - p[:, 16]
    theta = np.unwrap(np.arctan2(-side[:, 2], side[:, 0]))
    h = theta[:8].mean()
    turn = abs((np.rad2deg(theta[-8:].mean() - h) + 180) % 360 - 180)
    v = a[m + 10] - a[0]
    v[1] = 0
    right = v @ [-np.cos(h), 0, np.sin(h)]
    fw = v @ [np.sin(h), 0, np.cos(h)]
    tr = p[:, 4] - a
    ang = np.unwrap(np.arctan2(tr @ (v / np.linalg.norm(v)), tr[:, 1]))
    count = float((ang[m + 18] - ang[0]) / (2 * np.pi))
    inv = tr[:, 1] < -0.1
    dips = int(sum((~inv[:-1]) & inv[1:]))
    hand = (p[-15:, [13, 18], 1] - p[-15:, [11, 16], 1]).min()
    drop = a[:8, 1].mean() - a[-15:, 1].mean()
    shoulder = p[:, [11, 16], 1].min()
    ground = p[m + 22 : m + 48, [22, 23, 26, 27], 1].min(1).max()
    rise = np.rad2deg(abs(theta[m + 33] - theta[m + 14]))
    return dict(
        m=m,
        forward=round(float(fw), 2),
        right=round(float(right), 2),
        rolls=round(count, 2),
        inversions=dips,
        shoulder_cm=round(float(100 * shoulder), 1),
        rise_deg=round(float(rise), 1),
        turn=round(float(turn), 1),
        drop_cm=round(float(100 * drop), 1),
        hands_cm=round(float(100 * hand), 1),
        support_cm=round(float(ground * 100), 1),
        ok=bool(
            right > 0.25
            and fw > 0.5
            and dips == 1
            and 0.72 < count < 1.28
            and shoulder < 0.2
            and turn >= 155
            and drop > 0.12
            and hand > 0
        ),
    )
