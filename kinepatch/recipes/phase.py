import numpy as np


def table():
    s = np.arange(15)
    # torso oscillates with footfalls
    h = 0.938 + 0.072 * np.sin((s - 0.25) * np.pi / 7.5) ** 2
    # thigh pitch ahead of vertical, shin pitch, foot pitch toward floor
    data = np.array(
        [
            [28, -33, 6],
            [7, -42, 18],
            [-24, -53, 46],
            [-31, -68, 70],
            [-29, -91, 87],
            [-15, -113, 94],
            [7, -119, 89],
            [32, -106, 74],
            [55, -81, 58],
            [73, -52, 43],
            [82, -21, 29],
            [80, 5, 13],
            [69, 15, 2],
            [54, 7, 1],
            [40, -6, 5],
        ],
        float,
    )
    for j in [-1, 0, 1]:
        # solve toe-ground segment
        f = np.deg2rad(data[j, 2])
        z = 0.04 - j * 7.2 / 30 - 0.132 * np.cos(f) - 0.051 * np.sin(f)
        y = h[j] - 0.086 - (0.029 + 0.051 * np.cos(f) + 0.132 * np.sin(f))
        a, b = 0.432, 0.423
        ab = np.hypot(y, z)
        theta = np.arctan2(z, y)
        data[j, 0] = np.rad2deg(
            theta + np.arccos(np.clip((a * a + ab**2 - b * b) / (2 * a * ab), -1, 1))
        )
        data[j, 1] = np.rad2deg(
            theta - np.arccos(np.clip((b * b + ab**2 - a * a) / (2 * b * ab), -1, 1))
        )
    return np.c_[data, h]


if __name__ == "__main__":
    q = table()
    t, c, f = np.deg2rad(q[:, :3]).T
    y = q[:, 3] - 0.086 - 0.432 * np.cos(t) - 0.423 * np.cos(c)
    z = 0.432 * np.sin(t) + 0.423 * np.sin(c)
    print("thigh calf pitch height ankleY Z toeY Z knee flex")
    print(
        np.c_[
            q,
            y,
            z,
            y - 0.051 * np.cos(f) - 0.132 * np.sin(f),
            z + 0.132 * np.cos(f) + 0.051 * np.sin(f),
            q[:, 0] - q[:, 1],
        ].round(2)
    )
