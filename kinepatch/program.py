"""A small, closed motion language. Parse Python notation; never evaluate Python."""

import ast
import operator

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

NAMES = "Hips Spine1 Spine2 Chest Neck1 Neck2 Head Jaw LeftEye RightEye LeftShoulder LeftArm LeftForeArm LeftHand LeftHandThumbEnd LeftHandMiddleEnd RightShoulder RightArm RightForeArm RightHand RightHandThumbEnd RightHandMiddleEnd LeftLeg LeftShin LeftFoot LeftToeBase RightLeg RightShin RightFoot RightToeBase".split()
PARENTS = [
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    6,
    6,
    3,
    10,
    11,
    12,
    13,
    13,
    3,
    16,
    17,
    18,
    19,
    19,
    0,
    22,
    23,
    24,
    0,
    26,
    27,
    28,
]
COMPACT = [i for i in range(30) if i not in (14, 20)]
POINTS = (
    [NAMES[i] for i in COMPACT]
    + "HeadEnd LeftHandIndex1 LeftHandMiddle1 LeftHandPinky1 RightHandIndex1 RightHandMiddle1 RightHandPinky1".split()
)
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def unit(v):
    return v / np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))


def turn(angle, axis):
    v = np.zeros((*angle.shape, 3))
    v[..., "xyz".index(axis)] = np.deg2rad(angle)
    return (
        Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*angle.shape, 3, 3)
    )


def align(u, v):
    a, b = unit(u), unit(v)
    cross = np.cross(a, b)
    dot = (a * b).sum(-1)
    angle = np.arctan2(np.linalg.norm(cross, axis=-1), dot)
    fallback = np.cross(a, np.eye(3)[np.abs(a).argmin(-1)])
    axis = unit(np.where((dot < -0.99999999)[..., None], fallback, cross))
    return (
        Rotation.from_rotvec((axis * angle[..., None]).reshape(-1, 3))
        .as_matrix()
        .reshape(*u.shape[:-1], 3, 3)
    )


def children(i):
    ids = [i]
    for j, parent in enumerate(PARENTS):
        if parent in ids:
            ids.append(j)
    return ids


class Motion:
    """World coordinates in m, frame time at 30 Hz. All arrays are B x T."""

    def __init__(self, p, r):
        self.p = np.array(p, dtype=float, copy=True)
        self.r = np.array(r, dtype=float, copy=True)
        b, t, j, _ = p.shape
        if j != 30 or t < 2 or b > 64 or t > 600:
            raise ValueError("Expected B x T x 30 x 3")
        self.shape = (b, t)
        self.t = np.broadcast_to(np.arange(t, dtype=float), self.shape)
        self.env = {
            "t": self.t,
            "u": self.t / (t - 1),
            "last": float(t - 1),
            "pi": np.pi,
        }
        self.changes = 0
        self.functions = {
            "sin": np.sin,
            "cos": np.cos,
            "abs": np.abs,
            "clip": np.clip,
            "minimum": np.minimum,
            "maximum": np.maximum,
            "curve": self.curve,
            "ramp": self.ramp,
            "pos": self.pos,
            "at": self.at,
            "peak": self.peak,
            "pulse": lambda c, w: np.exp(-np.square((self.t - c) / w)),
            "rotate": self.rotate,
            "move": self.move,
            "ik": self.ik,
            "retime": self.retime,
        }

    def field(self, x):
        return np.broadcast_to(np.asarray(x, dtype=float), self.shape)

    def vec(self, x, y, z):
        return np.stack([self.field(v) for v in (x, y, z)], -1)

    def curve(self, *pairs):
        if len(pairs) < 4 or len(pairs) % 2:
            raise ValueError("curve(frame,value,...), at least two scalar keys")
        return PchipInterpolator(pairs[::2], pairs[1::2])(
            self.t.clip(pairs[0], pairs[-2])
        )

    def ramp(self, a, b):
        x = np.clip((self.t - a) / (b - a), 0, 1)
        return x * x * (3 - 2 * x)

    def pos(self, name, axis):
        return self.p[:, :, NAMES.index(name), "xyz".index(axis)].copy()

    def at(self, values, index):
        f = self.field(index).round().astype(int).clip(0, self.shape[1] - 1)
        return np.take_along_axis(self.field(values), f, axis=1)

    def peak(self, values):
        return self.field(values).argmax(1, keepdims=True).astype(float)

    def pivot(self, i, m):
        ids = children(i)
        pivot = self.p[:, :, i : i + 1]
        self.p[:, :, ids] = (
            pivot + (m[:, :, None] @ (self.p[:, :, ids] - pivot)[..., None])[..., 0]
        )
        self.r[:, :, ids] = m[:, :, None] @ self.r[:, :, ids]

    def rotate(self, name, axis, degrees):
        self.pivot(NAMES.index(name), turn(self.field(degrees), axis))

    def move(self, x, y, z):
        self.p += self.vec(x, y, z)[:, :, None]

    def ik(self, name, x, y, z, px, py, pz, weight):
        if name not in ("LeftFoot", "RightFoot", "LeftHand", "RightHand"):
            raise ValueError("ik effector must be a hand or foot")
        j = NAMES.index(name)
        a, b, c = [self.p[:, :, k].copy() for k in (j - 2, j - 1, j)]
        r = self.r[:, :, j].copy()
        target = c + (self.vec(x, y, z) - c) * self.field(weight).clip(0, 1)[..., None]
        l1, l2 = [np.linalg.norm(v, axis=-1, keepdims=True) for v in (b - a, c - b)]
        ray = unit(target - a)
        ray = np.where(
            np.linalg.norm(ray, axis=-1, keepdims=True) < 0.5, unit(c - a), ray
        )
        pole = self.vec(px, py, pz)
        ortho = pole - ray * (pole * ray).sum(-1, keepdims=True)
        ortho = unit(
            np.where(
                np.linalg.norm(ortho, axis=-1, keepdims=True) < 1e-6,
                np.cross(ray, np.eye(3)[np.abs(ray).argmin(-1)]),
                ortho,
            )
        )
        dist = np.linalg.norm(target - a, axis=-1, keepdims=True).clip(
            np.abs(l1 - l2) + 1e-5, l1 + l2 - 1e-5
        )
        s = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
        mid = a + s * ray + ortho * np.sqrt(np.maximum(0, l1 * l1 - s * s))
        # Fade the bend plane too, so weight zero is an exact no-op.
        delta = mid - a
        amt = self.field(weight).clip(0, 1)[..., None]
        delta = unit((b - a) * (1 - amt) + delta * amt)
        self.pivot(j - 2, align(b - a, delta))
        self.pivot(
            j - 1,
            align(
                self.p[:, :, j] - self.p[:, :, j - 1],
                a + dist * ray - self.p[:, :, j - 1],
            ),
        )
        self.pivot(j, r @ self.r[:, :, j].swapaxes(-1, -2))

    def retime(self, frames):
        f = self.field(frames).round().astype(int).clip(0, self.shape[1] - 1)
        batch = np.arange(len(f))[:, None]
        self.r = self.r[batch, f].copy()
        self.p = self.p[batch, f].copy()

    def value(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int, str):
            if type(node.value) is str:
                return node.value
            v = float(node.value)
        elif isinstance(node, ast.Name):
            v = self.env[node.id]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = -self.value(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = self.value(node.left), self.value(node.right)
            if isinstance(a, str) or isinstance(b, str):
                raise ValueError("numeric operands required")
            v = OPS[type(node.op)](a, b)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            fn = node.func.id
            if fn not in self.functions:
                raise ValueError("Unsupported function " + fn)
            if fn in ("rotate", "move", "ik", "retime"):
                self.changes += 1
            args = [self.value(a) for a in node.args]
            # Disallow ufunc out arguments and mutation through aliases.
            if fn in ("sin", "cos", "abs", "minimum", "maximum", "clip") and len(
                args
            ) != {"minimum": 2, "maximum": 2, "clip": 3}.get(fn, 1):
                raise ValueError("Incorrect math function arity")
            v = self.functions[fn](*args)
            if v is None:
                return None
        else:
            raise ValueError("Unsupported statement in motion program")
        if not np.isfinite(v).all() or np.max(np.abs(v)) > 1e6:
            raise ValueError("Invalid magnitude")
        return v

    def run(self, source):
        if not isinstance(source, str) or len(source) > 12000:
            raise ValueError("Invalid source length")
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 1800:
            raise ValueError("Program too complex")
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            for line in tree.body:
                try:
                    if (
                        isinstance(line, ast.Assign)
                        and len(line.targets) == 1
                        and isinstance(line.targets[0], ast.Name)
                    ):
                        name = line.targets[0].id
                        if name in ("t", "last", "pi", "u"):
                            raise ValueError("Reserved variable")
                        val = self.value(line.value)
                        if val is None or isinstance(val, str):
                            raise ValueError("Expected numeric variable")
                        self.env[name] = val
                    elif isinstance(line, ast.Expr) and isinstance(
                        line.value, ast.Call
                    ):
                        self.value(line.value)
                    else:
                        raise ValueError("Only assignments and calls supported")
                except Exception as exc:
                    raise ValueError(f"line {line.lineno}: {exc}") from exc
        if (
            not self.changes
            or not np.isfinite(self.p).all()
            or not np.isfinite(self.r).all()
            or abs(self.p).max() > 300
        ):
            raise ValueError("Missing edit or invalid motion")
        return self
