"""Interpret bounded tensor programs. Never pass model text to exec or eval."""

import ast
import math
import operator

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .program import NAMES, OPS, PARENTS, Motion, COMPACT, body_signals

CMP = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
UNARY = "abs sin cos tanh sigmoid exp sqrt log floor ceil round sign relu zeros_like ones_like".split()
BINARY = "minimum maximum atan2".split()
REDUCE = "amin amax mean sum argmax argmin cumsum".split()
COMMANDS = {"rotate": 3, "move": 3, "ik": 8, "retime": 1, "plant": 3}


class Controller(Motion):
    """All intermediate tensor fields have shape [B,T] or broadcast into it."""

    def __init__(self, p, r):
        super().__init__(p, r)
        self.env.update(
            t=torch.tensor(self.t),
            u=torch.tensor(self.env["u"]),
            last=self.shape[1] - 1,
        )
        self.budget = 4096
        self.time_grid = self.env["t"]
        self.helpers = {}
        self.functions["plant"] = self.plant
        self.depth = 0
        self.line = 0

    def scalar(self, x):
        if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e6:
            raise ValueError("Expected a finite numeric scalar")
        return x

    def tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x
        return torch.as_tensor(self.scalar(x), dtype=torch.float64)

    def guard(self, x):
        if isinstance(x, torch.Tensor):
            if x.ndim > 2 or any(
                s not in (1, m) for s, m in zip(x.shape[::-1], self.shape[::-1])
            ):
                raise ValueError(
                    f"Shape {tuple(x.shape)} does not broadcast to {self.shape}"
                )
            if not torch.isfinite(x).all() or (
                x.dtype != torch.bool and x.abs().max() > 1e6
            ):
                raise ValueError("Nonfinite or out-of-range tensor")
            return x
        if isinstance(x, str) and len(x) <= 64:
            return x
        return self.scalar(x)

    def charge(self, cost=1):
        self.budget -= cost
        if self.budget < 0:
            raise ValueError("Operation budget exceeded")

    def plant(self, joint, start, stop):
        """Anchor one effector over a half-open support interval, preserving its bend plane."""
        if joint not in ("LeftHand", "RightHand", "LeftFoot", "RightFoot"):
            raise ValueError("Expected a hand or foot joint")
        lo, hi = self.field(start), self.field(stop)
        if (
            (lo < 0).any()
            or (hi > self.shape[1]).any()
            or (hi <= lo).any()
            or np.ptp(lo, axis=1).any()
            or np.ptp(hi, axis=1).any()
        ):
            raise ValueError("Expected a valid contact interval per sample")
        j = NAMES.index(joint)
        weight = self.ramp(lo - 4, lo) * (1 - self.ramp(hi - 1, hi + 3))
        target = np.stack(
            [
                np.median(self.p[i, int(a) : int(b), j], axis=0)
                for i, (a, b) in enumerate(zip(lo[:, 0], hi[:, 0]))
            ]
        )[:, None]
        pole = self.p[:, :, j - 1] - self.p[:, :, j - 2]
        self.ik(joint, *np.moveaxis(target, -1, 0), *np.moveaxis(pole, -1, 0), weight)

    def retime(self, frames):
        """Sample fractional frames on SO(3), then reconstruct the skeleton by FK."""
        f = self.field(frames).clip(0, self.shape[1] - 1)
        ix = np.arange(len(f))[:, None]
        lo = f.astype(int)
        hi = np.minimum(lo + 1, self.shape[1] - 1)
        a = f - lo
        self.time_maps.append(f)
        self.ik_weights = (
            self.ik_weights[ix, lo] * (1 - a[..., None])
            + self.ik_weights[ix, hi] * a[..., None]
        )
        self.reference = self._interpolate(self.reference, ix, lo, hi, a)
        rot = self._interpolate(self.r, ix, lo, hi, a)
        pos = np.empty_like(self.p)
        pos[:, :, 0] = (
            self.p[ix, lo, 0] * (1 - a[..., None]) + self.p[ix, hi, 0] * a[..., None]
        )
        for j, parent in enumerate(PARENTS[1:], 1):
            bone = self.p[:, 0, j] - self.p[:, 0, parent]
            offset = self.r[:, 0, parent].swapaxes(-1, -2) @ bone[..., None]
            pos[:, :, j] = (
                pos[:, :, parent] + (rot[:, :, parent] @ offset[:, None])[..., 0]
            )
        self.r, self.p = rot, pos

    @staticmethod
    def _interpolate(r, ix, lo, hi, a):
        before, after = r[ix, lo], r[ix, hi]
        relative = after @ before.swapaxes(-1, -2)
        rv = (
            Rotation.from_matrix(relative.reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(*before.shape[:-1])
        )
        delta = Rotation.from_rotvec(
            (rv * a[..., None, None]).reshape(-1, 3)
        ).as_matrix()
        return delta.reshape(before.shape) @ before

    def call(self, name, args, kw):
        if name in ("heading", "support") and not args and not kw:
            yaw, contact = body_signals(self.p[:, :, COMPACT])
            return torch.tensor(yaw if name == "heading" else contact.astype(float))
        if name == "smooth" and len(args) == 2 and not kw:
            from scipy.ndimage import gaussian_filter1d

            sigma = self.scalar(args[1])
            if not 0.1 <= sigma <= 12:
                raise ValueError("Smoothing width must be 0.1 to 12 frames")
            return torch.tensor(
                gaussian_filter1d(self.field(args[0]), sigma, axis=1, mode="nearest")
            )
        if name in self.helpers:
            if self.depth >= 4 or kw:
                raise ValueError("Helper call depth or arguments")
            node = self.helpers[name]
            params = [p.arg for p in node.args.args]
            if len(params) != len(args):
                raise ValueError("Helper argument count")
            parent = self.env
            self.env = {**parent, **dict(zip(params, args))}
            self.depth += 1
            try:
                self.block(node.body[:-1])
                return self.value(node.body[-1].value)
            finally:
                self.depth -= 1
                self.env = parent
        if name in self.functions:
            if kw or name in COMMANDS:
                raise ValueError(
                    "Use positional arguments and standalone motion commands"
                )
            if name == "curve":
                # An explicit time grid is redundant. Never drop a custom time map.
                if len(args) % 2 and args[0] is self.time_grid:
                    args = args[1:]
                if (
                    not 4 <= len(args) <= 128
                    or len(args) % 2
                    or any(type(x) not in (int, float) for x in args)
                ):
                    raise ValueError(
                        "Use curve(frame0,value0,frame1,value1,...) with 2 to 64 "
                        "scalar pairs. The time grid t is implicit."
                    )
            if name in ("sin", "cos", "abs", "clip", "minimum", "maximum"):
                name = "clamp" if name == "clip" else name
            else:
                if name not in {"ramp", "pulse", "curve", "peak", "pos", "at"}:
                    raise ValueError("Unknown operation")
                x = self.functions[name](
                    *[v.numpy() if isinstance(v, torch.Tensor) else v for v in args]
                )
                return torch.tensor(np.array(x), dtype=torch.float64)
        if name in REDUCE:
            if not args or len(args) > 2 or kw.keys() - {"dim", "keepdim"}:
                raise ValueError("Reduce over time only")
            dim = kw.get("dim", args[1] if len(args) == 2 else 1)
            if dim not in (1, -1) or kw.get("keepdim", True) is not True:
                raise ValueError("Use dim=1, keepdim=True")
            x = self.tensor(args[0]).double()
            if name == "cumsum":
                return torch.cumsum(x, 1)
            return getattr(torch, name)(x, dim=1, keepdim=True).double()
        if name == "roll":
            if not args or len(args) > 3 or kw.keys() - {"shifts", "dims"}:
                raise ValueError("Invalid roll")
            shifts = kw.get("shifts", args[1] if len(args) > 1 else None)
            dim = kw.get("dims", args[2] if len(args) > 2 else 1)
            if type(shifts) is not int or dim not in (1, -1):
                raise ValueError("roll needs an integer shift on time")
            return torch.roll(self.tensor(args[0]), shifts, 1)
        if (
            name == "clamp"
            and args
            and len(args) <= 3
            and not kw.keys() - {"min", "max"}
        ):
            return torch.clamp(self.tensor(args[0]), *args[1:], **kw)
        if kw:
            raise ValueError("Unsupported keyword")
        if name in UNARY and len(args) == 1:
            return getattr(torch, name)(self.tensor(args[0]))
        if name in BINARY and len(args) == 2:
            return getattr(torch, name)(*map(self.tensor, args))
        if name == "where" and len(args) == 3:
            return torch.where(*map(self.tensor, args))
        raise ValueError("Unsupported function or argument count: " + name)

    def value(self, node):
        self.charge()
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return node.value
            return self.guard(node.value)
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in NAMES:
                return node.id
            raise ValueError(
                f"Unknown name {node.id!r}. Define variables before use. "
                "Quote joint and axis names and use the listed spelling."
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self.guard(-self.value(node.operand))
        if isinstance(node, (ast.BinOp, ast.Compare)):
            if isinstance(node, ast.Compare):
                if len(node.ops) != 1:
                    raise ValueError("Split chained comparisons")
                a, b, op = node.left, node.comparators[0], type(node.ops[0])
            else:
                a, b, op = node.left, node.right, type(node.op)
            x, y = self.value(a), self.value(b)
            if isinstance(x, str) or isinstance(y, str):
                raise ValueError("Expected numeric operands")
            if op == ast.Pow and (type(y) not in (float, int) or abs(y) > 8):
                raise ValueError("Use a small scalar exponent")
            f = {
                **OPS,
                **CMP,
                ast.Pow: operator.pow,
                ast.Mod: operator.mod,
                ast.BitAnd: operator.and_,
                ast.BitOr: operator.or_,
            }.get(op)
            if not f:
                raise ValueError("Unsupported operator")
            return self.guard(f(x, y))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                name = node.func.attr
                if name not in UNARY + BINARY + REDUCE + ["where", "clamp", "roll"]:
                    raise ValueError("Unsupported torch operator")
            else:
                raise ValueError("Only declared functions are callable")
            return self.guard(
                self.call(
                    name,
                    [self.value(a) for a in node.args],
                    {a.arg: self.value(a.value) for a in node.keywords},
                )
            )
        raise ValueError("Unsupported expression " + type(node).__name__)

    def block(self, lines):
        for line in lines:
            self.charge()
            self.line = line.lineno
            if (
                isinstance(line, ast.FunctionDef)
                and self.depth == 0
                and not line.decorator_list
            ):
                a = line.args
                if (
                    not isinstance(line.body[-1], ast.Return)
                    or a.vararg
                    or a.kwarg
                    or a.kwonlyargs
                    or a.defaults
                    or a.posonlyargs
                ):
                    raise ValueError("Use simple helpers ending in return")
                self.helpers[line.name] = line
            elif (
                isinstance(line, ast.For)
                and isinstance(line.target, ast.Name)
                and not line.orelse
            ):
                it = line.iter
                if (
                    not isinstance(it, ast.Call)
                    or not isinstance(it.func, ast.Name)
                    or it.func.id != "range"
                    or it.keywords
                ):
                    raise ValueError("Only range loops supported")
                seq = range(*[self.value(v) for v in it.args])
                if len(seq) > 32:
                    raise ValueError("Loop exceeds 32 iterations")
                for i in seq:
                    self.charge()
                    self.env[line.target.id] = i
                    self.block(line.body)
            elif (
                isinstance(line, ast.Assign)
                and len(line.targets) == 1
                and isinstance(line.targets[0], ast.Name)
            ):
                name = line.targets[0].id
                if name in ("t", "last", "pi", "u", "torch"):
                    raise ValueError("Reserved variable")
                self.env[name] = self.value(line.value)
                if len(self.env) > 128:
                    raise ValueError("Too many variables")
            elif (
                isinstance(line, ast.Expr)
                and isinstance(line.value, ast.Call)
                and isinstance(line.value.func, ast.Name)
            ):
                c = line.value
                name = c.func.id
                if c.keywords or COMMANDS.get(name) != len(c.args):
                    raise ValueError("Invalid motion command or argument count")
                self.charge(35)
                args = [self.value(a) for a in c.args]
                self.functions[name](
                    *[v.numpy() if isinstance(v, torch.Tensor) else v for v in args]
                )
                self.changes += 1
            else:
                raise ValueError("Unsupported statement " + type(line).__name__)

    def run(self, source):
        if not isinstance(source, str) or len(source) > 12000:
            raise ValueError("Invalid source length")
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 1800:
            raise ValueError("Program too complex")
        # A trailing return of a motion command has no result to consume.
        # Route it through the same command allowlist, arity and cost checks.
        if tree.body and isinstance(tree.body[-1], ast.Return):
            last = tree.body[-1]
            call = last.value
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in COMMANDS
            ):
                raise ValueError(
                    "End with a standalone motion command, not a return value"
                )
            tree.body[-1] = ast.copy_location(ast.Expr(value=call), last)
        try:
            with (
                torch.inference_mode(),
                np.errstate(divide="raise", invalid="raise", over="raise"),
            ):
                self.block(tree.body)
            if not self.changes:
                raise ValueError("Missing motion edit")
            if (
                not np.isfinite(self.p).all()
                or not np.isfinite(self.r).all()
                or abs(self.p).max() > 300
            ):
                raise ValueError("Invalid motion")
            self.check_source()
        except Exception as e:
            raise ValueError(
                f"line {self.line}: {type(e).__name__}: {str(e)[:240]}"
            ) from e
        return self
