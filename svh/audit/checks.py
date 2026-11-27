"""Deterministic audit checks. Pure functions: no reconstruction, no model."""
from __future__ import annotations

import ast
import math
import re
from typing import Any, Callable

# unit -> (scale to SI base, quantity); values of different quantities never compare equal.
_UNITS: dict[str, tuple[float, str]] = {
    "m": (1.0, "length"), "meter": (1.0, "length"), "meters": (1.0, "length"),
    "metre": (1.0, "length"), "metres": (1.0, "length"),
    "cm": (0.01, "length"), "centimeter": (0.01, "length"), "centimeters": (0.01, "length"),
    "centimetre": (0.01, "length"), "centimetres": (0.01, "length"),
    "mm": (0.001, "length"), "km": (1000.0, "length"),
    "m2": (1.0, "area"), "m^2": (1.0, "area"), "m²": (1.0, "area"), "sqm": (1.0, "area"),
    "square meters": (1.0, "area"), "square metres": (1.0, "area"),
    "s": (1.0, "time"), "sec": (1.0, "time"), "seconds": (1.0, "time"),
    "deg": (1.0, "angle"), "degrees": (1.0, "angle"), "°": (1.0, "angle"),
    "": (1.0, "count"), "count": (1.0, "count"),
}


def _unit(u: str) -> tuple[float, str] | None:
    return _UNITS.get(str(u or "").strip().lower())


def to_metres(value: float, unit: str) -> float | None:
    """`value` in the SI base of its unit (metres for lengths), or None for an unknown unit."""
    u = _unit(unit)
    return None if u is None else float(value) * u[0]


def copy_ok(claimed: float, claimed_unit: str, source: float, source_unit: str) -> tuple[bool, float]:
    """(claimed copies source within 0.01 SI or 1%, source in the claimed unit)."""
    cu, su = _unit(claimed_unit), _unit(source_unit)
    if cu is None or su is None or cu[1] != su[1]:
        return False, float(source)
    a, b = float(claimed) * cu[0], float(source) * su[0]
    ok = abs(a - b) <= 0.01 or abs(a - b) <= 0.01 * abs(b)
    return ok, round(b / cu[0], 4)


# ------------------------------------------------------------------ safe evaluator
_FUNCS: dict[str, Callable] = {
    "dist": lambda a, b: math.dist([float(x) for x in a], [float(x) for x in b]),
    "hdist": lambda a, b: math.dist([float(x) for x in a[:2]], [float(x) for x in b[:2]]),
    "min": min, "max": max, "abs": abs,
    "mean": lambda *xs: sum(xs) / len(xs),
}
_REFTOK = re.compile(r"\br\d+(?:\.(?:t\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])*))+")


def evaluate(expr: str, resolve: Callable[[str], Any]) -> float:
    """Safely evaluate e.g. `dist(r7.world, r9.world) * 100`: refs, numbers, + - * /, and _FUNCS only."""
    refs: dict[str, Any] = {}

    def sub(m: re.Match) -> str:
        name = f"_ref{len(refs)}"
        try:
            refs[name] = resolve(m.group(0))
        except KeyError as exc:
            raise ValueError(f"unknown source {m.group(0)!r}") from exc
        return name

    src = _REFTOK.sub(sub, str(expr))
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"cannot parse derivation {expr!r}") from exc

    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) \
                and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in refs:
            return refs[n.id]
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            return a / b
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS
                and not n.keywords):
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"not allowed in a derivation: {type(n).__name__}")

    try:
        out = ev(tree)
    except (TypeError, ZeroDivisionError, IndexError) as exc:
        raise ValueError(f"derivation {expr!r} failed: {exc}") from exc
    if isinstance(out, bool) or not isinstance(out, (int, float)) or not math.isfinite(out):
        raise ValueError(f"derivation {expr!r} did not produce a finite number")
    return float(out)


# ------------------------------------------------------------------ directions
def bearing_deg(stand, face, target) -> float:
    """Signed bearing of `target` from `stand` facing `face`, positive = right (right-handed, z up)."""
    fx, fy = float(face[0]) - float(stand[0]), float(face[1]) - float(stand[1])
    dx, dy = float(target[0]) - float(stand[0]), float(target[1]) - float(stand[1])
    n = math.hypot(fx, fy)
    if n < 1e-9:
        raise ValueError("stand and face are the same point")
    fx, fy = fx / n, fy / n
    rx, ry = fy, -fx
    return math.degrees(math.atan2(dx * rx + dy * ry, dx * fx + dy * fy))


def normalise_label(label: str) -> str:
    s = str(label).strip().lower().replace("behind", "back").replace("ahead", "front")
    return s.replace(" ", "-")


def direction_label(b: float, label_set: str) -> str:
    fb = "front" if abs(b) < 90 else "back"
    lr = "right" if b > 0 else "left"
    if label_set == "lr":
        return lr
    if label_set == "fb":
        return fb
    if label_set == "quadrant":
        return f"{fb}-{lr}"
    if label_set == "side4":
        a = abs(b)
        return "front" if a <= 45 else ("back" if a >= 135 else lr)
    raise ValueError(f"unknown label set {label_set!r}")


def label_set_of(label: str) -> str:
    s = normalise_label(label)
    if s in ("front-left", "front-right", "back-left", "back-right"):
        return "quadrant"
    if s in ("front", "back"):
        return "fb"
    if s in ("left", "right"):
        return "lr"
    raise ValueError(f"unknown direction label {label!r}")


def temporal_ok(t: float, frames: list[dict], tol: float = 0.06) -> bool:
    return any(abs(float(f.get("t", -1e9)) - float(t)) <= tol for f in frames)
