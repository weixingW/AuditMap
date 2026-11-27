"""Mode B: find the source of every value the agent wrote in its reasoning.

First hit wins: a cited id, a frame timestamp, an equal result field, preceding arithmetic, or a distance between two
measured points. An unsupported value is `unsourced` and left open, not blocked.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from itertools import combinations
from typing import Callable

from .checks import copy_ok
from .extract import FIELD_UNIT, _walk

_CITE = re.compile(r"^\s*(?:[(\[]\s*|\bfrom\s+|\bper\s+)"
                   r"(r\d+(?:\.(?:t\d+(?:\.\d+)?|[A-Za-z_]\w*(?:\[\d+\])*))*)")
_ALLOWED_TAIL = re.compile(r"((?:sqrt|[\d.\s+\-*/^²×÷()])+)$")


def field_unit(leaf: str) -> str | None:
    if leaf in FIELD_UNIT:
        return FIELD_UNIT[leaf]
    for suf, u in (("_m2", "m2"), ("_m", "m"), ("_seconds", "s"), ("_s", "s"), ("_deg", "deg")):
        if leaf.endswith(suf):
            return u
    return None


def _decimals(m: dict) -> int:
    s = re.search(r"\d+(?:\.(\d+))?", m["text"])
    return len(s.group(1)) if s and s.group(1) else 0


def same_value(m: dict, value: float, unit: str) -> tuple[bool, float | None]:
    """Does `value` equal mention `m` at the precision the agent wrote it? -> (ok, value in m's unit)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False, None
    ok, conv = copy_ok(m["value"], m["unit"], value, unit)
    if ok:
        return True, conv
    from .checks import _unit
    cu, su = _unit(m["unit"]), _unit(unit)
    if cu is None or su is None or cu[1] != su[1]:
        return False, None
    d = _decimals(m)
    # Rounding is only trusted from one decimal on: "2 m" would otherwise match anything in [1.5, 2.5).
    return (d >= 1 and round(conv, d) == round(m["value"], d)), conv


def cited_ref(text: str, end: int) -> str | None:
    hit = _CITE.match(text[end:])
    return hit.group(1) if hit else None


def find_field(m: dict, results: list[dict]) -> str | None:
    for res in sorted(results, key=lambda r: -r["step"]):
        for path, v in _walk(res.get("fields") or {}, ""):
            u = field_unit(path.split(".")[-1].split("[")[0])
            if u and same_value(m, v, u)[0]:
                return f"{res['id']}.{path}"
    return None


def find_time(m: dict, results: list[dict]) -> str | None:
    d = _decimals(m)
    tol = max(0.06, 0.5 * 10 ** -d)
    for res in sorted(results, key=lambda r: -r["step"]):
        for i, f in enumerate(res.get("frames") or []):
            if f.get("t") is not None and abs(float(f["t"]) - m["value"]) <= tol:
                return f"{res['id']}.frames[{i}]"
        for tid, f in (res.get("tiles") or {}).items():
            if abs(float(f["t"]) - m["value"]) <= tol:
                return tid
        ts = (res.get("args") or {}).get("timestamp")
        if isinstance(ts, (int, float)) and abs(float(ts) - m["value"]) <= tol:
            return f"{res['id']}.args.timestamp"
    return None


def _points(results: list[dict]) -> list[tuple[str, list[float]]]:
    out = []
    for res in results:
        stack = [(res.get("fields") or {}, "")]
        while stack:
            x, path = stack.pop()
            if isinstance(x, dict):
                for k, v in x.items():
                    p = f"{path}.{k}" if path else k
                    if k == "world" and isinstance(v, list) and len(v) == 3 and \
                            all(isinstance(c, (int, float)) for c in v):
                        out.append((f"{res['id']}.{p}", [float(c) for c in v]))
                    else:
                        stack.append((v, p))
            elif isinstance(x, list):
                for i, v in enumerate(x):
                    stack.append((v, f"{path}[{i}]"))
    return out


_RID = re.compile(r"\br(\d+)\b")
_COORD = re.compile(r"[\[(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")


def in_scope(text: str, results: list[dict]) -> list[dict]:
    """Results a turn refers to (ids written in it, plus the latest); searching all of them matches by coincidence."""
    if not results:
        return []
    ids = {f"r{n}" for n in _RID.findall(text or "")}
    latest = max(results, key=lambda r: r["step"])
    return [r for r in results if r["id"] in ids or r is latest]


def _written(text: str) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in _COORD.findall(text or "")]


def find_pair_dist(m: dict, results: list[dict], text: str | None = None) -> str | None:
    """Distance between two measured points equal to `m`; with `text`, only points the turn refers to or writes out."""
    pts = _points(results)
    if text is not None:
        scoped = {r["id"] for r in in_scope(text, results)}
        xy = _written(text)
        pts = [(ref, p) for ref, p in pts if ref.split(".")[0] in scoped
               or any(abs(p[0] - a) <= 0.015 and abs(p[1] - b) <= 0.015 for a, b in xy)]
    for (ra, a), (rb, b) in combinations(pts, 2):
        for fn, d in (("hdist", math.dist(a[:2], b[:2])), ("dist", math.dist(a, b))):
            if same_value(m, d, "m")[0]:
                return f"{fn}({ra}, {rb})"
    return None


def arith_before(text: str, start: int) -> str | None:
    """`<expr> =` or `<expr> ≈` immediately before the value -> the expression, else None."""
    head = text[:start].rstrip()
    for sym in ("≈", "~=", "=", "~"):
        if head.endswith(sym):
            head = head[: -len(sym)].rstrip()
            break
    else:
        return None
    seg = re.split(r"[=≈:;,\n]", head)[-1]
    tail = _ALLOWED_TAIL.search(seg)
    if not tail:
        return None
    expr = tail.group(1).strip()
    if not re.search(r"\d", expr) or not re.search(r"[+\-*/^²×÷]|sqrt", expr):
        return None
    return expr


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}


def eval_arith(expr: str) -> float | None:
    s = (expr.replace("²", "**2").replace("^", "**").replace("×", "*").replace("÷", "/")
         .replace("−", "-"))
    try:
        tree = ast.parse(s, mode="eval")
    except (SyntaxError, RecursionError, ValueError, MemoryError):
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sqrt" \
                and len(n.args) == 1 and not n.keywords:
            return math.sqrt(ev(n.args[0]))
        raise ValueError("not arithmetic")
    try:
        v = ev(tree)
    except Exception:                  # noqa: BLE001 -- incl. RecursionError on a 3000-term chain
        return None
    # (-4)^0.5 is complex in Python.
    return v if isinstance(v, float) and math.isfinite(v) else None


COPY_ERROR_REL = 0.25        # a cited value within 25% of its field is a mis-copy and gets corrected


def _resolve_direction(m: dict, text: str, resolve, base: dict) -> dict:
    """Check a cited direction against the cited side, recomputed from its bearing in the agent's label set."""
    from .checks import direction_label, label_set_of, normalise_label
    ref = cited_ref(text, m["end"])
    v = resolve(ref) if ref else None
    if not isinstance(v, str):         # missing, or not a direction label: never "correct" to it
        return {**base, "check": "unsourced", "outcome": "open",
                "evidence": {**base["evidence"], "reason": "cited source is not a direction label"}}
    truth = None
    if ref.endswith(".side"):
        b = resolve(ref[: -len(".side")] + ".bearing_deg")
        if isinstance(b, (int, float)):
            try:
                truth = direction_label(float(b), label_set_of(m["value"]))
            except ValueError:
                truth = None
    truth = truth or normalise_label(str(v))
    ev = {**base["evidence"], "cited": ref, "source_value": v, "recomputed": truth}
    if truth == m["value"]:
        return {**base, "check": "cite", "outcome": "pass", "source": ref, "evidence": ev}
    return {**base, "check": "cite", "outcome": "fix", "source": ref, "evidence": ev, "fixed": truth}


def resolve_mention(m: dict, text: str, results: list[dict],
                    resolve: Callable[[str], object]) -> dict:
    """-> {check, outcome (pass|fix|open), source, derivation, fixed, evidence}."""
    base = {"source": None, "derivation": None, "fixed": None, "evidence": {"mention": m["text"]}}
    if m["type"] == "direction":
        return _resolve_direction(m, text, resolve, base)
    ref = cited_ref(text, m["end"])
    if ref:
        v = resolve(ref)
        unit = field_unit(ref.split(".")[-1].split("[")[0]) or m["unit"]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            ok, conv = same_value(m, float(v), unit)
            ev = {**base["evidence"], "cited": ref, "source_value": v, "source_unit": unit}
            if ok:
                return {**base, "check": "cite", "outcome": "pass", "source": ref, "evidence": ev}
            if conv is not None and abs(m["value"] - conv) <= COPY_ERROR_REL * max(abs(conv), 1e-9):
                return {**base, "check": "cite", "outcome": "fix", "source": ref, "evidence": ev,
                        "fixed": round(conv, 4)}
            if conv is not None:
                # Far from the cited field it cites an input of a computation, not a mis-copy.
                return {**base, "check": "cite", "outcome": "open", "source": ref,
                        "evidence": {**ev, "reason": "the cited field disagrees and is not a near copy"}}
    if m["type"] == "temporal":
        src = find_time(m, results)
        if src:
            return {**base, "check": "temporal", "outcome": "pass", "source": src}
    else:
        src = find_field(m, in_scope(text, results))
        if src:
            return {**base, "check": "match", "outcome": "pass", "source": src}
        expr = arith_before(text, m["start"])
        if expr is not None:
            got = eval_arith(expr)
            if got is not None:
                ok, _ = same_value(m, got, m["unit"])
                ev = {**base["evidence"], "expression": expr, "recomputed": round(got, 4)}
                return {**base, "check": "arith", "outcome": "pass" if ok else "fix",
                        "derivation": expr, "evidence": ev, "fixed": None if ok else round(got, 4)}
        der = find_pair_dist(m, results, text)
        if der:
            return {**base, "check": "pairdist", "outcome": "pass", "derivation": der}
    return {**base, "check": "unsourced", "outcome": "open",
            "evidence": {**base["evidence"], "reason": "no tool result or arithmetic supports this value"}}
