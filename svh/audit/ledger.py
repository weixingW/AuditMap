"""Append-only audit ledger for one episode: one JSON line per record; `Ledger.load` rebuilds the indexes."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

_REF = re.compile(r"^(r\d+)(?:\.(t\d+(?:\.\d+)?)$|\.(.+))?$")
_PART = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)((?:\[\d+\])*)")


class Ledger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.results: dict[str, dict] = {}
        self.claims: dict[str, dict] = {}
        self.verdicts: dict[str, dict] = {}
        self.description: dict | None = None
        self.answer: dict | None = None
        self.refusals: list[dict] = []
        self.step = 0
        self._n = {"r": 0, "c": 0, "v": 0}

    # ------------------------------------------------------------------ writing
    def _write(self, rec: dict) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps({"t_wall": time.time(), **rec}, ensure_ascii=False) + "\n")

    def _next(self, k: str) -> str:
        self._n[k] += 1
        return f"{k}{self._n[k]}"

    def peek_result_id(self) -> str:
        """The id the next add_result will return (mosaic tiles are labelled before recording)."""
        return f"r{self._n['r'] + 1}"

    def add_result(self, tool: str, args: dict, fields: dict, frames: list[dict],
                   tiles: dict[str, dict] | None = None, images: list[str] | None = None,
                   reasoning_ref: dict | None = None, redo_of: str | None = None) -> str:
        rid = self._next("r")
        self.step += 1
        rec = {"kind": "result", "id": rid, "step": self.step, "tool": tool, "args": args,
               "fields": fields, "frames": frames, "tiles": tiles or {}, "images": images or [],
               "reasoning_ref": reasoning_ref, "redo_of": redo_of}
        self.results[rid] = rec
        self._write(rec)
        return rid

    def add_claim(self, type: str, value: Any, unit: str, source: str | None,  # noqa: A002
                  subject: list[str] | None, derivation: str | None, origin: str,
                  step: int, **extra) -> str:
        cid = self._next("c")
        rec = {"kind": "claim", "id": cid, "step": step, "type": type, "value": value,
               "unit": unit, "source": source, "subject": list(subject or []),
               "derivation": derivation, "origin": origin, "status": "pending",
               "redo_count": 0, "fixed_value": None, **extra}
        self.claims[cid] = rec
        self._write(rec)
        return cid

    def add_verdict(self, claim: str, check: str, outcome: str, evidence: dict) -> str:
        vid = self._next("v")
        rec = {"kind": "verdict", "id": vid, "claim": claim, "check": check,
               "outcome": outcome, "evidence": evidence, "step": self.step}
        self.verdicts[vid] = rec
        self.claims[claim].setdefault("verdicts", []).append(vid)
        self._write(rec)
        return vid

    def set_status(self, cid: str, to: str, reason: str, **extra) -> None:
        c = self.claims[cid]
        rec = {"kind": "status", "claim": cid, "from": c["status"], "to": to,
               "step": self.step, "reason": reason, **extra}
        c["status"] = to
        c.update(extra)
        self._write(rec)

    def update_claim(self, cid: str, **fields) -> None:
        self.claims[cid].update(fields)
        self._write({"kind": "claim_update", "claim": cid, "fields": fields, "step": self.step})

    def set_reasoning_ref(self, rid: str, ref: dict | None) -> None:
        self.results[rid]["reasoning_after"] = ref
        self._write({"kind": "result_update", "result": rid,
                     "fields": {"reasoning_after": ref}, "step": self.step})

    def add_refusal(self, tool: str, args: dict, message: str) -> None:
        """A refused call and what the agent was told to do instead."""
        rec = {"kind": "refusal", "tool": tool, "args": args, "message": message, "step": self.step}
        self.refusals.append(rec)
        self._write(rec)

    def add_description(self, text: str, source: str, tiles: list[str]) -> str:
        self.description = {"kind": "description", "id": "d1", "text": text, "source": source,
                            "tiles": tiles, "step": self.step}
        self._write(self.description)
        return "d1"

    def add_answer(self, answer: str, claims: list[str], certified: bool,
                   open_dependencies: list[str]) -> str:
        self.answer = {"kind": "answer", "id": "a1", "answer": answer, "claims": claims,
                       "certified": certified, "open_dependencies": open_dependencies,
                       "step": self.step}
        self._write(self.answer)
        return "a1"

    # ------------------------------------------------------------------ reading
    def resolve(self, ref: str) -> Any:
        """`r7`, `r7.t12.4` (a mosaic tile) or `r7.field[.sub][i]...` -> value. KeyError if absent."""
        m = _REF.match(str(ref).strip())
        if not m or m.group(1) not in self.results:
            raise KeyError(ref)
        res = self.results[m.group(1)]
        if m.group(2):
            key = f"{m.group(1)}.{m.group(2)}"
            if key not in res["tiles"]:
                raise KeyError(ref)
            return res["tiles"][key]
        if not m.group(3):
            return res["fields"]
        cur: Any = res["fields"]
        for part in m.group(3).split("."):
            pm = _PART.fullmatch(part)
            if not pm or not isinstance(cur, dict) or pm.group(1) not in cur:
                raise KeyError(ref)
            cur = cur[pm.group(1)]
            for idx in re.findall(r"\[(\d+)\]", pm.group(2)):
                if not isinstance(cur, list) or int(idx) >= len(cur):
                    raise KeyError(ref)
                cur = cur[int(idx)]
        return cur

    @classmethod
    def load(cls, path: str | Path) -> "Ledger":
        L = cls(path) if not Path(path).exists() else cls.__new__(cls)
        if not Path(path).exists():
            return L
        L.path = Path(path)
        L.results, L.claims, L.verdicts = {}, {}, {}
        L.description = L.answer = None
        L.refusals = []
        L.step = 0
        L._n = {"r": 0, "c": 0, "v": 0}
        for line in L.path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            k = rec["kind"]
            if k == "result":
                L.results[rec["id"]] = rec
                L.step = max(L.step, rec["step"])
                L._n["r"] += 1
            elif k == "result_update":
                L.results[rec["result"]].update(rec["fields"])
            elif k == "claim":
                L.claims[rec["id"]] = rec
                L._n["c"] += 1
            elif k == "verdict":
                L.verdicts[rec["id"]] = rec
                L.claims[rec["claim"]].setdefault("verdicts", []).append(rec["id"])
                L._n["v"] += 1
            elif k == "status":
                c = L.claims[rec["claim"]]
                c["status"] = rec["to"]
                c.update({x: rec[x] for x in rec
                          if x not in ("kind", "claim", "from", "to", "step", "reason", "t_wall")})
            elif k == "claim_update":
                L.claims[rec["claim"]].update(rec["fields"])
            elif k == "description":
                L.description = rec
            elif k == "answer":
                L.answer = rec
            elif k == "refusal":
                L.refusals.append(rec)
        return L
