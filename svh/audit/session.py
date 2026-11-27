"""AuditSession: the gate, the claim audits and their state for one episode.

Every evidence tool call passes `gate()` before and `record()` after. Claims are audited by deterministic checks or by
the blind identity check; a pending claim of the current step blocks the next evidence call until MAX_REDOS redos.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from . import checks as C
from .mosaic import LETTERS, global_grids, letter_grid, neighbour_times, ring_times
from .names import checked_name
from .perception import claim_time, claim_uv, same_object
from .extract import FIELD_UNIT, extract, find_in_fields, matches_value, read_last_turn, read_turns
from .ledger import Ledger
from .resolve import resolve_mention, same_value

CLAIM_TYPES = {"number", "direction", "temporal", "identity"}
EVIDENCE_EXEMPT = {"describe_video", "claim", "audit_status", "submit_answer",
                   "map_view", "map_zoom", "map_write"}
MAX_REDOS = 2
def _cp_distance(A, B, k: int = 10) -> float:
    """Closest-point distance of two point sets, robust to up to k-1 stray points: the larger of the two directed
    k-th smallest nearest-neighbour distances."""
    import numpy as np
    A, B = np.asarray(A, float), np.asarray(B, float)
    rng = np.random.default_rng(0)
    A = A[rng.choice(len(A), min(len(A), 1500), replace=False)]
    B = B[rng.choice(len(B), min(len(B), 1500), replace=False)]
    D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    a, b = np.sort(D.min(1)), np.sort(D.min(0))
    return float(max(a[min(k - 1, len(a) - 1)], b[min(k - 1, len(b) - 1)]))
# bind_coords: tools whose point arguments must be verified positions, the floor-plane tolerance and the refusals per
# episode before an unverified point is let through. derive_answer stays silent within the DERIVE margins.
BIND_TOOLS = {"standpoint_view": ("stand_at", "face_towards", "targets"), "locate_in_frames": ("world_xyz",)}
BIND_TOL_M = 0.5
BIND_MAX = 2
DERIVE_MARGIN_DEG = 15.0
# Role cues for parsing rel_direction questions, matched just before an object's mention (or after, "X as my location").
FACE_CUE = (r"\b(facing|face|faces|toward|towards|looking at|look at|looks at|directed at|oriented to|gazing at|"
            r"gaze fixed on|gaze on|eyes on|pointed at|turned to)\s+(?:\w+\s+){0,2}$")
STAND_CUE = r"\b(standing|stand|stance|located|positioned|position|next to|beside|near|by|at|from|on)\s+(?:\w+\s+){0,2}$"
STAND_AFTER = r"^[a-z ]*?\s+as (?:my|the) (?:location|position|standpoint|starting point)"
DERIVE_MARGIN_REL = 0.15
STOP = {"the", "and", "with", "from", "this", "that", "its", "for", "near", "next", "left", "right"}
IDENTITY_TOL_M = 0.5
BOX_MARGIN = 0.02                 # normalised image units around an independent box
SETTLED = {"cleared", "fixed"}
# Mode B certifies on cleared only: a fixed dependency means the agent's own turns carry a wrong value.
SETTLED_B = {"cleared"}
# Mode B: while a redo is pending the agent may still look for a better frame.
LOOK_TOOLS = {"get_frame", "zoom", "replay"}
# SVH_CAMERA_TOOLS=1: these read the reconstruction, not a click, so they are looks too.
CAMERA_LOOKS = {"birdseye_map", "camera_motion", "view_relations"}


def _camera_tools_on() -> bool:
    import os
    return os.environ.get("SVH_CAMERA_TOOLS", "") == "1"
MODES = ("A", "B")
# Mode B: a value found only by searching results is consistent with them, not traced to them.
WEAK_CHECKS = {"match", "pairdist"}


class AuditSession:
    def __init__(self, audit_dir: str | Path, session: str, reasoning_dir: str | None,
                 relocalizer, pixel_to_room: Callable[[float, float, float], tuple[list, bool]] | None,
                 frame_jpeg: Callable[[float], bytes] | None, mode: str = "A",
                 audit_values: bool = True, live: bool = True, part_names: str = "object",
                 perceiver=None, identity_check: str = "box", perception_hold: str = "all",
                 visible: bool = True, act: str = "block", perception_feedback: str = "all",
                 fix_points: bool = False, report: str = "all", force_on=("usable", "outside"),
                 nv_search: bool = False, keyframe_times: Callable[[], list] | None = None,
                 question: str = "", no_carry: bool = False, global_search: bool = False,
                 remember: bool = False, map_all: bool = False, rollback: bool = False,
                 nv_rings: bool = False, closest_point: bool = False, question_type: str = "",
                 box_points: Callable[[float, list], Any] | None = None, nv_refocus: bool = False,
                 fix_usable: bool = False, watch_accept: bool = False, keep_searching: bool = False,
                 options: list | None = None, bind_coords: bool = False, derive_answer: bool = False,
                 has_map: bool = True) -> None:
        # Options (env var in parentheses where it differs from the name):
        #   mode: "A" the agent declares claims; "B" the auditor extracts values itself and only identity redos block.
        #   audit_values: B audits reasoning values too; off, only the identity gate acts.
        #   live: off computes and ledgers every verdict but never acts (shadow control).
        #   part_names: "object" checks a part or relation as its object (names.py); "as_named" passes it verbatim.
        #   perceiver (SVH_AUDIT_PERCEPTION): checks perceptual claims in the reasoning before the turn's calls run.
        #   identity_check: "box+marker" confirms a box pass, and re-asks a "not visible", with the click shown.
        #   perception_hold / perception_feedback: "outside" acts only when a claim's pixel misses the object's box.
        #   visible (SVH_AUDIT_VISIBLE): off leaves the agent's prompt and tools unchanged and speaks only on failure.
        #   act: "advise" reports, "block" holds measurements until a re-click, "force" rejects the click outright
        #     (no 3D point, marked frame back) until MAX_REDOS, then accepts as advise.
        #   fix_points (SVH_AUDIT_FIX): a click outside the box or without depth is relocated and returned verified.
        #   report: "precise" reports only high-precision failures.
        #   force_on: failure kinds that act="force" rejects.
        #   nv_search: on "not visible", search neighbouring keyframes (the only frames with depth) for the object.
        #   no_carry: nothing that fails reaches a later step; after MAX_REDOS the object cannot be located, and
        #     hand-written map positions must match a verified click.
        #   global_search: a "not visible" the neighbourhood does not settle searches the whole video, once per object.
        #   remember: a pass after a rejection is a correction, stated and sent to the map (pop_corrections).
        #   map_all: every verification goes onto the map (pop_map_updates), so it survives a rollback.
        #   rollback: an unlocatable question object stays unresolved and watched; when it later passes, the episode
        #     rolls back to that step (pop_rollback).
        #   nv_rings: instead of a global search, search +-3 s then 3-6 s; if neither shows it, it is unresolvable.
        #   closest_point: for abs_distance, state the closest-point distance between the two verified objects and
        #     refuse once an answer more than 30% away. box_points(t, box) -> room-frame points or None.
        #   nv_refocus: refuse a re-click within 0.5 s of a frame where the object was not visible.
        #   fix_usable: a pixel without reliable depth is fixed from the checker's box on the same frame.
        #   watch_accept: a watched frame that shows an unresolved object verifies it there and rolls back.
        #   keep_searching: "cannot locate" tells the agent to keep looking rather than answer.
        #   bind_coords (SVH_AUDIT_BIND): points passed to BIND_TOOLS must be verified positions.
        #   derive_answer (SVH_AUDIT_DERIVE): refuse once a rel_direction / rel_distance answer that contradicts
        #     the verified evidence; rel_distance first needs every candidate verified.
        #   has_map: off for the map-off arm, so the rollback text does not promise a map.
        if mode not in MODES:
            raise ValueError(f"audit mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.audit_values = audit_values
        self.live = live
        if part_names not in ("object", "as_named"):
            raise ValueError(f"part_names must be 'object' or 'as_named', got {part_names!r}")
        self.part_names = part_names
        self._feedback: list[str] = []
        self._line_claims: dict[int, list[str]] = {}
        self._turn_line = 0              # reasoning line of the turn now calling tools (B)
        self._line_text: dict[int, str] = {}
        self._reaudited_at = 0           # number of results when open claims were last re-audited
        self.dir = Path(audit_dir)
        if (self.dir / "ledger.jsonl").exists():
            # A retried item must not append to the previous ledger; keep the old one renamed.
            k = 1
            while self.dir.with_name(f"{self.dir.name}.prev{k}").exists():
                k += 1
            self.dir.rename(self.dir.with_name(f"{self.dir.name}.prev{k}"))
        self.ledger = Ledger(self.dir / "ledger.jsonl")
        self.session = session
        self.reasoning_dir = reasoning_dir
        self.reloc = relocalizer
        self.pixel_to_room = pixel_to_room
        self.frame_jpeg = frame_jpeg
        self._ingested_line = 0
        self.perceiver = perceiver
        if identity_check not in ("box", "box+marker") or perception_hold not in ("all", "outside"):
            raise ValueError(f"identity_check={identity_check!r} perception_hold={perception_hold!r}")
        self.identity_check, self.perception_hold = identity_check, perception_hold
        if act not in ("block", "advise", "force"):
            raise ValueError(f"act must be 'block', 'advise' or 'force', got {act!r}")
        self._forced: dict[str, dict] = {}
        self.visible, self.act = visible, act
        if perception_feedback not in ("all", "outside"):
            raise ValueError(f"perception_feedback must be 'all' or 'outside', got {perception_feedback!r}")
        self.perception_feedback = perception_feedback
        if report not in ("all", "precise"):
            raise ValueError(f"report must be 'all' or 'precise', got {report!r}")
        self.fix_points, self.report = fix_points, report
        bad = set(force_on) - {"usable", "outside", "notvisible"}
        if bad:
            raise ValueError(f"force_on has unknown kinds {sorted(bad)}")
        self.force_on, self.nv_search = frozenset(force_on), nv_search
        self.keyframe_times, self.question = keyframe_times, question or ""
        self.no_carry = no_carry
        self.verified: list[dict] = []          # {"name", "world"} of clicks that passed
        self.unlocatable: set[str] = set()      # checked names with no verified position after the forced rounds
        self.global_search, self.remember = global_search, remember
        self._globally_searched: set[str] = set()
        self._search_scope: dict[str, str] = {}      # rid -> "video" when the whole video was searched for it
        self._rejected_at: dict[str, float] = {}     # checked name -> time of the first rejected click on it
        self._corrections: list[dict] = []
        self.map_all, self.rollback = map_all, rollback
        self._map_updates: list[dict] = []
        self._unresolved: dict[str, dict] = {}       # checked name -> {"name", "rid" (rollback step), "t", "checks"}
        self._rollback_req: dict | None = None
        self._rolled_back = False
        self.nv_rings = nv_rings
        self._ring_n: dict[str, int] = {}            # checked name -> rings searched
        self._ring_found: dict[str, bool] = {}       # checked name -> did any ring show it
        self.closest_point, self.question_type, self.box_points = closest_point, question_type or "", box_points
        self._pass_ev: dict[str, dict] = {}          # checked name -> last verified {"name", "t", "box", "world"}
        self._cp: dict | None = None
        self._cp_done: set = set()
        self._answer_rejected = False
        self.nv_refocus, self.fix_usable = nv_refocus, fix_usable
        self.watch_accept, self.keep_searching = watch_accept, keep_searching
        self._nv_frame: dict[str, float] = {}       # checked name -> time of the frame it was not visible in
        self.options = [str(o) for o in (options or [])]
        self.bind_coords, self.derive_answer = bind_coords, derive_answer
        self.has_map = has_map
        self._bind_refusals = 0
        self._derive_rejected = False
        self._vboxes: dict[str, dict] = {}         # checked name -> its last verified {"name", "t", "box", "world"}

    # ------------------------------------------------------------------ gate
    def gate(self, tool: str, args: dict) -> str | None:
        """None if `tool` may run now; otherwise the refusal text shown to the agent (and ledgered)."""
        msg = self._gate(tool, args)
        if msg:
            self.ledger.add_refusal(tool, args, msg)
        return msg

    def _gate(self, tool: str, args: dict) -> str | None:
        if tool in EVIDENCE_EXEMPT:
            self.touch()
            return None
        L = self.ledger
        if not self.visible:
            self._ingest_reasoning()
            if not self.live or self.act == "advise":
                return None
            if tool == "point_to_3d":
                return None                 # a click is either the re-click or audited on its own
            held = (lambda c: c.get("forcing")) if self.act == "force" else (lambda c: self._last_outcome(c) == "redo")
            redo = [c for c in L.claims.values() if c["status"] == "pending" and held(c)
                    and not (self._turn_line and c.get("redo_line") == self._turn_line)]
            if not redo or tool in LOOK_TOOLS or (tool in CAMERA_LOOKS and _camera_tools_on()):
                return None
            names = ", ".join(sorted({c.get("name") or "the object" for c in redo}))
            if self.act == "force":
                return (f"REFUSED: your last click on the {names} was rejected and returned no 3D point. Click the "
                        f"{names} again with point_to_3d before other measurements; get_frame, zoom and replay "
                        f"stay available.")
            return (f"REFUSED: an independent look says your last click on the {names} is not on it. Click the "
                    f"{names} again with point_to_3d before other measurements; get_frame, zoom and replay "
                    f"stay available to find a frame that shows it.")
        if not L.results and tool != "video_info":
            return "REFUSED: the first call must be video_info."
        if L.results and L.description is None:
            return ("REFUSED: call describe_video(text) first -- 2-4 sentences on the space, its rooms "
                    "and main objects, from the video_info mosaic. It becomes the first entry of the "
                    "cognitive map.")
        self._ingest_reasoning()
        pending = [c for c in L.claims.values() if c["status"] == "pending"]
        if self.mode == "B" and not self.live:
            return None
        if self.nv_refocus and tool == "point_to_3d" and self._nv_frame:
            prev = L.claims.get(args.get("redo_of") or "")
            name = args.get("target") or (prev.get("name") if prev else None) or self._named(args)
            t0 = self._nv_frame.get(self._key(str(name))) if name else None
            if t0 is not None and args.get("timestamp") is not None and abs(float(args["timestamp"]) - t0) < 0.5:
                return (f"REFUSED: the {name} is not visible at t={t0:.2f}s, so a click there cannot be verified. "
                        f"Fetch a frame from another part of the video that shows the {name}, then click it there.")
        if self.bind_coords and tool in BIND_TOOLS:
            msg = self._bind_check(tool, args)
            if msg:
                return msg
        if self.mode == "B" and tool == "point_to_3d" and not args.get("redo_of"):
            held = self._perception_hold(args)
            if held is not None:
                return held
        if self.mode == "B":
            # A redo blocks only calls from a later turn: same-turn calls predate its verdict.
            redo = [c for c in pending if self._last_outcome(c) == "redo"
                    and not (self._turn_line and c.get("redo_line") == self._turn_line)]
            if not redo or tool in LOOK_TOOLS or (tool in CAMERA_LOOKS and _camera_tools_on()):
                return None
            if tool == "point_to_3d" and args.get("redo_of") in {c["id"] for c in redo}:
                return None
            if (tool == "point_to_3d" and not args.get("target") and not args.get("redo_of")
                    and self._implicit_redo(self._named(args)) in {c["id"] for c in redo}):
                return None                       # names the refused object on the map: it is the redo
            return self._refusal(redo, [])
        if not pending:
            return None
        redo = [c for c in pending if self._last_outcome(c) == "redo"]
        undeclared = [c for c in pending if c["type"] == "undeclared"]
        if redo and not undeclared and args.get("redo_of") in {c["id"] for c in redo}:
            return None
        return self._refusal(redo, undeclared)

    def _refusal(self, redo: list[dict], undeclared: list[dict]) -> str:
        lines = ["REFUSED: audits of the current step are not clear. Resolve these first:"]
        for c in redo:
            if self.mode == "B":
                name = c.get("name") or (c["subject"][0] if c["subject"] else "the object")
                lines.append(f"- {c['id']} (identity: {name}) needs a REDO: click it again with "
                             f"point_to_3d(..., target=\"{name}\", redo_of=\"{c['id']}\"); get_frame, zoom "
                             f"and replay stay available to find a frame that shows it. "
                             f"Last verdict: {self._last_message(c)}")
                continue
            tool = self._source_tool(c) or "the source tool"
            lines.append(f"- {c['id']} ({c['type']}, subject {c['subject'] or '-'}) needs a REDO: call "
                         f"{tool} again with redo_of=\"{c['id']}\", then "
                         f"claim([{{\"claim_id\": \"{c['id']}\", ...same claim with the new source...}}]). "
                         f"Last verdict: {self._last_message(c)}")
        for c in undeclared:
            v = c["value"]
            unit = c.get("unit") or ""
            lines.append(
                f"- {c['id']}: you used \"{c.get('mention_text') or v}\" in your reasoning but did not "
                f"claim it. Either declare it with its source, e.g. "
                f"claim([{{\"claim_id\": \"{c['id']}\", \"type\": \"{c.get('as_type', 'number')}\", "
                f"\"value\": {json.dumps(v)}, \"unit\": \"{unit}\", \"source\": \"rK.<field>\"}}]) "
                f"or withdraw it with claim([{{\"claim_id\": \"{c['id']}\", \"retract\": true}}]).")
        return "\n".join(lines)

    # ------------------------------------------------------------------ results
    def record(self, tool: str, args: dict, fields: dict, frames: list[dict],
               tiles: dict | None = None, images: list[str] | None = None) -> str:
        rid = self.ledger.add_result(tool, args, fields, frames, tiles=tiles, images=images,
                                     redo_of=args.get("redo_of"))
        if tool in ("get_frame", "zoom") and args.get("timestamp") is not None:
            self._perception_seen(float(args["timestamp"]))
        if self.rollback and self._unresolved and tool in LOOK_TOOLS:
            self._watch(rid, tool, args, frames)
        if self.mode == "B" and tool == "point_to_3d" and not self.visible:
            target = args.get("target") or args.get("object") or args.get("name")
            if target:
                redo_of = next((c["id"] for c in self.ledger.claims.values()
                                if c["type"] == "identity" and c["status"] == "pending"
                                and same_object(c.get("name") or "", str(target))), None)
                self._auto_identity(rid, str(target), redo_of)
            return rid
        if self.mode == "B" and tool == "point_to_3d":
            target = args.get("target")
            redo_of = args.get("redo_of")
            prev = self.ledger.claims.get(redo_of or "")
            if not target and prev is not None and prev["type"] == "identity":
                target = prev.get("name") or (prev["subject"][0] if prev["subject"] else None)
            if not target and not redo_of:
                # Some models name the clicked object only through the map arguments.
                target = self._named(args)
                redo_of = self._implicit_redo(target)
            if target:
                self._auto_identity(rid, str(target), redo_of)
        return rid

    @staticmethod
    def _named(args: dict) -> str | None:
        """The object a click names without `target`: its map name, else its map id read as words."""
        n = args.get("name") or str(args.get("object") or "").replace("_", " ").strip()
        return str(n) if n else None

    def _implicit_redo(self, name: str | None) -> str | None:
        """The pending identity claim a click re-attempts by naming the same object."""
        if not name:
            return None
        return next((c["id"] for c in self.ledger.claims.values()
                     if c["type"] == "identity" and c["status"] == "pending"
                     and same_object(c.get("name") or "", str(name))), None)

    def _auto_identity(self, rid: str, target: str, redo_of: str | None) -> None:
        """Mode B: a click that names its target gets the identity check at once."""
        L = self.ledger
        prev = L.claims.get(redo_of) if redo_of else None
        if prev is not None and prev["type"] == "identity":
            cid = prev["id"]
            redo_count = prev["redo_count"] + (1 if self._last_outcome(prev) == "redo" else 0)
            L.update_claim(cid, source=rid, redo_count=redo_count, name=target, subject=[target])
            if prev["status"] != "pending":
                L.set_status(cid, "pending", "re-clicked")
        else:
            cid = L.add_claim("identity", None, "", rid, [target], None, "auto", L.step, name=target)
        out = self._audit(cid)
        if out["verdict"] == "redo":
            L.update_claim(cid, redo_line=self._turn_line)
        if self.act == "force" and L.claims[cid].get("forcing"):
            L.update_claim(cid, forcing=False)
        # Under fix_usable a fixed point counts as a verified position.
        fixed = (((out.get("evidence") or {}).get("fix") or {}).get("world")
                 if out["verdict"] == "fix" and self.fix_usable else None)
        if fixed and self.visible:
            self._feedback.append(f"[audit] FIXED: {out['message']}")
        if out["verdict"] == "pass" or fixed:
            w = fixed or L.results[rid]["fields"].get("world")
            if w:
                self.verified.append({"name": target, "world": [float(x) for x in w]})
            self.unlocatable.discard(self._key(target))
            wrong_t = self._rejected_at.pop(self._key(target), None)
            if self.remember and w and wrong_t is not None:
                self._correction(cid, rid, target, [float(x) for x in w], wrong_t)
            elif self.map_all and w:
                self._map_updates.append({"kind": "verified", "name": target, "world": [round(float(x), 3) for x in w],
                                          "t": round(self._click_time(rid), 2)})
            if self.rollback and w and self._key(target) in self._unresolved and not self._rolled_back:
                self._request_rollback(cid, rid, target, [float(x) for x in w])
            if self.closest_point and self.question_type == "object_abs_distance" and w:
                self._note_pass(target, out.get("evidence") or {}, [float(x) for x in w])
            if self.derive_answer and w:
                self._keep_box(target, out.get("evidence") or {}, [float(x) for x in w])
        if (self.visible and self.no_carry and self.act == "force" and out["status"] != "cleared"
                and out["verdict"] not in ("pass", "unavailable") and not fixed):
            # The failed point is withheld (the checked or found frame is returned instead); after MAX_REDOS
            # rejections the object cannot be located.
            ev = out.get("evidence") or {}
            n = int(L.claims[cid].get("forced") or 0)
            if n < MAX_REDOS:
                found = (self._find_elsewhere(rid, target, first=n == 0) if (ev.get("reply") or {}).get("not_visible")
                         and self.nv_search and self._q_object(target) else None)
                key = self._key(target)
                if self.nv_rings and found is None and self._ring_n.get(key) == 2 and not self._ring_found.get(key):
                    self._cannot_locate(cid, rid, target)          # neither ring shows it
                    return
                self._force(cid, rid, target, out, n + 1, found=found)
            else:
                self._cannot_locate(cid, rid, target)
            return
        if out["status"] != "cleared" and not self.visible:
            ev = out.get("evidence") or {}
            kind = ("usable" if out.get("check") == "usable" else
                    "outside" if (ev.get("inside") is False or out["verdict"] == "fix") else
                    "notvisible" if (ev.get("reply") or {}).get("not_visible") else None)
            precise = kind in ("usable", "outside")
            if self.act == "force" and (kind in self.force_on or (self.no_carry and kind)):
                n = int(L.claims[cid].get("forced") or 0)
                if n < MAX_REDOS:
                    if kind != "notvisible":
                        self._force(cid, rid, target, out, n + 1)
                        return
                    found = (self._find_elsewhere(rid, target, first=n == 0)
                             if self.nv_search and self._q_object(target) else None)
                    if found or self.no_carry:
                        self._force(cid, rid, target, out, n + 1, found=found)
                    return                      # "not visible" without a found frame stays silent
                if self.no_carry:
                    self._cannot_locate(cid, rid, target)
                    return
                if L.claims[cid]["status"] == "pending":
                    L.set_status(cid, "open", f"accepted after {MAX_REDOS} forced redos")
            if self.act == "force" and kind == "outside" and "outside" not in self.force_on:
                return                          # ledgered only
            if self.report == "precise" and not precise:
                return
            if out["verdict"] == "fix":
                self._feedback.append(f"[audit] {out['message']}")
                return
            if out["verdict"] in ("redo", "fail"):
                self._feedback.append(f"[audit] an independent look says your click is not on the {target}: "
                                      f"{self._plain(out['message'])} Click the {target} again before relying "
                                      f"on this point." + ("" if self.act != "block" else
                                                           " Other measurements wait until you do."))
        elif out["status"] != "cleared":
            self._feedback.append(f"[audit] {cid} (identity: {target} at {rid}) {out['status'].upper()}: "
                                  f"{out['message']}" + (
                                      f' -- call point_to_3d(..., target="{target}", redo_of="{cid}")'
                                      if out["status"] == "pending" else ""))

    def _force(self, cid: str, rid: str, target: str, out: dict, n: int, found: dict | None = None) -> None:
        """Reject the click: the checked frame, marked, is returned instead of its 3D point (with `found`, the frame
        where the auditor found the object)."""
        L = self.ledger
        ev = out.get("evidence") or {}
        res = L.results[rid]
        a = res["args"]
        t = float(ev.get("t", res["fields"].get("timestamp_used", a.get("timestamp", 0.0))))
        boxes = [[float(x) for x in b] for b in ((ev.get("reply") or {}).get("boxes") or [])]
        u, v = float(a.get("u", 0.5)), float(a.get("v", 0.5))
        if L.claims[cid]["status"] != "pending":
            L.set_status(cid, "pending", "forced redo")
        L.update_claim(cid, forced=n, forcing=True, redo_line=self._turn_line)
        self._rejected_at.setdefault(self._key(target), t)
        if found:
            tk, b = found["t"], found["box"]
            self._feedback.append(
                f"[audit] REJECTED: an independent look does not find the {target} in the frame you clicked "
                f"(t={t:.2f}s), so no 3D point is returned for this click. It is visible at t={tk:.2f}s, inside the "
                f"green box ({b[0]:.2f}, {b[1]:.2f})-({b[2]:.2f}, {b[3]:.2f}) of the attached frame. Click the "
                f"{target} there with point_to_3d (timestamp={tk:.2f}) before other measurements.")
            self._forced[rid] = {"t": tk, "click": None, "boxes": [b], "name": target, "n": n}
            self._visible_words(cid, target, redo=True)
            return
        if (ev.get("reply") or {}).get("not_visible") and out.get("check") != "usable":
            why = (f"an independent look does not find the {target} in the frame you clicked (t={t:.2f}s), nor in the "
                   f"frames around it" + (", nor anywhere else in the video" if self._search_scope.get(rid) == "video"
                                          else ""))
            if self.nv_refocus:
                self._nv_frame[self._key(target)] = t
                self._feedback.append(
                    f"[audit] REJECTED: {why}, so no 3D point is returned for this click. The {target} is not visible "
                    f"at t={t:.2f}s: do not click it there again. Look for it in another part of the video (replay "
                    f"another time range, or get_frame at other times), then click the {target} on a frame where you "
                    f"can see it before other measurements.")
                self._forced[rid] = {"t": t, "click": [u, v], "boxes": boxes, "name": target, "n": n}
                self._visible_words(cid, target, redo=True)
                return
        elif out.get("check") == "usable":
            why = f"the clicked pixel ({u:.2f}, {v:.2f}) has no reliable depth"
        else:
            why = f"your click ({u:.2f}, {v:.2f}) is not on the {target}"
        where = ("; an independent look finds it inside the green box " + ", ".join(
            f"({b[0]:.2f}, {b[1]:.2f})-({b[2]:.2f}, {b[3]:.2f})" for b in boxes[:3])) if boxes else ""
        self._feedback.append(
            f"[audit] REJECTED: {why}, so no 3D point is returned for this click{where}. The attached frame "
            f"(t={t:.2f}s) shows your click as a red ring" + (f" and the {target} in green" if boxes else "") +
            f". Look at it and click the {target} again with point_to_3d (timestamp={t:.2f}) before other "
            f"measurements.")
        self._forced[rid] = {"t": t, "click": [u, v], "boxes": boxes, "name": target, "n": n}
        self._visible_words(cid, target, redo=True)

    def _key(self, name: str) -> str:
        return (checked_name(name) if self.part_names == "object" else str(name)).lower().strip()

    def _verified_for(self, name: str) -> list[dict]:
        return [v for v in self.verified if same_object(v["name"], name) or self._key(v["name"]) == self._key(name)]

    def _cannot_locate(self, cid: str, rid: str, target: str) -> None:
        """Forced rounds spent and the click still fails: withhold the point; without an earlier verified click the
        object has no position."""
        L = self.ledger
        res = L.results[rid]
        a = res["args"]
        t = float(res["fields"].get("timestamp_used", a.get("timestamp", 0.0)))
        L.set_status(cid, "open", f"cannot be located after {MAX_REDOS} forced redos")
        self._rejected_at.setdefault(self._key(target), t)
        L.update_claim(cid, forcing=False, unlocatable=True)
        prior = self._verified_for(target)
        if prior:
            w = [round(x, 3) for x in prior[-1]["world"]]
            self._feedback.append(
                f"[audit] REJECTED again: no 3D point is returned for this click. The {target}'s verified position "
                f"is still {w}, from your earlier click; use that one.")
        else:
            self.unlocatable.add(self._key(target))
            self._feedback.append(
                f"[audit] NOT LOCATED YET: independent checks rejected every click on the {target} so far, so no "
                f"position for the {target} is available yet. Do not use any position for the {target} until a click "
                f"on it is verified. Look for it in another part of the video (replay another time range, or get_frame "
                f"at other times) and click it on a frame where you can see it." if self.keep_searching else
                f"[audit] CANNOT LOCATE the {target}: independent checks rejected every click on it, so no "
                f"position for the {target} is available. Do not use any position for the {target}; answer from "
                f"the other evidence, or say that it cannot be determined.")
            if self.map_all:
                self._map_updates.append({"kind": "unresolved", "name": target, "t": round(t, 2)})
            if self.rollback and not self._rolled_back and self._q_object(target):
                self._unresolved.setdefault(self._key(target), {"name": target, "rid": rid, "t": t, "checks": 0,
                                                                "cid": cid})
        L._write({"kind": "unlocatable", "claim": cid, "result": rid, "name": target, "kept_prior": bool(prior),
                  "step": L.step})
        self._forced[rid] = {"t": t, "click": None, "boxes": [], "name": target, "n": MAX_REDOS, "text_only": True}
        self._visible_words(cid, target, redo=False)

    def audit_map_patch(self, patch: dict) -> tuple[dict, list[str]]:
        """Drop hand-written map positions that are not within 0.3 m of a verified click on that object."""
        if not isinstance(patch, dict) or not isinstance(patch.get("objects"), list):
            return patch, []
        notes, objs = [], []
        for o in patch["objects"]:
            if not isinstance(o, dict) or o.get("world") is None:
                objs.append(o)
                continue
            names = [str(x) for x in (o.get("id"), o.get("name")) if x]
            try:
                w = [float(x) for x in o["world"]]
            except (TypeError, ValueError):
                w = None
            ok = w is not None and any(math.dist(w[:3], v["world"][:3]) <= 0.3
                                       for n in names for v in self._verified_for(n))
            if ok:
                objs.append(o)
                continue
            label = o.get("name") or o.get("id") or "object"
            objs.append({k: v for k, v in o.items() if k != "world"})
            if any(self._key(n) in self.unlocatable for n in names):
                notes.append(f"{label}: could not be located, so no position is recorded")
            else:
                notes.append(f"{label}: position not recorded -- it does not match a verified point_to_3d result "
                             f"for it (click it with point_to_3d)")
        self.ledger._write({"kind": "map_patch_audit", "dropped": notes, "step": self.ledger.step})
        return {**patch, "objects": objs}, notes

    def _q_object(self, target: str) -> bool:
        """Does the question name this object (word match on the checked name)?"""
        q = set(re.findall(r"[a-z]+", self.question.lower()))
        name = checked_name(target) if self.part_names == "object" else target
        return any(w in q for w in re.findall(r"[a-z]+", str(name).lower()) if len(w) >= 3 and w not in STOP)

    def _nv_search(self, rid: str, target: str, ts: list[float] | None = None, ring: int | None = None) -> dict | None:
        """The neighbouring keyframe that shows the object and its box there, or None. Ledgered."""
        if not self._can_search():
            return None
        t = self._click_time(rid)
        ts = neighbour_times(self.keyframe_times(), t) if ts is None else ts
        name = checked_name(target) if self.part_names == "object" else target
        rec = {"kind": "nv_search", "result": rid, "name": name, "t": t, "tiles": ts, "step": self.ledger.step,
               **({"ring": ring} if ring else {})}
        found = None
        if ts:
            found, rec["pick"], reply = self._grid_look(ts, name)
            if reply is not None:
                rec["reply"] = reply
        rec["found"] = found
        self.ledger._write(rec)
        return found

    def _global_search(self, rid: str, target: str) -> dict | None:
        """Like _nv_search over the whole video, one lettered grid at a time until the object is found. Ledgered."""
        if not self._can_search():
            return None
        t = self._click_time(rid)
        grids = global_grids(self.keyframe_times(), t)
        name = checked_name(target) if self.part_names == "object" else target
        rec = {"kind": "global_search", "result": rid, "name": name, "t": t, "grids": grids, "looks": [],
               "step": self.ledger.step}
        found = None
        for ts in grids:
            found, pick, reply = self._grid_look(ts, name)
            rec["looks"].append({"pick": pick, "reply": reply})
            if found:
                break
        rec["found"] = found
        self._search_scope[rid] = "video"
        self.ledger._write(rec)
        return found

    def _find_elsewhere(self, rid: str, target: str, first: bool) -> dict | None:
        """Where else the object is visible: rings, the neighbourhood, or (global_search) the whole video once."""
        if self.nv_rings:
            key = self._key(target)
            k = self._ring_n.get(key, 0) + 1
            if k > 2 or not self._can_search():
                return None
            lo, hi = (0.0, 3.0) if k == 1 else (3.0, 6.0)
            found = self._nv_search(rid, target, ts=ring_times(self.keyframe_times(), self._click_time(rid), lo, hi),
                                    ring=k)
            self._ring_n[key] = k
            self._ring_found[key] = self._ring_found.get(key, False) or found is not None
            return found
        if not self.global_search:
            return self._nv_search(rid, target)
        key = self._key(target)
        if first or key in self._globally_searched:
            found = self._nv_search(rid, target)
            if found or key in self._globally_searched:
                return found
        self._globally_searched.add(key)
        return self._global_search(rid, target)

    def _can_search(self) -> bool:
        return not (self.keyframe_times is None or self.frame_jpeg is None or self.pixel_to_room is None
                    or not hasattr(self.reloc, "pick_tile"))

    def _click_time(self, rid: str) -> float:
        res = self.ledger.results[rid]
        return float(res["fields"].get("timestamp_used", res["args"].get("timestamp", 0.0)))

    def _grid_look(self, ts: list[float], name: str) -> tuple[dict | None, dict | None, dict | None]:
        """A mosaic of `ts` picks a frame, a box look finds the object there, a pixel with depth gives its 3D point.
        Returns (found, pick, reply); found is None if any step fails."""
        jpegs = [self.frame_jpeg(x) for x in ts]
        pick = self.reloc.pick_tile(letter_grid(jpegs), name, len(ts))
        if not pick or LETTERS.index(pick["tile"]) >= len(ts):
            return None, pick, None
        k = LETTERS.index(pick["tile"])
        out = self.reloc.locate(jpegs[k], name)
        reply = {x: out.get(x) for x in ("ok", "boxes", "not_visible")}
        hint = pick.get("box") or [0.5, 0.5, 0.5, 0.5]
        fix = self._fix_from_boxes(ts[k], out, {"u": (hint[0] + hint[2]) / 2, "v": (hint[1] + hint[3]) / 2})
        if not fix:
            return None, pick, reply
        boxes = out.get("boxes") or []
        b = min(boxes, key=lambda b: ((b[0] + b[2]) / 2 - fix["uv"][0]) ** 2 + ((b[1] + b[3]) / 2 - fix["uv"][1]) ** 2)
        return {"t": ts[k], "box": [round(float(x), 3) for x in b], "fix": fix}, pick, reply

    def _correction(self, cid: str, rid: str, target: str, world: list[float], wrong_t: float) -> None:
        """A click passed on a previously rejected object: report it and keep it for the map."""
        t = self._click_time(rid)
        w = [round(x, 3) for x in world]
        c = {"name": target, "world": w, "t": round(t, 2), "wrong_t": round(float(wrong_t), 2)}
        self._corrections.append(c)
        self.ledger._write({"kind": "corrected", "claim": cid, "result": rid, **c, "step": self.ledger.step})
        self._feedback.append(
            f"[audit] {cid} (identity: {target}) VERIFIED after correction: the {target} is at {w}, seen at t={t:.2f}s "
            f"(your earlier click at t={wrong_t:.2f}s was not on it). This is now on the cognitive map as the "
            f"verified {target}; use this position for the {target} from now on.")

    WATCH_MAX = 6          # looks spent watching fetched frames for one unresolved object

    def _watch(self, rid: str, tool: str, args: dict, frames: list[dict]) -> None:
        """Mark unresolved objects on a look result and check a fetched frame for one of them."""
        U = list(self._unresolved.values())
        names = ", ".join(f"the {u['name']} (step {u['rid']})" for u in U)
        self._feedback.append(
            f"[audit] UNRESOLVED: {names} still has no verified position. If a frame shows it, click it with "
            f"point_to_3d(target=\"{U[0]['name']}\"); a verified click sends you back to that step, with everything "
            f"verified since kept on your cognitive map.")
        t = frames[0]["t"] if frames and frames[0].get("t") is not None else args.get("timestamp")
        if tool != "get_frame" or t is None or self.reloc is None or self.frame_jpeg is None:
            return
        todo = [u for u in U if u["checks"] < self.WATCH_MAX]
        if not todo:
            return
        u = min(todo, key=lambda u: u["checks"])
        u["checks"] += 1
        name = checked_name(u["name"]) if self.part_names == "object" else u["name"]
        out = self.reloc.locate(self.frame_jpeg(float(t)), name)
        boxes = out.get("boxes") or []
        self.ledger._write({"kind": "unresolved_watch", "result": rid, "name": name, "t": float(t),
                            "reply": {x: out.get(x) for x in ("ok", "boxes", "not_visible")}, "step": self.ledger.step})
        if boxes and self.watch_accept:
            b0 = boxes[0]
            fix = self._fix_from_boxes(float(t), out, {"u": (b0[0] + b0[2]) / 2, "v": (b0[1] + b0[3]) / 2})
            if fix:
                self._accept_found(u, rid, [float(x) for x in fix["world"]], float(t), fix["uv"])
                return
        if boxes:
            b = [round(float(x), 2) for x in boxes[0]]
            self._feedback.append(
                f"[audit] the unresolved {u['name']} is visible in this frame (t={float(t):.2f}s) inside the box "
                f"({b[0]:.2f}, {b[1]:.2f})-({b[2]:.2f}, {b[3]:.2f}): click it there with point_to_3d("
                f"timestamp={float(t):.2f}, u={(b[0] + b[2]) / 2:.2f}, v={(b[1] + b[3]) / 2:.2f}, "
                f"target=\"{u['name']}\").")

    def _accept_found(self, u: dict, rid: str, world: list[float], t: float, uv: list[float]) -> None:
        """The watch found an unresolved object with depth inside its box: use it as verified at once (and roll back)."""
        name, key, w = u["name"], self._key(u["name"]), [round(x, 3) for x in world]
        self.verified.append({"name": name, "world": w})
        self.unlocatable.discard(key)
        wrong_t = self._rejected_at.pop(key, None)
        self.ledger._write({"kind": "watch_accept", "result": rid, "name": name, "t": round(t, 2), "uv": uv, "world": w,
                            "step": self.ledger.step})
        if self.remember and wrong_t is not None:
            self._corrections.append({"name": name, "world": w, "t": round(t, 2), "wrong_t": round(float(wrong_t), 2)})
        elif self.map_all:
            self._map_updates.append({"kind": "verified", "name": name, "world": w, "t": round(t, 2)})
        if self.rollback and not self._rolled_back:
            self._request_rollback(u.get("cid") or "", rid, name, world, how="look")
            return
        self._unresolved.pop(key, None)
        self._feedback.append(f"[audit] FOUND the {name} in this frame (t={t:.2f}s) at ({uv[0]:.2f}, {uv[1]:.2f}): its "
                              f"verified position is {w}. Use this position for the {name} from now on.")

    def _request_rollback(self, cid: str, rid: str, target: str, world: list[float], how: str = "click") -> None:
        """An object unlocatable at an earlier step is now verified: request the rollback to that step (once)."""
        u = self._unresolved.pop(self._key(target))
        self._rolled_back = True
        t = self._click_time(rid)
        w = [round(x, 3) for x in world]
        text = (f"[audit] ROLLED BACK to this step ({u['rid']}). The {u['name']} could not be located here, but a later "
                f"{how} found it: the {u['name']} is at {w}, verified at t={t:.2f}s. The steps you took after this "
                f"point were removed" + ("; what they verified is on your cognitive map below" if self.has_map else "")
                + f". Continue from here, using this position for the {u['name']}.")
        self._rollback_req = {"marker": f"[result {u['rid']}]", "result_a": u["rid"], "result_b": rid, "claim": cid,
                              "name": u["name"], "world": w, "t": round(t, 2), "replacement": text}
        self.ledger._write({"kind": "rollback_request", **self._rollback_req, "step": self.ledger.step})

    def _note_pass(self, target: str, ev: dict, world: list[float]) -> None:
        """Keep the verified box of a question object; with two of them, measure their closest points."""
        boxes = (ev.get("reply") or {}).get("boxes") or []
        if not boxes or ev.get("t") is None or not self._q_object(target):
            return
        uv = ev.get("agent_uv") or [0.5, 0.5]
        box = min(boxes, key=lambda b: ((b[0] + b[2]) / 2 - uv[0]) ** 2 + ((b[1] + b[3]) / 2 - uv[1]) ** 2)
        self._pass_ev[self._key(target)] = {"name": target, "t": float(ev["t"]), "box": [float(x) for x in box],
                                            "world": world}
        q = self.question.lower()
        pos = lambda k: min((q.find(w) for w in re.findall(r"[a-z]+", k) if len(w) >= 3 and w in q), default=10 ** 6)
        keys = sorted(self._pass_ev, key=pos)[:2]
        if len(keys) < 2 or self.box_points is None:
            return
        a, b = (self._pass_ev[k] for k in keys)
        sig = (tuple(a["box"]), a["t"], tuple(b["box"]), b["t"])
        if sig in self._cp_done:
            return
        self._cp_done.add(sig)
        A, B = self._pair_points(a, b)
        if A is None or B is None or len(A) == 0 or len(B) == 0:
            return
        d = _cp_distance(A, B)
        click = math.dist(a["world"], b["world"])
        self._cp = {"names": [a["name"], b["name"]], "distance": round(d, 3), "t": [a["t"], b["t"]],
                    "click_distance": round(click, 3)}
        self.ledger._write({"kind": "closest_point", **self._cp, "step": self.ledger.step})
        self._feedback.append(
            f"[audit] CLOSEST POINTS: the verified {a['name']} and {b['name']} are {d:.2f} m apart at their closest "
            f"points, measured from the depth points inside the verified boxes (t={a['t']:.2f}s, t={b['t']:.2f}s). "
            f"The question asks for this distance; your two clicks are {click:.2f} m apart.")

    def _pair_points(self, a: dict, b: dict):
        """The two objects' points; on the same keyframe each excludes the other's box, so overlaps do not give ~0."""
        same = a["t"] == b["t"]
        try:
            return (self.box_points(a["t"], a["box"], exclude=b["box"] if same else None),
                    self.box_points(b["t"], b["box"], exclude=a["box"] if same else None))
        except TypeError:                       # a box_points without `exclude`
            return self.box_points(a["t"], a["box"]), self.box_points(b["t"], b["box"])

    def _closest_answer_check(self, answer: str) -> dict | None:
        """Refuse, once, an abs_distance answer more than 30% from the measured closest-point distance."""
        if not (self.closest_point and self.question_type == "object_abs_distance" and self._cp and self.live) \
                or self._answer_rejected:
            return None
        m = re.findall(r"[-+]?[0-9]*\.?[0-9]+", str(answer))
        if not m:
            return None
        ans, d = float(m[0]), float(self._cp["distance"])
        off = abs(ans - d) / max(d, 0.1)
        self.ledger._write({"kind": "answer_check", "answer": ans, "closest": d, "off": round(off, 3),
                            "refused": off > 0.3, "step": self.ledger.step})
        if off <= 0.3:
            return None
        self._answer_rejected = True
        n1, n2 = self._cp["names"]
        t1, t2 = self._cp["t"]
        msg = (f"[audit] REJECTED answer {ans:g}: the closest points of the {n1} and the {n2} are {d:.2f} m apart "
               f"(depth points inside the verified boxes at t={t1:.2f}s and t={t2:.2f}s); your answer differs by "
               f"{off:.0%}. The question asks for the distance between the closest points, not between your clicks. "
               f"Recheck, then submit again.")
        self.ledger.add_refusal("submit_answer", {"answer": str(answer)}, msg)
        return {"ok": False, "refused": msg}

    # ------------------------------------------------------------------ bind_coords / derive_answer
    def _latest_verified(self) -> list[dict]:
        last: dict[str, dict] = {}
        for v in self.verified:
            last[self._key(v["name"])] = v
        return list(last.values())

    def _bind_check(self, tool: str, args: dict) -> str | None:
        """The points a geometry tool is given must be verified positions (within BIND_TOL_M on the floor plane)."""
        coords = []
        for k in BIND_TOOLS[tool]:
            v = args.get(k)
            if isinstance(v, str):
                try:
                    v = json.loads(v)
                except ValueError:
                    v = None
            if k == "targets":
                coords += [(f"targets[{i}]", t) for i, t in enumerate(v or [])]
            elif v is not None:
                coords.append((k, v))
        known = self._latest_verified()
        bad = []
        for role, xyz in coords:
            try:
                xy = [float(xyz[0]), float(xyz[1])]
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            d = min((math.dist(xy, [float(p["world"][0]), float(p["world"][1])]) for p in known), default=None)
            if d is None or d > BIND_TOL_M:
                bad.append((role, [round(float(x), 2) for x in xyz[:3]]))
        if not bad:
            return None
        if self._bind_refusals >= BIND_MAX:
            self.ledger._write({"kind": "bind_waived", "tool": tool, "unbound": bad, "step": self.ledger.step})
            return None
        self._bind_refusals += 1
        self.ledger._write({"kind": "bind_refusal", "tool": tool, "unbound": bad, "step": self.ledger.step})
        what = ", ".join(f"{r} {x}" for r, x in bad)
        have = ("; ".join(f"{p['name']} {[round(float(x), 2) for x in p['world']]}" for p in known)
                if known else "none yet")
        return (f"REFUSED: {what} {'is' if len(bad) == 1 else 'are'} not the verified position of any object. Every "
                f"point you pass to {tool} must be a verified position (within {BIND_TOL_M:g} m). Verified positions so "
                f"far: {have}. Use one of those for each object, or click the object with point_to_3d first.")

    def _keep_box(self, target: str, ev: dict, world: list[float]) -> None:
        boxes = (ev.get("reply") or {}).get("boxes") or []
        uv = ev.get("agent_uv") or [0.5, 0.5]
        box = (min(boxes, key=lambda b: ((b[0] + b[2]) / 2 - float(uv[0])) ** 2 + ((b[1] + b[3]) / 2 - float(uv[1])) ** 2)
               if boxes else None)
        self._vboxes[self._key(target)] = {"name": target, "t": ev.get("t"), "box": box, "world": world}

    def _options(self) -> list[tuple[str, str]]:
        out = []
        for o in self.options:
            m = re.match(r"\s*\(?([A-Z])[.):]\s*(.+)", o)
            if m:
                out.append((m.group(1), m.group(2).strip()))
        return out

    def _answer_letter(self, answer: str) -> str | None:
        a = str(answer).strip()
        m = re.match(r"\(?([A-Za-z])\)?(?:[.):\s]|$)", a)
        letters = {l for l, _ in self._options()}
        if m and m.group(1).upper() in letters:
            return m.group(1).upper()
        for l, txt in self._options():
            if a.lower() == txt.lower():
                return l
        return None

    def _qpos(self, name: str) -> int:
        """Where the question mentions this object, trying its full name, checked name, then words (head noun first)."""
        q = self.question.lower()
        cands = [name.lower(), checked_name(name).lower()] + [w for w in reversed(re.findall(r"[a-z]+", name.lower()))
                                                              if len(w) >= 3 and w not in STOP]
        for cand in cands:
            for c2 in (cand, cand.rstrip("s")):
                m = re.search(r"\b" + re.escape(c2), q) if c2 else None
                if m:
                    return m.start()
        return -1

    def _derive_check(self, answer: str) -> dict | None:
        if not (self.derive_answer and self.live) or self._derive_rejected:
            return None
        qt = self.question_type or ""
        msg = (self._derive_direction(answer) if qt.startswith("object_rel_direction") else
               self._derive_distance(answer) if qt.startswith("object_rel_distance") else None)
        if not msg:
            return None
        self._derive_rejected = True
        self.ledger.add_refusal("submit_answer", {"answer": str(answer)}, msg)
        return {"ok": False, "refused": msg}

    def _derive_direction(self, answer: str) -> str | None:
        """Derive the direction from the question's stand / face / target roles and the verified positions, labelled by
        the dataset's rule. Silent within DERIVE_MARGIN_DEG of a boundary or if unsure."""
        q = self.question.lower()
        named = [v for v in self._latest_verified() if self._qpos(v["name"]) >= 0]
        roles: dict[str, list] = {"stand": [], "face": [], "other": []}
        for v in named:
            i = self._qpos(v["name"])
            before, after = q[max(0, i - 40):i], q[i:i + 60]
            if re.search(FACE_CUE, before):
                roles["face"].append(v)
            elif re.search(STAND_CUE, before) or re.search(STAND_AFTER, after):
                roles["stand"].append(v)
            else:
                roles["other"].append(v)
        if not (len(roles["stand"]) == 1 and len(roles["face"]) == 1 and len(roles["other"]) == 1):
            return None
        S, F, T = (roles[k][0] for k in ("stand", "face", "other"))
        fx, fy = F["world"][0] - S["world"][0], F["world"][1] - S["world"][1]
        vx, vy = T["world"][0] - S["world"][0], T["world"][1] - S["world"][1]
        if math.hypot(fx, fy) < 0.1 or math.hypot(vx, vy) < 0.1:
            return None
        b = math.degrees(math.atan2(vx * fy - vy * fx, vx * fx + vy * fy))       # + = to the right
        texts = " ".join(t.lower() for _, t in self._options())
        side = "right" if b > 0 else "left"
        if "front-" in texts or "back-" in texts:
            label, margin = ("front-" if abs(b) < 90 else "back-") + side, min(abs(abs(b) - 90), abs(b), 180 - abs(b))
        elif "back" in texts or "behind" in texts:
            label, margin = ("back" if abs(b) >= 135 else side), min(abs(abs(b) - 135), abs(b))
        else:
            label, margin = side, min(abs(b), 180 - abs(b))
        self.ledger._write({"kind": "derive_direction", "stand": S["name"], "face": F["name"], "target": T["name"],
                            "bearing": round(b, 1), "label": label, "margin": round(margin, 1), "step": self.ledger.step})
        if margin < DERIVE_MARGIN_DEG:
            return None
        want = next((l for l, t in self._options() if t.lower() == label or (label == "back" and t.lower() == "behind")),
                    None)
        got = self._answer_letter(answer)
        if want is None or got is None or got == want:
            return None
        return (f"[audit] REJECTED answer {answer}: from the verified positions -- standing at the {S['name']} "
                f"{[round(x, 2) for x in S['world']]}, facing the {F['name']} {[round(x, 2) for x in F['world']]} -- the "
                f"{T['name']} {[round(x, 2) for x in T['world']]} is at {b:+.0f} degrees, which is {label} ({want}). "
                f"Recheck, then submit again.")

    def _derive_distance(self, answer: str) -> str | None:
        """Require every candidate verified, then check the nearest (farthest) candidate by closest points."""
        cands = self._options()
        if not cands:
            return None
        is_cand = lambda n: any(same_object(n, t) or self._key(n) == self._key(t) for _, t in cands)
        refs = [v for k, v in self._vboxes.items() if self._qpos(v["name"]) >= 0 and not is_cand(v["name"])]
        found = {l: next((v for v in self._vboxes.values() if same_object(v["name"], t) or self._key(v["name"]) ==
                          self._key(t)), None) for l, t in cands}
        missing = [t for l, t in cands if found[l] is None and self._key(t) not in self.unlocatable]
        if missing or not refs:
            what = (", ".join(f"the {m}" for m in missing) + (" and " if missing and not refs else "") +
                    ("the object the question measures from" if not refs else ""))
            self.ledger._write({"kind": "derive_incomplete", "missing": missing, "reference": bool(refs),
                                "step": self.ledger.step})
            return (f"[audit] REJECTED answer {answer}: the ranking needs a verified position for every object it "
                    f"compares, and {what} {'has' if len(missing) + (not refs) == 1 else 'have'} none yet. Click each "
                    f"with point_to_3d (target=...) -- if one cannot be found anywhere, say so -- then submit again.")
        R = refs[0]
        far = bool(re.search(r"farthest|furthest", self.question.lower()))
        dist = {}
        for l, _ in cands:
            v = found[l]
            if v is None:
                continue
            dist[l] = self._closest(R, v)
        if len(dist) < 2:
            return None
        best = (max if far else min)(dist, key=dist.get)
        got = self._answer_letter(answer)
        self.ledger._write({"kind": "derive_distance", "reference": R["name"], "distances": dist, "best": best,
                            "answer": got, "step": self.ledger.step})
        if got is None or got == best or got not in dist:
            return None
        if abs(dist[got] - dist[best]) / max(dist[best], 0.1) < DERIVE_MARGIN_REL:
            return None
        names = dict(cands)
        table = ", ".join(f"{names[l]} {dist[l]:.2f} m" for l in sorted(dist, key=dist.get))
        return (f"[audit] REJECTED answer {answer}: measured from the closest points of the verified objects, the "
                f"distances to the {R['name']} are: {table}. The {'farthest' if far else 'closest'} is the "
                f"{names[best]} ({best}). Recheck, then submit again.")

    def _closest(self, a: dict, b: dict) -> float:
        if self.box_points is not None and a.get("box") and b.get("box") and a.get("t") is not None and b.get("t") is not None:
            A, B = self.box_points(a["t"], a["box"]), self.box_points(b["t"], b["box"])
            if A is not None and B is not None and len(A) and len(B):
                import numpy as np
                A, B = np.asarray(A, float), np.asarray(B, float)
                rng = np.random.default_rng(0)
                A = A[rng.choice(len(A), min(len(A), 1500), replace=False)]
                B = B[rng.choice(len(B), min(len(B), 1500), replace=False)]
                return round(float(np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min()), 3)
        return round(math.dist(a["world"], b["world"]), 3)

    def pop_map_updates(self) -> list[dict]:
        """Map updates since the last call: {"kind": verified|unresolved, "name", ...}."""
        out, self._map_updates = self._map_updates, []
        return out if self.live else []

    def pop_rollback(self) -> dict | None:
        """The rollback request, once."""
        out, self._rollback_req = self._rollback_req, None
        return out if self.live else None

    def pop_corrections(self) -> list[dict]:
        """Corrections since the last call: {"name", "world", "t", "wrong_t"}."""
        out, self._corrections = self._corrections, []
        return out if self.live else []

    def _visible_words(self, cid: str, target: str, redo: bool) -> None:
        """Rewrite the last [audit] line in the visible protocol: claim id first, plus the expected redo_of call."""
        if not self.visible or not self._feedback:
            return
        line = self._feedback[-1].replace("[audit] ", f"[audit] {cid} (identity: {target}) ", 1)
        if redo:
            line += f' Call point_to_3d(..., target="{target}", redo_of="{cid}") on the {target}.'
        else:
            line += " No redo is needed."
        self._feedback[-1] = line

    # State carried into the replayed no-rollback branch of a rollback fork; the branch's own configuration is not.
    FORK_STATE = ("verified", "unlocatable", "_globally_searched", "_search_scope", "_rejected_at", "_unresolved",
                  "_rolled_back", "_ring_n", "_ring_found", "_pass_ev", "_cp", "_cp_done", "_answer_rejected",
                  "_nv_frame", "_bind_refusals", "_derive_rejected", "_vboxes")
    FORK_LEDGER = ("results", "claims", "verdicts", "description", "answer", "refusals", "step", "_n")

    def export_state(self) -> dict:
        import copy
        return {"session": {k: copy.deepcopy(getattr(self, k)) for k in self.FORK_STATE},
                "ledger": {k: copy.deepcopy(getattr(self.ledger, k)) for k in self.FORK_LEDGER}}

    def import_state(self, st: dict) -> None:
        for k, v in (st.get("session") or {}).items():
            if k in self.FORK_STATE:
                setattr(self, k, v)
        for k, v in (st.get("ledger") or {}).items():
            if k in self.FORK_LEDGER:
                setattr(self.ledger, k, v)
        self.ledger._write({"kind": "fork_resume", "results": len(self.ledger.results), "step": self.ledger.step})

    def pop_forced(self, rid: str) -> dict | None:
        """The rejected click's frame to show (t, click, boxes), once; None if not rejected or in shadow mode."""
        out = self._forced.pop(rid, None)
        if out is not None and not self.live:
            self.ledger._write({"kind": "forced_shadow", "result": rid, "name": out.get("name"), "step": self.ledger.step})
            return None
        return out

    def touch(self) -> None:
        """Mode B: audit the reasoning of a turn whose calls are all exempt tools."""
        if self.mode == "B":
            self._ingest_reasoning()

    def pop_feedback(self, rid: str | None = None) -> list[str]:
        """The [audit] lines for the reply being sent; with `rid`, ledgered as what the agent was told."""
        out, self._feedback = self._feedback, []
        if not self.live:
            if out:
                self.ledger._write({"kind": "feedback_shadow", "result": rid, "lines": out,
                                    "step": self.ledger.step})
            return []
        if out and rid:
            self.ledger._write({"kind": "feedback", "result": rid, "lines": out, "step": self.ledger.step})
        return out

    # ------------------------------------------------------------------ reasoning backstop
    def _ingest_reasoning(self) -> None:
        if self.mode == "B":
            self._ingest_all_b()
            return
        text, ref = read_last_turn(self.reasoning_dir, self.session)
        L = self.ledger
        if ref is None or ref["line"] <= self._ingested_line:
            return
        self._ingested_line = ref["line"]
        if not L.results:            # the turn that issues the first call: nothing to reason about
            return
        latest = max(L.results, key=lambda r: L.results[r]["step"])
        L.set_reasoning_ref(latest, ref)
        known = [c for c in L.claims.values() if c["status"] not in ("rejected",)]
        for m in extract(text):
            if any(self._claim_matches(c, m) for c in known):
                continue
            src = None
            for rid in sorted(L.results, key=lambda r: -L.results[r]["step"]):
                src = find_in_fields(m, L.results[rid]["fields"], rid)
                if src:
                    break
            as_type = m["type"]
            cid = L.add_claim("undeclared" if src is None else as_type, m["value"], m["unit"], src,
                              [], None, "extracted", L.step, mention_text=m["text"],
                              as_type=as_type, reasoning_ref=ref)
            if src is not None:
                L.add_verdict(cid, "match", "pass", {"matched_source": src, "mention": m["text"]})
                L.set_status(cid, "cleared", f"matched {src}")
            known.append(L.claims[cid])

    @staticmethod
    def _claim_matches(c: dict, m: dict) -> bool:
        t = c.get("as_type", c["type"]) if c["type"] == "undeclared" else c["type"]
        if t != m["type"]:
            return False
        for v in (c.get("fixed_value"), c.get("value")):
            if v is not None and matches_value(m, v, c.get("unit") or ""):
                return True
        return False

    def _ingest_all_b(self) -> None:
        L = self.ledger
        for text, ref in read_turns(self.reasoning_dir, self.session, self._ingested_line):
            self._ingested_line = ref["line"]
            self._turn_line = ref["line"]
            if not L.results:        # the turn that issues the first call: nothing to reason about
                continue
            latest = max(L.results, key=lambda r: L.results[r]["step"])
            L.set_reasoning_ref(latest, ref)
            self._line_text[ref["line"]] = text
            if self.perceiver is not None:
                self._perceive(text, ref)
            if self.audit_values:
                self._ingest_b(text, ref)
        if self.audit_values and len(L.results) > self._reaudited_at:
            self._reaudit_open()

    def _reaudit_open(self) -> None:
        """Re-resolve each open unsourced value in its own turn's text against the current results. A pass makes it
        `consistent`, never `cleared`: it was not traced when written."""
        L = self.ledger
        self._reaudited_at = len(L.results)
        results = list(L.results.values())
        for c in list(L.claims.values()):
            if c["status"] != "open" or c.get("origin") != "extracted" or c["type"] == "identity":
                continue
            if (self._last_verdict(c) or {}).get("check") != "unsourced":
                continue
            line = (c.get("reasoning_ref") or {}).get("line")
            text = self._line_text.get(line)
            if not text or not c.get("mention_text"):
                continue
            i = text.find(c["mention_text"])
            if i < 0:
                continue
            m = {"type": c["type"], "value": c["value"], "unit": c.get("unit") or "",
                 "text": c["mention_text"], "start": i + (len(c["mention_text"]) - len(c["mention_text"].lstrip())),
                 "end": i + len(c["mention_text"])}
            try:
                r = resolve_mention(m, text, results, self._safe_resolve)
            except Exception:                            # noqa: BLE001
                continue
            if r["outcome"] == "pass":
                L.add_verdict(c["id"], "re-audit:" + r["check"], "pass",
                              {**r["evidence"], "source": r["source"], "derivation": r["derivation"]})
                L.update_claim(c["id"], source=r["source"], derivation=r["derivation"])
                L.set_status(c["id"], "consistent", f"later evidence agrees ({r['check']})")

    def _ingest_b(self, text: str, ref: dict) -> None:
        """Mode B: every value in the turn becomes a claim the auditor resolves itself; nothing blocks.

        A mention reuses an earlier claim only if it is an exact duplicate (same value, source/derivation and verdict),
        so a guess is never merged into a cited value.
        """
        L = self.ledger
        results = list(L.results.values())
        seen: list[str] = []
        for m in extract(text, directions="cited"):
            try:
                r = resolve_mention(m, text, results, self._safe_resolve)
            except Exception as exc:                     # noqa: BLE001 -- never fail the agent's call
                r = {"check": "unsourced", "outcome": "open", "source": None, "derivation": None,
                     "fixed": None, "evidence": {"mention": m["text"], "reason": f"resolver error: {exc!r}"[:200]}}
            # Duplicates of any outcome are reused, so a guess repeated every turn stays one claim.
            hit = next((c for c in L.claims.values() if c["type"] == m["type"]
                        and c.get("origin") == "extracted"
                        and c.get("source") == r["source"] and c.get("derivation") == r["derivation"]
                        and (self._last_verdict(c) or {}).get("check") == r["check"]
                        and (self._last_verdict(c) or {}).get("outcome") == r["outcome"]
                        and self._claim_matches(c, m)), None)
            if hit is not None:
                seen.append(hit["id"])
                continue
            cid = L.add_claim(m["type"], m["value"], m["unit"], r["source"], [], r["derivation"],
                              "extracted", L.step, mention_text=m["text"], reasoning_ref=ref)
            L.add_verdict(cid, r["check"], r["outcome"], {**r["evidence"], "source": r["source"],
                                                         "derivation": r["derivation"]})
            if r["outcome"] == "pass":
                L.set_status(cid, "consistent" if r["check"] in WEAK_CHECKS else "cleared",
                             f"{r['check']} pass")
            elif r["outcome"] == "fix":
                L.set_status(cid, "fixed", f"{r['check']} mismatch", fixed_value=r["fixed"])
                self._feedback.append(
                    f"[audit] {cid}: you wrote {m['text'].strip()}, but "
                    f"{r['source'] or r['derivation']} gives {r['fixed']} {m['unit']}; use {r['fixed']}.")
            else:
                L.set_status(cid, "open", "unsourced")
                self._feedback.append(
                    f"[audit] {cid}: {m['text'].strip()} is not supported by any tool result or "
                    f"arithmetic; it is marked unverified on the map.")
            seen.append(cid)
        self._line_claims[ref["line"]] = list(dict.fromkeys(seen))
        L._write({"kind": "mentions", "line": ref["line"], "claims": self._line_claims[ref["line"]],
                  "step": L.step})

    def _safe_resolve(self, ref: str):
        try:
            return self.ledger.resolve(ref)
        except KeyError:
            return None

    # ------------------------------------------------------------------ claims
    def claim(self, items: Any) -> list[dict]:
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            return [{"id": None, "status": "rejected", "verdict": None,
                     "message": "claim takes a list of claim objects"}]
        out = [self._one(it) for it in items]
        # Audit this turn's reasoning after its declarations, so they are not re-flagged; an agent that claims and
        # then answers never passes another evidence gate.
        self._ingest_reasoning()
        return out

    def _reject(self, msg: str) -> dict:
        return {"id": None, "status": "rejected", "verdict": None, "message": msg}

    def _one(self, it: Any) -> dict:
        L = self.ledger
        if not isinstance(it, dict):
            return self._reject("each claim must be an object like {\"type\": ..., \"value\": ..., "
                                "\"source\": ...}")
        cid = it.get("claim_id")
        if cid is not None and cid not in L.claims:
            return self._reject(f"unknown claim_id {cid!r}")
        if it.get("retract"):
            if cid is None:
                return self._reject("retract needs claim_id")
            L.set_status(cid, "retracted", "retracted by the agent")
            return {"id": cid, "status": "retracted", "verdict": None, "message": "retracted"}
        typ = it.get("type")
        if typ not in CLAIM_TYPES:
            return self._reject(f"type must be one of {sorted(CLAIM_TYPES)}, got {typ!r}")
        err = self._validate(typ, it)
        if err:
            return self._reject(err)
        subject = it.get("subject") or ([str(it["name"])] if it.get("name") else [])
        if cid is None:
            cid = L.add_claim(typ, it.get("value"), it.get("unit", ""), it.get("source"), subject,
                              it.get("derivation"), "declared", L.step, label_from=it.get("label_from"),
                              name=it.get("name"))
        else:
            prev = L.claims[cid]
            redo_count = prev["redo_count"] + (1 if self._last_outcome(prev) == "redo" else 0)
            L.update_claim(cid, type=typ, value=it.get("value"), unit=it.get("unit", ""),
                           source=it.get("source"), subject=subject or prev["subject"],
                           derivation=it.get("derivation"), label_from=it.get("label_from"),
                           name=it.get("name") or prev.get("name"), redo_count=redo_count,
                           origin=("extracted->declared" if prev["origin"] == "extracted"
                                   else prev["origin"]))
            if prev["status"] != "pending":
                L.set_status(cid, "pending", "re-claimed")
        return self._audit(cid)

    def _validate(self, typ: str, it: dict) -> str | None:
        L = self.ledger
        src = it.get("source")
        if typ in ("number", "temporal"):
            v = it.get("value")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return f"{typ} value must be a number, got {v!r}"
            if it.get("derivation"):
                try:
                    C.evaluate(it["derivation"], L.resolve)
                except ValueError as exc:
                    return f"bad derivation: {exc}"
                return None
        if typ == "direction":
            try:
                C.label_set_of(it.get("value", ""))
            except ValueError as exc:
                return str(exc)
            if it.get("label_from"):
                lf = it["label_from"]
                if not isinstance(lf, dict) or not all(k in lf for k in ("stand", "face", "target")):
                    return "label_from needs stand, face and target refs"
                for k in ("stand", "face", "target"):
                    try:
                        L.resolve(lf[k])
                    except KeyError:
                        return f"label_from.{k}: unknown source {lf[k]!r}"
                return None
        if typ == "identity":
            if not it.get("name") and not it.get("subject"):
                return "identity claims need name (what object the point is on)"
            res = L.results.get(str(src or "").split(".")[0])
            if res is None or res["tool"] != "point_to_3d":
                return "identity source must be the id of a point_to_3d result, e.g. \"r7\""
            return None
        if not src:
            return "source is required (a result field such as \"r7.distance_m\" or a tile \"r3.t12.4\")"
        try:
            L.resolve(src)
        except KeyError:
            return f"unknown source {src!r}: use [result rN] ids and their fields"
        return None

    # ------------------------------------------------------------------ audits
    @staticmethod
    def _plain(message: str) -> str:
        """The check's message without the protocol instructions the invisible audit never taught."""
        m = re.sub(r";?\s*(re-?click|click its surface)[^;.]*with redo_of\.?", ".", message or "")
        m = re.sub(r"\br\d+ is usable:false; click the (.+?)'s visible surface again",
                   r"the clicked pixel has no reliable depth there", m)
        m = re.sub(r"\b[rc]\d+\b:?\s*", "", m)
        return m.strip().rstrip(".") + "."

    def _marker_says(self, jpeg: bytes, name: str, a: dict, ev: dict) -> bool | None:
        """Whether a look shown the click says it is on the object; None if off or unavailable."""
        if self.identity_check != "box+marker" or not hasattr(self.reloc, "confirm"):
            return None
        rep = self.reloc.confirm(jpeg, name, (float(a["u"]), float(a["v"])))
        ev["confirm"] = rep
        return rep.get("on_object") if rep.get("ok") else None

    # ------------------------------------------------------------------ perception
    PERCEPTION_DT = 1.0              # seconds within which a claim and a click/look are on the same frame

    def _perceive(self, text: str, ref: dict) -> None:
        L = self.ledger
        for c in self.perceiver.extract(text):
            kind, obj = c.get("type"), str(c.get("object") or "").strip()
            if not obj:
                continue
            t, uv = claim_time(c), claim_uv(c)
            cid = L.add_claim("perception", c.get("count"), "", None, [obj], None, "extracted", L.step,
                              pkind=kind, name=obj, t=t, uv=list(uv) if uv else None,
                              mention_text=str(c.get("span") or "")[:300], reasoning_ref=ref, seen=False)
            if kind not in ("object_at_time", "count") or t is None or self.reloc is None or self.frame_jpeg is None:
                L.set_status(cid, "unchecked", "no frame to check against")
                continue
            name = checked_name(obj) if self.part_names == "object" else obj
            out = self.reloc.locate(self.frame_jpeg(t), name)
            ev = {"t": t, "name": obj, "checked_name": name, "uv": list(uv) if uv else None, "reply": out}
            if not out.get("ok") or out.get("unparsed"):
                L.add_verdict(cid, "perceive", "unavailable", ev)
                L.set_status(cid, "unchecked", "perception check unavailable")
                continue
            boxes = [] if out.get("not_visible") else (out.get("boxes") or [])
            if kind == "count":
                want = c.get("count")
                ok = isinstance(want, int) and len(boxes) == want
                L.add_verdict(cid, "perceive", "pass" if ok else "fail", {**ev, "n_boxes": len(boxes)})
                L.set_status(cid, "cleared" if ok else "open", "count check")
                if not ok:
                    self._feedback.append(f"[audit] {cid + ': ' if self.visible else ''}you wrote \"{c.get('span') or obj}\"; an independent look at "
                                          f"t={t:g}s finds {len(boxes)} {name}(s) in that frame. Count from full frames.")
                continue
            inside = bool(boxes) and (uv is None or any(b[0] - BOX_MARGIN <= uv[0] <= b[2] + BOX_MARGIN
                                                        and b[1] - BOX_MARGIN <= uv[1] <= b[3] + BOX_MARGIN
                                                        for b in boxes))
            L.add_verdict(cid, "perceive", "pass" if inside else "fail", {**ev, "inside": inside})
            if boxes and uv is not None and not inside:
                L.update_claim(cid, outside_box=True)
            L.set_status(cid, "cleared" if inside else "open", "frame check")
            if not inside and (self.perception_feedback == "all" or (boxes and uv is not None)):
                where = f" at ({uv[0]:.2f}, {uv[1]:.2f})" if uv and boxes else ""
                self._feedback.append(f"[audit] {cid + ': ' if self.visible else ''}you wrote \"{c.get('span') or obj}\"; an independent look did "
                                      f"not find the {name}{where} at t={t:g}s. Look at that frame at full size "
                                      f"(get_frame or zoom) before you click it.")

    def _perception_hold(self, args: dict) -> str | None:
        ts = args.get("timestamp")
        if ts is None:
            return None
        target = str(args.get("target") or "")
        for c in self.ledger.claims.values():
            if (c["type"] == "perception" and c.get("pkind") == "object_at_time" and c["status"] == "open"
                    and not c.get("seen") and c.get("t") is not None
                    and (self.perception_hold == "all" or c.get("outside_box"))
                    and abs(float(ts) - float(c["t"])) <= self.PERCEPTION_DT and same_object(c["name"], target)):
                return (f"REFUSED: {c['id']}: your reasoning says \"{c.get('mention_text') or c['name']}\", but an "
                        f"independent look did not find the {c['name']} there at t={float(c['t']):g}s. Look at that "
                        f"frame at full size first (get_frame(timestamp={float(c['t']):g}) or zoom), then click.")
        return None

    def _perception_seen(self, ts: float) -> None:
        for c in self.ledger.claims.values():
            if (c["type"] == "perception" and c.get("t") is not None and not c.get("seen")
                    and abs(ts - float(c["t"])) <= self.PERCEPTION_DT):
                self.ledger.update_claim(c["id"], seen=True)

    def _audit(self, cid: str) -> dict:
        c = self.ledger.claims[cid]
        fn = {"number": self._audit_number, "direction": self._audit_direction,
              "temporal": self._audit_temporal, "identity": self._audit_identity}[c["type"]]
        check, outcome, evidence, message, fixed = fn(c)
        self.ledger.add_verdict(cid, check, outcome, evidence)
        if outcome == "pass":
            self.ledger.set_status(cid, "cleared", f"{check} pass")
            if c["type"] == "identity":
                self._clear_open_for(c)
        elif outcome == "fix":
            self.ledger.set_status(cid, "fixed", f"{check} mismatch", fixed_value=fixed)
        elif outcome == "redo":
            if c["redo_count"] >= MAX_REDOS:
                self.ledger.set_status(cid, "open", f"{check} failed after {MAX_REDOS} redos")
        elif outcome == "unavailable":
            self.ledger.set_status(cid, "open", f"{check} unavailable (infrastructure)")
        status = self.ledger.claims[cid]["status"]
        return {"id": cid, "status": status, "verdict": outcome, "message": message, "check": check,
                "evidence": evidence}

    def _point_usable(self, ref: str) -> bool | None:
        res = self.ledger.results.get(str(ref).split(".")[0])
        if res is None or res["tool"] != "point_to_3d":
            return None
        return bool(res["fields"].get("usable", True))

    def _audit_number(self, c: dict):
        L = self.ledger
        refs = [c["source"]] if c.get("source") else []
        if c.get("derivation"):
            refs += C._REFTOK.findall(c["derivation"])
        for r in refs:
            if self._point_usable(r) is False:
                return ("usable", "redo", {"ref": r},
                        f"{r} is usable:false, so it measures nothing. Re-measure on the object's visible "
                        f"surface and claim again.", None)
        if c.get("derivation"):
            got = C.evaluate(c["derivation"], L.resolve)
            ok, corrected = C.copy_ok(c["value"], c["unit"], got, c["unit"])
            ev = {"recomputed": got, "derivation": c["derivation"]}
            if ok:
                return "recompute", "pass", ev, "cleared", None
            return ("recompute", "fix", ev, f"recomputed {c['derivation']} = {corrected} {c['unit']}; "
                    f"corrected to {corrected}; use this value", corrected)
        src_val = L.resolve(c["source"])
        leaf = c["source"].split(".")[-1].split("[")[0]
        unit = FIELD_UNIT.get(leaf, "m" if leaf == "world" else (c["unit"] or ""))
        if isinstance(src_val, bool) or not isinstance(src_val, (int, float)):
            return ("copy", "fix", {"source_value": src_val}, f"{c['source']} is {src_val!r}, not a number",
                    None)
        ok, corrected = C.copy_ok(c["value"], c["unit"], src_val, unit)
        ev = {"source_value": src_val, "source_unit": unit}
        if ok:
            return "copy", "pass", ev, "cleared", None
        return ("copy", "fix", ev, f"{c['source']} = {src_val} {unit}; corrected to {corrected} "
                f"{c['unit']}; use this value", corrected)

    def _audit_direction(self, c: dict):
        L = self.ledger
        label_set = C.label_set_of(c["value"])
        claimed = C.normalise_label(c["value"])
        if c.get("label_from"):
            lf = c["label_from"]
            for k in ("stand", "face", "target"):
                if self._point_usable(lf[k]) is False:
                    return ("usable", "redo", {"ref": lf[k]}, f"{lf[k]} is usable:false; re-measure it", None)
            b = C.bearing_deg(L.resolve(lf["stand"]), L.resolve(lf["face"]), L.resolve(lf["target"]))
            truth = C.direction_label(b, label_set)
            ev = {"bearing_deg": round(b, 2), "recomputed": truth}
            check = "recompute"
        else:
            src = c["source"]
            truth = None
            ev = {}
            if src.endswith(".side"):
                try:
                    b = float(L.resolve(src[: -len(".side")] + ".bearing_deg"))
                    truth = C.direction_label(b, label_set)
                    ev = {"bearing_deg": b, "recomputed": truth}
                except (KeyError, TypeError, ValueError):
                    truth = None
            if truth is None:
                truth = C.normalise_label(str(L.resolve(src)))
                ev = {"source_value": truth}
            check = "copy"
        if truth == claimed:
            return check, "pass", ev, "cleared", None
        return check, "fix", ev, f"the evidence says {truth}; corrected to {truth}; use this value", truth

    def _audit_temporal(self, c: dict):
        L = self.ledger
        src = c["source"]
        got = L.resolve(src)
        if isinstance(got, dict) and "t" in got:
            frames = [got]
        else:
            res = L.results[src.split(".")[0]]
            frames = list(res["frames"]) + list(res["tiles"].values())
        if C.temporal_ok(c["value"], frames):
            return "temporal", "pass", {"frames": frames[:4]}, "cleared", None
        if not frames:
            return "temporal", "fix", {}, f"{src} carries no timestamp", None
        nearest = min(frames, key=lambda f: abs(float(f["t"]) - float(c["value"])))["t"]
        return ("temporal", "fix", {"nearest_t": nearest},
                f"{src} has no frame at {c['value']} s; nearest is {nearest} s; corrected to {nearest}; "
                f"use this value", nearest)

    def _audit_identity(self, c: dict):
        L = self.ledger
        res = L.results[str(c["source"]).split(".")[0]]
        a = res["args"]
        t = float(res["fields"].get("timestamp_used", a.get("timestamp", 0.0)))
        name = c.get("name") or (c["subject"][0] if c["subject"] else "")
        if not res["fields"].get("usable", True):
            if (self.fix_points or self.fix_usable) and self.reloc is not None and self.frame_jpeg is not None and self.pixel_to_room:
                checked = checked_name(name) if self.part_names == "object" else name
                out = self.reloc.locate(self.frame_jpeg(t), checked)
                fix = self._fix_from_boxes(t, out, a)
                ev = {"ref": res["id"], "t": t, "name": name, "checked_name": checked, "reply": out, "fix": fix}
                if fix:
                    return ("usable", "fix", ev,
                            f"the clicked pixel has no reliable depth there; an independent look finds the {name} "
                            f"at ({fix['uv'][0]:.2f}, {fix['uv'][1]:.2f}) in this frame, 3D position "
                            f"{fix['world']} -- use that point for the {name}.", fix["world"])
            return ("usable", "redo", {"ref": res["id"]},
                    f"{res['id']} is usable:false; click the {name}'s visible surface again", None)
        if self.reloc is None or self.frame_jpeg is None or self.pixel_to_room is None:
            return "relocalize", "unavailable", {"reason": "no relocalizer configured"}, \
                "identity audit unavailable; claim kept open", None
        jpeg = self.frame_jpeg(t)
        checked = checked_name(name) if self.part_names == "object" else name
        out = self.reloc.locate(jpeg, checked)
        ev = {"t": t, "name": name, "checked_name": checked, "agent_uv": [a.get("u"), a.get("v")],
              "reply": out}
        try:                               # save the checked frame for the viewer
            rel = Path("img") / f"{c['id']}_v{len(c.get('verdicts') or []) + 1}.jpg"
            (self.dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.dir / rel).write_bytes(jpeg)
            ev["frame"] = str(rel)
        except OSError:
            pass
        if not out.get("ok"):
            return ("relocalize", "unavailable", ev,
                    "identity audit unavailable (infrastructure); claim kept open", None)
        if out.get("unparsed"):            # the checker failed, not the agent
            return ("relocalize", "unavailable", ev,
                    "identity audit unavailable (unreadable reply); kept unverified", None)
        if out.get("not_visible"):
            if self._marker_says(jpeg, checked, a, ev) is True:
                return "confirm", "pass", ev, "cleared (a look at your click found it on the object)", None
            return ("relocalize", "redo", ev,
                    f"an independent look did not find the {name} in this frame; find a frame that shows "
                    f"it clearly, click its surface again with redo_of", None)
        if "boxes" in out:                 # box mode: is the click inside any instance's box?
            u, v = float(a["u"]), float(a["v"])
            inside = [b for b in out["boxes"] if b[0] - BOX_MARGIN <= u <= b[2] + BOX_MARGIN
                      and b[1] - BOX_MARGIN <= v <= b[3] + BOX_MARGIN]
            ev["inside"] = bool(inside)
            if inside:
                if self._marker_says(jpeg, checked, a, ev) is False:
                    return ("confirm", "redo", ev,
                            f"your click ({u:.2f}, {v:.2f}) is not on the {name}: a look at the frame with your "
                            f"click marked says it lands beside it; re-click on the {name} itself with redo_of", None)
                return "relocalize", "pass", ev, "cleared", None
            fix = self._fix_from_boxes(t, out, a) if self.fix_points else None
            if fix:
                ev["fix"] = fix
                return ("relocalize", "fix", ev,
                        f"your click ({u:.2f}, {v:.2f}) is not on the {name}; an independent look finds it at "
                        f"({fix['uv'][0]:.2f}, {fix['uv'][1]:.2f}) in this frame, 3D position {fix['world']} -- use "
                        f"that point for the {name}.", fix["world"])
            return ("relocalize", "redo", ev,
                    f"an independent look found the {name} at {out['boxes'][:3]} (u0,v0,u1,v1), not at your "
                    f"click ({u:.2f}, {v:.2f}); re-click on the {name} with redo_of", None)
        pa, _ = self.pixel_to_room(t, float(a["u"]), float(a["v"]))
        pb, ok_b = self.pixel_to_room(t, float(out["u"]), float(out["v"]))
        d = math.dist([float(x) for x in pa], [float(x) for x in pb])
        ev.update({"agent_point": pa, "independent_point": pb, "distance_m": round(d, 3),
                   "independent_usable": ok_b})
        if d < IDENTITY_TOL_M:
            return "relocalize", "pass", ev, "cleared", None
        return ("relocalize", "redo", ev,
                f"an independent look put the {name} {d:.2f} m from your point; re-click on the {name} "
                f"with redo_of", None)

    def _fix_from_boxes(self, t: float, out: dict, a: dict) -> dict | None:
        """A verified point in the box nearest the click: its centre, or the first pixel with depth on a small grid
        around it. None if nothing usable."""
        boxes = (out or {}).get("boxes") or []
        if not out.get("ok") or not boxes:
            return None
        u0, v0 = float(a.get("u", 0.5)), float(a.get("v", 0.5))
        b = min(boxes, key=lambda b: ((b[0] + b[2]) / 2 - u0) ** 2 + ((b[1] + b[3]) / 2 - v0) ** 2)
        cu, cv, hw, hh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2, (b[3] - b[1]) / 2
        for du, dv in ((0, 0), (-.25, 0), (.25, 0), (0, -.25), (0, .25), (-.25, -.25), (.25, .25), (-.25, .25), (.25, -.25)):
            u, v = cu + du * hw, cv + dv * hh
            world, ok = self.pixel_to_room(t, u, v)
            if ok:
                return {"uv": [round(u, 3), round(v, 3)], "world": [round(float(x), 3) for x in world]}
        return None

    def _clear_open_for(self, c: dict) -> None:
        subj = set(c["subject"])
        for o in self.ledger.claims.values():
            if (o["id"] != c["id"] and o["type"] == "identity" and o["status"] == "open"
                    and subj & set(o["subject"])):
                self.ledger.set_status(o["id"], "cleared", f"superseded by {c['id']}")

    # ------------------------------------------------------------------ helpers
    def _last_verdict(self, c: dict) -> dict | None:
        vs = c.get("verdicts") or []
        return self.ledger.verdicts[vs[-1]] if vs else None

    def _last_outcome(self, c: dict) -> str | None:
        v = self._last_verdict(c)
        return v["outcome"] if v else None

    def _last_message(self, c: dict) -> str:
        v = self._last_verdict(c)
        return json.dumps(v["evidence"])[:200] if v else ""

    def _source_tool(self, c: dict) -> str | None:
        res = self.ledger.results.get(str(c.get("source") or "").split(".")[0])
        return res["tool"] if res else None

    # ------------------------------------------------------------------ description / answer
    def describe(self, text: str) -> dict:
        L = self.ledger
        if not L.results or L.results["r1"]["tool"] != "video_info":
            return {"ok": False, "error": "call video_info first"}
        if not str(text).strip():
            return {"ok": False, "error": "the description must not be empty"}
        L.add_description(str(text).strip(), "r1", list(L.results["r1"]["tiles"]))
        return {"ok": True, "id": "d1", "source": "r1"}

    def submit_answer(self, answer: str, claims: list[str] | None = None) -> dict:
        """Refused while an audit is unresolved."""
        L = self.ledger
        self._ingest_reasoning()
        pending = [c for c in L.claims.values() if c["status"] == "pending"]
        if self.mode == "B":
            return self._submit_b(answer, pending)
        if pending:
            msg = self._refusal([c for c in pending if self._last_outcome(c) == "redo"],
                                [c for c in pending if c["type"] == "undeclared"])
            L.add_refusal("submit_answer", {"answer": str(answer), "claims": claims}, msg)
            return {"ok": False, "refused": msg}
        claims = [str(x) for x in (claims or [])]
        not_settled = [c for c in claims if c not in L.claims or L.claims[c]["status"] not in SETTLED]
        certified = bool(claims) and not not_settled
        L.add_answer(str(answer), claims, certified, not_settled)
        return {"ok": True, "id": "a1", "certified": certified, "open_dependencies": not_settled,
                "note": ("certified: every cited claim is cleared or fixed" if certified else
                         "UNCERTIFIED: cite claims, and every cited claim must be cleared or fixed")}

    def _submit_b(self, answer: str, pending: list[dict]) -> dict:
        """Mode B: refused only while a redo is pending; dependencies are the values of the last 2 turns."""
        L = self.ledger
        redo = [c for c in pending if self._last_outcome(c) == "redo"]
        if redo and self.live:
            msg = self._refusal(redo, [])
            L.add_refusal("submit_answer", {"answer": str(answer)}, msg)
            return {"ok": False, "refused": msg}
        lines = sorted(self._line_claims)[-2:]
        deps = list(dict.fromkeys(cid for ln in lines for cid in self._line_claims[ln]))
        refused = self._closest_answer_check(answer) or self._derive_check(answer)
        if refused:
            return refused
        num = self._answer_claim(answer)                 # the claim the numeric answer equals
        if num and num not in deps:
            deps.append(num)
        # A value cited (cite/arith) later in the same window settles an earlier uncited mention of it.
        strong = [L.claims[c] for c in deps if L.claims[c]["status"] == "cleared"]
        not_settled = [c for c in deps if L.claims[c]["status"] not in SETTLED_B
                       and not any(o["id"] != c and o["type"] == L.claims[c]["type"]
                                   and o.get("unit") == L.claims[c].get("unit")
                                   and o.get("value") == L.claims[c].get("value") for o in strong)]
        certified = bool(deps) and not not_settled
        L.add_answer(str(answer), deps, certified, not_settled)
        return {"ok": True, "id": "a1", "certified": certified, "dependencies": deps,
                "open_dependencies": not_settled,
                "note": ("certified: every value in your last two turns is supported" if certified else
                         "UNCERTIFIED: " + ("no audited value in your last two turns" if not deps else
                                            "these values are unverified: " + ", ".join(not_settled)))}

    def _answer_claim(self, answer: str) -> str | None:
        try:
            v = float(str(answer).strip())
        except ValueError:
            return None
        text = str(answer).strip()
        for c in sorted(self.ledger.claims.values(), key=lambda c: -int(c["id"][1:])):
            if c["type"] == "number" and isinstance(c.get("value"), (int, float)) and \
                    c["status"] not in ("retracted", "rejected"):
                m = {"type": "number", "value": v, "unit": c.get("unit") or "", "text": text}
                if same_value(m, float(c["value"]), c.get("unit") or "")[0]:
                    return c["id"]
        return None

    def status(self) -> dict:
        cl = list(self.ledger.claims.values())
        brief = lambda c: {k: c.get(k) for k in ("id", "type", "value", "unit", "source", "subject", "status")}
        return {"step": self.ledger.step, "description": self.ledger.description is not None,
                "pending": [brief(c) for c in cl if c["status"] == "pending"],
                "open": [brief(c) for c in cl if c["status"] == "open"],
                "cleared": sum(c["status"] == "cleared" for c in cl),
                "consistent": sum(c["status"] == "consistent" for c in cl),
                "fixed": sum(c["status"] == "fixed" for c in cl)}

    def map_view_meta(self) -> dict:
        d = self.ledger.description
        if not self.live or not self.visible:
            return {"video_description": d["text"] if d else None, "claims": []}
        return {"video_description": d["text"] if d else None,
                "claims": [{"id": c["id"], "type": c["type"],
                            "value": c["fixed_value"] if c["status"] == "fixed" else c["value"],
                            "subject": c["subject"], "status": c["status"], "name": c.get("name"),
                            "check": (self._last_verdict(c) or {}).get("check"),
                            "source": c.get("source") or c.get("derivation")}
                           for c in self.ledger.claims.values() if c["status"] != "retracted"]}
