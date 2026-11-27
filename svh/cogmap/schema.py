"""The cognitive map's data model: what an agent may write, and what the harness renders.

Frames evict from context; the map persists what the agent chose to write down. Layout is chronological: a time axis
with a visual stack above each anchor and an event block below it, plus an object registry that makes identity across
time explicit.
"""

from __future__ import annotations

import re
import math
from dataclasses import asdict, dataclass, field
from typing import Any

# Fixed visual slots, top row first, so every column reads the same way.
SLOTS = ("standpoint", "depth", "keyframe")

SLOT_SOURCE = {
    "keyframe": "a frame from the video, as fetched",
    "depth": "depth_overlay at this anchor: the frame coloured by real distance",
    "standpoint": "standpoint_view at this anchor: the layout seen from here, with 1 m rings",
}

# Any other attachment goes in a variable-height fourth row.
EXTRA_SLOT = "extra"

_ID = re.compile(r"^[a-z][a-z0-9_]{0,23}$")


class MapError(ValueError):
    """A rejected write. The message is shown to the agent, so it says what to do instead."""


def canonical_id(value: str) -> str:
    """'Room Heater' -> 'room_heater'; returned unchanged if not a valid id, so validation still rejects it."""
    s = re.sub(r"[^a-z0-9_]+", "_", str(value).strip().lower()).strip("_")
    return s if _ID.match(s) else value


def _check_id(kind: str, value: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise MapError(
            f"{kind} id {value!r} is invalid: use lowercase letters, digits and underscore, "
            f"starting with a letter, at most 24 characters (e.g. 'a1', 'stool_utility')")
    return value


@dataclass
class Artifact:
    """One image in one slot of one anchor. `path` is set by the harness, never by the agent."""

    slot: str
    path: str
    caption: str = ""
    source: str = ""            # tool call that produced it


@dataclass
class ObjectRef:
    """An object with an optional measured position (`world`, from point_to_3d) and the anchors it was seen at."""

    id: str
    name: str
    anchors: list[str] = field(default_factory=list)
    world: list[float] | None = None
    note: str = ""
    measurement: dict[str, Any] | None = None
    # Harness-set only (SVH_ROOMS=1 / SVH_MAP_EDIT); omitted from to_dict when empty.
    room: str = ""
    verified: str = ""

    def validate(self) -> None:
        _check_id("object", self.id)
        if not str(self.name).strip():
            raise MapError(f"object {self.id!r} needs a name")
        if self.world is not None:
            if (not isinstance(self.world, (list, tuple)) or len(self.world) != 3
                    or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                               and math.isfinite(x) for x in self.world)):
                raise MapError(
                    f"object {self.id!r}: world must be [x, y, z] in metres from "
                    f"point_to_3d, or omitted")
        if self.measurement is not None:
            q = self.measurement
            confidence = q.get("confidence") if isinstance(q, dict) else None
            if (not isinstance(q, dict) or q.get("tool") != "point_to_3d"
                    or not isinstance(q.get("usable"), bool)
                    or not isinstance(confidence, (int, float))
                    or isinstance(confidence, bool) or not math.isfinite(confidence)
                    or not 0 <= confidence <= 1 or self.world is None):
                raise MapError(f"object {self.id!r}: invalid measurement quality metadata")


@dataclass
class Event:
    """The structured block under one anchor."""

    name: str = ""
    description: str = ""
    objects: list[str] = field(default_factory=list)   # object ids, resolved on validate
    notes: str = ""


@dataclass
class Anchor:
    """One column of the map: a timestamp with visuals above and an event below."""

    id: str
    t: float
    label: str = ""
    visual: dict[str, Artifact] = field(default_factory=dict)
    extra: list[Artifact] = field(default_factory=list)
    event: Event = field(default_factory=Event)

    def validate(self, duration: float, object_ids: set[str]) -> None:
        _check_id("anchor", self.id)
        if not isinstance(self.t, (int, float)) or not (0 <= self.t <= max(duration, 0) + 1e-6):
            raise MapError(f"anchor {self.id!r}: t={self.t} is outside the video "
                           f"(0 to {duration:.1f}s)")
        for slot in self.visual:
            if slot not in SLOTS:
                raise MapError(f"anchor {self.id!r}: unknown visual slot {slot!r}; "
                               f"use one of {', '.join(SLOTS)} or attach it as an extra")
        unknown = [o for o in self.event.objects if o not in object_ids]
        if unknown:
            raise MapError(
                f"anchor {self.id!r} refers to object(s) {unknown} that are not in the "
                f"registry; add them with objects=[...] in the same write")


@dataclass
class Revision:
    """A recorded correction, so the map shows where the agent changed its mind."""

    step: int
    target: str
    field_: str
    before: str
    after: str
    reason: str = ""


@dataclass
class CogMap:
    video_key: str
    question_id: str
    duration: float
    question: str = ""
    anchors: list[Anchor] = field(default_factory=list)
    objects: list[ObjectRef] = field(default_factory=list)
    revisions: list[Revision] = field(default_factory=list)
    notes: str = ""
    writes: int = 0
    # Audit runs only; omitted from to_dict when empty.
    video_description: str = ""
    audit_claims: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)   # SVH_MAP_FORCE: tool results with verdicts

    # ------------------------------------------------------------------ access
    def anchor(self, aid: str) -> Anchor | None:
        return next((a for a in self.anchors if a.id == aid), None)

    def object(self, oid: str) -> ObjectRef | None:
        return next((o for o in self.objects if o.id == oid), None)

    def ordered(self) -> list[Anchor]:
        """Anchors in time order."""
        return sorted(self.anchors, key=lambda a: a.t)

    def validate(self) -> None:
        ids = [a.id for a in self.anchors]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise MapError(f"duplicate anchor id(s): {dupes}")
        oids = [o.id for o in self.objects]
        if len(oids) != len(set(oids)):
            dupes = sorted({i for i in oids if oids.count(i) > 1})
            raise MapError(f"duplicate object id(s): {dupes}")
        for o in self.objects:
            o.validate()
        known = set(oids)
        for a in self.anchors:
            a.validate(self.duration, known)
        for o in self.objects:
            bad = [x for x in o.anchors if x not in set(ids)]
            if bad:
                raise MapError(f"object {o.id!r} cites anchor(s) {bad} that do not exist")

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # `field_` avoids shadowing dataclasses.field; stored as "field".
        for r in d.get("revisions", []):
            r["field"] = r.pop("field_")
        if not d.get("video_description"):
            d.pop("video_description", None)
        if not d.get("audit_claims"):
            d.pop("audit_claims", None)
        if not d.get("results"):
            d.pop("results", None)
        for o in d.get("objects", []):
            if not o.get("room"):
                o.pop("room", None)
            if not o.get("verified"):
                o.pop("verified", None)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "CogMap":
        m = CogMap(video_key=d["video_key"], question_id=str(d["question_id"]),
                   duration=float(d["duration"]), question=d.get("question", ""),
                   notes=d.get("notes", ""), writes=int(d.get("writes") or 0),
                   video_description=d.get("video_description", ""),
                   audit_claims=list(d.get("audit_claims") or []),
                   results=list(d.get("results") or []))
        m.objects = [ObjectRef(id=o["id"], name=o["name"], anchors=list(o.get("anchors") or []),
                               world=o.get("world"), note=o.get("note", ""),
                               measurement=o.get("measurement"), room=o.get("room", ""),
                               verified=o.get("verified", ""))
                     for o in d.get("objects") or []]
        for a in d.get("anchors") or []:
            ev = a.get("event") or {}
            m.anchors.append(Anchor(
                id=a["id"], t=float(a["t"]), label=a.get("label", ""),
                visual={k: Artifact(**v) for k, v in (a.get("visual") or {}).items()},
                extra=[Artifact(**x) for x in a.get("extra") or []],
                event=Event(name=ev.get("name", ""), description=ev.get("description", ""),
                            objects=list(ev.get("objects") or []), notes=ev.get("notes", "")),
            ))
        m.revisions = [Revision(step=r.get("step", 0), target=r.get("target", ""),
                                field_=r.get("field", r.get("field_", "")),
                                before=r.get("before", ""), after=r.get("after", ""),
                                reason=r.get("reason", ""))
                       for r in d.get("revisions") or []]
        return m

    # ------------------------------------------------------------------ citation
    def cited(self, text: str) -> tuple[set[str], set[str], set[str]]:
        """(anchor ids, object ids, dangling `a<n>`/`o<n>` ids) cited in a final answer."""
        tokens = set(re.findall(r"\b([a-z][a-z0-9_]{0,23})\b", text or ""))
        aids = {a.id for a in self.anchors}
        oids = {o.id for o in self.objects}
        hit_a, hit_o = tokens & aids, tokens & oids
        dangling = {t for t in tokens if re.fullmatch(r"[ao]\d{1,3}", t)} - aids - oids
        return hit_a, hit_o, dangling
