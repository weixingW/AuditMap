"""Reading, patching and re-rendering one question's cognitive map.

The agent sends patches, never files: every image is rendered here from the reconstruction or the frame store, and a
patch is validated against the whole map before anything is saved.
"""

from __future__ import annotations

import io
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..tools.frames import FrameStore
from ..tools.geometry_e import (Recon, birdseye_map, depth_overlay, elevation_slice,
                                scaled_frame, standpoint_view)
from .render import to_html, to_png, zoom_png
from .schema import SLOTS, Anchor, Artifact, CogMap, Event, MapError, ObjectRef, Revision

# Artifacts the agent may ask for by name.
RENDERABLE = {
    "keyframe": "the video frame at this anchor",
    "depth": "the frame coloured by real distance, with a metre legend",
    "standpoint": "the layout seen from this anchor, with 1 m rings and FRONT/BACK/LEFT/RIGHT",
    "birdseye": "top-down floor plan of the whole space with a 1 m grid (extra row)",
    "elevation": "top-down view of one horizontal slab (extra row)",
    "scaled": "the frame with labelled iso-distance contours (extra row)",
}
# Kinds with a fixed visual slot; the rest go to the extra row.
_SLOT_OF = {"keyframe": "keyframe", "depth": "depth", "standpoint": "standpoint"}


class CogMapStore:
    """One map per (video, question). Lives under `root/<video>/q<qid>/`."""

    def __init__(self, root: str | Path, video_key: str, question_id: str,
                 recon_path: str | Path, video_root: str | Path,
                 duration: float | None = None, question: str = "",
                 max_long_edge: int = 640) -> None:
        self.dir = Path(root) / Path(video_key).name / f"q{question_id}"
        self.art = self.dir / "artifacts"
        self.video_key = video_key
        self.question_id = str(question_id)
        self._recon_path = Path(recon_path)
        self._rec: Recon | None = None
        self.frames = FrameStore(video_root, max_long_edge=max_long_edge)
        info = self.frames.info(video_key)
        self.duration = float(duration if duration is not None else info.duration)
        self.question = question

    # ------------------------------------------------------------------ lazy recon
    @property
    def rec(self) -> Recon:
        if self._rec is None:
            self._rec = Recon.load(self._recon_path)
        return self._rec

    # ------------------------------------------------------------------ persistence
    @property
    def json_path(self) -> Path:
        return self.dir / "map.json"

    def load(self) -> CogMap:
        if self.json_path.exists():
            return CogMap.from_dict(json.loads(self.json_path.read_text()))
        return CogMap(video_key=self.video_key, question_id=self.question_id,
                      duration=self.duration, question=self.question)

    def save(self, m: CogMap) -> None:
        m.validate()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(json.dumps(m.to_dict(), indent=1))
        to_html(m, self.dir / "map.html")
        # Re-rendered on every save: the gateway injects this file, so it must never be stale.
        to_png(m, self.dir / "map.png")

    # ------------------------------------------------------------------ artifacts
    def _render(self, kind: str, t: float, anchor_id: str, **kw) -> Artifact:
        if kind not in RENDERABLE:
            raise MapError(f"unknown artifact {kind!r}; available: "
                           + ", ".join(sorted(RENDERABLE)))
        self.art.mkdir(parents=True, exist_ok=True)
        out = self.art / f"{anchor_id}_{kind}.png"
        rec = self.rec

        if kind == "keyframe":
            fr = self.frames.frame(self.video_key, timestamp=t)
            from PIL import Image
            Image.open(io.BytesIO(fr["bytes"])).convert("RGB").save(out)
            src = f"frame t={t:.2f}s"
        elif kind == "depth":
            fr = self.frames.frame(self.video_key, timestamp=t)
            from PIL import Image
            rgb = np.asarray(Image.open(io.BytesIO(fr["bytes"])).convert("RGB"))
            data, _ = depth_overlay(rec, rgb, t)
            out.write_bytes(data)
            src = f"depth_overlay t={t:.2f}s"
        elif kind == "standpoint":
            k = rec.nearest(t)
            cam = rec.poses[k][:3, 3]
            fwd = rec.poses[k][:3, 2]          # OpenCV convention: +z looks forward
            # standpoint_view speaks ROOM coordinates; the pose is in the reconstruction's frame.
            data, _ = standpoint_view(rec, stand_at=rec.to_room(cam).tolist(),
                                      face_towards=rec.to_room(cam + fwd).tolist())
            out.write_bytes(data)
            src = f"standpoint_view at the camera pose of t={t:.2f}s"
        elif kind == "birdseye":
            data, _ = birdseye_map(rec, mark=kw.get("mark"))
            out.write_bytes(data)
            src = "birdseye_map"
        elif kind == "elevation":
            lo = float(kw.get("low", 0.0))
            hi = float(kw.get("high", 1.2))
            data, _ = elevation_slice(rec, lo, hi)
            out = self.art / f"{anchor_id}_elevation_{lo:.2f}_{hi:.2f}.png"
            out.write_bytes(data)
            src = f"elevation_slice {lo:.2f}-{hi:.2f} m"
        else:  # scaled
            fr = self.frames.frame(self.video_key, timestamp=t)
            from PIL import Image
            rgb = np.asarray(Image.open(io.BytesIO(fr["bytes"])).convert("RGB"))
            data, _ = scaled_frame(rec, rgb, t)
            out.write_bytes(data)
            src = f"scaled_frame t={t:.2f}s"

        return Artifact(slot=_SLOT_OF.get(kind, kind), path=str(out),
                        caption=kw.get("caption", ""), source=src)

    # ---------------------------------------------------- filing an image already rendered
    def attach_rendered(self, anchor_id: str, slot: str, data: bytes,
                        caption: str = "", source: str = "",
                        t: float | None = None) -> dict:
        """File an image the agent has just been shown, exactly as shown (not re-rendered)."""
        # Failures are returned, not raised: an exception would fail the whole tool call and lose the picture.
        try:
            return self._attach_rendered(anchor_id, slot, data, caption, source, t)
        except MapError as exc:
            return {"ok": False, "error": str(exc)}

    def _attach_rendered(self, anchor_id: str, slot: str, data: bytes,
                         caption: str = "", source: str = "",
                         t: float | None = None) -> dict:
        m = self.load()
        a = m.anchor(anchor_id)
        if a is None:
            if t is None:
                return {"ok": False,
                        "error": f"no anchor {anchor_id!r} and no timestamp to create it with"}
            a = Anchor(id=anchor_id, t=float(t))
            m.anchors.append(a)
        self.art.mkdir(parents=True, exist_ok=True)
        # Extras are keyed by source too, so two renders of one kind at one anchor (e.g. two height bands) coexist.
        stem = f"{anchor_id}_{slot}"
        if slot not in SLOTS and source:
            import hashlib
            stem += "_" + hashlib.sha1(source.encode()).hexdigest()[:8]
        out = self.art / f"{stem}.png"
        out.write_bytes(data)
        art = Artifact(slot=slot, path=str(out), caption=caption, source=source)
        if slot in SLOTS:
            a.visual[slot] = art
        else:
            a.extra = [x for x in a.extra if x.path != art.path] + [art]
        m.writes += 1
        self.save(m)
        return {"ok": True, "anchor": anchor_id, "slot": slot,
                "filed_as": out.name, "anchors": len(m.anchors)}

    # ------------------------------------------------- registering an object in one step
    def register_object(self, object_id: str, world: list[float], name: str = "",
                        anchor: str | None = None, note: str = "",
                        measurement: dict[str, Any] | None = None, room: str = "") -> dict:
        """Put an object on the map with a measured position, in one call.

        A name is only required the first time; later calls keep it and `apply` records the change as a revision.
        """
        m = self.load()
        existing = m.object(object_id)
        try:
            ObjectRef(id=object_id, name=name or (existing.name if existing else object_id),
                      world=world, measurement=measurement).validate()
        except MapError as exc:
            return {"ok": False, "error": str(exc)}
        obj: dict[str, Any] = {"id": object_id, "world": [float(x) for x in world]}
        if name or existing is None:
            obj["name"] = name or object_id
        if note:
            obj["note"] = note
        # An unknown anchor would fail validation and lose the coordinate, so it is dropped instead.
        if anchor and m.anchor(anchor) is not None:
            obj["anchors"] = [anchor]
        try:
            # step=m.writes keeps revisions ordered.
            _m, log = self.apply(
                {"objects": [obj]}, step=m.writes,
                measurements={object_id: measurement} if measurement is not None else None,
                rooms={object_id: room} if room else None)
        except MapError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "object": object_id, "changed": log,
                "anchor_linked": bool(obj.get("anchors")),
                "objects": len(_m.objects)}

    # ------------------------------------------------------------------ SVH_MAP_FORCE
    FORCE_MAX_ANCHORS = 48
    FORCE_SAME_S = 1.0

    def frame_anchor(self, t: float) -> dict:
        """Anchor for a frame at `t`: one within FORCE_SAME_S, else a new `f<tenths>`, else (at FORCE_MAX_ANCHORS) the
        nearest. Does not create it."""
        m = self.load()
        t = min(max(float(t), 0.0), self.duration)
        near = min(m.anchors, key=lambda a: abs(a.t - t), default=None)
        if near is not None and (abs(near.t - t) <= self.FORCE_SAME_S or len(m.anchors) >= self.FORCE_MAX_ANCHORS):
            return {"id": near.id, "new": False, "merged": abs(near.t - t) > self.FORCE_SAME_S,
                    "has_keyframe": "keyframe" in near.visual, "t": near.t}
        aid = f"f{int(round(t * 10)):05d}"
        while m.anchor(aid) is not None:
            aid += "b"
        return {"id": aid, "new": True, "merged": False, "has_keyframe": False, "t": t}

    def next_object_id(self, name: str) -> str:
        """`<name>_<k>` for the next unregistered k, so forced clicks never merge sightings."""
        import re as _re
        from .schema import canonical_id
        base = str(canonical_id(name or "object") or "object")[:20].rstrip("_")
        if not _re.match(r"^[a-z][a-z0-9_]*$", base):
            base = "object"
        m = self.load()
        k = 1
        while m.object(f"{base}_{k}") is not None:
            k += 1
        return f"{base}_{k}"

    # ------------------------------------------------------------------ SVH_MAP_EDIT
    def mark_verified(self, object_id: str, verified: str, anchor: str | None = None) -> bool:
        """Record the audit's verdict on an object and link it to `anchor` both ways. False if the object is absent."""
        m = self.load()
        o = m.object(object_id)
        if o is None:
            return False
        o.verified = verified
        a = m.anchor(anchor) if anchor else None
        if a is not None:
            if a.id not in o.anchors:
                o.anchors.append(a.id)
            if o.id not in a.event.objects:
                a.event.objects.append(o.id)
        m.writes += 1
        self.save(m)
        return True

    def set_caption(self, anchor_id: str, text: str) -> bool:
        """Set the checker's caption as the anchor's description, never replacing the agent's own."""
        text = str(text or "").strip()
        if not text:
            return False
        m = self.load()
        a = m.anchor(anchor_id)
        if a is None or a.event.description:
            return False
        a.event.description = text
        self.save(m)
        return True

    def record_result(self, entry: dict[str, Any], keep: int = 80) -> None:
        """Append a tool result to the ledger; a later verdict on the same claim updates its earlier entries."""
        m = self.load()
        c, v = entry.get("claim"), entry.get("audit")
        if c and v in ("verified", "corrected", "rejected"):
            for r in m.results:
                if r.get("claim") == c and r.get("audit") != v:
                    r["audit"] = v
                    if entry.get("world") is not None:
                        r["corrected_world"] = entry["world"]
        m.results.append(entry)
        m.results = m.results[-keep:]
        self.save(m)

    # ------------------------------------------------------------------ the write path
    def apply(self, patch: dict[str, Any], step: int = 0,
              measurements: dict[str, dict[str, Any]] | None = None,
              rooms: dict[str, str] | None = None) -> tuple[CogMap, list[str]]:
        """Apply one patch. Returns (map, human-readable log of what changed).

        Supported keys, all optional:
          anchors: [{id, t, label?, event?{name,description,objects,notes}, attach?[...]}]
          objects: [{id, name, world?, anchors?, note?}]
          remove_anchors: [id, ...]
          notes: str
        `attach` names artifacts by kind, e.g. ["keyframe","depth"] or
        [{"kind":"elevation","low":0.0,"high":1.2,"caption":"floor slab"}].
        """
        m = self.load()
        log: list[str] = []
        # Measurement quality and room come only from the measuring tool, never from the patch.
        measurements = measurements or {}
        rooms = rooms or {}

        # Structural pass before rendering, so a rejected patch leaves no orphan files. Objects named before being
        # registered become stubs instead of failing the write; a bare-string event is taken as its name.
        for spec in patch.get("anchors") or []:
            if isinstance(spec, dict) and isinstance(spec.get("event"), str):
                spec["event"] = {"name": spec["event"]}
        named_objs = {str(x) for spec in (patch.get("anchors") or []) if isinstance(spec, dict)
                      for x in ((spec.get("event") or {}).get("objects") or [])}
        have_objs = {o.id for o in m.objects} | {
            str(o.get("id")) for o in (patch.get("objects") or []) if isinstance(o, dict)}
        for oid in sorted(named_objs - have_objs):
            try:
                ObjectRef(id=oid, name=oid).validate()
            except MapError:
                continue                          # a malformed id still has to be rejected
            m.objects.append(ObjectRef(id=oid, name=oid,
                                       note="stub: named in an anchor note before being "
                                            "registered; give it a coordinate to make it real"))
            log.append(f"object {oid} auto-created as a stub")

        for o in patch.get("objects") or []:
            if not isinstance(o, dict) or "id" not in o:
                raise MapError("each object needs at least {id, name}")
            existing = m.object(o["id"])
            if existing is None:
                ref = ObjectRef(id=o["id"], name=o.get("name", ""),
                                anchors=list(o.get("anchors") or []),
                                world=o.get("world"), note=o.get("note", ""),
                                measurement=deepcopy(measurements.get(o["id"])),
                                room=rooms.get(o["id"], ""))
                m.objects.append(ref)
                log.append(f"object {ref.id} added ({ref.name})")
            else:
                world_changed = "world" in o and existing.world != o["world"]
                for f in ("name", "world", "note"):
                    if f in o and getattr(existing, f) != o[f]:
                        m.revisions.append(Revision(
                            step=step, target=existing.id, field_=f,
                            before=str(getattr(existing, f)), after=str(o[f]),
                            reason=o.get("reason", "")))
                        setattr(existing, f, o[f])
                        log.append(f"object {existing.id}.{f} revised")
                if world_changed and existing.verified:
                    # The verdict was for the old position.
                    existing.verified = ""
                if world_changed or o["id"] in measurements:
                    quality = deepcopy(measurements.get(o["id"]))
                    if existing.measurement != quality:
                        m.revisions.append(Revision(
                            step=step, target=existing.id, field_="measurement",
                            before=str(existing.measurement), after=str(quality),
                            reason="measurement provenance changed with the coordinate"))
                        existing.measurement = quality
                        log.append(f"object {existing.id}.measurement revised")
                for a in o.get("anchors") or []:
                    if a not in existing.anchors:
                        existing.anchors.append(a)
                if o["id"] in rooms:
                    existing.room = rooms[o["id"]]

        for spec in patch.get("anchors") or []:
            if not isinstance(spec, dict) or "id" not in spec:
                raise MapError("each anchor needs at least {id, t}")
            aid = spec["id"]
            a = m.anchor(aid)
            if a is None:
                if "t" not in spec:
                    raise MapError(f"anchor {aid!r} is new, so it needs a timestamp t")
                a = Anchor(id=aid, t=float(spec["t"]), label=spec.get("label", ""))
                m.anchors.append(a)
                log.append(f"anchor {aid} added at t={a.t:.1f}s")
            else:
                if "t" in spec and abs(float(spec["t"]) - a.t) > 1e-6:
                    m.revisions.append(Revision(step=step, target=aid, field_="t",
                                                before=f"{a.t:.2f}", after=f"{float(spec['t']):.2f}",
                                                reason=spec.get("reason", "")))
                    a.t = float(spec["t"])
                    log.append(f"anchor {aid}.t revised")
                if "label" in spec:
                    a.label = spec["label"]

            ev = spec.get("event")
            if isinstance(ev, dict):
                for f, cur in (("name", a.event.name), ("description", a.event.description),
                               ("notes", a.event.notes)):
                    if f in ev and cur and cur != ev[f]:
                        m.revisions.append(Revision(step=step, target=aid, field_=f"event.{f}",
                                                    before=cur, after=str(ev[f]),
                                                    reason=ev.get("reason", "")))
                        log.append(f"anchor {aid}.event.{f} revised")
                a.event = Event(
                    name=ev.get("name", a.event.name),
                    description=ev.get("description", a.event.description),
                    objects=list(ev.get("objects", a.event.objects)),
                    notes=ev.get("notes", a.event.notes))

            for item in spec.get("attach") or []:
                kw: dict[str, Any] = {}
                kind = item if isinstance(item, str) else item.get("kind")
                if isinstance(item, dict):
                    kw = {k: v for k, v in item.items() if k != "kind"}
                try:
                    art = self._render(kind, a.t, aid, **kw)
                except MapError:
                    raise
                except ValueError as exc:
                    # One undrawable picture (no confident geometry) must not fail the whole patch.
                    log.append(f"anchor {aid}: {kind} NOT attached: {exc}")
                    continue
                if art.slot in SLOTS:
                    a.visual[art.slot] = art
                else:
                    a.extra = [x for x in a.extra if x.path != art.path] + [art]
                log.append(f"anchor {aid}: attached {kind}")

        for aid in patch.get("remove_anchors") or []:
            before = len(m.anchors)
            gone = [a for a in m.anchors if a.id == aid]
            m.anchors = [a for a in m.anchors if a.id != aid]
            for o in m.objects:
                o.anchors = [x for x in o.anchors if x != aid]
            for a in gone:
                for art in list((a.visual or {}).values()) + list(a.extra or []):
                    try:
                        Path(art.path).unlink(missing_ok=True)
                    except OSError:
                        pass
            if len(m.anchors) < before:
                log.append(f"anchor {aid} removed")

        if "notes" in patch:
            m.notes = str(patch["notes"])

        m.writes += 1
        self.save(m)          # validates; raises before writing anything on a bad patch
        return m, log

    # ------------------------------------------------------------------ the read path
    def set_audit(self, description: str | None = None,
                  claims: list[dict] | None = None) -> None:
        """Set the map's video description and mirror the audit's claim registry."""
        m = self.load()
        if description is not None:
            m.video_description = description
        if claims is not None:
            m.audit_claims = claims
        self.save(m)

    def view_png(self) -> tuple[bytes, dict]:
        m = self.load()
        p, size = to_png(m, self.dir / "map.png")
        return Path(p).read_bytes(), {
            "anchors": [{"id": a.id, "t": round(a.t, 2),
                         "slots": sorted(a.visual), "extra": len(a.extra),
                         "event": a.event.name or a.label}
                        for a in m.ordered()],
            "objects": [{"id": o.id, "name": o.name, "world": o.world,
                         "measurement": o.measurement, **({"room": o.room} if o.room else {})}
                        for o in m.objects],
            "revisions": len(m.revisions),
            "writes": m.writes,
            "png_size": list(size),
            "html": str(self.dir / "map.html"),
        }

    def zoom(self, anchor_id: str, scale: int = 2) -> tuple[bytes, dict]:
        m = self.load()
        p, size = zoom_png(m, anchor_id, self.dir / f"zoom_{anchor_id}.png", scale=scale)
        a = m.anchor(anchor_id)
        return Path(p).read_bytes(), {
            "anchor": anchor_id, "t": round(a.t, 2),
            "slots": sorted(a.visual), "extra": [x.caption or x.slot for x in a.extra],
            "event": asdict(a.event), "png_size": list(size),
        }
