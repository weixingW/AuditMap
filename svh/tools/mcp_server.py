"""MCP server exposing the agent's tools for one video.

Frame tools always; geometry tools with a reconstruction (SVH_RECON), map tools with a cognitive map (SVH_COGMAP),
audit tools and gate with SVH_AUDIT=1. The agent never receives a path to the raw video.

    SVH_VIDEO_KEY=scannet/scene0426_00 python -m svh.tools.mcp_server
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import functools
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator

from .frames import TOOL_VERSION, FrameStore
from ..cogmap.serialize import map_as_text, summarize_result

# Optional: without the geometry dependencies the server still starts with the frame tools.
try:
    from .geometry_e import Recon
    from .geometry_e import birdseye_map as _bem
    from .geometry_e import camera_motion as _cmo
    from .geometry_e import view_relations as _vrl
    from .geometry_e import depth_overlay as _dov
    from .geometry_e import elevation_slice as _els
    from .geometry_e import locate_in_frames as _lif
    from .geometry_e import scaled_frame as _scf
    from .geometry_e import standpoint_view as _stv
    _GEOM_OK = True
except Exception:                                                      # noqa: BLE001
    _GEOM_OK = False

# Runs on either MCP SDK generation (2.x renamed FastMCP -> MCPServer).
try:                                                        # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.utilities.types import Image
    MCP_GENERATION = "1.x"
except ImportError:                                         # mcp 2.x
    from mcp.server.mcpserver import Image, MCPServer as _Server
    MCP_GENERATION = "2.x"

ENV_VIDEO_KEY = "SVH_VIDEO_KEY"
ENV_VIDEO_ROOT = "SVH_VIDEO_ROOT"
ENV_MAX_LONG_EDGE = "SVH_MAX_LONG_EDGE"
ENV_FORMAT = "SVH_IMAGE_FORMAT"
ENV_REPLAY_MAX = "SVH_REPLAY_MAX"
ENV_RECON = "SVH_RECON"        # cached Pi3X reconstruction; absent => frame tools only
ENV_COGMAP = "SVH_COGMAP"      # cognitive-map directory; absent => no map tools
ENV_QUESTION_ID = "SVH_QUESTION_ID"
ENV_QUESTION = "SVH_QUESTION"
ENV_HTTP_PORT = "SVH_MCP_HTTP_PORT"
ENV_HTTP_HOST = "SVH_MCP_HTTP_HOST"

# Bounds one call's context cost, not total exploration.
DEFAULT_REPLAY_MAX = 32

TOOL_NAMES = ["video_info", "replay", "get_frame", "zoom"]
GEOMETRY_E_TOOLS = ["birdseye_map", "elevation_slice", "depth_overlay",
                    "scaled_frame", "standpoint_view", "locate_in_frames",
                    "point_to_3d"]
COGMAP_TOOLS = ["map_view", "map_write", "map_zoom"]
ENV_AUDIT = "SVH_AUDIT"
AUDIT_TOOLS = ["describe_video", "claim", "audit_status", "submit_answer"]
# SVH_MAP_FORCE: tools whose replies are not filed as results (frames file themselves as pictures).
_NO_LEDGER = {"get_frame", "zoom", "replay", "video_info", "describe_video", "map_view", "map_write",
              "map_zoom", "submit_answer"}
# Evidence tools: gated by the audit before, given a result id after.
AUDIT_EVIDENCE = {"get_frame", "zoom", "birdseye_map", "camera_motion", "elevation_slice", "depth_overlay",
                  "scaled_frame", "standpoint_view", "locate_in_frames", "point_to_3d"}
AUDIT_REPLAY_MAX = 16


def _make_perceiver(gateway: str, model: str, session: str):
    """The reasoning-claim extractor (perception audit); None unless SVH_AUDIT_PERCEPTION=1 and a gateway is configured."""
    if os.environ.get("SVH_AUDIT_PERCEPTION") != "1" or not gateway:
        return None
    from ..audit.perception import Perceiver
    return Perceiver(gateway, model, session)


def _checker_endpoint(gateway: str, model: str) -> tuple[str | None, str]:
    """(url, model) of the identity checker; (None, agent model) routes it through the agent's gateway.

    SVH_AUDIT_CHECKER_MODEL / SVH_AUDIT_CHECKER_PORT select a separate checker, paired with gateway 8787+i by offset.
    """
    name = os.environ.get("SVH_AUDIT_CHECKER_MODEL", "").strip()
    port = os.environ.get("SVH_AUDIT_CHECKER_PORT", "").strip()
    if not name or not port.isdigit():
        return None, model
    from urllib.parse import urlparse
    u = urlparse(gateway)
    i = (u.port or 0) - 8787
    if not 0 <= i < 64:
        raise ValueError(f"cannot pair gateway {gateway!r} with a checker replica (expected port 8787+i)")
    return f"http://{u.hostname}:{int(port) + i}/v1/chat/completions", name


def _make_captioner(gateway: str, model: str, session: str, question: str = ""):
    """SVH_MAP_EDIT=1: the one-line note written under every frame filed on the map; None when off or no gateway."""
    if os.environ.get("SVH_MAP_EDIT") != "1" or not gateway:
        return None
    from ..cogmap.caption import Captioner
    url, model = _checker_endpoint(gateway, model)
    return Captioner(gateway, model, session, question=question, url=url)


def _make_relocalizer(gateway: str, model: str, session: str, kind: str = "point"):
    """The blind identity checker, or None without a gateway (identity audits then record `unavailable`)."""
    if not gateway:
        return None
    from ..audit.relocalize import Relocalizer
    url, model = _checker_endpoint(gateway, model)
    return Relocalizer(gateway, model, session, kind=kind, url=url)
# "+room": geometry tools use the room frame (geometry_e.Recon.to_room).
TOOLS_VERSION = TOOL_VERSION + "+room"


# The note for "usable": false (SVH_VERIFY_GUARD=1 selects the strong wording); read per call.
_UNUSABLE_STRONG = (
    "UNUSABLE: this pixel has no reliable depth, so `world` is NOT a measurement of anything. "
    "Do not use it as a position, a distance or a size, and do not report a number derived from "
    "it. Find the object in a frame first (zoom, get_frame or locate_in_frames), then click a "
    "pixel on its visible surface and measure again.")
_UNUSABLE_PLAIN = "confidence is low here; pick another pixel"


def _unusable_note() -> str:
    return _UNUSABLE_STRONG if os.environ.get("SVH_VERIFY_GUARD") == "1" else _UNUSABLE_PLAIN


# Verification state for the harness (SVH_VERIFY_STATE): Codex's event stream has tool calls but not results.
_VERIFY = {"unusable": 0, "unusable_unchecked": 0}
_VISUAL_TOOLS = {"get_frame", "zoom", "scaled_frame", "locate_in_frames", "depth_overlay",
                 "map_zoom", "replay"}


def _verify_record(unusable: bool = False, visual: str = "") -> None:
    path = os.environ.get("SVH_VERIFY_STATE")
    if not path:
        return
    if unusable:
        _VERIFY["unusable"] += 1
        _VERIFY["unusable_unchecked"] += 1
    if visual in _VISUAL_TOOLS:
        _VERIFY["unusable_unchecked"] = 0      # a look clears everything outstanding
    try:
        import json as _json
        with open(path, "w") as fh:
            _json.dump({**_VERIFY, "needs_check": _VERIFY["unusable_unchecked"] > 0}, fh)
    except OSError:
        pass


def _patch_text(v):
    """Parse a map_write patch sent as text, with an actionable error for broken JSON."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError as exc:
            raise ValueError(f"patch is not valid JSON ({exc.msg} at character {exc.pos}): check that every {{ and [ "
                             f"has its closing brace or bracket, or send the patch as an object") from None
    return v


def _xyz(what: str, v) -> list:
    """One [x, y, z] room point, or an error that says how to get one."""
    try:
        p = [float(c) for c in v]
    except (TypeError, ValueError):
        p = []
    if len(p) != 3:
        raise ValueError(f"{what} must be one [x, y, z] point in metres -- the `world` that point_to_3d returns "
                         f"-- not {json.dumps(v)[:80]}")
    return p


def _mark_points(mark) -> list:
    """Normalise birdseye_map marks: a lone [x, y, z] is one point; an [x, y] is placed at floor height."""
    if not mark:
        return []
    if all(isinstance(v, (int, float, str)) for v in mark):
        mark = [mark]
    return [list(p) + [0.0] if isinstance(p, (list, tuple)) and len(p) == 2 else p for p in mark]


_Patch = Annotated[dict, BeforeValidator(_patch_text)]


def _watch(name: str):
    """Mark a tool as a look for the verification state."""
    def deco(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            _verify_record(visual=name)
            return fn(*args, **kwargs)
        return inner
    return deco


def build_server(store: FrameStore, video_key: str, image_format: str,
                 replay_max: int = DEFAULT_REPLAY_MAX, recon_path: str | None = None,
                 cogmap_root: str | None = None, question_id: str = "",
                 question: str = ""):
    # Load the reconstruction lazily: Codex does not wait for MCP tool discovery, so a slow startup leaves the
    # first turn without our tools. Registration only needs the path to exist.
    _has_recon = bool(recon_path and _GEOM_OK and Path(recon_path).exists())
    _rec_cache: list = []

    def _recon():
        """The reconstruction, loaded on first use."""
        if not _rec_cache:
            _rec_cache.append(Recon.load(recon_path))
        return _rec_cache[0]

    # SVH_ROOMS=1: the floor plan cut into rooms (svh/tools/rooms.py).
    _rooms_on = _has_recon and os.environ.get("SVH_ROOMS") == "1"
    _rooms_cache: list = []

    def _rooms():
        if not _rooms_cache:
            from .rooms import segment_rooms
            _rooms_cache.append(segment_rooms(_recon()))
        return _rooms_cache[0]

    def _room_of(world) -> str:
        rm = _rooms() if _rooms_on and world is not None else None
        return (rm.room_of(world) or "") if rm is not None else ""

    def _rooms_fields() -> dict:
        rm = _rooms() if _rooms_on else None
        if rm is None:
            return {}
        note = ("one room: the whole reconstruction is a single space" if rm.n == 1 else
                f"{rm.n} rooms, cut at the walls and doorways of the reconstruction and named in the order the camera "
                "first enters them; camera_in_room_s is when the camera is in each. A question about this room or "
                "this space covers ALL of them. point_to_3d reports the room of every point.")
        return {"rooms": rm.summary(), "rooms_note": note}
    base_help = (
        "Tools for inspecting a single video of an indoor space. Start with "
        "video_info to learn its duration, then replay to see the whole tour, then "
        "get_frame or zoom to inspect anything you need to look at closely.")
    geom_help = (
        " This video also has a 3D reconstruction, so you can see its real geometry "
        "instead of guessing scale: birdseye_map gives a top-down floor plan with a "
        "1-metre grid, elevation_slice shows one horizontal slab of it, depth_overlay "
        "and scaled_frame annotate a frame with real distances, standpoint_view shows "
        "the layout from where you are standing, and locate_in_frames finds every frame "
        "that sees a given 3D point. These return a picture with a metric grid AND measured "
        "numbers alongside it -- birdseye_map and elevation_slice report area_m2 and extent_m, "
        "standpoint_view reports a bearing and side per target. Prefer the reported number "
        "over reading spans off the image, and if you disagree with it, say why. "
        "Every 3D point [x, y, z] these tools return or accept is in metres in one room frame: "
        "x and y lie on the floor, along the same axes as birdseye_map's grid labels, and z is "
        "height above the floor. Seen from above, x points right and y points up on "
        "birdseye_map, exactly as drawn -- the frame is not mirrored.")
    cogmap = None
    if cogmap_root and _has_recon:
        from ..cogmap import CogMapStore
        cogmap = CogMapStore(root=cogmap_root, video_key=video_key,
                             question_id=question_id or "0", recon_path=recon_path,
                             video_root=store.video_root, question=question)
    # SVH_MAP_FORCE: fetched frames, one frame per replay and every tool result are filed on the map automatically.
    _force_map = cogmap is not None and os.environ.get("SVH_MAP_FORCE") == "1"
    # SVH_MAP_EDIT: a verified click becomes a verified map object tied to its frame; filed frames get a one-line note.
    # SVH_MAP_RECONCILE: the first submit_answer is shown the map's evidence before it is recorded.
    _map_edit = _force_map and os.environ.get("SVH_MAP_EDIT") == "1"
    _reconcile = cogmap is not None and os.environ.get("SVH_MAP_RECONCILE") == "1"
    _reconciled = [False]
    captioner = None
    audit = None
    if os.environ.get(ENV_AUDIT) == "1":
        from ..audit.session import AuditSession
        if os.environ.get("SVH_AUDIT_DIR"):
            audit_dir = Path(os.environ["SVH_AUDIT_DIR"]) / f"q{question_id or '0'}"
        elif cogmap is not None:
            audit_dir = cogmap.dir / "audit"
        else:
            audit_dir = Path(tempfile.mkdtemp(prefix="svh-audit-")) / "audit"
        reasoning_dir = os.environ.get("SVH_REASONING_DIR") or (
            str(Path(cogmap_root).parent / "reasoning") if cogmap_root else None)
        session = os.environ.get("SVH_AUDIT_SESSION") or f"codex-q{question_id or '0'}"
        from ..audit import audit_session_name
        reloc = _make_relocalizer(os.environ.get("SVH_AUDIT_GATEWAY", ""),
                                  os.environ.get("SVH_AUDIT_LLM_MODEL", "qwen3.8-27b"),
                                  audit_session_name(session),
                                  kind="box" if os.environ.get("SVH_AUDIT_MODE", "A") == "B" else "point")
        if _map_edit and os.environ.get("SVH_MAP_CAPTION") != "0":
            # SVH_MAP_CAPTION=0 keeps the edits without the frame notes.
            captioner = _make_captioner(os.environ.get("SVH_AUDIT_GATEWAY", ""),
                                        os.environ.get("SVH_AUDIT_LLM_MODEL", "qwen3.8-27b"),
                                        audit_session_name(session), question=question)

        def _pixel_to_room(t: float, u: float, v: float):
            r = _recon()
            w, c = r.pixel_to_world(r.nearest(float(t)), float(u), float(v))
            return [round(float(x), 3) for x in r.to_room(w)], bool(c >= 0.5)

        def _box_points(t: float, box: list, exclude: list | None = None):
            """Room-frame points of the object in a normalised box of the keyframe nearest t, or None if under 20.

            Keeps confident points within max(0.35 m, 25%) of the median depth of the box's central 40%, minus pixels
            inside `exclude` (another object's box on the same keyframe).
            """
            import numpy as np
            from .geometry_e import CONF_MIN
            r = _recon()
            k = r.nearest(float(t))
            H, W = r.points.shape[1:3]
            x0, y0 = max(0, int(box[0] * W)), max(0, int(box[1] * H))
            x1, y1 = min(W, int(np.ceil(box[2] * W))), min(H, int(np.ceil(box[3] * H)))
            P = r.points[k, y0:y1, x0:x1].astype(np.float32)
            m = r.conf[k, y0:y1, x0:x1] >= CONF_MIN
            yy, xx = np.mgrid[y0:y1, x0:x1]
            P, pu, pv = P[m], (xx[m] + .5) / W, (yy[m] + .5) / H
            if len(P) < 20:
                return None
            d = np.linalg.norm(P - r.poses[k][:3, 3], axis=1)
            cu, cv, bw, bh = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
            cen = (np.abs(pu - cu) <= 0.2 * bw) & (np.abs(pv - cv) <= 0.2 * bh)
            dm = float(np.median(d[cen])) if cen.sum() >= 10 else float(np.median(d))
            if exclude is not None:
                out = ~((pu >= exclude[0]) & (pu <= exclude[2]) & (pv >= exclude[1]) & (pv <= exclude[3]))
                if out.sum() >= 20:
                    P, d = P[out], d[out]
            keep = np.abs(d - dm) <= max(0.35, 0.25 * dm)
            return r.to_room(P[keep] if keep.sum() >= 20 else P)

        audit = AuditSession(audit_dir, session, reasoning_dir, reloc,
                             pixel_to_room=_pixel_to_room if _has_recon else None,
                             frame_jpeg=lambda t: store.frame(video_key, timestamp=float(t))["bytes"],
                             mode=os.environ.get("SVH_AUDIT_MODE", "A"),
                             audit_values=os.environ.get("SVH_AUDIT_VALUES", "1") != "0",
                             part_names=os.environ.get("SVH_AUDIT_PART_NAMES", "object"),
                             perceiver=_make_perceiver(os.environ.get("SVH_AUDIT_GATEWAY", ""),
                                                       os.environ.get("SVH_AUDIT_LLM_MODEL", "qwen3.8-27b"),
                                                       audit_session_name(session)),
                             identity_check=os.environ.get("SVH_AUDIT_IDENTITY_CHECK", "box"),
                             perception_hold=os.environ.get("SVH_AUDIT_PERCEPTION_HOLD", "all"),
                             visible=os.environ.get("SVH_AUDIT_VISIBLE", "1") != "0",
                             act=os.environ.get("SVH_AUDIT_ACT", "block"),
                             perception_feedback=os.environ.get("SVH_AUDIT_PERCEPTION_FEEDBACK", "all"),
                             fix_points=os.environ.get("SVH_AUDIT_FIX") == "1",
                             report=os.environ.get("SVH_AUDIT_REPORT", "all"),
                             force_on=tuple(x for x in os.environ.get("SVH_AUDIT_FORCE_ON", "usable,outside").split(",") if x),
                             nv_search=os.environ.get("SVH_AUDIT_NV_SEARCH") == "1",
                             keyframe_times=(lambda: [float(x) for x in _recon().timestamps]) if _has_recon else None,
                             question=question,
                             no_carry=os.environ.get("SVH_AUDIT_NO_CARRY") == "1",
                             global_search=os.environ.get("SVH_AUDIT_GLOBAL_SEARCH") == "1",
                             remember=os.environ.get("SVH_AUDIT_REMEMBER") == "1",
                             map_all=os.environ.get("SVH_AUDIT_MAP_ALL") == "1",
                             rollback=os.environ.get("SVH_AUDIT_ROLLBACK") == "1",
                             nv_rings=os.environ.get("SVH_AUDIT_NV_RINGS") == "1",
                             closest_point=os.environ.get("SVH_AUDIT_CLOSEST") == "1",
                             question_type=os.environ.get("SVH_QUESTION_TYPE", ""),
                             box_points=_box_points if _has_recon else None,
                             nv_refocus=os.environ.get("SVH_AUDIT_NV_REFOCUS") == "1",
                             fix_usable=os.environ.get("SVH_AUDIT_FIX_USABLE") == "1",
                             watch_accept=os.environ.get("SVH_AUDIT_WATCH_ACCEPT") == "1",
                             keep_searching=os.environ.get("SVH_AUDIT_KEEP_SEARCHING") == "1",
                             options=json.loads(os.environ.get("SVH_QUESTION_OPTIONS") or "[]"),
                             bind_coords=os.environ.get("SVH_AUDIT_BIND") == "1",
                             derive_answer=os.environ.get("SVH_AUDIT_DERIVE") == "1",
                             live=os.environ.get("SVH_AUDIT_LIVE", "1") != "0",
                             has_map=cogmap is not None)
        if os.environ.get("SVH_FORK_RESUME"):
            # Rollback fork: the replayed no-rollback branch resumes from the saved audit state.
            import pickle
            audit.import_state(pickle.loads(Path(os.environ["SVH_FORK_RESUME"]).read_bytes()))
    map_help = (
        " You also keep a COGNITIVE MAP of this video: a chronological chart with, above the "
        "time axis, a stack of pictures per moment you have anchored, and below it a "
        "structured note for that moment. THE MAP IS YOUR ONLY LASTING RECORD -- frames you "
        "fetch are dropped from your context after the step that fetched them, so whatever "
        "you do not write onto the map is gone. Call map_view to look at the whole map, "
        "map_write to add or correct anchors, objects and pictures, and map_zoom to see one "
        "anchor at full size. Your final answer must cite the anchor and object ids it "
        "rests on.")
    mcp = _Server(name="svh-frames",
                  instructions=base_help + (geom_help if _has_recon else "")
                  + (map_help if cogmap is not None else ""))
    info = store.info(video_key)

    def _reply_text(r) -> str:
        if isinstance(r, str):
            return r
        if hasattr(r, "content"):
            r = r.content
        if isinstance(r, (list, tuple)):
            return "\n".join(b if isinstance(b, str) else str(getattr(b, "text", "") or "") for b in r)
        return str(r or "")

    def _ledger_entry(name: str, args: dict, text: str) -> dict:
        verdict = ("corrected" if "VERIFIED after correction" in text else "verified" if "VERIFIED" in text
                   else "rejected" if "REJECTED" in text else "refused" if "REFUSED" in text else "none")
        m = re.search(r"\[audit\] (c\d+) ", text)
        w = re.search(r'"world": \[([-\d., ]+)\]', text) or re.search(r"is at \[([-\d., ]+)\]", text)
        rid = re.search(r"\[result (r\d+)\]", text)
        tu = re.search(r'"timestamp_used": ([\d.]+)', text)
        t = args.get("timestamp")
        return {"rid": rid.group(1) if rid else "", "tool": name,
                "args": json.dumps({k: v for k, v in args.items() if v is not None}, default=str)[:160],
                "t": float(t) if isinstance(t, (int, float)) else (float(tu.group(1)) if tu else None),
                "result": re.sub(r"\s+", " ", text).strip()[:240], "audit": verdict,
                **({"summary": summarize_result(name, text, args)} if _map_edit else {}),
                "claim": m.group(1) if m else (args.get("redo_of") or ""),
                "world": [float(x) for x in w.group(1).split(",")][:3] if w else None}

    def _ledger_wrap(fn, name: str):
        if not _force_map or name in _NO_LEDGER:
            return fn
        sig = inspect.signature(fn, eval_str=True)

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            out = fn(*args, **kwargs)
            try:
                cogmap.record_result(_ledger_entry(name, dict(kwargs), _reply_text(out)))
            except Exception:                                     # noqa: BLE001 - the ledger must never cost a reply
                pass
            return out
        inner.__signature__ = sig
        return inner

    if audit is not None:
        _register = mcp.tool

        def _audited_tool(*dargs, **dkw):
            reg = _register(*dargs, **dkw)

            def deco(fn):
                name = dkw.get("name") or fn.__name__
                if name in AUDIT_EVIDENCE:
                    return reg(_ledger_wrap(_audit_wrap(fn, name), name))
                return reg(_ledger_wrap(_touch_wrap(fn) if audit.mode == "B" else fn, name))
            return deco
        mcp.tool = _audited_tool
    elif _force_map:
        _register_plain = mcp.tool

        def _ledgered_tool(*dargs, **dkw):
            reg = _register_plain(*dargs, **dkw)

            def deco(fn):
                return reg(_ledger_wrap(fn, dkw.get("name") or fn.__name__))
            return deco
        mcp.tool = _ledgered_tool

    def _audit_save_images(rid: str, images: list) -> list[str]:
        out = []
        img_dir = audit.dir / "img"
        img_dir.mkdir(parents=True, exist_ok=True)
        for k, im in enumerate(images):
            ext = (getattr(im, "_format", None) or image_format or "png").lower().replace("jpg", "jpeg")
            p = img_dir / f"{rid}_{k}.{ 'jpg' if ext == 'jpeg' else ext}"
            p.write_bytes(im.data)
            out.append(str(p.relative_to(audit.dir)))
        return out

    def _audit_post(name: str, args: dict, out, map_before: str | None = None):
        """Record a tool result in the ledger and stamp its result id on the reply."""
        texts = [out] if isinstance(out, str) else [b for b in out if isinstance(b, str)]
        images = [] if isinstance(out, str) else [b for b in out if isinstance(b, Image)]
        fields: dict = {}
        for t in texts:
            try:
                obj, _ = json.JSONDecoder().raw_decode(t.strip())
                if isinstance(obj, dict):
                    fields = obj
                    break
            except ValueError:
                continue
        frames = []
        for t in texts:
            for fi, ts in re.findall(r"frame_index=(\d+) t=([\d.]+)s", t):
                frames.append({"frame_index": int(fi), "t": float(ts)})
        if not frames and fields.get("timestamp_used") is not None:
            frames.append({"frame_index": None, "t": float(fields["timestamp_used"])})
        rid = audit.ledger.peek_result_id()
        paths = _audit_save_images(rid, images)
        audit.record(name, args, fields, frames, images=paths)
        click_object = args.get("object") if name == "point_to_3d" else None
        for c in audit.pop_corrections():
            _remember_on_map({**c, "kind": "corrected"}, click_object)
        for c in audit.pop_map_updates():
            _remember_on_map(c, click_object)
        rb = audit.pop_rollback()
        if rb:
            # The gateway reads this at the next request and cuts the history back to the rollback step.
            (_control_dir() / "rollback.json").write_text(json.dumps(rb))
        stamp = "".join(f"{x}\n" for x in audit.pop_feedback(rid)) + (f"[result {rid}] " if audit.visible else "")
        forced = audit.pop_forced(rid) if name == "point_to_3d" else None
        if forced:
            return _forced_reply(rid, stamp.strip(), forced, map_before)
        _sync_map()
        if not stamp:
            return out
        if isinstance(out, str):
            return stamp + out
        out = list(out)
        for i, b in enumerate(out):
            if isinstance(b, str):
                out[i] = stamp + b
                return out
        return [stamp.strip()] + out

    def _map_id(name: str, world: list | None) -> str | None:
        """Map id for a verified (world) or unresolved (None) object: reuse a same-name entry within 0.5 m, else
        name_2, name_3, ...; None means leave the map alone."""
        base = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")[:21].rstrip("_") or "object"
        if not base[0].isalpha():
            base = ("obj_" + base)[:21]
        same = [o for o in cogmap.load().objects if o.id == base or re.fullmatch(re.escape(base) + r"_\d+", o.id)]
        if world is None:
            return None if same else base
        for o in same:
            if o.world is None or math.dist([float(x) for x in o.world], [float(x) for x in world]) <= 0.5:
                return o.id
        if not same:
            return base
        k = 2
        while any(o.id == f"{base}_{k}" for o in same):
            k += 1
        return f"{base}_{k}"

    def _caption(anchor_id: str, jpeg: bytes) -> None:
        """The checker's one-line note under a frame on the map; never fails the reply."""
        if captioner is None or cogmap is None:
            return
        try:
            a = cogmap.load().anchor(anchor_id)
            if a is not None and not a.event.description:
                cogmap.set_caption(anchor_id, captioner.caption(jpeg))
        except Exception:                                                # noqa: BLE001
            pass

    def _merge_target(c: dict, click_object: str | None) -> str | None:
        """The map object a verification belongs to: the click's own object, else one within 5 cm; None falls back to
        name matching."""
        world = c.get("world")
        if not _map_edit or world is None:
            return None
        from ..cogmap.schema import canonical_id
        m = cogmap.load()
        if click_object and m.object(canonical_id(click_object)) is not None:
            return canonical_id(click_object)
        near = [(math.dist([float(x) for x in o.world], [float(x) for x in world]), o.id)
                for o in m.objects if o.world and len(o.world) == 3]
        near = [x for x in near if x[0] <= 0.05]
        return min(near)[1] if near else None

    def _evidence_anchor(t: float) -> str | None:
        """The anchor of the frame a verified object was seen in, filing the frame if needed."""
        fa = cogmap.frame_anchor(float(t))
        if fa["has_keyframe"]:
            return fa["id"]
        fr = store.frame(video_key, timestamp=float(t))
        res = cogmap.attach_rendered(fa["id"], "keyframe", fr["bytes"], source=f"audit-verified frame t={float(t):.2f}s",
                                     t=float(fr["timestamp"]))
        if not res.get("ok"):
            return None
        _caption(fa["id"], fr["bytes"])
        return fa["id"]

    def _remember_on_map(c: dict, click_object: str | None = None) -> None:
        """Put an audit outcome on the map: a verified or corrected position, or an unlocatable object."""
        if cogmap is None:
            return
        world = c.get("world")
        merged = _merge_target(c, click_object)
        oid = merged or _map_id(c["name"], world)
        if oid is None:
            return
        if c["kind"] == "corrected":
            note = f"verified by the audit: seen at t={c['t']:.2f}s; the click at t={c['wrong_t']:.2f}s was not on it"
        elif c["kind"] == "verified":
            note = f"verified by the audit at t={c['t']:.2f}s"
        else:
            note = f"UNRESOLVED: the audit could not locate it (last click t={c['t']:.2f}s); no position"
        if world is not None:
            res = cogmap.register_object(oid, world, name="" if merged else str(c["name"]), note=note,
                                         room=_room_of(world))
            if _map_edit and res.get("ok") and c.get("t") is not None:
                try:
                    how = "after a correction" if c["kind"] == "corrected" else ""
                    cogmap.mark_verified(oid, f"verified by the audit at t={float(c['t']):.1f}s {how}".strip(),
                                         anchor=_evidence_anchor(float(c["t"])))
                except Exception:                                        # noqa: BLE001 - the position is kept
                    pass
        else:
            from ..cogmap import MapError
            try:
                cogmap.apply({"objects": [{"id": oid, "name": str(c["name"]), "note": note}]},
                             step=cogmap.load().writes)
                res = {"ok": True}
            except MapError as exc:
                res = {"ok": False, "error": str(exc)}
        audit.ledger._write({"kind": "map_remember", "what": c["kind"], "object": oid, "ok": bool(res.get("ok")),
                             "error": res.get("error"), "step": audit.ledger.step})

    def _forced_reply(rid: str, text: str, forced: dict, map_before: str | None):
        """A rejected click: no 3D point, its map entry undone, and the checked frame returned with the click (red)
        and the checker's box (green) drawn on it."""
        import base64

        from mcp.types import CallToolResult, ImageContent, TextContent

        from ..audit.relocalize import draw_forced
        if cogmap is not None:
            if map_before is None:
                cogmap.json_path.unlink(missing_ok=True)
            else:
                cogmap.json_path.write_text(map_before)
                cogmap.save(cogmap.load())   # re-render the PNG the gateway injects
        if forced.get("text_only"):         # "cannot locate": no point, no frame
            _sync_map()
            return CallToolResult(content=[TextContent(type="text", text=text)])
        jpeg = draw_forced(audit.frame_jpeg(forced["t"]), forced["click"], forced["boxes"])
        try:
            (audit.dir / "img").mkdir(parents=True, exist_ok=True)
            (audit.dir / "img" / f"forced_{rid}.jpg").write_bytes(jpeg)
        except OSError:
            pass
        _sync_map()
        # No structuredContent: Codex would show it instead of the image.
        return CallToolResult(content=[TextContent(type="text", text=text),
                                       ImageContent(type="image", data=base64.b64encode(jpeg).decode(),
                                                    mimeType="image/jpeg")])

    def _as_plain_d(reply):
        """A non-rejected point_to_3d reply, shaped exactly as the unaudited str tool delivers it."""
        from mcp.types import CallToolResult, TextContent
        if isinstance(reply, CallToolResult):
            return reply
        text = reply if isinstance(reply, str) else "\n".join(b for b in reply if isinstance(b, str))
        return CallToolResult(content=[TextContent(type="text", text=text)], structuredContent={"result": text})

    def _control_dir() -> Path:
        """Directory of rollback.json and the fork checkpoint: beside map.json, else the audit directory."""
        return cogmap.json_path.parent if cogmap is not None else audit.dir

    def _fork_checkpoint() -> None:
        """SVH_ROLLBACK_FORK=1: between a rollback request and the gateway applying it, save the audit state and map
        so the no-rollback branch can be replayed from the same point."""
        if os.environ.get("SVH_ROLLBACK_FORK") != "1" or audit is None or cogmap is None:
            return
        d = _control_dir()
        if not (d / "rollback.json").exists() or (d / "rollback_applied.json").exists():
            return
        import pickle
        try:
            (d / "fork_state.pkl").write_bytes(pickle.dumps(audit.export_state()))
            if cogmap.json_path.exists():
                (d / "fork_map.json").write_text(cogmap.json_path.read_text())
        except (OSError, pickle.PicklingError, TypeError):
            pass

    def _touch_wrap(fn):
        """Mode B: audit the reasoning of turns that call only non-evidence tools."""
        sig = inspect.signature(fn, eval_str=True)

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            audit.touch()
            _sync_map()
            out = fn(*args, **kwargs)
            _fork_checkpoint()
            return out
        inner.__signature__ = sig
        return inner

    def _audit_wrap(fn, name: str):
        """Gate before, ledger after; adds the optional `redo_of` argument to the tool."""
        # eval_str: annotations are postponed strings, and FastMCP does not re-evaluate an explicit __signature__.
        sig = inspect.signature(fn, eval_str=True)
        returns_str = sig.return_annotation is str
        params = [p for p in sig.parameters.values()]
        if audit.visible:
            params.append(inspect.Parameter("redo_of", inspect.Parameter.KEYWORD_ONLY, default=None,
                                            annotation=str | None))
        # Mode B: a click names its target, audited blind. The invisible audit adds no arguments.
        with_target = audit.mode == "B" and name == "point_to_3d" and audit.visible
        if with_target:
            params.append(inspect.Parameter("target", inspect.Parameter.KEYWORD_ONLY, default=None,
                                            annotation=str | None))

        # A rejected click must return an image, which a str-declared tool cannot; declare bare `list` and rebuild
        # every other reply exactly as the str tool would.
        forcing = audit.act == "force" and name == "point_to_3d"

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            redo_of = kwargs.pop("redo_of", None)
            target = kwargs.pop("target", None) if with_target else None
            call_args = {**kwargs, **({"redo_of": redo_of} if redo_of else {}),
                         **({"target": target} if target else {})}
            msg = audit.gate(name, call_args)
            if msg:
                return _as_plain_d(msg) if forcing else msg if returns_str else [msg]
            before = None
            if forcing and cogmap is not None and cogmap.json_path.exists():
                before = cogmap.json_path.read_text()
            reply = _audit_post(name, call_args, fn(*args, **kwargs), map_before=before)
            _fork_checkpoint()
            return _as_plain_d(reply) if forcing else reply
        inner.__signature__ = sig.replace(parameters=params, return_annotation=list if forcing else sig.return_annotation)
        return inner

    def _img(frame: dict) -> Image:
        return Image(data=frame["bytes"], format=image_format)

    def _file_frame(anchor: str | None, frame: dict, what: str) -> str:
        """File a fetched frame on the map, or say that it was not filed."""
        if cogmap is None:
            return ""
        if not anchor and _force_map:
            fa = cogmap.frame_anchor(float(frame["timestamp"]))
            if what != "zoom" and fa["has_keyframe"]:
                why = (f"the map holds {cogmap.FORCE_MAX_ANCHORS} frames, so this one is merged into the nearest"
                       if fa["merged"] else "a frame within a second is already there")
                return f" | on the map at anchor {fa['id']} (t={fa['t']:.1f}s; {why})"
            anchor = fa["id"]
            if what == "zoom":
                a = cogmap.load().anchor(anchor)
                if a is not None and len(a.extra) >= 3:
                    return f" | not filed: anchor {anchor} already holds 3 crops"
        if not anchor:
            return (" | NOT ON THE MAP: this frame disappears after this step. Pass "
                    "anchor=\"<id>\" to keep it as a key frame (a new id creates an anchor).")
        # Only a full frame may take the `keyframe` slot; crops go to `extra`.
        slot = "keyframe" if what != "zoom" else "zoom"
        res = cogmap.attach_rendered(anchor, slot, frame["bytes"],
                                     source=f"{what} t={frame['timestamp']:.2f}s",
                                     t=float(frame["timestamp"]))
        if res.get("ok") and _map_edit and what != "zoom":
            _caption(anchor, frame["bytes"])
        elif res.get("ok") and _map_edit:
            # A zoom into a frame never fetched whole: file the whole frame under the anchor too.
            a = cogmap.load().anchor(anchor)
            if a is not None and "keyframe" not in a.visual:
                whole = store.frame(video_key, timestamp=float(frame["timestamp"]))
                if cogmap.attach_rendered(anchor, "keyframe", whole["bytes"],
                                          source=f"get_frame t={whole['timestamp']:.2f}s (under a zoom)",
                                          t=float(whole["timestamp"])).get("ok"):
                    _caption(anchor, whole["bytes"])
        return (f" | filed on the map at anchor {anchor}"
                if res.get("ok") else f" | NOT FILED: {res.get('error')}")

    # Tool returns are annotated bare `list`: mcp 1.x cannot build a pydantic schema for `list[str | Image]`.

    def _keep_one(frames: list, keep) -> str:
        """SVH_MAP_FORCE: file one frame of a replay, the one nearest `keep` or else the middle one."""
        if not _force_map or not frames:
            return ""
        f = (min(frames, key=lambda x: abs(float(x["timestamp"]) - float(keep))) if keep is not None
             else frames[len(frames) // 2])
        return _file_frame(None, f, "replay")

    def _no_keep(fn):
        """Drop the `keep` parameter unless SVH_MAP_FORCE is on."""
        if _force_map:
            return fn
        sig = inspect.signature(fn, eval_str=True)
        fn.__signature__ = sig.replace(parameters=[p for p in sig.parameters.values() if p.name != "keep"])
        return fn

    if audit is None or not audit.visible:
        @mcp.tool(description="Duration, frame rate and frame count of the video. Call "
                              "this first to learn the valid timestamp and index ranges.")
        def video_info() -> str:
            d = info.to_dict()
            d.pop("video_key", None)      # never expose scene identifiers
            d.update(_rooms_fields())
            return json.dumps(d)

        @mcp.tool(description=(
            f"Watch the video as still frames sampled uniformly across a time range. "
            f"Returns at most {replay_max} frames, each labelled with its timestamp. "
            f"Omit start_time/end_time to sweep the entire video."))
        @_watch("replay")
        @_no_keep
        def replay(n: int = 16, start_time: float = 0.0,
                   end_time: float | None = None, keep: float | None = None) -> list:  # noqa: ANN201
            n = max(1, min(int(n), replay_max))
            frames = store.replay_range(video_key, n=n, start_time=start_time,
                                        end_time=end_time)
            span_end = end_time if end_time is not None else info.duration
            out: list = [
                f"{len(frames)} frames from {start_time:.1f}s to {span_end:.1f}s, in "
                "chronological order. Timestamps: "
                + ", ".join(f"{f['timestamp']:.1f}s" for f in frames) + _keep_one(frames, keep)]
            for f in frames:
                out.append(f"frame_index={f['frame_index']} t={f['timestamp']:.2f}s")
                out.append(_img(f))
            return out
    else:
        from ..audit.mosaic import mosaic as _mosaic

        def _mosaic_reply(tool: str, args: dict, fields: dict, frames: list, head: str) -> list:
            rid = audit.ledger.peek_result_id()
            png, tiles = _mosaic(frames, rid, max_tiles=AUDIT_REPLAY_MAX)
            im = Image(data=png, format="png")
            audit.record(tool, args, fields, [], tiles=tiles, images=_audit_save_images(rid, [im]))
            fb = "".join(f"{x}\n" for x in audit.pop_feedback(rid))
            _sync_map()
            return [f"{fb}[result {rid}] {head} ONE mosaic image; tile ids (use get_frame on a tile's "
                    f"timestamp to see it full size): " + ", ".join(tiles), im]

        @mcp.tool(description=(
            "Duration, frame rate and frame count of the video, plus ONE mosaic of 8 frames "
            "sampled across it. Call this first, then describe the video with describe_video."))
        def video_info() -> list:
            msg = audit.gate("video_info", {})
            if msg:
                return [msg]
            d = info.to_dict()
            d.pop("video_key", None)
            d.update(_rooms_fields())
            if os.environ.get("SVH_OVERVIEW") == "1":
                return _overview_reply(d)
            return _mosaic_reply("video_info", {}, d, store.replay(video_key, n=8),
                                 json.dumps(d) + " |")

        _overview_frames: list = []

        def _overview_reply(d: dict) -> list:
            """SVH_OVERVIEW: 64 frames across the video as four 16-tile mosaics, for the opening inventory."""
            frames = store.replay(video_key, n=64)
            _overview_frames[:] = frames                 # describe_video files its opening anchors from these
            rid = audit.ledger.peek_result_id()
            ims, tiles = [], {}
            for k in range(0, len(frames), 16):
                png, t = _mosaic(frames[k:k + 16], rid, max_tiles=16)
                ims.append(Image(data=png, format="png"))
                tiles.update(t)
            audit.record("video_info", {}, d, [], tiles=tiles, images=_audit_save_images(rid, ims))
            fb = "".join(f"{x}\n" for x in audit.pop_feedback(rid))
            _sync_map()
            return [f"{fb}[result {rid}] {json.dumps(d)} | FOUR mosaic images, {len(frames)} frames across the whole video; "
                    f"tile ids: " + ", ".join(tiles), *ims]

        @mcp.tool(description=(
            f"Watch the video as frames sampled uniformly across a time range, returned as ONE "
            f"mosaic image of at most {AUDIT_REPLAY_MAX} labelled tiles. Omit start_time/end_time "
            f"to sweep the entire video."))
        @_no_keep
        def replay(n: int = 16, start_time: float = 0.0, end_time: float | None = None,
                   redo_of: str | None = None, keep: float | None = None) -> list:  # noqa: ANN201
            args = {"n": n, "start_time": start_time, "end_time": end_time,
                    **({"redo_of": redo_of} if redo_of else {})}
            msg = audit.gate("replay", args)
            if msg:
                return [msg]
            n = max(1, min(int(n), AUDIT_REPLAY_MAX))
            frames = store.replay_range(video_key, n=n, start_time=start_time, end_time=end_time)
            span_end = end_time if end_time is not None else info.duration
            reply = _mosaic_reply("replay", args, {"n": len(frames), "start_time": start_time,
                                                   "end_time": span_end}, frames,
                                  f"{len(frames)} frames from {start_time:.1f}s to {span_end:.1f}s as")
            note = _keep_one(frames, keep)
            return [reply[0] + note, *reply[1:]] if note else reply

    @mcp.tool(description="Fetch one specific frame, addressed by timestamp in seconds "
                          "or by 0-based frame index.")
    @_watch("get_frame")
    def get_frame(timestamp: float | None = None, frame_index: int | None = None,
                  anchor: str | None = None) -> list:  # noqa: ANN201
        fr = store.frame(video_key, index=frame_index, timestamp=timestamp)
        note = _file_frame(anchor, fr, "get_frame")
        return [f"frame_index={fr['frame_index']} t={fr['timestamp']:.2f}s "
                f"{fr['width']}x{fr['height']}{note}", _img(fr)]

    @mcp.tool(description=(
        "Magnify a rectangular region of one frame. The box is in normalised "
        "coordinates from 0 to 1, where (0,0) is top-left and (1,1) bottom-right, so "
        "you do not need to know the pixel dimensions. Useful for small or distant "
        "objects."))
    @_watch("zoom")
    def zoom(x0: float, y0: float, x1: float, y1: float,
             timestamp: float | None = None, frame_index: int | None = None,
             upscale: int = 2,
             anchor: str | None = None) -> list:  # noqa: ANN201
        fr = store.zoom(video_key, index=frame_index, timestamp=timestamp,
                        box=(x0, y0, x1, y1), upscale=int(upscale))
        note = _file_frame(anchor, fr, "zoom")
        return [f"zoom of frame_index={fr['frame_index']} t={fr['timestamp']:.2f}s "
                f"box={fr['box']} -> {fr['width']}x{fr['height']}{note}", _img(fr)]

    if _has_recon:

        def _file(anchor: str | None, slot: str, png: bytes, source: str,
                  t: float | None = None) -> str:
            """File a just-rendered picture on the map, or say that it was not filed."""
            if cogmap is None:
                return ""
            if not anchor and _force_map and t is not None:
                anchor = cogmap.frame_anchor(float(t))["id"]
            if not anchor:
                return (" | NOT ON THE MAP: this picture disappears after this step. "
                        "Pass anchor=\"<id>\" to keep it (a new id creates an anchor).")
            res = cogmap.attach_rendered(anchor, slot, png, source=source, t=t)
            return (f" | filed on the map at anchor {anchor} as {slot}"
                    if res.get("ok") else f" | NOT FILED: {res.get('error')}")

        def _rgb(ts: float):
            """The source frame at a timestamp, as an RGB array."""
            import io as _io
            import numpy as _np
            from PIL import Image as _PILImage
            fr = store.frame(video_key, timestamp=float(ts))
            return _np.array(_PILImage.open(_io.BytesIO(fr["bytes"])).convert("RGB"))

        @mcp.tool(description=(
            "Top-down floor plan of the whole space from a 3D reconstruction, with a "
            "1-metre grid, colour showing height above the floor, and the camera path in "
            "red. Optionally mark 3D points, given as [[x,y,z], ...] room coordinates "
            "from point_to_3d; a point's x and y are its position on this map's grid. "
            "Use this to compare positions of "
            "things that never appear in the same frame. "
            "It also MEASURES the space: area_m2 is the floor area and extent_m its width "
            "and depth, so you do not have to read spans off the picture. Note "
            "clipped_fraction: if it is above ~0.02 some geometry lies outside the drawn "
            "window and has been squashed onto the border, so do not read a wall there."))
        def birdseye_map(mark: list | None = None,
                         anchor: str | None = None) -> list:  # noqa: ANN201
            png, info = _bem(_recon(), mark=_mark_points(mark), rooms=_rooms() if _rooms_on else None,
                             cameras=os.environ.get("SVH_CAMERA_TOOLS", "") == "1")
            info.update(_rooms_fields())
            # t=None: a plan has no moment, and 0.0 would create a pseudo-anchor at the video start.
            note = _file(anchor, "birdseye", png, "birdseye_map", t=None)
            return [json.dumps(info) + note, Image(data=png, format="png")]

        if os.environ.get("SVH_CAMERA_TOOLS", "") == "1":       # multi-view stills (MindCube)
          @mcp.tool(description=(
            "How the camera (the viewer) moved between two moments of the video: forward_m and right_m are "
            "the move measured in the EARLIER view's own facing (right_m < 0 means it moved left), "
            "turn_right_deg the change of facing (negative = turned left), up_m the height change, plus a "
            "one-line summary. Use it for any question about how the viewer moved or turned between two "
            "views. When the video is a short clip of still photos, image k is the frame at t = k-1 s."))
          def camera_motion(from_timestamp: float, to_timestamp: float) -> str:
              return json.dumps(_cmo(_recon(), float(from_timestamp), float(to_timestamp)))

          @mcp.tool(description=(
            "Stand at the view nearest `timestamp` and see where every other view LOOKS relative to your facing: "
            "'your LEFT' means that view looks toward your left, so what it shows beyond the central object lies to "
            "your left; 'your RIGHT' likewise; 'back at you' means what it shows beyond the object lies behind you. "
            "Use it for 'from the viewpoint of image k, what is to the left / right / behind' questions; image k is "
            "the frame at t = k-1 s when the video is a few still photos."))
          def view_relations(timestamp: float) -> str:
              return json.dumps(_vrl(_recon(), float(timestamp)))

        @mcp.tool(description=(
            "Top-down view of one horizontal slab of the reconstruction, heights measured "
            "in metres above the floor. Use it to separate what stands at a given height: a "
            "slab at 0.4 to 1.0 shows furniture without the walls. It reports area_m2 and "
            "extent_m for THE SLAB. Do NOT use a low slab to measure the room -- furniture "
            "occludes the floor, and measured across this benchmark a 0.0-0.35 m slab comes "
            "out at about 0.57x the real floor area. For room size use birdseye_map."))
        def elevation_slice(height_from: float = 0.0, height_to: float = 0.4,
                            anchor: str | None = None) -> list:  # noqa: ANN201
            png, info = _els(_recon(), height_from, height_to)
            note = _file(anchor, "elevation", png,
                         f"elevation_slice {height_from:.2f}-{height_to:.2f} m", t=None)
            return [json.dumps(info) + note, Image(data=png, format="png")]

        @mcp.tool(description=(
            "One frame with real distance from the camera drawn on it as a colour map "
            "plus a labelled legend, and untrusted pixels greyed out. Tells you what is "
            "near and what is far, in metres."))
        @_watch("depth_overlay")
        def depth_overlay(timestamp: float,
                          anchor: str | None = None) -> list:  # noqa: ANN201
            png, info = _dov(_recon(), _rgb(timestamp), timestamp)
            note = _file(anchor, "depth", png, f"depth_overlay t={timestamp:.2f}s",
                         t=float(timestamp))
            return [json.dumps(info) + note, Image(data=png, format="png")]

        @mcp.tool(description=(
            "One frame annotated with metric scale: labelled contours of constant "
            "distance from the camera every `spacing` metres, plus a floor grid where the "
            "floor is visible. Read a distance by seeing which contours something lies "
            "between."))
        @_watch("scaled_frame")
        def scaled_frame(timestamp: float, spacing: float = 0.5,
                         anchor: str | None = None) -> list:  # noqa: ANN201
            png, info = _scf(_recon(), _rgb(timestamp), timestamp, spacing)
            note = _file(anchor, "scaled", png, f"scaled_frame t={timestamp:.2f}s",
                         t=float(timestamp))
            return [json.dumps(info) + note, Image(data=png, format="png")]

        @mcp.tool(description=(
            "The layout seen from a chosen viewpoint: a top-down view rotated so you are "
            "at the centre facing the given direction, with front/right/back/left "
            "quadrants marked and rings every metre. Both arguments are 3D room points "
            "[x,y,z] from point_to_3d. Pass targets=[[x,y,z], ...] and it MEASURES each one for you: "
            "forward_m, lateral_m, bearing_deg, side (front/right/back/left) and margin_m. "
            "Use those numbers rather than judging the quadrant by eye. If margin_m is below "
            "about 0.3 m the side is inside the noise of where you sampled the reference "
            "points, so say the question is close rather than asserting a side."))
        def standpoint_view(stand_at: list, face_towards: list,
                            targets: list | None = None,
                            anchor: str | None = None) -> list:  # noqa: ANN201
            stand_at, face_towards = _xyz("stand_at", stand_at), _xyz("face_towards", face_towards)
            targets = [_xyz("each target", x) for x in targets] if targets else targets
            png, info = _stv(_recon(), stand_at, face_towards, targets=targets)
            note = _file(anchor, "standpoint", png,
                         f"standpoint_view from {[round(float(x), 2) for x in stand_at]}",
                         t=None)
            return [json.dumps(info) + note, Image(data=png, format="png")]

        @mcp.tool(description=(
            "Every keyframe that sees a given 3D room point [x,y,z], with the timestamp "
            "and the pixel position in each. Use it to check an object from several "
            "viewpoints, or to test whether two things you found are the same object."))
        @_watch("locate_in_frames")
        def locate_in_frames(world_xyz: list, k: int = 4) -> str:
            hits, info = _lif(_recon(), world_xyz, k=int(k))
            return json.dumps({"frames": hits, **info})

        @mcp.tool(description=(
            "The 3D position of one pixel in a frame, so you can hand a position "
            "to birdseye_map, standpoint_view or locate_in_frames. `world` is [x, y, z] in "
            "metres in the room frame: x, y on the floor (birdseye_map's grid axes, not "
            "mirrored), z = height above the floor. Give the pixel in "
            "normalised coordinates from 0 to 1, where (0,0) is the top-left corner. "
            "Pass object=\"<id>\" to record this position on the cognitive map as that "
            "object (with name=\"...\" the first time, and anchor=\"<id>\" to note where "
            "you saw it); writing the same object id again refines its position and records "
            "the change. That is how two sightings of one thing stay one thing."))
        def point_to_3d(timestamp: float, u: float, v: float,
                        object: str | None = None,          # noqa: A002 - reads as `object=`
                        name: str = "",
                        anchor: str | None = None) -> str:
            if not (0.0 <= float(u) <= 1.0 and 0.0 <= float(v) <= 1.0):
                # pixel_to_world would silently clip a 0-1000 grid coordinate to the image corner.
                raise ValueError(f"u and v are fractions of the image width and height, each in [0, 1] (e.g. "
                                 f"u={float(u) / 1000:.2f}, v={float(v) / 1000:.2f} for a 0-1000 grid); got u={u}, v={v}")
            _r = _recon()
            kf = _r.nearest(float(timestamp))
            w, c = _r.pixel_to_world(kf, float(u), float(v))
            # Room coordinates, not the reconstruction's (see geometry_e.Recon.to_room).
            room = _r.to_room(w)
            if _force_map and audit is None and not object:
                object = cogmap.next_object_id(name or "object")  # noqa: A001 - one click, one entry; never merged
                name = name or object
                fa = cogmap.frame_anchor(_r.frame_time(kf))
                anchor = anchor or (fa["id"] if not fa["new"] else None)
            out = {"world": [round(float(x), 3) for x in room],
                   "confidence": round(c, 3),
                   "height_above_floor_m": round(float(room[2]), 2),
                   "timestamp_used": round(_r.frame_time(kf), 2),
                   "usable": bool(c >= 0.5),
                   # Not "note": the scale_check() spread after it would overwrite it.
                   "measurement": ("pass `world` to the other geometry tools" if c >= 0.5
                                   else _unusable_note()),
                   **_r.scale_check()}
            if _rooms_on:
                out["room"] = _room_of(out["world"]) or None
            _verify_record(unusable=bool(c < 0.5))
            if cogmap is not None:
                if object:
                    from ..cogmap.schema import canonical_id
                    object = canonical_id(object)  # noqa: A001
                    res = cogmap.register_object(object, out["world"], name=name,
                                                 anchor=anchor, room=out.get("room") or "", measurement={
                                                     "tool": "point_to_3d",
                                                     "confidence": float(c),
                                                     "usable": out["usable"],
                                                     "timestamp_used": out["timestamp_used"],
                                                     "pixel": [float(u), float(v)],
                                                     "coordinate_frame": "room",
                                                     "unit": "m",
                                                 })
                    if not res.get("ok"):
                        out["map"] = f"NOT recorded: {res.get('error')}"
                    elif anchor and not res.get("anchor_linked"):
                        # register_object keeps the position but drops a link to an unknown anchor; say so.
                        out["map"] = (f"object {object!r} recorded at this position, but anchor "
                                      f"{anchor!r} does not exist so the sighting is NOT linked "
                                      f"to a moment. Create the anchor, then write it again.")
                    else:
                        out["map"] = f"object {object!r} recorded at this position"
                else:
                    out["map"] = ("this position is NOT on the map. Pass "
                                  "object=\"<id>\" to record it as an object, so that two "
                                  "sightings of the same thing are one entry.")
            return json.dumps(out)

    if cogmap is not None:
        @mcp.tool(description=(
            "Look at the WHOLE cognitive map: every anchor in time order, with its pictures "
            "and its note. Returns the map as one image plus a text index of what is on it. "
            "Start here, and come back to it whenever you need to see what you know."))
        def map_view() -> list:
            data, meta = cogmap.view_png()
            if audit is not None:
                meta = {**meta, **audit.map_view_meta()}
            return [Image(data=data, format="png"), json.dumps(meta)]

        @mcp.tool(description=(
            "Add to or correct the cognitive map. Pass a patch:\n"
            '  {"anchors":[{"id":"a7","t":31.5,"label":"kitchen doorway",\n'
            '     "attach":["keyframe","depth","standpoint"],\n'
            '     "event":{"name":"...","description":"...","objects":["stool"]}}],\n'
            '   "objects":[{"id":"stool","name":"step stool","world":[-0.9,-0.4,2.8],\n'
            '     "anchors":["a7"],"note":"..."}]}\n'
            "`attach` names pictures the harness renders for you from the reconstruction: "
            "keyframe, depth, standpoint (these three stack above the axis), and birdseye, "
            "elevation, scaled (these go in an extra row). Writing an id that already "
            "exists updates it and records the change, so correct a mistake by writing over "
            "it rather than adding a duplicate. Get `world` from point_to_3d."))
        def map_write(patch: _Patch) -> str:
            from ..cogmap import MapError
            dropped = []
            if audit is not None and getattr(audit, "no_carry", False) and audit.live:
                # A hand-written position is kept only if a verified click backs it.
                patch, dropped = audit.audit_map_patch(patch)
            try:
                m, log = cogmap.apply(patch)
            except MapError as exc:
                # Returned, not raised, so the agent sees why the write was rejected.
                return json.dumps({"ok": False, "error": str(exc)})
            return json.dumps({"ok": True, "changed": log, "anchors": len(m.anchors),
                               "objects": len(m.objects), "revisions": len(m.revisions),
                               **({"positions_not_recorded": dropped} if dropped else {})})

        @mcp.tool(description=(
            "One anchor of the map at full size, for when a thumbnail is too small to read "
            "-- a distance legend or a ring label, for instance."))
        @_watch("map_zoom")
        def map_zoom(anchor_id: str) -> list:
            try:
                data, meta = cogmap.zoom(anchor_id)
            except KeyError:
                return [json.dumps({"ok": False,
                                    "error": f"no anchor {anchor_id!r}; call map_view"})]
            return [Image(data=data, format="png"), json.dumps(meta)]

    if audit is not None:
        def _sync_map() -> None:
            if cogmap is not None:
                meta = audit.map_view_meta()
                cogmap.set_audit(description=meta["video_description"] or "", claims=meta["claims"])

        # The invisible audit keeps the plain tool surface: no audit tools.
        if audit.visible:
            _ov = os.environ.get("SVH_OVERVIEW") == "1"
            _ov_anchors = _ov and cogmap is not None and os.environ.get("SVH_OVERVIEW_ANCHORS") == "1"
            _desc_help = (
                ("Write the inventory of the video from the 64-frame overview video_info showed: every object category, "
                 "how many distinct instances, the first tile time each appears, then the layout in two sentences. It "
                 "becomes the first entry of the cognitive map; the 64 frames themselves are not kept"
                 + (", except the overview tiles you pass in anchors=[<tile seconds>, ...] (up to 8; pick the ones that "
                    "best show what the question asks about), which become the map's opening anchors -- six evenly "
                    "spaced tiles if you pass none." if _ov_anchors else "."))
                if _ov else
                "Write the 2-4 sentence description of the video (the kind of space, its rooms, its main "
                "objects) from the video_info mosaic. It becomes the first entry of the cognitive map; "
                "the 8 frames themselves are not kept.")

            def _opening_anchors(picks) -> list:
                """File overview tiles as the map's opening anchors: the picked ones (up to 8), else six evenly
                spaced."""
                fr = list(_overview_frames)
                if not fr:
                    return []
                if picks:
                    chosen = []
                    for p in list(picks)[:8]:
                        try:
                            f = min(fr, key=lambda x: abs(float(x["timestamp"]) - float(p)))
                        except (TypeError, ValueError):
                            continue
                        if f not in chosen:
                            chosen.append(f)
                else:
                    chosen = [fr[round(i * (len(fr) - 1) / 5)] for i in range(6)]
                out = []
                for f in chosen:
                    fa = cogmap.frame_anchor(float(f["timestamp"]))
                    res = cogmap.attach_rendered(fa["id"], "keyframe", f["bytes"],
                                                 source=f"overview tile t={float(f['timestamp']):.2f}s",
                                                 t=float(f["timestamp"]))
                    if res.get("ok"):
                        out.append({"anchor": fa["id"], "t": round(float(f["timestamp"]), 2)})
                return out

            def _anchors_param(fn):
                """Drop the `anchors` parameter unless SVH_OVERVIEW_ANCHORS is on."""
                if _ov_anchors:
                    return fn
                sig = inspect.signature(fn, eval_str=True)
                fn.__signature__ = sig.replace(parameters=[p for p in sig.parameters.values() if p.name != "anchors"])
                return fn

            @mcp.tool(description=_desc_help)
            @_anchors_param
            def describe_video(text: str, anchors: list[float] | None = None) -> str:
                res = audit.describe(text)
                if res.get("ok"):
                    if _ov_anchors:
                        res["anchors"] = _opening_anchors(anchors)
                    _sync_map()
                    if _map_edit:
                        # The seeded opening anchors get their notes too.
                        for a in cogmap.load().ordered():
                            if "keyframe" in a.visual and not a.event.description:
                                _caption(a.id, store.frame(video_key, timestamp=float(a.t))["bytes"])
                return json.dumps(res)

            if audit.mode == "A":           # mode B extracts values itself
                @mcp.tool(description=(
                    "Declare the values you rely on, each with its source, so they can be audited. items is a "
                    "list of objects: number {type, value, unit, source | derivation}, direction {type, value, "
                    "source | label_from:{stand, face, target}}, temporal {type, value, unit, source}, identity "
                    "{type, source: <point_to_3d result id>, name, subject}. Re-claim after a redo with "
                    "claim_id; withdraw with {claim_id, retract: true}. Returns each claim's audit verdict."))
                def claim(items: list) -> str:
                    out = audit.claim(items)
                    _sync_map()
                    return json.dumps(out)

            @mcp.tool(description="Pending, open and settled claims, and what the gate is waiting for.")
            def audit_status() -> str:
                return json.dumps(audit.status())

            if audit.mode == "A":
                @mcp.tool(description=(
                    "Submit the final answer with the ids of the claims it rests on. The answer is certified "
                    "only if every cited claim is cleared or fixed. Then print FINAL ANSWER: <answer>."))
                def submit_answer(answer: str, claims: list) -> str:
                    res = audit.submit_answer(answer, claims)
                    _sync_map()
                    return json.dumps(res)
            else:
                @mcp.tool(description=(
                    "Submit the final answer. Then print FINAL ANSWER: <answer>."))
                def submit_answer(answer: str) -> str:
                    if _reconcile and not _reconciled[0] and cogmap is not None:
                        _reconciled[0] = True
                        ev = map_as_text(cogmap.json_path, max_chars=12000, pairwise=False, results=False)
                        if ev:
                            return ("NOT RECORDED YET -- check this answer against your cognitive map first (once per "
                                    "question). Your map's evidence is below. If the answer agrees with it, call "
                                    "submit_answer again with the same answer. If it does not, change the answer, or "
                                    "say in one sentence which map entry is wrong and what evidence overturns it, then "
                                    "call submit_answer again.\n\n" + ev)
                    res = audit.submit_answer(answer)
                    _sync_map()
                    # Certification is an offline label; agents shown it chased it. Refusals still reach them.
                    if not res.get("ok"):
                        return json.dumps(res)
                    return json.dumps({"ok": True, "id": res.get("id"), "note": "answer recorded"})

    return mcp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cogmap", default=os.environ.get(ENV_COGMAP, ""),
                    help="directory for this question's cognitive map")
    ap.add_argument("--question-id", default=os.environ.get(ENV_QUESTION_ID, ""))
    ap.add_argument("--question", default=os.environ.get(ENV_QUESTION, ""))
    ap.add_argument("--videos",
                    default=os.environ.get(ENV_VIDEO_ROOT, "data/vsi/videos"))
    ap.add_argument("--video-key", default=os.environ.get(ENV_VIDEO_KEY, ""))
    ap.add_argument("--max-long-edge", type=int,
                    default=int(os.environ.get(ENV_MAX_LONG_EDGE, "640")))
    ap.add_argument("--format", default=os.environ.get(ENV_FORMAT, "jpeg"))
    ap.add_argument("--replay-max", type=int,
                    default=int(os.environ.get(ENV_REPLAY_MAX,
                                               str(DEFAULT_REPLAY_MAX))))
    ap.add_argument("--recon", default=os.environ.get(ENV_RECON, ""))
    # HTTP lets the caller wait for the server before launching Codex, which does not block on MCP tool discovery.
    ap.add_argument("--http-port", type=int,
                    default=int(os.environ.get(ENV_HTTP_PORT, "0") or 0),
                    help="serve streamable HTTP on this port instead of stdio")
    ap.add_argument("--http-host", default=os.environ.get(ENV_HTTP_HOST, "127.0.0.1"))
    args = ap.parse_args()

    if not args.video_key:
        print(f"error: no video key (pass --video-key or set {ENV_VIDEO_KEY})",
              file=sys.stderr)
        return 2
    if not (Path(args.videos) / f"{args.video_key}.mp4").exists():
        print(f"error: video not found: {args.video_key}", file=sys.stderr)
        return 2

    store = FrameStore(args.videos, max_long_edge=args.max_long_edge,
                       image_format=args.format)
    server = build_server(store, args.video_key, args.format, args.replay_max,
                          recon_path=args.recon or None,
                          cogmap_root=args.cogmap or None,
                          question_id=args.question_id, question=args.question)
    if args.http_port:
        server.settings.host = args.http_host
        server.settings.port = args.http_port
        # A supervising harness waits for this line.
        print(f"svh-frames listening on http://{args.http_host}:{args.http_port}"
              f"{server.settings.streamable_http_path}", flush=True)
        server.run("streamable-http")
    else:
        server.run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
