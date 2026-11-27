"""Every artifact the agent may ask for must render, and the map must fit the API's image size limit."""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from svh.cogmap import RENDERABLE, CogMapStore  # noqa: E402
from svh.cogmap.render import to_png  # noqa: E402
from svh.cogmap.schema import Anchor, Artifact, CogMap, Event  # noqa: E402

VIDEO = "arkitscenes/47333457"
RECON = ROOT / "data/vsi/recon/47333457.npz"
VIDEO_FILE = ROOT / "data/vsi/videos" / f"{VIDEO}.mp4"


def _store(tmp: str) -> CogMapStore:
    return CogMapStore(root=tmp, video_key=VIDEO, question_id="t",
                       recon_path=RECON, video_root=ROOT / "data/vsi/videos")


@pytest.mark.skipif(not (RECON.exists() and VIDEO_FILE.exists()),
                    reason=f"needs the local recon cache and video for {VIDEO} (data/vsi/recon, data/vsi/videos)")
def test_every_renderable_kind_renders():
    tmp = tempfile.mkdtemp()
    try:
        st = _store(tmp)
        st.apply({"anchors": [{"id": "a1", "t": 20.0}]})
        for kind in sorted(RENDERABLE):
            st.apply({"anchors": [{"id": "a1", "attach": [kind]}]})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_map_never_exceeds_the_image_ceiling():
    """The renderer must fit 2000 px for ANY anchor count, with or without an extra row."""
    tmp = tempfile.mkdtemp()
    try:
        for n in (1, 9, 10, 20, 60, 120, 400):
            for has_extra in (False, True):
                m = CogMap(video_key="v", question_id="1", duration=200.0)
                for i in range(n):
                    a = Anchor(id=f"a{i + 1}", t=i * 200.0 / max(1, n - 1) if n > 1 else 0.0,
                               event=Event(name=f"a{i}", description="x" * 90))
                    if has_extra and i % 3 == 0:
                        a.extra = [Artifact(slot="birdseye", path="/nonexistent.png")]
                    m.anchors.append(a)
                _p, size = to_png(m, Path(tmp) / f"m{n}{has_extra}.png")
                assert max(size) <= 2000, f"n={n} extra={has_extra} -> {size}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
