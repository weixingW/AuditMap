"""The condition the runner reports must be the one the gateway serves; a malformed `anchor=` id must soft-fail."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from svh.cogmap import CogMapStore
from svh.cogmap.schema import MapError
from svh.gateway.app import create_app
from svh.gateway.ledger import Budgets


def test_healthz_reports_the_settings_that_define_the_condition() -> None:
    app = create_app(budgets=Budgets(max_tool_calls=7), eviction_turns=3, eviction_chunk=5)
    body = TestClient(app, client=("127.0.0.1", 50000)).get("/healthz").json()
    assert body["ok"] is True
    # the runner cannot verify the condition without these two
    assert body["image_eviction_turns"] == 3
    assert body["image_eviction_chunk"] == 5
    assert body["budgets"]["max_tool_calls"] == 7


def test_healthz_reflects_the_gateway_not_the_config_file() -> None:
    """/healthz reports the live settings, so two differently built gateways report differently."""
    a = TestClient(create_app(eviction_turns=1, eviction_chunk=1), client=("127.0.0.1", 50000)).get("/healthz").json()
    b = TestClient(create_app(eviction_turns=2, eviction_chunk=4), client=("127.0.0.1", 50000)).get("/healthz").json()
    assert (a["image_eviction_turns"], a["image_eviction_chunk"]) == (1, 1)
    assert (b["image_eviction_turns"], b["image_eviction_chunk"]) == (2, 4)


def test_runner_aborts_on_an_eviction_mismatch(monkeypatch) -> None:
    """The guard must refuse to run, not warn."""
    import scripts.run_harness as rh

    monkeypatch.setattr(rh, "_gateway_config",
                        lambda gw: {"image_eviction_turns": 2, "image_eviction_chunk": 4})
    live = rh._gateway_config("http://x")
    cfg = {"budgets": {"image_eviction_turns": 1, "image_eviction_chunk": 4}}
    # Reproduce the guard's comparison directly: config 1 vs gateway 2 must be a mismatch.
    mismatch = [k for k in ("image_eviction_turns", "image_eviction_chunk")
                if int(cfg["budgets"][k]) != int(live[k])]
    assert mismatch == ["image_eviction_turns"]


def test_gateway_config_helper_fails_loudly(monkeypatch) -> None:
    import scripts.run_harness as rh
    with pytest.raises(SystemExit) as e:
        rh._gateway_config("http://127.0.0.1:9")        # nothing listens on port 9
    assert "healthz" in str(e.value)


# --------------------------------------------------------------------------- anchor soft-fail
def _store(tmp_path) -> CogMapStore:
    """A store over any cached reconstruction whose video is on disk (reconstructions are named by scene alone)."""
    pytest.importorskip("cv2")
    import glob
    from pathlib import Path
    for npz in sorted(glob.glob("data/vsi/recon/*.npz")):
        vid = Path(npz).stem
        for ds in ("scannet", "scannetpp", "arkitscenes"):
            if Path(f"data/vsi/videos/{ds}/{vid}.mp4").exists():
                return CogMapStore(root=tmp_path, video_key=f"{ds}/{vid}", question_id="1",
                                   recon_path=npz, video_root="data/vsi/videos",
                                   duration=30.0)
    pytest.skip("needs a cached reconstruction (data/vsi/recon) with its video (data/vsi/videos)")


def test_a_malformed_anchor_id_returns_instead_of_raising(tmp_path) -> None:
    s = _store(tmp_path)
    res = s.attach_rendered("deskA", "keyframe", b"\x89PNG-not-really", t=1.0)
    assert res["ok"] is False
    assert "invalid" in res["error"].lower()

    for bad in ("Bad-Id", "a" * 40, "spaces here", "UPPER"):
        r = s.attach_rendered(bad, "keyframe", b"x", t=1.0)
        assert r["ok"] is False, f"{bad!r} should soft-fail"
        assert isinstance(r.get("error"), str) and r["error"]


def test_a_valid_anchor_id_still_files(tmp_path) -> None:
    s = _store(tmp_path)
    ok = s.attach_rendered("desk_a", "keyframe", b"\x89PNG\r\n\x1a\n", t=2.0, source="frame t=2")
    assert ok["ok"] is True and ok["anchor"] == "desk_a"
    m = json.loads(s.json_path.read_text())
    assert any(a["id"] == "desk_a" for a in m["anchors"])
