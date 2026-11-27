"""Map-off arm (SVH_NO_MAP=1 with SVH_PROMPT_VARIANT=E3): no map tools or map sentences in the prompt; the audit and its
rollback still work."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from svh import prompt as P
from svh.harnesses import base as B
from vsi_data import needs_scene

ROOT = Path(__file__).resolve().parents[1]
RECON = ROOT / "data/vsi/recon/41069025.npz"
ITEM = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How many chairs?", options=None,
                       question_type="object_counting", ground_truth="2")
E3 = {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_PROMPT_VARIANT": "E3"}


@pytest.fixture
def ac(tmp_path, fake_recon):
    def make(cogmap=False):
        return B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="m",
                               condition_id="x", out_dir=tmp_path / "r0",
                               cfg={"geometry": {"recon_root": fake_recon(ITEM.video_key)},
                                    "cogmap": {"enabled": cogmap, "root": str(tmp_path / "cm")}})
    return make


def test_the_no_map_prompt_has_no_map(monkeypatch, ac):
    monkeypatch.delenv("SVH_PROMPT_ADDENDUM", raising=False)
    for k, v in {**E3, "SVH_NO_MAP": "1"}.items():
        monkeypatch.setenv(k, v)
    p = B.question_prompt(ITEM, ac())
    assert p.startswith(P.AGENT_PROMPT_VARIANT_E3_NOMAP.strip())
    assert "map_view" not in p and "COGMAP" not in p and "cognitive map" not in p.lower()
    assert "How many chairs?" in p and "FINAL ANSWER" in p
    assert B.prompt_version_for(ITEM, ac()) == "prompt_v5_varE3_nomap"


def test_the_no_map_arm_with_its_addenda(monkeypatch, ac):
    for k, v in {**E3, "SVH_NO_MAP": "1", "SVH_PROMPT_ADDENDUM": "overviewnm,measure"}.items():
        monkeypatch.setenv(k, v)
    p = B.question_prompt(ITEM, ac())
    assert P.PROMPT_ADDENDA["overviewnm"].strip() in p and P.PROMPT_ADDENDA["measure"].strip() in p
    assert "cognitive map" not in p.lower()
    assert B.prompt_version_for(ITEM, ac()) == "prompt_v5_varE3_nomap+overviewnm,measure"


@pytest.mark.parametrize("variant", ["D", "C", "CA"])
def test_the_no_map_arm_is_defined_for_e3_only(monkeypatch, ac, variant):
    for k, v in {**E3, "SVH_PROMPT_VARIANT": variant, "SVH_NO_MAP": "1"}.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match="E3"):
        B.question_prompt(ITEM, ac())


def test_the_no_map_arm_needs_the_audit(monkeypatch, ac):
    monkeypatch.setenv("SVH_PROMPT_VARIANT", "E3")
    monkeypatch.setenv("SVH_NO_MAP", "1")
    monkeypatch.delenv("SVH_AUDIT", raising=False)
    with pytest.raises(ValueError, match="SVH_AUDIT=1"):
        B.question_prompt(ITEM, ac())


def test_the_no_map_server_still_knows_the_question(monkeypatch, ac, tmp_path):
    for k, v in {**E3, "SVH_NO_MAP": "1"}.items():
        monkeypatch.setenv(k, v)
    env = B.mcp_config_json(ITEM.video_key, ac(), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert "SVH_COGMAP" not in env and env["SVH_RECON"].endswith("41069025.npz")
    assert env["SVH_QUESTION_ID"] == "7" and env["SVH_QUESTION_TYPE"] == "object_counting" and env["SVH_QUESTION"]
    assert env["SVH_AUDIT_DIR"] == str(tmp_path / "audit_nomap")


def test_the_gateway_is_told_where_a_no_map_rollback_is_written(monkeypatch, ac, tmp_path):
    sent = {}
    monkeypatch.setattr(B.httpx, "post", lambda url, json=None, timeout=None: sent.update({url: json}))
    for k, v in {**E3, "SVH_NO_MAP": "1"}.items():
        monkeypatch.setenv(k, v)
    B.register_cogmap("http://gw", "codex-q7", ITEM, ac())
    assert sent["http://gw/sessions/codex-q7/cogmap"] == {"json": str(tmp_path / "audit_nomap" / "q7" / "map.json")}


def test_the_launcher_flag_cannot_turn_the_map_back_on(monkeypatch):
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("run_harness", ROOT / "scripts/run_harness.py")
    RH = importlib.util.module_from_spec(spec)
    sys.modules["run_harness"] = RH
    spec.loader.exec_module(RH)
    monkeypatch.setenv("SVH_NO_MAP", "1")
    assert RH.wants_cogmap(True) is False
    monkeypatch.delenv("SVH_NO_MAP")
    assert RH.wants_cogmap(True) is True and RH.wants_cogmap(False) is False


@needs_scene()
def test_a_no_map_rollback_is_written_beside_the_audit_ledger(monkeypatch, tmp_path):
    from svh.audit.session import AuditSession
    from svh.tools import mcp_server as M
    from svh.tools.frames import FrameStore
    for k, v in {**E3, "SVH_AUDIT_DIR": str(tmp_path / "aud"), "SVH_AUDIT_ROLLBACK": "1",
                 "SVH_AUDIT_IDENTITY_CHECK": "box", "SVH_AUDIT_ACT": "force"}.items():
        monkeypatch.setenv(k, v)

    class R:
        def locate(self, jpeg, name):
            return {"ok": True, "boxes": [[0.1, 0.1, 0.9, 0.9]], "raw": ""}
    monkeypatch.setattr(M, "_make_relocalizer", lambda *a, **k: R())
    once = [{"marker": "[result r1]", "replacement": "ROLLED BACK"}]
    monkeypatch.setattr(AuditSession, "pop_rollback", lambda self: once.pop() if once else None)
    srv = M.build_server(FrameStore(ROOT / "data/vsi/videos"), ITEM.video_key, "jpeg", recon_path=str(RECON),
                         cogmap_root=None, question_id="7", question=ITEM.question)
    call = lambda n, a: asyncio.run(srv.call_tool(n, a))  # noqa: E731
    names = {t.name for t in asyncio.run(srv.list_tools())}
    assert not {"map_view", "map_write", "map_zoom"} & names
    call("video_info", {})
    call("describe_video", {"text": "A living room."})
    call("get_frame", {"timestamp": 3.0})
    assert json.loads((tmp_path / "aud" / "q7" / "rollback.json").read_text())["marker"] == "[result r1]"


def test_the_rollback_text_does_not_promise_a_map_when_there_is_none(tmp_path):
    from svh.audit.session import AuditSession
    (tmp_path / "reasoning").mkdir()
    S = AuditSession(tmp_path / "audit", "codex-q1", str(tmp_path / "reasoning"), None, pixel_to_room=None,
                     frame_jpeg=None, mode="B", audit_values=False, rollback=True, has_map=False)
    S._unresolved["chair"] = {"name": "chair", "rid": "r3", "t": 1.0}
    S.ledger.results["r9"] = {"args": {"timestamp": 4.0}, "fields": {"timestamp_used": 4.0}}
    S._request_rollback("c2", "r9", "chair", [1.0, 2.0, 0.5])
    assert "cognitive map" not in S._rollback_req["replacement"]
