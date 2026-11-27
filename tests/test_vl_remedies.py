"""A checker that is not the agent's model (SVH_AUDIT_CHECKER_MODEL / SVH_AUDIT_CHECKER_PORT), and the prompt addenda
(SVH_PROMPT_ADDENDUM): appended after the variant's prompt, before the question, and recorded in the prompt version."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from svh import prompt as P
from svh.audit.relocalize import Relocalizer
from svh.harnesses import base as B
from svh.tools import mcp_server as M

ITEM = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How many chairs?",
                       options=None, question_type="object_counting")


def _ac(tmp_path, model="qwen3-vl-8b-thinking", gateway="http://127.0.0.1:8787"):
    (tmp_path / "recon").mkdir(exist_ok=True)
    (tmp_path / "recon" / "41069025.npz").write_bytes(b"")     # a stand-in: the harness only checks it exists
    return B.AdapterConfig(gateway=gateway, video_root="data/vsi/videos", model=model, condition_id="x",
                           out_dir=tmp_path, cfg={"geometry": {"recon_root": str(tmp_path / "recon")},
                                                  "cogmap": {"enabled": True}})


def _serve(reply):
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def test_relocalizer_posts_to_an_explicit_checker_url():
    srv, seen = _serve('{"boxes": [[100, 200, 300, 400]]}')
    R = Relocalizer("http://127.0.0.1:1", "qwen3.8-27b", "audit-codex-q1", kind="box",
                    url=f"http://127.0.0.1:{srv.server_port}/v1/chat/completions")
    assert R.locate(b"x", "bed")["ok"]
    assert seen["path"] == "/v1/chat/completions" and seen["body"]["model"] == "qwen3.8-27b"
    srv.shutdown()


def test_checker_endpoint_pairs_each_gateway_with_its_checker_replica(monkeypatch):
    monkeypatch.setenv("SVH_AUDIT_CHECKER_MODEL", "qwen3.8-27b")
    monkeypatch.setenv("SVH_AUDIT_CHECKER_PORT", "8100")
    assert M._checker_endpoint("http://127.0.0.1:8790", "qwen3-vl-8b-thinking") == \
        ("http://127.0.0.1:8103/v1/chat/completions", "qwen3.8-27b")
    with pytest.raises(ValueError):
        M._checker_endpoint("http://127.0.0.1:8000", "qwen3-vl-8b-thinking")   # not one of the 8787+i gateways


def test_no_checker_override_keeps_the_agent_model(monkeypatch):
    monkeypatch.delenv("SVH_AUDIT_CHECKER_MODEL", raising=False)
    monkeypatch.delenv("SVH_AUDIT_CHECKER_PORT", raising=False)
    assert M._checker_endpoint("http://127.0.0.1:8790", "qwen3-vl-8b-thinking") == (None, "qwen3-vl-8b-thinking")
    R = M._make_relocalizer("http://127.0.0.1:8790", "qwen3-vl-8b-thinking", "s", kind="box")
    assert R.url == "http://127.0.0.1:8790/s/s/v1/chat/completions" and R.model == "qwen3-vl-8b-thinking"


def test_checker_override_reaches_the_relocalizer(monkeypatch):
    monkeypatch.setenv("SVH_AUDIT_CHECKER_MODEL", "qwen3.8-27b")
    monkeypatch.setenv("SVH_AUDIT_CHECKER_PORT", "8100")
    R = M._make_relocalizer("http://127.0.0.1:8788", "qwen3-vl-8b-thinking", "s", kind="box")
    assert R.url == "http://127.0.0.1:8101/v1/chat/completions" and R.model == "qwen3.8-27b" and not R.yx


def test_harness_forwards_the_checker_override(monkeypatch, tmp_path):
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_CHECKER_MODEL": "qwen3.8-27b", "SVH_AUDIT_CHECKER_PORT": "8100"}.items():
        monkeypatch.setenv(k, v)
    env = B.mcp_config_json(ITEM.video_key, _ac(tmp_path), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_CHECKER_MODEL"] == "qwen3.8-27b" and env["SVH_AUDIT_CHECKER_PORT"] == "8100"


@pytest.mark.parametrize("variant,audit,addenda", [
    ("E3", {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B"}, "mapforce2,overview,mapeditn"),
    ("E3", {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B"}, "mapforce2,overview,mapeditn,views")])
def test_addenda_follow_the_variant_prompt(monkeypatch, tmp_path, variant, audit, addenda):
    for k in ("SVH_AUDIT", "SVH_AUDIT_MODE", "SVH_PROMPT_ADDENDUM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SVH_PROMPT_VARIANT", variant)
    for k, v in {**audit, "SVH_AUDIT_VALUES": "0"}.items():
        monkeypatch.setenv(k, v)
    ac = _ac(tmp_path)
    plain, version = B.question_prompt(ITEM, ac), B.prompt_version_for(ITEM, ac)
    monkeypatch.setenv("SVH_PROMPT_ADDENDUM", addenda)
    p = B.question_prompt(ITEM, ac)
    head = plain.split(P.format_question(ITEM.question, ITEM.options, ITEM.question_type))[0].strip()
    texts = [P.PROMPT_ADDENDA[n].strip() for n in addenda.split(",")]
    assert p.startswith(head) and all(t in p for t in texts)
    assert [p.index(t) for t in texts] == sorted(p.index(t) for t in texts)          # in the order given
    assert p.index(texts[-1]) < p.index("How many chairs?")
    assert B.prompt_version_for(ITEM, ac) == version + "+" + addenda


def test_unknown_addendum_refuses_to_start(monkeypatch, tmp_path):
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_PROMPT_VARIANT": "E3"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("SVH_PROMPT_ADDENDUM", "nope")
    with pytest.raises(ValueError):
        B.question_prompt(ITEM, _ac(tmp_path))
