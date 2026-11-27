import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from svh.audit.relocalize import Relocalizer, parse_reply


def test_parse_reply():
    assert parse_reply('<think></think>{"u": 0.31, "v": 0.7}') == {"u": 0.31, "v": 0.7}
    assert parse_reply('{"not_visible": true}') == {"not_visible": True}
    assert parse_reply("the chair is left") is None
    assert parse_reply('{"u": 1700, "v": 0.2}') is None            # out of range
    # Qwen's native grounding grid is 0..1000
    assert parse_reply('{"u": 150, "v": 750}') == {"u": 0.15, "v": 0.75}


def test_parse_boxes():
    assert parse_reply('{"boxes": [[100, 200, 300, 400], [500, 500, 600, 700]]}') == {
        "boxes": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.6, 0.7]]}
    assert parse_reply('[{"bbox_2d": [100, 200, 300, 400], "label": "sofa"}]') == {
        "boxes": [[0.1, 0.2, 0.3, 0.4]]}
    assert parse_reply('{"box": [0.1, 0.2, 0.3, 0.4]}') == {"boxes": [[0.1, 0.2, 0.3, 0.4]]}
    assert parse_reply('{"boxes": []}') == {"not_visible": True}


def test_box_request_is_blind():
    srv, seen = _serve('{"boxes": [[100, 200, 300, 400]]}')
    R = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "qwen3.8-27b", "audit-codex-q1", kind="box")
    out = R.locate(b"\xff\xd8fakejpeg", "sofa")
    assert out["ok"] and out["boxes"] == [[0.1, 0.2, 0.3, 0.4]]
    assert "box" in json.dumps(seen["body"]["messages"][0]) and "u_agent" not in json.dumps(seen["body"])


def _serve(reply, status=200):
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def test_locate_blind_request():
    srv, seen = _serve('{"u": 0.5, "v": 0.25}')
    R = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "qwen3.8-27b", "audit-codex-q1")
    out = R.locate(b"\xff\xd8fakejpeg", "stool")
    assert out["ok"] and out["u"] == 0.5 and seen["path"].startswith("/s/audit-codex-q1/")
    text = json.dumps(seen["body"])
    assert "stool" in text and "u_agent" not in text            # blind: no agent point sent
    assert seen["body"]["temperature"] == 0
    srv.shutdown()


def test_locate_infra_failure():
    srv, _ = _serve("x", status=500)
    out = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "m", "s").locate(b"x", "bed")
    assert out["ok"] is False and "error" in out
    srv.shutdown()


def test_parse_flat_malformed_box():
    """One box, unbracketed: '{"boxes": [619, 0, 1000, 862]]}'."""
    assert parse_reply('{"boxes": [619, 0, 1000, 862]]}') == {"boxes": [[0.619, 0.0, 1.0, 0.862]]}
    assert parse_reply('{"boxes": [619, 0, 1000, 862]}') == {"boxes": [[0.619, 0.0, 1.0, 0.862]]}


def test_parse_reply_never_raises():
    for bad in ('{"boxes": 5}', '{"boxes": true}', '{"u": [1], "v": 2}', '[1, 2, 3, 4]', '{"box": "x"}'):
        assert parse_reply(bad) is None or isinstance(parse_reply(bad), dict)


# A thinking-only checker ignores enable_thinking=False and thinks in plain text; SVH_AUDIT_CHECKER_MAX_TOKENS gives
# every checker request room to finish. Unset, the budgets are unchanged.
def test_checker_budget_defaults_are_unchanged(monkeypatch):
    monkeypatch.delenv("SVH_AUDIT_CHECKER_MAX_TOKENS", raising=False)
    assert Relocalizer("http://x", "m", "s").request_body(b"x", "sofa")["max_tokens"] == 64
    assert Relocalizer("http://x", "m", "s", kind="box").request_body(b"x", "sofa")["max_tokens"] == 200


def test_checker_budget_reaches_every_request(monkeypatch):
    monkeypatch.setenv("SVH_AUDIT_CHECKER_MAX_TOKENS", "4096")
    srv, seen = _serve('{"boxes": [[100, 200, 300, 400]]}')
    R = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "qwen3-vl-8b-thinking", "audit-codex-q1", kind="box")
    R.locate(b"\xff\xd8fakejpeg", "sofa")
    assert seen["body"]["max_tokens"] == 4096
    import io
    from PIL import Image
    jpg = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 200, 200)).save(jpg, format="JPEG")
    R.confirm(jpg.getvalue(), "sofa", (0.5, 0.5))
    assert seen["body"]["max_tokens"] == 4096
    R.pick_tile(b"\x89PNGfake", "sofa", 4)
    assert seen["body"]["max_tokens"] == 4096
    srv.shutdown()


def test_harness_forwards_the_checker_budget(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from svh.harnesses import base as B
    for k, v in {"SVH_AUDIT": "1", "SVH_AUDIT_CHECKER_MAX_TOKENS": "4096"}.items():
        monkeypatch.setenv(k, v)
    ac = B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos", model="qwen3-vl-8b-thinking",
                         condition_id="x", out_dir=tmp_path, cfg={"geometry": {"recon_root": "data/vsi/recon"}})
    item = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="q", options=None, question_type="")
    env = B.mcp_config_json(item.video_key, ac, item)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_CHECKER_MAX_TOKENS"] == "4096"


# Gemma writes boxes y-first ([ymin, xmin, ymax, xmax]) although SYSTEM_BOX asks for x-first; Qwen writes them x-first.
# The order follows the checker model; SVH_AUDIT_BOX_ORDER overrides it.
def test_a_gemma_checker_box_is_read_y_first(monkeypatch):
    monkeypatch.delenv("SVH_AUDIT_BOX_ORDER", raising=False)
    srv, _ = _serve('{"boxes": [[100, 200, 300, 400]]}')
    R = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "gemma-4-31b", "audit-codex-q1", kind="box")
    assert R.locate(b"\xff\xd8fakejpeg", "sofa")["boxes"] == [[0.2, 0.1, 0.4, 0.3]]
    Q = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "qwen3.8-27b", "audit-codex-q1", kind="box")
    assert Q.locate(b"\xff\xd8fakejpeg", "sofa")["boxes"] == [[0.1, 0.2, 0.3, 0.4]]
    srv.shutdown()


def test_the_box_order_can_be_set(monkeypatch):
    srv, _ = _serve('{"boxes": [[100, 200, 300, 400]]}')
    monkeypatch.setenv("SVH_AUDIT_BOX_ORDER", "xyxy")
    R = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "gemma-4-31b", "s", kind="box")
    assert R.locate(b"x", "sofa")["boxes"] == [[0.1, 0.2, 0.3, 0.4]]
    monkeypatch.setenv("SVH_AUDIT_BOX_ORDER", "yxyx")
    Q = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "qwen3.8-27b", "s", kind="box")
    assert Q.locate(b"x", "sofa")["boxes"] == [[0.2, 0.1, 0.4, 0.3]]
    srv.shutdown()


def test_a_gemma_tile_box_is_read_y_first(monkeypatch):
    monkeypatch.delenv("SVH_AUDIT_BOX_ORDER", raising=False)
    srv, _ = _serve('{"tile": "B", "box": [100, 200, 300, 400]}')
    R = Relocalizer(f"http://127.0.0.1:{srv.server_port}", "gemma-4-31b", "s", kind="box")
    assert R.pick_tile(b"\x89PNGfake", "sofa", 4) == {"tile": "B", "box": [0.2, 0.1, 0.4, 0.3]}
    srv.shutdown()
