"""SVH_REQUEST_DUMP_DIR records each model call's final payload and raw reply, with images stored once by content hash.
Unset, nothing is written."""
import base64
import json

from fastapi.testclient import TestClient

from svh.gateway.app import create_app, load_request_dump

JPEG = base64.b64decode("/9j/4AAQSkZJRgABAQ==")
IMG = "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
REPLY = [{"type": "thinking", "thinking": "the frame shows a sofa"}, {"type": "text", "text": "looking"},
         {"type": "tool_use", "id": "t1", "name": "get_frame", "input": {"timestamp": 3.0}}]


class Upstream:
    local_models = {"qwen3.8-27b"}

    def __init__(self):
        self.sent = []

    async def messages(self, ant):
        self.sent.append(json.loads(json.dumps(ant)))
        return 200, {"content": REPLY, "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 2}}


def _hist(n_calls):
    h = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "question"},
                                                          {"type": "input_image", "image_url": IMG}]}]
    for i in range(n_calls):
        h.append({"type": "function_call", "call_id": f"c{i}", "name": "get_frame", "arguments": "{}"})
        h.append({"type": "function_call_output", "call_id": f"c{i}",
                  "output": [{"type": "input_text", "text": f"[result r{i}]"}, {"type": "input_image", "image_url": IMG}]})
    return h


def _run(calls, monkeypatch, dump_dir=None):
    if dump_dir is None:
        monkeypatch.delenv("SVH_REQUEST_DUMP_DIR", raising=False)
    else:
        monkeypatch.setenv("SVH_REQUEST_DUMP_DIR", str(dump_dir))
    app = create_app()
    app.state.client = up = Upstream()
    c = TestClient(app, client=("127.0.0.1", 50000))
    for n in calls:
        r = c.post("/s/codex-q7/v1/responses", json={"model": "qwen3.8-27b", "input": _hist(n), "stream": False})
        assert r.status_code == 200
    return up


def test_each_call_is_recorded_as_the_model_received_it(monkeypatch, tmp_path):
    up = _run([0, 1], monkeypatch, tmp_path)
    recs = load_request_dump(tmp_path, "codex-q7")
    assert [r["call"] for r in recs] == [0, 1]
    for rec, sent in zip(recs, up.sent):
        assert rec["request"] == sent                     # images re-inlined from the store: byte-identical payload
        assert rec["response"]["content"] == REPLY        # the thinking block survives
        assert rec["response"]["stop_reason"] == "tool_use" and rec["status"] == 200


def test_images_are_stored_once_by_hash_not_inline(monkeypatch, tmp_path):
    _run([0, 1], monkeypatch, tmp_path)
    raw = "".join(p.read_text() for p in tmp_path.glob("*.jsonl"))
    assert base64.b64encode(JPEG).decode() not in raw and "sha256" in raw
    imgs = list((tmp_path / "img").rglob("*.*"))
    assert len(imgs) == 1 and imgs[0].read_bytes() == JPEG


def test_unset_writes_nothing_and_changes_nothing(monkeypatch, tmp_path):
    plain = _run([1], monkeypatch).sent
    monkeypatch.chdir(tmp_path)
    assert _run([1], monkeypatch).sent == plain and not list(tmp_path.iterdir())
    assert _run([1], monkeypatch, tmp_path / "d").sent == plain


def test_an_unwritable_dump_never_breaks_the_call(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    up = _run([0], monkeypatch, blocker / "sub")         # a directory under a regular file cannot be created
    assert len(up.sent) == 1
