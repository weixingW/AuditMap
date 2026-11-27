"""Rollback in the gateway: once the audit asks for it, the turns after step A are cut, A's tool result becomes the
rollback text, and every later request gets the same cut."""
from svh.gateway.app import apply_rollback, plan_rollback


def _tr(i, text):
    return {"type": "tool_result", "tool_use_id": f"call{i}", "content": [{"type": "text", "text": text}]}


def _tu(i, name="point_to_3d"):
    return {"type": "tool_use", "id": f"call{i}", "name": name, "input": {}}


def _history():
    return [
        {"role": "user", "content": [{"type": "text", "text": "question"}]},
        {"role": "assistant", "content": [_tu(1)]},
        {"role": "user", "content": [_tr(1, "[audit] CANNOT LOCATE the chair ...\n[result r5]")]},   # step A
        {"role": "assistant", "content": [{"type": "text", "text": "I will use the sofa instead"}, _tu(2, "get_frame")]},
        {"role": "user", "content": [_tr(2, "[result r6] frame")]},
        {"role": "assistant", "content": [_tu(3)]},
        {"role": "user", "content": [_tr(3, "[result r7] {\"world\": [1, 2, 0.5]}")]},               # step B
    ]


def test_plan_finds_step_a_and_cuts_after_it():
    st = plan_rollback(_history(), "[result r5]", "ROLLED BACK: the chair is at [1, 2, 0.5]")
    assert st and st["k"] == 2 and st["n"] == 7
    msgs = apply_rollback(_history(), st)
    assert len(msgs) == 3 and msgs[-1]["role"] == "user"
    assert msgs[-1]["content"][0]["content"][0]["text"].startswith("ROLLED BACK")
    assert msgs[-1]["content"][0]["tool_use_id"] == "call1"          # still answers A's tool call


def test_later_requests_keep_the_cut_and_the_new_turns():
    h = _history()
    st = plan_rollback(h, "[result r5]", "ROLLED BACK")
    later = h + [{"role": "assistant", "content": [_tu(4)]}, {"role": "user", "content": [_tr(4, "[result r8] x")]}]
    msgs = apply_rollback(later, st)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert "I will use the sofa instead" not in str(msgs)
    assert msgs[3]["content"][0]["id"] == "call4"


def test_no_marker_means_no_rollback():
    assert plan_rollback(_history(), "[result r99]", "x") is None


def test_sibling_results_of_step_a_are_kept():
    h = _history()
    h[2]["content"].append(_tr(9, "[result r5b] other call of the same turn"))
    h[1]["content"].append(_tu(9, "zoom"))
    msgs = apply_rollback(h, plan_rollback(h, "[result r5]", "ROLLED BACK"))
    assert len(msgs[2]["content"]) == 2 and "other call" in str(msgs[2])


def test_history_shorter_than_the_cut_is_left_alone():
    h = _history()
    st = plan_rollback(h, "[result r5]", "ROLLED BACK")
    assert apply_rollback(h[:5], st) == h[:5]


def test_the_gateway_cuts_codex_history_once_the_audit_asks(tmp_path):
    import json
    from fastapi.testclient import TestClient
    from svh.gateway.app import create_app

    class Upstream:
        local_models = {"qwen3.8-27b"}

        def __init__(self):
            self.sent = []

        async def messages(self, ant):
            self.sent.append(ant)
            return 200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                         "usage": {"input_tokens": 10, "output_tokens": 2}}

    app = create_app()
    app.state.client = up = Upstream()
    c = TestClient(app, client=("127.0.0.1", 50000))
    (tmp_path / "map.json").write_text(json.dumps({"objects": [{"id": "door", "name": "door", "world": [1, 2, 0]}],
                                                   "anchors": []}))
    c.post("/sessions/codex-q1/cogmap", json={"json": str(tmp_path / "map.json")})

    def item_call(i, name="point_to_3d"):
        return {"type": "function_call", "call_id": f"c{i}", "name": name, "arguments": "{}"}

    def item_out(i, text):
        return {"type": "function_call_output", "call_id": f"c{i}", "output": text}

    hist = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "question"}]},
            item_call(1), item_out(1, "[audit] CANNOT LOCATE the chair\n[result r5]"),
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "use the sofa"}]},
            item_call(2, "get_frame"), item_out(2, "[result r6] frame"),
            item_call(3), item_out(3, "[result r7] {\"world\": [1, 2, 0.5]}")]
    body = lambda h: {"model": "qwen3.8-27b", "input": h, "stream": False}
    c.post("/s/codex-q1/v1/responses", json=body(hist[:3]))
    assert len(up.sent[-1]["messages"]) == 3                                   # no request yet: untouched
    (tmp_path / "rollback.json").write_text(json.dumps({"marker": "[result r5]",
                                                        "replacement": "[audit] ROLLED BACK to this step (r5)."}))
    c.post("/s/codex-q1/v1/responses", json=body(hist))
    msgs = up.sent[-1]["messages"]
    assert len(msgs) == 3 and "use the sofa" not in json.dumps(msgs)
    assert "ROLLED BACK" in json.dumps(msgs[-1]) and "door" in json.dumps(msgs[-1])   # the map rides along as text
    later = hist + [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
                    item_call(4), item_out(4, "[result r8] x")]
    c.post("/s/codex-q1/v1/responses", json=body(later))
    msgs = up.sent[-1]["messages"]
    assert "use the sofa" not in json.dumps(msgs) and "[result r8]" in json.dumps(msgs)
    applied = json.loads((tmp_path / "rollback_applied.json").read_text())
    assert applied["applied"] and applied["dropped_messages"] >= 2


def test_a_rollback_file_left_by_an_earlier_run_is_ignored(tmp_path):
    import json, os, time
    from fastapi.testclient import TestClient
    from svh.gateway.app import create_app

    class Upstream:
        local_models = {"qwen3.8-27b"}
        sent = []

        async def messages(self, ant):
            self.sent.append(ant)
            return 200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                         "usage": {"input_tokens": 1, "output_tokens": 1}}

    app = create_app()
    app.state.client = up = Upstream()
    c = TestClient(app, client=("127.0.0.1", 50000))
    (tmp_path / "map.json").write_text(json.dumps({"objects": [], "anchors": []}))
    old = tmp_path / "rollback.json"
    old.write_text(json.dumps({"marker": "[result r1]", "replacement": "ROLLED BACK"}))
    os.utime(old, (time.time() - 3600, time.time() - 3600))         # written by the previous run of this question
    c.post("/sessions/codex-q2/cogmap", json={"json": str(tmp_path / "map.json")})
    h = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
         {"type": "function_call", "call_id": "c1", "name": "point_to_3d", "arguments": "{}"},
         {"type": "function_call_output", "call_id": "c1", "output": "[result r1] x"},
         {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "next"}]},
         {"type": "function_call", "call_id": "c2", "name": "get_frame", "arguments": "{}"},
         {"type": "function_call_output", "call_id": "c2", "output": "[result r2] y"}]
    c.post("/s/codex-q2/v1/responses", json={"model": "qwen3.8-27b", "input": h, "stream": False})
    assert "ROLLED BACK" not in json.dumps(up.sent[-1]["messages"]) and len(up.sent[-1]["messages"]) == 5
    assert not (tmp_path / "rollback_applied.json").exists()
