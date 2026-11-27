"""For self-hosted models the gateway evicts the oldest images beyond vLLM's per-prompt image limit, which turn-based
eviction alone can exceed; below the cap nothing changes."""
import json

from fastapi.testclient import TestClient

from svh.gateway.app import count_anthropic_images, create_app

IMG = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ=="


class Upstream:
    local_models = {"gemma-4-31b"}

    def __init__(self):
        self.sent = []

    async def messages(self, ant):
        self.sent.append(ant)
        return 200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                     "usage": {"input_tokens": 10, "output_tokens": 2}}


def _history(turns, per_turn):
    h = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "question"}]}]
    for i in range(turns):
        h.append({"type": "function_call", "call_id": f"c{i}", "name": "get_frames", "arguments": "{}"})
        h.append({"type": "function_call_output", "call_id": f"c{i}",
                  "output": [{"type": "input_text", "text": f"[result r{i}]"}]
                  + [{"type": "input_image", "image_url": IMG} for _ in range(per_turn)]})
    return h


def _send(model, hist):
    app = create_app()
    app.state.client = up = Upstream()
    TestClient(app, client=("127.0.0.1", 50000)).post("/s/codex-q1/v1/responses", json={"model": model, "input": hist, "stream": False})
    return up.sent[-1]["messages"]


def test_a_local_prompt_never_carries_more_images_than_the_server_accepts():
    msgs = _send("gemma-4-31b", _history(5, 16))                  # 80 images, no turn old enough to evict
    assert count_anthropic_images(msgs) == 64
    last = msgs[-1]["content"][0]["content"]
    assert sum(1 for b in last if b.get("type") == "image") == 16  # the newest frames are the ones kept


def test_below_the_cap_nothing_is_evicted():
    msgs = _send("gemma-4-31b", _history(3, 16))
    assert count_anthropic_images(msgs) == 48 and "evicted" not in json.dumps(msgs)
