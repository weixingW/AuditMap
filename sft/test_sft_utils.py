"""Synthetic unit tests for the SFT pipeline; the student's tokenizer and processor and vLLM's conversion are stubbed."""
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

import check_rows as C
import export_traces as X
import train_sft as S

START, END = "2000-01-01T09:00:00+00:00", "2000-01-01T09:10:00+00:00"
T0 = datetime(2000, 1, 1, 9, 0, tzinfo=timezone.utc).timestamp()
T1 = T0 + 600


def write_episode(d: Path, qid, score, qtype="object_rel_direction_hard", **kw):
    """A trajectory record with the fields the exporter reads (svh.trajectory.Trajectory.to_dict)."""
    d.mkdir(parents=True, exist_ok=True)
    ep = {"question_id": qid, "question_type": qtype, "score": score, "error": kw.get("error"),
          "tags": kw.get("tags", []), "final_answer": kw.get("answer", "A"), "started_at": START, "finished_at": END,
          "usage": {"session_id": f"codex-q{qid}", "exhausted_reason": kw.get("exhausted")}}
    (d / f"codex__cond__q{qid}.json").write_text(json.dumps(ep))
    return d


def dump_call(d: Path, session, t, content=None, stop="tool_use", status=200, request=None):
    """Append one record in the gateway's request-dump format (svh.gateway.app._dump_request)."""
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{session}.jsonl"
    n = sum(1 for _ in open(p)) if p.exists() else 0
    rec = {"session": session, "call": n, "t": t, "status": status, "request": request or {"messages": []},
           "response": {"content": [{"type": "text", "text": "x"}] if content is None else content,
                        "stop_reason": stop, "usage": {"input_tokens": 100 + n, "output_tokens": 7}}}
    with open(p, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def store_image(dump_dir: Path, sha: str, ext="jpeg") -> Path:
    p = dump_dir / "img" / sha[:2] / f"{sha}.{ext}"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\xff\xd8\xff")
    return p


THINK = [{"type": "thinking", "thinking": "the sofa is left of the door"}]
TOOL = [{"type": "tool_use", "id": "t1", "name": "get_frame", "input": {"timestamp": 3.0}}]


@pytest.mark.parametrize("kw,kept", [
    ({}, True),
    ({"error": "harness exited 1"}, False),
    ({"error": "None"}, True),                                 # a stringified null is not an error
    ({"tags": ["FORMAT_FAILURE"]}, False),
    ({"exhausted": "max_tool_calls"}, False),
    ({"answer": ""}, False),
    ({"answer": "  "}, False),
])
def test_selection_keeps_only_clean_correct_episodes(tmp_path, kw, kept):
    write_episode(tmp_path, "11", 1.0, **kw)
    assert ("11" in X.select_episodes(tmp_path)) == kept


def test_numeric_episodes_need_mra_at_least_min_num_and_choices_need_full_credit(tmp_path):
    write_episode(tmp_path, "1", 0.5, "object_size_estimation")
    write_episode(tmp_path, "2", 0.45, "object_counting")
    write_episode(tmp_path, "3", 1.0, "room_size_estimation")
    write_episode(tmp_path, "4", 0.0, "route_planning")
    write_episode(tmp_path, "5", 1.0, "obj_appearance_order")
    write_episode(tmp_path, "6", 0.9, "object_rel_distance")            # not numeric: partial credit is not enough
    write_episode(tmp_path, "7", None, "object_abs_distance")           # unscored counts as 0
    assert set(X.select_episodes(tmp_path)) == {"1", "3", "5"}
    assert set(X.select_episodes(tmp_path, min_num=0.4)) == {"1", "2", "3", "5"}


def test_selection_ignores_unreadable_and_unrelated_files(tmp_path):
    write_episode(tmp_path, "1", 1.0)
    (tmp_path / "codex__cond__q2.json").write_text("{truncated")
    (tmp_path / "summary.json").write_text(json.dumps({"question_id": "3", "score": 1.0}))
    assert set(X.select_episodes(tmp_path)) == {"1"}


def test_numeric_types_match_the_benchmark_scorer():
    score = pytest.importorskip("svh.bench.score")
    assert X.NUMERIC == set(score.NUMERICAL_TASKS)


def test_only_calls_inside_the_scored_attempt_count(tmp_path):
    # a re-run question appends a second attempt to the same session file
    d = tmp_path / "reqdump_a"
    for t in [T0 - 3600, T0 - 3500, T0 - 4, T0 + 10, T1 + 4, T1 + 6]:
        dump_call(d, "codex-q11", t)
    calls = X.episode_calls([d], "codex-q11", START, END)
    assert [c["t"] for c in calls] == [T0 - 4, T0 + 10, T1 + 4]          # 5 s of slack on both sides


@pytest.mark.parametrize("kw,kept", [
    ({}, True),
    ({"status": 500}, False),
    ({"stop": "max_tokens"}, False),
    ({"content": []}, False),
    ({"content": THINK}, False),
    ({"content": THINK + [{"type": "text", "text": " \n"}]}, False),
    ({"content": THINK + TOOL}, True),
    ({"content": THINK + [{"type": "text", "text": "FINAL ANSWER: A"}], "stop": "end_turn"}, True),
])
def test_failed_truncated_or_empty_calls_are_not_samples(tmp_path, kw, kept):
    d = tmp_path / "reqdump_a"
    dump_call(d, "codex-q11", T0 + 1, **kw)
    assert len(X.episode_calls([d], "codex-q11", START, END)) == int(kept)


def test_calls_merge_across_dump_dirs_in_time_order_and_keep_their_own_image_root(tmp_path):
    a, b = tmp_path / "reqdump_a", tmp_path / "reqdump_b"
    dump_call(a, "codex-q11", T0 + 30)
    dump_call(b, "codex-q11", T0 + 10)
    dump_call(a, "codex-q11", T0 - 3600)                         # outside the attempt's window
    with open(a / "codex-q11.jsonl", "a") as fh:
        fh.write("{half a line\n")                               # a torn write is skipped, not fatal
    calls = X.episode_calls([a, b], "codex-q11", START, END)
    assert [c["t"] for c in calls] == [T0 + 10, T0 + 30]
    assert [X.img_root_of(c) for c in calls] == [b / "img", a / "img"]
    assert X.episode_calls([a, b], "codex-q99", START, END) == []


def test_all_calls_are_kept_by_default_and_a_cap_draws_a_seeded_ordered_sample():
    calls = [{"t": float(i), "call": i} for i in range(20)]
    assert X.cap_calls(calls, 0, "1") == calls
    assert X.cap_calls(calls[:5], 8, "1") == calls[:5]
    a, b = X.cap_calls(calls, 8, "1104363"), X.cap_calls(calls, 8, "1104363")
    assert a == b and len(a) == 8 and [c["t"] for c in a] == sorted(c["t"] for c in a)
    assert X.cap_calls(calls, 8, "1008270") != a


def test_val_split_is_a_stable_hash_of_the_question_id():
    ids = [str(1_000_000 + i) for i in range(5000)]
    val = [q for q in ids if X.in_val_split(q, 0.03)]
    assert 0.02 < len(val) / len(ids) < 0.04
    assert val == [q for q in ids if X.in_val_split(q, 0.03)]
    assert X.in_val_split("7", 0.03) == ((zlib.crc32(b"7") % 1000) < 30)
    assert not any(X.in_val_split(q, 0.0) for q in ids) and all(X.in_val_split(q, 1.0) for q in ids)


OPENAI_CTX = [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": [{"type": "text", "text": "Q?"},
                                 {"type": "image_url", "image_url": {"url": "sha256:aa11.jpeg"}}]},
    {"role": "assistant", "content": "looking", "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "get_frame", "arguments": "{\"timestamp\": 3.0}"}}]},
    {"role": "tool", "tool_call_id": "t1", "content": "[frame 3.0s]"},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "sha256:bb22.png"}}]},
]
TOOLS = [{"type": "function", "function": {"name": "get_frame", "description": "d", "parameters": {"type": "object"}}}]
RESPONSE = [{"type": "thinking", "thinking": "the sofa is left"}, {"type": "text", "text": "Done."},
            {"type": "tool_use", "id": "t2", "name": "submit_answer", "input": {"answer": "A"}}]


def test_a_call_becomes_one_row_with_its_reply_as_the_last_turn(tmp_path):
    row = X.row_from_call(OPENAI_CTX, TOOLS, RESPONSE, img_root=tmp_path / "img")
    m = row["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert m[1]["content"] == "<image>\nQ?" and m[4]["content"] == "<image>"
    assert m[3]["tool_call_id"] == "t1" and m[2]["tool_calls"][0]["function"]["arguments"] == "{\"timestamp\": 3.0}"
    assert row["images"] == [str(tmp_path / "img/aa/aa11.jpeg"), str(tmp_path / "img/bb/bb22.png")]
    last = m[-1]
    assert last["content"] == "<think>\nthe sofa is left\n</think>\n\nDone."
    assert last["tool_calls"] == [{"id": "t2", "type": "function",
                                   "function": {"name": "submit_answer", "arguments": json.dumps({"answer": "A"})}}]
    assert json.loads(row["tools"]) == TOOLS                         # a JSON string, not a nested object
    assert "think" not in json.dumps(m[:-1])                         # history carries no thinking


def test_a_reply_without_thinking_has_no_empty_think_block(tmp_path):
    row = X.row_from_call(OPENAI_CTX, TOOLS, RESPONSE[1:], img_root=tmp_path / "img")
    assert row["messages"][-1]["content"] == "Done."


def test_text_parts_join_with_newlines_after_all_images(tmp_path):
    ctx = [{"role": "user", "content": [{"type": "text", "text": "AAA"}, {"type": "text", "text": "BBB"},
                                        {"type": "image_url", "image_url": {"url": "sha256:aa.jpeg"}},
                                        {"type": "text", "text": ""}, {"type": "text", "text": "CCC"},
                                        {"type": "image_url", "image_url": {"url": "sha256:bb.jpeg"}}]},
           {"role": "user", "content": None}]
    row = X.row_from_call(ctx, TOOLS, RESPONSE[1:2], img_root=tmp_path / "img")
    assert row["messages"][0]["content"] == "<image>\n<image>\nAAA\nBBB\nCCC"
    assert row["messages"][1]["content"] == ""
    assert [p.split("/")[-1] for p in row["images"]] == ["aa.jpeg", "bb.jpeg"]


def test_a_literal_image_tag_in_message_text_is_refused(tmp_path):
    ctx = [{"role": "tool", "tool_call_id": "t", "content": "see <image> here"}]
    with pytest.raises(ValueError):
        X.row_from_call(ctx, TOOLS, RESPONSE[1:2], img_root=tmp_path / "img")


def test_sha_refs_become_url_sources_for_the_converter():
    req = {"messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t", "content": [
            {"type": "image", "source": {"type": "sha256", "media_type": "image/png", "sha256": "ab"}},
            {"type": "image", "source": {"type": "sha256", "sha256": "cd"}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "xx"}}]}]}]}
    out = X.refs_as_urls(req)["messages"][0]["content"][0]["content"]
    assert [b["source"] for b in out] == [{"type": "url", "url": "sha256:ab.png"},
                                          {"type": "url", "url": "sha256:cd.jpeg"},
                                          {"type": "base64", "media_type": "image/jpeg", "data": "xx"}]


def test_rows_whose_images_are_missing_are_detected(tmp_path):
    row = X.row_from_call(OPENAI_CTX, TOOLS, RESPONSE, img_root=tmp_path / "img")
    assert X.missing_images(row) == row["images"]
    for p in row["images"]:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_bytes(b"x")
    assert X.missing_images(row) == []


def fake_converter(request):
    """Stand-in for vLLM's Anthropic -> OpenAI conversion, for the request shapes used in these tests."""
    request = X.refs_as_urls(request)
    msgs = [{"role": "system", "content": request["system"]}] if request.get("system") else []
    for m in request["messages"]:
        parts = []
        for b in m["content"]:
            if b["type"] == "text":
                parts.append({"type": "text", "text": b["text"]})
            elif b["type"] == "image":
                parts.append({"type": "image_url", "image_url": {"url": b["source"]["url"]}})
        msgs.append({"role": m["role"], "content": parts})
    tools = [{"type": "function", "function": {"name": t["name"], "parameters": t["input_schema"]}}
             for t in request.get("tools") or []]
    return msgs, tools


def request_with_image(sha):
    return {"system": "You are an agent.", "tools": [{"name": "get_frame", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Where is the sofa?"},
                {"type": "image", "source": {"type": "sha256", "media_type": "image/jpeg", "sha256": sha}}]}]}


def synthetic_run(root: Path) -> Path:
    eps = root / "shard0" / "r0"
    a, b = root / "reqdump_a", root / "reqdump_b"
    write_episode(eps, "101", 1.0)                                      # kept: 3 usable calls in two dump dirs
    write_episode(eps, "102", 0.0)                                      # wrong answer
    write_episode(eps, "103", 0.6, "object_abs_distance")               # kept: numeric, MRA >= 0.5
    write_episode(eps, "104", 1.0, tags=["FORMAT_FAILURE"])
    write_episode(eps, "105", 1.0)                                      # kept, but the gateway dumped nothing
    for d, sha in [(a, "aa" * 32), (b, "bb" * 32)]:
        store_image(d, sha)
    dump_call(a, "codex-q101", T0 - 3600, THINK + TOOL, request=request_with_image("aa" * 32))   # earlier attempt
    dump_call(a, "codex-q101", T0 + 10, THINK + TOOL, request=request_with_image("aa" * 32))
    dump_call(a, "codex-q101", T0 + 20, THINK + TOOL, stop="max_tokens", request=request_with_image("aa" * 32))
    dump_call(b, "codex-q101", T0 + 30, THINK + TOOL, request=request_with_image("bb" * 32))
    dump_call(b, "codex-q101", T0 + 40, THINK + [{"type": "text", "text": "FINAL ANSWER: A"}], stop="end_turn",
              request=request_with_image("bb" * 32))
    dump_call(a, "codex-q103", T0 + 10, THINK + TOOL, request=request_with_image("aa" * 32))
    dump_call(a, "codex-q103", T0 + 20, THINK + TOOL, request=request_with_image("cc" * 32))     # image never stored
    dump_call(a, "codex-q104", T0 + 10, THINK + TOOL, request=request_with_image("aa" * 32))
    return root


def read_rows(p: Path):
    return [json.loads(line) for line in open(p)]


def test_export_writes_one_row_per_usable_call_of_each_selected_episode(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "vllm_converter", fake_converter)
    run = synthetic_run(tmp_path / "run")
    out = tmp_path / "data"
    assert X.main(["--run-dir", str(run), "--out", str(out), "--val-frac", "0"]) == 0
    rows = read_rows(out / "train.jsonl")
    assert read_rows(out / "val.jsonl") == []
    # `call` indexes the record's own dump file; images come from that call's dump dir
    assert [(r["qid"], r["call"], Path(r["images"][0]).parent.parent.parent.name) for r in rows] == \
        [("101", 1, "reqdump_a"), ("101", 0, "reqdump_b"), ("101", 1, "reqdump_b"), ("103", 0, "reqdump_a")]
    assert {r["qtype"] for r in rows if r["qid"] == "103"} == {"object_abs_distance"}
    assert rows[0]["input_tokens"] == 101
    assert rows[0]["messages"][1]["content"] == "<image>\nWhere is the sofa?"
    assert all(Path(p).exists() for r in rows for p in r["images"])
    assert rows[0]["messages"][-1]["content"].startswith("<think>\nthe sofa")
    man = json.loads((out / "manifest.json").read_text())
    assert (man["selected"], man["episodes"], man["episodes_without_dump"]) == (3, 2, 1)
    assert (man["calls_available"], man["rows"], man["rows_missing_image"]) == (5, 4, 1)
    assert man["max_calls"] == 0 and man["dump_dirs"] == [str(run / "reqdump_a"), str(run / "reqdump_b")]


def test_explicit_episode_and_dump_dirs_give_the_same_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "vllm_converter", fake_converter)
    run = synthetic_run(tmp_path / "run")
    X.main(["--run-dir", str(run), "--out", str(tmp_path / "d1"), "--val-frac", "0"])
    X.main(["--episodes", str(run / "shard0" / "r0"), "--dumps", str(run / "reqdump_a"), str(run / "reqdump_b"),
            "--out", str(tmp_path / "d2"), "--val-frac", "0"])
    assert (tmp_path / "d1" / "train.jsonl").read_text() == (tmp_path / "d2" / "train.jsonl").read_text()
    with pytest.raises(SystemExit):
        X.main(["--episodes", str(run / "shard0" / "r0"), "--out", str(tmp_path / "d3")])


def test_whole_episodes_go_to_one_split(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "vllm_converter", fake_converter)
    run = synthetic_run(tmp_path / "run")
    X.main(["--run-dir", str(run), "--out", str(tmp_path / "all_val"), "--val-frac", "1"])
    assert read_rows(tmp_path / "all_val" / "train.jsonl") == []
    assert len(read_rows(tmp_path / "all_val" / "val.jsonl")) == 4
    # a cap keeps a seeded draw per episode: 101 its first call, 103 the one whose image is lost
    X.main(["--run-dir", str(run), "--out", str(tmp_path / "cap1"), "--val-frac", "0", "--max-calls", "1"])
    assert [(r["qid"], r["call"]) for r in read_rows(tmp_path / "cap1" / "train.jsonl")] == [("101", 1)]
    assert json.loads((tmp_path / "cap1" / "manifest.json").read_text())["rows_missing_image"] == 1


def test_trainer_messages_restore_the_template_inputs(tmp_path):
    row = X.row_from_call(OPENAI_CTX, TOOLS, RESPONSE, img_root=tmp_path / "img")
    ctx, tgt, tools = S.hf_messages(row)
    assert ctx[1]["content"] == S.VISION + "\nQ?"                    # the student's own placeholder
    assert ctx[2]["tool_calls"][0]["function"]["arguments"] == {"timestamp": 3.0}    # templates iterate a dict
    assert tgt == {"role": "assistant", "content": "Done.", "reasoning_content": "the sofa is left",
                   "tool_calls": [{"id": "t2", "type": "function",
                                   "function": {"name": "submit_answer", "arguments": {"answer": "A"}}}]}
    assert tools == TOOLS
    _, tgt, _ = S.hf_messages(X.row_from_call(OPENAI_CTX, TOOLS, RESPONSE[:1] + RESPONSE[2:], tmp_path))
    assert (tgt["reasoning_content"], tgt["content"]) == ("the sofa is left", "")
    _, tgt, _ = S.hf_messages(X.row_from_call(OPENAI_CTX, TOOLS, RESPONSE[1:], tmp_path))
    assert (tgt["reasoning_content"], tgt["content"]) == ("", "Done.")


def test_the_target_is_the_reply_up_to_and_including_im_end():
    prompt = "<|im_start|>assistant\n<think>\n"
    assert S.target_text(prompt, prompt + "abc\n</think>\n\nx<|im_end|>\n") == "abc\n</think>\n\nx<|im_end|>"
    assert S.target_text(prompt, prompt + "a<|im_end|>b<|im_end|>\n") == "a<|im_end|>b<|im_end|>"
    assert S.target_text("P", "Q") is None                           # the prompt must be a prefix
    assert S.target_text(prompt, prompt + "never closed") is None


def test_tool_call_tokens_are_marked_by_where_they_start():
    t = "plan it\n</think>\n\nok<tool_call>\n<function=zoom>\n</function>\n</tool_call><|im_end|>"
    a, b = t.index("<tool_call>"), t.index("</tool_call>") + len("</tool_call>")
    offsets = [(0, 4), (4, a + 2), (a + 2, a + 11), (a + 11, b - 12), (b - 12, b), (b, len(t))]
    # a token that starts before the span is not marked even if it reaches into it; one starting at its end is not
    assert S.tool_mask(t, offsets) == [0, 0, 1, 1, 1, 0]


def test_every_tool_call_span_is_marked():
    t = "x<tool_call>\na\n</tool_call>\n<tool_call>\nb\n</tool_call><|im_end|>"
    m = S.tool_mask(t, [(i, i + 1) for i in range(len(t))])
    spans = [(t.index("<tool_call>"), t.index("</tool_call>") + 12),
             (t.rindex("<tool_call>"), t.rindex("</tool_call>") + 12)]
    assert m == [int(any(x <= i < y for x, y in spans)) for i in range(len(t))]
    assert sum(m) == 2 * len("<tool_call>\na\n</tool_call>") and m[0] == 0
    assert S.tool_mask("no calls here", [(0, 2), (2, 5)]) == [0, 0]


def test_weighted_loss_is_a_per_reply_weighted_mean():
    torch = pytest.importorskip("torch")
    nll = torch.tensor([1.0, 2.0, 3.0, 4.0])
    m = torch.tensor([0, 1, 1, 0])
    assert torch.isclose(S.weighted_mean(nll, m, 1.0), nll.mean())
    assert torch.isclose(S.weighted_mean(nll, m, 3.0), torch.tensor((1 + 3 * 2 + 3 * 3 + 4) / (1 + 3 + 3 + 1)))
    assert torch.isclose(S.weighted_mean(nll, torch.zeros(4, dtype=torch.long), 3.0), nll.mean())
    assert torch.isclose(S.weighted_mean(nll, torch.ones(4, dtype=torch.long), 3.0), nll.mean())
    x = nll.clone().requires_grad_(True)
    S.weighted_mean(x, m, 3.0).backward()
    assert torch.allclose(x.grad, torch.tensor([1.0, 3.0, 3.0, 1.0]) / 8)


def test_reply_nll_scores_exactly_the_reply_tokens_from_the_kept_logits():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    g = torch.Generator().manual_seed(0)
    vocab, length, n = 11, 9, 4
    logits = torch.randn(1, length, vocab, generator=g)
    ids = torch.randint(0, vocab, (1, length), generator=g)
    causal = F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction="none")     # full-sequence next-token NLL
    kept = logits[:, -(n + 1):]                                                 # what logits_to_keep = n + 1 returns
    assert torch.allclose(S.reply_nll(kept, ids, n), causal[-n:])
    assert torch.allclose(S.reply_nll(kept.to(torch.bfloat16), ids, n),
                          F.cross_entropy(kept.to(torch.bfloat16).float()[0, :-1], ids[0, -n:], reduction="none"))


class CharTok:
    """Character-level stand-in for the student's tokenizer, with a ChatML template shaped like Qwen's."""
    gen = "<|im_start|>assistant\n<think>\n"

    @staticmethod
    def _calls(m):
        return "".join("<tool_call>\n" + json.dumps({"name": c["function"]["name"],
                                                     "arguments": c["function"]["arguments"]}) + "\n</tool_call>"
                       for c in m.get("tool_calls") or [])

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        s = "<|im_start|>system\n" + json.dumps(tools) + "<|im_end|>\n" if tools else ""
        for m in messages:
            if m["role"] == "tool":
                s += "<|im_start|>user\n<tool_response>\n" + m["content"] + "\n</tool_response><|im_end|>\n"
            elif m["role"] == "assistant" and "reasoning_content" in m:
                s += ("<|im_start|>assistant\n<think>\n" + m["reasoning_content"] + "\n</think>\n\n" + m["content"]
                      + self._calls(m) + "<|im_end|>\n")
            else:
                s += "<|im_start|>" + m["role"] + "\n" + m["content"] + self._calls(m) + "<|im_end|>\n"
        return s + (self.gen if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids)


class CharProc:
    """Stand-in for the student's processor: character tokens, each image placeholder expanded to `pads` tokens."""

    def __init__(self, tok=None, pads=50):
        self.tokenizer = tok or CharTok()
        self.pads = pads
        self.images = None

    def _text(self, s):
        return s.replace("<|image_pad|>", "\x00" * self.pads)

    def __call__(self, text, images=None, return_tensors="pt"):
        import torch
        (s,) = text
        assert s.count("<|image_pad|>") == len(images or []), "one image per placeholder, in order"
        self.images = images
        ids = [ord(c) for c in self._text(s)]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}


MERGED = "\ue000"                                            # a private-use code point as the merged token


class MergingTok(CharTok):
    def decode(self, ids):
        return "".join("\n@" if chr(int(i)) == MERGED else chr(int(i)) for i in ids)


class MergingProc(CharProc):
    """Merges the prompt's final newline and a reply starting with "@" into one token."""

    def _text(self, s):
        return super()._text(s).replace("\n@", MERGED)


class SkewedTok(CharTok):
    gen = "<|im_start|>assistant\n<think>\n\n"                      # not a prefix of the rendered reply


def make_row(tmp_path: Path, think="look left", text="", tool=True, sizes=((8, 8), (16, 8))):
    """An exported row whose images exist on disk, distinguishable by size."""
    from PIL import Image
    img_root = tmp_path / "img"
    ctx = [{"role": "system", "content": "You are an agent."}]
    for i, size in enumerate(sizes):
        sha = f"{i:02d}" * 32
        p = img_root / sha[:2] / f"{sha}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", size, color=100 + i).save(p)
        ctx.append({"role": "user", "content": [{"type": "text", "text": f"frame {i}"},
                                                {"type": "image_url", "image_url": {"url": f"sha256:{sha}.png"}}]})
    resp = ([{"type": "thinking", "thinking": think}] if think else []) + \
           ([{"type": "text", "text": text}] if text else []) + (TOOL if tool else [])
    return X.row_from_call(ctx, TOOLS, resp, img_root)


def rendered(row, tok=None):
    tok = tok or CharTok()
    ctx, tgt, tools = S.hf_messages(row)
    prompt = tok.apply_chat_template(ctx, tools=tools, tokenize=False, add_generation_prompt=True)
    return prompt, S.target_text(prompt, tok.apply_chat_template(ctx + [tgt], tools=tools, tokenize=False))


def test_an_encoded_row_supervises_exactly_its_reply(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    row, proc = make_row(tmp_path), CharProc()
    enc, why = S.encode_row(row, proc, 10 ** 6, 10 ** 6)
    prompt, t = rendered(row)
    assert why == "ok" and t.startswith("look left\n</think>\n\n<tool_call>") and t.endswith("<|im_end|>")
    assert enc["n_target"] == len(t) and enc["tool_mask"].shape[0] == len(t)
    assert proc.tokenizer.decode(enc["input_ids"][0][-enc["n_target"]:]) == t
    assert enc["input_ids"].shape[1] == len(prompt + t) + 2 * (proc.pads - len("<|image_pad|>"))
    assert [(im.size, im.mode) for im in proc.images] == [((8, 8), "RGB"), ((16, 8), "RGB")]
    span = t[t.index("<tool_call>"): t.index("</tool_call>") + len("</tool_call>")]
    ones = enc["tool_mask"].nonzero().flatten().tolist()
    assert len(ones) == len(span) and ones == list(range(t.index("<tool_call>"), t.index("<tool_call>") + len(span)))


def test_rows_over_the_length_limits_are_dropped_not_truncated(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    row, proc = make_row(tmp_path), CharProc()
    enc, _ = S.encode_row(row, proc, 10 ** 6, 10 ** 6)
    total, n = enc["input_ids"].shape[1], enc["n_target"]
    assert S.encode_row(row, proc, total, n)[1] == "ok"                             # limits are inclusive
    assert S.encode_row(row, proc, total - 1, 10 ** 6) == (None, "too_long")
    assert S.encode_row(row, proc, 10 ** 6, n - 1) == (None, "target_too_long")
    assert S.encode_row(row, proc, total - 1, n - 1) == (None, "too_long")          # total length is checked first
    big = make_row(tmp_path / "big", think="t" * 12_300)
    assert S.encode_row(big, CharProc(), 49152, 12288) == (None, "target_too_long")
    wide = make_row(tmp_path / "wide", sizes=((8, 8),))
    assert S.encode_row(wide, CharProc(pads=49_500), 49152, 12288) == (None, "too_long")


def test_rows_that_cannot_be_supervised_cleanly_are_rejected(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    assert S.encode_row(make_row(tmp_path / "a", think=""), CharProc(), 10 ** 6, 10 ** 6) == (None, "no_thinking")
    assert S.encode_row(make_row(tmp_path / "b", think=" \n "), CharProc(), 10 ** 6, 10 ** 6) == (None, "no_thinking")
    assert S.encode_row(make_row(tmp_path / "c"), CharProc(SkewedTok()), 10 ** 6, 10 ** 6) == \
        (None, "prompt_not_prefix")
    merged = make_row(tmp_path / "d", think="@ the reply starts with a mergeable character")
    assert S.encode_row(merged, CharProc(MergingTok()), 10 ** 6, 10 ** 6)[1] == "ok"
    assert S.encode_row(merged, MergingProc(MergingTok()), 10 ** 6, 10 ** 6) == (None, "boundary_merge")


class InlinePool:
    """multiprocessing.Pool stand-in that runs the initializer and the map in this process."""

    def __init__(self, n, initializer=None, initargs=()):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, fn, items, chunksize=1):
        return map(fn, items)


def test_check_rows_keeps_clean_rows_in_order_and_counts_every_rejection(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("PIL")

    def init(model, max_len, max_target):
        monkeypatch.setattr(C, "_proc", CharProc())
        monkeypatch.setattr(C, "_args", (max_len, max_target))

    monkeypatch.setattr(C, "Pool", InlinePool)
    monkeypatch.setattr(C, "_init", init)
    data = tmp_path / "data"
    data.mkdir()
    ok1, ok2 = make_row(tmp_path / "r1"), make_row(tmp_path / "r2", text="I will look closer.")
    no_think = make_row(tmp_path / "r3", think="")
    long_reply = make_row(tmp_path / "r4", think="t" * 500)
    lost = make_row(tmp_path / "r5")
    lost["images"][0] = str(tmp_path / "missing.png")
    lines = [json.dumps(r) + "\n" for r in [ok1, no_think, long_reply, lost, ok2]] + ["{torn line\n"]
    (data / "train.jsonl").write_text("".join(lines))
    C.main(["--data", str(data), "--model", "unused", "--max-target", "400"])
    assert (data / "train_ok.jsonl").read_text() == lines[0] + lines[4]
    rep = json.loads((data / "check_rows.json").read_text())
    assert {k: rep[k] for k in ["rows", "ok", "no_thinking", "target_too_long", "errors"]} == \
        {"rows": 6, "ok": 2, "no_thinking": 1, "target_too_long": 1, "errors": 2}
    assert rep["error:FileNotFoundError"] == 1 and rep["error:JSONDecodeError"] == 1
    enc1, _ = S.encode_row(ok1, CharProc(), 49152, 400)
    enc2, _ = S.encode_row(ok2, CharProc(), 49152, 400)
    assert rep["tokens_total"] == enc1["input_ids"].shape[1] + enc2["input_ids"].shape[1]
    assert rep["target_max"] == max(enc1["n_target"], enc2["n_target"])


def test_cli_defaults_are_the_released_settings():
    e = X.build_parser().parse_args(["--run-dir", "R", "--out", "O"])
    assert (e.min_num, e.val_frac, e.max_calls) == (0.5, 0.03, 0)
    c = C.build_parser().parse_args(["--data", "D", "--model", "M"])
    t = S.build_parser().parse_args(["--data", "D", "--model", "M", "--out", "O"])
    assert (c.max_len, c.max_target) == (t.max_len, t.max_target) == (49152, 12288)
    assert (t.lr, t.epochs, t.grad_accum, t.warmup, t.tool_weight) == (1e-5, 1.0, 8, 0.03, 3.0)
    assert (t.attn, t.max_steps, t.save_steps, t.seed) == ("sdpa", -1, 50, 20261026)
    ds = json.loads(Path(t.deepspeed).read_text())
    assert Path(t.deepspeed).name == "zero2.json" and ds["zero_optimization"]["stage"] == 2
    assert ds["gradient_clipping"] == 1.0 and ds["train_micro_batch_size_per_gpu"] == "auto"
