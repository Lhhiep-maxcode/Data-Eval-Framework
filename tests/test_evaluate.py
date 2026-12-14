import json as jsonlib
import math
import threading
from types import SimpleNamespace

import evaluate
import pytest
import requests


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens
        return [0] + text.split()


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def fake_post(self, url, json, headers, timeout):
    assert timeout == 120
    if url.endswith("/completions") and not url.endswith("/chat/completions"):
        assert json["echo"] is True and json["logprobs"] == 0
        assert json["max_tokens"] == 0
        return FakeResponse({"choices": [{"logprobs": {
            "token_logprobs": [None, -math.log(2), -math.log(4)]
        }}]})
    assert url.endswith("/chat/completions")
    assert json["response_format"] == {"type": "json_object"}
    answer = json["messages"][1]["content"].split("Answer:\n", 1)[1]
    return FakeResponse({"choices": [{"message": {"content": jsonlib.dumps({
        "aligned": answer.strip() == "Paris.", "reason": "mock verdict"
    })}}]})


def test_end_to_end_with_limit_and_pngs(tmp_path, monkeypatch):
    input_file = tmp_path / "data.jsonl"
    input_file.write_text("\n".join([
        jsonlib.dumps({"question": "Capital of France?", "answer": "Paris."}),
        jsonlib.dumps({"question": "Capital of France?", "answer": "Paris."}),
        jsonlib.dumps({"question": "Capital of France?", "answer": "Rome."}),
        jsonlib.dumps({"text": "This row is past the sample limit"}),
    ]) + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluate.AutoTokenizer, "from_pretrained", lambda name: FakeTokenizer())
    monkeypatch.setattr(evaluate.requests.Session, "post", fake_post)
    output = tmp_path / "out"
    exit_code = evaluate.main([
        str(input_file), "--output-dir", str(output), "--limit", "3",
        "--workers", "3",
        "--base-url", "http://ppl/v1", "--model", "ppl-model",
        "--judge-base-url", "http://judge/v1", "--judge-model", "judge-model",
    ])
    assert exit_code == 0
    results = [jsonlib.loads(line) for line in (output / "per_sample.jsonl").read_text().splitlines()]
    summary = jsonlib.loads((output / "summary.json").read_text())
    assert len(results) == summary["sample_count"] == 3
    assert [result["line_number"] for result in results] == [1, 2, 3]
    assert results[0]["perplexity"] == pytest.approx(math.sqrt(8))
    assert results[0]["perplexity_scored_tokens"] == 2
    assert results[1]["duplicate_type"] == "exact"
    assert results[1]["duplicate_of"] == 1
    assert summary["alignment"]["aligned"] == 2
    assert summary["alignment"]["misaligned"] == 1
    assert all(result["context_tokens"] > 0 for result in results)
    for name in ("perplexity", "alignment", "diversity", "context_length", "thinking"):
        assert (output / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_near_duplicates_and_text_only(tmp_path):
    input_file = tmp_path / "data.jsonl"
    input_file.write_text("\n".join([
        jsonlib.dumps({"text": "The quick brown fox jumps over the lazy dog."}),
        jsonlib.dumps({"text": "The quick brown fox jumps over a lazy dog."}),
    ]), encoding="utf-8")
    rows = evaluate.read_jsonl(input_file, None)
    evaluate.mark_duplicates(rows, 0.8)
    assert rows[1]["duplicate_type"] == "near"
    assert rows[1]["duplicate_of"] == 1
    assert all(row["question"] is None for row in rows)
    evaluate.mark_duplicates(rows, 1)
    assert rows[1]["duplicate_type"] == "unique"


def test_openai_messages_with_tools(tmp_path, monkeypatch):
    messages = [
        {"role": "system", "content": "Answer questions."},
        {"role": "user", "content": [{"type": "text", "text": "Capital of France?"}]},
        {"role": "assistant", "content": None, "reasoning_content": "Need a lookup",
         "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "France: capital Paris"},
        {"role": "assistant", "content": "Paris."},
    ]
    first = {"messages": messages, "tools": [
        {"type": "function", "function": {"name": "lookup", "description": "first schema"}}
    ]}
    second = {"messages": messages, "tools": [
        {"type": "function", "function": {"name": "lookup", "description": "changed schema"}}
    ]}
    tool_only = {"messages": messages[:3], "tools": first["tools"]}
    input_file = tmp_path / "chat.jsonl"
    input_file.write_text("\n".join(map(jsonlib.dumps, (first, second, tool_only))), encoding="utf-8")
    rows = evaluate.read_jsonl(input_file, None)

    assert rows[0]["question"] == "Capital of France?"
    assert rows[0]["answer"] == rows[0]["perplexity_text"] == "Paris."
    assert "France: capital Paris" in rows[0]["judge_context"]
    assert "first schema" in rows[0]["text"]
    assert "first schema" not in rows[0]["duplicate_text"]
    assert rows[2]["question"] is None and rows[2]["answer"] is None
    assert "lookup" in rows[2]["perplexity_text"]

    evaluate.mark_duplicates(rows, 0.9)
    assert rows[1]["duplicate_type"] == "exact"
    assert rows[1]["duplicate_of"] == 1

    class ChatTokenizer(FakeTokenizer):
        def apply_chat_template(self, given_messages, **options):
            assert given_messages == messages
            assert options["tools"] == first["tools"]
            return list(range(42))

    token_count, method = evaluate.count_context_tokens(ChatTokenizer(), rows[0])
    assert (token_count, method) == (42, "chat_template")

    class BrokenChatTokenizer(FakeTokenizer):
        def apply_chat_template(self, given_messages, **options):
            return [1, 2]

    _, method = evaluate.count_context_tokens(BrokenChatTokenizer(), rows[0])
    assert method == "serialized_text"

    monkeypatch.setattr(evaluate.requests.Session, "post", fake_post)
    args = SimpleNamespace(near_duplicate_threshold=0.9, base_url="http://ppl/v1",
                           model="ppl-model", judge_base_url=None, judge_model="judge-model",
                           api_key=None, timeout=120, workers=2,
                           perplexity_limit=None, alignment_limit=None,
                           diversity_limit=None, context_length_limit=None, context_workers=1,
                           thinking_limit=None, thinking_workers=2)
    results = evaluate.evaluate(rows, FakeTokenizer(), args)
    assert [result["aligned"] for result in results] == [True, True, None]
    assert all(result["perplexity"] is not None for result in results)
    assert all(result["thinking"] is True for result in results)
    assert all(result["context_tokenization"] == "serialized_text" for result in results)


def test_remote_requests_run_concurrently(tmp_path, monkeypatch):
    input_file = tmp_path / "data.jsonl"
    input_file.write_text("\n".join([
        jsonlib.dumps({"text": "First sample"}),
        jsonlib.dumps({"text": "Second sample"}),
    ]), encoding="utf-8")
    rows = evaluate.read_jsonl(input_file, None)
    barrier = threading.Barrier(2)

    def parallel_post(self, url, json, headers, timeout):
        barrier.wait(timeout=5)
        return fake_post(self, url, json, headers, timeout)

    monkeypatch.setattr(evaluate.requests.Session, "post", parallel_post)
    args = SimpleNamespace(near_duplicate_threshold=0.9, base_url="http://ppl/v1",
                           model="ppl-model", judge_base_url=None, judge_model="judge-model",
                           api_key=None, timeout=120, workers=2,
                           perplexity_limit=None, alignment_limit=None,
                           diversity_limit=None, context_length_limit=None, context_workers=1,
                           thinking_limit=None, thinking_workers=2)
    results = evaluate.evaluate(rows, FakeTokenizer(), args)
    assert [result["line_number"] for result in results] == [1, 2]
    assert all(result["perplexity"] is not None for result in results)


def test_independent_metric_limits(tmp_path, monkeypatch):
    input_file = tmp_path / "data.jsonl"
    input_file.write_text("\n".join(map(jsonlib.dumps, [
        {"messages": [
            {"role": "user", "content": "Find a source"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"type": "function", "function": {"name": "search", "arguments": "{}"}}
            ]},
        ], "tools": []},
        {"question": "Capital of France?", "answer": "Paris."},
        {"question": "Capital of Germany?", "answer": "Berlin."},
        {"question": "Capital of Italy?", "answer": "Rome."},
    ])), encoding="utf-8")
    monkeypatch.setattr(evaluate.AutoTokenizer, "from_pretrained", lambda name: FakeTokenizer())
    monkeypatch.setattr(evaluate.requests.Session, "post", fake_post)
    output = tmp_path / "out"
    assert evaluate.main([
        str(input_file), "--output-dir", str(output), "--limit", "4",
        "--perplexity-limit", "3", "--alignment-limit", "1",
        "--diversity-limit", "2", "--context-length-limit", "2",
        "--workers", "2", "--base-url", "http://ppl/v1",
        "--model", "ppl-model", "--judge-model", "judge-model",
    ]) == 0
    results = [jsonlib.loads(line) for line in (output / "per_sample.jsonl").read_text().splitlines()]
    summary = jsonlib.loads((output / "summary.json").read_text())
    assert summary["perplexity"]["count"] == 3
    assert summary["perplexity"]["skipped"] == 1
    assert summary["alignment"]["evaluated"] == 1
    assert summary["alignment"]["skipped"] == 2
    assert summary["alignment"]["not_applicable"] == 1
    assert summary["diversity"]["evaluated"] == 2
    assert summary["diversity"]["skipped"] == 2
    assert summary["context_length"]["count"] == 2
    assert summary["context_length"]["skipped"] == 2
    assert results[3]["perplexity_status"] == "skipped"
    assert results[3]["context_tokens"] is None


def test_http_error_shows_server_response():
    class ErrorResponse:
        text = '{"error":"prompt too long"}'

        def raise_for_status(self):
            raise requests.HTTPError("400 Client Error")

    session = SimpleNamespace(post=lambda *args, **kwargs: ErrorResponse())
    with pytest.raises(requests.HTTPError, match="prompt too long"):
        evaluate.post_json(session, "http://judge/v1", "/chat/completions", {}, None, 120)


def test_thinking_markers_and_percentages():
    results = [
        evaluate.classify_thinking([{"role": "assistant", "reasoning_content": "  ",
                                     "content": "Plain answer"}]),
        evaluate.classify_thinking([{"role": "assistant", "reasoning_content": "A thought",
                                     "content": "Plain answer"}]),
        evaluate.classify_thinking([{"role": "assistant", "content": [
            {"type": "text", "text": "A thought </think> Final answer"}
        ]}]),
        evaluate.classify_thinking([{"role": "assistant", "reasoning_content": "A thought",
                                     "content": "</think> Final answer"}]),
    ]
    stats = evaluate.thinking_summary(evaluate.thinking_counts(results))
    assert [result["thinking"] for result in results] == [False, True, True, True]
    assert stats["thinking"] == 3
    assert stats["non_thinking"] == 1
    assert stats["thinking_percentage"] == 75
    assert stats["reasoning_content_count"] == 2
    assert stats["think_tag_count"] == 2


def test_thinking_only_streams_with_multiprocessing(tmp_path):
    input_file = tmp_path / "data.jsonl"
    records = [
        {"messages": [{"role": "assistant", "reasoning_content": "reason", "content": "A"}]},
        {"messages": [{"role": "assistant", "content": "B </think>"}]},
        {"messages": [{"role": "assistant", "content": "C"}]},
        {"messages": [{"role": "assistant", "reasoning_content": "why",
                       "content": "D </think>"}]},
        {"messages": [{"role": "assistant", "content": "Past the limit"}]},
    ]
    input_file.write_text("\n".join(jsonlib.dumps(record) for record in records),
                          encoding="utf-8")
    output = tmp_path / "thinking_results"
    assert evaluate.main([
        str(input_file), "--thinking-only", "--thinking-workers", "2",
        "--limit", "4", "--output-dir", str(output),
    ]) == 0
    results = [jsonlib.loads(line) for line in (output / "per_sample.jsonl").read_text().splitlines()]
    summary = jsonlib.loads((output / "summary.json").read_text())
    assert [result["line_number"] for result in results] == [1, 2, 3, 4]
    assert summary["sample_count"] == 4
    assert summary["thinking"]["thinking"] == 3
    assert summary["thinking"]["non_thinking"] == 1
    assert summary["thinking"]["thinking_percentage"] == 75
    assert (output / "thinking.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_context_token_count_uses_worker_processes(tmp_path, capsys):
    from transformers import BertTokenizerFast

    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text("\n".join([
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "again"
    ]), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))
    records = [
        {"text": "hello world"},
        {"messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "reasoning_content": "why", "content": "world </think>"},
        ], "tools": [{"type": "function", "function": {"name": "again"}}]},
        {"text": "world again"},
    ]
    input_file = tmp_path / "data.jsonl"
    input_file.write_text("\n".join(jsonlib.dumps(record) for record in records),
                          encoding="utf-8")
    rows = evaluate.read_jsonl(input_file, None)
    expected = [evaluate.count_context_tokens(tokenizer, row)[0] for row in rows]
    output = tmp_path / "out"
    assert evaluate.main([
        str(input_file), "--output-dir", str(output),
        "--base-url", "http://unused/v1", "--model", "unused",
        "--judge-model", "unused", "--tokenizer", str(tokenizer_dir),
        "--context-workers", "2", "--perplexity-limit", "0",
        "--alignment-limit", "0", "--diversity-limit", "0", "--thinking-limit", "0",
    ]) == 0
    results = [jsonlib.loads(line) for line in (output / "per_sample.jsonl").read_text().splitlines()]
    assert [result["context_tokens"] for result in results] == expected
    assert all(result["context_tokenization"] == "serialized_text" for result in results)

    context_output = tmp_path / "context_only"
    assert evaluate.main([
        str(input_file), "--context-only", "--tokenizer", str(tokenizer_dir),
        "--context-workers", "2", "--limit", "2", "--output-dir", str(context_output),
    ]) == 0
    context_results = [jsonlib.loads(line) for line in
                       (context_output / "per_sample.jsonl").read_text().splitlines()]
    context_summary = jsonlib.loads((context_output / "summary.json").read_text())
    assert [result["context_tokens"] for result in context_results] == expected[:2]
    assert context_summary["sample_count"] == 2
    assert context_summary["context_length"]["count"] == 2
    assert (context_output / "context_length.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "Counting tokens" in capsys.readouterr().err

    local_output = tmp_path / "local_only"
    assert evaluate.main([
        str(input_file), "--local-only", "--tokenizer", str(tokenizer_dir),
        "--context-workers", "2", "--output-dir", str(local_output),
    ]) == 0
    local_results = [jsonlib.loads(line) for line in
                     (local_output / "per_sample.jsonl").read_text().splitlines()]
    local_summary = jsonlib.loads((local_output / "summary.json").read_text())
    assert [result["context_tokens"] for result in local_results] == expected
    assert [result["thinking"] for result in local_results] == [None, True, None]
    assert local_summary["sample_count"] == 3
    assert local_summary["context_length"]["count"] == 3
    assert local_summary["thinking"]["thinking"] == 1
    assert local_summary["thinking"]["reasoning_content_count"] == 1
    assert local_summary["thinking"]["think_tag_count"] == 1
    assert (local_output / "context_length.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (local_output / "thinking.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    limited_output = tmp_path / "local_limited"
    assert evaluate.main([
        str(input_file), "--local-only", "--tokenizer", str(tokenizer_dir),
        "--context-length-limit", "1", "--thinking-limit", "2",
        "--output-dir", str(limited_output),
    ]) == 0
    limited_results = [jsonlib.loads(line) for line in
                       (limited_output / "per_sample.jsonl").read_text().splitlines()]
    limited_summary = jsonlib.loads((limited_output / "summary.json").read_text())
    assert len(limited_results) == limited_summary["sample_count"] == 2
    assert [result["context_tokens"] for result in limited_results] == [expected[0], None]
    assert limited_summary["context_length"]["skipped"] == 1
    assert limited_summary["thinking"]["thinking"] == 1
    assert limited_summary["thinking"]["not_applicable"] == 1


def test_glob_inputs_are_combined_with_global_limit(tmp_path):
    data_dir = tmp_path / "data"
    nested_dir = data_dir / "nested"
    nested_dir.mkdir(parents=True)
    first = data_dir / "a.jsonl"
    second = nested_dir / "b.jsonl"
    first.write_text("\n".join([
        jsonlib.dumps({"messages": [{"role": "assistant", "content": "one"}]}),
        jsonlib.dumps({"messages": [{"role": "assistant", "content": "two </think>"}]}),
    ]), encoding="utf-8")
    second.write_text("\n".join([
        jsonlib.dumps({"messages": [{"role": "assistant", "reasoning_content": "why",
                                     "content": "three"}]}),
        jsonlib.dumps({"messages": [{"role": "assistant", "content": "one"}]}),
    ]), encoding="utf-8")
    pattern = str(data_dir / "**" / "*.jsonl")
    output = tmp_path / "out"
    assert evaluate.main([
        pattern, "--thinking-only", "--thinking-workers", "2",
        "--limit", "3", "--output-dir", str(output),
    ]) == 0
    results = [jsonlib.loads(line) for line in (output / "per_sample.jsonl").read_text().splitlines()]
    summary = jsonlib.loads((output / "summary.json").read_text())
    assert summary["file_count"] == 2
    assert summary["sample_count"] == 3
    assert [result["source_file"] for result in results] == [str(first), str(first), str(second)]
    assert [result["line_number"] for result in results] == [1, 2, 1]
    assert [result["thinking"] for result in results] == [False, True, True]
    rows = evaluate.read_jsonl([first, second], None)
    evaluate.mark_duplicates(rows, 1)
    assert rows[3]["duplicate_of"] == 1
    assert rows[3]["duplicate_source_file"] == str(first)


def test_invalid_json_reports_source_line(tmp_path):
    input_file = tmp_path / "bad.jsonl"
    input_file.write_text("\n{bad json}\n", encoding="utf-8")
    try:
        evaluate.read_jsonl(input_file, None)
    except ValueError as exc:
        assert "line 2" in str(exc)
    else:
        raise AssertionError("Expected invalid JSON to fail")
