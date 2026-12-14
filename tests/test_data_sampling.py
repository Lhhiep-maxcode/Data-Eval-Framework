import json
import threading
import time

import pytest
import yaml

import data_sampling


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")


def sample(content, reasoning=None, tools=None):
    assistant = {"role": "assistant", "content": content}
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    record = {"messages": [{"role": "user", "content": "question"}, assistant]}
    if tools is not None:
        record["tools"] = tools
    return record


def write_config(path, **values):
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_percentage_sampling_filters_with_chat_template_and_explicit_outputs(tmp_path, monkeypatch):
    root = tmp_path / "data"
    nested = root / "nested"
    first = nested / "a.jsonl"
    second = root / "other" / "b.jsonl"
    write_jsonl(first, [
        sample("short </think>"),
        sample("another", reasoning="because"),
        sample("short", tools=[{"type": "function", "function": {"name": "f"}}]),
        sample("this message is too long for the filter"),
    ])
    write_jsonl(second, [sample("answer now", reasoning="why"), sample("answer now"),
                         sample("short")])

    calls = []

    class FakeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, tools=None):
            assert tokenize and not add_generation_prompt
            calls.append(tools)
            words = messages[-1]["content"].split()
            return list(range(len(words) + 2))

    monkeypatch.setattr(data_sampling.AutoTokenizer, "from_pretrained",
                        lambda name: FakeTokenizer() if name == "fake-tokenizer" else None)
    first_output = tmp_path / "out" / "a.jsonl"
    second_output = tmp_path / "custom" / "b.jsonl"
    summary_path = tmp_path / "reports" / "summary.json"
    config = write_config(tmp_path / "sampling.yaml", summary_path=str(summary_path),
                          tokenizer="fake-tokenizer",
                          mode="percentage", total_samples=4, seed=7,
                          sources=[
                              {"input_path": str(nested / "*.jsonl"),
                               "output_path": str(first_output), "think": 25, "no_think": 25,
                               "min_context_length": -1, "max_context_length": 4},
                              {"input_path": str(second), "output_path": str(second_output),
                               "think": 25, "no_think": 25,
                               "min_context_length": 4, "max_context_length": -1},
                          ])
    summary = data_sampling.run(config)
    assert summary["total_samples"] == 4
    assert summary["sources"][0]["eligible"] == {"no_think": 1, "think": 2}
    assert summary["sources"][0]["sampled"] == {"no_think": 1, "think": 1}
    assert summary["sources"][1]["sampled"] == {"no_think": 1, "think": 1}
    assert len(read_jsonl(first_output)) == 2
    assert len(read_jsonl(second_output)) == 2
    assert any(call is not None for call in calls)
    assert not any("too long" in row["messages"][-1]["content"]
                   for row in read_jsonl(first_output))
    assert summary_path.exists()
    assert summary["sources"][0]["output_path"] == str(first_output)


def test_absolute_sampling_without_length_filter_needs_no_tokenizer(tmp_path, monkeypatch):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("first"), sample("second"), sample("third </think>"),
                         sample("fourth", reasoning="why")])
    monkeypatch.setattr(data_sampling.AutoTokenizer, "from_pretrained",
                        lambda name: pytest.fail("tokenizer should not load"))
    config = write_config(tmp_path / "sampling.yaml",
                          mode="absolute", total_samples=3, seed=3,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "think": 1, "no_think": 2,
                                    "min_context_length": -1, "max_context_length": -1}])
    first_summary = data_sampling.run(config)
    first_output = (tmp_path / "out" / "one.jsonl").read_text(encoding="utf-8")
    second_summary = data_sampling.run(config)
    assert (tmp_path / "out" / "one.jsonl").read_text(encoding="utf-8") == first_output
    assert first_summary == second_summary
    assert len(read_jsonl(tmp_path / "out" / "one.jsonl")) == 3
    assert (tmp_path / "sampling.log").read_text(encoding="utf-8").count("Run completed") == 2


def test_cli_loads_local_tokenizer_and_applies_its_chat_template(tmp_path):
    from transformers import BertTokenizerFast

    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text("\n".join([
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "question", "hello", "world"
    ]), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("hello"), sample("world </think>")])
    config = write_config(tmp_path / "sampling.yaml",
                          tokenizer="tokenizer", mode="absolute", total_samples=2,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "think": 1, "no_think": 1,
                                    "min_context_length": 1, "max_context_length": -1}])
    assert data_sampling.main([str(config), "--global-workers", "1",
                               "--micro-workers", "2"]) == 0
    assert len(read_jsonl(tmp_path / "out" / "one.jsonl")) == 2
    summary = json.loads((tmp_path / "sampling_summary.json").read_text())
    assert summary["global_workers"] == 1
    assert summary["micro_workers"] == 2


def test_parallel_sampling_matches_sequential_across_chunks(tmp_path):
    first = tmp_path / "data" / "first.jsonl"
    second = tmp_path / "data" / "second.jsonl"
    records = [sample(f"answer {index}" + (" </think>" if index % 2 else ""))
               for index in range(150)]
    write_jsonl(first, records)
    write_jsonl(second, records)
    config = write_config(tmp_path / "sampling.yaml",
                          mode="absolute", total_samples=80, seed=17,
                          sources=[{"input_path": "data/first.jsonl",
                                    "output_path": "out/first.jsonl", "think": 20, "no_think": 20},
                                   {"input_path": "data/second.jsonl",
                                    "output_path": "out/second.jsonl", "think": 20, "no_think": 20}])
    data_sampling.run(config, global_workers=1, micro_workers=1)
    sequential = [(tmp_path / "out" / name).read_bytes()
                  for name in ("first.jsonl", "second.jsonl")]
    data_sampling.run(config, global_workers=2, micro_workers=2)
    assert [(tmp_path / "out" / name).read_bytes()
            for name in ("first.jsonl", "second.jsonl")] == sequential
    assert sum(len(read_jsonl(tmp_path / "out" / name))
               for name in ("first.jsonl", "second.jsonl")) == 80


def test_global_workers_process_sources_concurrently(tmp_path, monkeypatch):
    for name in ("first", "second"):
        write_jsonl(tmp_path / "data" / f"{name}.jsonl", [sample(name)] * 5)
    config = write_config(tmp_path / "sampling.yaml", log_path="logs/sampling.log",
                          log_interval_seconds=0.005, mode="absolute", total_samples=2,
                          global_workers=2, micro_workers=1,
                          sources=[{"input_path": "data/first.jsonl",
                                    "output_path": "out/first.jsonl", "think": 0, "no_think": 1},
                                   {"input_path": "data/second.jsonl",
                                    "output_path": "out/second.jsonl", "think": 0, "no_think": 1}])
    original = data_sampling.row_bucket
    lock = threading.Lock()
    active = 0
    maximum = 0

    def slow_bucket(*args):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(0.01)
            return original(*args)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(data_sampling, "row_bucket", slow_bucket)
    data_sampling.run(config)
    assert maximum == 2
    log = (tmp_path / "logs" / "sampling.log").read_text(encoding="utf-8")
    assert "Source 1 counting started" in log
    assert "Source 2 counting finished" in log
    assert "Eligibility scan progress" in log
    assert "Sampling scan progress" in log
    assert "Run completed" in log


@pytest.mark.parametrize("mode,think,no_think,total,expected", [
    ("percentage", 40, 50, 5, "must equal 100"),
    ("absolute", 2, 2, 5, "must equal 5"),
    ("absolute", 2, 1, 3, "eligible think rows"),
])
def test_invalid_or_unavailable_quotas_fail_before_writing(
    tmp_path, mode, think, no_think, total, expected
):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("a"), sample("b"), sample("c")])
    output = tmp_path / "out"
    config = write_config(tmp_path / "sampling.yaml", mode=mode, total_samples=total,
                          sources=[{"input_path": str(source),
                                    "output_path": str(output / "one.jsonl"),
                                    "think": think, "no_think": no_think}])
    with pytest.raises(ValueError, match=expected):
        data_sampling.run(config)
    assert not output.exists()


def test_overlapping_source_patterns_are_rejected(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("answer")])
    config = write_config(tmp_path / "sampling.yaml",
                          mode="absolute", total_samples=1,
                          sources=[{"input_path": "data/*.jsonl",
                                    "output_path": "out/first.jsonl", "think": 0, "no_think": 1},
                                   {"input_path": "data/one.jsonl",
                                    "output_path": "out/second.jsonl", "think": 0, "no_think": 0}])
    with pytest.raises(ValueError, match="matched more than once"):
        data_sampling.run(config)


def test_glob_sources_merge_into_their_configured_output(tmp_path):
    first = tmp_path / "data" / "a.jsonl"
    second = tmp_path / "data" / "nested" / "b.jsonl"
    write_jsonl(first, [sample("first")])
    write_jsonl(second, [sample("second </think>")])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=2,
                          sources=[{"input_path": "data/**/*.jsonl",
                                    "output_path": "out/merged.jsonl", "think": 1,
                                    "no_think": 1}])
    summary = data_sampling.run(config)
    assert read_jsonl(tmp_path / "out" / "merged.jsonl") == [sample("first"),
                                                               sample("second </think>")]
    assert summary["sources"][0]["files"] == [str(first), str(second)]


def test_output_path_cannot_overwrite_any_input(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("answer")])
    config = write_config(tmp_path / "sampling.yaml",
                          mode="absolute", total_samples=1,
                          sources=[{"input_path": "data/one.jsonl",
                                    "output_path": "data/one.jsonl", "think": 0,
                                    "no_think": 1}])
    with pytest.raises(ValueError, match="overwrite an input file"):
        data_sampling.run(config)
    assert read_jsonl(source) == [sample("answer")]


def test_sources_cannot_share_an_output_path(tmp_path):
    for name in ("a", "b"):
        write_jsonl(tmp_path / "data" / f"{name}.jsonl", [sample(name)])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=2,
                          sources=[{"input_path": "data/a.jsonl", "output_path": "out/all.jsonl",
                                    "think": 0, "no_think": 1},
                                   {"input_path": "data/b.jsonl", "output_path": "out/all.jsonl",
                                    "think": 0, "no_think": 1}])
    with pytest.raises(ValueError, match="same output_path"):
        data_sampling.run(config)
    assert not (tmp_path / "out").exists()


def test_sampling_error_is_written_to_log(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("no reasoning")])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=1,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "think": 1, "no_think": 0}])
    with pytest.raises(ValueError, match="eligible think rows"):
        data_sampling.run(config)
    log = (tmp_path / "sampling.log").read_text(encoding="utf-8")
    assert "Run failed" in log
    assert "quota requires 1" in log
    assert not (tmp_path / "out").exists()
