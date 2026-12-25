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
                               "output_path": str(first_output), "source_total": 50,
                               "think": 50, "no_think": 50,
                               "min_context_length": -1, "max_context_length": 4},
                              {"input_path": str(second), "output_path": str(second_output),
                               "source_total": 50, "think": 50, "no_think": 50,
                               "min_context_length": 4, "max_context_length": -1},
                          ])
    summary = data_sampling.run(config)
    assert summary["total_samples"] == 4
    assert summary["sources"][0]["eligible"] == {"no_think": 1, "think": 2}
    assert summary["sources"][0]["sampled"] == {"no_think": 1, "think": 1}
    assert summary["sources"][0]["source_target"] == 2
    assert summary["sources"][1]["sampled"] == {"no_think": 1, "think": 1}
    assert len(read_jsonl(first_output)) == 2
    assert len(read_jsonl(second_output)) == 2
    assert any(call is not None for call in calls)
    assert not any("too long" in row["messages"][-1]["content"]
                   for row in read_jsonl(first_output))
    assert summary_path.exists()
    assert summary["sources"][0]["output_path"] == str(first_output)
    assert summary["thinking"] == {"think": 2, "no_think": 2,
                                    "think_percentage": 50.0,
                                    "no_think_percentage": 50.0}
    assert summary["context_length"]["count"] == 4
    plot_path = summary_path.parent / "sampling_context_length.png"
    assert summary["context_length"]["plot_path"] == str(plot_path)
    assert plot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_chat_template_failure_excludes_row_from_sampling_with_micro_workers(tmp_path):
    from transformers import BertTokenizerFast

    source = tmp_path / "data" / "one.jsonl"
    output = tmp_path / "out" / "one.jsonl"
    good_rows = [sample("good no think"), sample("good </think>")]
    write_jsonl(source, [good_rows[0], sample("bad tools"), good_rows[1]])
    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text("\n".join([
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "tools"
    ]), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{% if message['content'] == 'bad tools' %}"
        "{{ raise_exception('bad tools') }}"
        "{% else %}{{ message['content'] }}{% endif %}"
        "{% endfor %}"
    )
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))
    config = write_config(tmp_path / "sampling.yaml", tokenizer="tokenizer",
                          mode="absolute", total_samples=2,
                          micro_workers=2,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 2, "think": 50, "no_think": 50,
                                    "max_context_length": 100}])
    summary = data_sampling.run(config)
    assert read_jsonl(output) == good_rows
    assert summary["sources"][0]["eligible"] == {"no_think": 1, "think": 1}
    assert summary["sources"][0]["chat_template_errors"] == 1
    assert "1 skipped due to chat template errors" in (tmp_path / "sampling.log").read_text(
        encoding="utf-8"
    )


def test_absolute_sampling_without_length_filter_needs_no_tokenizer(tmp_path, monkeypatch):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("first"), sample("second"), sample("third </think>"),
                         sample("fourth", reasoning="why")])
    monkeypatch.setattr(data_sampling.AutoTokenizer, "from_pretrained",
                        lambda name: pytest.fail("tokenizer should not load"))
    config = write_config(tmp_path / "sampling.yaml",
                          mode="absolute", total_samples=3, seed=3,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 3, "think": 33, "no_think": 67,
                                    "min_context_length": -1, "max_context_length": -1}])
    first_summary = data_sampling.run(config)
    first_output = (tmp_path / "out" / "one.jsonl").read_text(encoding="utf-8")
    second_summary = data_sampling.run(config)
    assert (tmp_path / "out" / "one.jsonl").read_text(encoding="utf-8") == first_output
    assert first_summary == second_summary
    assert len(read_jsonl(tmp_path / "out" / "one.jsonl")) == 3
    assert (tmp_path / "sampling.log").read_text(encoding="utf-8").count("Run completed") == 2
    assert first_summary["thinking"]["think"] == 1
    assert first_summary["thinking"]["no_think"] == 2
    assert first_summary["context_length"]["status"] == "not_configured"
    assert first_summary["context_length"]["plot_path"] is None
    assert not (tmp_path / "sampling_context_length.png").exists()


def test_resume_skips_matching_source_and_samples_remaining_source(tmp_path):
    first = tmp_path / "data" / "first.jsonl"
    second = tmp_path / "data" / "second.jsonl"
    output_first = tmp_path / "out" / "first.jsonl"
    output_second = tmp_path / "out" / "second.jsonl"
    write_jsonl(first, [sample("original no think"), sample("original </think>")])
    write_jsonl(second, [sample("second no think"), sample("second </think>")])
    write_jsonl(output_first, [sample("kept no think"), sample("kept </think>")])
    original = output_first.read_bytes()
    # The input still matches the pattern, but reading it would fail.
    first.write_text("invalid JSON\n", encoding="utf-8")
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=4,
                          resume=True, sources=[
                              {"input_path": "data/first.jsonl", "output_path": "out/first.jsonl",
                               "source_total": 2, "think": 50, "no_think": 50},
                              {"input_path": "data/second.jsonl", "output_path": "out/second.jsonl",
                               "source_total": 2, "think": 50, "no_think": 50},
                          ])
    summary = data_sampling.run(config)
    assert output_first.read_bytes() == original
    assert len(read_jsonl(output_second)) == 2
    assert summary["resume"] is True
    assert summary["resumed_sources"] == 1
    assert [source["status"] for source in summary["sources"]] == ["resumed", "sampled"]
    assert summary["sources"][0]["eligible"] is None
    assert summary["thinking"]["think"] == 2
    assert "Source 1 resumed" in (tmp_path / "sampling.log").read_text(encoding="utf-8")


def test_resume_rebuilds_output_when_thinking_split_is_wrong(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    output = tmp_path / "out" / "one.jsonl"
    write_jsonl(source, [sample("wanted no think"), sample("wanted </think>")])
    write_jsonl(output, [sample("old one"), sample("old two")])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=2,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 2, "think": 50, "no_think": 50}])
    assert data_sampling.main([str(config), "--resume"]) == 0
    assert read_jsonl(output) == [sample("wanted no think"), sample("wanted </think>")]
    summary = json.loads((tmp_path / "sampling_summary.json").read_text(encoding="utf-8"))
    assert summary["resumed_sources"] == 0
    assert summary["sources"][0]["status"] == "sampled"


def test_resume_rebuilds_malformed_output(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    output = tmp_path / "out" / "one.jsonl"
    write_jsonl(source, [sample("wanted")])
    output.parent.mkdir(parents=True)
    output.write_text("broken JSON\n", encoding="utf-8")
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=1,
                          resume=True,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 1, "think": 0, "no_think": 100}])
    summary = data_sampling.run(config)
    assert read_jsonl(output) == [sample("wanted")]
    assert summary["resumed_sources"] == 0
    assert "existing output is invalid" in (tmp_path / "sampling.log").read_text(
        encoding="utf-8"
    )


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
                                    "source_total": 2, "think": 50, "no_think": 50,
                                    "min_context_length": -1, "max_context_length": -1}])
    assert data_sampling.main([str(config), "--global-workers", "1",
                               "--micro-workers", "2"]) == 0
    assert len(read_jsonl(tmp_path / "out" / "one.jsonl")) == 2
    summary = json.loads((tmp_path / "sampling_summary.json").read_text())
    assert summary["global_workers"] == 1
    assert summary["micro_workers"] == 2
    assert summary["context_length"]["count"] == 2
    assert (tmp_path / "sampling_context_length.png").read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )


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
                                    "output_path": "out/first.jsonl", "source_total": 40,
                                    "think": 50, "no_think": 50},
                                   {"input_path": "data/second.jsonl",
                                    "output_path": "out/second.jsonl", "source_total": 40,
                                    "think": 50, "no_think": 50}])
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
                                    "output_path": "out/first.jsonl", "source_total": 1,
                                    "think": 0, "no_think": 100},
                                   {"input_path": "data/second.jsonl",
                                    "output_path": "out/second.jsonl", "source_total": 1,
                                    "think": 0, "no_think": 100}])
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


@pytest.mark.parametrize("mode,source_total,think,no_think,total,expected", [
    ("percentage", 90, 50, 50, 5, "sum of source_total values must equal 100"),
    ("absolute", 4, 50, 50, 5, "sum of source_total values must equal 5"),
    ("absolute", 3, 40, 50, 3, "think and no_think must sum to 100"),
    ("absolute", 3, 101, -1, 3, "percentage between 0 and 100"),
])
def test_invalid_quotas_fail_before_writing(
    tmp_path, mode, source_total, think, no_think, total, expected
):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("a"), sample("b"), sample("c")])
    output = tmp_path / "out"
    config = write_config(tmp_path / "sampling.yaml", mode=mode, total_samples=total,
                          sources=[{"input_path": str(source),
                                    "output_path": str(output / "one.jsonl"),
                                    "source_total": source_total,
                                    "think": think, "no_think": no_think}])
    with pytest.raises(ValueError, match=expected):
        data_sampling.run(config)
    assert not output.exists()


def test_rounding_preserves_source_and_thinking_totals(tmp_path):
    first = tmp_path / "data" / "a.jsonl"
    second = tmp_path / "data" / "b.jsonl"
    write_jsonl(first, [sample("a1"), sample("a2"), sample("a3 </think>")])
    write_jsonl(second, [sample("b1"), sample("b2 </think>")])
    config = write_config(tmp_path / "sampling.yaml", mode="percentage", total_samples=5,
                          sources=[{"input_path": "data/a.jsonl", "output_path": "out/a.jsonl",
                                    "source_total": 50, "think": 50, "no_think": 50},
                                   {"input_path": "data/b.jsonl", "output_path": "out/b.jsonl",
                                    "source_total": 50, "think": 50, "no_think": 50}])
    summary = data_sampling.run(config)
    assert [source["source_target"] for source in summary["sources"]] == [3, 2]
    assert [source["sampled"] for source in summary["sources"]] == [
        {"no_think": 2, "think": 1}, {"no_think": 1, "think": 1}
    ]
    assert len(read_jsonl(tmp_path / "out" / "a.jsonl")) == 3
    assert len(read_jsonl(tmp_path / "out" / "b.jsonl")) == 2
    assert not any(source["ratio_fallback_used"] for source in summary["sources"])


@pytest.mark.parametrize("mode,source_totals", [
    ("absolute", (6, 6)),
    ("percentage", (50, 50)),
])
def test_natural_ratio_fallback_only_for_unavailable_source(tmp_path, mode, source_totals):
    first = tmp_path / "data" / "a.jsonl"
    second = tmp_path / "data" / "b.jsonl"
    write_jsonl(first, [sample(f"no {index}") for index in range(8)] +
                [sample(f"think {index} </think>") for index in range(2)])
    write_jsonl(second, [sample(f"no {index}") for index in range(3)] +
                [sample(f"think {index} </think>") for index in range(3)])
    config = write_config(tmp_path / "sampling.yaml", mode=mode, total_samples=12,
                          sources=[
                              {"input_path": "data/a.jsonl", "output_path": "out/a.jsonl",
                               "source_total": source_totals[0], "think": 50, "no_think": 50},
                              {"input_path": "data/b.jsonl", "output_path": "out/b.jsonl",
                               "source_total": source_totals[1], "think": 50, "no_think": 50},
                          ])
    summary = data_sampling.run(config)
    a, b = summary["sources"]
    assert a["requested_sample_counts"] == {"no_think": 3, "think": 3}
    assert a["sampled"] == {"no_think": 5, "think": 1}
    assert a["ratio_fallback_used"] is True
    assert b["sampled"] == {"no_think": 3, "think": 3}
    assert b["ratio_fallback_used"] is False
    assert summary["thinking"]["think"] == 4
    assert summary["thinking"]["no_think"] == 8
    assert summary["thinking"]["think_percentage"] == pytest.approx(100 / 3)
    assert len(read_jsonl(tmp_path / "out" / "a.jsonl")) == 6
    assert len(read_jsonl(tmp_path / "out" / "b.jsonl")) == 6
    assert "natural-ratio fallback=1 think/5 no_think" in (
        tmp_path / "sampling.log"
    ).read_text(encoding="utf-8")


def test_overlapping_source_patterns_are_rejected(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("answer")])
    config = write_config(tmp_path / "sampling.yaml",
                          mode="absolute", total_samples=1,
                          sources=[{"input_path": "data/*.jsonl",
                                    "output_path": "out/first.jsonl", "source_total": 1,
                                    "think": 0, "no_think": 100},
                                   {"input_path": "data/one.jsonl",
                                    "output_path": "out/second.jsonl", "source_total": 0,
                                    "think": 0, "no_think": 100}])
    with pytest.raises(ValueError, match="matched more than once"):
        data_sampling.run(config)


def test_glob_sources_merge_into_their_configured_output(tmp_path):
    first = tmp_path / "data" / "a.jsonl"
    second = tmp_path / "data" / "nested" / "b.jsonl"
    write_jsonl(first, [sample("first")])
    write_jsonl(second, [sample("second </think>")])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=2,
                          sources=[{"input_path": "data/**/*.jsonl",
                                    "output_path": "out/merged.jsonl", "source_total": 2,
                                    "think": 50, "no_think": 50}])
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
                                    "output_path": "data/one.jsonl", "source_total": 1,
                                    "think": 0, "no_think": 100}])
    with pytest.raises(ValueError, match="overwrite an input file"):
        data_sampling.run(config)
    assert read_jsonl(source) == [sample("answer")]


def test_sources_cannot_share_an_output_path(tmp_path):
    for name in ("a", "b"):
        write_jsonl(tmp_path / "data" / f"{name}.jsonl", [sample(name)])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=2,
                          sources=[{"input_path": "data/a.jsonl", "output_path": "out/all.jsonl",
                                    "source_total": 1, "think": 0, "no_think": 100},
                                   {"input_path": "data/b.jsonl", "output_path": "out/all.jsonl",
                                    "source_total": 1, "think": 0, "no_think": 100}])
    with pytest.raises(ValueError, match="same output_path"):
        data_sampling.run(config)
    assert not (tmp_path / "out").exists()


def test_insufficient_source_is_skipped_and_logged(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("no reasoning")])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=2,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 2, "think": 100, "no_think": 0}])
    summary = data_sampling.run(config)
    log = (tmp_path / "sampling.log").read_text(encoding="utf-8")
    assert "Source 1 skipped" in log
    assert "source_total requires 2" in log
    assert summary["sampled_total"] == 0
    assert summary["shortfall"] == 2
    assert summary["skipped_sources"] == 1
    assert summary["sources"][0]["status"] == "skipped_insufficient_rows"
    assert summary["thinking"]["think_percentage"] is None
    assert read_jsonl(tmp_path / "out" / "one.jsonl") == []


def test_malformed_rows_are_skipped_while_other_sources_finish(tmp_path, monkeypatch):
    bad_source = tmp_path / "data" / "bad.jsonl"
    good_source = tmp_path / "data" / "good.jsonl"
    bad_source.parent.mkdir(parents=True)
    bad_source.write_text(
        "{bad JSON}\n" + json.dumps({"messages": []}) + "\n" +
        json.dumps(sample("bad tools", tools="not a list")) + "\n" +
        json.dumps(sample("one good row")) + "\n", encoding="utf-8"
    )
    good_rows = [sample("good one"), sample("good </think>")]
    write_jsonl(good_source, good_rows)

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, 3]

    monkeypatch.setattr(data_sampling.AutoTokenizer, "from_pretrained",
                        lambda name: FakeTokenizer())
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=4,
                          tokenizer="fake-tokenizer", sources=[
                              {"input_path": "data/bad.jsonl", "output_path": "out/bad.jsonl",
                               "source_total": 2, "think": 0, "no_think": 100},
                              {"input_path": "data/good.jsonl", "output_path": "out/good.jsonl",
                               "source_total": 2, "think": 50, "no_think": 50},
                          ])
    summary = data_sampling.run(config)
    assert read_jsonl(tmp_path / "out" / "bad.jsonl") == []
    assert read_jsonl(tmp_path / "out" / "good.jsonl") == good_rows
    assert summary["sources"][0]["invalid_sample_errors"] == 3
    assert summary["sources"][0]["eligible"] == {"no_think": 1, "think": 0}
    assert summary["sources"][0]["source_shortfall"] == 2
    assert summary["sources"][1]["status"] == "sampled"
    assert summary["sampled_total"] == 2
    assert summary["shortfall"] == 2
    assert summary["context_length"]["count"] == 2
    assert (tmp_path / "sampling_context_length.png").read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )


def test_gib_percentage_quota_uses_output_file_bytes(tmp_path):
    first = tmp_path / "data" / "a.jsonl"
    second = tmp_path / "data" / "b.jsonl"
    rows = [sample(f"answer {index} " + "x" * 20, "reason" if index % 2 else None)
            for index in range(20)]
    write_jsonl(first, rows)
    write_jsonl(second, rows)
    config = write_config(tmp_path / "sampling.yaml", sampling_unit="gib",
                          mode="percentage", total_gib=1000 / data_sampling.GIB,
                          global_workers=2,
                          sources=[
                              {"input_path": "data/a.jsonl", "output_path": "out/a.jsonl",
                               "source_total": 60, "think": 50, "no_think": 50},
                              {"input_path": "data/b.jsonl", "output_path": "out/b.jsonl",
                               "source_total": 40, "think": 50, "no_think": 50},
                          ])
    summary = data_sampling.run(config)
    outputs = [tmp_path / "out" / "a.jsonl", tmp_path / "out" / "b.jsonl"]
    assert summary["sampling_unit"] == "gib"
    assert summary["target_bytes"] == 1000
    assert [source["source_target_bytes"] for source in summary["sources"]] == [600, 400]
    assert summary["sampled_bytes"] == sum(path.stat().st_size for path in outputs)
    assert summary["thinking"]["think_bytes"] + summary["thinking"]["no_think_bytes"] == summary["sampled_bytes"]
    assert summary["sampled_total"] == sum(len(read_jsonl(path)) for path in outputs)


def test_gib_short_source_writes_every_eligible_row_and_resumes(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    output = tmp_path / "out" / "one.jsonl"
    rows = [sample("short answer"), sample("reasoned answer", reasoning="why")]
    write_jsonl(source, rows)
    row_bytes = sum(len((json.dumps(row) + "\n").encode("utf-8")) for row in rows)
    target = row_bytes + 100
    config = write_config(tmp_path / "sampling.yaml", sampling_unit="gib",
                          mode="absolute", total_gib=target / data_sampling.GIB,
                          resume=True,
                          sources=[{"input_path": "data/one.jsonl",
                                    "output_path": "out/one.jsonl",
                                    "source_total": target / data_sampling.GIB,
                                    "think": 0, "no_think": 100}])
    first = data_sampling.run(config)
    assert read_jsonl(output) == rows
    assert first["insufficient_sources"] == 1
    assert first["sampled_bytes"] == row_bytes
    assert first["shortfall_bytes"] == 100
    assert first["sources"][0]["insufficient_source"] is True
    assert first["sources"][0]["ratio_fallback_used"] is True
    assert (tmp_path / "out" / "one.jsonl.sampling.json").is_file()
    second = data_sampling.run(config)
    assert second["resumed_sources"] == 1
    assert second["sources"][0]["status"] == "resumed"
    assert second["sampled_bytes"] == row_bytes


def test_gib_can_include_one_row_over_target_when_closer(tmp_path):
    source = tmp_path / "data" / "one.jsonl"
    output = tmp_path / "out" / "one.jsonl"
    row = sample("a" * 40)
    write_jsonl(source, [row])
    row_bytes = len((json.dumps(row) + "\n").encode("utf-8"))
    target = row_bytes - 10
    config = write_config(tmp_path / "sampling.yaml", sampling_unit="gib",
                          mode="absolute", total_gib=target / data_sampling.GIB,
                          sources=[{"input_path": "data/one.jsonl",
                                    "output_path": "out/one.jsonl",
                                    "source_total": target / data_sampling.GIB,
                                    "think": 0, "no_think": 100}])
    summary = data_sampling.run(config)
    assert read_jsonl(output) == [row]
    assert summary["sampled_bytes"] == row_bytes
    assert summary["excess_bytes"] == 10
    assert data_sampling.main([str(config)]) == 0


def test_gib_mode_still_writes_context_length_png(tmp_path, monkeypatch):
    source = tmp_path / "data" / "one.jsonl"
    write_jsonl(source, [sample("hello"), sample("answer </think>")])

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [1] * (len(messages[-1]["content"].split()) + 2)

    monkeypatch.setattr(data_sampling.AutoTokenizer, "from_pretrained",
                        lambda name: FakeTokenizer())
    config = write_config(tmp_path / "sampling.yaml", sampling_unit="gib",
                          mode="percentage", total_gib=1000 / data_sampling.GIB,
                          tokenizer="fake-tokenizer",
                          sources=[{"input_path": "data/one.jsonl",
                                    "output_path": "out/one.jsonl",
                                    "source_total": 100, "think": 50, "no_think": 50}])
    summary = data_sampling.run(config)
    assert summary["context_length"]["count"] == 2
    assert summary["sources"][0]["ratio_fallback_used"] is True
    assert (tmp_path / "sampling_context_length.png").read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )


@pytest.mark.parametrize("sampling_unit,micro_workers", [("samples", 2), ("gib", 1)])
def test_tool_argument_strings_are_rendered_and_saved_as_objects(
    tmp_path, sampling_unit, micro_workers
):
    from transformers import AutoTokenizer, BertTokenizerFast

    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquestion\n",
                          encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
    # Iterating .items() reproduces templates that reject string arguments.
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} "
        "{% for call in message.get('tool_calls', []) %}"
        "{% for key, value in call['function']['arguments'].items() %}"
        "{{ key }} {{ value }} {% endfor %}{% endfor %}"
        "{% if message.get('function_call') %}"
        "{% for key, value in message['function_call']['arguments'].items() %}"
        "{{ key }} {{ value }} {% endfor %}{% endif %}{% endfor %}"
    )
    tokenizer.save_pretrained(str(tmp_path / "tokenizer"))
    row = sample("search", tools=[{
        "type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}}}}
    }])
    row["messages"][-1]["tool_calls"] = [
        {"id": "call_1", "type": "function", "function": {
            "name": "search", "arguments": '{"query":"Việt Nam","options":{"limit":2}}'}},
        {"id": "call_2", "type": "function", "function": {
            "name": "search", "arguments": {"query": "already an object"}}},
        {"id": "call_3", "type": "function", "function": {
            "name": "search", "arguments": "{}"}},
    ]
    row["messages"].extend([
        {"role": "tool", "tool_call_id": "call_1", "content": '{"result":"text"}'},
        {"role": "assistant", "content": "follow up", "function_call": {
            "name": "search", "arguments": '{"query":"next"}'}},
    ])
    source = tmp_path / "data" / "one.jsonl"
    output = tmp_path / "out" / "one.jsonl"
    write_jsonl(source, [row])
    original_bytes = source.read_bytes()
    quota = {"total_samples": 1} if sampling_unit == "samples" else {"total_gib": 0.001}
    source_total = 1 if sampling_unit == "samples" else 0.001
    config = write_config(tmp_path / "sampling.yaml", sampling_unit=sampling_unit,
                          tokenizer="tokenizer", mode="absolute", resume=True,
                          micro_workers=micro_workers, **quota,
                          sources=[{"input_path": "data/one.jsonl",
                                    "output_path": "out/one.jsonl",
                                    "source_total": source_total, "think": 0, "no_think": 100,
                                    "max_context_length": 512}])
    summary = data_sampling.run(config)
    saved = read_jsonl(output)[0]
    calls = saved["messages"][1]["tool_calls"]
    assert calls[0]["function"]["arguments"] == {"query": "Việt Nam", "options": {"limit": 2}}
    assert calls[1] == row["messages"][1]["tool_calls"][1]
    assert calls[2]["function"]["arguments"] == {}
    assert saved["messages"][3]["function_call"]["arguments"] == {"query": "next"}
    assert saved["messages"][2] == row["messages"][2]
    assert saved["tools"] == row["tools"]
    assert source.read_bytes() == original_bytes
    assert summary["sources"][0]["chat_template_errors"] == 0
    assert summary["sampled_total"] == 1
    assert summary["sampled_bytes"] == output.stat().st_size
    assert summary["sources"][0]["sampled_bytes"]["no_think"] == output.stat().st_size
    reloaded = AutoTokenizer.from_pretrained(str(tmp_path / "tokenizer"))
    tokens = reloaded.apply_chat_template(saved["messages"], tools=saved["tools"],
                                          tokenize=True, add_generation_prompt=False)
    assert summary["context_length"]["max"] == len(tokens)
    if sampling_unit == "gib":
        assert summary["sources"][0]["eligible_bytes"]["no_think"] == output.stat().st_size
    resumed = data_sampling.run(config)
    assert resumed["resumed_sources"] == 1


def test_invalid_tool_arguments_are_skipped_without_loading_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setattr(data_sampling.AutoTokenizer, "from_pretrained",
                        lambda name: pytest.fail("tokenizer should not load"))
    rows = []
    for arguments in ('{bad json}', '', '[]', 'null', '"text"', [], None):
        row = sample("bad arguments")
        row["messages"][-1]["tool_calls"] = [{"type": "function", "function": {
            "name": "search", "arguments": arguments}}]
        rows.append(row)
    good = sample("good arguments")
    good["messages"][-1]["tool_calls"] = [{"type": "function", "function": {
        "name": "search", "arguments": '{"query":"ok"}'}}]
    write_jsonl(tmp_path / "data" / "one.jsonl", rows + [good])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=1,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 1, "think": 0, "no_think": 100}])
    summary = data_sampling.run(config)
    saved = read_jsonl(tmp_path / "out" / "one.jsonl")
    assert len(saved) == 1
    assert saved[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {"query": "ok"}
    assert summary["sources"][0]["invalid_sample_errors"] == len(rows)
    assert summary["sources"][0]["chat_template_errors"] == 0


def test_resume_resamples_old_output_with_string_tool_arguments(tmp_path):
    row = sample("call")
    row["messages"][-1]["tool_calls"] = [{"type": "function", "function": {
        "name": "search", "arguments": '{"query":"ok"}'}}]
    write_jsonl(tmp_path / "data" / "one.jsonl", [row])
    output = tmp_path / "out" / "one.jsonl"
    write_jsonl(output, [row])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=1,
                          resume=True,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 1, "think": 0, "no_think": 100}])
    summary = data_sampling.run(config)
    assert summary["resumed_sources"] == 0
    assert read_jsonl(output)[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {
        "query": "ok"
    }


@pytest.mark.parametrize("mode,source_total", [("absolute", 5), ("percentage", 50)])
def test_explicit_natural_distribution_can_mix_with_fixed_and_resume(tmp_path, mode, source_total):
    write_jsonl(tmp_path / "data" / "natural.jsonl",
                [sample(f"plain {index}") for index in range(8)] +
                [sample(f"reason {index} </think>") for index in range(2)])
    write_jsonl(tmp_path / "data" / "fixed.jsonl",
                [sample(f"plain {index}") for index in range(5)] +
                [sample(f"reason {index} </think>") for index in range(5)])
    config = write_config(tmp_path / "sampling.yaml", mode=mode, total_samples=10,
                          resume=True, global_workers=2, sources=[
                              {"input_path": "data/natural.jsonl", "output_path": "out/natural.jsonl",
                               "source_total": source_total, "distribution": "natural"},
                              {"input_path": "data/fixed.jsonl", "output_path": "out/fixed.jsonl",
                               "source_total": source_total, "think": 50, "no_think": 50},
                          ])
    summary = data_sampling.run(config)
    natural, fixed = summary["sources"]
    assert summary["sampled_total"] == 10
    assert natural["distribution"] == "natural"
    assert natural["sampled"] == {"no_think": 4, "think": 1}
    assert natural["requested_sample_counts"] == natural["sampled"]
    assert natural["ratio_fallback_used"] is False
    assert fixed["sampled"] == {"no_think": 3, "think": 2}
    output = tmp_path / "out" / "natural.jsonl"
    timestamp = output.stat().st_mtime_ns
    resumed = data_sampling.run(config)
    assert resumed["resumed_sources"] == 2
    assert output.stat().st_mtime_ns == timestamp
    assert resumed["sources"][0]["sampled"] == natural["sampled"]


def test_explicit_natural_distribution_is_measured_after_filtering(tmp_path, monkeypatch):
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(len(messages[-1]["content"].split())))

    monkeypatch.setattr(data_sampling.AutoTokenizer, "from_pretrained",
                        lambda name: FakeTokenizer())
    rows = [sample("this row is too long") for _ in range(6)] + [
        sample("plain one"), sample("plain two"), sample("reason one </think>"),
        sample("reason two </think>"), sample("invalid tools", tools="invalid")]
    write_jsonl(tmp_path / "data" / "one.jsonl", rows)
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=2,
                          tokenizer="fake-tokenizer", sources=[
                              {"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                               "source_total": 2, "distribution": "natural", "max_context_length": 3}
                          ])
    summary = data_sampling.run(config)
    assert summary["sources"][0]["eligible"] == {"no_think": 2, "think": 2}
    assert summary["sources"][0]["sampled"] == {"no_think": 1, "think": 1}
    assert summary["sources"][0]["invalid_sample_errors"] == 1


def test_explicit_natural_gib_distribution_uses_bytes_and_checkpoint_resume(tmp_path, monkeypatch):
    rows = [sample(f"plain {index}") for index in range(20)] + [
        sample("reason " + "x" * 1000 + " </think>") for _ in range(5)]
    write_jsonl(tmp_path / "data" / "one.jsonl", rows)
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", sampling_unit="gib",
                          total_gib=2000 / data_sampling.GIB, resume=True, sources=[
                              {"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                               "source_total": 2000 / data_sampling.GIB, "distribution": "natural"}
                          ])
    summary = data_sampling.run(config)
    source = summary["sources"][0]
    natural_think_share = (source["eligible_bytes"]["think"] /
                          sum(source["eligible_bytes"].values()))
    assert source["requested_sample_bytes"]["think"] / 2000 == pytest.approx(
        natural_think_share, abs=1 / 2000
    )
    assert natural_think_share > 0.6  # Thinking is only 20% of the rows.
    assert source["ratio_fallback_used"] is False
    assert summary["sampled_bytes"] == (tmp_path / "out" / "one.jsonl").stat().st_size
    monkeypatch.setattr(data_sampling, "count_source",
                        lambda *args: pytest.fail("resume should reuse the checkpoint"))
    resumed = data_sampling.run(config)
    assert resumed["resumed_sources"] == 1
    assert resumed["sources"][0]["requested_sample_bytes"] == source["requested_sample_bytes"]


@pytest.mark.parametrize("unit", ["samples", "gib"])
def test_explicit_natural_distribution_with_no_eligible_rows_reports_shortfall(tmp_path, unit):
    source = tmp_path / "data" / "empty.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text("{invalid JSON}\n", encoding="utf-8")
    quota = {"total_samples": 5} if unit == "samples" else {"total_gib": 500 / data_sampling.GIB}
    config = write_config(tmp_path / "sampling.yaml", mode="percentage", sampling_unit=unit,
                          **quota, sources=[
                              {"input_path": "data/empty.jsonl", "output_path": "out/empty.jsonl",
                               "source_total": 100, "distribution": "natural"}
                          ])
    summary = data_sampling.run(config)
    assert summary["sampled_total"] == 0
    assert summary["sources"][0]["invalid_sample_errors"] == 1
    assert summary["shortfall" if unit == "samples" else "shortfall_bytes"] == (
        5 if unit == "samples" else 500
    )


@pytest.mark.parametrize("distribution,extra,expected", [
    ("natural", {"think": 50, "no_think": 50}, "omit think and no_think"),
    ("unknown", {}, "distribution must be 'fixed' or 'natural'"),
    ("fixed", {}, "no_think is required"),
])
def test_invalid_distribution_configuration_fails_before_writing(
    tmp_path, distribution, extra, expected
):
    write_jsonl(tmp_path / "data" / "one.jsonl", [sample("plain")])
    config = write_config(tmp_path / "sampling.yaml", mode="absolute", total_samples=1,
                          sources=[{"input_path": "data/one.jsonl", "output_path": "out/one.jsonl",
                                    "source_total": 1, "distribution": distribution, **extra}])
    with pytest.raises(ValueError, match=expected):
        data_sampling.run(config)
    assert not (tmp_path / "out").exists()
