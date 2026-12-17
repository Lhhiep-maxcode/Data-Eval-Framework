import json

import pytest

import data_excluding


def write_lines(path, lines, final_newline=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = b"\n".join(json.dumps({"value": value}).encode() for value in lines)
    path.write_bytes(content + (b"\n" if final_newline else b""))


def read_values(path):
    return [json.loads(line)["value"] for line in path.read_bytes().splitlines()]


def test_excludes_one_copy_per_sampled_row_across_globs_and_preserves_order(tmp_path):
    write_lines(tmp_path / "original" / "a.jsonl", ["A", "DUP", "B"])
    write_lines(tmp_path / "original" / "nested" / "b.jsonl",
                ["DUP", "C", "DUP", "D"], final_newline=False)
    write_lines(tmp_path / "sampled" / "a.jsonl", ["DUP", "B"])
    write_lines(tmp_path / "sampled" / "nested" / "b.jsonl", ["DUP", "MISSING"])
    output = tmp_path / "remaining"

    summary = data_excluding.run(str(tmp_path / "original" / "**" / "*.jsonl"),
                                 str(tmp_path / "sampled" / "**" / "*.jsonl"),
                                 output, workers=2)

    assert read_values(output / "a.jsonl") == ["A"]
    assert read_values(output / "nested" / "b.jsonl") == ["C", "DUP", "D"]
    assert summary["original_rows"] == 7
    assert summary["sampled_rows"] == 4
    assert summary["removed_rows"] == 3
    assert summary["remaining_rows"] == 4
    assert summary["unmatched_sampled_rows"] == 1
    assert json.loads((tmp_path / "remaining.summary.json").read_text()) == summary
    rerun = data_excluding.run(str(tmp_path / "original" / "**" / "*.jsonl"),
                               str(tmp_path / "sampled" / "**" / "*.jsonl"),
                               output, workers=2)
    assert rerun == summary
    assert read_values(output / "nested" / "b.jsonl") == ["C", "DUP", "D"]


def test_remove_all_matching_copies(tmp_path):
    write_lines(tmp_path / "original.jsonl", ["DUP", "KEEP", "DUP"])
    write_lines(tmp_path / "sampled.jsonl", ["DUP"])
    output = tmp_path / "remaining"

    summary = data_excluding.run(str(tmp_path / "original.jsonl"),
                                 str(tmp_path / "sampled.jsonl"),
                                 output, workers=2, remove_all_matches=True)

    assert read_values(output / "original.jsonl") == ["KEEP"]
    assert summary["removed_rows"] == 2
    assert summary["unmatched_sampled_rows"] == 0


def test_large_single_file_is_split_across_workers(tmp_path):
    original = tmp_path / "original.jsonl"
    sampled = tmp_path / "sampled.jsonl"
    write_lines(original, [index % 50 for index in range(1000)])
    write_lines(sampled, list(range(50)) * 5)
    output = tmp_path / "remaining"

    summary = data_excluding.run(str(original), str(sampled), output, workers=4)

    assert read_values(output / "original.jsonl") == [index % 50 for index in range(250, 1000)]
    assert summary["removed_rows"] == 250
    assert summary["remaining_rows"] == 750


def test_output_cannot_overwrite_input(tmp_path):
    original = tmp_path / "original.jsonl"
    sampled = tmp_path / "sampled.jsonl"
    write_lines(original, ["KEEP"])
    write_lines(sampled, ["OTHER"])
    before = original.read_bytes()

    with pytest.raises(ValueError, match="output is not a directory"):
        data_excluding.run(str(original), str(sampled), original, workers=1)

    assert original.read_bytes() == before


def test_empty_remaining_file_keeps_original_structure(tmp_path):
    original = tmp_path / "original" / "nested" / "all_sampled.jsonl"
    sampled = tmp_path / "sampled" / "selected.jsonl"
    write_lines(original, ["ONLY"])
    write_lines(sampled, ["ONLY"])
    output = tmp_path / "remaining"

    summary = data_excluding.run(str(tmp_path / "original" / "**" / "*.jsonl"),
                                 str(sampled), output, workers=2)

    assert (output / "nested" / "all_sampled.jsonl").read_bytes() == b""
    assert summary["output_files"] == 1
    assert summary["remaining_rows"] == 0
