"""Write the original JSONL rows that were not selected in sampled JSONL files."""

import argparse
import glob
import hashlib
import heapq
import json
import math
import os
import struct
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

from tqdm import tqdm


RECORD = struct.Struct("<QQ32s")  # input file index, byte offset, row digest
DIGEST_SIZE = 32


def matching_files(pattern):
    path = Path(pattern).expanduser()
    if path.is_dir():
        matches = path.rglob("*.jsonl")
    else:
        matches = (Path(name) for name in glob.glob(str(path), recursive=True))
    files = sorted({match.resolve() for match in matches
                    if match.is_file() and match.suffix.lower() == ".jsonl"}, key=str)
    if not files:
        raise ValueError(f"no JSONL files matched: {pattern}")
    return files


def original_root(pattern):
    path = Path(pattern).expanduser()
    if path.is_file():
        return path.parent.resolve()
    if path.is_dir():
        return path.resolve()
    fixed_parts = []
    for part in path.parts:
        if glob.has_magic(part):
            break
        fixed_parts.append(part)
    return (Path(*fixed_parts) if fixed_parts else Path(".")).resolve()


def line_digest(line):
    # The sampler preserves row text, but may normalize the final newline.
    return hashlib.sha256(line.removesuffix(b"\n").removesuffix(b"\r")).digest()


def make_tasks(files, desired_tasks):
    """Split large files and group small files into ordered processing tasks."""
    total_bytes = sum(path.stat().st_size for path in files)
    target_bytes = max(1, math.ceil(total_bytes / desired_tasks))
    pieces = []
    for file_index, path in enumerate(files):
        size = path.stat().st_size
        count = max(1, math.ceil(size / target_bytes))
        for part in range(count):
            pieces.append((file_index, str(path), size * part // count,
                           size * (part + 1) // count))
    tasks = []
    current = []
    current_bytes = 0
    for piece in pieces:
        if current and current_bytes >= target_bytes and len(tasks) < desired_tasks - 1:
            tasks.append(current)
            current = []
            current_bytes = 0
        current.append(piece)
        current_bytes += piece[3] - piece[2]
    if current:
        tasks.append(current)
    return tasks


def shard_path(temp_dir, stage, task_index, partition):
    return Path(temp_dir) / f"{stage}_{task_index}_{partition}.bin"


def partition_task(stage, task_index, pieces, partitions, temp_dir):
    rows = 0
    with ExitStack() as stack:
        outputs = [stack.enter_context(shard_path(temp_dir, stage, task_index, part).open("wb"))
                   for part in range(partitions)]
        for file_index, filename, start, end in pieces:
            with open(filename, "rb") as source:
                if start:
                    source.seek(start - 1)
                    if source.read(1) != b"\n":
                        source.readline()
                while source.tell() < end:
                    offset = source.tell()
                    line = source.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    digest = line_digest(line)
                    partition = int.from_bytes(digest[:4], "little") % partitions
                    if stage == "sampled":
                        outputs[partition].write(digest)
                    else:
                        outputs[partition].write(RECORD.pack(file_index, offset, digest))
                    rows += 1
    return rows


def read_record(handle):
    data = handle.read(RECORD.size)
    if not data:
        return None
    if len(data) != RECORD.size:
        raise ValueError("temporary original shard has a truncated record")
    return RECORD.unpack(data)


def subtract_partition(partition, sampled_tasks, original_tasks, temp_dir,
                       remove_all_matches):
    sampled_counts = Counter()
    for task_index in range(sampled_tasks):
        with shard_path(temp_dir, "sampled", task_index, partition).open("rb") as source:
            while block := source.read(DIGEST_SIZE * 8192):
                for offset in range(0, len(block), DIGEST_SIZE):
                    sampled_counts[block[offset:offset + DIGEST_SIZE]] += 1

    found = set() if remove_all_matches else None
    removed = 0
    remaining = 0
    output_path = Path(temp_dir) / f"remaining_{partition}.bin"
    with output_path.open("wb") as output:
        for task_index in range(original_tasks):
            with shard_path(temp_dir, "original", task_index, partition).open("rb") as source:
                while record := read_record(source):
                    file_index, offset, digest = record
                    if sampled_counts[digest]:
                        removed += 1
                        if remove_all_matches:
                            found.add(digest)
                        else:
                            sampled_counts[digest] -= 1
                    else:
                        output.write(RECORD.pack(file_index, offset, digest))
                        remaining += 1
    unmatched = (sum(count for digest, count in sampled_counts.items()
                     if digest not in found) if remove_all_matches else
                 sum(sampled_counts.values()))
    return remaining, removed, unmatched


def merge_remaining(partitions, temp_dir, staging_dir, original_files,
                    relative_paths, expected_rows):
    written = 0
    staging_dir.mkdir()
    for relative in relative_paths:
        staged = staging_dir / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.touch()
    with ExitStack() as stack:
        sources = [stack.enter_context(
            (Path(temp_dir) / f"remaining_{part}.bin").open("rb")
        ) for part in range(partitions)]
        queue = []
        for partition, source in enumerate(sources):
            record = read_record(source)
            if record:
                file_index, offset, digest = record
                heapq.heappush(queue, (file_index, offset, partition, digest))
        current_file_index = None
        current_file = None
        current_output = None
        with tqdm(total=expected_rows, desc="Writing remaining rows", unit="row") as progress:
            while queue:
                file_index, offset, partition, digest = heapq.heappop(queue)
                if current_file_index != file_index:
                    if current_file is not None:
                        current_file.close()
                        current_output.close()
                    current_file = stack.enter_context(open(original_files[file_index], "rb"))
                    current_output = stack.enter_context(
                        (staging_dir / relative_paths[file_index]).open("wb")
                    )
                    current_file_index = file_index
                if current_file.tell() != offset:
                    current_file.seek(offset)
                line = current_file.readline()
                if line_digest(line) != digest:
                    raise ValueError(f"original file changed during exclusion: "
                                     f"{original_files[file_index]}")
                current_output.write(line if line.endswith(b"\n") else line + b"\n")
                written += 1
                progress.update(1)
                record = read_record(sources[partition])
                if record:
                    next_file_index, next_offset, next_digest = record
                    heapq.heappush(queue, (next_file_index, next_offset, partition,
                                           next_digest))
        if current_file is not None:
            current_file.close()
            current_output.close()
    return written


def run(original_pattern, sampled_pattern, output_dir, workers=None,
        summary_path=None, remove_all_matches=False):
    workers = min(os.cpu_count() or 1, 8) if workers is None else workers
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    original_files = matching_files(original_pattern)
    sampled_files = matching_files(sampled_pattern)
    root = original_root(original_pattern)
    try:
        relative_paths = [path.relative_to(root) for path in original_files]
    except ValueError as exc:
        raise ValueError("matched original file is outside the fixed original path prefix") from exc
    output_dir = Path(output_dir).expanduser().resolve()
    original_path = Path(original_pattern).expanduser()
    if (original_path.is_dir() or glob.has_magic(str(original_path))) and (
        output_dir == root or root in output_dir.parents
    ):
        raise ValueError("output directory must be outside the original path root")
    sampled_path = Path(sampled_pattern).expanduser()
    sampled_root = original_root(sampled_pattern)
    if (sampled_path.is_dir() or glob.has_magic(str(sampled_path))) and (
        output_dir == sampled_root or sampled_root in output_dir.parents
    ):
        raise ValueError("output directory must be outside the sampled path root")
    summary_path = (output_dir.with_name(output_dir.name + ".summary.json")
                    if summary_path is None
                    else Path(summary_path).expanduser().resolve())
    inputs = set(original_files + sampled_files)
    output_targets = {output_dir / relative for relative in relative_paths}
    if output_targets & inputs or summary_path in inputs or summary_path in output_targets:
        raise ValueError("output and summary paths must be different from all input files")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"output is not a directory: {output_dir}")
    if output_dir.exists():
        extra_files = [path for path in output_dir.rglob("*.jsonl")
                       if path.resolve() not in output_targets]
        if extra_files:
            raise ValueError(f"output directory contains an unrelated JSONL file: "
                             f"{extra_files[0]}")
        for target in output_targets:
            if target.exists() and not target.is_file():
                raise ValueError(f"output path is not a file: {target}")
    if summary_path.exists() and not summary_path.is_file():
        raise ValueError(f"summary is not a file: {summary_path}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    sampled_tasks = make_tasks(sampled_files, workers * 4)
    original_tasks = make_tasks(original_files, workers * 4)
    partitions = min(64, max(8, workers * 4))
    with tempfile.TemporaryDirectory(prefix=".data_excluding_", dir=output_dir.parent) as temp_dir:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=get_context("spawn")) as executor:
            stage_counts = {}
            for stage, tasks in (("sampled", sampled_tasks), ("original", original_tasks)):
                futures = [executor.submit(partition_task, stage, index, pieces,
                                           partitions, temp_dir)
                           for index, pieces in enumerate(tasks)]
                with tqdm(total=len(futures), desc=f"Indexing {stage} data",
                          unit="task") as progress:
                    stage_counts[stage] = 0
                    for future in as_completed(futures):
                        stage_counts[stage] += future.result()
                        progress.update(1)

            futures = [executor.submit(subtract_partition, part, len(sampled_tasks),
                                       len(original_tasks), temp_dir, remove_all_matches)
                       for part in range(partitions)]
            remaining = removed = unmatched = 0
            with tqdm(total=partitions, desc="Excluding sampled rows", unit="shard") as progress:
                for future in as_completed(futures):
                    kept_count, removed_count, unmatched_count = future.result()
                    remaining += kept_count
                    removed += removed_count
                    unmatched += unmatched_count
                    progress.update(1)

        staging_dir = Path(temp_dir) / "output"
        written = merge_remaining(partitions, temp_dir, staging_dir,
                                  original_files, relative_paths, remaining)
        if written != remaining or removed + remaining != stage_counts["original"]:
            raise ValueError("row counts changed while excluding sampled data")
        if output_dir.exists():
            for relative in relative_paths:
                target = output_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging_dir / relative, target)
        else:
            os.replace(staging_dir, output_dir)

    summary = {
        "original_files": len(original_files), "sampled_files": len(sampled_files),
        "original_rows": stage_counts["original"], "sampled_rows": stage_counts["sampled"],
        "removed_rows": removed, "remaining_rows": remaining,
        "unmatched_sampled_rows": unmatched,
        "matching": "all_copies" if remove_all_matches else "one_copy_per_sampled_row",
        "workers": workers, "original_root": str(root),
        "output_dir": str(output_dir), "output_files": len(original_files),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, help="Original JSONL path or quoted glob")
    parser.add_argument("--sampled", required=True, help="Sampled JSONL path or quoted glob")
    parser.add_argument("--output-dir", "--output", dest="output_dir", required=True,
                        help="Folder for remaining JSONL files, mirroring the original paths")
    parser.add_argument("--summary", help="Summary JSON path (default: beside output folder)")
    parser.add_argument("--workers", type=int, help="Worker processes (default: up to 8)")
    parser.add_argument("--remove-all-matches", action="store_true",
                        help="Remove every original copy of a sampled row")
    args = parser.parse_args(argv)
    try:
        summary = run(args.original, args.sampled, args.output_dir, args.workers,
                      args.summary, args.remove_all_matches)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
