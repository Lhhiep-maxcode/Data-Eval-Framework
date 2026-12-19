"""Write the original JSONL rows that were not selected in sampled JSONL files."""

import argparse
import glob
import hashlib
import heapq
import json
import logging
import math
import os
import struct
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from tqdm import tqdm


RECORD = struct.Struct("<QQ32s")  # input file index, byte offset, row digest
DIGEST_SIZE = 32
RECORD_DTYPE = np.dtype([("file", "<u8"), ("offset", "<u8"), ("digest", "S32")])
_PROGRESS_ROWS = None
_PROGRESS_BYTES = None


def init_progress(rows, byte_count):
    global _PROGRESS_ROWS, _PROGRESS_BYTES
    _PROGRESS_ROWS = rows
    _PROGRESS_BYTES = byte_count


def report_progress(rows=0, byte_count=0):
    if rows:
        with _PROGRESS_ROWS.get_lock():
            _PROGRESS_ROWS.value += rows
    if byte_count:
        with _PROGRESS_BYTES.get_lock():
            _PROGRESS_BYTES.value += byte_count


def reset_progress(rows, byte_count):
    with rows.get_lock():
        rows.value = 0
    with byte_count.get_lock():
        byte_count.value = 0


def monitor_futures(futures, label, total, counter, unit, logger, interval):
    started = time.monotonic()
    last_log = started
    last_value = 0
    results = []
    pending = set(futures)
    logger.info("%s started: %d %s", label, total, unit)
    with tqdm(total=total, desc=label, unit=unit, unit_scale=(unit == "B")) as bar:
        while pending:
            done, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                results.append(future.result())
            value = counter.value
            bar.update(max(0, value - last_value))
            last_value = value
            now = time.monotonic()
            if now - last_log >= interval:
                logger.info("%s progress: %d/%d %s (%.1f%%), %.1f %s/s, "
                            "%d/%d tasks finished",
                            label, value, total, unit,
                            100 * value / total if total else 100,
                            value / max(now - started, 0.001), unit,
                            len(futures) - len(pending), len(futures))
                last_log = now
    value = counter.value
    if value != last_value:
        bar.update(max(0, value - last_value))
    logger.info("%s finished: %d/%d %s in %.1fs", label, value, total, unit,
                time.monotonic() - started)
    return results


def create_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.Logger("data_excluding", level=logging.INFO)
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger, handler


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
    pending_rows = 0
    pending_bytes = 0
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
                    pending_bytes += len(line)
                    if not line.strip():
                        if pending_bytes >= 8 * 1024 * 1024:
                            report_progress(pending_rows, pending_bytes)
                            pending_rows = pending_bytes = 0
                        continue
                    digest = line_digest(line)
                    partition = int.from_bytes(digest[:4], "little") % partitions
                    if stage == "sampled":
                        outputs[partition].write(digest)
                    else:
                        outputs[partition].write(RECORD.pack(file_index, offset, digest))
                    rows += 1
                    pending_rows += 1
                    if pending_rows >= 8192 or pending_bytes >= 8 * 1024 * 1024:
                        report_progress(pending_rows, pending_bytes)
                        pending_rows = pending_bytes = 0
    report_progress(pending_rows, pending_bytes)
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
    sampled_paths = [shard_path(temp_dir, "sampled", task_index, partition)
                     for task_index in range(sampled_tasks)]
    original_paths = [shard_path(temp_dir, "original", task_index, partition)
                      for task_index in range(original_tasks)]
    for path, width in [(path, DIGEST_SIZE) for path in sampled_paths] + [
        (path, RECORD.size) for path in original_paths
    ]:
        if path.stat().st_size % width:
            raise ValueError(f"temporary shard has a truncated record: {path}")

    sampled_parts = []
    sampled_total = 0
    for path in sampled_paths:
        part = np.fromfile(path, dtype="S32")
        sampled_parts.append(part)
        sampled_total += len(part)
        report_progress(rows=len(part))
    sampled = (np.concatenate(sampled_parts) if sampled_parts else
               np.empty(0, dtype="S32"))
    del sampled_parts
    unique, quotas = np.unique(sampled, return_counts=True)
    del sampled

    original_parts = []
    for path in original_paths:
        part = np.fromfile(path, dtype=RECORD_DTYPE)
        original_parts.append(part)
        report_progress(rows=len(part))
    original = (np.concatenate(original_parts) if original_parts else
                np.empty(0, dtype=RECORD_DTYPE))
    del original_parts
    original_total = len(original)
    removed_mask = np.zeros(original_total, dtype=bool)
    if len(unique) and original_total:
        order = np.argsort(original["digest"], kind="stable")
        sorted_digests = original["digest"][order]
        positions = np.searchsorted(unique, sorted_digests)
        in_range = positions < len(unique)
        matched = np.zeros(original_total, dtype=bool)
        matched[in_range] = (unique[positions[in_range]] == sorted_digests[in_range])
        if remove_all_matches:
            removed_sorted = matched
            found = np.zeros(len(unique), dtype=bool)
            found[positions[matched]] = True
            unmatched = int(quotas[~found].sum())
        else:
            group_start = np.empty(original_total, dtype=bool)
            group_start[0] = True
            group_start[1:] = sorted_digests[1:] != sorted_digests[:-1]
            first = np.maximum.accumulate(
                np.where(group_start, np.arange(original_total), 0)
            )
            ranks = np.arange(original_total) - first
            removed_sorted = np.zeros(original_total, dtype=bool)
            removed_sorted[matched] = ranks[matched] < quotas[positions[matched]]
            unmatched = sampled_total - int(removed_sorted.sum())
        removed_mask[order[removed_sorted]] = True
    else:
        unmatched = sampled_total

    removed = int(removed_mask.sum())
    remaining = original_total - removed
    output_path = Path(temp_dir) / f"removed_{partition}.bin"
    original[removed_mask].tofile(output_path)
    report_progress(rows=original_total)
    return remaining, removed, unmatched


def write_remaining_files(partitions, temp_dir, staging_dir, original_files,
                          relative_paths, expected_rows, logger, interval):
    total_bytes = sum(path.stat().st_size for path in original_files)
    processed_bytes = 0
    started = time.monotonic()
    last_log = started

    def advance(amount, progress):
        nonlocal processed_bytes, last_log
        processed_bytes += amount
        progress.update(amount)
        now = time.monotonic()
        if now - last_log >= interval:
            logger.info("Writing remaining data progress: %d/%d bytes (%.1f%%), "
                        "%.1f MiB/s", processed_bytes, total_bytes,
                        100 * processed_bytes / total_bytes if total_bytes else 100,
                        processed_bytes / max(now - started, 0.001) / 1048576)
            last_log = now

    def copy_exact(source, output, amount, progress):
        while amount:
            block = source.read(min(amount, 4 * 1024 * 1024))
            if not block:
                raise ValueError("original file changed during exclusion")
            output.write(block)
            amount -= len(block)
            advance(len(block), progress)

    staging_dir.mkdir()
    for relative in relative_paths:
        staged = staging_dir / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.touch()
    with ExitStack() as stack:
        sources = [stack.enter_context(
            (Path(temp_dir) / f"removed_{part}.bin").open("rb")
        ) for part in range(partitions)]
        queue = []
        for partition, source in enumerate(sources):
            record = read_record(source)
            if record:
                file_index, offset, digest = record
                heapq.heappush(queue, (file_index, offset, partition, digest))
        with tqdm(total=total_bytes, desc="Writing remaining data", unit="B",
                  unit_scale=True) as progress:
            for file_index, original_path in enumerate(original_files):
                staged_path = staging_dir / relative_paths[file_index]
                with original_path.open("rb") as original, staged_path.open("wb") as output:
                    position = 0
                    while queue and queue[0][0] == file_index:
                        _, offset, partition, digest = heapq.heappop(queue)
                        if offset < position:
                            raise ValueError(f"overlapping removed rows in {original_path}")
                        copy_exact(original, output, offset - position, progress)
                        line = original.readline()
                        if line_digest(line) != digest:
                            raise ValueError(f"original file changed during exclusion: "
                                             f"{original_path}")
                        position = original.tell()
                        advance(len(line), progress)
                        record = read_record(sources[partition])
                        if record:
                            next_file_index, next_offset, next_digest = record
                            heapq.heappush(queue, (next_file_index, next_offset, partition,
                                                   next_digest))
                    while block := original.read(4 * 1024 * 1024):
                        output.write(block)
                        advance(len(block), progress)
            if queue:
                raise ValueError("removed row index contains an unknown original file")
    if processed_bytes != total_bytes:
        raise ValueError("original files changed during exclusion")
    logger.info("Writing remaining data finished: %d bytes, %d remaining rows in %.1fs",
                processed_bytes, expected_rows, time.monotonic() - started)
    return expected_rows


def execute_exclusion(original_files, sampled_files, relative_paths, output_dir,
                      workers, remove_all_matches, logger, interval, temp_parent):
    original_stats = [(path.stat().st_size, path.stat().st_mtime_ns)
                      for path in original_files]
    task_count = min(workers * 2, 32)
    sampled_tasks = make_tasks(sampled_files, task_count)
    original_tasks = make_tasks(original_files, task_count)
    partitions = min(64, max(8, workers * 4))
    context = get_context("spawn")
    progress_rows = context.Value("Q", 0)
    progress_bytes = context.Value("Q", 0)
    stage_counts = {}
    with tempfile.TemporaryDirectory(prefix=".data_excluding_index_",
                                     dir=temp_parent) as temp_dir:
        with tempfile.TemporaryDirectory(prefix=".data_excluding_output_",
                                         dir=output_dir.parent) as staging_parent:
            with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                     initializer=init_progress,
                                     initargs=(progress_rows, progress_bytes)) as executor:
                for stage, tasks, files in (("sampled", sampled_tasks, sampled_files),
                                            ("original", original_tasks, original_files)):
                    reset_progress(progress_rows, progress_bytes)
                    futures = [executor.submit(partition_task, stage, index, pieces,
                                               partitions, temp_dir)
                               for index, pieces in enumerate(tasks)]
                    results = monitor_futures(futures, f"Indexing {stage} data",
                                              sum(path.stat().st_size for path in files),
                                              progress_bytes, "B", logger, interval)
                    stage_counts[stage] = sum(results)

                reset_progress(progress_rows, progress_bytes)
                futures = [executor.submit(subtract_partition, part, len(sampled_tasks),
                                           len(original_tasks), temp_dir, remove_all_matches)
                           for part in range(partitions)]
                results = monitor_futures(
                    futures, "Excluding sampled rows",
                    stage_counts["sampled"] + 2 * stage_counts["original"],
                    progress_rows, "step", logger, interval
                )
                remaining = sum(result[0] for result in results)
                removed = sum(result[1] for result in results)
                unmatched = sum(result[2] for result in results)

            staging_dir = Path(staging_parent) / "output"
            written = write_remaining_files(partitions, temp_dir, staging_dir,
                                            original_files, relative_paths, remaining,
                                            logger, interval)
            if written != remaining or removed + remaining != stage_counts["original"]:
                raise ValueError("row counts changed while excluding sampled data")
            if any((path.stat().st_size, path.stat().st_mtime_ns) != stats
                   for path, stats in zip(original_files, original_stats)):
                raise ValueError("original files changed during exclusion")
            output_dir.mkdir(parents=True, exist_ok=True)
            for relative in relative_paths:
                target = output_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging_dir / relative, target)
    return stage_counts, remaining, removed, unmatched, partitions


def run(original_pattern, sampled_pattern, output_dir, workers=None,
        summary_path=None, remove_all_matches=False, log_path=None,
        log_interval_seconds=30, temp_dir=None):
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
    log_path = (output_dir.with_name(output_dir.name + ".log") if log_path is None
                else Path(log_path).expanduser().resolve())
    if (isinstance(log_interval_seconds, bool) or
            not isinstance(log_interval_seconds, (int, float)) or
            not math.isfinite(log_interval_seconds) or log_interval_seconds <= 0):
        raise ValueError("log_interval_seconds must be a positive number")
    inputs = set(original_files + sampled_files)
    output_targets = {output_dir / relative for relative in relative_paths}
    if (output_targets & inputs or summary_path in inputs or summary_path in output_targets or
            log_path in inputs or log_path in output_targets or log_path == summary_path):
        raise ValueError("output, summary, and log paths must be different from all input files")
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
    if log_path.exists() and not log_path.is_file():
        raise ValueError(f"log is not a file: {log_path}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_parent = (output_dir.parent if temp_dir is None else
                   Path(temp_dir).expanduser().resolve())
    temp_parent.mkdir(parents=True, exist_ok=True)
    logger, handler = create_logger(log_path)
    print(f"Progress log: {log_path}", flush=True)
    try:
        logger.info("Run started: %d original files, %d sampled files, %d workers, "
                    "output=%s, temp=%s", len(original_files), len(sampled_files), workers,
                    output_dir, temp_parent)
        stage_counts, remaining, removed, unmatched, partitions = execute_exclusion(
            original_files, sampled_files, relative_paths, output_dir, workers,
            remove_all_matches, logger, log_interval_seconds, temp_parent
        )
        summary = {
            "original_files": len(original_files), "sampled_files": len(sampled_files),
            "original_rows": stage_counts["original"], "sampled_rows": stage_counts["sampled"],
            "removed_rows": removed, "remaining_rows": remaining,
            "unmatched_sampled_rows": unmatched,
            "matching": "all_copies" if remove_all_matches else "one_copy_per_sampled_row",
            "workers": workers, "partitions": partitions, "original_root": str(root),
            "output_dir": str(output_dir), "output_files": len(original_files),
            "log_path": str(log_path), "temp_dir": str(temp_parent),
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        logger.info("Run completed: %d original, %d sampled, %d removed, %d remaining, "
                    "%d unmatched sampled rows; summary=%s", stage_counts["original"],
                    stage_counts["sampled"], removed, remaining, unmatched, summary_path)
        return summary
    except Exception:
        logger.exception("Run failed")
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, help="Original JSONL path or quoted glob")
    parser.add_argument("--sampled", required=True, help="Sampled JSONL path or quoted glob")
    parser.add_argument("--output-dir", "--output", dest="output_dir", required=True,
                        help="Folder for remaining JSONL files, mirroring the original paths")
    parser.add_argument("--summary", help="Summary JSON path (default: beside output folder)")
    parser.add_argument("--log-path", help="Progress log path (default: beside output folder)")
    parser.add_argument("--log-interval-seconds", type=float, default=30,
                        help="Seconds between progress log entries (default: 30)")
    parser.add_argument("--temp-dir", help="Directory for temporary hash indexes; use fast local scratch")
    parser.add_argument("--workers", type=int, help="Worker processes (default: up to 8)")
    parser.add_argument("--remove-all-matches", action="store_true",
                        help="Remove every original copy of a sampled row")
    args = parser.parse_args(argv)
    try:
        summary = run(args.original, args.sampled, args.output_dir, args.workers,
                      args.summary, args.remove_all_matches, args.log_path,
                      args.log_interval_seconds, args.temp_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
