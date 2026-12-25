"""Sample OpenAI-format JSONL files using quotas from a YAML configuration."""

import argparse
import glob
import hashlib
import json
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from multiprocessing import get_context
from pathlib import Path

import yaml
from tqdm import tqdm
from transformers import AutoTokenizer

from evaluate import classify_thinking, describe, save_histogram


BUCKETS = ("no_think", "think")
GIB = 1024 ** 3


class InvalidSampleError(ValueError):
    """One input row is malformed and cannot be sampled."""


class ChatTemplateError(InvalidSampleError):
    """The tokenizer could not render one conversation."""


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def resolve_path(value, config_dir, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty path")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else config_dir / path).resolve()


def source_files(pattern, config_dir):
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("each source needs a nonempty input_path")
    path = Path(pattern).expanduser()
    search = str(path if path.is_absolute() else config_dir / path)
    files = sorted({Path(match).resolve() for match in glob.glob(search, recursive=True)
                    if Path(match).is_file() and Path(match).suffix.lower() == ".jsonl"}, key=str)
    if not files:
        raise ValueError(f"no JSONL files matched source path: {pattern}")
    return files


def parse_percentage(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a percentage between 0 and 100")
    try:
        percentage = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a finite percentage") from exc
    if not percentage.is_finite() or not 0 <= percentage <= 100:
        raise ValueError(f"{name} must be a percentage between 0 and 100")
    return percentage


def parse_gib(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a nonnegative GiB number")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a finite GiB number") from exc
    if not amount.is_finite() or amount < 0 or (positive and amount == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} GiB number")
    return amount


def load_config(config_path):
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("sampling YAML must contain a mapping")
    config_dir = config_path.parent
    mode = raw.get("mode")
    if mode not in ("percentage", "absolute"):
        raise ValueError("mode must be 'percentage' or 'absolute'")
    sampling_unit = raw.get("sampling_unit", "samples")
    if sampling_unit not in ("samples", "gib"):
        raise ValueError("sampling_unit must be 'samples' or 'gib'")
    if sampling_unit == "samples":
        if "total_gib" in raw:
            raise ValueError("total_gib is only valid when sampling_unit is 'gib'")
        total = positive_integer(raw.get("total_samples"), "total_samples")
        total_gib = None
        total_bytes = None
    else:
        if "total_samples" in raw:
            raise ValueError("use total_gib instead of total_samples when sampling_unit is 'gib'")
        total_gib = parse_gib(raw.get("total_gib"), "total_gib", positive=True)
        total_bytes = int((total_gib * GIB).to_integral_value(rounding=ROUND_HALF_UP))
        if total_bytes < 1:
            raise ValueError("total_gib is too small to produce one byte")
        total = None
    if "output_dir" in raw or "root_paths" in raw:
        raise ValueError("output_dir and root_paths were replaced by sources[].output_path")
    summary_path = resolve_path(raw.get("summary_path", "sampling_summary.json"),
                                config_dir, "summary_path")
    log_path = resolve_path(raw.get("log_path", "sampling.log"), config_dir, "log_path")
    log_interval = raw.get("log_interval_seconds", 30)
    if (isinstance(log_interval, bool) or not isinstance(log_interval, (int, float))
            or not math.isfinite(log_interval) or log_interval <= 0):
        raise ValueError("log_interval_seconds must be a positive number")
    seed = raw.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if "workers" in raw:
        raise ValueError("workers was replaced by global_workers and micro_workers")
    global_workers = positive_integer(raw.get("global_workers", 1), "global_workers")
    micro_workers = positive_integer(raw.get("micro_workers", 1), "micro_workers")
    resume = raw.get("resume", False)
    if not isinstance(resume, bool):
        raise ValueError("resume must be true or false")

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("sources must be a nonempty list")
    sources = []
    all_files = set()
    output_paths = set()
    source_total_sum = Decimal(0) if mode == "percentage" or sampling_unit == "gib" else 0
    for source_index, item in enumerate(raw_sources):
        if not isinstance(item, dict):
            raise ValueError(f"sources[{source_index}] must be a mapping")
        if "path" in item:
            raise ValueError(f"sources[{source_index}].path was renamed to input_path")
        pattern = item.get("input_path")
        output_value = item.get("output_path")
        if isinstance(output_value, str) and glob.has_magic(output_value):
            raise ValueError(f"sources[{source_index}].output_path must be a JSONL file, not a glob")
        output_path = resolve_path(output_value, config_dir,
                                   f"sources[{source_index}].output_path")
        if output_path.suffix.lower() != ".jsonl":
            raise ValueError(f"sources[{source_index}].output_path must end in .jsonl")
        if output_path in output_paths:
            raise ValueError(f"two sources use the same output_path: {output_path}")
        output_paths.add(output_path)
        minimum = item.get("min_context_length", -1)
        maximum = item.get("max_context_length", -1)
        for name, value in (("min_context_length", minimum), ("max_context_length", maximum)):
            if isinstance(value, bool) or not isinstance(value, int) or value < -1:
                raise ValueError(f"sources[{source_index}].{name} must be -1 or a nonnegative integer")
        if minimum != -1 and maximum != -1 and minimum > maximum:
            raise ValueError(f"sources[{source_index}] has min_context_length above max_context_length")
        total_name = f"sources[{source_index}].source_total"
        if "source_total" not in item:
            raise ValueError(f"{total_name} is required")
        source_total = (parse_percentage(item["source_total"], total_name)
                        if mode == "percentage"
                        else (parse_gib(item["source_total"], total_name)
                              if sampling_unit == "gib" else
                              nonnegative_integer(item["source_total"], total_name)))
        source_total_sum += source_total
        distribution = item.get("distribution", "fixed")
        if distribution not in ("fixed", "natural"):
            raise ValueError(f"sources[{source_index}].distribution must be 'fixed' or 'natural'")
        quotas = {bucket: None for bucket in BUCKETS}
        if distribution == "natural":
            if any(bucket in item for bucket in BUCKETS):
                raise ValueError(f"sources[{source_index}]: omit think and no_think "
                                 "when distribution is 'natural'")
        else:
            for bucket in BUCKETS:
                name = f"sources[{source_index}].{bucket}"
                if bucket not in item:
                    raise ValueError(f"{name} is required")
                quotas[bucket] = parse_percentage(item[bucket], name)
        if distribution == "fixed" and sum(quotas.values()) != 100:
            raise ValueError(f"sources[{source_index}].think and no_think must sum to 100")

        files = source_files(pattern, config_dir)
        for file in files:
            if file in all_files:
                raise ValueError(f"source file matched more than once: {file}")
            all_files.add(file)
        sources.append({"input_path": pattern, "output_path": output_path,
                        "source_total": source_total,
                        "files": files, "quotas": quotas, "distribution": distribution,
                        "min_context_length": minimum, "max_context_length": maximum})

    for output_path in output_paths:
        if output_path in all_files:
            raise ValueError(f"output would overwrite an input file: {output_path}")
    if summary_path in all_files or summary_path in output_paths:
        raise ValueError(f"summary_path would overwrite a data file: {summary_path}")
    if log_path in all_files or log_path in output_paths or log_path in (summary_path, config_path):
        raise ValueError(f"log_path would overwrite a data or configuration file: {log_path}")
    expected = (Decimal(100) if mode == "percentage" else
                total_gib if sampling_unit == "gib" else total)
    if source_total_sum != expected:
        raise ValueError(f"sum of source_total values must equal {expected}, got {source_total_sum}")
    tokenizer_name = raw.get("tokenizer")
    needs_tokenizer = any(source["min_context_length"] != -1 or source["max_context_length"] != -1
                          for source in sources)
    if needs_tokenizer and (not isinstance(tokenizer_name, str) or not tokenizer_name.strip()):
        raise ValueError("tokenizer is required when any context length filter is enabled")
    if tokenizer_name is not None:
        if not isinstance(tokenizer_name, str) or not tokenizer_name.strip():
            raise ValueError("tokenizer must be a nonempty name or path")
        local_tokenizer = (config_dir / Path(tokenizer_name).expanduser()).resolve()
        if local_tokenizer.exists():
            tokenizer_name = str(local_tokenizer)
    context_plot_path = (summary_path.with_name("sampling_context_length.png")
                         if tokenizer_name else None)
    if context_plot_path == log_path:
        raise ValueError(f"log_path would overwrite the context plot: {log_path}")
    return {"mode": mode, "sampling_unit": sampling_unit,
            "total_samples": total, "total_gib": total_gib, "total_bytes": total_bytes,
            "summary_path": summary_path,
            "log_path": log_path, "log_interval_seconds": float(log_interval),
            "tokenizer": tokenizer_name, "context_plot_path": context_plot_path,
            "seed": seed,
            "resume": resume,
            "global_workers": global_workers, "micro_workers": micro_workers,
            "sources": sources}


def token_length(tokenizer, messages, tools, source_file, line_number):
    options = {"tokenize": True, "add_generation_prompt": False}
    if tools:
        options["tools"] = tools
    try:
        tokens = tokenizer.apply_chat_template(messages, **options)
        if isinstance(tokens, str):
            raise ValueError("chat template returned text instead of token IDs")
        return len(tokens)
    except Exception as exc:
        raise ChatTemplateError(
            f"{source_file} line {line_number}: chat template failed: {exc}"
        ) from exc


_WORKER_STATE = threading.local()


def init_worker(tokenizer_name):
    _WORKER_STATE.tokenizer = None
    _WORKER_STATE.tokenizer_name = tokenizer_name


def worker_tokenizer():
    if _WORKER_STATE.tokenizer is None:
        _WORKER_STATE.tokenizer = AutoTokenizer.from_pretrained(_WORKER_STATE.tokenizer_name)
    return _WORKER_STATE.tokenizer


def normalize_tool_arguments(messages, source_file, line_number):
    """Parse JSON argument strings into objects expected by chat templates."""
    changed = False
    for message_index, message in enumerate(messages):
        calls = message.get("tool_calls")
        if calls is None:
            calls = []
        if not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls):
            raise InvalidSampleError(
                f"{source_file} line {line_number}: messages[{message_index}].tool_calls "
                "must be a list of objects"
            )
        functions = [call["function"] for call in calls if "function" in call]
        if message.get("function_call") is not None:
            functions.append(message["function_call"])
        for function in functions:
            if not isinstance(function, dict):
                raise InvalidSampleError(
                    f"{source_file} line {line_number}: messages[{message_index}] "
                    "tool function must be an object"
                )
            if "arguments" not in function:
                continue
            arguments = function["arguments"]
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise InvalidSampleError(
                        f"{source_file} line {line_number}: messages[{message_index}] "
                        f"tool arguments contain invalid JSON: {exc}"
                    ) from exc
                changed = True
            if not isinstance(arguments, dict):
                raise InvalidSampleError(
                    f"{source_file} line {line_number}: messages[{message_index}] "
                    "tool arguments must be a JSON object"
                )
            function["arguments"] = arguments
    return changed


def row_bucket(source_file, line_number, line, minimum, maximum, measure_length=False):
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise InvalidSampleError(f"{source_file} line {line_number}: invalid JSON: {exc}") from exc
    if not isinstance(record, dict):
        raise InvalidSampleError(f"{source_file} line {line_number}: expected a JSON object")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages or not all(
        isinstance(message, dict) and isinstance(message.get("role"), str)
        for message in messages
    ):
        raise InvalidSampleError(
            f"{source_file} line {line_number}: expected nonempty OpenAI messages"
        )
    tools = record.get("tools", [])
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        raise InvalidSampleError(f"{source_file} line {line_number}: tools must be a list")
    changed = normalize_tool_arguments(messages, source_file, line_number)
    length = None
    if minimum != -1 or maximum != -1 or measure_length:
        length = token_length(worker_tokenizer(), messages, tools, source_file, line_number)
        if (minimum != -1 and length < minimum) or (maximum != -1 and length > maximum):
            return None
    bucket = "think" if classify_thinking(messages)["thinking"] else "no_think"
    output_line = json.dumps(record, ensure_ascii=False) + "\n" if changed else line
    return bucket, length, output_line


def output_row_bytes(line):
    return len(line.encode("utf-8")) + (0 if line.endswith("\n") else 1)


def input_chunks(source_index, source, stage, chunk_size=64):
    for source_file in source["files"]:
        chunk = []
        with source_file.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                chunk.append((line_number, line))
                if len(chunk) == chunk_size:
                    yield (stage, source_index, source_file, source["min_context_length"],
                           source["max_context_length"], chunk)
                    chunk = []
        if chunk:
            yield (stage, source_index, source_file, source["min_context_length"],
                   source["max_context_length"], chunk)


def process_chunk(task):
    stage, source_index, source_file, minimum, maximum, chunk = task
    counts = {"no_think": 0, "think": 0, "chat_template_errors": 0,
              "invalid_sample_errors": 0, "no_think_bytes": 0, "think_bytes": 0}
    rows = []
    for line_number, line in chunk:
        try:
            result = row_bucket(source_file, line_number, line, minimum, maximum,
                                stage == "lengths")
        except ChatTemplateError:
            if stage == "lengths":
                raise
            counts["chat_template_errors"] += 1
            continue
        except InvalidSampleError:
            if stage == "lengths":
                raise
            counts["invalid_sample_errors"] += 1
            continue
        if result is not None:
            bucket, length, output_line = result
            if stage == "count":
                counts[bucket] += 1
                counts[f"{bucket}_bytes"] += output_row_bytes(output_line)
            elif stage == "lengths":
                rows.append(length)
            else:
                rows.append((output_line, bucket))
    return source_index, source_file, len(chunk), counts if stage == "count" else rows


def mapped_chunks(source_index, source, stage, micro_workers, tokenizer_name):
    tasks = input_chunks(source_index, source, stage)
    if micro_workers == 1:
        init_worker(tokenizer_name)
        yield from map(process_chunk, tasks)
    else:
        # A source runs in a thread; spawn avoids forking a multithreaded process.
        with get_context("spawn").Pool(processes=micro_workers, initializer=init_worker,
                                       initargs=(tokenizer_name,)) as pool:
            yield from pool.imap(process_chunk, tasks, chunksize=1)


class ProgressReporter:
    """Keep tqdm and the on-disk progress log current across source threads."""

    def __init__(self, logger, bar, phase, interval_seconds, total=None):
        self.logger = logger
        self.bar = bar
        self.phase = phase
        self.interval_seconds = interval_seconds
        self.total = total
        self.count = 0
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.heartbeat = threading.Thread(target=self._heartbeat, daemon=True)

    def __enter__(self):
        self.logger.info("%s started", self.phase)
        self.heartbeat.start()
        return self

    def __exit__(self, error_type, error, traceback):
        self.stop.set()
        self.heartbeat.join()
        self.log_progress("finished" if error_type is None else "stopped")

    def update(self, amount):
        with self.lock:
            self.count += amount
            self.bar.update(amount)

    def _heartbeat(self):
        while not self.stop.wait(self.interval_seconds):
            self.log_progress("progress")

    def log_progress(self, status):
        with self.lock:
            count = self.count
        elapsed = max(time.monotonic() - self.started, 0.001)
        if self.total is None:
            self.logger.info("%s %s: %d rows, %.1f rows/s", self.phase, status,
                             count, count / elapsed)
        else:
            percentage = 100 * count / self.total if self.total else 100
            self.logger.info("%s %s: %d/%d rows (%.1f%%), %.1f rows/s",
                             self.phase, status, count, self.total, percentage, count / elapsed)


def create_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.Logger("data_sampling", level=logging.INFO)
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                                         datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(handler)
    return logger, handler


def count_source(source_index, source, micro_workers, tokenizer_name, progress, logger):
    logger.info("Source %d counting started: %s (%d file(s))", source_index + 1,
                source["input_path"], len(source["files"]))
    counts = {bucket: 0 for bucket in BUCKETS}
    byte_counts = {bucket: 0 for bucket in BUCKETS}
    line_count = 0
    template_errors = 0
    invalid_errors = 0
    for _, _, processed, bucket_counts in mapped_chunks(
        source_index, source, "count", micro_workers, tokenizer_name
    ):
        for bucket in BUCKETS:
            counts[bucket] += bucket_counts[bucket]
            byte_counts[bucket] += bucket_counts[f"{bucket}_bytes"]
        line_count += processed
        template_errors += bucket_counts["chat_template_errors"]
        invalid_errors += bucket_counts["invalid_sample_errors"]
        progress.update(processed)
    logger.info("Source %d counting finished: %d rows, %d think, %d no_think eligible, "
                "%d skipped due to chat template errors, %d malformed rows skipped",
                source_index + 1, line_count, counts["think"], counts["no_think"],
                template_errors, invalid_errors)
    return counts, byte_counts, line_count, template_errors, invalid_errors


def sample_source(source_index, source, micro_workers, tokenizer_name, selected, progress, logger):
    logger.info("Source %d sampling started: %s -> %s", source_index + 1,
                source["input_path"], source["output_path"])
    seen = {bucket: 0 for bucket in BUCKETS}
    written = {bucket: 0 for bucket in BUCKETS}
    written_bytes = {bucket: 0 for bucket in BUCKETS}
    with source["output_path"].open("a", encoding="utf-8", newline="") as handle:
        for _, source_file, processed, eligible in mapped_chunks(
            source_index, source, "sample", micro_workers, tokenizer_name
        ):
            for line, bucket in eligible:
                position = seen[bucket]
                seen[bucket] += 1
                chosen = selected[bucket]
                if chosen is None or position in chosen:
                    handle.write(line if line.endswith("\n") else line + "\n")
                    written[bucket] += 1
                    written_bytes[bucket] += output_row_bytes(line)
            progress.update(processed)
    logger.info("Source %d sampling finished: %d think, %d no_think written to %s",
                source_index + 1, written["think"], written["no_think"], source["output_path"])
    return seen, written, written_bytes


def sample_source_bytes(source_index, source, micro_workers, tokenizer_name,
                        targets, available, seed, progress, logger):
    logger.info("Source %d size sampling started: %s -> %s", source_index + 1,
                source["input_path"], source["output_path"])
    rng = random.Random(f"{seed}:{source_index}")
    seen = {bucket: 0 for bucket in BUCKETS}
    seen_bytes = {bucket: 0 for bucket in BUCKETS}
    written = {bucket: 0 for bucket in BUCKETS}
    written_bytes = {bucket: 0 for bucket in BUCKETS}
    with source["output_path"].open("a", encoding="utf-8", newline="") as handle:
        for _, _, processed, eligible in mapped_chunks(
            source_index, source, "sample", micro_workers, tokenizer_name
        ):
            for line, bucket in eligible:
                size = output_row_bytes(line)
                seen[bucket] += 1
                seen_bytes[bucket] += size
                remaining = targets[bucket] - written_bytes[bucket]
                available_left = available[bucket] - (seen_bytes[bucket] - size)
                if remaining <= 0:
                    continue
                if size <= remaining:
                    choose = (available_left - size < remaining or
                              rng.random() < remaining / available_left)
                else:
                    choose = size - remaining < remaining
                if choose:
                    handle.write(line if line.endswith("\n") else line + "\n")
                    written[bucket] += 1
                    written_bytes[bucket] += size
            progress.update(processed)
    logger.info("Source %d size sampling finished: %d rows, %d bytes written to %s",
                source_index + 1, sum(written.values()), sum(written_bytes.values()),
                source["output_path"])
    return seen, seen_bytes, written, written_bytes


def count_sampled_lengths(source_index, source, micro_workers, tokenizer_name, progress, logger):
    output_source = {"files": [source["output_path"]], "min_context_length": -1,
                     "max_context_length": -1}
    lengths = []
    for _, _, processed, chunk_lengths in mapped_chunks(
        source_index, output_source, "lengths", micro_workers, tokenizer_name
    ):
        lengths.extend(chunk_lengths)
        progress.update(processed)
    logger.info("Source %d sampled context lengths counted: %d rows", source_index + 1,
                len(lengths))
    return lengths


def apportion(total, weights):
    weight_sum = sum(weights)
    if not weight_sum:
        return [0] * len(weights)
    exact = [Decimal(total) * Decimal(weight) / Decimal(weight_sum) for weight in weights]
    targets = [int(value) for value in exact]
    remaining = total - sum(targets)
    order = sorted(range(len(weights)),
                   key=lambda index: (-(exact[index] - targets[index]), index))
    for index in order[:remaining]:
        targets[index] += 1
    return targets


def sample_targets(sources, mode, total):
    source_counts = (apportion(total, [source["source_total"] for source in sources])
                     if mode == "percentage" else
                     [source["source_total"] for source in sources])
    targets = {}
    for index, (source, source_count) in enumerate(zip(sources, source_counts)):
        if source["distribution"] == "natural":
            continue  # Resolve these bucket targets after the eligibility scan.
        bucket_counts = apportion(source_count, [source["quotas"][bucket] for bucket in BUCKETS])
        targets.update({(index, bucket): count for bucket, count in zip(BUCKETS, bucket_counts)})
    return source_counts, targets


def size_targets(sources, total_bytes):
    source_bytes = apportion(total_bytes, [source["source_total"] for source in sources])
    targets = {}
    for index, (source, amount) in enumerate(zip(sources, source_bytes)):
        if source["distribution"] == "natural":
            continue
        bucket_bytes = apportion(amount, [source["quotas"][bucket] for bucket in BUCKETS])
        targets.update({(index, bucket): count for bucket, count in zip(BUCKETS, bucket_bytes)})
    return source_bytes, targets


def natural_targets(index, amount, available):
    amounts = apportion(amount, [available[(index, bucket)] for bucket in BUCKETS])
    return {(index, bucket): value for bucket, value in zip(BUCKETS, amounts)}


def quota_percentage(source, bucket):
    value = source["quotas"][bucket]
    return float(value) if value is not None else None


def checkpoint_path(source):
    path = source["output_path"]
    return path.with_name(path.name + ".sampling.json")


def checkpoint_signature(index, source, config, requested_targets, source_total):
    data = {
        "index": index, "input_path": source["input_path"],
        "files": [(str(path), path.stat().st_size, path.stat().st_mtime_ns)
                  for path in source["files"]],
        "targets": ({"distribution": "natural", "source_total": source_total}
                    if source["distribution"] == "natural" else
                    {bucket: requested_targets[(index, bucket)] for bucket in BUCKETS}),
        "quotas": {bucket: str(source["quotas"][bucket]) for bucket in BUCKETS},
        "min_context_length": source["min_context_length"],
        "max_context_length": source["max_context_length"],
        "tokenizer": config["tokenizer"], "seed": config["seed"],
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def existing_output_counts(path, progress):
    """Count valid output rows without loading a tokenizer or the input source."""
    counts = {bucket: 0 for bucket in BUCKETS}
    byte_counts = {bucket: 0 for bucket in BUCKETS}
    processed = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, 1):
            processed += 1
            if processed == 1024:
                progress.update(processed)
                processed = 0
            if not line.strip():
                continue
            bucket, _, output_line = row_bucket(path, line_number, line, -1, -1)
            if output_line != line:
                raise InvalidSampleError(
                    f"{path} line {line_number}: tool arguments require normalization; resample"
                )
            counts[bucket] += 1
            byte_counts[bucket] += output_row_bytes(line)
    if processed:
        progress.update(processed)
    return counts, byte_counts


def _run_sampling_gib(config, global_workers, micro_workers, logger, resume):
    sources = config["sources"]
    tokenizer_name = config["tokenizer"]
    source_totals, requested = size_targets(sources, config["total_bytes"])
    targets = requested.copy()
    active_sources = min(global_workers, len(sources))
    print(f"Sampling up to {active_sources} source(s) at once, "
          f"with {micro_workers} worker(s) per source...", flush=True)
    print(f"Progress log: {config['log_path']}", flush=True)
    logger.info("Size run started: total_gib=%s, target_bytes=%d, sources=%d, "
                "global_workers=%d, micro_workers=%d, mode=%s, resume=%s",
                config["total_gib"], config["total_bytes"], len(sources),
                global_workers, micro_workers, config["mode"], resume)
    protected = {config["summary_path"], config["log_path"]}
    if config["context_plot_path"] is not None:
        protected.add(config["context_plot_path"])
    protected.update(source["output_path"] for source in sources)
    protected.update(file for source in sources for file in source["files"])
    for path in protected:
        if path.exists() and not path.is_file():
            raise ValueError(f"expected a file path: {path}")
    checkpoints = [checkpoint_path(source) for source in sources]
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("two sources use the same sampling checkpoint path")
    for path in checkpoints:
        if path in protected:
            raise ValueError(f"sampling checkpoint path conflicts with another file: {path}")
        if path.exists() and not path.is_file():
            raise ValueError(f"sampling checkpoint path is not a file: {path}")

    signatures = [checkpoint_signature(index, source, config, requested, source_totals[index])
                  for index, source in enumerate(sources)]
    eligible = {(index, bucket): 0 for index in range(len(sources)) for bucket in BUCKETS}
    eligible_bytes = eligible.copy()
    written = eligible.copy()
    written_bytes = eligible.copy()
    line_counts = [0] * len(sources)
    template_errors = [None] * len(sources)
    invalid_errors = [None] * len(sources)
    ratio_fallback_used = [False] * len(sources)
    insufficient_sources = set()
    resumed = set()
    with ThreadPoolExecutor(max_workers=active_sources) as executor:
        if resume:
            with tqdm(desc="Checking existing outputs", unit="line") as bar, ProgressReporter(
                logger, bar, "Resume check", config["log_interval_seconds"]
            ) as progress:
                futures = {}
                for index, (source, checkpoint) in enumerate(zip(sources, checkpoints)):
                    output = source["output_path"]
                    if not output.is_file() or not checkpoint.is_file():
                        continue
                    try:
                        state = json.loads(checkpoint.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        logger.warning("Source %d checkpoint is invalid; resampling", index + 1)
                        continue
                    if not isinstance(state, dict) or state.get("signature") != signatures[index]:
                        logger.info("Source %d checkpoint does not match; resampling", index + 1)
                        continue
                    futures[executor.submit(existing_output_counts, output, progress)] = (index, state)
                for future in as_completed(futures):
                    index, state = futures[future]
                    try:
                        counts, sizes = future.result()
                        expected_counts = state["sampled"]
                        expected_sizes = state["sampled_bytes"]
                        actual_targets = state["targets"]
                        requested_sizes = (state["requested_sample_bytes"]
                                           if sources[index]["distribution"] == "natural" else
                                           {b: requested[(index, b)] for b in BUCKETS})
                        valid = (all(counts[b] == expected_counts[b] and
                                     sizes[b] == expected_sizes[b] and
                                     isinstance(actual_targets[b], int) and
                                     actual_targets[b] >= 0 and
                                     isinstance(requested_sizes[b], int) and
                                     requested_sizes[b] >= 0 for b in BUCKETS) and
                                 sum(sizes.values()) == sources[index]["output_path"].stat().st_size)
                    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
                        valid = False
                    if not valid:
                        logger.warning("Source %d existing output differs from checkpoint; "
                                       "resampling", index + 1)
                        continue
                    resumed.add(index)
                    for bucket in BUCKETS:
                        requested[(index, bucket)] = requested_sizes[bucket]
                        targets[(index, bucket)] = actual_targets[bucket]
                        written[(index, bucket)] = counts[bucket]
                        written_bytes[(index, bucket)] = sizes[bucket]
                    ratio_fallback_used[index] = bool(state.get("ratio_fallback_used", False))
                    if state.get("insufficient_source", False):
                        insufficient_sources.add(index)
                    logger.info("Source %d resumed: %d rows, %d bytes; skipped input scan",
                                index + 1, sum(counts.values()), sum(sizes.values()))

        pending = [(index, source) for index, source in enumerate(sources)
                   if index not in resumed]
        logger.info("Resume check finished: %d source(s) skipped, %d to sample",
                    len(resumed), len(pending))
        with tqdm(desc="Counting eligible rows", unit="line") as bar, ProgressReporter(
            logger, bar, "Eligibility scan", config["log_interval_seconds"]
        ) as progress:
            futures = {executor.submit(count_source, index, source, micro_workers,
                                       tokenizer_name, progress, logger): index
                       for index, source in pending}
            for future in as_completed(futures):
                index = futures[future]
                counts, sizes, processed, template_skipped, invalid_skipped = future.result()
                for bucket in BUCKETS:
                    eligible[(index, bucket)] = counts[bucket]
                    eligible_bytes[(index, bucket)] = sizes[bucket]
                line_counts[index] = processed
                template_errors[index] = template_skipped
                invalid_errors[index] = invalid_skipped

        for index, source in pending:
            requested_total = source_totals[index]
            available_total = sum(eligible_bytes[(index, bucket)] for bucket in BUCKETS)
            if source["distribution"] == "natural":
                requested.update(natural_targets(index, requested_total, eligible_bytes))
                targets.update({(index, b): requested[(index, b)] for b in BUCKETS})
                logger.info("Source %d using natural byte distribution: %d think/%d no_think "
                            "eligible bytes", index + 1, eligible_bytes[(index, "think")],
                            eligible_bytes[(index, "no_think")])
            if available_total < requested_total:
                insufficient_sources.add(index)
                for bucket in BUCKETS:
                    targets[(index, bucket)] = eligible_bytes[(index, bucket)]
                ratio_fallback_used[index] = source["distribution"] == "fixed" and (
                    requested[(index, "think")] * available_total !=
                    eligible_bytes[(index, "think")] * requested_total
                ) if available_total else False
                logger.warning("Source %d has only %d eligible bytes for %d requested; "
                               "writing all eligible rows; expected shortfall=%d bytes",
                               index + 1, available_total, requested_total,
                               requested_total - available_total)
            elif any(requested[(index, bucket)] > eligible_bytes[(index, bucket)]
                     for bucket in BUCKETS):
                natural = apportion(requested_total,
                                   [eligible_bytes[(index, bucket)] for bucket in BUCKETS])
                for bucket, amount in zip(BUCKETS, natural):
                    targets[(index, bucket)] = amount
                ratio_fallback_used[index] = True
                logger.warning("Source %d requested thinking split unavailable; "
                               "using natural eligible byte ratio", index + 1)
            logger.info("Source %d size quota: %d bytes (%d think, %d no_think) -> %s",
                        index + 1, sum(targets[(index, b)] for b in BUCKETS),
                        targets[(index, "think")], targets[(index, "no_think")],
                        source["output_path"])
            checkpoint = checkpoints[index]
            if checkpoint.exists():
                checkpoint.unlink()
            source["output_path"].parent.mkdir(parents=True, exist_ok=True)
            source["output_path"].write_text("", encoding="utf-8")

        sampling_lines = sum(line_counts[index] for index, _ in pending)
        with tqdm(total=sampling_lines, desc="Writing samples", unit="line") as bar, ProgressReporter(
            logger, bar, "Sampling scan", config["log_interval_seconds"], total=sampling_lines
        ) as progress:
            futures = {executor.submit(
                sample_source_bytes, index, source, micro_workers, tokenizer_name,
                {bucket: targets[(index, bucket)] for bucket in BUCKETS},
                {bucket: eligible_bytes[(index, bucket)] for bucket in BUCKETS},
                config["seed"], progress, logger
            ): index for index, source in pending}
            for future in as_completed(futures):
                index = futures[future]
                seen, seen_bytes, counts, sizes = future.result()
                for bucket in BUCKETS:
                    if (seen[bucket] != eligible[(index, bucket)] or
                            seen_bytes[bucket] != eligible_bytes[(index, bucket)]):
                        raise ValueError(f"source {index + 1} changed during sampling; run again")
                    written[(index, bucket)] = counts[bucket]
                    written_bytes[(index, bucket)] = sizes[bucket]
                output = sources[index]["output_path"]
                if output.stat().st_size != sum(sizes.values()):
                    raise ValueError(f"output size changed during sampling: {output}")
                state = {"signature": signatures[index],
                         "targets": {b: targets[(index, b)] for b in BUCKETS},
                         "requested_sample_bytes": {b: requested[(index, b)] for b in BUCKETS},
                         "sampled": counts, "sampled_bytes": sizes,
                         "ratio_fallback_used": ratio_fallback_used[index],
                         "insufficient_source": index in insufficient_sources}
                checkpoint = checkpoints[index]
                temporary = checkpoint.with_name(checkpoint.name + ".tmp")
                temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                temporary.replace(checkpoint)

        lengths = []
        sampled_total = sum(written.values())
        if tokenizer_name:
            with tqdm(total=sampled_total, desc="Counting sampled tokens",
                      unit="sample") as bar, ProgressReporter(
                logger, bar, "Sampled context lengths", config["log_interval_seconds"],
                total=sampled_total
            ) as progress:
                futures = [executor.submit(count_sampled_lengths, index, source,
                                           micro_workers, tokenizer_name, progress, logger)
                           for index, source in enumerate(sources)]
                for future in as_completed(futures):
                    lengths.extend(future.result())
            if len(lengths) != sampled_total:
                raise ValueError("sampled output changed before context length counting")

    overall_bytes = sum(written_bytes.values())
    think_bytes = sum(written_bytes[(index, "think")] for index in range(len(sources)))
    no_think_bytes = overall_bytes - think_bytes
    context_stats = describe(lengths)
    context_stats["status"] = "evaluated" if tokenizer_name else "not_configured"
    context_stats["plot_path"] = str(config["context_plot_path"]) if tokenizer_name else None
    summary = {
        "mode": config["mode"], "sampling_unit": "gib",
        "total_gib": float(config["total_gib"]), "target_bytes": config["total_bytes"],
        "sampled_total": sampled_total, "sampled_bytes": overall_bytes,
        "sampled_gib": overall_bytes / GIB,
        "shortfall_bytes": max(0, config["total_bytes"] - overall_bytes),
        "excess_bytes": max(0, overall_bytes - config["total_bytes"]),
        "seed": config["seed"], "global_workers": global_workers,
        "micro_workers": micro_workers, "resume": resume,
        "resumed_sources": len(resumed),
        "insufficient_sources": len(insufficient_sources),
        "log_path": str(config["log_path"]),
        "thinking": {
            "think": sum(written[(index, "think")] for index in range(len(sources))),
            "no_think": sum(written[(index, "no_think")] for index in range(len(sources))),
            "think_bytes": think_bytes, "no_think_bytes": no_think_bytes,
            "think_percentage": 100 * think_bytes / overall_bytes if overall_bytes else None,
            "no_think_percentage": 100 * no_think_bytes / overall_bytes if overall_bytes else None,
        },
        "context_length": context_stats,
        "sources": [
            {"input_path": source["input_path"],
             "output_path": str(source["output_path"]),
             "files": [str(file) for file in source["files"]],
             "source_total": float(source["source_total"]),
             "source_target_bytes": source_totals[index],
             "source_shortfall_bytes": max(0, source_totals[index] -
                                           sum(written_bytes[(index, b)] for b in BUCKETS)),
             "source_excess_bytes": max(0, sum(written_bytes[(index, b)] for b in BUCKETS) -
                                        source_totals[index]),
             "distribution": source["distribution"],
             "think_percentage": quota_percentage(source, "think"),
             "no_think_percentage": quota_percentage(source, "no_think"),
             "requested_sample_bytes": {b: requested[(index, b)] for b in BUCKETS},
             "effective_sample_bytes": {b: targets[(index, b)] for b in BUCKETS},
             "status": "resumed" if index in resumed else "sampled",
             "insufficient_source": index in insufficient_sources,
             "ratio_fallback_used": ratio_fallback_used[index],
             "chat_template_errors": template_errors[index],
             "invalid_sample_errors": invalid_errors[index],
             "eligible": None if index in resumed else {b: eligible[(index, b)] for b in BUCKETS},
             "eligible_bytes": None if index in resumed else
                               {b: eligible_bytes[(index, b)] for b in BUCKETS},
             "sampled": {b: written[(index, b)] for b in BUCKETS},
             "sampled_bytes": {b: written_bytes[(index, b)] for b in BUCKETS},
             "min_context_length": source["min_context_length"],
             "max_context_length": source["max_context_length"]}
            for index, source in enumerate(sources)
        ],
    }
    summary_path = config["summary_path"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if tokenizer_name:
        save_histogram(lengths, "Sampled context length", "Tokens",
                       config["context_plot_path"].name, summary_path.parent)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    logger.info("Size run completed: %d rows, %d/%d bytes; shortfall=%d, excess=%d; "
                "summary=%s; plot=%s", sampled_total, overall_bytes, config["total_bytes"],
                summary["shortfall_bytes"], summary["excess_bytes"],
                summary_path, config["context_plot_path"])
    return summary


def _run_sampling(config, global_workers, micro_workers, logger, resume=None):
    global_workers = (config["global_workers"] if global_workers is None
                      else positive_integer(global_workers, "global_workers"))
    micro_workers = (config["micro_workers"] if micro_workers is None
                     else positive_integer(micro_workers, "micro_workers"))
    resume = config["resume"] if resume is None else resume
    if not isinstance(resume, bool):
        raise ValueError("resume must be true or false")
    if config["sampling_unit"] == "gib":
        return _run_sampling_gib(config, global_workers, micro_workers, logger, resume)
    tokenizer_name = config["tokenizer"]
    active_sources = min(global_workers, len(config["sources"]))
    print(f"Sampling up to {active_sources} source(s) at once, "
          f"with {micro_workers} worker(s) per source...", flush=True)
    print(f"Progress log: {config['log_path']}", flush=True)
    logger.info("Run started: total_samples=%d, sources=%d, global_workers=%d, "
                "micro_workers=%d, mode=%s, resume=%s", config["total_samples"],
                len(config["sources"]), global_workers, micro_workers, config["mode"], resume)
    source_totals, requested_targets = sample_targets(config["sources"], config["mode"],
                                                      config["total_samples"])
    for source in config["sources"]:
        output_path = source["output_path"]
        if output_path.exists() and not output_path.is_file():
            raise ValueError(f"output_path is not a file: {output_path}")
    summary_path = config["summary_path"]
    if summary_path.exists() and not summary_path.is_file():
        raise ValueError(f"summary_path is not a file: {summary_path}")
    plot_path = config["context_plot_path"]
    if plot_path is not None and plot_path.exists() and not plot_path.is_file():
        raise ValueError(f"context plot path is not a file: {plot_path}")

    counts = {(index, bucket): 0 for index in range(len(config["sources"])) for bucket in BUCKETS}
    output_bytes = {(index, bucket): 0 for index in range(len(config["sources"])) for bucket in BUCKETS}
    template_errors = [None] * len(config["sources"])
    invalid_errors = [None] * len(config["sources"])
    line_counts = [0] * len(config["sources"])
    with ThreadPoolExecutor(max_workers=active_sources) as executor:
        resumed = set()
        natural_outputs = {}
        if resume:
            logger.info("Checking existing outputs for resumable sources")
            with tqdm(desc="Checking existing outputs", unit="line") as bar, ProgressReporter(
                logger, bar, "Resume check", config["log_interval_seconds"]
            ) as progress:
                futures = {index: executor.submit(existing_output_counts,
                                                   source["output_path"], progress)
                           for index, source in enumerate(config["sources"])
                           if source["output_path"].is_file()}
                for index, future in futures.items():
                    source = config["sources"][index]
                    try:
                        output_counts, existing_bytes = future.result()
                    except (OSError, UnicodeError, ValueError) as exc:
                        logger.warning("Source %d existing output is invalid; resampling: %s",
                                       index + 1, exc)
                        continue
                    if source["distribution"] == "natural":
                        natural_outputs[index] = (output_counts, existing_bytes)
                        logger.info("Source %d resume requires an eligibility scan to check "
                                    "its natural distribution", index + 1)
                        continue
                    expected = {bucket: requested_targets[(index, bucket)] for bucket in BUCKETS}
                    if output_counts == expected:
                        resumed.add(index)
                        for bucket in BUCKETS:
                            counts[(index, bucket)] = output_counts[bucket]
                            output_bytes[(index, bucket)] = existing_bytes[bucket]
                        logger.info("Source %d resumed: existing output satisfies %d total "
                                    "(%d think, %d no_think); skipped input scan and sampling: %s",
                                    index + 1, sum(output_counts.values()),
                                    output_counts["think"], output_counts["no_think"],
                                    source["output_path"])
                    else:
                        logger.info("Source %d existing output has %d think/%d no_think; "
                                    "requested %d think/%d no_think; resampling", index + 1,
                                    output_counts["think"], output_counts["no_think"],
                                    expected["think"], expected["no_think"])
        pending = [(index, source) for index, source in enumerate(config["sources"])
                   if index not in resumed]
        logger.info("Resume check finished: %d source(s) skipped, %d to sample",
                    len(resumed), len(pending))
        with tqdm(desc="Counting eligible rows", unit="line") as bar, ProgressReporter(
            logger, bar, "Eligibility scan", config["log_interval_seconds"]
        ) as progress:
            futures = [(index, executor.submit(count_source, index, source, micro_workers,
                                               tokenizer_name, progress, logger))
                       for index, source in pending]
            for index, future in futures:
                bucket_counts, _, processed, template_skipped, invalid_skipped = future.result()
                for bucket in BUCKETS:
                    counts[(index, bucket)] += bucket_counts[bucket]
                line_counts[index] = processed
                template_errors[index] = template_skipped
                invalid_errors[index] = invalid_skipped

        for index, source in pending:
            if source["distribution"] != "natural":
                continue
            requested_targets.update(natural_targets(index, source_totals[index], counts))
            logger.info("Source %d using natural row distribution: %d think/%d no_think "
                        "eligible rows", index + 1, counts[(index, "think")],
                        counts[(index, "no_think")])
            if index not in natural_outputs:
                continue
            output_counts, existing_bytes = natural_outputs[index]
            expected = {bucket: requested_targets[(index, bucket)] for bucket in BUCKETS}
            if output_counts == expected and sum(output_counts.values()) == source_totals[index]:
                resumed.add(index)
                for bucket in BUCKETS:
                    counts[(index, bucket)] = output_counts[bucket]
                    output_bytes[(index, bucket)] = existing_bytes[bucket]
                logger.info("Source %d resumed: existing output matches the natural split; "
                            "skipped sampling", index + 1)
        pending = [(index, source) for index, source in pending if index not in resumed]
        targets = requested_targets.copy()
        ratio_fallback_used = [False] * len(config["sources"])
        skipped_sources = set()
        for index, source in pending:
            source_target = source_totals[index]
            available_total = sum(counts[(index, bucket)] for bucket in BUCKETS)
            if available_total < source_target:
                skipped_sources.add(index)
                logger.warning("Source %d skipped: %s has only %d eligible rows, "
                               "but source_total requires %d; shortfall=%d", index + 1,
                               source["input_path"], available_total, source_target,
                               source_target)
                continue
            if any(targets[(index, bucket)] > counts[(index, bucket)] for bucket in BUCKETS):
                natural = apportion(source_target, [counts[(index, bucket)] for bucket in BUCKETS])
                for bucket, count in zip(BUCKETS, natural):
                    targets[(index, bucket)] = count
                ratio_fallback_used[index] = True
                logger.warning("Source %d requested thinking split unavailable; eligible="
                               "%d think/%d no_think, requested=%d think/%d no_think, "
                               "natural-ratio fallback=%d think/%d no_think", index + 1,
                               counts[(index, "think")], counts[(index, "no_think")],
                               requested_targets[(index, "think")],
                               requested_targets[(index, "no_think")],
                               targets[(index, "think")], targets[(index, "no_think")])
        for index, source in enumerate(config["sources"]):
            logger.info("Source %d quota: %d total (%d think, %d no_think) -> %s", index + 1,
                        targets[(index, "think")] + targets[(index, "no_think")],
                        targets[(index, "think")], targets[(index, "no_think")],
                        source["output_path"])

        sampling_sources = [(index, source) for index, source in pending
                            if index not in skipped_sources]
        sampling_line_count = sum(line_counts[index] for index, _ in sampling_sources)
        expected_output_total = (config["total_samples"] -
                                 sum(source_totals[index] for index in skipped_sources))
        rngs = [random.Random(f"{config['seed']}:{index}")
                for index in range(len(config["sources"]))]
        selected = {}
        for key, available in counts.items():
            if key[0] in resumed or key[0] in skipped_sources:
                continue
            target = targets[key]
            selected[key] = (None if target == available else
                             set(rngs[key[0]].sample(range(available), target)))
        seen = {key: 0 for key in counts}
        written = {key: 0 for key in counts}
        written_bytes = {key: 0 for key in counts}
        for index in resumed:
            for bucket in BUCKETS:
                seen[(index, bucket)] = counts[(index, bucket)]
                written[(index, bucket)] = counts[(index, bucket)]
                written_bytes[(index, bucket)] = output_bytes[(index, bucket)]
        for _, source in pending:
            output_path = source["output_path"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("", encoding="utf-8")
        with tqdm(total=sampling_line_count, desc="Writing samples", unit="line") as bar, ProgressReporter(
            logger, bar, "Sampling scan", config["log_interval_seconds"],
            total=sampling_line_count
        ) as progress:
            futures = [(index, executor.submit(
                sample_source, index, source, micro_workers, tokenizer_name,
                {bucket: selected[(index, bucket)] for bucket in BUCKETS},
                progress, logger
            )) for index, source in sampling_sources]
            for index, future in futures:
                source_seen, source_written, source_written_bytes = future.result()
                for bucket in BUCKETS:
                    seen[(index, bucket)] = source_seen[bucket]
                    written[(index, bucket)] = source_written[bucket]
                    written_bytes[(index, bucket)] = source_written_bytes[bucket]
        if any(seen[(index, bucket)] != counts[(index, bucket)] or
               written[(index, bucket)] != targets[(index, bucket)]
               for index, _ in sampling_sources for bucket in BUCKETS):
            raise ValueError("source files changed during sampling; run again")

        lengths = []
        if tokenizer_name:
            with tqdm(total=expected_output_total, desc="Counting sampled tokens",
                      unit="sample") as bar, ProgressReporter(
                logger, bar, "Sampled context lengths", config["log_interval_seconds"],
                total=expected_output_total
            ) as progress:
                futures = [executor.submit(count_sampled_lengths, index, source,
                                           micro_workers, tokenizer_name, progress, logger)
                           for index, source in enumerate(config["sources"])]
                for future in futures:
                    lengths.extend(future.result())
            if len(lengths) != expected_output_total:
                raise ValueError("sampled output changed before context length counting")

    overall_think = sum(written[(index, "think")] for index in range(len(config["sources"])))
    overall_no_think = sum(written[(index, "no_think")]
                           for index in range(len(config["sources"])))
    overall_total = overall_think + overall_no_think
    if overall_total != expected_output_total:
        raise ValueError("sampled output count does not equal expected output total")
    context_stats = describe(lengths)
    context_stats["status"] = "evaluated" if tokenizer_name else "not_configured"
    context_stats["plot_path"] = (str(config["context_plot_path"])
                                  if tokenizer_name else None)

    summary = {
        "mode": config["mode"], "sampling_unit": "samples",
        "total_samples": config["total_samples"],
        "sampled_total": overall_total,
        "sampled_bytes": sum(written_bytes.values()),
        "shortfall": config["total_samples"] - overall_total,
        "seed": config["seed"], "global_workers": global_workers,
        "micro_workers": micro_workers, "resume": resume,
        "resumed_sources": len(resumed), "skipped_sources": len(skipped_sources),
        "log_path": str(config["log_path"]),
        "thinking": {"think": overall_think, "no_think": overall_no_think,
                     "think_percentage": (100 * overall_think / overall_total
                                          if overall_total else None),
                     "no_think_percentage": (100 * overall_no_think / overall_total
                                             if overall_total else None)},
        "context_length": context_stats,
        "sources": [
            {"input_path": source["input_path"], "output_path": str(source["output_path"]),
             "files": [str(file) for file in source["files"]],
             "source_total": (float(source["source_total"]) if config["mode"] == "percentage"
                              else source["source_total"]),
             "source_target": source_totals[index],
             "source_shortfall": (source_totals[index] -
                                  written[(index, "think")] - written[(index, "no_think")]),
             "distribution": source["distribution"],
             "think_percentage": quota_percentage(source, "think"),
             "no_think_percentage": quota_percentage(source, "no_think"),
             "requested_sample_counts": {bucket: requested_targets[(index, bucket)]
                                         for bucket in BUCKETS},
             "status": ("resumed" if index in resumed else
                        "skipped_insufficient_rows" if index in skipped_sources else "sampled"),
             "ratio_fallback_used": ratio_fallback_used[index],
             "chat_template_errors": template_errors[index],
             "invalid_sample_errors": invalid_errors[index],
             "eligible": (None if index in resumed else
                          {bucket: counts[(index, bucket)] for bucket in BUCKETS}),
             "sampled": {bucket: written[(index, bucket)] for bucket in BUCKETS},
             "sampled_bytes": {bucket: written_bytes[(index, bucket)] for bucket in BUCKETS},
             "min_context_length": source["min_context_length"],
             "max_context_length": source["max_context_length"]}
            for index, source in enumerate(config["sources"])
        ],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if tokenizer_name:
        save_histogram(lengths, "Sampled context length", "Tokens",
                       config["context_plot_path"].name, summary_path.parent)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Run completed: %d/%d sampled rows (%d think, %d no_think), "
                "%d source(s) skipped, shortfall=%d; summary=%s; plot=%s",
                overall_total, config["total_samples"], overall_think, overall_no_think,
                len(skipped_sources), config["total_samples"] - overall_total,
                summary_path, config["context_plot_path"])
    return summary


def run(config_path, global_workers=None, micro_workers=None, resume=None):
    config = load_config(config_path)
    logger, handler = create_logger(config["log_path"])
    try:
        return _run_sampling(config, global_workers, micro_workers, logger, resume)
    except Exception:
        logger.exception("Run failed")
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="sampling.yaml",
                        help="YAML configuration (default: sampling.yaml)")
    parser.add_argument("--global-workers", type=int,
                        help="Maximum source entries processed at once")
    parser.add_argument("--micro-workers", type=int,
                        help="Workers processing chunks within each source")
    parser.add_argument("--resume", action="store_true", default=None,
                        help="Reuse completed source outputs that match their quotas")
    args = parser.parse_args(argv)
    try:
        summary = run(args.config, global_workers=args.global_workers,
                      micro_workers=args.micro_workers, resume=args.resume)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"error: {exc}\n")
    if summary["sampling_unit"] == "gib":
        print(f"Sampled {summary['sampled_total']} rows, "
              f"{summary['sampled_gib']:.6f}/{summary['total_gib']:.6f} GiB from "
              f"{len(summary['sources'])} sources "
              f"(shortfall: {summary['shortfall_bytes']} bytes; "
              f"excess: {summary['excess_bytes']} bytes).")
    else:
        print(f"Sampled {summary['sampled_total']}/{summary['total_samples']} rows from "
              f"{len(summary['sources'])} sources (shortfall: {summary['shortfall']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
