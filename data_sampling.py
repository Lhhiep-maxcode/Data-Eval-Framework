"""Sample OpenAI-format JSONL files using quotas from a YAML configuration."""

import argparse
import glob
import json
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from multiprocessing import get_context
from pathlib import Path

import yaml
from tqdm import tqdm
from transformers import AutoTokenizer

from evaluate import classify_thinking


BUCKETS = ("no_think", "think")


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
    total = positive_integer(raw.get("total_samples"), "total_samples")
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

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("sources must be a nonempty list")
    sources = []
    all_files = set()
    output_paths = set()
    source_total_sum = Decimal(0) if mode == "percentage" else 0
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
                        else nonnegative_integer(item["source_total"], total_name))
        source_total_sum += source_total
        quotas = {}
        for bucket in BUCKETS:
            name = f"sources[{source_index}].{bucket}"
            if bucket not in item:
                raise ValueError(f"{name} is required")
            quotas[bucket] = parse_percentage(item[bucket], name)
        if sum(quotas.values()) != 100:
            raise ValueError(f"sources[{source_index}].think and no_think must sum to 100")

        files = source_files(pattern, config_dir)
        for file in files:
            if file in all_files:
                raise ValueError(f"source file matched more than once: {file}")
            all_files.add(file)
        sources.append({"input_path": pattern, "output_path": output_path,
                        "source_total": source_total,
                        "files": files, "quotas": quotas,
                        "min_context_length": minimum, "max_context_length": maximum})

    for output_path in output_paths:
        if output_path in all_files:
            raise ValueError(f"output would overwrite an input file: {output_path}")
    if summary_path in all_files or summary_path in output_paths:
        raise ValueError(f"summary_path would overwrite a data file: {summary_path}")
    if log_path in all_files or log_path in output_paths or log_path in (summary_path, config_path):
        raise ValueError(f"log_path would overwrite a data or configuration file: {log_path}")
    expected = Decimal(100) if mode == "percentage" else total
    if source_total_sum != expected:
        raise ValueError(f"sum of source_total values must equal {expected}, got {source_total_sum}")
    tokenizer_name = raw.get("tokenizer")
    if any(source["min_context_length"] != -1 or source["max_context_length"] != -1
           for source in sources):
        if not isinstance(tokenizer_name, str) or not tokenizer_name.strip():
            raise ValueError("tokenizer is required when any context length filter is enabled")
        local_tokenizer = (config_dir / Path(tokenizer_name).expanduser()).resolve()
        if local_tokenizer.exists():
            tokenizer_name = str(local_tokenizer)
    return {"mode": mode, "total_samples": total, "summary_path": summary_path,
            "log_path": log_path, "log_interval_seconds": float(log_interval),
            "tokenizer": tokenizer_name, "seed": seed,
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
        raise ValueError(f"{source_file} line {line_number}: chat template failed: {exc}") from exc


_WORKER_STATE = threading.local()


def init_worker(tokenizer_name):
    _WORKER_STATE.tokenizer = None
    _WORKER_STATE.tokenizer_name = tokenizer_name


def worker_tokenizer():
    if _WORKER_STATE.tokenizer is None:
        _WORKER_STATE.tokenizer = AutoTokenizer.from_pretrained(_WORKER_STATE.tokenizer_name)
    return _WORKER_STATE.tokenizer


def row_bucket(source_file, line_number, line, minimum, maximum):
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source_file} line {line_number}: invalid JSON: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"{source_file} line {line_number}: expected a JSON object")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages or not all(
        isinstance(message, dict) and isinstance(message.get("role"), str)
        for message in messages
    ):
        raise ValueError(f"{source_file} line {line_number}: expected nonempty OpenAI messages")
    tools = record.get("tools", [])
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        raise ValueError(f"{source_file} line {line_number}: tools must be a list")
    if minimum != -1 or maximum != -1:
        length = token_length(worker_tokenizer(), messages, tools, source_file, line_number)
        if (minimum != -1 and length < minimum) or (maximum != -1 and length > maximum):
            return None
    return "think" if classify_thinking(messages)["thinking"] else "no_think"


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
    counts = {"no_think": 0, "think": 0}
    rows = []
    for line_number, line in chunk:
        bucket = row_bucket(source_file, line_number, line, minimum, maximum)
        if bucket is not None:
            if stage == "count":
                counts[bucket] += 1
            else:
                rows.append((line, bucket))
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
    line_count = 0
    for _, _, processed, bucket_counts in mapped_chunks(
        source_index, source, "count", micro_workers, tokenizer_name
    ):
        for bucket in BUCKETS:
            counts[bucket] += bucket_counts[bucket]
        line_count += processed
        progress.update(processed)
    logger.info("Source %d counting finished: %d rows, %d think, %d no_think eligible",
                source_index + 1, line_count, counts["think"], counts["no_think"])
    return counts, line_count


def sample_source(source_index, source, micro_workers, tokenizer_name, selected, progress, logger):
    logger.info("Source %d sampling started: %s -> %s", source_index + 1,
                source["input_path"], source["output_path"])
    seen = {bucket: 0 for bucket in BUCKETS}
    written = {bucket: 0 for bucket in BUCKETS}
    with source["output_path"].open("a", encoding="utf-8") as handle:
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
            progress.update(processed)
    logger.info("Source %d sampling finished: %d think, %d no_think written to %s",
                source_index + 1, written["think"], written["no_think"], source["output_path"])
    return seen, written


def apportion(total, percentages):
    exact = [Decimal(total) * percentage / 100 for percentage in percentages]
    targets = [int(value) for value in exact]
    remaining = total - sum(targets)
    order = sorted(range(len(percentages)),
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
        bucket_counts = apportion(source_count, [source["quotas"][bucket] for bucket in BUCKETS])
        targets.update({(index, bucket): count for bucket, count in zip(BUCKETS, bucket_counts)})
    return targets


def _run_sampling(config, global_workers, micro_workers, logger):
    global_workers = (config["global_workers"] if global_workers is None
                      else positive_integer(global_workers, "global_workers"))
    micro_workers = (config["micro_workers"] if micro_workers is None
                     else positive_integer(micro_workers, "micro_workers"))
    tokenizer_name = (config["tokenizer"] if any(
        source["min_context_length"] != -1 or source["max_context_length"] != -1
        for source in config["sources"]
    ) else None)
    active_sources = min(global_workers, len(config["sources"]))
    print(f"Sampling up to {active_sources} source(s) at once, "
          f"with {micro_workers} worker(s) per source...", flush=True)
    print(f"Progress log: {config['log_path']}", flush=True)
    logger.info("Run started: total_samples=%d, sources=%d, global_workers=%d, "
                "micro_workers=%d, mode=%s", config["total_samples"], len(config["sources"]),
                global_workers, micro_workers, config["mode"])
    counts = {(index, bucket): 0 for index in range(len(config["sources"])) for bucket in BUCKETS}
    line_count = 0
    with ThreadPoolExecutor(max_workers=active_sources) as executor:
        with tqdm(desc="Counting eligible rows", unit="line") as bar, ProgressReporter(
            logger, bar, "Eligibility scan", config["log_interval_seconds"]
        ) as progress:
            futures = [executor.submit(count_source, index, source, micro_workers,
                                       tokenizer_name, progress, logger)
                       for index, source in enumerate(config["sources"])]
            for index, future in enumerate(futures):
                bucket_counts, processed = future.result()
                for bucket in BUCKETS:
                    counts[(index, bucket)] += bucket_counts[bucket]
                line_count += processed

        targets = sample_targets(config["sources"], config["mode"], config["total_samples"])
        for (index, bucket), target in targets.items():
            available = counts[(index, bucket)]
            if available < target:
                raise ValueError(f"source {config['sources'][index]['input_path']!r} has {available} eligible "
                                 f"{bucket} rows, but the quota requires {target}")
        for index, source in enumerate(config["sources"]):
            logger.info("Source %d quota: %d total (%d think, %d no_think) -> %s", index + 1,
                        targets[(index, "think")] + targets[(index, "no_think")],
                        targets[(index, "think")], targets[(index, "no_think")],
                        source["output_path"])

        for source in config["sources"]:
            output_path = source["output_path"]
            if output_path.exists() and not output_path.is_file():
                raise ValueError(f"output_path is not a file: {output_path}")
        summary_path = config["summary_path"]
        if summary_path.exists() and not summary_path.is_file():
            raise ValueError(f"summary_path is not a file: {summary_path}")

        rng = random.Random(config["seed"])
        selected = {}
        for key, available in counts.items():
            target = targets[key]
            selected[key] = None if target == available else set(rng.sample(range(available), target))
        seen = {key: 0 for key in counts}
        written = {key: 0 for key in counts}
        for source in config["sources"]:
            output_path = source["output_path"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("", encoding="utf-8")
        with tqdm(total=line_count, desc="Writing samples", unit="line") as bar, ProgressReporter(
            logger, bar, "Sampling scan", config["log_interval_seconds"], total=line_count
        ) as progress:
            futures = [executor.submit(
                sample_source, index, source, micro_workers, tokenizer_name,
                {bucket: selected[(index, bucket)] for bucket in BUCKETS},
                progress, logger
            ) for index, source in enumerate(config["sources"])]
            for index, future in enumerate(futures):
                source_seen, source_written = future.result()
                for bucket in BUCKETS:
                    seen[(index, bucket)] = source_seen[bucket]
                    written[(index, bucket)] = source_written[bucket]
        if seen != counts or written != targets:
            raise ValueError("source files changed during sampling; run again")

    summary = {
        "mode": config["mode"], "total_samples": config["total_samples"],
        "seed": config["seed"], "global_workers": global_workers,
        "micro_workers": micro_workers, "log_path": str(config["log_path"]),
        "sources": [
            {"input_path": source["input_path"], "output_path": str(source["output_path"]),
             "files": [str(file) for file in source["files"]],
             "source_total": (float(source["source_total"]) if config["mode"] == "percentage"
                              else source["source_total"]),
             "source_target": targets[(index, "think")] + targets[(index, "no_think")],
             "think_percentage": float(source["quotas"]["think"]),
             "no_think_percentage": float(source["quotas"]["no_think"]),
             "eligible": {bucket: counts[(index, bucket)] for bucket in BUCKETS},
             "sampled": {bucket: written[(index, bucket)] for bucket in BUCKETS},
             "min_context_length": source["min_context_length"],
             "max_context_length": source["max_context_length"]}
            for index, source in enumerate(config["sources"])
        ],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Run completed: %d sampled rows; summary=%s", config["total_samples"],
                summary_path)
    return summary


def run(config_path, global_workers=None, micro_workers=None):
    config = load_config(config_path)
    logger, handler = create_logger(config["log_path"])
    try:
        return _run_sampling(config, global_workers, micro_workers, logger)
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
    args = parser.parse_args(argv)
    try:
        summary = run(args.config, global_workers=args.global_workers,
                      micro_workers=args.micro_workers)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"Sampled {summary['total_samples']} rows from {len(summary['sources'])} sources.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
