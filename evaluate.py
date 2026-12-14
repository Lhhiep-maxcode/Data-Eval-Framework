"""Evaluate a JSONL dataset using a vLLM server and a local tokenizer."""

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from rapidfuzz import fuzz, process
from transformers import AutoTokenizer
from tqdm import tqdm


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_text(content):
    """Extract readable text from OpenAI string or content-parts messages."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if (isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text")
                    and isinstance(part.get("text"), str)):
                parts.append(part["text"])
            else:
                parts.append(compact_json(part))
        return "\n".join(parts)
    return "" if content is None else compact_json(content)


def has_text(value):
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(has_text(item) for item in value.values())
    if isinstance(value, list):
        return any(has_text(item) for item in value)
    return bool(value)


def contains_think_tag(value):
    if isinstance(value, str):
        return "</think>" in value
    if isinstance(value, dict):
        return any(contains_think_tag(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_think_tag(item) for item in value)
    return False


def classify_thinking(messages):
    if messages is None:
        return {"thinking": None, "thinking_status": "not_applicable",
                "reasoning_content_present": False, "think_tag_present": False}
    reasoning = any(has_text(message.get("reasoning_content")) for message in messages)
    tag = any(contains_think_tag(message.get("content")) for message in messages)
    return {"thinking": reasoning or tag, "thinking_status": "evaluated",
            "reasoning_content_present": reasoning, "think_tag_present": tag}


def classify_thinking_chunk(items):
    return [(line_number, classify_thinking(messages)) for line_number, messages in items]


def batches(items, size=256):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def classify_in_processes(items, workers):
    with Pool(processes=workers) as pool:
        for chunk in pool.imap(classify_thinking_chunk, batches(items), chunksize=1):
            yield from chunk


def parse_row(row, line_number):
    if "messages" in row:
        messages = row["messages"]
        tools = row.get("tools", [])
        if tools is None:
            tools = []
        if not isinstance(messages, list) or not messages or not all(
            isinstance(message, dict) and isinstance(message.get("role"), str)
            for message in messages
        ):
            raise ValueError(f"Line {line_number} needs a nonempty list of OpenAI messages")
        if not isinstance(tools, list):
            raise ValueError(f"Line {line_number} has a 'tools' field that is not a list")
        assistant_positions = [
            index for index, message in enumerate(messages)
            if message["role"] == "assistant"
        ]
        if not assistant_positions:
            raise ValueError(f"Line {line_number} has no assistant message to score")
        assistant_index = assistant_positions[-1]
        assistant = messages[assistant_index]
        answer_text = content_text(assistant.get("content"))
        tool_calls = assistant.get("tool_calls") or []
        output_text = "\n".join(part for part in (
            answer_text, compact_json(tool_calls) if tool_calls else ""
        ) if part.strip())
        if not output_text:
            raise ValueError(f"Line {line_number} has an empty final assistant output")
        previous_users = [
            message for message in messages[:assistant_index]
            if message["role"] == "user"
        ]
        question = content_text(previous_users[-1].get("content")) if previous_users else None
        # A tool call is an action, not a final user-facing answer.
        if tool_calls or not question or not answer_text.strip():
            question, answer = None, None
        else:
            answer = answer_text
        context = {"messages": messages}
        if "tools" in row:
            context["tools"] = tools
        return {
            "line_number": line_number, "format": "messages",
            "question": question, "answer": answer,
            "text": compact_json(context),
            "duplicate_text": compact_json(messages),
            "perplexity_text": output_text,
            "judge_context": compact_json(messages[:assistant_index]),
            "messages": messages, "tools": tools,
        }
    if isinstance(row.get("question"), str) and isinstance(row.get("answer"), str):
        question, answer = row["question"], row["answer"]
        if not question.strip() or not answer.strip():
            raise ValueError(f"Line {line_number} has an empty question or answer")
        text = question + "\n" + answer
        return {"line_number": line_number, "format": "question_answer",
                "question": question, "answer": answer, "text": text,
                "duplicate_text": text, "perplexity_text": answer,
                "judge_context": None, "messages": None, "tools": None}
    if isinstance(row.get("text"), str) and row["text"].strip():
        return {"line_number": line_number, "format": "text",
                "question": None, "answer": None, "text": row["text"],
                "duplicate_text": row["text"], "perplexity_text": row["text"],
                "judge_context": None, "messages": None, "tools": None}
    raise ValueError(
        f"Line {line_number} needs OpenAI messages, nonempty question and answer strings, "
        "or a nonempty text string"
    )


def resolve_inputs(patterns):
    files = set()
    for pattern in patterns:
        literal = Path(pattern)
        matches = [literal] if literal.is_file() else glob.glob(str(pattern), recursive=True)
        matched_files = [
            Path(match).resolve() for match in matches
            if Path(match).is_file() and Path(match).suffix.lower() == ".jsonl"
        ]
        if not matched_files:
            raise ValueError(f"No JSONL files matched: {pattern}")
        files.update(matched_files)
    return sorted(files, key=str)


def input_paths(path_or_paths):
    return [path_or_paths] if isinstance(path_or_paths, (str, Path)) else path_or_paths


def read_jsonl(path_or_paths, limit):
    rows = []
    for path in input_paths(path_or_paths):
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path} line {line_number} must be a JSON object")
                try:
                    parsed = parse_row(row, line_number)
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                parsed["source_file"] = str(path)
                rows.append(parsed)
                if limit is not None and len(rows) >= limit:
                    return rows
    return rows


def iter_jsonl_line_chunks(path_or_paths, limit, chunk_size=256):
    if limit == 0:
        return
    count = 0
    chunk = []
    for path in input_paths(path_or_paths):
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                chunk.append((str(path), line_number, line))
                count += 1
                if len(chunk) == chunk_size:
                    yield chunk
                    chunk = []
                if limit is not None and count >= limit:
                    if chunk:
                        yield chunk
                    return
    if chunk:
        yield chunk


def classify_jsonl_chunk(chunk):
    results = []
    for source_file, line_number, line in chunk:
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {source_file} line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{source_file} line {line_number} must be a JSON object")
        messages = row.get("messages")
        if "messages" in row and (
            not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages)
        ):
            raise ValueError(f"{source_file} line {line_number} needs a list of OpenAI messages")
        results.append((source_file, line_number, classify_thinking(messages)))
    return results


def mark_thinking(rows, limit, workers):
    selected_count = min(len(rows), limit) if limit is not None else len(rows)
    for row in rows:
        row.update({"thinking": None, "thinking_status": "skipped",
                    "reasoning_content_present": False, "think_tag_present": False})
    print(f"Checking thinking markers in {selected_count} samples...", flush=True)
    items = ((row["line_number"], row["messages"]) for row in rows[:selected_count])
    if selected_count >= 1000 and workers > 1:
        classified = classify_in_processes(items, workers)
    else:
        classified = (item for chunk in batches(items) for item in classify_thinking_chunk(chunk))
    for index, (_, flags) in enumerate(classified):
        rows[index].update(flags)


def add_thinking_count(counts, item):
    status = item["thinking_status"]
    if status == "evaluated":
        counts["thinking" if item["thinking"] else "non_thinking"] += 1
        counts["reasoning_content"] += bool(item["reasoning_content_present"])
        counts["think_tag"] += bool(item["think_tag_present"])
    else:
        counts[status] += 1


def thinking_counts(items):
    counts = {"thinking": 0, "non_thinking": 0, "not_applicable": 0,
              "skipped": 0, "reasoning_content": 0, "think_tag": 0}
    for item in items:
        add_thinking_count(counts, item)
    return counts


def thinking_summary(counts):
    evaluated = counts["thinking"] + counts["non_thinking"]
    return {"evaluated": evaluated, "thinking": counts["thinking"],
            "non_thinking": counts["non_thinking"],
            "thinking_percentage": 100 * counts["thinking"] / evaluated if evaluated else None,
            "non_thinking_percentage": 100 * counts["non_thinking"] / evaluated if evaluated else None,
            "reasoning_content_count": counts["reasoning_content"],
            "think_tag_count": counts["think_tag"],
            "not_applicable": counts["not_applicable"], "skipped": counts["skipped"]}


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def mark_duplicates(rows, threshold):
    """Find exact matches and fuzzy matches against earlier unique rows."""
    representatives = []
    representative_lines = []
    representative_files = []
    exact = {}
    for row in rows:
        normalized = normalize(row["duplicate_text"])
        row["duplicate_type"] = "unique"
        row["duplicate_of"] = None
        row["duplicate_source_file"] = None
        if normalized in exact:
            row["duplicate_type"] = "exact"
            row["duplicate_of"], row["duplicate_source_file"] = exact[normalized]
            continue
        if threshold < 1 and representatives:
            match = process.extractOne(
                normalized, representatives, scorer=fuzz.ratio,
                score_cutoff=threshold * 100
            )
            if match is not None:
                row["duplicate_type"] = "near"
                row["duplicate_of"] = representative_lines[match[2]]
                row["duplicate_source_file"] = representative_files[match[2]]
        exact[normalized] = (row["line_number"], row["source_file"])
        if row["duplicate_type"] == "unique":
            representatives.append(normalized)
            representative_lines.append(row["line_number"])
            representative_files.append(row["source_file"])


def post_json(session, base_url, path, payload, api_key, timeout):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    response = session.post(
        base_url.rstrip("/") + path, json=payload, headers=headers, timeout=timeout
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text[:500].replace("\n", " ")
        raise requests.HTTPError(f"{exc}; server response: {detail}", response=response) from exc
    return response.json()


def score_perplexity(session, base_url, model, text, api_key, timeout):
    # echo returns prompt token logprobs; the first token has no preceding context.
    response = post_json(session, base_url, "/completions", {
        "model": model, "prompt": text, "max_tokens": 0,
        "echo": True, "logprobs": 0,
    }, api_key, timeout)
    logprobs = response["choices"][0]["logprobs"]["token_logprobs"]
    values = [value for value in logprobs if value is not None]
    if not values or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        raise ValueError("vLLM returned no usable prompt token log probabilities")
    return math.exp(-statistics.mean(values)), len(values)


def count_context_tokens(tokenizer, row):
    if row["messages"] is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            options = {"tokenize": True, "add_generation_prompt": False}
            if row["tools"]:
                options["tools"] = row["tools"]
            tokens = tokenizer.apply_chat_template(row["messages"], **options)
            if isinstance(tokens, str) or len(tokens) < max(4, len(row["messages"])):
                raise ValueError("Chat template returned an implausible token count")
            return len(tokens), "chat_template"
        except Exception:
            # Some tokenizers have no chat template or cannot render tool calls.
            pass
    return len(tokenizer.encode(row["text"], add_special_tokens=True)), "serialized_text"


_CONTEXT_TOKENIZER = None


def init_context_tokenizer(tokenizer_name):
    global _CONTEXT_TOKENIZER
    _CONTEXT_TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_name)


def count_context_chunk(chunk):
    results = []
    for index, row_format, text in chunk:
        if row_format == "messages":
            sample = json.loads(text)
            row = {"messages": sample["messages"], "tools": sample.get("tools"), "text": text}
        else:
            row = {"messages": None, "tools": None, "text": text}
        results.append((index, *count_context_tokens(_CONTEXT_TOKENIZER, row)))
    return results


def context_row_from_record(record, line_number):
    if "messages" in record:
        messages = record["messages"]
        tools = record.get("tools", [])
        if tools is None:
            tools = []
        if not isinstance(messages, list) or not all(
            isinstance(message, dict) and isinstance(message.get("role"), str)
            for message in messages
        ):
            raise ValueError(f"Line {line_number} needs a list of OpenAI messages")
        if not isinstance(tools, list):
            raise ValueError(f"Line {line_number} has a 'tools' field that is not a list")
        context = {"messages": messages}
        if "tools" in record:
            context["tools"] = tools
        return {"messages": messages, "tools": tools, "text": compact_json(context)}
    if isinstance(record.get("question"), str) and isinstance(record.get("answer"), str):
        return {"messages": None, "tools": None,
                "text": record["question"] + "\n" + record["answer"]}
    if isinstance(record.get("text"), str):
        return {"messages": None, "tools": None, "text": record["text"]}
    raise ValueError(f"Line {line_number} needs messages, question and answer, or text")


def count_jsonl_context_chunk(chunk):
    results = []
    for source_file, line_number, line in chunk:
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {source_file} line {line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{source_file} line {line_number} must be a JSON object")
        try:
            row = context_row_from_record(record, line_number)
        except ValueError as exc:
            raise ValueError(f"{source_file}: {exc}") from exc
        results.append((source_file, line_number, *count_context_tokens(_CONTEXT_TOKENIZER, row)))
    return results


def count_and_classify_jsonl_chunk(chunk):
    results = []
    for source_file, line_number, line, run_context, run_thinking in chunk:
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {source_file} line {line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{source_file} line {line_number} must be a JSON object")
        token_count, method = None, None
        if run_context:
            try:
                row = context_row_from_record(record, line_number)
            except ValueError as exc:
                raise ValueError(f"{source_file}: {exc}") from exc
            token_count, method = count_context_tokens(_CONTEXT_TOKENIZER, row)
        if run_thinking:
            messages = record.get("messages")
            if "messages" in record and (
                not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages)
            ):
                raise ValueError(f"{source_file} line {line_number} needs a list of OpenAI messages")
            thinking = classify_thinking(messages)
        else:
            thinking = {"thinking": None, "thinking_status": "skipped",
                        "reasoning_content_present": False, "think_tag_present": False}
        results.append({"source_file": source_file, "line_number": line_number,
                        "context_tokens": token_count, "context_tokenization": method,
                        **thinking})
    return results


def count_context_rows(rows, tokenizer, tokenizer_name, workers, selected_count):
    token_counts = [(None, None)] * len(rows)
    if selected_count == 0:
        return token_counts
    with tqdm(total=selected_count, desc="Counting tokens", unit="sample",
              mininterval=1.0, dynamic_ncols=True) as progress:
        if workers == 1:
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            for index in range(selected_count):
                token_counts[index] = count_context_tokens(tokenizer, rows[index])
                progress.update(1)
        else:
            items = (
                (index, rows[index]["format"], rows[index]["text"])
                for index in range(selected_count)
            )
            with Pool(processes=workers, initializer=init_context_tokenizer,
                      initargs=(tokenizer_name,)) as pool:
                for chunk in pool.imap(count_context_chunk, batches(items, size=16), chunksize=1):
                    for index, count, method in chunk:
                        token_counts[index] = (count, method)
                    progress.update(len(chunk))
    return token_counts


def judge_alignment(session, base_url, model, question, answer, api_key, timeout,
                    conversation=None):
    user_prompt = ""
    if conversation is not None:
        user_prompt += f"Conversation before the answer (JSON):\n{conversation}\n\n"
    user_prompt += f"Question:\n{question}\n\nAnswer:\n{answer}"
    response = post_json(session, base_url, "/chat/completions", {
        "model": model,
        "messages": [
            {"role": "system", "content": (
                "Decide whether the answer addresses the question. An answer is aligned "
                "if it directly responds to the question, including a relevant refusal or "
                "an explicit statement that the answer is unknown. Do not judge factual "
                "correctness. Return JSON with a boolean 'aligned' and a short 'reason'."
            )},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 128,
        "response_format": {"type": "json_object"},
    }, api_key, timeout)
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            f"Judge returned empty content (finish_reason={choice.get('finish_reason')}, "
            f"reasoning_content={bool(message.get('reasoning_content'))})"
        )
    try:
        verdict = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Judge returned invalid JSON (finish_reason={choice.get('finish_reason')}): "
            f"{content[:200]!r}"
        ) from exc
    if type(verdict.get("aligned")) is not bool:
        raise ValueError("Judge response must contain a boolean 'aligned'")
    return verdict["aligned"], str(verdict.get("reason", ""))


def describe(values):
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    ordered = sorted(values)
    return {"count": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1], "max": max(values)}


def summarize(results):
    perplexities = [r["perplexity"] for r in results if r["perplexity"] is not None]
    lengths = [r["context_tokens"] for r in results if r["context_tokens"] is not None]
    aligned = sum(r["aligned"] is True for r in results)
    misaligned = sum(r["aligned"] is False for r in results)
    exact = sum(r["duplicate_type"] == "exact" for r in results)
    near = sum(r["duplicate_type"] == "near" for r in results)
    alignment_errors = [e for r in results for e in r["errors"] if e.startswith("alignment:")]
    perplexity_summary = describe(perplexities)
    perplexity_summary["skipped"] = sum(r["perplexity_status"] == "skipped" for r in results)
    context_summary = describe(lengths)
    context_summary["skipped"] = len(results) - len(lengths)
    diversity_count = sum(r["duplicate_type"] != "skipped" for r in results)
    return {
        "sample_count": len(results),
        "perplexity": perplexity_summary,
        "alignment": {"evaluated": aligned + misaligned, "aligned": aligned,
                      "misaligned": misaligned,
                      "aligned_rate": aligned / (aligned + misaligned) if aligned + misaligned else None,
                      "errors": len(alignment_errors),
                      "skipped": sum(r["alignment_status"] == "skipped" for r in results),
                      "not_applicable": sum(r["alignment_status"] == "not_applicable" for r in results),
                      "error_examples": list(dict.fromkeys(alignment_errors))[:3]},
        "diversity": {"evaluated": diversity_count,
                      "unique": diversity_count - exact - near,
                      "exact_duplicates": exact, "near_duplicates": near,
                      "duplicate_rate": (exact + near) / diversity_count if diversity_count else None,
                      "skipped": len(results) - diversity_count},
        "context_length": context_summary,
        "thinking": thinking_summary(thinking_counts(results)),
        "perplexity_errors": sum(any(e.startswith("perplexity:") for e in r["errors"]) for r in results),
    }


def save_histogram(values, title, xlabel, filename, output_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    if values:
        ax.hist(values, bins=min(30, max(1, math.ceil(math.sqrt(len(values))))),
                color="#4C78A8", edgecolor="white")
    else:
        ax.text(0.5, 0.5, "No values", ha="center", va="center", transform=ax.transAxes)
    ax.set(title=title, xlabel=xlabel, ylabel="Samples")
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=150)
    plt.close(fig)


def save_thinking_plot(stats, output_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    values = [stats["thinking_percentage"] or 0, stats["non_thinking_percentage"] or 0]
    bars = ax.bar(["Thinking", "Non-thinking"], values, color=["#4C78A8", "#F58518"])
    ax.bar_label(bars, labels=[
        f"{values[0]:.1f}% ({stats['thinking']})",
        f"{values[1]:.1f}% ({stats['non_thinking']})",
    ], padding=3)
    ax.set(title="Thinking versus non-thinking samples", ylabel="Percentage",
           ylim=(0, 110))
    fig.tight_layout()
    fig.savefig(output_dir / "thinking.png", dpi=150)
    plt.close(fig)


def save_plots(results, output_dir, thinking_stats):
    def bars(labels, values, title, filename):
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(labels, values, color="#4C78A8")
        ax.bar_label(bars, padding=3)
        ax.set(title=title, ylabel="Samples", ylim=(0, max(values, default=0) * 1.15 + 1))
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)

    save_histogram([r["perplexity"] for r in results if r["perplexity"] is not None],
                   "Assistant/text perplexity", "Perplexity", "perplexity.png", output_dir)
    bars(["Aligned", "Misaligned", "Error", "N/A", "Skipped"], [
        sum(r["aligned"] is True for r in results),
        sum(r["aligned"] is False for r in results),
        sum(any(e.startswith("alignment:") for e in r["errors"]) for r in results),
        sum(r["alignment_status"] == "not_applicable" for r in results),
        sum(r["alignment_status"] == "skipped" for r in results),
    ], "Question-answer alignment", "alignment.png")
    bars(["Unique", "Exact duplicate", "Near duplicate"], [
        sum(r["duplicate_type"] == status for r in results)
        for status in ("unique", "exact", "near")
    ], "Diversity", "diversity.png")
    save_histogram([r["context_tokens"] for r in results if r["context_tokens"] is not None],
                   "Context length", "Tokens", "context_length.png", output_dir)
    save_thinking_plot(thinking_stats, output_dir)


def evaluate_sample(row, context_tokens, tokenization, run_perplexity, run_alignment, args):
    result = {
        "source_file": row["source_file"],
        "line_number": row["line_number"],
        "format": row["format"],
        "context_tokens": context_tokens,
        "context_tokenization": tokenization,
        "perplexity": None, "perplexity_scored_tokens": 0,
        "perplexity_status": "error" if run_perplexity else "skipped",
        "aligned": None, "alignment_reason": None,
        "alignment_status": (
            "not_applicable" if row["question"] is None else
            "error" if run_alignment else "skipped"
        ),
        "thinking": row["thinking"],
        "thinking_status": row["thinking_status"],
        "reasoning_content_present": row["reasoning_content_present"],
        "think_tag_present": row["think_tag_present"],
        "duplicate_type": row["duplicate_type"],
        "duplicate_of": row["duplicate_of"], "errors": [],
        "duplicate_source_file": row["duplicate_source_file"],
    }
    if not run_perplexity and not run_alignment:
        return result
    # Each task owns its session; requests.Session is not shared across threads.
    with requests.Session() as session:
        if run_perplexity:
            try:
                result["perplexity"], result["perplexity_scored_tokens"] = score_perplexity(
                    session, args.base_url, args.model, row["perplexity_text"],
                    args.api_key, args.timeout
                )
                result["perplexity_status"] = "evaluated"
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
                result["errors"].append(f"perplexity: {exc}")
        if run_alignment:
            try:
                result["aligned"], result["alignment_reason"] = judge_alignment(
                    session, args.judge_base_url or args.base_url, args.judge_model,
                    row["question"], row["answer"], args.api_key, args.timeout,
                    row["judge_context"]
                )
                result["alignment_status"] = "evaluated"
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
                result["errors"].append(f"alignment: {exc}")
    return result


def evaluate(rows, tokenizer, args):
    mark_thinking(rows, args.thinking_limit, args.thinking_workers)
    diversity_count = min(len(rows), args.diversity_limit) if args.diversity_limit is not None else len(rows)
    for row in rows:
        row["duplicate_type"] = "skipped"
        row["duplicate_of"] = None
        row["duplicate_source_file"] = None
    print(f"Checking duplicates across {diversity_count} samples...", flush=True)
    duplicate_start = time.perf_counter()
    mark_duplicates(rows[:diversity_count], args.near_duplicate_threshold)
    print(f"Duplicate check finished in {time.perf_counter() - duplicate_start:.1f}s", flush=True)
    evaluation_start = time.perf_counter()
    interactive = sys.stderr.isatty()
    context_count = min(len(rows), args.context_length_limit) if args.context_length_limit is not None else len(rows)
    print(f"Counting context length for {context_count} samples with "
          f"{args.context_workers} process(es)...", flush=True)
    token_counts = count_context_rows(
        rows, tokenizer, getattr(args, "tokenizer", None) or args.model,
        args.context_workers, context_count
    )
    results = [None] * len(rows)
    alignment_selected = 0
    selections = []
    for index, row in enumerate(rows):
        run_perplexity = args.perplexity_limit is None or index < args.perplexity_limit
        run_alignment = row["question"] is not None and (
            args.alignment_limit is None or alignment_selected < args.alignment_limit
        )
        if run_alignment:
            alignment_selected += 1
        selections.append((run_perplexity, run_alignment))
    remote_count = sum(any(selection) for selection in selections)
    print(f"Evaluating {remote_count} samples with {args.workers} concurrent workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor, tqdm(
        total=remote_count, desc="Evaluating", unit="sample", disable=not interactive
    ) as progress:
        futures = {}
        for index, row in enumerate(rows):
            arguments = (row, *token_counts[index], *selections[index], args)
            if any(selections[index]):
                futures[executor.submit(evaluate_sample, *arguments)] = index
            else:
                results[index] = evaluate_sample(*arguments)
        for completed, future in enumerate(as_completed(futures), 1):
            index = futures[future]
            result = future.result()
            results[index] = result
            progress.set_postfix_str(f"last_line={result['line_number']}", refresh=False)
            progress.update(1)
            if not interactive and (completed % 10 == 0 or completed == remote_count):
                print(f"Evaluated {completed}/{remote_count} remote samples", flush=True)
    print(f"Metric evaluation finished in {time.perf_counter() - evaluation_start:.1f}s", flush=True)
    return results


def evaluate_thinking_only(args):
    limit = args.limit
    if args.thinking_limit is not None:
        limit = min(limit, args.thinking_limit) if limit is not None else args.thinking_limit
    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = thinking_counts([])
    sample_count = 0
    interactive = sys.stderr.isatty()
    with (args.output_dir / "per_sample.jsonl").open("w", encoding="utf-8") as handle, tqdm(
        total=limit, desc="Checking thinking", unit="sample", disable=not interactive
    ) as progress:
        with Pool(processes=args.thinking_workers) as pool:
            for chunk in pool.imap(
                classify_jsonl_chunk, iter_jsonl_line_chunks(args.input, limit), chunksize=1
            ):
                for source_file, line_number, flags in chunk:
                    result = {"source_file": source_file, "line_number": line_number, **flags}
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    add_thinking_count(counts, result)
                    sample_count += 1
                    progress.update(1)
                    if not interactive and sample_count % 10000 == 0:
                        print(f"Checked {sample_count} samples", flush=True)
    summary = {"sample_count": sample_count, "file_count": len(args.input),
               "thinking": thinking_summary(counts)}
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    save_thinking_plot(summary["thinking"], args.output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Saved thinking results to {args.output_dir.resolve()}")
    return 0


def evaluate_context_only(args):
    limit = args.limit
    if args.context_length_limit is not None:
        limit = min(limit, args.context_length_limit) if limit is not None else args.context_length_limit
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lengths = []
    print(f"Counting context length with {args.context_workers} process(es)...", flush=True)
    with (args.output_dir / "per_sample.jsonl").open("w", encoding="utf-8") as handle, tqdm(
        total=limit, desc="Counting tokens", unit="sample",
        mininterval=1.0, dynamic_ncols=True
    ) as progress:
        def write_results(chunks):
            for chunk in chunks:
                for source_file, line_number, token_count, method in chunk:
                    handle.write(json.dumps({
                        "source_file": source_file, "line_number": line_number,
                        "context_tokens": token_count,
                        "context_tokenization": method,
                    }) + "\n")
                    lengths.append(token_count)
                    progress.update(1)

        chunks = iter_jsonl_line_chunks(args.input, limit, chunk_size=32)
        if args.context_workers == 1:
            init_context_tokenizer(args.tokenizer or args.model)
            write_results(map(count_jsonl_context_chunk, chunks))
        else:
            with Pool(processes=args.context_workers, initializer=init_context_tokenizer,
                      initargs=(args.tokenizer or args.model,)) as pool:
                write_results(pool.imap(count_jsonl_context_chunk, chunks, chunksize=1))
    summary = {"sample_count": len(lengths), "file_count": len(args.input),
               "context_length": describe(lengths)}
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    save_histogram(lengths, "Context length", "Tokens", "context_length.png", args.output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Saved context-length results to {args.output_dir.resolve()}")
    return 0


def evaluate_local_only(args):
    limit = args.limit
    if args.context_length_limit is not None and args.thinking_limit is not None:
        selected = max(args.context_length_limit, args.thinking_limit)
        limit = min(limit, selected) if limit is not None else selected
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lengths = []
    counts = thinking_counts([])
    sample_count = 0
    print(f"Checking context length and thinking with {args.context_workers} process(es)...",
          flush=True)

    def input_chunks():
        index = 0
        for chunk in iter_jsonl_line_chunks(args.input, limit, chunk_size=32):
            selected_chunk = []
            for source_file, line_number, line in chunk:
                run_context = args.context_length_limit is None or index < args.context_length_limit
                run_thinking = args.thinking_limit is None or index < args.thinking_limit
                selected_chunk.append((source_file, line_number, line, run_context, run_thinking))
                index += 1
            yield selected_chunk

    with (args.output_dir / "per_sample.jsonl").open("w", encoding="utf-8") as handle, tqdm(
        total=limit, desc="Checking local metrics", unit="sample",
        mininterval=1.0, dynamic_ncols=True
    ) as progress:
        def write_results(chunks):
            nonlocal sample_count
            for chunk in chunks:
                for result in chunk:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    if result["context_tokens"] is not None:
                        lengths.append(result["context_tokens"])
                    add_thinking_count(counts, result)
                    sample_count += 1
                    progress.update(1)

        if args.context_workers == 1:
            init_context_tokenizer(args.tokenizer or args.model)
            write_results(map(count_and_classify_jsonl_chunk, input_chunks()))
        else:
            with Pool(processes=args.context_workers, initializer=init_context_tokenizer,
                      initargs=(args.tokenizer or args.model,)) as pool:
                write_results(pool.imap(count_and_classify_jsonl_chunk, input_chunks(), chunksize=1))
    context_stats = describe(lengths)
    context_stats["skipped"] = sample_count - len(lengths)
    summary = {"sample_count": sample_count, "file_count": len(args.input),
               "context_length": context_stats, "thinking": thinking_summary(counts)}
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    save_histogram(lengths, "Context length", "Tokens", "context_length.png", args.output_dir)
    save_thinking_plot(summary["thinking"], args.output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Saved local results to {args.output_dir.resolve()}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", help="JSONL files or quoted glob patterns")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation_output"))
    parser.add_argument("--limit", type=int, help="Evaluate at most this many nonblank rows")
    parser.add_argument("--perplexity-limit", type=int,
                        help="Score perplexity for at most this many loaded rows")
    parser.add_argument("--alignment-limit", type=int,
                        help="Judge at most this many eligible question-answer rows")
    parser.add_argument("--diversity-limit", type=int,
                        help="Check duplicates among at most this many loaded rows")
    parser.add_argument("--context-length-limit", type=int,
                        help="Count tokens for at most this many loaded rows")
    parser.add_argument("--context-workers", type=int, default=1,
                        help="Processes for context token counting (default: 1)")
    parser.add_argument("--thinking-limit", type=int,
                        help="Check thinking status for at most this many loaded rows")
    local_modes = parser.add_mutually_exclusive_group()
    local_modes.add_argument("--thinking-only", action="store_true",
                             help="Stream thinking evaluation without vLLM or a tokenizer")
    local_modes.add_argument("--context-only", action="store_true",
                             help="Stream context-length evaluation without vLLM")
    local_modes.add_argument("--local-only", action="store_true",
                             help="Stream context-length and thinking evaluation without vLLM")
    parser.add_argument("--thinking-workers", type=int, default=4,
                        help="Processes for large thinking evaluations (default: 4)")
    parser.add_argument("--base-url", help="vLLM OpenAI API base URL, e.g. http://localhost:8000/v1")
    parser.add_argument("--model", help="Model name served by vLLM for perplexity")
    parser.add_argument("--judge-model", help="Model name served by vLLM for alignment")
    parser.add_argument("--judge-base-url", help="Optional separate vLLM OpenAI API base URL for the judge")
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer name or local path; defaults to --model")
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--timeout", type=float, default=120, help="HTTP request timeout in seconds")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent HTTP workers (default: 4; use 1 for sequential requests)")
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.9,
                        help="Sequence similarity threshold, between 0 and 1 (default: 0.9)")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    for name in ("perplexity_limit", "alignment_limit", "diversity_limit",
                 "context_length_limit", "thinking_limit"):
        value = getattr(args, name)
        if value is not None and value < 0:
            parser.error(f"--{name.replace('_', '-')} must be at least 0")
    if not 0 < args.near_duplicate_threshold <= 1:
        parser.error("--near-duplicate-threshold must be in (0, 1]")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.thinking_workers < 1:
        parser.error("--thinking-workers must be at least 1")
    if args.context_workers < 1:
        parser.error("--context-workers must be at least 1")
    try:
        args.input = resolve_inputs(args.input)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Matched {len(args.input)} JSONL file(s).", flush=True)
    if args.thinking_only:
        return evaluate_thinking_only(args)
    if args.context_only:
        if not (args.tokenizer or args.model):
            parser.error("--tokenizer or --model is required with --context-only")
        return evaluate_context_only(args)
    if args.local_only:
        if not (args.tokenizer or args.model):
            parser.error("--tokenizer or --model is required with --local-only")
        return evaluate_local_only(args)
    for name in ("base_url", "model", "judge_model"):
        if not getattr(args, name):
            parser.error(f"--{name.replace('_', '-')} is required for full evaluation")
    rows = read_jsonl(args.input, args.limit)
    if not rows:
        parser.error("input contains no samples")
    print(f"Loaded {len(rows)} samples.", flush=True)
    tokenizer = None
    if args.context_workers == 1 and args.context_length_limit != 0:
        print("Loading tokenizer...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = evaluate(rows, tokenizer, args)
    summary = summarize(results)
    summary["file_count"] = len(args.input)
    print("Writing results and charts...", flush=True)
    with (args.output_dir / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_plots(results, args.output_dir, summary["thinking"])
    print(json.dumps(summary, indent=2))
    print(f"Saved results and PNGs to {args.output_dir.resolve()}")
    return 1 if summary["perplexity_errors"] or summary["alignment"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
