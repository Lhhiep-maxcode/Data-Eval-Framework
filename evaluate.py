"""Evaluate a JSONL dataset using a vLLM server and a local tokenizer."""

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def read_jsonl(path, limit):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} must be a JSON object")
            rows.append(parse_row(row, line_number))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def mark_duplicates(rows, threshold):
    """Find exact matches and fuzzy matches against earlier unique rows."""
    representatives = []
    representative_lines = []
    exact = {}
    for row in rows:
        normalized = normalize(row["duplicate_text"])
        row["duplicate_type"] = "unique"
        row["duplicate_of"] = None
        if normalized in exact:
            row["duplicate_type"] = "exact"
            row["duplicate_of"] = exact[normalized]
            continue
        if threshold < 1 and representatives:
            match = process.extractOne(
                normalized, representatives, scorer=fuzz.ratio,
                score_cutoff=threshold * 100
            )
            if match is not None:
                row["duplicate_type"] = "near"
                row["duplicate_of"] = representative_lines[match[2]]
        exact[normalized] = row["line_number"]
        if row["duplicate_type"] == "unique":
            representatives.append(normalized)
            representative_lines.append(row["line_number"])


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
        "perplexity_errors": sum(any(e.startswith("perplexity:") for e in r["errors"]) for r in results),
    }


def save_plots(results, output_dir):
    def histogram(values, title, xlabel, filename):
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

    def bars(labels, values, title, filename):
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(labels, values, color="#4C78A8")
        ax.bar_label(bars, padding=3)
        ax.set(title=title, ylabel="Samples", ylim=(0, max(values, default=0) * 1.15 + 1))
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)

    histogram([r["perplexity"] for r in results if r["perplexity"] is not None],
              "Assistant/text perplexity", "Perplexity", "perplexity.png")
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
    histogram([r["context_tokens"] for r in results if r["context_tokens"] is not None], "Context length",
              "Tokens", "context_length.png")


def evaluate_sample(row, context_tokens, tokenization, run_perplexity, run_alignment, args):
    result = {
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
        "duplicate_type": row["duplicate_type"],
        "duplicate_of": row["duplicate_of"], "errors": [],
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
    diversity_count = min(len(rows), args.diversity_limit) if args.diversity_limit is not None else len(rows)
    for row in rows:
        row["duplicate_type"] = "skipped"
        row["duplicate_of"] = None
    print(f"Checking duplicates across {diversity_count} samples...", flush=True)
    duplicate_start = time.perf_counter()
    mark_duplicates(rows[:diversity_count], args.near_duplicate_threshold)
    print(f"Duplicate check finished in {time.perf_counter() - duplicate_start:.1f}s", flush=True)
    evaluation_start = time.perf_counter()
    interactive = sys.stderr.isatty()
    # Keep tokenizer work on the main thread; only the HTTP calls run concurrently.
    context_count = min(len(rows), args.context_length_limit) if args.context_length_limit is not None else len(rows)
    print(f"Counting context length for {context_count} samples...", flush=True)
    token_counts = [
        count_context_tokens(tokenizer, row) if index < context_count else (None, None)
        for index, row in enumerate(rows)
    ]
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input JSONL file")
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
    parser.add_argument("--base-url", required=True, help="vLLM OpenAI API base URL, e.g. http://localhost:8000/v1")
    parser.add_argument("--model", required=True, help="Model name served by vLLM for perplexity")
    parser.add_argument("--judge-model", required=True, help="Model name served by vLLM for alignment")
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
    for name in ("perplexity_limit", "alignment_limit", "diversity_limit", "context_length_limit"):
        value = getattr(args, name)
        if value is not None and value < 0:
            parser.error(f"--{name.replace('_', '-')} must be at least 0")
    if not 0 < args.near_duplicate_threshold <= 1:
        parser.error("--near-duplicate-threshold must be in (0, 1]")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    rows = read_jsonl(args.input, args.limit)
    if not rows:
        parser.error("input contains no samples")
    print(f"Loaded {len(rows)} samples. Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = evaluate(rows, tokenizer, args)
    summary = summarize(results)
    print("Writing results and charts...", flush=True)
    with (args.output_dir / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_plots(results, args.output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Saved results and PNGs to {args.output_dir.resolve()}")
    return 1 if summary["perplexity_errors"] or summary["alignment"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
