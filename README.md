# Data evaluation CLI

Evaluate a JSONL file for perplexity, question-answer alignment, duplicate/near-duplicate content, and token length. Perplexity and alignment use vLLM's OpenAI-compatible API. Duplicate detection uses normalized text and local RapidFuzz comparisons; token length uses a Hugging Face tokenizer.

## Input

Each nonblank line is one sample. The preferred format is an OpenAI conversation with `messages` and, optionally, `tools`:

```jsonl
{"messages":[{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"Paris."}],"tools":[]}
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"Four."}],"tools":[]}
```

The script scores the **last assistant message** in each conversation. For perplexity, it uses that message's text and tool calls. For alignment, it compares a final text answer with the latest preceding user message and includes the earlier conversation (including tool results) for the judge. A final assistant tool call without a user-facing answer gets alignment N/A. The `tools` definitions count toward context length, but duplicate detection compares messages without the repeated tool definitions.

Context length uses the tokenizer's chat template with `tools` when available. If the tokenizer cannot render the chat, it counts tokens in a compact JSON serialization of `messages` and `tools`; `context_tokenization` in each result identifies the method. Use the tokenizer and chat template that match your vLLM server for meaningful token counts.

The older `{"question":"...","answer":"..."}` and `{"text":"..."}` rows are also accepted. For question-answer rows, perplexity is computed on the answer alone and context length on `question + "\n" + answer`. Text rows use `text` for both and have alignment N/A. Perplexity is `exp(-mean(prompt token logprob))`; the first token's missing logprob is omitted. It measures likelihood under the chosen model, not answer correctness.

## Run

```powershell
python -m pip install -r requirements.txt
python evaluate.py data.jsonl --limit 100 --base-url http://localhost:8000/v1 --model your-perplexity-model --judge-model your-judge-model --tokenizer your-tokenizer --output-dir results
```

`--tokenizer` defaults to `--model`. If the judge is on another server, use `--judge-base-url http://localhost:8001/v1`. Set `VLLM_API_KEY` or pass `--api-key` when the server requires authentication. `--near-duplicate-threshold` defaults to `0.9`; higher values require closer matches. Set it to `1` for fast exact-only duplicate detection. `--limit` counts nonblank JSONL rows. A vLLM model used for perplexity must support `/v1/completions` with echoed prompt log probabilities. The judge must support `/v1/chat/completions` with JSON object responses.

Use separate metric limits within the rows loaded by `--limit`. For example, `--limit 10000 --perplexity-limit 10000 --alignment-limit 100 --diversity-limit 100` scores 10,000 rows for perplexity, judges the first 100 eligible final text answers, and checks duplicates among the first 100 rows. `--context-length-limit` caps token counting in the same way. Omitted metric limits use all loaded rows; `0` skips a metric. Skipped rows are marked in `per_sample.jsonl` and counted separately in `summary.json`. Alignment errors include server response details, and the summary shows a few examples.

Remote evaluation uses four concurrent HTTP workers by default. Use `--workers 8` if your vLLM server can handle more simultaneous requests, or `--workers 1` for sequential requests. The tokenizer and duplicate checks run before the remote phase. Results are written in input order even when requests finish out of order.

The output directory contains `per_sample.jsonl`, `summary.json`, and four PNGs: `perplexity.png`, `alignment.png`, `diversity.png`, and `context_length.png`. Each row records the source line number and any metric errors. A failed remote metric is reported as an error rather than a score, and the process exits nonzero after writing the available results.

In a terminal, `tqdm` shows completed samples, speed, ETA, and the latest completed source line. When output is redirected to a log, the script prints a progress line every 10 completed samples.

Near duplicates are matched against earlier unique rows using RapidFuzz's normalized character similarity. This still has quadratic worst-case comparisons across many unique samples, but the comparisons run in optimized native code. The duplicate check duration is printed before remote evaluation starts.
