# Data utilities

This repository has three JSONL tools:

- `data_sampling.py` samples OpenAI-format conversations from multiple sources using a YAML plan.
- `data_excluding.py` writes the original rows left after removing sampled rows.
- `evaluate.py` measures dataset quality with local checks and optional vLLM calls.

## Install

```bash
python -m pip install -r requirements.txt
```

## Sample data

Edit [config/sampling.yaml](config/sampling.yaml), then run:

```bash
python data_sampling.py config/sampling.yaml --global-workers 2 --micro-workers 4
```

The example config is `config/sampling.yaml`. The script's config argument defaults to `sampling.yaml` when omitted. Set `global_workers` and `micro_workers` in the YAML file, or override them with the two CLI flags. Relative paths in the YAML file are resolved from the YAML file's directory. The command prints the persistent log path when sampling begins.

To continue a run, set `resume: true` in the YAML file or pass `--resume` on the command line:

```bash
python data_sampling.py config/sampling.yaml --resume
```

In sample-count mode, the sampler checks whether each existing output has the requested row count and `think`/`no_think` split. In GiB mode, it checks a checkpoint beside each completed output (`output.jsonl.sampling.json`) and verifies the output's row counts and byte sizes. The checkpoint also records any natural-ratio fallback or source shortfall. Matching outputs are reused. Missing or mismatched outputs are sampled again. The progress bar and log show the resume check; the summary records `resumed_sources` and each source's `status`. For a resumed source, `eligible` is `null`. Context lengths and the PNG chart are still computed from all final output files when `tokenizer` is configured.

For `distribution: natural` in sample-count mode, resume scans the eligible input again to calculate the expected split, then skips rewriting an output that already matches it. GiB mode can reuse its saved natural split directly from the checkpoint.

The sampler appends timestamped progress to `log_path`, including each source's start and finish, eligible and selected counts, periodic processed-row totals, and errors. The `tqdm` bars remain visible in the terminal. To watch the log while the sampler runs, use `tail -f sampled_data/sampling.log` in Bash or `Get-Content sampled_data/sampling.log -Wait` in PowerShell.

### Percentage mode

```yaml
summary_path: sampled_data/sampling_summary.json
log_path: sampled_data/sampling.log
log_interval_seconds: 30
tokenizer: /path/to/tokenizer
mode: percentage
total_samples: 1000
seed: 42
global_workers: 2
micro_workers: 4
sources:
  - input_path: 'data/source_a/**/*.jsonl'
    output_path: sampled_data/source_a.jsonl
    source_total: 50
    no_think: 60
    think: 40
    min_context_length: -1
    max_context_length: 8192
  - input_path: data/source_b.jsonl
    output_path: sampled_data/source_b.jsonl
    source_total: 50
    no_think: 50
    think: 50
    min_context_length: 128
    max_context_length: -1
```

The `source_total` values add to **100%**, so each source receives 500 of the 1,000 rows. Within source A, 60% are non-thinking (300 rows) and 40% are thinking (200 rows). Source B contributes 250 of each. Each source using a fixed split must have `think` and `no_think` values that add to **100%**. A glob's allocation applies across all matched files, which are merged into that source's `output_path`.

### Absolute mode

Change `mode` to `absolute` and express each `source_total` as a row count. The `think` and `no_think` values remain percentages:

```yaml
summary_path: sampled_data/sampling_summary.json
log_path: sampled_data/sampling.log
log_interval_seconds: 30
mode: absolute
total_samples: 1000
seed: 42
global_workers: 2
micro_workers: 4
sources:
  - input_path: 'data/source_a/**/*.jsonl'
    output_path: sampled_data/source_a.jsonl
    source_total: 500
    no_think: 60
    think: 40
    min_context_length: -1
    max_context_length: -1
  - input_path: data/source_b.jsonl
    output_path: sampled_data/source_b.jsonl
    source_total: 500
    no_think: 50
    think: 50
    min_context_length: -1
    max_context_length: -1
```

The two `source_total` counts add to **1,000**. No tokenizer is needed when every context bound is `-1`, but a tokenizer is needed to produce the context-length chart.

### Sample by output size in GiB

Set `sampling_unit: gib` and use `total_gib` instead of `total_samples`. Size means the actual UTF-8 JSONL output file size, including each row's newline. In `percentage` mode, `source_total` is a percentage of `total_gib`:

```yaml
sampling_unit: gib
mode: percentage
total_gib: 10
resume: true
sources:
  - input_path: '/datasets/source_a/**/*.jsonl'
    output_path: /samples/source_a.jsonl
    source_total: 60
    no_think: 70
    think: 30
  - input_path: '/datasets/source_b/**/*.jsonl'
    output_path: /samples/source_b.jsonl
    source_total: 40
    no_think: 50
    think: 50
```

This requests about 6 GiB from source A and 4 GiB from source B. Within source A, 70% of the requested *bytes* are non-thinking. In `absolute` mode, `source_total` is a GiB amount, and all source amounts must add to `total_gib`. For example, change `mode` to `absolute` and use `source_total: 6` and `source_total: 4` above. Decimal GiB values such as `0.5` are accepted; write numbers without thousands separators.

Whole JSONL rows are kept. A row may cross a byte target when including it gets closer to that target, so an output can be slightly larger than requested. If a source has fewer eligible bytes than its quota, the sampler writes *all* its eligible rows and reports the shortfall; it does not transfer that quota to another source. The summary includes `target_bytes`, `sampled_bytes`, `shortfall_bytes`, `excess_bytes`, and per-source byte figures. In GiB mode, the overall thinking percentages are based on output bytes; the summary also includes row counts. GiB resume uses one small `.sampling.json` file beside each output JSONL file.

### Use a source's natural thinking distribution

Set `distribution: natural` on that source and omit both `think` and `no_think`:

```yaml
sampling_unit: gib
mode: percentage
total_gib: 10
sources:
  - input_path: '/datasets/source_a/**/*.jsonl'
    output_path: /samples/source_a.jsonl
    source_total: 60
    distribution: natural
  - input_path: '/datasets/source_b/**/*.jsonl'
    output_path: /samples/source_b.jsonl
    source_total: 40
    think: 30
    no_think: 70
```

Source A automatically uses its eligible data's natural split; source B uses a fixed 30/70 split. The natural split is measured after context filtering, invalid-row exclusion, and tool-argument conversion. With `sampling_unit: samples`, it uses row counts. With `sampling_unit: gib`, it uses output bytes. Row rounding or whole-row size limits can make the final split slightly different. `source_total` keeps its usual meaning in both percentage and absolute modes.

The log records the eligible thinking and non-thinking totals. The summary marks the source as `distribution: natural` and reports the calculated bucket quotas and actual output in `requested_sample_counts`/`requested_sample_bytes` and `sampled`/`sampled_bytes`. Its configured `think_percentage` and `no_think_percentage` are `null` because no fixed percentages were requested. Choosing a natural distribution does not count as a ratio fallback.

### Sampling YAML fields

| Field | Meaning |
| --- | --- |
| `summary_path` | JSON summary path; default `sampling_summary.json` beside the YAML file |
| `log_path` | Append-only progress log path; default `sampling.log` beside the YAML file |
| `log_interval_seconds` | Heartbeat interval for progress in both scans; positive number, default `30` |
| `tokenizer` | Hugging Face tokenizer ID or local directory; required for context filtering or the sampled context-length chart |
| `mode` | `percentage` or `absolute` |
| `sampling_unit` | `samples` (default) for row-count quotas or `gib` for output-file-size quotas |
| `total_samples` | Required positive integer when `sampling_unit: samples`; omit in GiB mode |
| `total_gib` | Required positive GiB amount when `sampling_unit: gib`; omit in sample-count mode |
| `seed` | Integer random seed for repeatable sampling; default `42` |
| `global_workers` | Maximum source entries processed simultaneously; default `1`; override with CLI `--global-workers N` |
| `micro_workers` | Processing lanes for each active source; default `1`; override with CLI `--micro-workers N` |
| `resume` | `true` to reuse matching completed outputs; default `false`; CLI `--resume` enables it. GiB mode uses a checkpoint beside each output |
| `sources` | List of source entries; each entry has its own input and output path |
| `sources[].input_path` | One JSONL file or a recursive glob matching several JSONL files |
| `sources[].output_path` | One concrete `.jsonl` file for all sampled rows from that source entry |
| `sources[].source_total` | In percentage mode, the source's share of the total (all shares sum to 100). In absolute mode, its row count or GiB amount (all values sum to `total_samples` or `total_gib`) |
| `sources[].distribution` | `fixed` (default) uses explicit percentages; `natural` derives the split from eligible rows or bytes |
| `sources[].think` | Required for `fixed`: percentage of this source's allocated rows or bytes that should be thinking, from 0 to 100. Omit for `natural` |
| `sources[].no_think` | Required for `fixed`: non-thinking percentage; together with `think`, must sum to 100. Omit for `natural` |
| `sources[].min_context_length` | Inclusive minimum tokens after the chat template; `-1` disables the minimum; default `-1` |
| `sources[].max_context_length` | Inclusive maximum tokens after the chat template; `-1` disables the maximum; default `-1` |

The sampler automatically converts JSON strings in `messages[].tool_calls[].function.arguments` into JSON objects before applying the chat template. It also handles the legacy `messages[].function_call.arguments` field. For example, `"arguments": "{\"query\": \"hello\"}"` becomes `"arguments": {"query": "hello"}` in the output. Existing argument objects, tool definitions, and tool response content keep their values. Invalid JSON arguments or arguments that are not objects make that row ineligible and increment `invalid_sample_errors`; other rows continue processing.

This conversion runs in the existing micro workers and also applies when context filtering is disabled. Selected rows are saved with the converted arguments, and GiB quotas use their converted UTF-8 output sizes. Input files are not modified. Resume resamples older outputs with string arguments so the resulting outputs contain objects. No additional flag is needed.

A sample is thinking when any message has nonempty `reasoning_content` or contains `</think>` in `content`. The sampler checks each row's `messages` and optional `tools` fields. Rows with invalid JSON, missing or invalid `messages`, or invalid `tools` are excluded and counted in `invalid_sample_errors`. When a context bound is active, it uses `tokenizer.apply_chat_template(..., tokenize=True)` and passes the `tools` definitions. Rows whose chat template fails are excluded and counted in `chat_template_errors`. These counts appear per source in the summary and log. A failure to load the tokenizer still stops the run. Filtering happens before quotas are filled. If a source has fewer eligible rows than its `source_total` allocation, the sampler skips that entire source and continues with the others. Its output file is empty and its `status` is `skipped_insufficient_rows`. The summary reports requested `total_samples`, actual `sampled_total`, `shortfall`, and per-source `source_shortfall`. Missing samples are not reassigned to other sources. The tool scans input twice: first to count eligible rows, then to write the selected rows. Both scans can run multiple source entries at once; each active source processes its own file chunks in parallel. With `global_workers: 2` and `micro_workers: 4`, up to eight processing lanes run at once. If there are fewer than two source entries, fewer lanes are active. Each process using context filters loads its own tokenizer, so choose counts that fit available memory. Output stays in source order and is repeatable for the same seed, regardless of worker counts.

If a source has enough eligible rows overall but cannot fill its requested `think`/`no_think` split, the sampler uses that source's natural ratio among eligible rows after context filtering. For example, if 2 of 10 eligible rows are thinking and the source needs 6 rows, a requested 50/50 split needs 3 thinking rows and cannot be met. The fallback selects 1 thinking and 5 non-thinking rows (the rounded 20/80 natural ratio). This fallback changes only that source's split; its total allocation stays at 6. The log records a warning, and the summary shows `requested_sample_counts`, actual `sampled` counts, and `ratio_fallback_used`. Because resume checks the **requested** split, an output produced with the natural-ratio fallback will be sampled again on a later resume run.

When percentages produce fractional rows, the sampler first rounds source allocations, then rounds each source's thinking split. It uses the largest remainders at each step, so the requested `total_samples` and every source allocation remain exact. Ties follow source order; within a source, `no_think` receives a tied remainder first. The summary reports each source's requested `source_total`, allocated row count, and final thinking counts.

The summary also reports the **overall** `thinking` counts and percentages from the final sampled rows. With `tokenizer` configured, the sampler counts context tokens for those selected rows, reports their count, mean, median, 95th percentile, and maximum in `context_length`, and saves a bar histogram named `sampling_context_length.png` beside `summary_path`. This works even when both context filters are `-1`. Without a tokenizer, `context_length.status` is `not_configured` and no context-length PNG is created.

For example, `input_path: '/datasets/legal/**/*.jsonl'` and `output_path: '/results/legal.jsonl'` combine selected rows from every matching input file into `/results/legal.jsonl`. Input files are read in sorted path order, and selected rows preserve that order. Each source entry needs a distinct output file; overlapping input patterns and outputs that overwrite any input are rejected. The tool replaces the configured output files unless they satisfy an enabled resume check; the summary file is updated on every run. The summary records eligible and selected counts, the matched input files, and each source's output path.

## Exclude sampled data

Use quoted globs to match all original and sampled JSONL files. Pass an output directory; the command recreates each original file's path relative to the fixed prefix before the first wildcard in `--original`:

```bash
python data_excluding.py \
  --original '/datasets/original/**/*.jsonl' \
  --sampled '/datasets/sampled/**/*.jsonl' \
  --output-dir /datasets/remaining \
  --workers 8 \
  --temp-dir /local/scratch \
  --log-interval-seconds 30
```

For example, `/datasets/original/team/a.jsonl` becomes `/datasets/remaining/team/a.jsonl`. An original file with no remaining rows becomes an empty JSONL file. For a literal original file path, its parent directory is the root. By default, each sampled copy removes one matching original copy. Add `--remove-all-matches` to remove every original copy of a sampled row. Matching compares the exact row text, ignoring only the final newline. Rows whose tool arguments were converted by `data_sampling.py` differ from their original text and will not match those original rows. Different JSON whitespace or key order also prevents a match. Blank lines are ignored for matching and preserved in output files.

The command uses worker processes to partition files and NumPy arrays to match hashes in batches. It then copies the kept byte ranges in large blocks. Use `--temp-dir` to place temporary hash indexes on fast local storage; without it, indexes are placed beside the output directory. The indexes are removed when the command finishes. Allow roughly 32 bytes per sampled row plus 48 bytes per original and removed row for these indexes, as well as memory for the largest hash partition in each active worker. Final output files are staged beside the output directory, so that location also needs enough space for the remaining data. Existing corresponding files are replaced; unrelated JSONL files in the output directory cause an error. The summary is saved beside the output directory as `remaining.summary.json` by default, or at `--summary PATH`. It reports original, sampled, removed, remaining, and unmatched sampled row counts.

Progress bars show bytes read during indexing, matching work, and bytes processed while writing. A timestamped progress log is saved beside the output directory as `remaining.log`; use `--log-path PATH` to change it and `--log-interval-seconds N` to change the heartbeat interval. For the example above, watch it with `tail -f /datasets/remaining.log`. The log records progress while worker tasks are still running, and the summary reports the number of worker processes. Using more workers can increase storage traffic, so start with 4 to 8 on shared storage.

## Evaluate data

`evaluate.py` evaluates JSONL datasets with five metrics:

| Metric | What it measures | How it runs |
| --- | --- | --- |
| Perplexity | Likelihood of the final assistant output under a model; lower means the model finds it more likely | vLLM `/v1/completions` |
| Question-answer alignment | Whether the final answer addresses the latest user question; it does **not** check factual correctness | vLLM judge `/v1/chat/completions` |
| Diversity | Exact and near-duplicate samples | Local text normalization and RapidFuzz; no LLM |
| Context length | Number of tokens in the conversation, including `tools` definitions | Local Hugging Face tokenizer |
| Thinking | Percentage of samples with reasoning markers | Local rules; no LLM |

All commands below are single-line examples that work in Bash and PowerShell. Replace `data.jsonl`, URLs, model names, and tokenizer paths with your own values. Run `python evaluate.py --help` to see the CLI help.

### Input files

Each nonblank line must be one JSON object. The main input format is an OpenAI conversation with `messages` and an optional `tools` list:

```jsonl
{"messages":[{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"Paris."}],"tools":[]}
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","reasoning_content":"Add the numbers.","content":"Four."}],"tools":[]}
```

Full evaluation requires a nonempty `messages` list containing an assistant message with nonempty output. It also accepts `{"question":"...","answer":"..."}` and `{"text":"..."}` rows. Alignment is N/A for plain text rows and for assistant tool calls without a user-facing answer. Thinking is N/A for rows without `messages`.

Pass one file, several files, or a quoted recursive glob. A glob must match `.jsonl` files:

```bash
python evaluate.py '/path/to/dataset/**/*.jsonl' --local-only --tokenizer /path/to/tokenizer --context-workers 4 --output-dir local_results
```

Files are processed in sorted path order, with duplicate file paths removed. `--limit` applies across all files. Each output row records its `source_file` and `line_number`.

### Choose a mode

| Mode | Flag | vLLM needed? | Tokenizer needed? | Best for |
| --- | --- | --- | --- | --- |
| Full evaluation | None | Yes | Yes, unless context length is skipped | All five metrics, or selected metrics via limits |
| Context length only | `--context-only` | No | Yes | Large token-length scans |
| Thinking only | `--thinking-only` | No | No | Large reasoning-marker scans |
| Context length + thinking | `--local-only` | No | Yes | Both local metrics in one pass |

The three local modes process JSONL in chunks. Full evaluation loads the selected rows into memory before running the metrics. The three mode flags are mutually exclusive.

#### 1. Run all five metrics

```bash
python evaluate.py data.jsonl --limit 100 --base-url http://localhost:8000/v1 --model DeepSeek-V4.1-Flash-1017 --judge-model DeepSeek-V4.1-Flash-1017 --tokenizer /path/to/matching-tokenizer --output-dir results
```

`--base-url` is the vLLM API URL, including `/v1`. `--model` and `--judge-model` are model IDs served by vLLM, **not** URLs or local model paths. `--tokenizer` is a Hugging Face tokenizer name or a local directory, **not** an API URL. Use the tokenizer that matches the model whose context length you want to measure.

If the judge is served at another endpoint, add `--judge-base-url`:

```bash
python evaluate.py data.jsonl --base-url http://perplexity-server:8000/v1 --model perplexity-model --judge-base-url http://judge-server:8000/v1 --judge-model judge-model --tokenizer /path/to/perplexity-model --output-dir results
```

#### 2. Use different sample counts for each metric

```bash
python evaluate.py data.jsonl --limit 10000 --perplexity-limit 10000 --alignment-limit 100 --diversity-limit 1000 --context-length-limit 10000 --thinking-limit 10000 --base-url http://localhost:8000/v1 --model my-model --judge-model my-judge --tokenizer /path/to/tokenizer --output-dir sampled_results
```

Here, at most 10,000 rows are loaded. Perplexity, context length, and thinking use up to 10,000 rows; diversity uses the first 1,000; alignment judges the first 100 *eligible* question-answer rows. A metric limit of `0` skips that metric. An omitted metric limit uses all rows selected by `--limit`.

#### 3. Measure context length only

```bash
python evaluate.py data.jsonl --context-only --tokenizer /path/to/tokenizer --context-workers 4 --output-dir context_results
```

This does not call vLLM. `--context-workers 4` starts four processes, each loading its own tokenizer. Remove `--context-workers` to use one process. Add `--limit 10000` to measure only the first 10,000 nonblank rows.

#### 4. Measure thinking percentage only

```bash
python evaluate.py data.jsonl --thinking-only --thinking-workers 8 --output-dir thinking_results
```

This needs no model, tokenizer, or vLLM server. A sample is **thinking** when any message has nonempty `reasoning_content` or contains the literal `</think>` in `content`. Whitespace-only reasoning content is empty. The match for `</think>` is case-sensitive. Samples with both markers count once as thinking, while the two marker counts are also reported separately. Add `--limit 10000` to inspect a subset.

#### 5. Measure context length and thinking together

```bash
python evaluate.py data.jsonl --local-only --tokenizer /path/to/tokenizer --context-workers 4 --output-dir local_results
```

This reads each row once and computes both metrics in the same worker processes. It makes no vLLM requests. In this mode, `--context-workers` controls both checks; `--thinking-workers` does not apply. You can also set separate limits, for example `--context-length-limit 10000 --thinking-limit 50000`.

#### 6. Run only perplexity, alignment, or diversity

The remaining single-metric cases use full mode. Full mode still requires `--base-url`, `--model`, and `--judge-model` even when their metric limits are `0`. A skipped metric makes no corresponding vLLM request. Set `--context-length-limit 0` to avoid loading a tokenizer.

Perplexity only:

```bash
python evaluate.py data.jsonl --limit 1000 --base-url http://localhost:8000/v1 --model my-model --judge-model my-model --alignment-limit 0 --diversity-limit 0 --context-length-limit 0 --thinking-limit 0 --output-dir perplexity_results
```

Alignment only:

```bash
python evaluate.py data.jsonl --limit 1000 --base-url http://localhost:8000/v1 --model my-judge --judge-model my-judge --perplexity-limit 0 --diversity-limit 0 --context-length-limit 0 --thinking-limit 0 --output-dir alignment_results
```

Diversity only, with fast exact-match checking (`--near-duplicate-threshold 1`):

```bash
python evaluate.py data.jsonl --limit 10000 --base-url http://localhost:8000/v1 --model unused --judge-model unused --perplexity-limit 0 --alignment-limit 0 --context-length-limit 0 --thinking-limit 0 --near-duplicate-threshold 1 --output-dir diversity_results
```

The diversity-only command makes no HTTP requests, so `--base-url`, `--model`, and `--judge-model` can be placeholders. Remove `--near-duplicate-threshold 1` to also search for near duplicates at the default threshold of `0.9`.

### Flag reference

#### Input, output, and limits

| Argument | Meaning | Default |
| --- | --- | --- |
| `input` | One or more JSONL paths or quoted glob patterns; required | None |
| `--output-dir DIR` | Directory for JSON and PNG results | `evaluation_output` |
| `--limit N` | Read at most N nonblank rows across all matched files; must be at least 1 | All rows |
| `--perplexity-limit N` | Score the first N selected rows; `0` skips perplexity | All selected rows |
| `--alignment-limit N` | Judge the first N eligible question-answer rows; `0` skips alignment | All eligible rows |
| `--diversity-limit N` | Compare duplicates among the first N selected rows; `0` skips diversity | All selected rows |
| `--context-length-limit N` | Count tokens for the first N selected rows; `0` skips context length | All selected rows |
| `--thinking-limit N` | Check the first N selected rows; `0` skips thinking | All selected rows |

In `--context-only` and `--thinking-only`, the corresponding metric limit also stops the file scan. In `--local-only`, the scan stops once both requested metric limits are reached. If either local metric limit is omitted, that metric runs over the entire dataset unless `--limit` is set.

#### Evaluation modes and workers

| Flag | Meaning | Default |
| --- | --- | --- |
| `--context-only` | Stream context length only | Off |
| `--thinking-only` | Stream thinking only | Off |
| `--local-only` | Stream context length and thinking together | Off |
| `--context-workers N` | Processes for token counting; in `--local-only`, also performs thinking detection | `1` |
| `--thinking-workers N` | Processes for `--thinking-only`; in full mode, used for thinking when at least 1,000 rows are selected | `4` |
| `--workers N` | Concurrent HTTP workers in full mode; threads, not processes | `4` |

Worker counts must be at least 1. More tokenizer workers use more memory because each process loads its own tokenizer. In `evaluate.py`, `--workers` only affects vLLM requests. The sampler uses `--global-workers` and `--micro-workers`.

#### vLLM, tokenizer, and duplicate matching

| Flag | Meaning | Default |
| --- | --- | --- |
| `--base-url URL` | Perplexity vLLM API base URL, such as `http://localhost:8000/v1` | Required in full mode |
| `--model ID` | Model ID served by vLLM for perplexity | Required in full mode |
| `--judge-base-url URL` | Separate vLLM API URL for alignment | `--base-url` |
| `--judge-model ID` | Model ID served by vLLM for alignment | Required in full mode |
| `--tokenizer NAME_OR_PATH` | Hugging Face tokenizer name or local directory for context length | `--model` |
| `--api-key KEY` | Bearer token for vLLM; can also set `VLLM_API_KEY` | `VLLM_API_KEY`, if set |
| `--timeout SECONDS` | Timeout for each HTTP request; must be positive | `120` |
| `--near-duplicate-threshold FLOAT` | Similarity cutoff for near duplicates, in `(0, 1]`; `1` checks exact matches only | `0.9` |
| `-h`, `--help` | Show command help | N/A |

The perplexity server must support echoed prompt log probabilities on `/v1/completions`. The judge must support JSON responses on `/v1/chat/completions`. If the judge uses a separate server, `--api-key` is sent to both servers.

### Reading the results

Every mode writes `summary.json` with aggregate counts and `per_sample.jsonl` with one result per selected row. The PNG files depend on the mode:

| Mode | PNG files |
| --- | --- |
| Full | `perplexity.png`, `alignment.png`, `diversity.png`, `context_length.png`, `thinking.png` |
| `--context-only` | `context_length.png` |
| `--thinking-only` | `thinking.png` |
| `--local-only` | `context_length.png`, `thinking.png` |

In full mode, `summary.json` reports metric counts, averages or rates, skipped rows, and remote errors. `per_sample.jsonl` records metric values, statuses, and errors. `not_applicable` means the input cannot be judged for that metric; `skipped` means a limit disabled it. Alignment and thinking rates use only rows actually evaluated for those metrics.

The terminal shows progress with `tqdm`. With `--limit`, streaming modes can show a percentage and ETA. Without `--limit`, they show the processed count and rate because the total row count is unknown. Full mode shows separate stages for thinking, duplicates, token counting, and remote evaluation.

### How each metric is calculated

- **Perplexity:** Scores the final assistant output, or the `answer`/`text` field in the older formats. It computes `exp(-mean(prompt token log probability))`, omitting the first token when its log probability is unavailable. This is a likelihood measure, not a correctness score.
- **Alignment:** The judge checks whether the final text answer addresses the latest previous user question. A relevant refusal or explicit statement that the answer is unknown can count as aligned. Tool calls without a final text answer are N/A. Judge errors appear in the output, and full mode exits with a nonzero status if any remote metric fails.
- **Diversity:** Normalizes Unicode, case, and punctuation, then checks exact duplicates and RapidFuzz similarity against earlier unique rows. `tools` definitions are excluded from duplicate comparisons. Near-duplicate matching can become slow for many unique rows; use `--diversity-limit` or set the threshold to `1` for fast exact-only checking.
- **Context length:** Uses the tokenizer's chat template with `messages` and `tools` when possible. Otherwise it counts tokens in a compact serialization of those fields. `context_tokenization` in each row tells you which method was used.
- **Thinking:** Checks every message's `reasoning_content` and `content` fields using local code. `thinking_percentage` and `non_thinking_percentage` exclude N/A and skipped rows.
