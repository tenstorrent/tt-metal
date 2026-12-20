# Inkling 2 Mini served evaluations

Run from this directory with Python 3.12. The launcher connects to an already running OpenAI-compatible vLLM endpoint. It writes each attempt to a new directory with a resolved recipe, planned tasks, estimated and actual hours, preflight, model replies, metrics snapshots and a scored summary.

## Reference and local recipe

| Benchmark | Reference | Local test |
| --- | --- | --- |
| GPQA Diamond | 86.6% in the provider’s web model card (§5) | Fixed GPQA-10 smoke and all 198 Diamond questions. Zero-shot chat with deterministic per-record choice order and a final-letter extractor. |
| SWE-bench Verified | 79.2%, 500 tasks, bash-only agent | Single bash tool via mini-SWE-agent 2.4.6, Harbor Verified revision 2. Fixed 2-task smoke, first 10 of SWE-100, and difficulty-matched SWE-100. |
| Terminal-Bench 2.1 | 71.6%, Pi 0.83.0 | Pi 0.83.0, Harbor dataset revision 2, one trial per task and original task timeouts. The nine development tasks cover easy, medium and hard levels. The full 89-task suite is represented in planning only. |

The web card supplies the GPQA score missing from the pinned Hugging Face card. The public cards omit the GPQA harness and the three benchmarks’ exact sampling, reasoning retention, and output limits. The local recipe uses the checkpoint’s temperature 1.0 and Tinker’s default high reasoning effort, with `top_p=1`, `top_k=0` and `min_p=0`. GPQA uses a 65,536-token reply cap. SWE uses 8,192 tokens per reply and 250 agent steps. Pi uses 16,384 tokens per reply and the dataset’s per-task time limits. SWE uses Harbor’s default public Docker networking and the dataset’s task timeouts. The proxy logs whether each client sends prior assistant reasoning back to vLLM. The [served trials](../REPORT.md#swe-100-audited-at-70c002d4a37) report the observed agent behavior. The local subset scores carry sampling uncertainty and setup differences relative to the full references. [Thinking Machines web card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [Pinned Hugging Face card](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/README.md) · [Checkpoint generation settings](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/generation_config.json) · [Tinker defaults](https://tinker-docs.thinkingmachines.ai/tinker/serving/features/)

The Terminal subset uses the nine exact task names in `recipe.json`. Full-suite planning reflects all 89 tasks, which include security and synthesis tasks outside the development execution scope. Harbor owns the verifier and uses the benchmark task’s configured Docker environment. [Terminal-Bench 2.1 revision 2](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench-2-1/2/tasks) · [SWE-bench Verified revision 2](https://hub.harborframework.com/orgs/swe-bench/datasets/swe-bench-verified/latest/readme)

## Plan and run

```bash
python3.12 run.py plan gpqa198 --decode-tps 120 --prefill-tps 1500 --parallel 8 --budget-hours 10
python3.12 run.py plan swe100 --decode-tps 120 --prefill-tps 1500 --parallel 8 --budget-hours 12
python3.12 run.py plan terminal-bench-2.1-subset --parallel 4
python3.12 run.py preflight gpqa10 --output /path/to/attempts/reply-check --server-config /path/to/server.json
```

Set `--upstream` and `--model` if the server differs from the defaults. Point `--server-config` at a credential-free JSON launch manifest with the stack and model revisions, server arguments, KV pool capacity and device sampler cap. The preflight checks request transport, model reply, streaming completion, response ID, token usage and finish reason, and records free RAM and disk space. The reply proxy forwards SSE chunks as they arrive. Use `--docker-storage` to measure available space on Docker’s own filesystem. Set concurrency from available KV and Docker capacity. Use measured aggregate decode and uncached prefill rates for long-run estimates. The 90 and 1,000 tokens/s defaults are planning placeholders and exclude harness overhead, verifier time and the long-tail effect. `--top-k`, `--max-new-tokens` and `--reasoning-effort` overrides appear in `plan.json`.

Provide a local authorized copy of the pinned GPQA Diamond CSV. The launcher verifies the row count, ten fixed record IDs and original row order at those records, and stores the local file’s SHA-256. The pinned upstream returned HTTP 401 on an anonymous request. [GPQA Diamond source](https://huggingface.co/datasets/Idavidrein/gpqa/tree/83022cefff930aea54f654c0b282e74b9eeda5c6)

```bash
python3.12 run.py run gpqa10 --dataset-path /path/to/gpqa_diamond.csv   --output /path/to/attempts/gpqa10 --server-config /path/to/server.json --parallel 4
```

Run `gpqa198` through the same entry point with measured throughput, the authorized CSV and an appropriately sized KV pool. Enable prompt-token usage details on the server and retain the server log for device timing and request analysis.

Use Harbor 0.29.0 and a Docker-reachable host interface for the agent runs. The proxy only accepts its generated per-attempt credential and forwards the benchmark traffic to the chosen upstream. Select that interface with `--proxy-bind` and `--proxy-host`. Use `--dataset-path` with a local Harbor-format dataset to capture image references, task timeouts, task metadata checksums and declared network policy before launch. For SWE, use images built with SWE-bench v4.1.0 or later and retain their image digests. Verify the short SWE run before starting SWE-100. The launcher runs the first ten as a separate Harbor group and writes `swe10-checkpoint.json` with provisional raw results. It continues with the remaining 90 on the same engine. All 100 trials count in the final result, and the fetch audit covers all raw passes across both groups. [Harbor SWE-bench adapter](https://github.com/harbor-framework/adapters/tree/main/src/swebench) · [Harbor CLI](https://github.com/harbor-framework/harbor/tree/v0.29.0)

```bash
python3.12 run.py run swe-short --output /path/to/attempts/swe-short   --proxy-bind 172.17.0.1 --proxy-host 172.17.0.1 --docker-storage /var/lib/docker   --server-config /path/to/server.json
python3.12 run.py run terminal-bench-2.1-subset --output /path/to/attempts/tb-subset   --proxy-bind 172.17.0.1 --proxy-host 172.17.0.1 --docker-storage /var/lib/docker   --server-config /path/to/server.json --context-window 131072 --parallel 4
```

For SWE-100 the optional `--swe10-workers 2 --parallel 4 --budget-hours 22` starts two concurrent trials. If ten times the first group's elapsed time plus 20% exceeds 22 hours, the remaining 90 use four workers. Otherwise they continue with two. This choice uses elapsed time only. The trial caps and the 100 distinct tasks stay fixed. The plan records the maximum concurrency and the worker count used for each group.

## Read an attempt

`summary.json` has Wilson 95% intervals overall and by difficulty. The planned tasks are the denominator. Missing or invalid verifier results are listed alongside that score. `replies.jsonl` records model-written content, reasoning, tool-call data, response IDs and usage, including capped replies. Harbor trial names link agent calls with session IDs. The scan flags transport or usage gaps, output caps, repeated text, likely script changes, and leaked control tokens. Confirm a loop or garbling from the actual reply. Service accounting uses request-level cached usage and before/after vLLM metrics. Streaming per-user decode excludes first-token time. Aggregate throughput includes evaluation wall time. Device prefill share, exact recomputed prompt tokens and host gap remain null without device logs or profiling counters. The request prefill time share is measured from request-level engine timers.

For SWE, inspect every solved trajectory, including solves without automated fetch candidates. Flag use of an upstream fix or newer installed release as `fetched_fix`. Write a JSON object keyed by instance ID with `verdict` set to `clean` or `fetched_fix` and an `evidence` string citing the trajectory. Generate the audited score with `python3.12 report.py /path/to/attempt --audit /path/to/reviews.json`. The report keeps the raw score and publishes the audited score when all raw solves have a review.

## Offline validation

```bash
python3.12 -m unittest -v test_offline
```

The mock OpenAI endpoint checks concurrent GPQA requests, first-token timing, response and usage logging, cache counts, cap enforcement, Wilson intervals, and the SWE fetch-audit report. The GPQA fixture is synthetic. Harbor argument and adapter configuration were checked against the 0.29.0 source. See the [Terminal subset](../REPORT.md#terminal-bench-21-subset-at-70c002d4a37) and [SWE audit](../SWE100.md) for live results.

| Preparation attempt | Estimated hours | Actual hours | Outcome |
| --- | --- | --- | --- |
| Source review, implementation and offline checks | 1.00 | 0.17 | Three offline checks passed after correcting the mock GPQA reply. |
| Anonymous GPQA dataset availability check | <0.01 | <0.01 | HTTP 401. An authorized local CSV is required. |

After all raw SWE solves have audit decisions, or once a Terminal run finishes, generate a per-task summary from the same attempt.

```bash
python3.12 trial_table.py /path/to/attempt > /path/to/trials.md
```

The table joins the Harbor trial ID to each proxy session, checks both score denominators and the five service counters, and lists reviewed evidence for every SWE solve. Missing usage remains visible on interrupted requests. The table excludes reply text.

## Supplemental model-card tasks

These evaluations use the same local serving stack, reasoning effort and full-vocabulary sampling as SWE. Each task gets one streamed request. No tools, extra system instructions, answer retries or model-based judging. The harness runs a separate 16-token preflight and records the benchmark interval between metric snapshots. It joins each task ID to exactly one complete, successful reply with usage. Only the final visible content is scored. Capped responses stay in the denominator. The original messages and answer key stay separate. Each run records hashes of the prepared tasks and its server configuration.

The [Inkling 2 Mini card](https://thinkingmachines.ai/model-card/inkling-2-mini/) gives scores in section 5. It does not specify the exact split, prompt, allowed tools, sampling, number of attempts, grading code or reasoning budget for these rows. Sampling intervals describe the small local subsets. They omit variation across seeds and uncertainty about the provider's setup. ARC uses Wilson intervals and the two continuous scores use 20,000 task-level bootstrap replicates with seed 20261218. These intervals are descriptive, especially for the long tasks sampled by strata.

| Suite | Card | Tasks | Users | Reply cap | Local metric |
|---|---:|---:|---:|---:|---|
| arc_agi_1 | 84.5% | 24 | 12 | 32,768 | All test grids exact within two guesses |
| arc_agi_2 | 49.3% | 24 | 12 | 32,768 | Same |
| graphwalks | 69.7% | 12 | 1 | 32,768 | Mean set F1 on BFS 256K |
| mrcr | 46.4% | 8 | 1 | 8,192 | Mean match ratio for eight needles at 256K–512K |

From the evals directory use a new local data directory for each dataset. Keep inputs and generated logs outside version control. Provide a JSON argument list to serving.verify with the existing --evaluation option, once per suite. For example, the following argument file evaluates ARC-AGI-1. The driver receives the server URL, model, counter path and launch manifest from serving.verify.

```json
["card", "arc_agi_1", "--dataset-path", "/data/arc", "--output", "/results/arc_agi_1"]
```

### ARC-AGI

Use `python -c 'from arc import arc_fetch; from pathlib import Path; arc_fetch(Path("/data/arc"))'` for the two public evaluation splits. The [first](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34/data/evaluation) has 400 tasks. The [second](https://github.com/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49/data/evaluation) has 120. Hash each eight-character task ID with SHA-256, rank ascending and take 24 per split. Verify the commit, population and task hashes in [the manifest](arc_manifest.json). The selected ARC-1 and ARC-2 samples have two and twelve tasks with multiple test grids, respectively.

Present each grid as digit rows. Accept an ordered JSON array with two complete attempts per test input, bare or in a single JSON code block. Each output row must be a digit string. An exact match requires size and colors. Allow two attempts for each test input in a single answer, although the original ARC-1 description permits three. The card could use a different split or protocol. Treat this as a text reasoning measurement.

For a separate completion diagnostic, append `"--arc-low"` to the argument list and choose a fresh output directory. This runs the same ARC tasks and grader with low reasoning effort and an 8,192-token response limit. Compare the task hashes and completion counts across runs. Keep the default high-effort score separate.

For a separate direct-answer control choose `"--arc-direct"` alone. It sets reasoning effort to none, passes `enable_thinking=false` to the model template and limits the response to 2,048 output tokens. The model starts in visible text. The prompt requests the same two attempts. Neither control changes the grader or the primary results.

### GraphWalks

Download the [pinned 256K–1M Parquet file](https://huggingface.co/datasets/openai/graphwalks/resolve/f338bb265735a56a79f4b0f5def722c9c3268ead/graphwalks_256k_to_1mil.parquet) to a local path. Verify its publisher digest and prepare a subset with `python prepare_graphwalks.py /path/to/graphwalks_256k_to_1mil.parquet /data/graph`. This step uses pyarrow. Run `python validate_graphwalks.py /data/graph` to independently recompute the BFS answers.

From 100 BFS prompts in the shorter length cluster, take three in each of four depth bands. Include an empty target where available. Partition the rest in each band by answer size, then select within each stratum using a fixed hash order. This selection covers depths 1–10 and 0–1,750 answer nodes. Preserve each full prompt as one user message. Use the [publisher's final-line list extraction and set F1](https://huggingface.co/datasets/openai/graphwalks). Duplicate nodes are ignored. A valid empty set matches an empty target. Missing or malformed answer lines score zero. The 12-task mean weights each task equally and may differ from the 100-task population mean.

### MRCR v2

Download the five public files listed in [the manifest](mrcr_manifest.json) to their specified paths under a fresh directory. Run `python prepare_mrcr.py /data/mrcr` there using the directory as the dataset path. Preparation uses pyarrow, tokenizers, Jinja2 and tiktoken. The builder checks the source file digests. The loader checks the final sample digest.

The [OpenAI dataset and grader](https://huggingface.co/datasets/openai/mrcr/blob/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d/README.md) define the bin using o200k_base prompt plus answer length above 262,144 and at most 524,288. The pinned version includes the December 2025 corrections. Among the 100 eligible eight-needle conversations, take one per length octile and each requested occurrence exactly once. Two selected rows are replacements, compared with 19% of the bin. Send all original conversation messages. Require the supplied prefix at character zero, remove it once and use Python SequenceMatcher on the remaining strings. No whitespace normalization. Prompt sizes can exceed 512K with a different tokenizer and template.
