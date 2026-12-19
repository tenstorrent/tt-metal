# Inkling 2 Mini served evaluations

Run from this directory with Python 3.12. The launcher connects to an already running OpenAI-compatible vLLM endpoint. It writes each attempt to a new directory with a resolved recipe, planned tasks, estimated and actual hours, preflight, model replies, metrics snapshots and a scored summary.

## Reference and local recipe

| Benchmark | Reference | Local test |
| --- | --- | --- |
| GPQA Diamond | 86.6% in the provider’s web model card (§5) | Fixed GPQA-10 smoke and all 198 Diamond questions. Zero-shot chat with deterministic per-record choice order and a final-letter extractor. |
| SWE-bench Verified | 79.2%, 500 tasks, bash-only agent | Single bash tool via mini-SWE-agent 2.4.6, Harbor Verified revision 2. Fixed 2-task smoke, first 10 of SWE-100, and difficulty-matched SWE-100. |
| Terminal-Bench 2.1 | 71.6%, Pi 0.83.0 | Pi 0.83.0, Harbor dataset revision 2, one trial per task and original task timeouts. The nine development tasks cover easy, medium and hard levels. The full 89-task suite is represented in planning only. |

The web card supplies the GPQA score missing from the pinned Hugging Face card. The public cards omit the GPQA harness and the three benchmarks’ exact sampling, reasoning retention, and output limits. The local recipe uses the checkpoint’s temperature 1.0 and Tinker’s default high reasoning effort, with `top_p=1`, `top_k=0` and `min_p=0`. GPQA uses a 65,536-token reply cap. SWE uses 8,192 tokens per reply and 250 agent steps. Pi uses 16,384 tokens per reply and the dataset’s per-task time limits. SWE uses Harbor’s default public Docker networking and the dataset’s task timeouts. The proxy logs whether each client sends prior assistant reasoning back to vLLM. Pi’s ability to preserve it and mini-SWE-agent’s behavior require live verification. The local subset scores carry sampling uncertainty and setup differences relative to the full references. [Thinking Machines web card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [Pinned Hugging Face card](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/README.md) · [Checkpoint generation settings](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/generation_config.json) · [Tinker defaults](https://tinker-docs.thinkingmachines.ai/tinker/serving/features/)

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

The mock OpenAI endpoint checks concurrent GPQA requests, first-token timing, response and usage logging, cache counts, cap enforcement, Wilson intervals, and the SWE fetch-audit report. The GPQA fixture is synthetic. Harbor argument and adapter configuration were checked against the 0.29.0 source. Harbor launches, task-container networking and model scores await a live run.

| Preparation attempt | Estimated hours | Actual hours | Outcome |
| --- | --- | --- | --- |
| Source review, implementation and offline checks | 1.00 | 0.17 | Three offline checks passed after correcting the mock GPQA reply. |
| Anonymous GPQA dataset availability check | <0.01 | <0.01 | HTTP 401. An authorized local CSV is required. |

After all raw SWE solves have audit decisions, or once a Terminal run finishes, generate a per-task summary from the same attempt.

```bash
python3.12 trial_table.py /path/to/attempt > /path/to/trials.md
```

The table joins the Harbor trial ID to each proxy session, checks both score denominators and the five service counters, and lists reviewed evidence for every SWE solve. Missing usage remains visible on interrupted requests. The table excludes reply text.
