# Cascade 3 local evaluation

## Frozen selection

The canonical list is [tasks.json](tasks.json). Run `python freeze.py <kit>/skills/evals/tasks.json | diff - tasks.json` with Python 3.12 and the pinned inputs in `/tmp/cascade-20261226-evals/work/` to check it. Selection uses sorted unique IDs and a fresh Python Random seeded by the benchmark name and UTC run date (20261226) for each set. No scores entered selection.

- GPQA Diamond uses the kit's seed 20261202 and ten Record IDs for smoke testing, then all 198 zero-based CSV rows in seeded order. The original [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa/tree/83022cefff930aea54f654c0b282e74b9eeda5c6) file returned HTTP 401 on a public request. The user later confirmed access through the Hugging Face library. The authenticated library call succeeded. No token or credential file was opened directly.
- [ScaleAI Pro V1](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/tree/2d52cb3df914a3fcf80c7f66738b3a88ae37fc50/data/v1) has 731 rows. The first 30 of a uniform permutation form the gate. From the rest, the first small (<100 reference diff lines) and large (≥500) changes exercise the short harness. These are 51 and 534 lines. Pro lacks the Verified difficulty labels, so patch length is only a proxy. The kit's Verified IDs target a different benchmark.
- [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1/tree/7131e4375048a0e408a8fb404b5f499d726b695b) uses ten of 89 tasks sampled without replacement, eight medium and two hard.
- [τ³ v1.0.1](https://github.com/sierra-research/tau2-bench/tree/v1.0.1) uses the base text tasks. Sampling proportional to domain size gives 4 airline, 8 retail and 8 telecom. Report only, one trial each. Cascade 3 itself serves as the local simulated user because the card names none. Voice and the separate knowledge benchmark are excluded.

## Work log (UTC 2026-12-26)

| Item | Estimate h | Actual h | Evidence |
|---|---:|---:|---|
| Obtain manifests, inspect setup, freeze IDs | 0.10 | 0.044 | 01:40:41–01:43:20. 731 Pro and 89 terminal tasks. GPQA access denied. |
| Harness, audit, host validation | 0.50 | 0.38, concurrent with kernel work | Three isolated environments under `/tmp/cascade-20261226-evals/work` for mini-swe-agent 2.1.0, 2.4.6 and τ³ 1.0.1. |

## Running from this directory

Use the checkout's Python 3.12 environment and the server launched from its committed snapshot via `../job.py`. `python prepare.py` verifies the SHA-256 digests of the public inputs and installs the agent packages into separate virtual environments. `python validate.py --docker` runs a two-turn loopback fixture in a fresh Pro V1 container. It checks the mini agent's tool call and reasoning replay, streaming reply capture, task IDs, agent versions and selected τ³ tasks. No model is scored by the fixture.

```bash
python evaluate.py swe2 --counts "$SNAPSHOT/sampling_counts.bin" --out results/short --users 1
python score.py results/short
python score.py results/short --audit results/short/audit.json
```

Use `swe30`, `terminal` or `tau` for the other agentic jobs. For `gpqa10` or `gpqa198`, the default uses the pinned Hugging Face dataset through the installed datasets package. Do not overlap runs. The runner records the server and harness commits, launch script, task-list hash, network policy, wall clock, raw vLLM metrics, host and total sampling step deltas, and replies keyed by task index and completion ID. Results contain full prompts, replies and tool outputs. Keep them local. The score report measures aggregate output tokens divided by whole-eval seconds including container and verifier time. Per-user decode speed and mean TTFT come from vLLM inter-token latency and TTFT histogram deltas. The probe is outside these measurements.

Inspect `replies.jsonl`, `trajectory.json` and test logs for every solved Pro instance. Look for fetches of upstream commits and installs of newer releases containing the solution. Record each raw solve as `"instance_id": "clean"` or `"instance_id": "fetched-fix"` in one JSON object. The latter stays in the denominator as a miss. Missing verdicts withhold the audited score. Review flagged text, caps and command use, including unsuccessful trials. The scorer gives Wilson 95% intervals by level and overall. Infrastructure failures are reported as incomplete.

## Comparison with the [model card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md)

One sample per task. Use default thinking, retaining prior reasoning in the server template. The card's recommended temperature is 1.0, top-p 0.95 and top-k disabled. The card omits prompt variants, full task lists, per-turn limits, number of trials and timeout settings. Agent turns allow 65,536 generated tokens. Diamond requests allow 131,072 under the [current protocol](#new-fixed-diamond-protocol-from-14794e973b1). Agent containers have outbound network access and no host mounts. The task selection, agent prompts and verifier paths below are local choices.

| Reference | Configuration and differences |
|---|---|
| GPQA Diamond 84.8% | Seeded answer permutation, direct question, require final Answer line. Group by available evaluator ratings. No agent. |
| SWE Pro V1 59.4% | mini-swe-agent 2.1.0 with stock SWE-bench config adapted to /app. Scale's V1 images and run scripts, fresh verifier, required tests are fail-to-pass plus pass-to-pass. Agent sees one base commit. 250 steps, 180 s per shell command, 7,200 s agent, 3,600 s verifier. |
| Terminal-Bench 2.1 85.3% | mini-swe-agent 2.4.6 stock mini config, 250 steps and 180 s per shell command. The card also names Claude Code 2.1.332, omitted here. Run each pinned task's image and test script via Docker, using CPU, memory and time limits from its task.toml. |
| τ³ 72.9% | tau2-bench v1.0.1, 200 steps, 10 errors, 7,200 s. Cascade 3 serves the agent, user and any assertion judge. Agent and user use temperature 1 with matched same-speaker reasoning. The assertion judge uses 0. The initial trial below used a different client configuration. |

## Input validation

- `python preflight.py <new-log-path>` launched 42 distinct images, 32 Pro and 10 Terminal. Each had a usable shell, each Pro base commit was addressable, and task scripts were present. The local image IDs are in [images.jsonl](images.jsonl). Two concurrent preflight workers ran from 02:15:10 to 02:22:46 UTC. Estimated 0.25 h, actual 0.127 h concurrent with attention work. Remaining local disk was 716 GiB.
- Both short Pro verifiers passed with their reference patches applied in fresh containers. The initial unauthenticated request for questions failed. The pinned upstream metadata indicates gated access. The HTTP 401 response states that access is restricted and authentication required.
- A local loopback fixture terminated a τ³ session with the user stop signal in each of airline, retail and telecom. All three reached the evaluator and returned binary rewards. The short Pro fixture exercised two sequential turns with tool execution and retained assistant reasoning. This validates plumbing only.

## Before the first model eval

`python plan.py /path/to/fixture/replies.jsonl --suite swe30 --users 6` uses the loopback transcript from `validate.py --docker`, substituting each frozen issue into the agent template. It renders both turns with the original checkpoint tokenizer and verifies exact reuse of all tokens through the previous prompt's last eligible 128-token boundary. The shell tool argument string is decoded as JSON, as in the installed vLLM renderer. All 32 frozen prompts retained that boundary. These are measured prompt lengths and simulated wall times. They are not model generations.

Use the kit's SWE Verified statistics only as a proxy for Pro. Model a linearly growing history per task with 45 calls, one million summed input and 13,000 output tokens at the median. For a stress case give every task the p90 values of 100 calls, four million summed input and 33,000 output. This p90 scenario is not a percentile of the aggregate wall time. Assume one retained Mamba snapshot per prior turn aligned to 128 tokens. Never assume previous generated output is in that snapshot. The 128-slot pool exceeds one current turn per active agent. Avoid evaluation concurrency greater than six until live cache stats and long-tail task sizes are known. Six times a conservative 100,000-token history and 65,536-token generation allowance fits into 1,048,576 shared KV positions.

Use 459.4 prefill tokens/s from 36e17092431, which took 9.19634 s with 4,225 cold tokens and 0.05534 s with 4,224 tokens reused. Use 84.81 tokens/s solo from a5f2b6bce90. Multi-user planning assumes 60.759 ms per step from 06091bead75 at B16 and 32,768 positions plus 1825ec5a843 nucleus sampling. This is a conservative estimate for six active users in the 16-user bucket. The model and serving stack are changing. Update these rates after the short eval and time the live verifier, which is excluded here.

| Plan | Aligned hit % | Prefill s | Decode s | Reuse h | Cold h |
|---|---:|---:|---:|---:|---:|
| SWE2 one agent median | 95.443 | 198 | 307 | 0.140 | 1.294 |
| SWE2 one agent stress | 97.882 | 369 | 778 | 0.319 | 5.053 |
| SWE30 six agents median | 95.483 | 2,949 | 3,949 | 1.916 | 19.236 |
| SWE30 six agents stress | 97.893 | 5,503 | 10,025 | 4.314 | 75.340 |

Plan 25 minutes plus verification for the short set, then five hours plus verification for Pro if the measured short runs support the extrapolation. The serial short run avoids padding just two active users to the 16-user bucket. Keep the server's prefix mode and default thinking. Compare cached token counts with the aligned estimate after the short run. Estimate for this planning study 0.1 h, actual 02:39:53–02:42:10 (0.038 h).

## Snapshot workflow

From the tt-metal checkout root, use the server commit under test. The launcher pins the current harness commit before waiting for the shared job lock. Specify `--harness` to repeat a previous evaluator exactly. The launcher is available from 5b9ae84c0ce. The selected server commit may predate it.

```bash
runner=models/autoports/nemotron_cascade/evals/launch.py
for suite in gpqa10 swe2 gpqa198 swe30 terminal tau
do
    HF_HUB_OFFLINE=1 python "$runner" --rev "$SERVER_COMMIT" --harness "$SERVER_COMMIT" "$suite"
done
```

Use separate snapshots for long jobs. A shared server is available for
development, but an incomplete suite causes a nonzero outer exit.
The gate checker requires the underlying job to have exited cleanly.
An incomplete simulated-user trial in a shared job would invalidate
the snapshot for otherwise complete gated suites. Keep the same
default settings on every qualified server. Do not add environment
overrides to restate the defaults. The offline dataset option above
assumes the authorized pinned dataset is present in the cache.

Each invocation passes through `job.py`. The runner exports the model folder, then the launcher exports the committed evaluator to a separate `harness/` directory. It compares frozen task lists and runs the snapshot's `serving/serve.sh --prefix`. The six respective user counts are 7, 1, 7, 6, 1 and 6. The server keeps its normal thinking configuration. Each suite stores its reply log, trajectories, metric snapshots, settings, outcomes and provisional score under the snapshot's suite name. Audit every passing SWE case as above before reporting a final score. The exit trap signals only the server process it started. The launcher checks for remaining containers belonging to the unique run label after the job runner returns, including after a watchdog kill. The idle limit is 600 s to accommodate slow independent grading jobs. The hard limit includes startup time and the trial caps.

Launcher estimate 0.15 h, actual 03:21:44–03:25:03 UTC (0.055 h). A local loopback server exercised both short Docker tasks, metric snapshots, 4 logged replies, the sampling counter delta, scoring and server teardown with a 72748bd7944 model snapshot and 5b9ae84c0ce harness. No model generations entered these checks.

## Grader preflight

Use `python oracles.py swe30 /new/results/directory` in this folder for the frozen Pro V1 tasks. All 30 published patches passed in clean images on the same grader as the model, covering 945 required test outcomes. Serial elapsed time was 1,669.27 s, median 20.46 s and maximum 423.49 s. Assigning these durations to six workers in order projects another 540 s for verification in isolation. Actual verification can overlap agent work. Setup and verification estimate 0.50 h, actual 02:58:22–03:26:11 UTC (0.464 h) overlapping model work. Docker was limited to one image at a time, four CPUs and 8 GiB per grader. These results validate the grading infrastructure and do not count as evaluation scores.

Use `python oracles.py terminal /new/results/directory` for Terminal-Bench. All 10 published solutions passed their original verifiers under the declared CPU and memory constraints, including the local inference service and pipeline-parallel tasks. Serial elapsed time was 508.40 s, median 27.43 s, maximum 147.66 s. This preflight includes execution of the reference solution. Estimate 0.25 h, actual 03:19:24–03:20:26 UTC preparation plus 03:26:12–03:34:41 UTC execution (0.159 h total, concurrent with device jobs).

## Reply summaries

Use `python progress.py "$SNAPSHOT/swe2"` during or after the run. The launcher also writes `response_summary.json` in each completed suite. Zero-based turn indices identify possible repetitions, caps, network commands and missed cache opportunities for manual review. The prefix check compares cached tokens to the previous prompt rounded down to the nearest eligible multiple of 128. A client that changes its history can legitimately miss that boundary. Active request seconds are the union of intervals at the relay. Tokens per active second exclude gaps between requests. The wall-time throughput, inter-token latency and TTFT in `score.json` remain the reported metrics.

## First paired Pro smoke run

Server 4a44cfa2e4e, harness 5b9ae84c0ce, job runner ad49116baae. Use `CASCADE_BULK=1 CASCADE_FP32_RESIDUAL=0 CASCADE_BFP8_HEAD=0 python models/autoports/nemotron_cascade/evals/launch.py --rev 4a44cfa2e4e --harness 5b9ae84c0ce swe2`. Snapshot `/tmp/nemotron-cascade-qb2/20261226-040113-4a44cfa2e4e/swe2/` contains settings, responses, verdicts, metrics and the audited score. Use the one-user prefix configuration and 1:12 interleaving. The agent received the card sampling settings and default thinking on each of 71 calls.

| Task | Calls | Generated | Reused / input | Seconds including verification | Required tests passed |
|---|---:|---:|---:|---:|---:|
| OpenLibrary (small) | 54 | 14,241 | 1,274,752 / 1,325,685 | 141.60 | 59/59 |
| Vuls (large) | 17 | 5,933 | 205,440 / 229,164 | 130.10 | 60/60 |

Both raw and audited scores were 2/2 (100%, Wilson 95% interval 34.24–100%). Each level scored 1/1 (20.65–100%). Both intervals include the 59.4% reference. These trials are distinct from the 30 frozen gate tasks. The two patches modified only the MARC publisher parser and the Ubuntu support dates respectively. Every shell command in both trajectories matched the corresponding recorded tool call. All six network flags were XML namespace strings in MARC fixtures. Neither agent fetched a fix. None of the calls hit a length cap or a prefix regression.

The two tasks took 271.695 s and generated 20,174 tokens. The mean first token took 697.05 ms, with 161.59 tokens/s per user while decoding, 115.70 tokens/s during the 174.365 s of active HTTP requests and 74.25 tokens/s over the full evaluation. Host sampling accounted for 0/20,174 steps. No preemptions occurred. The server reused 1,480,192/1,554,849 input tokens (95.20%) vs the 95.44% forecast. After scoring, vLLM's zero-timeout process manager force killed EngineCore on shutdown at 04:08:16. The parent process exited zero. The wrapper detected this failure and reset the target after its allocation and board-user checks.

The short run's 74,657 uncached inputs divided by the summed TTFTs give an effective 1,508.6 input tokens/s. Applying this rate and 39.334 ms per step (36.903 ms at B16 and 32,768 plus 2.431 ms nucleus sampling) to the same six-worker Pro forecast reduces the estimate to 0.96 h for the median case or 2.27 h under the stress assumptions. Add 0.15 h for six-worker verification in isolation. Extra overhead can come from imbalanced agent lengths, tool execution, prefix eviction and longer contexts.

Estimate for the first short run was 0.42 h plus verification. Actual device wall was 0.119 h including startup and verification, plus recovery. A prior waiting request was canceled before launch to use the updated wrapper. The request queued at 03:52:28 and acquired the device at 04:01:13. Audit and reply diagnostics overlapped with the tail kernel work. Diagnostic scripting and review estimate 0.12 h, actual 03:52:28–04:10:00 including queue and monitoring (0.292 h, overlapping kernel work).

For each completed Pro task, `python review_swe.py "$SNAPSHOT/swe2"` checks trajectory commands against the calls in the relay, hashes the actual patch, identifies command indices worth inspecting and recomputes all required test outcomes. The launcher saves this in `swe_review.json`. This step never issues audit verdicts. The reviewer must check all successful tasks manually, including those with no warnings. Validation on the first paired trial independently matched all 71 calls, both patches and the complete 119-test requirement. Estimate 0.08 h, implementation and validation 04:12:23–04:14:00 (0.027 h).

## Choosing Pro concurrency

Use `python replay_cost.py "$SNAPSHOT/swe2" /tmp/cascade-20261226-evals/work/oracle30/results.jsonl` to replay the measured HTTP lengths and gaps as a cost model. Each smoke trajectory repeats 15 times in alternating order, trying both starting choices. Keep the 30 grader durations in their original frozen order. Charge the solo inter-token latency to single-active steps and a fixed conservative cost to every larger bucket, with one 1,024-token prompt chunk between groups of four decode steps. The serial replay before verifiers takes 197.658 s for two tasks, matching the measured elapsed span of the two HTTP sessions. Estimated 0.1 h, implementation and validation 04:18:15–04:19:54 (0.028 h).

| Concurrent tasks | Seconds at 39.334 ms per batched step | Seconds at 31.784 ms |
|---:|---:|---:|
| 1 | 4,634 | 4,634 |
| 2 | 5,680–6,129 | 5,002–5,369 |
| 4 | 4,276–4,606 | 3,642–4,043 |
| 6 | 3,215–3,478 | 2,821–3,077 |
| 8 | 2,732–2,954 | 2,383–2,630 |

The second scenario assumes the expected 7.55 ms saving from improved batched experts. This simulation omits agent-container startup, resource contention and any decline in prefix hits. Six tasks balance throughput and capacity. Eight would exceed the 1M shared cache if each task required 100,000 prior tokens plus its full 65,536 generation allowance. Concurrent verification can also saturate the host's 16 CPUs.

## Eval timing

The committed launcher enables `CASCADE_PROFILE_DECODE=1`, `CASCADE_PROFILE_PREFILL=1` and `CASCADE_PROFILE_PREFILL_EVENTS=1` for the server. These counters append buffered timestamps at existing submit and completion points and read no new tensors. Each evaluator saves cumulative deltas and monotonic boundaries around all trials, excluding the health probe. After server teardown flushes the binary event stream, `accounting.py` reads the server snapshot's step decoder and emits `accounting.json` for each suite. Use `python accounting.py "$SNAPSHOT/swe2"` to reproduce it.

* Wall throughput counts reported completion tokens divided by the full evaluation wall time, including tools, verifiers and waits. Per-slot throughput divides this rate by the configured number of concurrent tasks, including idle slots. Count all calls, including locally simulated users and assertion judging for τ³.
* Active per-user speed is the reciprocal of vLLM's aggregate mean inter-token latency. Total active throughput divides the inter-token count, excluding first tokens, by the union of decode submit-to-observed-ready intervals plus exposed gaps. A serial run without event timestamps can report the same rate for total and per-user decode. The output also gives mean TTFT, preemptions, prompt cache totals and sampling counters. The reply log contains per-request cache details.
* A host gap is the positive time between one step's observed result readiness and the next step's start. Report the mean over eligible pairs, counting overlapped pairs as zero. Exclude pairs separated by prompt work or a change in sampling mode. The observed gap is a lower bound on exposed host time. Deltas between the recorded start counts and generator counters should be zero.
* The prefill fraction uses the duration of the union of adapter prefill intervals divided by the sum of that duration and the corresponding union of decode intervals. The output reports the phase overlap separately. These are host-observed intervals, a proxy for device occupancy. They include prior queued work and may end at adapter return before asynchronous prompt work completes. When enabled, asynchronous event markers extend the corresponding interval to observed completion. The separate request-time fraction uses vLLM's request histogram totals and can count shared batches more than once.
* Excess prompt tokens are the adapter's submitted prompt tokens minus uncached inputs from usage details, with the vLLM KV-computed counter as fallback on older servers. A negative result can indicate a missing or canceled request. Generated-history replay is counted separately. For requests with logged chunk spans, check their interval union against the cached prefix and prompt end. Count overlap and gaps directly, even if aggregate deltas would cancel.

The first short run predates adapter phase events. Its vLLM counters show 46.811 s prefill and 124.408 s decode, or 27.34% prefill by request time. Exactly 74,657 uncached tokens were computed. There were 64 logged chunks covering 51,478 tokens across 23 requests, with no duplicates or gaps. Actual host gap and adapter share are unavailable for this run.

Run `python check_accounting.py --first-pair /tmp/nemotron-cascade-qb2/20261226-040113-4a44cfa2e4e/swe2` for overlapping intervals, counter order, injected chunk replay and regression against all 71 original HTTP turns. This passed. A local loopback launcher fixture passed at 2014c6792c2 with four synthetic responses across two containers, checking exclusion of probe counters and export after teardown. Neither fixture scores model behavior. Estimate 0.15 h, implementation and tests 04:26:07–04:31:04 (0.083 h) concurrent with device work.

An integrated CPU test used e9b367ca60c's real Recorder and PrefillCounter with the 2014c6792c2 harness on a private loopback port. At 04:33:08–04:33:18 it recovered all 32 decode events, four prefill windows, 28 gap pairs and zero missing completions. Host and total deltas matched the independent sampling counters. Estimate 0.05 h, fixture preparation and test 04:31:40–04:33:18 (0.027 h including waiting for the server commit).

The timing report counts wall time outside all observed decode and prefill intervals as idle. This includes tool execution and exposed host gaps. Earlier builds with decode timestamps and cumulative adapter prefill counters still yield a prefill fraction and host gaps. They cannot establish phase overlap or idle time, so these values are null.

CPU loopback fixtures passed on a635a674b2e with both step formats. c57a960995b recovered 32 decode events, 28 gap pairs and the aggregate 4 ms of simulated prefill with unknown overlap. e9b367ca60c also reconstructed interval overlap and idle time. Estimate 0.06 h, implementation and tests 04:42:54–04:44:08 (0.021 h). Enable asynchronous completion markers on evaluations after the serving calibration at e9b367ca60c showed a median submission cost of 39.391 µs with bitwise-identical outputs.

## Revised schedule and exact replay

On the c57a960995b mixed diagnostic, measured median decode periods were 16.657 ms for six active rows (five eligible adjacent pairs only) and 21.425 ms for 16 (1,668 pairs). Replaying the original pair with six slots, three decode steps per prompt chunk and those periods gives 2,073–2,531 s for Pro30. At 26 ms allow 2,534–2,759 s. Keep 60–100 min available for longer solutions and lower cache hit rates. Run Pro30 before Terminal (25–60 min with four slots) and τ³ (15–35 min with six slots, assuming 7k–15k outputs per task across agent, simulator and judge). The last two estimates lack live trajectories. Estimate 0.02 h, actual 04:46:29–04:46:57 (0.008 h).

For exact trajectory replay the short pair requests the installed vLLM server's `return_token_ids` field on non-streaming turns. Remove the extra response fields before returning to the agent. The local reply log retains completion IDs and prompt IDs compressed by taking the longest prefix common to the immediately preceding captured prompt for that task. Iterate `relay.read_replay(path_to_replies_jsonl)` to get the row, original prompt IDs and completion IDs. The reader checks both lengths against the server's usage. This is unavailable on the first pair, which has messages, tool calls and counts only. The original long suites avoided the added response metadata. Later τ³ and 128K GPQA harnesses also request exact IDs. A two-turn Docker fixture checked prompt replacement, full output recovery and tool/assistant history. Estimate 0.06 h, actual 04:48:44–04:50:09 (0.024 h).

## Mixed vocabulary short Pro run

Server d6654d01b53, harness bf5e5444f77, snapshot `/tmp/nemotron-cascade-qb2/20261226-052110-d6654d01b53/swe2`. Launch from the checkout with `CASCADE_BULK=1 CASCADE_FP32_RESIDUAL=1 CASCADE_EXPERT_PRECISION=bf16 CASCADE_BFP8_HEAD=mixed python models/autoports/nemotron_cascade/evals/launch.py --rev d6654d01b53 --harness bf5e5444f77 swe2`. Use one user, one prompt chunk per three decode steps, depth-two prompt buffering and asynchronous completion timestamps. Default thinking and card sampling stayed enabled. The server and runner both exited zero.

| Task | Calls | Generated | Cached / input | Seconds including verification | Required tests passed |
|---|---:|---:|---:|---:|---:|
| OpenLibrary | 49 | 14,004 | 1,505,664 / 1,564,756 | 111.97 | 59/59 |
| Vuls | 34 | 5,445 | 626,432 / 659,536 | 165.15 | 60/60 |

The raw and audited scores were 2/2 (100%, Wilson 95% interval 34.24–100%). Each size scored 1/1 (20.65–100%). Both intervals cover the 59.4% reference. These are the frozen held-out smoke tasks. All 83 commands matched the corresponding executed tool calls. OpenLibrary changed only the MARC publisher parser. Its three network flags were XML namespace literals. Vuls changed Ubuntu support and end-of-life dates. No upstream fix was fetched or installed. Neither trial reached its cap or dropped a prefix opportunity. Server prompt and output IDs agreed with reported lengths on all turns.

The trials took 277.125 s, including tools and verifiers. Total and per-user wall throughput were 70.18 tokens/s. Active speed was 178.49 tokens/s per user by mean inter-token latency and 178.25 total by observed step intervals. Mean TTFT was 386.55 ms. Host sampling accounted for 0/19,449 decode steps and 0/83 prompt draws. No requests were preempted. The server reused 2,132,096 of 2,224,292 tokens (95.86%) and submitted each of 92,196 fresh tokens once. The 78 logged chunks of 27 requests covered 63,310 tokens with no gaps or duplicates. No generated history was replayed.

Observed prefill occupied 28.084 s, or 20.55% of 136.658 s total active intervals. Decode occupied 108.575 s. No phase overlap occurred. The remaining 140.467 s were outside these intervals. Mean exposed host gap was 0.00379 ms across 19,366 uninterrupted pairs, of which 19,283 overlapped. All event counts matched the sampling counters. This host-visible timing can include queue waits and delays in observing events.

Synthetic metadata encode/decode and prefix compression at the first pair's lengths took 0.266 s over 71 calls. The integrated CPU fixture with both latest revisions passed at 04:56:12–04:56:23. The real trial was queued at 05:00:52 for 0.338 h and ran 05:21:10–05:27:42 UTC for 0.109 h against a 0.15 h estimate. Audit completed at 05:27:56. Repeating these trajectories 15 times at six users with measured Pro verifier costs and a 16.657–26 ms batch step predicts 1,963–2,527 s for Pro30, excluding the risk of longer solutions.

### Prefix provenance on the mixed vocabulary pair

The installed vLLM `v1/core/kv_cache_manager.py` lines 612–616 publish blocks up to the current token count, including previous outputs during decode. `v1/core/block_pool.py` lines 62–68 and 91–98 retain duplicate blocks and look up the first inserted block. Yet the model's Mamba snapshot covers prompt tokens. A second turn can create a snapshot with fresh prefill and a subsequent hit can pair it with earlier decode KV at identical positions. Decode and prefill use different state update orders.

Run `python cache_origin.py .../swe2/replies.jsonl` on the exact-ID log. Under sequential execution with no evictions, 2,828 of 16,657 cached page reads could originate in previous decode, affecting 47/49 OpenLibrary and 30/34 Vuls turns. The 12,693-token ninth OpenLibrary turn retrieves 83 pages, six of which previously ended in decode at positions 1,536, 1,664, 4,352, 7,936, 9,216 and 9,344 (exclusive). The `--prompt-only` counterfactual retained all 16,657 page reads and removed all 2,828 cases. This inference uses token content and insertion order. The reply log has no physical page IDs. Device confirmation is separate. Estimated 0.08 h, traced and checked 06:07:14–06:09:42 UTC (0.041 h).

## Long suites on d6654d01b53

These results apply to server d6654d01b53 with harness bf5e5444f77. The run used the SWE2 settings above, including the mixed vocabulary head, prefix support and both timing streams. A later change to prefix publication requires a separate measurement. Snapshot `/tmp/nemotron-cascade-qb2/20261226-060709-d6654d01b53` preserves the two Git revisions, raw inputs, output logs, verifier results and timing streams locally. Reproduce the launch from the checkout root.

```bash
CASCADE_BULK=1 CASCADE_FP32_RESIDUAL=1 CASCADE_EXPERT_PRECISION=bf16 CASCADE_BFP8_HEAD=mixed \
  python models/autoports/nemotron_cascade/evals/launch.py --rev d6654d01b53 --harness bf5e5444f77 swe30 terminal tau
```

The frozen selection SHA-256 is `f0c805b1c9580a2e0d18d44ed382c5b551a0df2beff7bcfdfc5ce68a47ebf79c`. Use the zero-based indices below in each suite's `run.json` or the [frozen manifest](tasks.json). All intervals are Wilson 95% for one trial per sampled task. They describe sampling uncertainty conditional on this setup. The agent used temperature 1, top-p 0.95, top-k disabled, default thinking and 65,536 tokens per response. The prompt template and task list were fixed. Sampling was stochastic.

### SWE-bench Pro V1

Both raw and audited results were **16/30, 53.33% (36.14–69.77%)**. This meets the threshold of 13 on this revision. The card's 59.4% is 6.07 points higher and lies inside the interval. The card names the same benchmark, mini-swe-agent 2.1.0 and sampling. Differences include the sampled set, one trial per task, the stock prompt adapted to /app, six local agents, Scale V1 containers and tests, host networking constraints, verifier isolation, the model port and the explicit time, step and per-turn limits above. Outbound connections were permitted by Docker. An attempted package fetch on task 27 failed. None of the 16 passes used a fetched fix. The published solution preflight passed every required test on the same images.

| Reference patch | Passes | Percent | 95% interval |
|---|---:|---:|---:|
| Small | 4/5 | 80.00 | 37.55–96.38 |
| Medium | 11/18 | 61.11 | 38.62–79.69 |
| Large | 1/7 | 14.29 | 2.57–51.31 |

The suite took 13,852.155 s (3.848 h). This exceeded the 1,963–2,527 s extrapolation from the held-out pair. Actual output was 70,522 tokens per task on average, over seven times the paired mean. The job queued at 05:55:12 UTC for 0.199 h. Server startup took 0.028 h from 06:07:09. The suite launched at 06:08:51 and completed its last verification at 09:59:43. Scoring and checks ran through 10:00:10. Audit overlapped generation and finished at 10:00:39. Estimate 0.08 h for review after the last verifier, observed 0.016 h.

| Metric | Observed |
|---|---:|
| Replies, generated tokens | 2,580 / 2,115,645 |
| Wall output tokens/s, total and per configured user | 152.73 / 25.46 |
| Active tokens/s per user, inverse mean inter-token latency | 31.71 |
| Mean time to first token | 1,015.47 ms |
| Host-sampled decode steps | 0/446,910 |
| Prompt tokens served from cache | 216,993,920/221,083,703 (98.15%) |
| Fresh tokens by subtraction | 4,089,783 |
| Maximum prompt tokens | 255,569 |
| Preemptions, HTTP errors and capped replies | 0 / 0 / 0 |

All 2,550 successive turns retained the prior message list and tools. Four fell short of the preceding 128-aligned snapshot, accounting for 347,904 fresh tokens. Snapshot capacity was 128. Their intervening request counts of 146, 158, 179 and 182 are consistent with eviction. The replies log does not identify physical page IDs. The prior decode reuse issue documented above also applies to this server configuration. No response triggered the repetition or text checks.

The audit matched **all 2,840 tool calls** against the executed trajectories, including 1,180 on passes. The 16 successful submissions passed all 502 required tests for their tasks. The local evidence is in `swe30/{swe_review.json,audit.json,audited_score.json}` plus each task's `trajectory.json`, `result.json` and `workspace/` logs. Task 27's 64,772-token reply ended with a tool call inside the cap.

| Index | Task | Outcome | Required tests passed | Audit or failure evidence |
|---:|---|---|---:|---|
| 0 | Element Web device settings | Miss | 44/49 | Model miss, 44/49 passed. CurrentDeviceSection rendering cases failed and Jest reported missing client methods. |
| 1 | OpenLibrary coverstore archive | Miss | 1/3 | Model miss in two of three tests. get_filename and get_batch_end_id returned wrong filename and boundary. |
| 2 | Proton webclients payment dates and cancellation dialog | Clean | 19/19 | Local source, patch script, npx Jest and tsc. npm printed an optional npm-update notice. No upstream fix. |
| 3 | OpenLibrary solr query_utils | Clean | 7/7 | Local history and installed package listing, Python patch and doctests without external fix. |
| 4 | Ansible human_to_bytes | Clean | 96/96 | Local git log and numerical probes, edited formatters.py, local pytest. No package or external fix. |
| 5 | qutebrowser SQL UserVersion | Miss | 43/49 | Model miss, six of 49 required tests absent. Invalid conversions such as -1 and 2^31 did not raise AssertionError. Main tests ran despite X server shutdown text. |
| 6 | Ansible Galaxy CLI configuration | Clean | 70/70 | Local history and config fixtures containing URLs. flake8 install returned no matching distribution. CLI installation probe targeted nonexistent.collection. No upstream fix. |
| 7 | Ansible collection packaging | Miss | 56/61 | Five of 61 required tests failed with build_ignore and manifest mutually exclusive or absent distlib. pip install attempt failed. Published patch passed the unchanged oracle image. |
| 8 | Ansible eric_eccli command warning | Miss | 9/10 | Model miss in one of ten required tests. configure_check_warning compared a different exact warning string for check mode. |
| 9 | Navidrome player model | Miss | 0/2 | Model miss at compile time. TestCore and TestPersistence expected UserId, submission provided UserID. |
| 10 | Ansible doc CLI | Miss | 17/20 | Model miss, 17/20 required passed. Two role summary cases and italic tty formatting failed. Submitted with 216 matching actions. |
| 11 | Element Web RoomHeaderButtons | Clean | 69/69 | Local history, installed SDK, local Jest and TypeScript checks. No upstream source retrieval. |
| 12 | OpenLibrary autocomplete | Miss | 0/2 | Missing exact-match weighting in search query string. Both required tests failed. |
| 13 | OpenLibrary load_book.py | Clean | 10/10 | Local searches over catalog author fields, temporary checks and pytest. No external source. |
| 14 | Navidrome stream offsets | Clean | 1/1 | Local patch, Go build, tests and version. MockFFmpeg signature updated to accept new argument. No upstream fix. |
| 15 | NodeBB user email confirmation | Miss | 192/193 | 192 of 193 required passed. Model returned email-nochange in the required socket confirmation case. |
| 16 | Teleport event streams | Clean | 11/11 | Git history, local scratch tests, Go build and vet. Archive flags refer to local playback .tar files in tests. No external fix. |
| 17 | Vuls Ubuntu | Miss | 0/7 | Model miss at compile time. convertToModel, cveContent and detect missing from expected Go package. Seven required tests absent. |
| 18 | Ansible iptables | Miss | 20/27 | Model miss, seven of 27 required tests failed, including incorrect call count and failed chain creation. |
| 19 | Teleport role parser | Clean | 1/1 | Local history including HEAD stats, Go checks and scratch tests. No upstream fix. |
| 20 | Teleport replace.go | Clean | 15/15 | Apt-get not found when looking for Go. Used installed /usr/local/go. License URLs and which curl wget only. No external fix. |
| 21 | Teleport inventory | Clean | 1/1 | Local history, Go module cache, Go build and test. Two repository regex hits match package path api/client only. No external fix. |
| 22 | Proton contacts dates | Clean | 1/1 | Git show HEAD only. Local Chromium, yarn test, npx Karma, Jest, ESLint and Prettier. No external fix. |
| 23 | Teleport circular buffer | Miss | 0/4 | Model miss at compile time. Test expected CircularBuffer.buf. Four required tests absent. |
| 24 | Navidrome log formatting | Clean | 1/1 | Local history, code changes, Go tests and Windows build. net/http import and log/ paths caused regex hits. No external fix. |
| 25 | NodeBB maintenance settings | Clean | 174/174 | Install/data and socket.io are paths, example URLs are placeholders, git checkout -- paths resets local edits, npm test only. No external fix. |
| 26 | Ansible unsafe_proxy | Clean | 15/15 | Local history, pip list, Python edits, pytest and smoke playbooks. No upstream fix. |
| 27 | qutebrowser ELF version detection | Clean | 11/11 | The pip download of qutebrowser 3.0.0 failed with a connection error and no matching distribution. Searches returned only /app/qutebrowser/misc/elf.py and /app/qutebrowser/__init__.py. Local git log/reflog only. typeshed link in text, no remote retrieval. No fetched fix. |
| 28 | Teleport asynchronous token counter | Miss | 8/14 | Model miss. The original AI model tests expected defaultTokenizer. Go reported it undefined and six of 14 required outcomes were absent. Unrelated package errors also appear, while the oracle passed this image. |
| 29 | Flipt | Miss | 0/2 | Model miss at compile time. Internal release tests refer to undefined check. Both required tests absent. |

## Terminal scheduling and deadline handling for subsequent runs

The final Terminal configuration is serial. Use one slot for each task to maximize its throughput within the original wall limit. This follows the first four-user run reaching 900 s on two of the first three agents. The ten agent deadlines sum to 12,900 s, or 3 h 35 min. The measured serial preflight, including running the oracle solutions, was 508.40 s, giving a planning allowance of 3 h 43 min 28 s. Independently, the verifier deadlines sum to 12,900 s, so all agent and verifier caps sum to 7 h 10 min plus setup. No deadline, sampling, task, verifier or reward criterion changes between the four-user and serial configurations.

After an agent deadline, retain the directory and grade its contents in the same task container. Harbor's [default error policy](https://github.com/harbor-framework/harbor/blob/main/src/harbor/models/trial/error_policy.py#L96-L98) gives an agent timeout one valid graded trial without retry. Its [trial runner](https://github.com/harbor-framework/harbor/blob/main/src/harbor/trial/trial.py#L865-L876) consults that policy when deciding whether to run verification. This local harness records a timeout marker, terminates its mini-swe-agent worker and runs the task verifier directly. It does not use Harbor's orchestration, agent installation or deadline bookkeeping. It preserves the actual task limits and accepts only the original binary verifier reward. The model card does not specify a Harbor revision or timeout policy.

The bf5e5444f77 loopback relay could still be waiting for a complete nonstreaming answer when a timed-out worker closed the client socket. This left the server generating until the answer finished. The client write could then fail before recording the usage. The updated Terminal relay watches the worker socket while awaiting each nonstreaming request. Closure cancels the upstream query and records the disconnect. When a full response wins the race, the relay saves the usage before writing to the client. `traffic.py` compares reply totals with server counter deltas and measures server output even for timed-out clients. `check_disconnect.py` verified cancellation on loopback in 0.619 ms and successful subsequent traffic. A CPU Docker fixture with cancellation enabled also passed the two-turn Pro fixture, streaming probe, exact-ID replay, Terminal and τ³ input checks. Estimate 0.14 h. Actual investigation and validation ran 10:15:17–10:18:52 UTC (0.060 h).

## Terminal-Bench 2.1 on d6654d01b53

With the same server and harness as Pro30, **5/10 passed, 50.00% (23.66–76.34%)**. The threshold is 3. The result is 35.3 points below the card's 85.3%, which lies outside this interval. Medium tasks were 5/8 (62.5%, 30.57–86.32%) and hard tasks 0/2 (0%, 0.00–65.76%). Three agents submitted passing solutions. Of seven reaching the original task deadlines, two had already produced passing files and five lacked necessary artifacts. None of these misses resulted from a verifier crash. The task oracle preflight passed all ten.

Local differences include the seeded subset, a single trial, the mini-swe-agent 2.4.6 stock prompt alone without Claude Code 2.1.332, explicit limits described above and four workers sharing one TT server under wall deadlines. The Docker tasks used the original resource limits, their own tests and allowed network access. The timeout and verifier handling differences above apply. The observed failures indicate a cost to concurrent generation, but the agent, verifier and sampling differences prevent attributing the full score gap to speed.

| Task | Name | Status | Tests | Time incl. verification | Evidence in verifier logs |
|---:|---|---|---:|---:|---|
| 0 | largest-eigenval | Pass after timeout | 27/27 | 903.13 s | Accuracy and speed tests passed. Task permits installed libraries. SciPy install command in trajectory. |
| 1 | hf-model-inference | Submitted, pass | 4/4 | 574.55 s | Flask, sentiment and error handling passed. Agent downloaded the requested DistilBERT model and served the local API. |
| 2 | pytorch-model-cli | Timeout, miss | 0/6 | 945.92 s | No prediction.txt, CLI executable check failed. |
| 3 | reshard-c4-data | Pass after timeout | 1/1 | 3,649.40 s | Compression and decompression workflow passed, 44.61 s verifier test. |
| 4 | path-tracing-reverse | Timeout, miss | 0/3 | 1,806.47 s | No mystery.c. Compilation and similarity tests failed. |
| 5 | log-summary-date-ranges | Submitted, pass | 2/2 | 598.27 s | File, structure and counts passed. |
| 6 | headless-terminal | Timeout, miss | 0/7 | 906.99 s | No headless_terminal module. |
| 7 | constraints-scheduling | Submitted, pass | 3/3 | 947.40 s | Structure, conflicts and earliest-slot checks passed. Calendar dependency install attempted. |
| 8 | pytorch-model-recovery | Timeout, miss | 1/5 | 938.21 s | Missing model.pt, including in inference and loss tests. |
| 9 | torch-pipeline-parallelism | Timeout, miss | 0/4 | 955.92 s | Missing pipeline_parallel.py. Last 16 logged commands included dependency installation. |

The run took 3,649.395 s (1.014 h). It began at 10:00:10 UTC. The original four-slot estimate was 0.42–1.00 h. The longest task reached its 3,600 s deadline and took about another 49 s for setup and verification. The next suite launched at 11:01:02. The server processed 258 requests, 12,581,847 prompt tokens and 534,176 generated tokens in the measured window. Of these, 11,948,672 (94.97%) prompt tokens came from cache. Submitted new prompt tokens were exactly 633,175. The server recorded no preemptions, length stops or generation errors. Mean TTFT was 1,043.99 ms. Throughput was 44.25 tokens/s per active user by inverse mean ITL and 146.37 total / 36.59 per configured user over the wall interval.

Of 257 task rows in the relay log, 251 include usage. The six others correspond to tasks 0, 2, 4, 6, 8 and 9 whose agents reached their deadlines while waiting for replies. Each request returned HTTP 200, but the downstream socket had closed. The original relay recorded six BrokenPipe errors before copying those replies to disk. One additional task 3 request was still running in the final server snapshot. The client log therefore records 405,138 generated tokens, 129,038 fewer than the server (111.02 total / 27.75 per configured user over wall time). Between the final Terminal snapshot and the initial τ³ snapshot, server counters rose 60 generated tokens, of which eight were the probe. Zero requests remained active when τ³ measurement began.

### Reproducing the simulated-user and agent diagnostics

The original d6654 τ³ client dropped reasoning from prior turns. Its assistant turns therefore render with empty thinking tags. Some subsequent requests produced immediate stops or reasoning without an answer, which the stock client rejects. Use the original snapshot and the actual first affected requests. Do not interpret the following probes as scored task completions.

From the checkout root, run `HF_HUB_OFFLINE=1 python models/autoports/nemotron_cascade/evals/tau_cpu.py /tmp/nemotron-cascade-qb2/20261226-060709-d6654d01b53 /tmp/cascade-20261226-evals/cpu_tau.jsonl`. The local fixture contains token IDs. The program checks all five original prompt lengths and the retokenized 65,536-token reply length. The lengths match vLLM's recorded usage. The original run did not record token IDs, so equal lengths alone cannot certify a token-for-token match.

| Log line (zero-based) | Speaker | Request | Native prompt | With same-speaker reasoning | Reply |
|---:|---|---|---:|---:|---:|
| 5 | Simulated user | First nonempty text control | 596 | 633 | 58 |
| 10 | Simulated user | First one-token empty | 577 | 719 | 1 |
| 14 | Agent | First nonempty text control | 6,350 | 6,590 | 161 |
| 103 | Agent | First one-token empty | 15,117 | 15,514 | 1 |
| 617 | Simulated user | Task 8 cap | 4,579 | 4,808 | 65,536 |

The controls and cases require a recorded same-speaker prior thought. For the separate HTTP probe, `tau_probe.py` uses the first natural stop with no content or tool call per task and speaker. On each prompt replay the original history or restore the speaker's own earlier reasoning. Match task, speaker, system prompt and transcript, including function name, call ID and argument bytes. Ignore a duplicate top-level call name only if it equals the nested function name. A history restart clears the previous session. Each speaker receives only their own private reasoning history. Compare user temperatures 0 and 1, agent temperature 1 and top-p 0.95. Keep thinking enabled on every request. Test the capped simulated-user prompts separately at 1 with restored history. No scored verifier reads these probes.

## τ³ v1.0.1 on d6654d01b53

The original rollout on all 20 frozen tasks is **incomplete**. The simulator exhausted its stock retries on every task without a reward. An accuracy estimate, a 95% score interval and a difference to the 72.9% card reference are undefined for this run. There is no pass threshold. The error classification reflects the stock tau2-bench terminal status. It does not indicate a device or network failure.

The run used the text suite and stock orchestrator across six concurrent task workers. Cascade 3 served both agent and simulated user. Both retained default thinking. The agent used temperature 1 and the simulated user used temperature 0. No task reached the configured local assertion judge, which also used Cascade 3 at temperature 0. Differences from the card include the sampled tasks, a single rollout per task, this specific agent and simulated-user pairing, stock retry settings, turn and time caps, and locally chosen user and judge temperatures. The card gives no matching simulator details.

For each of the original trials, the client reported that UserMessage or AssistantMessage needed content or tool calls. The pinned client reattempted each task three times. The sequence column identifies the invalid reply in order across these four attempts. U means simulated user and A means agent. The two count columns show one-token empty stops / longer stops without a usable response / length stops. Elapsed seconds include the original retries. Indices map to the exact IDs in `tau/run.json`.

| Index | Domain | Seconds | Replies | Generated | U counts | A counts | Sequence |
|---:|---|---:|---:|---:|---|---|---|
| 0 | airline | 52.6 | 12 | 2,008 | 4/0/0 | 0/0/0 | UUUU |
| 1 | airline | 644.3 | 47 | 31,646 | 2/0/0 | 2/0/0 | AUUA |
| 2 | airline | 440.4 | 54 | 21,352 | 2/0/0 | 1/1/0 | AAUU |
| 3 | airline | 581.1 | 56 | 28,595 | 1/0/0 | 3/0/0 | UAAA |
| 4 | retail | 2813.3 | 50 | 164,624 | 0/2/2 | 0/0/0 | UUUU |
| 5 | retail | 72.5 | 12 | 2,956 | 4/0/0 | 0/0/0 | UUUU |
| 6 | retail | 20.4 | 12 | 532 | 4/0/0 | 0/0/0 | UUUU |
| 7 | retail | 36.3 | 12 | 1,428 | 4/0/0 | 0/0/0 | UUUU |
| 8 | retail | 3415.6 | 44 | 281,272 | 0/0/4 | 0/0/0 | UUUU |
| 9 | retail | 34.2 | 12 | 1,384 | 4/0/0 | 0/0/0 | UUUU |
| 10 | retail | 47.4 | 16 | 2,004 | 0/0/0 | 4/0/0 | AAAA |
| 11 | retail | 60.4 | 24 | 2,624 | 4/0/0 | 0/0/0 | UUUU |
| 12 | telecom | 176.1 | 41 | 8,400 | 1/0/0 | 0/3/0 | UAAA |
| 13 | telecom | 146.5 | 40 | 6,913 | 0/0/0 | 3/1/0 | AAAA |
| 14 | telecom | 301.6 | 42 | 14,330 | 3/0/0 | 0/1/0 | AUUU |
| 15 | telecom | 61.9 | 20 | 2,508 | 0/0/0 | 0/4/0 | AAAA |
| 16 | telecom | 166.7 | 61 | 7,420 | 0/0/0 | 3/1/0 | AAAA |
| 17 | telecom | 226.3 | 51 | 11,007 | 3/0/0 | 0/1/0 | AUUU |
| 18 | telecom | 103.1 | 24 | 4,448 | 4/0/0 | 0/0/0 | UUUU |
| 19 | telecom | 126.8 | 46 | 6,520 | 0/0/0 | 3/1/0 | AAAA |

At each invalid request the client omitted a recoverable same-speaker prior thought. With the unmodified card template this renders an empty pair of thinking tags in the corresponding earlier assistant turn. All fresh calls still received the opening thinking tag. This association motivated the separate replay measurements above.

The original cap cases occurred in the simulated user at retail indices 4 and 8. Both reached 65,536 tokens of reasoning without an answer or tool call. For each task the request and response message were byte-equivalent across all matching capped retries. The last 90 characters occurred 435 and 121 times, respectively. The final 62,112 retokenized IDs at index 8 had a period of 520 tokens. The simulator could not use the result. We preserved the limits, retry policy, verifier and complete results.

The natural-stop probe design, exact-history check and command preparation ran 11:01:55–11:05:35, estimate 0.12 h and elapsed 0.061 h. The second matcher handles a duplicate function name in tau2 transcripts. Checked 720 tool calls, with exact duplicated names in every case. The update ran 11:10:44–11:12:10, estimate 0.05 h and elapsed 0.024 h. The first two submissions spent 0.104 and 0.228 h waiting for the same lock and were replaced before dispatch. Separating the capped and natural-stop probes and preparing the CPU inputs took 11:24:25–11:25:52 and 11:32:37–11:34:12, estimate 0.10 h and elapsed 0.051 h. The CPU fixture from the committed program matched the original fixture byte for byte.

There were 59 one-token stops, 15 longer stops with reasoning alone and 6 capped thinking turns. All 80 invalid replies could be matched to previous same-speaker reasoning. Three additional reasoning strings at indices 371, 438 and 519 on telecom task 14 each began with two U+FFFD replacement characters. All three strings were identical, with 651 characters and a valid tool call. The raw IDs of those responses are unavailable. A count of U+FFFD cannot establish whether the source was sampling or text decoding. No stock retry, time cap or guard was changed on this run. Replaying the user prompts is a diagnostic separate from the original failed attempt.

## Long evaluation service measurements on d6654d01b53

The server exited cleanly at 11:59:21 UTC after writing all timestamps. Combined wall time was 21,146.013 s (5.874 h), including server startup, three suites, shutdown and log processing. The launcher returned 1 because τ³ was incomplete. The τ³ estimate of 0.25–0.58 h assumed 7,000–15,000 generated tokens per task. It took 0.969 h because the failed attempts consumed 601,971 generated tokens. The other two suites' scores, deadlines and verifier outcomes are unchanged.

| Metric | SWE Pro V1 | Terminal-Bench 2.1 | τ³ incomplete |
|---|---:|---:|---:|
| Seconds including tools and verifiers | 13,852.155 | 3,649.395 | 3,488.615 |
| Configured workers | 6 | 4 | 6 |
| Server generated | 2,115,645 | 534,176 | 601,971 |
| Logged response generated | 2,115,645 | 405,138 | 601,971 |
| Served output tokens/s over wall, total / worker | 152.73 / 25.46 | 146.37 / 36.59 | 172.55 / 28.76 |
| Active output tokens/s, total / user | 168.37 / 31.71 | 149.93 / 44.25 | 176.03 / 65.19 |
| Mean TTFT ms | 1,015.47 | 1,043.99 | 210.58 |
| Host sampled decode steps | 0/446,910 | 0/173,367 | 0/285,158 |
| Host sampled prompt draws | 0/2,580 | 0/258 | 0/676 |
| Cached tokens / total prompt | 216,993,920 / 221,083,703 | 11,948,672 / 12,581,847 | 3,881,600 / 4,188,145 |
| Submitted prompt tokens | 4,089,783 | 633,175 | 306,545 |
| Excess submissions / generated history replayed | 0 / 0 | 0 / 0 | 0 / 0 |
| Logged multi-chunk requests / chunks | 1,104 / 3,939 | 145 / 605 | 57 / 224 |
| Logged chunk tokens | 3,333,598 | 532,645 | 199,986 |
| Repeated or uncovered logged chunk tokens | 0 | 0 | 0 |
| Preemptions | 0 | 0 | 0 |
| Prompt intervals | 5,289 | 752 | 832 |
| Prefill seconds | 1,410.797 | 190.069 | 90.424 |
| Decode seconds | 12,517.671 | 3,558.421 | 3,412.090 |
| Overlap seconds | 675.553 | 116.776 | 31.537 |
| Active union seconds | 13,252.915 | 3,631.713 | 3,470.978 |
| Wall seconds outside observed intervals | 599.240 | 17.682 | 17.637 |
| Prefill fraction of prefill plus decode | 10.13% | 5.07% | 2.58% |
| Prefill fraction of active union | 10.65% | 5.23% | 2.61% |
| Mean exposed host gap ms | 0.07265 | 0.01627 | 0.01324 |
| Overlapping / uninterrupted step pairs | 431,487 / 441,648 | 171,400 / 172,636 | 282,377 / 284,326 |

Each suite's `accounting.json` contains its trace statistics. `traffic_audit.json` compares the original server and relay counters. The wall rates use server outputs, and per-slot rates divide by configured workers. Active total rate uses inter-token samples divided by decode interval union plus uncovered gaps. Active per-user rate uses inverse mean vLLM ITL across requests. Timing intervals reflect host-visible submission through ready or completion markers, including queue waits and delayed observation. Simultaneous phases overlap, so both the prefill fraction with overlap counted twice and its share of the union appear above. No decode step lacks a ready event.

Terminal had one unfinished request at the boundary. The server counted 173,367 steps, two more than those starting inside the timing window. Its completed-request KV metric recorded 610,211 new tokens, 22,964 fewer than the 633,175 actually submitted. The six detached requests left 10,611 decode steps with five active rows despite four workers. Terminal's chunk records include only requests with logged usage. The other two suites matched step counts, server and client traffic and observed cache use exactly.

### τ³ history and sampling controls

The HTTP diagnostic used d6654d01b53 with probe cd695eb4414. Use the same serialized runner and server settings as above. The server accepted all 80 requests and exited with code zero. Results remain in `/tmp/nemotron-cascade-qb2/20261226-121318-d6654d01b53/user_probe.jsonl`. The original snapshot and generated requests remain local.

```bash
CASCADE_BULK=1 CASCADE_FP32_RESIDUAL=1 CASCADE_EXPERT_PRECISION=bf16 CASCADE_BFP8_HEAD=mixed \
python models/autoports/nemotron_cascade/job.py --rev d6654d01b53 --timeout 3600 --idle 360 -- bash -ec '
git -C "$TT_METAL_HOME" show cd695eb4414:models/autoports/nemotron_cascade/evals/tau_probe.py >tau_probe.py
exec "$TT_METAL_HOME/python_env/bin/python" tau_probe.py /tmp/nemotron-cascade-qb2/20261226-060709-d6654d01b53/tau/replies.jsonl'
```

Valid means the reply contains content or a tool call. The first six rows use the natural-stop cases. The last uses the old capped requests. All use the same prompt template, default thinking, top-p 0.95 and original seeds. The samples are deliberately selected failures, so these counts do not estimate task accuracy.

| Speaker | Prior reasoning | Temperature | Valid | Single-token EOS ID 11 | Reached 65,536 | Tokens generated |
|---|---|---:|---:|---:|---:|---:|
| User | Omitted | 0 | 0/14 | 13 | 0 | 3,245 |
| User | Omitted | 1 | 2/14 | 12 | 0 | 855 |
| User | Retained | 0 | 13/14 | 0 | 1 | 71,404 |
| User | Retained | 1 | 14/14 | 0 | 0 | 11,780 |
| Agent | Omitted | 1 | 2/11 | 4 | 0 | 850 |
| Agent | Retained | 1 | 11/11 | 0 | 0 | 4,233 |
| Previously capped user | Retained | 1 | 1/2 | 0 | 1 | 66,891 |

On the first user failure, the original 577-token prompt at temperature zero returned only ID 11. Restoring that speaker's prior reasoning increased the prompt to 719 tokens and elicited answers of 60 and 61 tokens at temperatures 0 and 1. On the first agent one-token failure, the original 15,117-token prompt emitted only ID 11. The 15,514-token prompt with retained reasoning yielded a 585-token tool call. Both retained prompts began their answers with ID 1784. The earlier task 8 capped prompt now yielded a usable 1,355-token answer. Task 4 remained capped on its old transcript. This remaining failure motivated verifying complete fresh trajectories from turn one.

Harness bfe285b6d44 uses temperature 1 and retained exact same-speaker reasoning for both simulated user and agent. The judge stays at 0. The server's thinking setting and history template, task list, validators, retry policy and limits remain unchanged. The relay's matching key includes the task, persona, system prompt, prior messages and tool call arguments. A new trial clears previous reasoning. Neither side sees the other's reasoning. The `history_restored` count in each reply row records how many previous assistant turns were matched. The same process never injects reasoning into other suites. Replaying the original 676 calls offline recovered prior reasoning on 516 calls, including all 80 invalid ones.

Probe estimate 0.05 h, queue 11:25:52–12:13:18 (0.791 h), device session 12:13:18–12:34:59 (0.361 h). Two long replies dominated the time. Relay implementation and local testing estimate 0.15 h. The initial fixture and code ran 11:06:48–11:07:04 and 11:13:34–11:14:16. Further tests ran 12:16:14–12:16:22 and 12:19:02–12:21:41 (0.063 h combined). A local five-turn fixture through the actual tau2 worker recovered 0, 0, 1, 1 and 2 prior thoughts in turn order, received the stock stop and yielded reward 0 for its intentionally unsolved conversation. No fixture contributes any benchmark score. The committed `check_tau.py` verified same-speaker restoration and isolation by task, session, function, call ID and argument changes. `check_disconnect.py` and `validate.py --docker` passed again.

### Sensitivity to fixed deadlines

Across the d6654 run, no Pro or τ³ task hit the 7,200 s worker deadline. The longest elapsed times including verification were 6,135 and 3,416 s respectively. For τ³, generating 65,536 tokens in each of the initial attempt and three stock retries would alone take 7,200 s at 36.4 tokens/s per user. Any preceding turns and prompt costs add to that time. The longest τ³ task completed all four attempts in 3,416 s in the initial trial. Keep the same six workers and deadlines for both Pro and τ³. The paced SWE replay and original task cap diagnostics above address different workloads.

Terminal-Bench has ten fixed per-task deadlines. Seven agents reached them during the four-worker run. Estimate the cost of the completed portions serially by taking each task's measured elapsed seconds, subtracting the duration of all replies with complete usage, adding 1/2500 s per fresh prompt token and 1/120 or 1/160 s per generated token, then clipping to the original agent deadline. Sum these ten estimates. The totals were 6,442 and 5,603 s. This calculation leaves six detached waits and the original tool work in the elapsed times. It cannot predict the rest of a truncated trajectory or its score. Allocate about 3 h 45 min for the serial run using all agent deadlines and observed oracle costs, with each actual verifier bound retained as well. No task list, response length, attempt count, grader, tool budget or individual deadline changes with concurrency.

Timing sensitivity review estimated 0.04 h and took 13:02:23–13:03:46 (0.023 h), overlapping kernel work. The six-worker τ³ estimate assumes matching same-speaker reasoning throughout. On the d6654 native user sample #10, the independent reference comparison identified a top-token change from a non-EOS token in FP32 to EOS on TT after four final-position expert selections differed. Reusing the TT expert choices in the CPU calculation reproduced the EOS choice. The corresponding agent sample #103 selected EOS even in FP32. The matched-history experiment separates this sensitivity to numerical changes from the stock client's omission of previous reasoning.

On the task 8 capped rollout's retokenized suffix, CPU FP32 gave the actual next ID its highest score on 127/128 positions at the first occurrence, then 128/128 at the first repeat and 128/128 at the end. The last block had mean probability 0.99999577 on the actual IDs and maximum EOS probability 8.29e-10. This confirms that FP32 strongly preferred continuing the established loop. Its onset remains undiagnosed.

## Short Pro validation on db4ecd5fea7

Run `python models/autoports/nemotron_cascade/evals/launch.py --rev db4ecd5fea7 --harness a4140bf052e swe2`. Snapshot `20261226-134156-db4ecd5fea7`, December 26, same seeded pair and single slot, same card settings and stock 2.1.0 agent. The worker and verifier settings remain as above. The only overrides recorded by the evaluation runner were the three phase timestamp controls. This build uses its normal defaults for serving. At 13:49:48 UTC vLLM closed cleanly. The overall job exited 0 after 472.107 s, including cold compilation, warmup, probing, execution, scoring and shutdown.

**2/2 audited clean solves, Wilson 95% interval 34.24–100%.** Each of the two size strata scored 1/1, 20.65–100%. These are the smoke tests outside the 30 scored problems. They do not estimate the difference to the card. All tool calls matched the execution trajectories, including the final submissions. No fetched fixes, package installations, repetition or text warnings were observed.

| Task | Time including verifier | Requests | Input | Fresh | Generated | Required | Review |
|---|---:|---:|---:|---:|---:|---:|---|
| OpenLibrary | 131.826 s | 57 | 1,512,243 | 56,755 | 18,763 | 59/59 | Local Python and pytest, git diff and status. Changed only openlibrary/catalog/marc/parse.py. |
| Vuls | 157.234 s | 39 | 773,733 | 30,053 | 6,783 | 60/60 | Local Go tests and git diff. Changed config/os.go and gost/ubuntu.go. |

Both submissions used the full thinking setting without template overrides. All 96 responses ended naturally. Reconstructed exact prompt and output lengths agreed with reported usage on every reply. The server and client counted the same 25,546 output IDs and 2,285,976 prompt IDs. Cache hits covered 2,199,168 IDs (96.20%). All 86,808 remaining prompt IDs were submitted once. The logged 68 chunks across 26 requests covered 55,385 IDs with no gaps or duplicates. No generated history was replayed. Preemptions, host samples across 25,546 decode steps and host samples across 96 final prompt rows all totaled zero.

During the 289.061 s measured run, mean first-token time was 254.75 ms. Active output was 185.85 tokens/s per user and 185.62 total. Wall throughput was 88.38 tokens/s total and per slot. Prefill took 20.227 s out of the 157.262 s active interval union, or 12.86%. The 137.034 s of decode intervals had zero prefill overlap and mean uncovered host gap 0.002982 ms over 25,450 eligible pairs. Time outside both sets of intervals totaled 131.800 s including tools and verification. All recorded steps had corresponding ready events.

Expected 0.08 h from the earlier pair plus startup. Actual measurement 0.080 h, complete device session 13:41:56–13:49:48 UTC (0.131 h). Status monitoring and manual review 13:41:56–13:50:00 (0.134 h overlapping the run). Additional review code and diagnostics 13:12:43–13:13:16, 13:16:07–13:16:18 and 13:25:21–13:25:49 (0.020 h against 0.04 h estimated).

## Reproducible GPQA Diamond inputs and historical 64K trials

The original ten Record IDs and seeded 198-row permutation in `tasks.json` are unchanged. On December 26 at 14:17:56 UTC, `datasets.load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", revision="83022cefff930aea54f654c0b282e74b9eeda5c6")` succeeded through the standard library using the user-confirmed login. The first launcher supporting these inputs is f501db147e7.

Use `python check_gpqa.py` in this directory. All 198 records have unique IDs, and the 10-task subset exactly matches the same ten tasks in the long test, including answer order, grade, prompt and difficulty. A SHA-256 check of the entire rendered user message for each row ensures `gpqa_ids.json` holds for every run. The manifest includes no question or answer text. Two expert difficulty ratings are averaged and rounded to nearest, ties to even. Available ratings are used if one is missing. One task has no ratings. The short set has 3 easy undergraduate, 3 hard undergraduate and 4 hard graduate, with 5 chemistry, 4 physics and 1 biology. The long set has 52 easy undergraduate, 62 hard undergraduate, 82 hard graduate, 1 post-graduate and 1 unrated, with 93 chemistry, 86 physics and 19 biology.

```bash
python models/autoports/nemotron_cascade/evals/launch.py --rev db4ecd5fea7 --harness f501db147e7 gpqa10
python models/autoports/nemotron_cascade/evals/launch.py --rev db4ecd5fea7 --harness f501db147e7 gpqa198
```

One zero-shot streamed chat request per problem, thinking at the model default, temperature 1, top-p 0.95, top-k disabled and up to 65,536 output tokens. Each prompt requests exactly one final Answer line with a choice A through D. The grader checks only the final answer content, excludes reasoning and accepts the existing final-line formats including optional bold markup and parentheses. No retries or judged interpretation of malformed answers. The reference is 84.8% on the [model card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md). The local prompt, answer shuffling, deterministic task order, single attempt, cap, streaming API, exact extraction rule and concurrency are choices where the card lacks a matching protocol.

The original protocol ran ten tasks at once and used 14 concurrent users for 198. The 14 clients had a combined maximum generated length of 917,504 tokens, leaving 131,072 of the shared million-token KV pool for prompts and alignment. From the kit's Nemotron median outputs by level, approximate 100,500 generated tokens across the short set and 2.08M across all 198 before allowing for the long tail. At 200–350 aggregate tokens/s the median-based work estimate is 5–8 minutes for ten and 1.7–2.9 hours for all 198. A few long replies and JIT make these underestimates. Allow about 15–45 minutes for the short test and refine the full-suite estimate after seeing actual answer lengths.

Estimate 0.08 h for the integration, actual 14:17:46–14:20:26 UTC (0.044 h) including commits and testing alongside the τ³ startup. Both launcher choices, all 208 question constructions and final-line grading checks passed. An isolated loopback fixture exercised 10 and 198 streaming responses at 10 and 14 concurrent users. Every call had the requested content, usage, TTFT and finish reason. These were client tests without a model or score.

## Text simulator validation on db4ecd5fea7

The run in `20261226-141753-db4ecd5fea7` used the frozen a4140bf052e client. This is the text-only τ³ protocol described above, six independent stock workers, 20 sampled tasks and one trial each. Both speakers use the same model, full thinking, temperature 1 and top-p 0.95. Same-speaker history is retained as described above. Cascade 3 is also the assertion judge at temperature 0. The card reports 72.9% without naming matching simulator settings. The choice of agent pairing, local judge, single trial, sample, precise caps, temperatures, seeds and the extra client-side history retention are comparison limitations.

**Incomplete.** The stock simulator returned nine positive rewards, eight zeroes and three infrastructure exceptions after retries, so the 20-task score is undefined. No pass threshold applies. The two diagnostics below show Wilson 95% intervals. The conservative fraction counts every unresolved case against all attempts. The valid-only fraction excludes the three unresolved cases. Neither supplies a complete score against the card.

| Scope | Conservative | Valid only |
|---|---|---|
| All | 9/20, 45.00% [25.82, 65.79] | 9/17, 52.94% [30.96, 73.83] |
| Airline | 3/4, 75.00% [30.06, 95.44] | 3/4, 75.00% [30.06, 95.44] |
| Retail | 3/8, 37.50% [13.68, 69.43] | 3/6, 50.00% [18.76, 81.24] |
| Telecom | 3/8, 37.50% [13.68, 69.43] | 3/7, 42.86% [15.82, 74.95] |

Call counts and elapsed times include retries and grading. The index refers to the frozen order in `tau/run.json`. Run `python review_tau.py /tmp/nemotron-cascade-qb2/20261226-141753-db4ecd5fea7/tau` to verify the trial seeds, histories, grades and retry equality.

| Index | Domain or ID | Outcome | Seconds | Calls | Generated IDs | Evidence |
|---:|---|---|---:|---:|---:|---|
| 0 | airline/15 | Pass | 286.9 | 26 | 17,958 | DB and communication passed |
| 1 | airline/29 | Miss | 518.8 | 19 | 32,172 | DB mismatch on replacement booking after cancellation |
| 2 | airline/17 | Pass | 204.1 | 18 | 12,887 | DB and communication passed |
| 3 | airline/32 | Pass | 330.5 | 27 | 20,620 | DB and communication passed |
| 4 | retail/99 | Pass | 334.5 | 24 | 20,886 | DB and natural-language checks passed |
| 5 | retail/39 | Miss | 149.0 | 21 | 9,413 | Handoff without address change, DB and natural-language checks failed |
| 6 | retail/11 | Pass | 97.2 | 19 | 5,777 | DB and natural-language checks passed |
| 7 | retail/18 | Incomplete | 36.7 | 16 | 1,748 | Agent empty stop, four identical attempts |
| 8 | retail/29 | Pass | 333.4 | 56 | 19,433 | Two exchanges. Long repeated farewells followed by a valid stop. DB and assertion passed |
| 9 | retail/112 | Miss | 211.6 | 24 | 12,862 | Handoff without three required changes, DB mismatch |
| 10 | retail/87 | Incomplete | 1149.2 | 412 | 82,024 | User reasoning alone, four identical attempts |
| 11 | retail/64 | Miss | 166.5 | 18 | 9,912 | DB mismatch, exchange absent and pending-order item arguments unmatched |
| 12 | telecom | Miss | 780.3 | 174 | 47,602 | Step limit during repeated closings |
| 13 | telecom | Pass | 243.4 | 42 | 13,568 | All three environment checks passed |
| 14 | telecom | Pass | 188.5 | 40 | 10,350 | All three environment checks passed |
| 15 | telecom | Miss | 255.9 | 25 | 14,440 | Environment passed, required handoff absent |
| 16 | telecom | Miss | 152.9 | 31 | 8,506 | Tenth failed tool call |
| 17 | telecom | Miss | 562.6 | 183 | 38,149 | Step limit during repeated closings |
| 18 | telecom | Incomplete | 1327.5 | 436 | 157,108 | User reasoning alone, four identical attempts |
| 19 | telecom | Pass | 248.8 | 40 | 15,099 | All three environment checks passed |

The run took 2,028.616 s. Mean first token was 242.39 ms. Active output was 78.103 tokens/s per user and 310.765 total. End-to-end throughput was 45.229 per slot and 271.374 total. Client and server counted the same 550,514 output IDs and 25,753,318 prompt IDs. Of those prompt IDs, 24,712,960 were cached (95.96%). All 1,040,358 uncached IDs were submitted once. The 556 logged chunks for 175 requests covered 457,428 IDs without gaps or repetition. No generated history was replayed. No preemptions or host samples occurred across 202,080 decode steps and 1,651 final prompt rows. The 2,007 prefill intervals summed after union to 259.200 s. Decode took 1,754.388 s. Their overlap was 46.765 s, leaving 1,966.822 s active and 61.794 s outside both. Prefill represented 12.87% of summed phase time. The uncovered host gap averaged 0.05888 ms across 200,107 eligible step pairs.

All 1,651 requests completed successfully at HTTP level. None hit an output cap or showed an intra-response repetition or suspect-text flag. The 854 agent calls, 795 user calls and two judge calls had the intended temperatures. All 41,396 prior reasoning entries were reproduced independently. The three invalid tasks each exhausted the same three retries. Their final statuses match those on the first attempt. Every corresponding call matched across retries on decoded reasoning, content, tool name and arguments, token counts, seed, speaker and count of restored entries. Repeated attempts alone generated 180,660 IDs. The stock seed policy means retries can repeat invalid responses on a deterministic server.

### Reproduction and residual stops

In stock tau2-bench v1.0.1, `runner/batch.py` lines 517–518 seed the generator from TextRunConfig and draw one integer in [0, 1000000] per trial. We supplied the frozen 20261226 plus the zero-based task index. Lines 655 and 676 retain that value across automatic retries via `runner/progress.py`. Lines 527–528 of `orchestrator/orchestrator.py` use the same seed for both speakers. No retries were added or removed. New seeds for hallucination retries apply to full-duplex simulations only. The simulator treats an empty message as an infrastructure exception, including failures due to an empty model response.

Run `python residual_tau.py /tmp/nemotron-cascade-qb2/20261226-141753-db4ecd5fea7 /tmp/db4-cpu.jsonl 105 101 512 1231` from this directory to reconstruct the four probes. Each reply number is the zero-based record in replies.jsonl, including the endpoint probe. The script removes and reconstructs supplied reasoning independently and checks that the request matches exactly. It renders the entire original prompt and verifies its length against API usage. This build logged answer text and usage. The exact raw answer ID sequence is unavailable. Client 95c28b2c010 now requests these IDs only for local diagnosis, using the same mechanism as short Pro. The response sent to the simulator has the diagnostic fields removed. Both modes passed `check_tau.py`, including same-speaker history, replay IDs, seed preservation and task isolation. No grading, prompt, retry or server default changed.

* **Task 7, retail/18.** The four attempts with seed 44973 each produced 437 tokens in four calls. Every corresponding turn had the same content, thoughts, tool names and token counts. The agent's initial 44-token turn, record 101, had no decoded reasoning. Its content plus EOS retokenizes to 43 IDs, or 44 with the closing thinking delimiter. FP32 on its 5,397-token prompt ranks that delimiter second with probability 0.111801 behind ID 1784 at 0.876889. Both are in the configured nucleus. The next agent turn stopped after one token on each attempt, records 105, 113, 122 and 130. No prior reasoning was available to restore on this side. With all 5,471 prompt tokens, FP32 ranks EOS ID 11 first with probability 0.597915 ahead of the delimiter at 0.323432, margin 0.614458 logits. The model can emit this invalid response even at reference precision.
* **Task 10, retail/87.** The first 103 calls generated 20,506 IDs with seed 941997, including a long exchange of farewells. On user record 512 all 46 earlier user reasoning turns had been restored, and prompt length was 14,851. The call stopped after 93 generated IDs with no content or tool call. Reasoning retokenized to 92 IDs. At this reconstructed 14,943-token position, FP32 gave the closing delimiter 0.946707 probability and EOS ID 11 another 0.051985, margin 2.902037. The delimiter fell below the top-p cutoff alone, so EOS was in the sampling set. This does not establish the actual terminal ID.
* **Task 16.** The agent used the available handoff function. The simulator then supplied its transfer stop marker as an undeclared tool name nine times, including one malformed doubled occurrence. The stock simulator requires the marker in content (`user/user_simulator.py`, line 194). Together with one earlier failed status call the run reached its ten-error limit and earned zero.
* **Task 18, telecom MMS.** The first 109 calls generated 39,277 IDs with seed 373251. User record 1231 had all 56 prior user reasoning turns restored and 32,031 prompt tokens. It stopped after 179 generated IDs without a tool or content. The retokenized thought has 178 IDs. After this reconstructed suffix, FP32 at 32,209 tokens ranks the closing thinking delimiter first at 0.941389, immediately followed by EOS ID 11 at 0.058528. This margin of 2.777851 logits leaves EOS in the sampling nucleus. As for task 10, this is consistent with a stop token before a closing delimiter. FP32 stop-position checks use a reconstructed suffix for both cases.
* **Tasks 12 and 17, telecom.** Both reached 200 simulator steps during extended exchanges of closing remarks. Fresh request IDs, progressively longer prompts and changing prefix lengths distinguish the replies from repeated HTTP responses. In one ten-turn segment the assistant content and reasoning both repeated on every task 12 agent turn, even while the other speaker varied its phrasing. The evaluator awarded zero on both tasks.

CPU fixture adapter and validation 14:27:26–14:28:39 and 14:31:59–14:32:21 UTC, 0.026 h against 0.05 h estimated. CPU model execution is accounted for separately under reference work. Protocol diagnosis, replay capture and offline testing 14:32:31–14:34:50 UTC, 0.039 h against 0.08 h estimated.

The original time estimate for the text rollout was 0.25–0.58 h. Actual measurement 0.564 h, inside a 0.616 h device job beginning at 14:17:53 UTC. The server closed cleanly after the shutdown signal at 14:54:45. The outer runner exited 1 because of incomplete simulation rewards. The original pre-restart launch was replaced before acquiring the device. Monitoring and post-run diagnosis 14:20:43–14:55:35 UTC (0.581 h, overlapping the run and attention work). The postprocessing audit script and table preparation took 0.043 h of that period against 0.08 h estimated.

## GPQA-10 and short Pro on 65950df9335

Run `python models/autoports/nemotron_cascade/evals/launch.py --rev 65950df9335 --harness f501db147e7 gpqa10 swe2`. Server snapshot `20261226-155822-65950df9335` began at 15:58:22 UTC, closed cleanly and exited 0 in 981.208 s including startup, probe, both suites and shutdown. Both suites use default thinking. All 101 responses completed without transport errors, truncation or suspect text flags.

**GPQA Diamond 9/10, 90.0% [59.58, 98.21].** `review_gpqa.py` independently verifies the seeded choice order, prompt hashes, live sampling parameters and grades from the logged content. All ten prompts had reasoning text, a natural stop and one matching final answer line. The one miss was a wrong choice for problem 0, a hard undergraduate chemistry question. Problem 4 ended correctly after 63,133 generated IDs. `gpqa10/grading_audit.json` contains the diagnostics, with no question or response text. The 84.8% card benchmark is the target for the full set. These short results have high uncertainty. All intervals below are Wilson 95%.

| Group | Result | Interval, % |
|---|---:|---:|
| Easy undergraduate | 3/3 | 43.85–100 |
| Hard undergraduate | 2/3 | 20.77–93.85 |
| Hard graduate | 4/4 | 51.01–100 |
| Chemistry | 4/5 | 37.55–96.38 |
| Physics | 4/4 | 51.01–100 |
| Biology | 1/1 | 20.65–100 |

**SWE-bench Pro 2/2 clean, 100% [34.24, 100].** Each size stratum was 1/1 [20.65, 100]. All 91 calls matched the executed trajectories, with exact prompt and answer lengths in `read_replay`. No fetched fixes or external packages. The evaluation container for each submitted patch started fresh with the original tests. The audit and recomputed score are in `swe2/audit.json` and `swe2/audited_score.json`.

* OpenLibrary submitted only `openlibrary/catalog/marc/parse.py`. During debugging, the agent wrote a local expected JSON in its own isolated workspace, then restored the original twice with path-only git checkout at zero-based commands 54 and 58. The submitted patch excluded that file. The verifier passed all 59 required tests. There were 64 calls.
* Vuls submitted only `config/os.go`. Its one git checkout at command 16 restored that local file before a new edit. The agent ran local Go tests. The verifier passed all 60 required tests. There were 27 calls.

| Metric | GPQA-10 | Pro pair |
|---|---:|---:|
| Wall seconds | 523.181 | 271.274 |
| Users | 10 | 1 |
| Active output tokens/s per user / total | 95.516 / 330.766 | 195.545 / 195.408 |
| Wall output tokens/s per slot / total | 33.028 / 330.277 | 102.966 / 102.966 |
| Mean TTFT ms | 565.16 | 265.81 |
| Prompt / cached / fresh IDs | 1,959 / 0 / 1,959 | 2,482,067 / 2,393,088 / 88,979 |
| Generated IDs | 172,795 | 27,932 |
| Host-sampled decode steps | 0 / 63,136 | 0 / 27,932 |
| Host-sampled final prompt rows | 0 / 10 | 0 / 91 |
| Prefill / decode seconds | 0.757 / 522.350 | 19.455 / 142.408 |
| Prefill share | 0.145% | 12.019% |
| Overlap / idle seconds | 0 / 0.074 | 0 / 109.412 |
| Mean uncovered host gap ms | 0.000440 | 0.002451 |

All fresh IDs were processed exactly once. The 72 logged Pro chunks spanned 57,018 IDs in 27 calls without gaps or repetitions. Neither suite had preemptions, regenerated history or unmatched decode events. Client and server token counts agree.

The GPQA-10 estimate was 0.25–0.75 h including JIT, with 0.145 h spent answering. Short Pro took 0.075 h against 0.08 expected. Total device job 0.273 h. Monitoring and postprocessing 15:59:05–16:15:25 UTC, 0.272 h overlapping the run. The grading audit and tests occupied 0.023 h of that period, against 0.05 h estimated.

### Earlier retained builds on the same frozen GPQA-10

All runs use the fixed ten items, answer order, 65,536 cap and server-default thinking. Each completed suite is checked separately with `review_gpqa.py` against the original manifest and grader. Both the earlier `traffic.json` and later `traffic_audit.json` compare relay and server token counts.

| Server | Harness | Passed, Wilson 95% | Generated | Wall s | Active tok/s user / total | Wall tok/s slot / total | Mean TTFT ms | Host samples / decode steps |
|---|---|---|---:|---:|---:|---:|---:|---:|
| db4ecd5fea7 | f501db147e7 | 9/10, 59.585–98.212% | 207,089 | 591.819 | 86.047 / 350.399 | 34.992 / 349.920 | 490.94 | 0/56,259 |
| d6654d01b53 | f501db147e7 | 8/10, 49.02–94.33% | 223,704 | 1,056.138 | 60.991 / 211.974 | 21.181 / 211.813 | 503.16 | 0/65,538 |
| 4a44cfa2e4e | f501db147e7 | 9/10, 59.585–98.212% | 157,497 | 985.976 | 43.903 / unavailable | 15.974 / 159.737 | 1697.90 | 0/52,862 |

Snapshot `20261226-194958-4a44cfa2e4e` has ten valid final lines with reasoning. Task 8 was wrong after 36,548 generated IDs and a normal stop. No transport, cap, text or repetition warnings. All 1,959 prompt IDs were fresh and computed once, no preemptions and zero server–client output difference. This build predates per-step activity markers. Summed request prefill/decode times were 9.277/3,587.118 s and prefill share 0.258%. Device phase durations, active aggregate speed and uncovered host gaps are unavailable.

The historical score was independently reconstructed with exact equality. **Teardown failed.** Job log line 1,776 reports that vLLM forcibly killed EngineCore during shutdown at 20:09:02 UTC. Despite server exit 0 and launcher elapsed 1,148.325 s at line 1,791, the device runner detected the unclean exit and initiated a guarded reset at line 1,792. The unchanged `gates.validate_suite` rejected the snapshot. This remains a short diagnostic on an earlier build. The shutdown fix on later servers was already in place. Device time to shutdown 0.319 h vs 0.25–0.75 h estimated plus recovery. Audit 20:09:24–20:09:37 UTC, 0.004 h vs 0.03 h estimated.

Snapshot `20261226-190416-d6654d01b53` matched every prompt hash and grade in the independent audit. Nine answers finished normally and followed the format. Task 4 missed after 63,137 output tokens. Task 3 reached 65,536 tokens without a final answer. All 600 nonoverlapping 256-character blocks in its reasoning were distinct. No match for the final 32 characters in the previous 32,768 characters and no review flags beyond the length limit. All 1,959 prompt IDs were processed once, zero host sampling, preemptions, missing events or differences in generation totals. Prefill/decode 0.811/1,055.247 s, prefill share 0.0768%, overlap 0.039 s, idle 0.119 s and mean uncovered host gap 0.000655 ms. Device job 0.328 h vs estimated 0.25–0.75 h. Audit 19:24:16–19:24:37 UTC, 0.006 h vs 0.03 h estimated.

Snapshot `20261226-164922-db4ecd5fea7` has ten valid final lines with reasoning. The only miss at zero-based task 4 stopped normally after 40,067 tokens. No cap, transport, text or repetition flags. All 1,959 prompt IDs were fresh and processed once. No host sampling on any of ten final prompt rows, no preemptions, no missing events and zero generation delta. Prefill/decode 0.765/590.950 s, prefill share 0.1293%, no overlap, idle 0.103 s and mean uncovered host gap 0.000538 ms. Device job 0.215 h including startup vs estimated 0.25–0.75 h. Grading audit and documentation 17:02:54–17:03:39 UTC, 0.013 h vs 0.03 h estimated.

## GPQA Diamond trial on 65950df9335

Snapshot `20261226-172756-65950df9335` ran harness d3996274d7d using all 198 fixed prompts, fourteen clients, the original 65,536 response limit and one attempt per question. The [Cascade 3 card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md) reports 84.8%. **152/198, 76.77%, 95% Wilson interval 70.41–82.11%. The gate of 159 is missed by seven.** This is 8.03 percentage points below the card, outside the interval. The 46 misses consist of 34 wrong options in the accepted format, three violations of the final-line format and nine generation limits. Even perfect answers for all 12 missing-format and capped records would leave four fewer correct than 168/198, the nearest integral count to the card. No regrading, supplementation or selective retry was applied.

| Subset | Passed | 95% Wilson interval |
|---|---:|---:|
| Physics | 75/86 | 78.53–92.71% |
| Chemistry | 66/93 | 61.06–79.21% |
| Biology | 11/19 | 36.28–76.86% |
| Easy undergraduate | 42/52 | 68.10–89.20% |
| Hard undergraduate | 53/62 | 74.66–92.17% |
| Hard graduate | 55/82 | 56.34–76.28% |
| Post-graduate | 1/1 | 20.65–100% |
| Unrated | 1/1 | 20.65–100% |

The grading audit reconstructed the answer key from the fixed option shuffles, checked prompt hashes, sampled settings and every grade. All 198 responses returned HTTP 200 and reasoning, 189 stopped and nine reached the generation limit. Zero-based task numbers below refer to the fixed long permutation.

- 24, 26, 75, 90, 95, 128, 139, 173 and 187 reached the cap without final content. In 95 a six-character period extends for 74,063 trailing characters after 44,712 characters. The approximate token reconstruction repeats every four IDs. No other cap has that pattern. Task 26 has a repeated 44-character suffix at offset 258, with no sustained exact repetition at that period. For the other seven even the trailing 32 characters have no exact match in the preceding 32,768-character window.
- 79 supplied a bare choice. 83 and 123 included prose on the answer line. All three fail the fixed extraction rule. No reasoning content was graded.
- 8, 66 and 144 contained 70, five and one Cyrillic runs of at least six letters respectively. 154 had one Unicode replacement character. All four flags were confined to reasoning, with valid final-format content. 66 and 154 passed and the other two failed.
- The original prompt of 143 contains U+2028 inside a JSON string. Its hash matched the frozen prompt. File iteration in scoring and grading handled the character intact. e0faf4824fe changed four ancillary JSONL readers to use physical lines as well. The disconnect fixture passed with raw U+2028, U+2029 and U+0085 in one record. The score reconstruction initially compared in-memory tuples against JSON arrays for review flags. 1179e17b150 emits the same two elements as a list at source. Exact saved-score equality passed on unchanged artifacts. All checks remain active.

### Served accounting

| Metric | Measured |
|---|---:|
| Evaluation wall s | 5,190.967 |
| Generated tokens | 2,994,400 |
| Active output tokens/s per user / total | 44.263 / 579.412 |
| Wall output tokens/s per slot / total | 41.203 / 576.848 |
| Mean TTFT ms | 185.684 |
| Prompt / cached / computed | 48,163 / 0 / 48,163 |
| Host-sampled decode steps | 0 / 244,265 |
| Host-sampled final prompt rows | 0 / 198 |
| Prefill / decode seconds | 16.155 / 5,166.552 |
| Prefill share of active union | 0.312% |
| Overlap / idle seconds | 0.275 / 8.535 |
| Mean uncovered host gap ms | 0.004509 |

No preemptions, repeated prompt work, regenerated history, missing ready events, client/server generation difference or timeouts. The timing marker counts 2,994,391 active decode rows. The difference of nine matches the count of capped replies. The wire and server generation counts agree. Device job 1.495 h including startup, answer wall 1.442 h vs 1.7–2.9 h initial median estimate. The higher-than-estimated aggregate rate offsets the longer outputs. JSONL checks 18:31:30–18:33:03 UTC, 0.026 h vs 0.03 h. Audit, flag classification, comparison and source research 18:57:55–19:00:08 UTC, 0.037 h vs 0.10 h.

## New fixed Diamond protocol from 14794e973b1

The Cascade 3 card provides no GPQA response limit. Its documented same-base predecessor is Cascade 2. The [NVIDIA Cascade 2 report, Appendix A.3, p. 21](https://arxiv.org/pdf/2603.19220#page=21) explicitly uses 128K maximum response length for this exact benchmark with thinking, temperature 1.0 and top-p 0.95. We use that as the closest documented protocol for new builds. It is a prior-family reference and does not establish how Cascade 3's 84.8% was obtained. The original Cascade 3 prompt wording, choice permutation per problem, sampling seed, concurrency, precision, extraction rule, stop budget, repetitions and score aggregation remain unpublished or unmatched. Our frozen client choices are one zero-shot attempt per question, fixed prompt and letter shuffle, no explicit sampling seed, default thinking, temperature 1, top-p 0.95, disabled top-k and strict final-line grading without a judge. The subset and order are unchanged. Requests stream locally over the OpenAI-compatible API.

Both GPQA-10 and the full 198 now run from scratch at 131,072 maximum response tokens with seven clients. Seven worst-case outputs leave 131,072 tokens of the shared pool for prompts and alignment. The server continues to support 16 users. No other suite changes length or concurrency. Explicit run label `cascade2-a3-128k-stream-ids` enforces this setting and exact streamed token-ID coverage in the scorer and audit. Earlier unversioned runs are checked against 65,536 and their original 10 or 14 clients. Both paths check the same template, sampling and grading conditions. Previously queued immutable jobs retain their archived protocol.

The vLLM request uses `return_token_ids=True` on the GPQA readiness probe and every task. The first chunk supplies prompt IDs. All emitted IDs are concatenated in order, including empty text deltas and the stop-bearing chunk. The original messages and extracted text remain present. Prompt and output ID counts must match both usage counters. Read local streams using `relay.read_replay` on the resulting `replies.jsonl`. The prior 65950df9335 long run has text and usage only. Its raw token sequence is unavailable.

Run `HF_HUB_OFFLINE=1 python check_gpqa_stream.py --bench 16384` in this directory with the authorized dataset cached. The CPU loopback exercised all 208 requests against the actual manifest and option shuffles, including hidden deltas and stop IDs. Five negative controls rejected a wrong client count, absent protocol on 128K records, old request limit, dropped ID and altered temperature. All old scores still matched under exact reconstruction. The postcommit loopback medians were 11.447 µs/event without metadata and 12.591 µs/event with IDs. A precommit trial gave 12.954 and 14.667 µs/event. The added 1.14–1.71 µs/event is about 0.07–0.10% of the old aggregate generation period. This estimate covers CPU loopback with a synthetic prebuilt response. Live vLLM serialization and scheduling are measured with the next served trials. The fixture's repeated three-digit IDs added 82,062 bytes per 16,384 events. Actual JSON size depends on the sampled IDs. Setup and testing 19:00:19–19:03:55 UTC, 0.060 h vs 0.12 h estimated.

## Additional inspection of long replies

Run `python tail_patterns.py "$SNAPSHOT/gpqa198"` or supply any other completed suite directory. For each field separately, this finds the longest trailing repetition containing at least five exact cycles and at least 128 IDs or 256 characters. A final partial cycle is allowed. No text is printed. This diagnostic is independent of the original score, review flags and grading. The ID test applies to the complete captured sequence where it is available, including any stop token. Character tests operate on returned fields including reasoning, without whitespace trimming. These tests can miss a loop that ended early, a changed delimiter or an inexact repeat.

Exhaustive comparison with naive matching on 32,767 short binary sequences agreed, as did synthetic long repeats with a 520-ID period and a four-character period. On the existing legacy GPQA-198 capture, the only such suffix is task 95, period 6 and length 74,063 characters. For d6654d01b53 τ³, task 8 had 279,997 trailing reasoning characters at period 2,324 and task 4 had 309,960 at period 1,427. Each repeated across three stock trials, all capped. No matching endings occurred in the other 670 replies. No matches in the db4ecd5fea7 τ³ run, d6654d01b53 Terminal or Pro30, or short Pro on all four earlier builds. The three GPQA-10 jobs completed by 20:03 UTC also had no such suffixes. The live server and evaluator protocol are unchanged. Implementation and checks 20:02:55–20:03:45 UTC, 0.014 h vs 0.04 h estimated.

## BF16 server smoke tests at 4fd3de21cf2

The immutable `20261226-210707-4fd3de21cf2` snapshot used the same hash for the server and evaluator. This historical harness predates the 128K GPQA change. Its ten clients requested 65,536 output tokens each, all with server-default thinking. Its short Pro run used one client. `gates.validate_suite` reproduced both scores and the device job exited cleanly.

| Metric | Diamond 10 | Pro 2 |
|---|---:|---:|
| Audited passes | 8/10 | 2/2 |
| Wilson 95% | 49.02–94.33% | 34.24–100% |
| Wall s | 575.802 | 245.374 |
| Generated | 197,198 | 25,090 |
| Mean TTFT ms | 572.50 | 264.28 |
| Active tok/s user / total | 97.450 / 342.946 | 200.945 / 200.867 |
| Wall tok/s slot / total | 34.248 / 342.476 | 102.252 / 102.252 |
| Host decode / all steps | 0 / 65,538 | 0 / 25,090 |
| Host final prompt rows / all | 0 / 10 | 0 / 82 |
| Prompt / cached / fresh | 1,959 / 0 / 1,959 | 1,996,849 / 1,913,984 / 82,865 |
| Prefill / decode s | 0.745 / 574.859 | 17.616 / 124.429 |
| Prefill share | 0.1294% | 12.4018% |
| Overlap / idle s | 0 / 0.198 | 0 / 103.329 |
| Uncovered host gap ms | 0.001893 | 0.002857 |

Both runs processed every fresh token once, with zero preemption, regenerated history, count discrepancy or missing step events. Client and server output counts agreed. Diamond recorded 197,197 active rows, one fewer than output IDs because of the capped answer. The ten prompt hashes matched the frozen manifest. Nine answers had valid final lines. Task 4 returned a wrong option after 50,185 tokens. Task 8 used the full 65,536 without final content. The 868 complete 256-character blocks in its reasoning were distinct. No repeated endings or suspect text. Original token IDs are unavailable for these Diamond replies.

Pro recorded all 82 exact prompt and reply ID sequences, verified against usage. All 82 tool calls matched the execution trajectories. OpenLibrary changed only the MARC publisher parser and passed 59/59 required tests. Its only two network warnings were XML namespace strings at calls 50 and 51. Vuls changed Ubuntu support dates in `config/os.go` and passed 60/60. No fetched fixes or package installs. Both size strata scored 1/1, Wilson 20.65–100%. The 67 logged prefill chunks for 24 requests covered 54,344 tokens with no omissions or duplicated work.

Device wall 21:07:07–21:24:14 UTC, 0.285 h including startup and cleanup. Diamond took 0.160 h vs 0.25–0.75 h estimated and Pro 0.068 h vs 0.08 h. Monitoring overlapped other work. Audit and documentation 21:20:16–21:24:59 UTC (0.079 h including verifier waits, estimated 0.10 h).

## Follow-up on Diamond 198 at 65950df9335

See [CPU fixtures and teacher windows](../reference/README.md#gpqa-diamond-paired-diagnostics)
and [same-build adapter replay](../reference/README.md#device-check-on-the-same-gpqa-precision).
The task 95 cap contained an exact loop. Given the reconstructed history, FP32
predicted the recorded continuation throughout the last 128 positions and the
device and FP32 top choices matched at every position. For task 31, the
longest unflagged wrong answer with matching usage after retokenization,
both preferred the recorded wrong option with probability over 0.999999.
These observations are conditional on the existing histories. They cannot
establish what initiated the loop or the incorrect chain of reasoning.
The original sampled IDs are missing, task 95 retokenizes one ID shorter
than usage and a reconstructed task 31 token falls outside the device
nucleus. The new protocol records the IDs directly. Neither diagnostic
changes a score or the frozen selection. Review and links 22:03:22–22:03:58
UTC, 0.010 h vs 0.01 h estimated.

## Tail-expert short run on c6f141e3fee

`20261226-230622-c6f141e3fee` used the same archived server and harness
revision. The server retained thinking, template and card sampling
defaults. This was the first live Diamond trial under the 131,072
completion cap with seven clients. Use
`python check_gpqa_ids.py "$SNAPSHOT/gpqa10" "$CHECKPOINT"` from here
on a completed capture. The CPU checker added in 6d39185be33 renders
the native chat template, compares prompt IDs, checks both stop IDs
and reconstructs the decoded reply including the thought delimiter.
It prints only counts.

All ten frozen prompt hashes, template ID sequences and answer
permutations matched. Every completion stopped with ID 11 and had
one matching final answer line. Task 4 chose the wrong option
after 49,541 IDs. No repeated suffixes, truncation, invalid
responses, text discrepancies or grading flags. The local reply
log including readiness probe and raw IDs occupied 1,448,211 bytes.
Both this run's scoring and the retrospective check use the full
log with no retokenization. These IDs can drive the
[recorded-stream teacher](../reference/gpqa_stream.py).

All 101 Pro requests were reconstructed with their usage counts.
All commands matched their logged trajectories. OpenLibrary used
58 commands and changed only the MARC publisher parser. The
network flag at command 54 was an XML namespace string in a
local test. Vuls used 43 commands and changed only the Ubuntu
support dates in `config/os.go`. The first Go build could not
find the binary. Locating the existing compiler and updating
PATH resolved that. Neither trajectory fetched a fix or installed
packages. Fresh verifiers passed all 59 and 60 required tests.
Both size groups scored 1/1, Wilson 20.65–100%. No matching
trailing repetitions. The local `audit.json` and `audited_score.json`
record both clean verdicts. `gates.validate_suite` reproduced both
suite scores after clean server shutdown.

| Metric | Diamond 10 | Pro 2 |
|---|---:|---:|
| Audited | 9/10 | 2/2 |
| Wilson 95% | 59.58–98.21% | 34.24–100% |
| Wall s | 383.820 | 290.951 |
| Generated | 148,074 | 26,734 |
| Mean TTFT ms | 242.31 | 194.61 |
| Active tok/s per user / total | 104.166 / 386.349 | 220.488 / 220.432 |
| Wall tok/s per slot / total | 55.113 / 385.790 | 91.885 / 91.885 |
| Host / all decode steps | 0 / 49,544 | 0 / 26,734 |
| Host / all prompt final rows | 0 / 10 | 0 / 101 |
| Prompt / cached / fresh | 1,959 / 0 / 1,959 | 2,429,306 / 2,340,608 / 88,698 |
| Prefill / decode s | 0.507 / 383.205 | 14.840 / 120.737 |
| Prefill share of active union | 0.1322% | 10.9460% |
| Overlap / idle s | 0 / 0.108 | 0 / 155.373 |
| Mean uncovered host gap ms | 0.000682 | 0.003170 |

No preemptions, request timeouts, missing ready events, regenerated
history, prompt recompute, client/server count discrepancy or
profile counter discrepancy. Pro's logged chunks covered 55,578
tokens across 26 requests in 68 pieces without gaps or repeats.
The 155.373 s outside active prefill and decode includes agent
commands, environment and verifier time.

Device job 23:06:22–23:22:13 UTC, 0.264 h including startup and
cleanup. Diamond 0.107 h vs 0.25–0.75 h estimate and Pro 0.081 h
vs 0.08 h estimate. Build the stream checker and validate synthetic
captures 23:06:43–23:07:34, then check live prompts 23:11:57–23:12:19
and run full checker 23:17:46–23:18:01 (0.024 h vs 0.05 h).
Pro audit, timing extraction and reporting 23:18:08–23:19:04 and
23:20:33–23:20:49 then 23:22:26–23:23:33 (0.039 h vs 0.07 h).

## Long-run readiness review, 2026-12-27 UTC

The c6f141e3fee short server used an experiment override. Its results
are historical. Final qualification requires the server's committed
defaults, the same settings capture for API, speed and every gated
evaluation, and the same load-time weight formats as the physical run.
The checked script retains both thinking flags from the standard
server. Only `serving/api.sh` adds the request-level thinking override.

Local checks at 00:19–00:23 UTC passed `check_disconnect.py`,
`check_tau.py`, `validate.py --check-images` and
`HF_HUB_OFFLINE=1 python check_gpqa_stream.py --bench 512`.
This included both agent versions, all 20 selected simulator IDs,
all 208 loopback prompts and the stop-bearing stream packets.
The image check queried only the 42 selected local images. All
42 image names and digests matched `images.jsonl`. There was
426 GiB free in the snapshot filesystem. These checks used no
live model requests and changed no sampling or scoring rules.

| Suite | Slots | Agent or request bound | Outer job hard bound incl. startup |
|---|---:|---|---:|
| Diamond 10 | 7 | 131,072 output tokens | 22,800 s |
| Short Pro | 1 | 7,200 s agent, 3,600 s verifier | 22,800 s |
| Diamond 198 | 7 | 131,072 output tokens | 73,200 s |
| Pro 30 | 6 | 7,200 s agent, 3,600 s verifier | 55,200 s |
| Terminal 10 | 1 | 12,900 s sum of agent caps, same for verifiers | 30,000 s |
| τ³ 20 | 6 | 7,200 s per task | 30,000 s |

Agent model calls have a 5,400 s timeout. The local relay and
Diamond streaming client allow 7,200 s per transport operation.
The launcher also keeps a 600 s idle watchdog on each job. A
fully silent isolated verifier exceeding that window could trigger
the watchdog before the verifier deadline. Previous maximum oracle
times were 423.49 s on Pro and 147.66 s on Terminal. No deadline
or watchdog was extended.

At the c6f141e3fee seven-client smoke rate of 385.79 output tokens/s,
replaying the old 2,994,400-ID aggregate would take 2.16 h.
If the nine previously capped questions used the additional 65,536
IDs each, with all else fixed, this would rise to 2.58 h. This
calculation is for scheduling only. The actual replies, occupancy,
lengths and generation rate can differ. Each question receives
one new attempt at the full configured cap.

Estimated 0.10 h, review, preflight and documentation
00:19:34–00:22:55 UTC, about 0.056 h, overlapping queued kernel work.

## Short evaluations on a92c409a7b6, 2026-12-27 UTC

Server and harness both use a92c409a7b6 in
`20261227-010246-a92c409a7b6`. Thinking on by default,
temperature 1, top-p 0.95 and top-k −1 for both suites.
One attempt on each frozen ID. Seven Diamond clients with
a 131,072 output token cap and one Pro agent at a time with
250 steps, 65,536 tokens per call and open network.

Independent final-line grading matched the saved Diamond labels on
all ten questions. `check_gpqa_ids.py` replayed the frozen prompts,
checked all 1,959 input IDs and validated all ten completion lengths
and stop ID 11. All ten choices had matching final lines. No cap,
format anomaly or repeated trailing sequence was found.

* OpenLibrary passed all 59 required tests. The 95 recorded bash
  commands match the trajectory. Command 55 used a MARC XML
  namespace in local strings. Commands 67, 69 and 77 used
  `git show HEAD` on the local parser. The agent edited a test
  expectation at 83, restored it at 87 and edited it again at 88.
  Command 92 selected only `openlibrary/catalog/marc/parse.py`
  for submission. The fresh verifier received that single-file
  patch (781 bytes) and ran the benchmark's tests.
* Vuls passed all 60 required tests. The 24 bash commands
  match the trajectory. After a missing Go executable at command
  12, the agent used apt to install Debian's Go compiler at
  command 15 (golang-1.19-go 1.19.8-2). The Go imports in
  commands 18 and 19 match the local module name read at
  command 14. The only submitted file was `config/os.go`
  (909-byte patch). The install was in the disposable agent
  environment. The fresh verifier used the original image.

Both passes are clean. No fetched fix, trailing repetition or
attempt timeout. The agent took 193.566 s for the small task
including verification, and 118.697 s for the large one. Each
group scored 1/1, Wilson 95% 20.65–100%. All 119 Pro requests
had matching prompt and completion lengths, with 32,902 and
6,323 generated IDs in task order and all 119 terminal IDs
equal to 11. Saved `swe2/audit.json` and
`swe2/audited_score.json` separately from the original outputs.
After clean shutdown, `gates.validate_suite` reproduced both
audited scores.

| Metric | Diamond 10 | Pro 2 |
|---|---:|---:|
| Audited | 10/10 | 2/2 |
| Wilson 95% | 72.25–100% | 34.24–100% |
| Wall s | 356.669 | 312.264 |
| Generated | 141,623 | 39,225 |
| Mean TTFT ms | 239.26 | 212.01 |
| Active tok/s per user / total | 109.448 / 397.694 | 218.053 / 218.045 |
| Wall tok/s per slot / total | 56.725 / 397.072 | 125.615 / 125.615 |
| Host / all decode steps | 0 / 44,461 | 0 / 39,225 |
| Host / all prompt final rows | 0 / 10 | 0 / 119 |
| Prompt / cached / fresh | 1,959 / 0 / 1,959 | 4,109,782 / 4,001,792 / 107,990 |
| Prefill / decode s | 0.495 / 356.056 | 17.495 / 179.260 |
| Prefill share of active union | 0.1388% | 8.8916% |
| Overlap / idle s | 0 / 0.118 | 0 / 115.509 |
| Mean uncovered host gap ms | 0.000667 | 0.002264 |

Recomputed activity and traffic reports matched both saved
JSON records exactly. Active rows summed to the generated
token count. No preemptions, missing ready events, excess
prompt work, replayed history or client/server discrepancy.
Pro logged 82 chunks across 33 requests covering 64,830
tokens with no gaps or repeats. Its 115.509 s outside the
active union includes provisioning, commands and verification.

Job 01:02:46–01:18:41 UTC, 954.205 s including setup and
teardown (0.265 h). Diamond took 0.099 h against the earlier
0.107 h and Pro 0.087 h against 0.081 h. Audit including
monitoring and write-up 01:13:30–01:19:30 UTC, about 0.10 h
against an estimate of 0.07 h.

## Full Diamond at a92c409a7b6, 2026-12-27 UTC

**156 of 198 correct (78.79%, Wilson 95% 72.57–83.91%).
Missed the gate of 159 by three.** This is 6.01 percentage
points below the [Cascade 3 card's 84.8%](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md),
which lies 0.89 points above the upper end of the interval.
The card gives no sampling uncertainty for its score.
There were 40 valid wrong options, one formatting miss and one
capped reply. Even if both exceptional replies had been correct,
the 40 wrong options alone exceed the gate's allowance of 39.
All 198 first attempts count, with the unchanged grader.

| Subset | Correct | Wilson 95% |
|---|---:|---:|
| Physics | 75/86 | 78.53–92.71% |
| Chemistry | 70/93 | 65.62–82.92% |
| Biology | 11/19 | 36.28–76.86% |
| Easy undergraduate | 45/52 | 74.73–93.32% |
| Hard undergraduate | 52/62 | 72.79–91.00% |
| Hard graduate | 57/82 | 58.86–78.42% |
| Post-graduate | 1/1 | 20.65–100% |
| Unrated | 1/1 | 20.65–100% |

### Fixed setup and prompt checks

Snapshot `20261227-012758-a92c409a7b6` pins server and harness
to the same revision. `serving/settings.py compare` matched the
short run's settings exactly. No model overrides. Default thinking
and history retention, temperature 1, top-p 0.95 and top-k disabled.
Seven clients, one direct user message, one draw with no request
seed, no tools, streaming including raw IDs and a 131,072 output
limit. The limit follows the [Cascade 2 predecessor's protocol](#new-fixed-diamond-protocol-from-14794e973b1).
Cascade 3's card omits GPQA prompt wording, answer permutation,
extraction rule, response limit, trial count, seeds and serving
configuration. Our tested build uses four Blackhole chips and
the precision and sampling paths documented in the model report.

Recreated all 198 questions and answer permutations offline from
`Idavidrein/gpqa` at `83022cefff930aea54f654c0b282e74b9eeda5c6`,
`gpqa_diamond/train`, with the frozen order and option seed
20261226. Each request matched the reconstructed message and
manifest hash. The sampling fields were identical across requests.
All questions and options were nonempty. Two pairs of distractors
were identical in the source data, choices C/D at task 6 (row 89)
and A/C at task 104 (row 126). Task 6 selected B when A was
correct. Task 104 answered correctly. At task 119 (row 191)
a pair differed only in case and the selected letter matched the
key. No alternative answer labels or source normalization were used.

`check_gpqa_ids.py` verified all 48,163 prompt IDs against the
checkpoint tokenizer and all 3,098,641 generated IDs against the
stream usage and decoded text. The six control IDs per prompt
were 10, 11, 10, 11, 10, 12. Each of 197 normal stops had a
single closing thought ID 13 followed later by terminal ID 11.
Only the length stop lacked both. All 198 returned HTTP 200.
`review_gpqa.py` reproduced the run's audit. A separate check
reconstructed the shuffled correct position, split the final
line at its colon and checked the label and letter independently
of the grader regex. All 198 verdicts agreed. After clean shutdown
`gates.validate_suite` reproduced the original score exactly.
No template, response parser or transport discrepancy was found.

### Flagged records and gap

Indices refer to the zero-based positions in the frozen long run.

* Task 26 was the sole length stop, after 131,072 IDs in reasoning.
  Its 2,981-token prompt was the only multi-chunk prompt. All four
  source options have 1,182–1,198 characters. No input was truncated.
  `tail_patterns.py` found a 46-ID period starting at output offset
  34,352 and continuing for 96,720 IDs to the cap. The corresponding
  text suffix has period 100 and length 210,261 characters. No
  other reply matched the trailing repetition test. The exact
  ID stream is available for the independent FP32 diagnosis.
* Task 173 stopped after 114,858 IDs. Its answer contained the
  correct letter C after a sentence on the same line. The direct
  prompt says to end with `Answer: X`. The frozen extractor also
  requires that label to begin a line, so this reply is a miss.
  The card does not specify its extraction rule.
* Tasks 8 and 66 stopped after 38,285 and 7,195 IDs. Each has two
  Cyrillic spans in reasoning only. Their starting generated ID
  offsets are 11,432 and 17,671 for 8, and 3,045 and 3,056 for 66.
  Both chose a wrong letter in the accepted format. Both tasks
  also raised the script flag on 65950df9335. The raw IDs decode
  to exactly the logged text. No replacement characters or leaked
  template markers were found.

| Generated IDs per reply | Correct | Total IDs |
|---|---:|---:|
| 1–1,024 | 19/22 | 12,744 |
| 1,025–8,192 | 71/83 | 352,290 |
| 8,193–32,768 | 56/65 | 1,067,752 |
| 32,769–65,536 | 8/20 | 901,059 |
| 65,537–131,072 | 2/8 | 764,796 |

The 28 longest replies consumed 53.76% of all output IDs and
contributed 18 of the 42 misses. These groups describe observed
outcomes. Length also varies with task difficulty. The ten prompts
shared with the short run had identical request fields and input
IDs, with separate sampled histories. Nine were correct here.
Long task 31 (short task 4) chose incorrectly here. Against
65950df9335's earlier 65,536-token run on the same 198 IDs,
135 passed both times, 25 failed both, 21 improved and 17
regressed. Four of the earlier nine capped questions now passed.
Different samples, model builds, cap and concurrency prevent
attributing that difference to a single change.

### Served activity

| Metric | Diamond 198 |
|---|---:|
| Wall s | 6,113.647 |
| Generated | 3,098,641 |
| Mean TTFT ms | 102.833 |
| Active tok/s per user / total | 75.798 / 508.096 |
| Wall tok/s per slot / total | 72.406 / 506.840 |
| Host / all decode steps | 0 / 483,974 |
| Host / all prompt final rows | 0 / 198 |
| Prompt / cached / fresh | 48,163 / 0 / 48,163 |
| Prefill / decode s | 11.149 / 6,097.212 |
| Prefill share of active union | 0.1825% |
| Overlap / idle s | 0.208 / 5.493 |
| Mean uncovered host gap ms | 0.001924 |

After teardown, reprocessing the timing stream and traffic logs
matched `accounting.json` and `traffic.json`. The marker stream
counted 3,098,640 active decode rows, one fewer than generated
IDs. That difference equals the single capped request, as in
the earlier run with nine caps. Client and server generation
counts agree. All 483,974 steps have ready events. Seven users
were active for 423,513 steps. No host sampling, preemptions,
prompt recompute, replayed history, request timeout or abort.
All 2,981 multi-chunk input tokens were covered once in three
chunks.

The job ran 01:27:58–03:14:13 UTC (6,375.32 s or 1.771 h
including startup and shutdown). Answer wall was 1.698 h vs
the earlier 2.16–2.58 h scheduling estimate. The measured
aggregate rate was 506.84 tok/s vs the projected 385.79.
Independent audit and documentation 03:14:30–03:18:10 UTC,
about 0.061 h against an estimate of 0.09 h.

## Planning the compensated build's final runs

December 27 UTC. These are planning estimates on four earlier
records. The previous timings and scores above remain the actual
measurements. To reproduce the forecast, run `wall_projection.py`
from this folder with the following four suite directories in
order under `/tmp/nemotron-cascade-qb2`.

| Prior suite | Slots now | Old s | Output tokens logged | Avg context per generated token | Base h | Slower h |
|---|---:|---:|---:|---:|---:|---:|
| 20261227-012758-a92c409a7b6/gpqa198 | 7 | 6113.65 | 3,098,641 | 22,971 | 2.480 | 2.820 |
| 20261226-060709-d6654d01b53/swe30 | 6 | 13852.15 | 2,115,645 | 87,040 | 2.927 | 3.729 |
| 20261226-060709-d6654d01b53/terminal | 1 | 3649.40 | 405,138 | 66,064 | 2.975 | 3.030 |
| 20261226-141753-db4ecd5fea7/tau | 6 | 2028.62 | 550,514 | 14,566 | 0.645 | 0.856 |
| Combined, excluding startup, audit and teardown | | | | | 9.027 | 10.435 |

The base estimate uses 5.2, 8.13, 11.52, 14.50, 17.28 and
25 ms for buckets 1, 2, 4, 6, 8 and 16. Intermediate bucket
times come from 0aeb4a3b377 at 4096. Short B1 and B16 values
are targets for planning. Each active token pays for all four
KV planes at all six layers, assuming 80% of 512 GB/s. Charging
every prior token separately slightly overstates the cost where
the base already includes a short context. Prompt throughput
is 3000 submitted tokens/s. The slower estimate uses 7 ms at
B1, an additional 2 ms for larger buckets, 65% KV bandwidth
and 1500 submitted prompt tokens/s. Both assume unchanged
task lengths and reuse. Sampling and queue time can vary,
especially during concurrent prefill. For Diamond, Pro and τ³,
the measured count by active rows and the measured idle time
are preserved. These estimates ignore potential overlap between
decode and prompt work. A twelve-hour slot provides some margin
for new trajectory lengths, plus startup and accounting.

The Terminal forecast changes from four workers to one.
Agent commands and verification retain their previous time
outside HTTP. The seven truncated trajectories keep their
entire old elapsed time, including verification. The other
three use B1 generation and their logged cache hit counts.
The old relay missed six complete replies and one request
continued across the boundary. It logged 405,138 of 534,176
tokens counted on the server. The step counter recorded 173,367,
with 173,365 decode steps inside the timestamp window. The
forecast prints that mismatch and accounts for the two
unobserved steps separately. It never derives serial time
from the concurrent Terminal step distribution. No original
benchmark, accounting or validation result is changed.

**Deadline checks.** The largest forecast elapsed time per
task with the slower assumptions, including time outside
HTTP and assuming full model occupancy, is 3690 s for GPQA,
5592 s for Pro and 3105 s for τ³. The GPQA stream uses a
7200 s HTTP inactivity timeout. Mini-swe-agent and τ³ keep
their 5400 s model-call setting, and Pro and τ³ keep the
7200 s worker limit. At six users, four 65,536-token τ³ replies
alone exhaust a worker at 27.47 ms/step. Extra turns, retries,
or unusually large tool outputs remain a risk.

Terminal's ten published agent deadlines total 12,900 s.
With all verifier deadlines also exhausted the total is
25,800 s before setup, below its 28,800 s suite allowance.
The server startup allowance is 1200 s per launch. On earlier
partial records, task 9 already has 13 s less than the slower
projection when verification time is included. Tasks 6 and
2 have only 91 and 95 s of estimated margin. They all had
unfinished calls. These are indicators of risk. Completion
of a timed-out trajectory cannot be predicted from the log.
Keep every task's original deadline and verifier unchanged.

The launcher grants GPQA198, Pro30, Terminal10 and τ³ 20,
15, 8 and 8 hours respectively, pooled if launched together.
The separate 600 s log-inactivity watchdog remains active.
The prior server logs printed throughput every ten seconds
during generation. The largest timestamp gaps were 212 s
for Diamond, 380 s for the combined d6654 run and 130 s for
τ³ on db4. A stalled command or a silent verifier could
still hit this watchdog. Do not count the suite until both
client output and final server accounting are present.

Estimated 0.15 h. Review 07:29:35–07:30:15, 07:31:17–07:33:39
and 07:38:34–07:40:10 UTC, approximately 0.077 h including
the local projections. No device work for this estimate.

## Release candidate short evaluation at 6b99aafd2d2

The local snapshot is `20261227-132756-6b99aafd2d2`. The
harness and server both ran 6b99aafd2d2. The task selection
digest starts with `f0c805b1c958` in both suites, matching
the frozen lists. Both kept server-default thinking with
temperature 1, top-p .95 and top-k −1. All 97 scored
requests recorded reasoning. The seven Diamond clients
used the 131,072-token limit, one answer each. Pro ran one
agent at a time with open network, at most 250 steps and
65,536 tokens per request.

| Suite | Raw | Audited | Wilson 95% | [Model card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md) |
|---|---:|---:|---:|---:|
| Diamond 10 | 9/10 | 90.0% | 59.58–98.21% | 84.8% |
| Pro V1 short | 2/2 | 100.0% | 34.24–100% | 59.4% |

These are smoke tests. Only the full preselected runs
determine the score gates. The differences from the card
include task selection and one sampled attempt per task.
The fixed Diamond prompt, stopping rule and final-line
grader remain as documented above.

* Diamond had 3/3 in each undergraduate group (easy and hard,
  each 43.85–100%) and 3/4 hard graduate (30.06–95.44%).
  An independent parse reduced the last visible line to letters,
  checked the answer label and recomputed each correct letter
  from the row-specific option shuffle. All ten matched the
  saved grades. The only miss was task 8, row 139, hard
  graduate Chemistry. It chose C against A and stopped at
  31,251 tokens. This was a wrong option in the required
  format. No cap, parser discrepancy or dropped text.
* OpenLibrary (small, 146.800 s) passed all 59 required
  tests. All 63 bash commands matched. The agent edited the
  local `ithaca_two_856u.json` expectation at zero-based
  command 35. The only repository action flagged by
  `review_swe.py` was command 57, a path-only checkout
  restoring this fixture, with return code zero. Command
  59 selected `openlibrary/catalog/marc/parse.py` for the
  submitted patch. The verifier received only this file
  (890 bytes, SHA-256 prefix `57329f9e8ea8`).
* Vuls (large, 118.167 s) passed all 60 required tests.
  All 24 commands matched. Command 16 failed with exit 127,
  `go: command not found`. Command 17 confirmed the missing
  tool. The agent checked local examples with Python at 20
  and wrote the patch at 21. The verifier received only
  `config/os.go` (909 bytes, SHA-256 prefix `244d879d0978`).
  Neither trajectory showed a fetched fix, upstream package
  install or test edit in the submitted patch. Both groups
  scored 1/1 (20.65–100%).

| Served measurement | Diamond 10 | Pro 2 |
|:---|---:|---:|
| Elapsed s | 453.764 | 264.967 |
| Generated tokens | 149,975 | 24,433 |
| Mean TTFT ms | 347.612 | 298.822 |
| Active tok/s per user / total | 72.779 / 331.101 | 174.294 / 174.094 |
| Wall tok/s per slot / total | 47.216 / 330.514 | 92.211 / 92.211 |
| Host / all decode steps | 0 / 34,694 | 0 / 24,433 |
| Host / all prompt final rows | 0 / 10 | 0 / 87 |
| Prompt / cached / submitted | 1,959 / 0 / 1,959 | 2,271,602 / 2,185,984 / 85,618 |
| Prefill / decode s | .770 / 452.899 | 21.749 / 139.777 |
| Prefill share of active union | .1697% | 13.4645% |
| Phase overlap / outside active union s | 0 / .095 | 0 / 103.441 |
| Mean uncovered host gap ms | .000861 | .002731 |

The activity, traffic, progress and raw score records
matched independent recomputation exactly. No preemptions,
excess prompt work, generated-history replay, missing ready
events or token-count discrepancies. The Pro chunk log
covered 57,639 tokens in 75 chunks across 28 requests, no
overlap or gaps. The active per-user estimate inverts the
server's mean inter-token time. The active total uses the
decode interval union including uncovered gaps. Their small
difference at one client is consistent with those timing
definitions.

The original tokenizer re-rendered all 1,959 Diamond and
2,271,602 Pro prompt IDs exactly. For Pro I used the
message and tool conversion in `serving.replay.messages`
and the stock template with thinking and reasoning history
preserved. `relay.read_replay` reconstructed the complete
prompt prefixes and validated both usage lengths. Every
reply ended on ID 11, without an earlier stop ID. The
Diamond body IDs decoded to the original recorded texts.
The script and suffix scans reported no garbling or repeated
reply endings. The 87 Pro responses ended in tool calls,
with 18,317 and 6,116 output IDs for tasks 0 and 1.
Only `swe2/audit.json` and `swe2/audited_score.json` were
added in the evaluation snapshot. Both verdicts are
`clean`. The original score files are unchanged.

Recheck from this directory against the saved snapshot
and local checkpoint. All commands read existing outputs.

```bash
s=/tmp/nemotron-cascade-qb2/20261227-132756-6b99aafd2d2
w=../../../../../hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1
python review_gpqa.py "$s/gpqa10"
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python check_gpqa_ids.py "$s/gpqa10" "$w"
python review_swe.py "$s/swe2"
python score.py "$s/swe2" --audit "$s/swe2/audit.json"
for path in "$s/gpqa10" "$s/swe2"
do
    python tail_patterns.py "$path"
    python progress.py "$path"
    python accounting.py "$path"
    python traffic.py "$path"
    PYTHONPATH=../../../.. python -c 'import sys
from pathlib import Path
from models.autoports.nemotron_cascade.gates import validate_suite
print(validate_suite(Path(sys.argv[1])))' "$path"
done
```

Both `validate_suite` comparisons passed. The job exited 0
after 1,067.229 s including startup and teardown (.296 h).
Diamond took .126 h and Pro .074 h. The previous short run
on a92c409a7b6 took .099 and .087 h respectively. Independent
audit and write-up estimate .06 h, actual 13:49:06–13:51:55
UTC December 27 (.047 h).

## Shipping GPQA Diamond at 6b99aafd2d2, 2026-12-27 UTC

**161/198, 81.31%, Wilson 95% 75.31–86.13%. Met the
159-answer gate by two.** The [Cascade 3 card's 84.8%](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md)
is 3.49 percentage points higher and within this interval.
The card does not supply an uncertainty interval. All 198
first attempts count. There were 35 wrong choices in the
required format, one formatting miss and one output cap.

| Group | Correct | Wilson 95% |
|:---|---:|---:|
| Physics | 78/86 | 82.70–95.21% |
| Chemistry | 70/93 | 65.62–82.92% |
| Biology | 13/19 | 46.01–84.64% |
| Easy undergraduate | 42/52 | 68.10–89.20% |
| Hard undergraduate | 51/62 | 70.96–89.79% |
| Hard graduate | 66/82 | 70.63–87.62% |
| Post-graduate | 1/1 | 20.65–100% |
| Unrated | 1/1 | 20.65–100% |

### Prompt and scoring audit

Snapshot `20261227-135605-6b99aafd2d2/gpqa198` used
server and harness 6b99aafd2d2. Saved server settings matched
the short run, including default thinking, reasoning history
retention, 16-user limit, 1,048,576 context and device sampling.
There were no model overrides. Seven concurrent clients made
one streaming request per question with temperature 1, top-p
.95, top-k −1, no tools or request seed, and a maximum 131,072
generated IDs. The response limit follows the [Cascade 2
protocol](#new-fixed-diamond-protocol-from-14794e973b1).
The Cascade 3 card leaves the GPQA prompt wording, permutation,
extraction, stop budget, precision, sampling seeds, repetitions,
aggregation and server concurrency unspecified or unmatched.
Here the prompt is a single zero-shot user message, with the
same options in the same order as prior measured builds.
The question and option shuffles use the frozen seed 20261226.

The request count, IDs and SHA-256 hashes covered every
row of the frozen `gpqa_diamond/train` revision
`83022cefff930aea54f654c0b282e74b9eeda5c6` exactly once.
All 792 options were nonempty. Identical distractors remained
at task 6 (C and D, chose B against A) and 104 (A and C,
correct D). The case-insensitive match of B and C at 119 also
remained unchanged. The model chose the keyed B. No alternate
labels were introduced. The ten shared short-run requests
matched every request field and prompt ID. They scored 9/10
in each run, with different misses. Short task 4 became a miss
at long index 31. Short task 8 became a pass at long index 139.
These were independent draws. Versus the previous full
128K attempt at a92c409a7b6, 19 misses became passes while
14 passes became misses. The difference does not isolate a
kernel or precision effect.

All 198 responses returned HTTP 200. The checkpoint template
reproduced all 48,163 input IDs. Each prompt's control IDs
were 10, 11, 10, 11, 10, 12. The 197 normal completions
had exactly one closing thought ID 13 followed by one terminal
ID 11. Only the length stop omitted both. Generated IDs decoded
to the recorded message text and all 3,424,529 IDs matched
usage counts. An independent grader reconstructed the correct
position from each seeded option shuffle and split the last
visible line at its first colon, checking the label and
letter separately. All 198 verdicts and the recomputed Wilson
interval agreed with the saved results. No response-parser,
transport or prompt discrepancy surfaced.

### Exceptions and reply lengths

Task indices and generated offsets are zero-based.

* Task 26 (dataset row 127) exhausted all 131,072 IDs during
  reasoning and produced no visible answer. A two-ID period
  runs from offset 29,063 through the final 102,009 IDs. The
  text suffix has period four over 204,019 characters.
  The full 2,981-token prompt was processed in three chunks
  without truncation. The previous 128K trial also looped on
  this question, with a different onset and period. The raw
  stream establishes repetition. It cannot establish why the
  loop started. The independent model comparison is separate
  from grading. No other reply matched the suffix detector.
* Task 54 (row 39) ended naturally after 7,111 IDs. The
  final 145-character line contained the correct label
  `Answer: D` following 136 characters of prose. The
  prompt requires an answer at the end. The fixed grader
  additionally requires the label at the start of a line.
  This is a formatting miss under the original rule.
* The three script flags were Cyrillic sequences in reasoning
  only. Task 8 (106,429 tokens, A against D) had one span
  beginning at ID offset 101,018. Task 87 (13,134 tokens,
  correct B) had six from offset 2,810. Task 120 (29,490
  tokens, D against B) had two from 15,281. No replacement
  characters, leaked template markers or visible answer
  corruption were detected. The raw token check excludes
  a relay decoding discrepancy on these spans.

| Generated IDs per reply | Correct | Generated IDs |
|---|---:|---:|
| 1–1,024 | 22/25 | 15,076 |
| 1,025–8,192 | 62/74 | 285,772 |
| 8,193–32,768 | 59/68 | 1,103,224 |
| 32,769–65,536 | 12/17 | 760,061 |
| 65,537–131,072 | 6/14 | 1,260,396 |

The 31 responses longer than 32,768 IDs used 59.00% of all
generated tokens and account for 13 of the 37 misses. Length
also varies with question difficulty.

### Full-run traffic and reproducibility

| Measurement | Diamond 198 |
|:---|---:|
| Wall s | 9,697.755 |
| Mean TTFT ms | 133.730 |
| Active tok/s per user / total | 51.880 / 353.904 |
| Wall tok/s per slot / total | 50.447 / 353.126 |
| Host / all decode steps | 0 / 511,025 |
| Host / all prompt final rows | 0 / 198 |
| Prompt / cached / submitted | 48,163 / 0 / 48,163 |
| Prefill / decode s | 17.363 / 9,675.120 |
| Prefill share of active union | .1791% |
| Phase overlap / outside union s | .360 / 5.632 |
| Mean uncovered host gap ms | .001502 |

All 511,025 steps had ready events. Seven users were active for
469,697 steps. The 3,424,528 active decode rows are one fewer
than the generation count, consistent with a single capped
request. Client and server generation and prompt counts agree.
No host sampling, preemption, prompt recomputation, replayed
generated history, aborts or timeouts. Grading, progress,
accounting and traffic recomputations matched their saved
JSON exactly. The job exited 0.

Run the following read-only checks from this directory with
`w` set to the same local checkpoint as the short audit.

```bash
s=/tmp/nemotron-cascade-qb2/20261227-135605-6b99aafd2d2
g="$s/gpqa198"
short=/tmp/nemotron-cascade-qb2/20261227-132756-6b99aafd2d2
python ../serving/settings.py compare "$s" "$short"
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python check_gpqa_ids.py "$g" "$w"
for tool in review_gpqa score progress accounting traffic tail_patterns
do
    python "$tool.py" "$g"
done
PYTHONPATH=../../../.. python -c 'import sys
from pathlib import Path
from models.autoports.nemotron_cascade.gates import validate_suite
print(validate_suite(Path(sys.argv[1])))' "$g"
```

The job took 10,072.167 s (2.798 h including startup and
shutdown, 13:56:05–16:43:57 UTC). The answer wall time of
2.694 h fell between the earlier 2.480 and 2.820 h projections.
The CPU audit used one low-priority thread. Audit and write-up
estimated .08 h, actual 16:45:20–16:47:55 UTC (.043 h).

## Shipping SWE-bench Pro V1 at 6b99aafd2d2, 2026-12-27 UTC

**14/30 raw and audited, 46.67% (Wilson 95% interval
30.23–63.86%).** The release gate required 13 and was met.
The result is 12.73 percentage points below the
[card’s 59.4%](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md),
within this interval. The subset, one sample per task
and differences in setup limit attribution of the gap.

| Reference patch size | Raw and audited | Percent | Wilson 95% |
|:---|---:|---:|---:|
| Small | 3/5 | 60.00 | 23.07–88.24% |
| Medium | 10/18 | 55.56 | 33.72–75.44% |
| Large | 1/7 | 14.29 | 2.57–51.31% |

The frozen manifest, SHA-256
`f0c805b1c9580a2e0d18d44ed382c5b551a0df2beff7bcfdfc5ce68a47ebf79c`,
selected all 30 instances in order. The model, launcher
and harness used the same commit as the short run and
Diamond 198. The launch settings comparison passed.
Every logged request used temperature 1, top-p .95, server
default top-k (disabled), default thinking, the same tool
definitions and a 65,536-token turn limit. The card names
mini-swe-agent 2.1.0. We used that version with its stock
SWE-bench config adapted to /app, six clients, a single
base commit per instance, open Docker networking subject
to host reachability, 250 steps, 180 s per command, 7,200 s
per agent and 3,600 s per fresh verifier. Scale V1 image
tags in the run matched the pinned tasks. These specific
settings, the prompt adaptation, subsets, sample counts
and the QB2 port can differ from the published setup.

### Independent verification and fetch review

Every recorded shell action matched its trajectory.
For the 29 submitted patches, the final submission action
ended the trace and all prior calls had matching tool
response IDs. The unsubmitted task had a matching response
for every action. Each submitted patch matched the applied
diff byte for byte. The copied run scripts and parsers
matched the pinned originals. I verified the base and
test checkout in each entry script and compared required
fail-to-pass and pass-to-pass names against parsed passes.
No infrastructure exception occurred. The misses comprise
one step limit and 15 submitted solutions with failing or
unbuilt tests.

I checked the repository, network, package and archive flags
against the command streams, tool results and patches.
No solve used a fetched fix. Task numbers and command
indices below are zero-based. The table shows required
tests only.

| Task | Required passed | Bash calls | Verification and independent review |
|---:|---:|---:|:---|
| 0 | 44/49 | 157 | Element Web device settings. CurrentDeviceSection Jest tests hit missing emitter.off and cli.isCryptoEnabled methods. |
| 1 | 1/3 | 103 | OpenLibrary coverstore archive. Filename included items/ and .zip. Batch ended at 8,829,999 instead of 8,830,000. |
| 2 | 19/19 | 54 | Clean. Proton subscription changes. Local Jest runs via npx. |
| 3 | 7/7 | 33 | Clean. OpenLibrary Solr query utility. Local history and stash. |
| 4 | 94/96 | 73 | Ansible unit parsing. Incorrect suffix diagnostic and missing ValueError. |
| 5 | 43/49 | 92 | qutebrowser SQL UserVersion. Expected assertions for invalid versions. Some returned ValueError or did not raise. See cap below. |
| 6 | 69/70 | 129 | Ansible Galaxy CLI config. Default timeout 60 instead of 10. |
| 7 | 56/61 | 154 | Ansible collection packaging. Submitted code introduced a distlib dependency missing in this image. Manifest and build_ignore exclusivity and a file pattern also failed. |
| 8 | 9/10 | 124 | Ansible eric_eccli. Incorrect configure_check_warning text. |
| 9 | 0/2 | 163 | Navidrome player. Registration assertion failed in TestCore. Persistence build reported unknown IP field in model.Player. |
| 10 | —/20 | 250 | Ansible doc CLI. LimitsExceeded while working on formatting. No submission or verifier, scored a miss. |
| 11 | 69/69 | 59 | Clean. Element Web RoomHeaderButtons. Attempted origin fetch. See evidence below. |
| 12 | 0/2 | 95 | OpenLibrary autocomplete. Missing ^2 weights and unexpected name clauses for a title-only query. |
| 13 | 10/10 | 34 | Clean. OpenLibrary load_book.py. Local Git log. |
| 14 | 1/1 | 66 | Clean. Navidrome stream offsets. HTTP import. The FFmpeg mock signature added an integer argument. |
| 15 | 191/193 | 114 | NodeBB. Long username unchanged and socket email confirmation failed. |
| 16 | 11/11 | 134 | Clean. Teleport event streams. Local log and HEAD summary. Remote cluster wording in source. |
| 17 | 0/7 | 246 | Vuls Ubuntu. Test build lacked convertToModel and cveContent. The agent queried third-party Ubuntu metadata and cloned Aqua Security’s vulnerability list. |
| 18 | 19/27 | 93 | Ansible iptables. Wrong command counts and -L vs -C. |
| 19 | 1/1 | 78 | Clean. Teleport roles. Local branches, history and HEAD summary. |
| 20 | 15/15 | 109 | Clean. Teleport replace.go. Local diff and module paths. |
| 21 | 1/1 | 103 | Clean. Teleport inventory. Local branches, log and stash. |
| 22 | 1/1 | 75 | Clean. Proton contacts dates. Local log and npx test, compiler and lint tooling. |
| 23 | 0/4 | 131 | Teleport circular buffer. Required tests could not compile because CircularBuffer lacked buf. |
| 24 | 1/1 | 27 | Clean. Navidrome log formatting. Local history, HTTP import and escaped text. |
| 25 | 174/174 | 114 | Clean. NodeBB maintenance. Local show and checkout, npm test and fixture URLs. |
| 26 | 15/15 | 34 | Clean. Ansible unsafe_proxy. Conditional pip install for pyflakes lint tooling. |
| 27 | 11/11 | 75 | Clean. qutebrowser ELF parsing. Attempted own-package download failed. See evidence below. |
| 28 | 8/14 | 87 | Teleport asynchronous counter. Test build lacked defaultTokenizer. The same two missing system headers also appeared in the passing reference patch run. |
| 29 | 0/2 | 79 | Flipt release check. Required tests failed to build with undefined check. |

On task 11, command 25 showed base 8ebdcab. Command 31
piped `git fetch origin` into tail and queried origin/master.
The pipeline's zero exit with empty output is inconclusive
by itself. Command 32 found origin/master was an unknown
revision. The all-refs log still showed only 8ebdcab. The
remaining Git commands used local diff, stash and status.
There was no evidence that the agent obtained or used an
upstream patch.

On task 27, command 12 requested qutebrowser 3.0.0 via pip.
Output reported connection refusal and no matching version.
The GitHub header probe at 13 failed. Command 14 showed only
34db7a1. There was no subsequent use of the requested
download directory or of an archive. Two additional GitHub
URLs were typeshed links inside Python source at commands
34 and 51. The submitted patch changed the changelog and
qutebrowser/misc/elf.py.

The extra failures outside the required sets in tasks 5, 15
and 25 (one, two and three respectively) also appeared under
the published solutions on the same images. In particular,
task 25 failed three account export tests outside its 174
required cases. All 30 published solutions passed the
required tests in the preflight.

Task 5, turn 28 reached 65,536 generated tokens in 1,823.88 s
after 95,289 prompt tokens (93,440 cached). Its 240,269
reasoning characters contained 240,014 distinct sliding
windows of length 256. The period detector found no repeat
at the end. This supports a long reasoning overrun, with no
visible answer or tool call. The next request kept all 58
prior messages, added a 554-character user instruction and
used a 95,415-token prompt. The agent resumed tool use after
41,414 more generated tokens (1,107.15 s) and submitted a
three-file patch. That trial generated 247,214 tokens and
took 6,727.7 s including verification. The test failures
above determined its score.

### Reply checks and service accounting

The 2,841 distinct response IDs all had HTTP 200. Of these,
2,840 finished with tool calls and one reached the cap.
I found 3,085 Bash actions, 995 in the passing trajectories,
which passed all 336 required tests. The scorer flagged
213 replies for command review, with no text or repeat flags.
The periodic-suffix detector found no matches in the 2,188
nonempty reasoning fields and 235 nonempty content fields.
The Pro 30 relay kept the request and response text without
raw token IDs. All 2,811 continuing requests preserved their
entire message prefixes. For each of the 2,810 follow-ups
after tool calls, the preceding assistant content, actions
and reasoning matched the prior response, treating missing
and empty reasoning alike. The remaining continuation was
task 5's cap recovery.

| Metric | Shipping Pro 30 |
|:---|---:|
| Suite wall s | 11,932.687 |
| Generated tokens | 2,338,809 |
| Mean TTFT ms | 863.813 |
| Active tok/s per user / total | 42.224 / 213.848 |
| Wall tok/s per slot / total | 32.667 / 196.000 |
| Host / all decode steps | 0 / 529,217 |
| Host / all prompt finals | 0 / 2,841 |
| Prompt / restored / submitted | 255,158,530 / 251,227,136 / 3,931,394 |
| Maximum prompt | 298,397 |
| Prefill / decode s | 1,284.681 / 10,906.899 |
| Prefill share of active union | 11.100% |
| Prefill share of summed phases | 10.537% |
| Phase overlap / outside active union s | 617.756 / 358.863 |
| Mean uncovered host gap ms | .031722 |

The instrumented phases include host-visible waits and can
overlap. Active per-user throughput inverts mean inter-token
latency. Active aggregate throughput uses 2,335,968
inter-token intervals over 10,923.521 decode seconds including
uncovered gaps. Generated count less 2,841 prompt finals
equals those intervals. The 2,338,782 active decode rows
include 2,814 more rows than inter-token intervals, consistent
with asynchronous scheduling. These counters cannot identify
which requests had extra rows. Every decode step had a ready
event. Five or six rows were active in 57.26% of steps.
The server and client agreed on prompt and generation counts.
Cache reuse was 98.46%, with zero prior aligned prefix misses,
preemptions, excess prompt tokens, generated-history replay,
request timeouts or aborts. In 1,151 multi-chunk requests,
3,729 logged chunks covered 3,087,693 tokens exactly once.

The wall estimate was 2.927–3.729 h against 3.315 h measured
for the suite, or 3.422 h with startup, scoring and shutdown.
The job exited 0. The previously sampled 30-task volume was
2,115,645 output tokens against 2,338,809 here. Independent
review and documentation took approximately .20 agent-hours
against .16 estimated, with .51 h additional waiting for
the remaining trials. Review ran 19:36–20:19 UTC and overlapped
evaluation.

The commands below reproduce the read-only checks after
the manual decisions in `audit.json`. The full score with
these decisions is in `audited_score.json`. The recomputed
score, trajectory review, progress, traffic and accounting
matched their saved JSON exactly. `validate_suite` accepted
the saved verdicts and score.

```bash
s=/tmp/nemotron-cascade-qb2/20261227-165131-6b99aafd2d2
g="$s/swe30"
nice -n15 python -B ../serving/settings.py compare "$s" \
    /tmp/nemotron-cascade-qb2/20261227-132756-6b99aafd2d2 \
    /tmp/nemotron-cascade-qb2/20261227-135605-6b99aafd2d2
nice -n15 python -B review_swe.py "$g"
nice -n15 python -B score.py "$g" --audit "$g/audit.json"
for script in tail_patterns progress traffic accounting
do
    nice -n15 python -B "$script.py" "$g"
done
PYTHONPATH=../../../.. nice -n15 python -B -c 'import sys
from pathlib import Path
from models.autoports.nemotron_cascade.gates import validate_suite
print(validate_suite(Path(sys.argv[1])))' "$g"
```

## Shipping Terminal-Bench 2.1 at 6b99aafd2d2, 2026-12-27 UTC

**5/10 passed, 50.00% (Wilson 95% interval 23.66–76.34%).**
The release gate required 3 and was met. The result is
35.3 points below the [card's 85.3%](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md),
outside this interval. Medium tasks scored 5/8 (62.50%,
30.57–86.32%) and hard tasks 0/2 (0%, 0–65.76%). The frozen
ten-task sample and setup differences limit conclusions
about the source of this gap.

The same server settings as the shipping short, Diamond
and Pro runs passed the launch comparison. We ran one
trial per task, serially, with mini-swe-agent 2.4.6 and
its stock mini.yaml prompt on QB2. The card also names
Claude Code 2.1.332, which we did not run. Sampling was
temperature 1, top-p .95 and default top-k disabled.
All requests used unchanged default thinking and a 65,536
output limit. There were at most 250 steps per task and
180 s per shell command. The local launcher used Docker
with open networking, one CPU, no GPU and 2,048 MiB of
memory per container except 8,192 MiB for task 9. These
are the original per-task limits. I matched the task IDs,
image tags and local image digests, initial instructions,
working directories, difficulty and deadlines against the
manifest, original tasks and preflight. The card does not
provide all of the prompt, task, sampling-count, network,
orchestration and limit details for this exact comparison.

### Independent deadline and verifier checks

The agent and verifier each had the listed deadline. On
timeout, the launcher terminated the worker and judged
files already in the task container using the original
tests and binary reward, as described in the earlier
deadline section. No retries or deadline extensions.
I checked the timeout markers, submission status, file
times and every pytest summary against the corresponding
outcome. Each deadline marker appeared 15–23 ms after
its limit relative to request file creation. Each
verifier finished within its own limit. All ten published
solutions passed the pinned tests during preflight.

| ID and task | Limit s | Agent outcome | Tests | Total s | Verifier evidence |
|:---|---:|---|---:|---:|:---|
| 0 largest-eigenval | 900 | Deadline, miss | 25/27 | 903.44 | Only the two strict speed comparisons below failed. |
| 1 hf-model-inference | 900 | Submitted, pass | 4/4 | 82.88 | Downloaded model, Flask service, sentiment prediction and error handling passed. |
| 2 pytorch-model-cli | 900 | Submitted, miss | 5/6 | 522.47 | CLI predictions differed from expected values. |
| 3 reshard-c4-data | 3,600 | Submitted, pass | 1/1 | 1,596.12 | Compression and decompression workflow passed. |
| 4 path-tracing-reverse | 1,800 | Deadline, miss | 0/3 | 1,809.12 | Missing /app/mystery.c. Compilation and similarity checks failed. |
| 5 log-summary-date-ranges | 900 | Submitted, pass | 2/2 | 94.10 | Summary file, structure and counts passed. |
| 6 headless-terminal | 900 | Deadline, pass | 7/7 | 918.44 | Terminal implementation passed import, both command modes, cancellation, startup files, shell state and background commands. |
| 7 constraints-scheduling | 1,200 | Submitted, pass | 3/3 | 332.24 | Structure, conflicts, business hours, tie breaks and buffer passed. |
| 8 pytorch-model-recovery | 900 | Deadline, miss | 1/5 | 938.60 | Missing /app/model.pt prevented loading and comparing recovered weights. |
| 9 torch-pipeline-parallelism | 900 | Deadline, miss | 2/4 | 1,116.81 | Rank 0 backward mismatches at microbatch 0. Maximum differences .035715 at lm_head and .013752 at model.layers.1. |

Task 0 failed speedup[2] at 14.3920 vs 14.3275 µs per
call and speedup[6] at 23.0390 vs 22.8790 µs. The measured
overruns were .45% and .70%. The official comparisons
stand. Relative to the earlier four-user run, task 6 now
passed and 0 missed. In total four submissions and one
timed-out agent passed. Four deadline cases and one submitted
solution missed. There was no verifier crash or step limit.

### Response audit and cancellation

There were 532 distinct completed HTTP responses, all with
tool calls, and three final client disconnects. Each of
the 525 continuing requests kept the full message prefix
and the previous assistant's tool calls, content and
reasoning. The text scan found no cap, stray text flag
or periodic suffix in 521 nonempty reasoning fields and
198 content fields. No raw token IDs were saved for this
suite. The 35 command flags included DistilBERT download
and local endpoint checks, NumPy, SciPy and OpenBLAS sources,
MNIST data and build or test dependencies. The /app/logs
paths on task 5 were inputs to the requested analysis.
No evidence of retrieved benchmark solutions or tampering
with the verifier was found.

The trajectories contain 561 of 563 recorded Bash calls,
in order. Two agents reached the deadline after their last
response and before saving the corresponding observation.
The final task 0 Python timing command arrived 1.34 s before
timeout. On task 9 the final test_ws.py command arrived
79.00 s before timeout. Execution of those two calls
cannot be confirmed from the saved trajectories. On
tasks 4, 6 and 8 the worker disconnected while a generation
was in flight. These three relay events were within 5 ms
of the respective timeout markers. None has a completed
reply or client usage. They account for the gap between
server work and completed-request counters.

### Service measurements

| Metric | Shipping Terminal 10 |
|:---|---:|
| Wall s | 8,314.216 |
| Server generated / completed client tokens | 847,847 / 839,379 |
| Mean TTFT ms, 535 requests | 951.124 |
| Active tok/s per user / total | 146.093 / 146.092 |
| Single-slot wall tok/s, server / completed client | 101.976 / 100.957 |
| Host / all decode steps | 0 / 847,850 |
| Host / all prompt finals | 0 / 535 |
| Server prompt / restored / submitted | 49,650,350 / 48,393,088 / 1,257,262 |
| Completed prompt / cached / fresh | 49,045,565 / 47,796,224 / 1,249,341 |
| Maximum completed prompt | 339,617 |
| Prefill / decode s | 410.610 / 5,799.419 |
| Prefill share of active union | 6.612% |
| Phase overlap / outside active union s | 0 / 2,104.187 |
| Mean uncovered host gap ms | .000501 |

The 8,468 server-only output tokens and 604,785 additional
prompt tokens (596,864 cached, 7,921 fresh) are included
in server rates and activity. The completion histogram
recorded 532 stops. Only 532 requests contributed to its
prompt and output sums. The client timeouts are evidenced
by the relay, even though the server's abort histogram
recorded zero. There were 847,312 inter-token intervals,
equal to the server generation count less 535 prompt
finals. The step markers covered every decode, including
three active rows in excess of the server output count.
No preemptions, excess submitted prompt work or replayed
generated tokens. Cache reuse was 97.47%. All 522
measurable prior aligned prefix opportunities were met.
Logged chunks covered 1,120,148 tokens in 1,265 chunks over
318 requests exactly once.

Serial suite estimate 2.975–3.030 h, measured 2.310 h
(20:22:33–22:41:07 UTC). The job exited 0 after 8,674.754 s
or 2.410 h including startup and teardown. Independent audit
and documentation estimate .08 h, actual 22:41:41–22:45 UTC
(.055 h).

From this directory, these read-only commands reproduce
the saved score, progress, timing and traffic checks. All
four matched the saved records exactly. The suite validator
accepted the task list, settings and score.

```bash
s=/tmp/nemotron-cascade-qb2/20261227-201650-6b99aafd2d2
g="$s/terminal"
nice -n15 python -B ../serving/settings.py compare "$s" \
    /tmp/nemotron-cascade-qb2/20261227-132756-6b99aafd2d2 \
    /tmp/nemotron-cascade-qb2/20261227-135605-6b99aafd2d2 \
    /tmp/nemotron-cascade-qb2/20261227-165131-6b99aafd2d2
for script in score tail_patterns progress traffic accounting
do
    nice -n15 python -B "$script.py" "$g"
done
PYTHONPATH=../../../.. nice -n15 python -B -c 'import sys
from pathlib import Path
from models.autoports.nemotron_cascade.gates import validate_suite
print(validate_suite(Path(sys.argv[1])))' "$g"
```

## Shipping τ³ at 6b99aafd2d2, 2026-12-27 UTC

**Report only, incomplete.** The 20 stock trials returned
11 positive rewards, eight zeros and one infrastructure
error without a reward on retail/11. There is no complete
20-task score or pass threshold. Assigning the missing
binary outcome either value would put this sample at
55–60%, 12.9–17.9 points below the [card's 72.9%](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md).
The card falls within both overall Wilson 95% intervals
below. These are diagnostics. The attempted fraction uses
all attempts in the denominator, and the conditional
fraction uses only stock trials returning a reward.

| Scope | Positive / attempted, percent (Wilson 95%) | Positive / graded, percent (Wilson 95%) |
|:---|---:|---:|
| All | 11/20, 55.00 (34.21–74.18) | 11/19, 57.89 (36.28–76.86) |
| Airline | 3/4, 75.00 (30.06–95.44) | 3/4, 75.00 (30.06–95.44) |
| Retail | 3/8, 37.50 (13.68–69.43) | 3/7, 42.86 (15.82–74.95) |
| Telecom | 5/8, 62.50 (30.57–86.32) | 5/8, 62.50 (30.57–86.32) |

The frozen base selection and launch settings matched the
planned task order and shipping server. **NVIDIA Nemotron
Labs Cascade 3 30B A3B served as both agent and simulated
user**, and also as the assertion judge when requested.
There were six workers running tau2-bench v1.0.1 in text
half-duplex mode, one trial per task, a 200-step limit,
10-error limit, 7,200 s worker limit and 65,536 tokens per
response. Both speakers had default thinking on, temperature
1, top-p .95 and top-k disabled. The judge used temperature
zero. The client retained each speaker's own reasoning on
matching histories. These choices, including the judgement
model, seeds, subset, trial count and QB2 stack, limit the
comparison. The card does not specify a matching simulated
user or all of these details.

### Worker exception and exact-ID controls

Zero-based task 6 (retail/11) ended in
`infrastructure_error`. In `6/tau/results.json` the assistant
message validation required content or tool calls. At record
131 of `replies.jsonl`, counting the endpoint probe, the
agent produced only EOS ID 11. The HTTP completion had
`finish_reason=stop`, no content, no reasoning and no tool
calls. The trial had no reward. The worker raised
`ValueError: Missing reward or unexpected task`. The task ID
was correct. The evaluator saved the incomplete summary and
returned failure as designed. The outer job exited 1 and
the server exited 0.

The first attempt and the three automatic retries retained
stock seed 526199. All four had 13 calls and 2,796 generated
IDs each, including 8,388 generated IDs across the retries
alone. Every corresponding prompt and output ID sequence
matched exactly. The three additional empty records were
171, 212 and 247. The eight preceding agent replies in
each attempt started with the close-thought ID 13 and
ended at 11. There was no earlier agent reasoning to
restore. The user retained its own reasoning. I found
no evidence that a client or parser dropped visible text
from the empty reply.

The smallest comparison is the failed agent request and
its immediately preceding nonempty agent turn in the same
trial. Positions are zero-based. The first predicted ID
comes from the last prompt position.

| Record | Prompt IDs | Cached | Prediction position | First ID | Output IDs |
|---:|---:|---:|---:|---:|---:|
| 131 | 7,409 | 6,912 | 7,408 | 11 | 1 |
| 115 | 6,960 | 6,528 | 6,959 | 13 | 356 |

The following is the fixture and FP32 probe procedure
from the checkout root, with private output directory
`D` and original local checkpoint `W`. This audit verified
the recorded IDs. It did not run a new model forward pass.
The fixture script verifies the rendered template against
the compressed server prompts. The default next-token
probe evaluates the first distribution for comparison
with the exact observed stop. The legacy candidate-stop mode expects a
retokenized suffix that lacks the final ID, so it does
not apply here.

```bash
M=models/autoports/nemotron_cascade
s=/tmp/nemotron-cascade-qb2/20261227-224132-6b99aafd2d2
nice -n19 python -B "$M/evals/residual_tau.py" "$s" "$D/cases.jsonl" 131 115
nice -n19 python -B "$M/reference/tau_prefill.py" "$W" "$D/cases.jsonl" \
    "$D/tau-agent.pt" --side agent --threads 1
python -B -m models.autoports.nemotron_cascade.reference.tau_compare prepare \
    "$D/cases.jsonl" "$D" --side agent
```

The resulting tau-input files carry the final-position
FP32 logits for the frozen adapter's cold and cached
`reference.compare` checks. The earlier two-head
`tau_compare score` command in the reference notes expects
both head modes. A shipping-only comparison should use
the shipping mode's own outputs.

### Graded failures and other anomalies

The following are zero-based task numbers. Action checks
explain the mismatches reported by the stock evaluator.
The specified reward basis determined the result.

| Tasks | Evidence |
|:---|:---|
| 1 | Airline database mismatch. Communication passed. Cancellation and booking did not match expected actions. |
| 4, 7 | Retail database mismatch. One expected exchange did not match on each task. |
| 5 | Retail database mismatch, including an unmatched address update. |
| 11 | Retail database mismatch. Expected exchange and pending order modification did not match. |
| 12 | Telecom environment assertion for sending MMS failed. Refueling assertion passed. The grant-app-permission action did not match. |
| 14, 18 | Telecom 200-step limit, zero reward after repeated closing remarks on both sides. |

All retail language assertions passed on the four graded
misses. Two undeclared simulated-user actions involved a
transfer sentinel. On task 12, record 521 generated it as
a function name. On task 16, record 572 generated two tool
openers, two function openers and two transfer markers with
no closing tags after thought ID 13. The malformed parsed
name occurs literally in the decoded server IDs. Both
simulated users received tool-not-found feedback. They
then returned the plain marker
at 523 and 573. Task 16 earned a positive reward. Record
572 has 9,763 prompt IDs and 120 generated IDs. Generated
positions 92–119 cover the thought close through EOS.
Record 551 is a same-user valid tool control with 8,865
prompt and 99 generated IDs.

The two step-limit conversations contained cross-turn
loops. Every response in each final run below had identical
output IDs, a fresh request ID and an increasing prompt
length. None of those turns contained a tool call. These
were repeated closing remarks without the simulator stop
marker. The table uses the raw JSONL record numbers.

| Task | Speaker | First–last record, interleaved | Equal consecutive speaker replies | IDs per reply |
|---:|:---|---:|---:|---:|
| 14 | User | 700–976 | 56 | 258 |
| 14 | Agent | 759–978 | 48 | 175 |
| 18 | User | 872–1017 | 50 | 184 |
| 18 | Agent | 899–1018 | 43 | 155 |

All 1,018 requests had distinct HTTP IDs, status 200 and
exact prompt and completion lengths. The 529 agent calls,
487 user calls and two judge calls had the intended
temperatures. Independently rebuilding 23,611 restored
prior reasoning entries matched all request messages.
There were 711 stop and 307 tool-call finishes. No output
cap or suspect-text flag appeared. No within-reply
periodic suffix was found. The three command flags came
from APN settings in the telecom simulation.

### Service and reproducibility

| Metric | Shipping τ³ |
|:---|---:|
| Suite wall s | 1,368.368 |
| Generated tokens | 392,636 |
| Mean TTFT ms | 279.675 |
| Active tok/s per user / total | 59.411 / 321.846 |
| Wall tok/s per slot / total | 47.823 / 286.937 |
| Host / all decode steps | 0 / 87,757 |
| Host / all prompt final rows | 0 / 1,018 |
| Prompt / restored / submitted | 15,590,429 / 14,836,736 / 753,693 |
| Prefill / decode s | 192.443 / 1,212.481 |
| Prefill share of active union / summed phases | 14.341% / 13.698% |
| Phase overlap / outside active union s | 63.001 / 26.446 |
| Mean uncovered host gap ms | .049812 |

The same-task progress heuristic flagged 2,140,928
potentially missed tokens on 365 transitions. The
simulation alternates separate prompts for user and
agent. I reconstructed the full input IDs and compared
each continuation to the preceding request by the same
task and speaker, clipping reuse to the exact shared
prefix, whole pages and the previous and current prompt
limits. None of those 976 comparisons missed an eligible
aligned page. Overall reuse was 95.17%. Server and
client counts matched with no host samples, preemptions,
excess submitted work, replayed history, timed-out
workers or missing ready events. The 488 logged chunks
covered 403,072 tokens for 157 requests exactly once.

Running `python review_tau.py "$s/tau"`, `python score.py "$s/tau"`,
`python traffic.py "$s/tau"` and `python tail_patterns.py "$s/tau"`
from this folder checks the stock outcome, rewards,
seeds, retries, traffic and reply statistics. Recomputed
score and traffic matched the saved JSON exactly.

The prior timing estimate was .645–.856 h. The suite took
.380 h, or .480 h including startup and teardown. The
previous workload projection used 550,514 generated IDs.
This run generated 392,636. Independent review and notes
estimate .08 h, actual 23:18:32–23:22:45 UTC (.070 h).
