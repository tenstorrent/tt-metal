# Evals for Muse-Glimmer-1.5-30B

Text only, against the served OpenAI-compatible API. Task lists, seed, exclusions: `tasks.json` (seed 20261225,
drawn before any model run). Image tags and digests: `images.json`. Everything heavy (venvs, checkouts, datasets,
results) is in `<work>` = `bringup-muse-opus56/work/evals` (`EVALS_WORK` overrides it).

| eval | tasks | gate | card |
|---|---|---|---|
| DeepSWE v1.1 (`deepswe`) | 20 of 113 | at least 11 solved | 74.1 |
| Terminal-Bench 2.1 (`terminal-bench`) | 10 of 89 | at least 3 solved | none |
| GPQA Diamond (`gpqa`) | all 198 | report only | none |
| AA-Omniscience v1.1 (`omniscience`) | all 300 public questions | report only | -5.9, on the private set |
| `gpqa10` | 10 | short eval | |
| `swe-bench-pro-short` | 2 (easy, hard) | short eval | |

## Commands

```
evals/setup.sh                                                   # once; idempotent
evals/run_eval.py gpqa10              --port 8000 --concurrency 10 --label <build>
evals/run_eval.py swe-bench-pro-short --port 8000 --concurrency 2  --label <build>
evals/run_eval.py deepswe             --port 8000 --concurrency 6  --label ship
evals/run_eval.py terminal-bench      --port 8000 --concurrency 4  --label ship
evals/run_eval.py gpqa                --port 8000 --concurrency 16 --label ship
evals/run_eval.py omniscience         --port 8000 --concurrency 16 --label ship
```

- Results are in `<work>/results/<eval>/<label>/`: `flags.json` (every flag, the commit and vLLM version of each
  start), `tasks.json`, `replies.jsonl` (every request: task, response id, sampling as sent, whole response),
  `score.md`, `scan.md`, `audit.json`, and Harbor's trial folders in `job/`.
- After an interruption, run the same command again. Finished tasks are kept; tasks cut in the middle start over.
  Stop a run with SIGINT or SIGTERM to `run_eval.py` and wait: Harbor first finishes verifiers that are running.
  Changed flags, or a changed served context, are refused under an old label.
- If the server goes down, requests wait up to 30 min for it. The wait counts against the agent's time limit and is
  flagged in `scan.md`.
- `--rerun-errors` repeats trials that ended in a harness error, never timeouts or wrong answers.
- Server needs: `--reasoning-parser` and `--tool-call-parser` for this model, automatic tool choice on, and
  thinking on by default. The proxy reaches the server on 127.0.0.1 and listens on 127.0.0.1 and the docker bridge.

## Reading a result

1. `score.md`: score with 95% Wilson interval, per level, tokens and time per task.
2. `scan.md`: capped or empty replies, repetition, garbled or foreign text, stray special tokens, past turns sent
   without their reasoning, server errors, harness errors. A flag is a place to look, not a verdict.
3. `audit.json`: solved agentic tasks whose commands reach for upstream code. Read the commands, set `verdict` to
   `clean` or `fetched`, run `score.py <folder>` again. **The gate counts the audited score**, and an open verdict
   counts as not solved; `score.md` says NOT DECIDED while open verdicts could still meet it. DeepSWE and SWE-bench Pro agents have no network; this matters for Terminal-Bench.
4. Omniscience: read `disagreements.jsonl` (the grader against normalised match).

Harness errors count as not solved, and are listed.

## Common to all

Card settings, sent in every request: temperature 1.0, top_p 0.95, top_k 64, reasoning effort xhigh. The card and
Meta's methodology report publish no output cap, agent time or step limit, or network setting.

**Reasoning of earlier turns.** The model's chat template renders the reasoning of every past assistant turn, with
no condition, so the harness must send it back. mini-swe-agent does. Terminus 2 does not by default, so
`interleaved_thinking=true` is set. The report does not say what Meta's runs did. `scan.md` flags any request that
lacks it. mini-swe-agent drops a reply whose tool call it cannot parse, reasoning included (upstream behaviour).

**Harness.** Harbor 0.31.0 runs the three agentic evals; mini-swe-agent 2.4.6 and litellm 1.114.2 are pinned in the
task containers. mini-swe-agent 3.x compacts the context by default, so it is not the card's "v2".

**Fix to Harbor.** Tasks with a network policy (all of DeepSWE, both SWE-bench Pro tasks) reach the server through
Harbor's network sidecar, whose proxy (gost 3.3.3) gives up on an HTTP reply after 15 s and then sends everything the
connection has carried to the server again. The agent got answers to its own earlier, shorter history, without an error
anywhere. `run_eval.py` sets `readTimeout: 24h` in the sidecar's `gost.yaml`; the policy, allowlist and DNS filter are
unchanged. Shown with a mock server whose replies take 22 s: replays before, none after. `scan.py` flags "history went
back". The run `swe-bench-pro-short/b2` (2026-12-26 02:33Z) was made before the fix: 26 of its 130 requests are affected.

## Setups and differences

### DeepSWE v1.1
Source: github.com/datacurve-ai/deep-swe @ 0b9fabbb. mini-swe-agent with its default prompts, no step or cost limit,
the task's own limits (3 h for the agent, 2 CPUs, 8 GB), no network, verifier in a separate container.
Drawn by language (6 Go, 6 Python, 6 TypeScript, 1 Rust, 1 JavaScript); the benchmark publishes no difficulty.

Differences from the card's run:
- 20 tasks, one attempt each; the card averages four attempts on all 113.
- Harbor runs the tasks; the benchmark's own runner is Pier. Meta calls its setup "mini_swe_agent_v2" and gives no
  version; 2.4.6 is our choice of a 2.x version.
- 65,536 output tokens per call. Meta's cap is unknown.

Chance of 11 or more of 20 for a true solve rate of 74%: 98%; 65%: 88%; 60%: 76%; 55%: 59%.

Epoch AI rates v1.1 "Flawed": correct solutions rejected in at least 23 of the 113 tasks, mostly because the agent
edited existing tests. None of our 20 is among the tasks it names, but it says most of those errors could hit any
task. Read a failed task's verifier log before blaming the model; the gate still counts it as failed.

### Terminal-Bench 2.1
Source: github.com/harbor-framework/terminal-bench-2-1 @ 12b75656. No card score, so the setup is Artificial
Analysis' for 2.1: Terminus 2, at most 250 turns, 2 h per task or the task's own limit if longer, public network.
Drawn by difficulty (1 easy, 6 medium, 3 hard).

Differences from Artificial Analysis: 10 tasks once, not 89 three times; local Docker, not E2B; 65,536 output tokens
per call where they set no limit; `interleaved_thinking=true`. The official leaderboard uses the tasks' own, mostly
shorter, time limits, so this score does not compare with it.

### GPQA Diamond
Source: Idavidrein/gpqa @ 83022cef. Artificial Analysis' multiple-choice prompt, choices shuffled by seed, one
attempt, 120,000 output tokens (what fits in a 131,072 context). Levels are the mean of the two expert ratings.
`gpqa10` is the kit's list with the same prompt and cap.

### AA-Omniscience v1.1
Source: ArtificialAnalysis/AA-Omniscience-Public-v1.1 @ 1f9cbcec, all 300 public questions, with the published answer
and grader prompts. Index = 100 x (correct - incorrect) / total, with a bootstrap interval.

Differences from the card's -5.9 (Artificial Analysis, private set):
- **The grader is the served model itself**, thinking on, reasoning effort high. Artificial Analysis uses GPT-5.6
  Luna (medium). A model may be lenient on its own answers, and a fault in the port affects both sides.
- Public questions, not the full private set. Their paper reports r = 0.991 between the two and a mean difference of
  -0.2 points.
- Cross-check: normalised match of the gold answer, every disagreement listed.

### swe-bench-pro-short
Source: github.com/scaleapi/SWE-bench_Pro-os @ 66f92766 (V2). mini-swe-agent as above, no network, 50 min per task,
and the score is the agent's diff graded again on a clean image, as V2 prescribes. Easy = not in HARD-51 and a
reference patch of at most 30 changed lines in one file; hard = drawn from HARD-51.

## Environment check

The reference solution of every drawn task passes its verifier on this host (20, 10 and 2 tasks). Two drawn tasks
failed and were replaced by the next in the seeded order, before any model run:

| task | why | replaced by |
|---|---|---|
| Terminal-Bench `mcmc-sampling-stan` | installs from CRAN, where RcppParallel now needs cmake, absent in the image | `fix-code-vulnerability` |
| DeepSWE `eicrud-keyset-pagination-cursor` | MongoDB drops its connection in the verifier; 3 of 3 runs failed, 2 of them alone on the host | `arktype-json-schema-refs-dependencies` |

The harness was checked against `mock_server.py`, which stands in for the model: with the reference patches as its
answers, DeepSWE scores 20/20 and SWE-bench Pro 2/2 through the real agent, containers and scoring. Terminal-Bench,
GPQA and Omniscience ran complete with dummy answers. Interruption, resume and `--rerun-errors` were tried too.
No eval has run against the real server yet.

## Tokens and time

R = tokens/s per user at the concurrency C in use. Wall time is about (output tokens in total) / (C x R), plus
prefill of new prompt tokens, plus the tail of the longest task.

| eval | output per task | in total | wall at C, R = 10 / 20 / 30 |
|---|---|---|---|
| deepswe | ~100K | 2.0M | C 6: 9.3 / 4.6 / 3.1 h |
| terminal-bench | ~50K (assumed) | 0.5M | C 4: 3.5 / 1.7 / 1.2 h; at most ~6 h by the time limit |
| gpqa | ~20K | 4M | C 16: 6.9 / 3.5 / 2.3 h |
| omniscience | ~4K with grading (assumed) | 1.2M | C 16: 2.1 / 1.0 / 0.7 h |
| gpqa10 | ~20K | 0.2M | C 10: 0.6 / 0.3 / 0.2 h, or the longest answer if later |
| swe-bench-pro-short | up to 3,000 x R | | at most ~1 h |

- DeepSWE: from the public leaderboard's mini-swe-agent runs. Open models at max effort average 72K to 108K output
  tokens, with 88 to 148 calls and a peak context of 131K to 232K (medians). Prompt tokens are 7M to 21M per task
  summed over calls, nearly all repeats, so a prefix-cache miss is expensive.
- GPQA: from the kit's facts.md (median 9K to 16K, p90 40K to 50K). xhigh may take more.
- The assumed rows have no source. Replace them, and the rest, with the numbers in the first `score.md`.

**What to serve for the agentic evals**
- **Context: 262,144 or more per request for DeepSWE.** At 131,072 about half the trajectories or more would hit the
  limit and end unsolved, going by those peaks.
- **Speed: aim for 20 tokens/s per user or more.** The 3 h limit leaves about 108K tokens at 10 tokens/s, before
  prefill and test runs, which is close to an average task; at 20 it is about 216K. SWE-bench Pro's 50 min leaves
  only 60K tokens at 20 tokens/s, so its hard task may time out on speed alone.
- **Concurrency:** 6 DeepSWE tasks at 150K to 200K tokens each fill a 1M-token KV pool. Fewer users that each run
  faster beat more users near the time limit. The host (16 threads) also limits it: each task may use 2 CPUs and 8 GB.
- `--agent-timeout-multiplier` lengthens the limits. A run with it is not the benchmark's setup and must be reported
  so.
