# Eval harness for tencent/Hy4.1-flash

Everything talks to an OpenAI-compatible vLLM server (default `http://127.0.0.1:8000/v1`). Nothing here imports
ttnn or touches the devices. Code is here; dataset text, task directories, the venv and results are under
`/home/ttuser/bringup-hy41-opus56/work/evals/` and stay out of git.

## Run

```
V=/home/ttuser/bringup-hy41-opus56/work/evals/venv/bin/python
cd models/autoports/tencent_hy4_1_flash/evals
$V launch_eval.py gpqa10    --run-name NAME --server-config server_cmd.txt   # short check, 10 questions
$V launch_eval.py swe-short --run-name NAME     # 2 SWE-bench Pro tasks (serving check)
$V launch_eval.py gpqa      --run-name NAME     # all 198
$V launch_eval.py mmlu-pro  --run-name NAME     # 500
$V launch_eval.py swe       --run-name NAME     # 10 tasks, gate: at least 3
$V launch_eval.py tb        --run-name NAME     # 10 tasks, gate: at least 3
$V launch_eval.py summary   --run-name NAME     # score again from the files
$V scan.py NAME                                 # defects in replies, fetched-fix audit
```

The same `--run-name` resumes (only missing or infrastructure-failed items); a resume with other pinned settings is
refused. Options: `--upstream`, `--model` (default: first of `/v1/models`), `--concurrency`, `--max-tokens`,
`--context` (default 131072), `--timeout-multiplier` (default 3), `--step-limit` (250), `--limit` (smoke test),
`--server-config FILE` (the server's command line and settings; the harness cannot see them, so pass it).

`results/NAME/` holds `config.json` (every pinned setting), `invocations.jsonl` (git commit, arguments, server's
`/v1/models` and `/version`, wall time), `proxy.jsonl.gz` (every request and reply), `results.jsonl` (QA) or
`jobs/` (Harbor trials and trajectories) and `official/` (SWE-bench Pro regrade), `summary.json`, `scan.json`.

`proxy.py` sits between the harness and the server, on docker0 (172.17.0.1, reachable from task containers, not from
the LAN). It logs everything, sets temperature, top_p and the output cap on every request, and removes anything that
would turn thinking off (counted as `pin_violations`).

Each record also has the token ids as served (the proxy asks for `return_token_ids` and takes them out of what the
harness gets): `reply.token_ids` (generated, choice 0) and `prompt_ids` = `{"base": uid | null, "shared": n, "new": [...]}`,
meaning the prompt is the first `n` ids of record `base`'s prompt followed by its `reply.token_ids`, then `new`.
`proxy.prompt_ids(log)` returns `{uid: whole prompt ids}`.

## Setups

| | GPQA Diamond | MMLU-Pro | SWE-bench Pro V1 | Terminal-Bench 2.1 |
|---|---|---|---|---|
| tasks | GPQA-10; all 198 | 500, about 36 per category | 10 + 2 short | 10 |
| harness | `qa.py` | `qa.py` | Harbor 0.31.0, mini-swe-agent 3.1.0 (LiteLLM 1.100.0), graded by scaleapi's evaluator | Harbor 0.31.0, Terminus 2 |
| max output per request | 65536 | 65536 | 32768 | 32768 |
| concurrency (default) | 10; 16 | 16 | 4 containers | 4 containers |
| time limit | 6 h idle per request | same | 3 x 3000 s per task | 3 x the task's own (600 to 3600 s here) |

- Sampling: temperature 0.9, top_p 1.0 (model card). `reasoning_effort` is not sent, so the server's default `high`
  applies.
- Output caps: GPQA answers of reasoning models have a median of 9-16K tokens and a p90 of 40-50K (evals skill), so
  32768 would cut some; 65536 leaves room and still ends a repetition loop. Agent steps are a few hundred tokens,
  32768 per call is only a bound on a runaway.
- Time limits are 3x the benchmarks' own because the served speed is unknown (5 to 80 tokens/s per user). This is a
  deviation; report it with the scores.
- QA is zero-shot chat; the prompts are `GPQA_PROMPT` and `MMLU_PROMPT` in `qa.py`, choices of GPQA shuffled per
  question from the seed. A reply without an "Answer: X" line (or `\boxed{X}`) scores as wrong and is counted.
- Agents: network open in task containers (the tasks declare `allow_internet = true`). `scan.py` audits the
  commands; the audited score counts a pass that fetched from a forge or package index, or installed the task's own
  package, as a fail. Reads of git history (`git log --all`, reflog) are listed for a person to read, not counted.
- SWE-bench Pro verdict: the agent's `git diff` against the base commit is graded by
  `scaleapi/SWE-bench_Pro-os` `swe_bench_pro_eval.py --use_local_docker` in a fresh `jefzda/sweap-images`
  container. Harbor's in-container verdict is recorded too and disagreements are flagged.

## Task lists

`tasklists.py export` then `tasklists.py draw`; seed 20261225; ids only in `tasklists.json`. Random, not hand-picked.

- GPQA-10: the recommended list of the evals skill. GPQA: all rows of `gpqa_diamond`.
- MMLU-Pro: 500 `question_id`s of the test split, 36 or 35 per category, then shuffled.
- SWE-bench Pro V1 (`ScaleAI/SWE-bench_Pro`, config `v1`, 731 tasks): languages by largest remainder (go 4,
  python 4, js 2, ts 0), repositories inside a language by systematic sampling. V1 has no difficulty field. The two
  short tasks are one from the bottom and one from the top quartile of reference-patch size, disjoint from the 10.
  Upstream has since released V2 (642 validated tasks) and calls some V1 tasks flawed; the run asks for V1, so every
  chosen task's reference solution is run first.
- Terminal-Bench 2.1 (89 tasks): difficulty by largest remainder (easy 1, medium 6, hard 3), categories inside a
  difficulty by systematic sampling.
- Allowed filters only (no x86-64 image or does not run here; reference solution fails here): `drops.json`, with
  evidence. A dropped task is replaced by the next of the seeded order in the same stratum.

Reference check (no model): `$V launch_eval.py oracle-swe --run-name X` (Harbor's oracle agent and the official
evaluator on the reference patch) and `oracle-tb`.

Reference check on this host (2026-12-25/26, no model), nothing dropped:

| check | result |
|---|---|
| SWE-bench Pro, reference patch: Harbor oracle and official evaluator | 12/12 pass in both |
| SWE-bench Pro, empty patch: official evaluator | 0/12 pass |
| Terminal-Bench 2.1, Harbor oracle | 10/10 reward 1 |
| Terminal-Bench 2.1, no-op agent | 10/10 reward 0 |
| Mock playing the reference patch through mini-swe-agent, capture, official grade | 10/10 ran; 9 passed, 1 flaky test (below); 2/2 short |

## Known limits

- element-web's task has a timing-sensitive test (`useUserDirectory`): with the reference patch it passed the
  official evaluator 4 times and failed once, at a host load of about 30. The evaluator therefore grades one patch
  at a time; Harbor's verdict (jest with `--maxWorkers=1`) is kept beside it and a disagreement is printed. Read such
  a case before reporting it; the official verdict is the score.
- Time limits are wall time, so a loaded host or a busy server takes from the agent's budget.
- `scan.py`'s audit reads the commands the agent ran, not network traffic: a script the agent wrote that downloads
  from a forge is only seen if the download appears in a command.
- The proxy sends `reasoning_content` in history as the agents produce it. Check on the real server that vLLM passes
  it into the chat template (the prompt token count grows by the reasoning).
- mini-swe-agent 3.1.0 replaces old turns with a model-written summary at 70% of `--context` (default 131072, cap
  32768); Terminus 2 summarizes when less than 34768 tokens are free.
- LiteLLM in the SWE task containers is pinned to 1.100.0: the current release segfaults on Alpine images.
- The mock cannot play Terminal-Bench's `make-mips-interpreter` solution (too large to type into a terminal); the
  oracle covers that task.

## Published scores

Tencent publishes no GPQA Diamond, SWE-bench Pro or Terminal-Bench 2.1 score for the instruct Hy4.1 flash or Hy4
flash, and MMLU-Pro only for the base model. So there is no card setup to match beyond sampling.

| score | value | setup | source |
|---|---|---|---|
| MMLU-Pro, Hy4.1 flash **Base** | 71.1 | 5-shot, macro average; not comparable | model card (`README.md` in the HF snapshot) |
| Hy4 flash (predecessor), DeepSWE v1.1 / Terminal-Bench 4.0 / HLE | 64.6 / 19.2 / 55.2 | highest reasoning setting; mini-SWE-agent / Claude Code (500 turns, 13 h) / with tools | https://huggingface.co/tencent/Hy4-flash `assets/benchmark.png` |
| Hy4 preview (770B, another model): GPQA Diamond / SWE-bench Pro / Terminal-Bench 2.1 | 92.3 / 65.7 / 85.4 | vendor-reported, harness not checked; upper context only | secondary reports of Tencent's card, e.g. https://benchlm.ai/models/hy4-preview |

Card sampling: temperature 0.9, top_p 1.0, `reasoning_effort` `high` (default) or `no_think`.

## Tokens and wall time

Assumed output per item, from other models (evals skill, `facts.md`); replace with the short evals' measured values.
`r` = served output tokens/s per user, `c` = concurrency.

| eval | output tokens per item (median; p90) | prompt tokens per item | wall time | at r=10 | at r=30 |
|---|---|---|---|---|---|
| GPQA-10 | 12K; 45K | 250 | longest answer / r | 1-1.8 h | 25-35 min |
| GPQA 198 (c=16) | 12K; 45K (mean about 18K) | 250 | 198 x 18K / (c x r) + tail | about 7 h | about 2.5 h |
| MMLU-Pro 500 (c=16) | guess: mean 3K | 250 | 500 x 3K / (c x r) | about 2.6 h | about 1 h |
| SWE, per task | 13K; 33K | 1M summed, about 3% new | (out / r + new prompt / prefill rate + commands) | 25-60 min | 10-25 min |
| SWE 10 (c=4) | | | 10 x per task / c | 1-3 h | 0.5-1.5 h |
| TB 10 (c=4) | guess: like SWE or less | | the same; bounded by 3 x limits | 1-3 h | 0.5-1.5 h |

The agent evals run 4 containers at a time, so they use 4 of the server's 16 slots; raise `--concurrency` when the
host has room (16 threads shared; keep 60 GB of RAM and 400 GB of disk free).

## Testing without the model

```
$V mock_server.py --port 8765 --gold          # --fault: defective replies, to test scan.py; --tps N: slow
$V launch_eval.py swe-short --run-name mock-swe --upstream http://127.0.0.1:8765/v1
```

With `--gold` the mock plays the reference solution through the real agents, so a pass tests the agent, the patch
capture and the graders end to end.

## Versions and setup of the venv

```
cd /home/ttuser/bringup-hy41-opus56/work/evals
uv venv -p 3.12 venv && uv pip install -p venv/bin/python harbor==0.31.0 datasets openai litellm docker tqdm pandas
git clone https://github.com/scaleapi/SWE-bench_Pro-os ds/SWE-bench_Pro-os     # commit 66f9276
venv/bin/harbor dataset download scale-ai/swe-bench-pro -o ds/swebenchpro-scale
venv/bin/harbor dataset download terminal-bench/terminal-bench-2-1 -o ds/tb21
```

`tasklists.json` pins the content hash of every chosen task directory; a changed download is refused.
