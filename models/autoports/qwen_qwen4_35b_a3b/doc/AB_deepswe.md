# DeepSWE harness for qwen4-ab (agent "deepswe")

Code: `evals/deepswe/` (adapted from run B's evals/). Work dirs (not in git): `W=/home/ubuntu/bringup/evals_ab` on p06t04,
and the same path on p05t01 (`~/bringup` -> `~/bringup-qwen4-ab` symlink there).

## Target (USER-NOTE-1, 2026-12-07 ~15:00Z, relayed 10:50Z)
- The 4-task DeepSWE set of MiMo's nightly CI config in tenstorrent/tt-inference-server (`deepswe` EvalTask,
  task_names_map CI_NIGHTLY, main 626067e): abs-module-cache-flags (Go), httpx-streaming-json-iteration (Python),
  ts-pattern-match-each (TypeScript), wasmi-trap-coredumps (Rust). `deepswe.py --tasks ci4`.
- Run locally on p05t01 (B's host) against our server there; CI gets the same 4 tasks (settings sent to "ci" via
  the lead, below). Full 113 dropped (only if time allows).

## Files
| file | what |
|---|---|
| deepswe.py | runner: Pier 0.3.1 + mini-swe-agent 2.4.6, card flags pinned, `--tasks smoke/short/ci4/full/ids`, `-n`, `--resume` (infra failures moved to NAME.attic and rerun, -n may change), progress log, summary (Wilson CI), CI's node worker env |
| llm_proxy.py | relay between the agents and vLLM: retries 5xx/connection errors with backoff for `--retry-window` (1800 s) so a server restart costs time, not the task; 4xx (context exhaustion) passed through; per-call log (prompt/completion/cached tokens, latency, hold, retries, response id); /metrics sampler; optional KV admission gate `--kv-budget` |
| pier_hostagent.py, mswea_dockerexec.py | host-side agent mode (`--agent-mode host`) for hosts whose firewall blocks container->host (p06t04) |
| pier_ext.py | squid admits the relay port, 240 min read timeout; uv install retries (B) |
| mock_server.py | scripted OpenAI stand-in (B) + `--probe-network` step |
| scan.py, estimate.py | B's scans (cap/loop/garbled/fetch audit) and leaderboard-based estimate |
| wall_estimate.py | wall time and KV-pool pressure for the full set from B's per-task data |
| CARD_SETUP.md | B's card-setup research (unchanged) |

## Facts measured on p06t04 (2026-12-07, mock server)
- Network: PyPI 38 MB/s, HF 58 MB/s, GitHub (clone too) works anonymously, ECR pulls 2-56 s per task image.
  All 113 task images pulled in 7 min (~100 GB).
- Host firewall: iptables `tk-evals-block` (INPUT and DOCKER-USER) drops new container->host and
  container->10.32.49.0/24 traffic. Pier's squid (a container) cannot reach a server on the host: the smoke trial
  got "Connection to 172.17.0.1 failed (110)". Not loosened. Workaround that keeps the check: `--agent-mode host`
  (mini-swe-agent on the host, same CLI/configs, actions via docker exec; task container network_mode none).
- Mock end to end, host mode: smoke reward 1; probe inside the container: github/pypi DNS fail, direct IP
  connect fails (no network at all); request carried T 1.0, top_p .95, top_k 20, min_p 0, rep 1.0, presence 0,
  chat_template_kwargs {reasoning_effort high, preserve_thinking true}, no max_tokens; earlier reasoning resent.
  12 tasks of a 113-task mock prep run: 12/12 reward 1 (reference patch applied by the mock), stopped at the
  new target. Images built so far stay (disk used on p06t04 by this work ~128 GB; 612 GB free).
- Relay retry: mock killed mid-call for 150 s: the call retried 7 times over 215 s and the trial finished with
  reward 1.
- Gate: unit check, a second conversation was held 15 s until the first went idle.
- Per-container RAM in mock runs: <= 0.6 GB (verifier); real agent test runs not measured yet.
- A's GPQA harness (evals/gpqa_eval.py, eval_env) ran gpqa198 end to end against the mock (198/198 replies,
  levels 52/62/82/1/1 + 1 unrated). Its `--retries` default 2 (5-10 s apart) would count every question in flight
  during a server restart as wrong; use `--retries 30` (up to ~25 min) or rerun `--resume` after a restart.

## Settings sent to CI (via lead, 10:58Z)
Copy of MiMo's deepswe EvalTask with: published 61.8; n_concurrent_trials 4; the 4 tasks under CI_NIGHTLY;
llm_timeout_sec 3600; agent version 2.4.6 (B's); model_kwargs T 1.0, top_p 0.95, presence 0, extra_body top_k 20,
min_p 0, repetition_penalty 1.0, chat_template_kwargs {reasoning_effort high, preserve_thinking true}; no
max_tokens (a prompt + max_tokens > max_model_len request is a 400 -> ContextWindowExceededError -> trial ends);
DEEPSWE_TEST_WORKER_ENV for agent and verifier; server max_model_len >= 262144 wanted (B: wasmi peaked 220K).

## Effort and sampling
- Card sampling (T 1.0, top_p 0.95, top_k 20, min_p 0, presence 0, rep 1.0) and preserve_thinking on.
- Effort: high (card default) for the 4-task set and CI, so results compare with B's (high: 2/4 on these tasks,
  50.0% on 112) and between local and CI. The leaderboard uses each model's highest effort (xhigh for Qwen) and
  the card does not state its effort; an xhigh run is the documented next check if the full-set score is below the
  card, not a first run (more tokens, larger contexts, more context exhaustion at 262K).

## Remaining differences vs the card's DeepSWE 61.8
1. Effort high vs (likely) xhigh; harness unknown (Qwen used Claude Code for Qwen3.8-27B).
2. 4 tasks (CI set), 1 rollout, not 113 x ~4.
3. max_model_len: A's release serves 172032 (wasmi peaked at 220K in B -> likely context exhaustion = fail);
   card-era Qwen DeepSWE runs used 256K.
4. Local Docker (Pier) instead of Modal / Harbor; mini-swe-agent 2.4.6 (leaderboard 2.3.0 unpinned at its date).
5. CI's node worker env (vitest/jest 1 worker) in agent and verifier.
6. Agent wall time 3 h at our serving speed (binding only if decode is slow).

## Wall time for the full 113 (for later; wall_estimate.py, B's per-task data at high effort)
| conc | tok/s/user (opt / pess) | wall h (prefill 3000 / 1500 tok/s) | live ctx > 1.15M pool (dup model) |
|---|---|---|---|
| 4 | 75 / 55 | 10.0 / 12.8 | 0% |
| 6 | 70 / 50 | 7.1 / 9.3 | 0% |
| 8 | 65 / 45 | 5.7 / 7.7 | 0.4% (p90 order 1.5%) |
| 10 | 60 | 4.9 | 3.2% |
The dup model reproduces B (530K pool: 6% of time at c=3, 16% at c=4; B saw thrash at 4, rarer at 3).
Policy: max_model_len 262144; concurrency 6 (no admission gate needed) or 8 with `--kv-budget 900000`.

## Log
- 10:23Z start; harness installed on p06t04; 113 images pulled; mock runs as above.
- 10:50Z new target; prep stopped; p05t01 setup: rsync tt-metal (built, qwen4-ab HEAD), cache (76 GB),
  ple_cache (39 GB), vllm_env, plugin, eval_env into ~/bringup-qwen4-ab; HF snapshot hardlinked from B's copy
  (same revision 849378c8). p05t01 has no container->host block (iptables DOCKER-USER empty): container mode there.
