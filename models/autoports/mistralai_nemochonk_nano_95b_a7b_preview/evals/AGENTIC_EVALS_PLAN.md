# Agentic and other card evals: what runs here, how, and against which card number

Updated 2026-12-19. Card numbers (model card README at revision 734979ee…, AA = Artificial Analysis):
- AA Coding Agent Index v2.1 (Mistral Vibe harness, effort max): Terminal-Bench 4.1 **25.8**, SWE-Atlas-QnA-AA **48.4**.
- AA Intelligence Index v5.0.2 (effort max): Terminal-Bench 4.1 **32.8**, Terminal-Bench-Science 0.1 **18.1**, HLE-Diamond
  **24.6**, AA-Omniscience v1.1 accuracy **19.7** / non-hallucination **82.4**, CritPt v2 Hard **40.0**.

## Host constraint: task containers cannot reach the model server
iptables on this host has deliberate rules tagged `tk-evals-block`: INPUT drops NEW connections arriving on `docker0` and
`br-+`, and DOCKER-USER drops NEW connections from those bridges to the LAN (10.32.49.0/24) and flannel. DNS and internet
egress work. Verified 2026-12-19: Vibe, which runs inside the task container, timed out connecting to `172.17.0.1:<proxy>` from
a compose bridge (172.19.0.0/16). The lead decided: do not loosen the rules and do not relay or tunnel around them.
Consequences:
- **Agents installed in the container cannot be used**: Harbor's `vibe`, `mini-swe-agent`, `claude-code` and the rest.
  So **TB 4.1 with Vibe (card 25.8) is not measured**. To enable it the owner would have to allow one of these:
  an INPUT accept for the proxy port only from `br-+`/`docker0`, or a narrow docker-exec relay carrying only `/v1` to the
  log proxy. The Vibe path is otherwise prepared and was tested up to the connection: Harbor `vibe` agent,
  mistral-vibe 3.2.7, `--ak thinking=max` sends `reasoning_effort: "max"`, the generic backend streams with
  `include_usage`, and the 6 PoC images are pulled.
- **Host-side agents work**: the agent loop runs on the host, so model traffic stays on the host, and the commands run in
  the container through `docker compose exec`. Our SWE-bench eval works the same way.

## What we run: AA's Intelligence Index setup for TB 4.1 and TB-Science (mini-swe-agent)
AA's methodology page (artificialanalysis.ai/methodology/intelligence-benchmarking, read 2026-12-19) gives the setup:
- TB 4.1: mini-swe-agent, "default interactive config and prompts, a native bash tool, and no context compaction";
  at most 500 agent steps; 3 repeats, pass@1; task timeouts and resources from the task definitions. A task passes only
  if every test passes, graded in a separate verifier container. Card: **32.8**.
- TB-Science 0.1: mini-swe-agent with its defaults, including the 30 s timeout per shell command ("longer jobs must run
  in the background"); at most 1,000 steps; 70 tasks; 3 repeats, pass@1. Card: **18.1**.

Our harness is `evals/agentic/mswea_host_agent.py:HostMiniSweAgent`, a Harbor custom agent. It uses mini-swe-agent
**2.4.6**, the newest release before the card's date: 2.4.7, 3.0.0 and 3.1.0 all came out on 2026-12-18. It has the same
agent class as `mini-swe-agent --yolo --exit-immediately -c mini` (InteractiveAgent, yolo, confirm_exit off), the same
config file (`mini.yaml`, unmodified templates), the same model class (litellm, tool-calling `bash`) and cost limit 0.
Each command runs as `timeout -k 2 30 sh -c '<cmd>' 2>&1` in the container's workdir with mini's env (PAGER=cat and
so on). On a timeout the agent sees the same "An error occurred while executing the command: Command '…' timed out
after 30 seconds" text as mini's LocalEnvironment. The template's system information comes from `uname` in the
container. The run script is `evals/agentic/run_harbor.sh`, reached through `run_evals.sh` and `serving/eval_job.sh`.
`evals/agentic/summarize_harbor.py` scores a run: pass@1 per task averaged over samples, a Wilson 95% interval, and
infrastructure failures listed separately. Those failures count as failures in the headline score, as AA counts them,
and a second score excludes them. The summary also gives tokens, steps, exit statuses and per-trial times.

### Phases (serving/eval_job.sh `<phase>`, through run_evals.sh)
| phase | tasks | samples | concurrent | step cap | trial cap | reference |
|---|---|---|---|---|---|---|
| `tb41-poc` | html-js-filter, cargo-flight-dispatch, pretrain-shard-corruption | 1 | 3 | 500 | 2 h (0.25 x 8 h) | 32.8 |
| `tb41` | 63 (66 minus the 3 GPU tasks fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader) | `TB_K` (1; AA 3) | `TB_N` (8) | 500 | 8 h (task) | 32.8 |
| `tbsci-poc` | symbolic-regression, traffic-flux-inversion, duan-thesis | 1 | 3 | 1000 | 2 h | 18.1 |
| `tbsci` | 70 | `TB_K` (1) | `TB_N` (8) | 1000 | 8 h (task) | 18.1 |
| `tb41-stub`, `tbsci-stub` | PoC tasks against `evals/stub_server.py --tb-dir … --tb-gold --tb-probe-timeout` (no device) | 1 | 3 | | | |

Example: `LANE=all MAX_NUM_SEQS=16 bash tools/snapjob.sh evals 36000 3600 -- bash serving/eval_job.sh tb41-poc tbsci-poc`.
Set `TB_TASKS="a b"` to run a chosen subset. The full TB 4.1 score is reported on 63 tasks, together with the 66-task
equivalent that counts the 3 GPU tasks as failures.

### Dry runs (stub server, no device), 2026-12-19
- `tb41-stub` (evaldata/runs/dry-tb41-host-1814): each task started from its pulled image, the host agent ran, the
  commands ran in the container and the verifier ran in its separate container. The proxy log shows the requests carry
  `temperature 1.0, top_p 1.0, min_p 0.005, reasoning_effort "max"` and the tool `bash`, non-streaming as mini uses.
  The 45 s probe command was cut at 30 s with mini's exact observation. Gold solutions scored html-js-filter 1.0 and
  cargo-flight-dispatch 1.0. pretrain-shard-corruption scored 0.0 because its gold solve trains for more than 30 s and
  the timeout killed it. That is mini's 30 s rule working as designed: a real agent has to background long jobs.
- `tbsci-stub` (evaldata/runs/dry-tbsci-host-1820): Harbor built the 3 PoC environments and verifiers from their
  Dockerfiles in about 3 min. The verifiers ran with Harbor's egress-control sidecar. Gold solutions scored 1.0 on
  symbolic-regression, traffic-flux-inversion (its verifier took 9 min) and duan-thesis.

## Setup differences from AA (recorded in each run's config.json)
1. The agent loop runs on the host, not in the container; the firewall forces this. Commands go through
   `docker compose exec` plus coreutils `timeout`, not a subprocess in the container. The template's host env vars are
   the host's, but mini.yaml uses only system/release/version/machine, and those come from the container.
2. mini-swe-agent 2.4.6. AA does not name its version; 2.4.6 is the newest one before the card.
3. Sandbox: local Docker on a 16-core host shared by `TB_N` trials (tasks request 1-16 CPUs). AA uses e2b. With the 30 s
   command limit, CPU contention can turn a command that fits into a timeout, so keep `TB_N` at 8 or less.
4. TB 4.1: the 3 GPU tasks are not run (no NVIDIA GPU). The score is on 63 tasks, plus the 66-task equivalent.
5. Repeats: 1 by default; AA runs 3. A 63-task single pass has a Wilson interval of about +-11 points at 30%.
6. Sampling: temperature 1.0, top_p 1.0 and min_p 0.005, sent by the agent; this is the card's recipe. AA uses 0.6 "unless
   the lab recommends another", so most likely 1.0 too. AA's top_p and min_p are not stated.
7. Reasoning effort max (`reasoning_effort` in the request, separated by the vLLM mistral reasoning parser). The model's
   reasoning goes back in later turns the way litellm returns it, the same as in our SWE eval. No max_tokens.
8. Retries: mini/litellm retries a model call up to 10 times; AA retries failed API calls up to 30 times. Harbor retries
   a trial up to 2 times on infrastructure errors only: environment start, agent setup, registry, healthcheck, network.
9. PoC phases cap each trial at 2 h; full runs use the tasks' 8 h.
10. Serving: no MTP speculative decoding, which does not change the distribution. The context window is the server's
    `MAX_MODEL_LEN`; mini does no compaction, so a long trial fills its context.

## Wall time, tokens, disk (estimates; replace with the PoC's numbers)
Measured on this server with mini-swe-agent at effort max on SWE-100 (run 1722Z, 54 tasks): median 11.8K output tokens and
15 steps per task, about 13 min per task at 4 workers. TB tasks are much longer: experts estimate 0.75-60 h per task.
Assumed per TB trial: 40-80 steps, 50-100K output tokens, mostly reasoning, at ~30 tok/s per user, so 30-60 min of decode.
Add prefill for contexts that grow to ~100-200K tokens (mostly prefix-cached) and tool time, which the 30 s command cap keeps
short. That gives about 45-75 min per trial, 1 h assumed.
- `tb41-poc` / `tbsci-poc`: 3 trials at once, the longest decides: about 1-1.5 h each, 2 h hard cap.
  Run both in one job: about 2.5-3 h.
- `tb41` (63 trials, k=1): 63 user-hours. At `TB_N=8` that is about 8 h (range 5-12 h). k=3 is about 24 h.
  `TB_N=16` would need about 16 x 100-200K tokens of KV: more than the 1.05M-token pool (8,208 blocks x 128), so it
  would preempt. Use 8.
- `tbsci` (70 trials, k=1, N=8): about 9 h, plus image builds (local Dockerfiles, 1-10 min each, cached after the
  first build).
- Disk: TB 4.1 pulls 2-8 prebuilt images per task (environment, verifier, sidecars): 157 Harbor images plus 2 others for
  66 tasks. The 3 PoC tasks took 8.6 GB. The first 41 images used about 90 GB of disk, so all 63 tasks need about 300-350 GB; `evals/agentic/pull_images.sh` pulls them
  ahead of time at one at a time, under Docker Hub's anonymous limit of 100 pulls/h, and stops below 150 GB free. TB-Science
  builds per trial: 0.5-1.5 GB per PoC image, so 70 tasks need roughly 50-100 GB of images and build cache. Harbor
  removes trial containers and images after each trial (`--delete`); the build cache stays.
  Every image pulled by these scripts is listed in `evaldata/agentic/pulled_images.txt`; prune only those.

## Other card benchmarks: can they run here without an external API key?
| benchmark (card) | data | judge / grader | size | runnable here | est. wall (30 tok/s/user, 8-16 users) |
|---|---|---|---|---|---|
| TB 4.1, Vibe (25.8) | Harbor `terminal-bench/terminal-bench@4.1.0` | task tests | 66 (63 CPU) | **no**: in-container agent blocked by firewall | (as `tb41`) |
| TB 4.1, mini-swe-agent (32.8) | same | task tests | 63 of 66 | **yes**: `tb41` | ~8 h at N=8, k=1 |
| TB-Science 0.1 (18.1) | Harbor `terminal-bench-science/terminal-bench-science@0.1.0`, 70 tasks, local Dockerfiles, no GPU | task tests (rewardkit/pytest; no LLM judge in any task) | 70 | **yes**: `tbsci` | ~9 h at N=8, k=1 |
| SWE-Atlas-QnA-AA (48.4) | HF `ArtificialAnalysis/SWE-Atlas-QnA-AA`, 124 | LLM judge (AA: GPT-6 Luna xhigh, 5 votes) | 124 | **no**: judge key; the Vibe harness is also blocked (mini could produce answers only) | ~5 h answers-only |
| HLE-Diamond (24.6) | HF `cais/hle-diamond`, 1,000 (272 with images), gated (auto-accept) | LLM judge (AA: GPT-5.6 Luna medium, official HLE judge prompt) | 1,000 | **no** for a comparable score (judge). About 24% are multiple choice and could be exact-matched, but that is not the card's measure | ~15 h (about 25K tokens per question) |
| AA-Omniscience v1.1 (19.7 / 82.4) | AA's 6,000-question set is private; public subset HF `ArtificialAnalysis/AA-Omniscience-Public` (600, ungated; AA says it tracks the full set) | LLM judge labels CORRECT / INCORRECT / PARTIAL / NOT_ATTEMPTED (AA: GPT-5.6 Luna; the dataset card names Gemini 2.5 Flash); the prompts are published | 600 | **answers only**: grading needs a judge. Self-judging with our served model would not be comparable | ~1.5 h answers + ~0.5 h if self-judged |
| CritPt v2 Hard (40.0) | HF `CritPt-Benchmark/CritPt`: 70 problems with answer templates only (answers hidden); the Hard 40 list is private | the CritPt authors' grading server (access case by case); AA's harness is Stirrup with a sandbox, 50 turns, 5 repeats | 70 / 40 | **no**: hidden answers, no grading access | - |

Best runnable after TB 4.1: **TB-Science 0.1**. It has no judge, no GPU and the same harness and code path, and it is
prepared as `tbsci-poc` / `tbsci` and dry-run. If a judge endpoint becomes available, the next cheapest is
AA-Omniscience-Public (about 2 h).
