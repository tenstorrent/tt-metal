# Cascade 3 local evaluation

## Frozen selection

The canonical list is [tasks.json](tasks.json). Run `python freeze.py <kit>/skills/evals/tasks.json | diff - tasks.json` with Python 3.12 and the pinned inputs in `/tmp/cascade-20261226-evals/work/` to check it. Selection uses sorted unique IDs and a fresh Python Random seeded by the benchmark name and UTC run date (20261226) for each set. No scores entered selection.

- GPQA Diamond uses the kit's seed 20261202 and ten Record IDs for smoke testing, then all 198 zero-based CSV rows in seeded order. The original [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa/tree/83022cefff930aea54f654c0b282e74b9eeda5c6) file returned HTTP 401 on a public request. No credentials were accessed and there was no second attempt. An authorized local CSV is required.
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
python evaluate.py swe2 --counts "$SNAPSHOT/sampling_counts.bin" --out results/short --users 2
python score.py results/short
python score.py results/short --audit results/short/audit.json
```

Use `swe30`, `terminal` or `tau` for the other agentic jobs. For `gpqa10` or `gpqa198`, also supply `--csv /path/to/authorized/gpqa_diamond.csv`. Do not overlap runs. The runner records the server and harness commits, launch script, task-list hash, network policy, wall clock, raw vLLM metrics, host and total sampling step deltas, and replies keyed by task index and completion ID. Results contain full prompts, replies and tool outputs. Keep them local. The score report measures aggregate output tokens divided by whole-eval seconds including container and verifier time. Per-user decode speed and mean TTFT come from vLLM inter-token latency and TTFT histogram deltas. The probe is outside these measurements.

Inspect `replies.jsonl`, `trajectory.json` and test logs for every solved Pro instance. Look for fetches of upstream commits and installs of newer releases containing the solution. Record each raw solve as `"instance_id": "clean"` or `"instance_id": "fetched-fix"` in one JSON object. The latter stays in the denominator as a miss. Missing verdicts withhold the audited score. Review flagged text, caps and command use, including unsuccessful trials. The scorer gives Wilson 95% intervals by level and overall. Infrastructure failures are reported as incomplete.

## Comparison with the [model card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md)

One sample per task. Use default thinking, retaining prior reasoning in the server template. The card's recommended temperature is 1.0, top-p 0.95 and top-k disabled. The card omits prompt variants, full task lists, per-turn limits, number of trials and timeout settings. This harness allows 65,536 generated tokens per turn. Agent containers have outbound network access and no host mounts. The task selection, agent prompts and verifier paths below are local choices.

| Reference | Configuration and differences |
|---|---|
| GPQA Diamond 84.8% | Seeded answer permutation, direct question, require final Answer line. Group by available evaluator ratings. No agent. |
| SWE Pro V1 59.4% | mini-swe-agent 2.1.0 with stock SWE-bench config adapted to /app. Scale's V1 images and run scripts, fresh verifier, required tests are fail-to-pass plus pass-to-pass. Agent sees one base commit. 250 steps, 180 s per shell command, 7,200 s agent, 3,600 s verifier. |
| Terminal-Bench 2.1 85.3% | mini-swe-agent 2.4.6 stock mini config, 250 steps and 180 s per shell command. The card also names Claude Code 2.1.332, omitted here. Run each pinned task's image and test script via Docker, using CPU, memory and time limits from its task.toml. |
| τ³ 72.9% | tau2-bench v1.0.1, 200 steps, 10 errors, 7,200 s. Cascade 3 serves the agent, user and any assertion judge. User and judge use temperature 0. Reasoning history is limited to what each client transmits. |

## Input validation

- `python preflight.py <new-log-path>` launched 42 distinct images, 32 Pro and 10 Terminal. Each had a usable shell, each Pro base commit was addressable, and task scripts were present. The local image IDs are in [images.jsonl](images.jsonl). Two concurrent preflight workers ran from 02:15:10 to 02:22:46 UTC. Estimated 0.25 h, actual 0.127 h concurrent with attention work. Remaining local disk was 716 GiB.
- Both short Pro verifiers passed with their reference patches applied in fresh containers. The public question file remains unavailable. The pinned upstream metadata indicates gated access. The HTTP 401 response states that access is restricted and authentication required.
- A local loopback fixture terminated a τ³ session with the user stop signal in each of airline, retail and telecom. All three reached the evaluator and returned binary rewards. The short Pro fixture exercised two sequential turns with tool execution and retained assistant reasoning. This validates plumbing only.
