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
| Harness, audit, host validation | 0.50 | pending | Three isolated environments under `/tmp/cascade-20261226-evals/work` for mini-swe-agent 2.1.0, 2.4.6 and τ³ 1.0.1. |
