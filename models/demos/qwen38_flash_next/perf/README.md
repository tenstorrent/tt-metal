# Qwen3.8-Flash-Next end-to-end benchmark

Measures the full model on a Blackhole Galaxy (8×4): the real checkpoint, prefill followed by greedy decode. Every later change is measured against the same run. The tooling runs the timing matrix, profiles one prefill and one decode step with Tracy, counts ops on the simulator and can check accuracy against a golden file.

| File | Purpose |
|---|---|
| `run_bench.sh` | The single command: timing matrix of the full model, the same timing on a bounded stack, then the Tracy profile of that stack and its analysis. |
| `bench.py` | The runner: `--profile` and `--count-ops` modes, JSON / CSV output. |
| `analyze_profile.py` | Reads the Tracy ops report and gives the device time per module, the top 15 ops and the host overhead. |
| `compare.py` | Compares baseline and variant results, applying the noise-floor rule. |
| `golden.py` | Golden file format and the accuracy guard. |
| `instrument.py` | Module regions (Tracy signposts) and the op counter, attached to the model without changing its code. |
| `env_info.py` | Commits, ttsim / firmware / KMD versions, host setup. |
| `test_sim_op_count.py` | Op counts on the 32-chip simulator, run through `sim/run_sim.sh`. |

The host-only tests are in `tests/test_bench_host.py` and need no device.

## Before a run

- **Device hygiene** (see the workspace `CLAUDE.md`): `pgrep -af 'vllm|EngineCore|TTVisibleDevicesDiscovery|run_vllm_api_server|pytest'` returns nothing, `tt-smi -s` succeeds and `/dev/tenstorrent` has 32 chips. `bench.py` checks the same three things and refuses to start when one fails (`--skip-hygiene` turns this off).
- **CPU governor** `performance` on every core. `env.json` records the governor, and `bench.py` warns about any other setting.
- **Weight cache already built.** The first load converts the checkpoint, which takes about 26 min, and caches it under `$TT_CACHE_PATH`. Run the demo once first. Loading is never timed, but a cold cache makes the run much longer.
- **Clean trees.** `env.json` lists the uncommitted files of all three repos. A result from a dirty tree cannot be reproduced from its commits. The vLLM plugin's local `platform.py` edit shows up there; it does not affect this benchmark.
- Run inside `tmux`. The full matrix takes about 1 h (see the time estimate below).

## How to run

From the tt-metal root, with `python_env` active:

```bash
export HF_MODEL=Qwen/Qwen3.8-Flash-Next HF_HUB_OFFLINE=1
bash models/demos/qwen38_flash_next/perf/run_bench.sh baseline
```

All results go to `generated/qwen38_bench/<time>_baseline/`:

| Path | Content |
|---|---|
| `timing/env.json` | Commits (and, for a branch, the `origin/main` commit it stands on) and dirty files of tt-metal, the vLLM plugin and the inference server; ttsim (pinned and used); KMD and per-board firmware from `tt-smi -s`; CPU model, governor and boost; Python packages; `TT_*` / `HF_*` environment |
| `timing/results.json`, `timing/results.csv` | One entry per configuration: the median and spread of every metric, memory per chip and accuracy |
| `timing/runs.csv` | Every repetition, raw |
| `profile/<model>_<start time>_<commit>.tracy` | The trace to open in the Tracy GUI (moved from Tracy's report folder) |
| `profile/profile_analysis.md`, `.json` | Device time per module, top 15 ops and host overhead, for the prefill and for the decode step |
| `timing.log`, `profile.log` | Console output |

`run_bench.sh` unsets the debug features that change timing (watcher, DPRINT, asserts, slow dispatch, device filters, `TTNN_CONFIG_OVERRIDES`). Extra arguments go to the timing step, e.g. `--isl 128 --reps 3` or `--n-layers 12`. `QWEN38_BENCH_STEPS` picks the steps (default `timing,stack,profile`). The stack and profile steps run the first `QWEN38_STACK_LAYERS` layers (default 4, one GDN/attention cycle): the 48-layer model runs Tracy out of host memory, and the stack step gives the profiled stack an unprofiled wall time to compare with.

## Baseline

The baseline is the model as it is on main. `timing/env.json` records the exact commits of every run: the checkout's own and the `origin/main` commit it stands on.

## Run matrix

| Axis | Values | Notes |
|---|---|---|
| Input length | 128, 1024, 2048, 4096 | 4096 is above the 2048-token QSA indexer budget, so its prefill and decode run sparse attention; 128, 1024 and 2048 are dense (2048 prefills dense, and its decode turns sparse after the first few steps, at 2051 tokens). The KV cache is the longest input plus the output tokens, rounded up to a multiple of 128 (4224 for this matrix; `--max-seq-len` sets it). Inputs longer than the ~6.9k-token sample text are passages of the tech reports (`tech_reports/**/*.md`, ~400k tokens) as a chat-template user message with thinking off and a question after the document; the 32 users' passages overlap at long lengths. Longer inputs are given with `--isl`, e.g. `--isl 128,512,1024,2048,3072,8192,32768`. An input that does not leave room for the output tokens is cut to the largest multiple of 128 that does, and the result carries `isl_requested` and a note. |
| Output length | 128 | The prefill yields the first token, followed by 127 decode steps. |
| Batch | 8, 32 | The model serves one user per chip (the layout of the vLLM server), up to 32. Every batch runs the same program over all 32 slots (empty slots compute unused tokens), so a smaller batch has about the same step time and a lower total throughput. `--batch 1` runs a single user. |
| Trace | off, on | `on` decodes on captured traces (`tt/slot_trace.py`): one per QSA width, captured on the first decode step that needs it (inside the warm-up) and kept for the rest of the run. Prefill is not traced. |
| Layers | 48 | All 48 layers fit (see `memory_after_load` in the results). `--n-layers` runs a bounded stack, and the results state it (`n_layers`, `full_model`). |

## Methodology

- **Warm-up.** Each configuration first runs `--warmup` untimed iterations (default 1), each a full prefill and the decode steps. These compile the programs for that input length. Weight loading and cache creation happen once, before the matrix, and are recorded as `load_s`, not as a metric.
- **Repetitions.** `--reps` timed iterations (default 5). Each metric is reported as the median over the repetitions, plus min, max, stdev and **spread** = (max − min) / median.
- **Noise floor.** A metric's spread is its noise floor for that configuration. `compare.py` counts a change as better or worse only if the medians differ by more than the larger spread of the two runs. Anything smaller is reported as "within noise". With fewer than two repetitions there is no noise floor, and `compare.py` says so instead of judging the change. It also reports configurations measured on a different number of layers or output length as not comparable.
- **Timing.** Host wall clock (`perf_counter`) around `prefill_forward` / `decode_forward` plus the host argmax. The model reads the logits back on every call, so each call is synchronous. The accuracy check runs outside the timed region.

| Metric | Definition |
|---|---|
| `ttft_ms` | Prefill wall time: the prompt in, the first token's logits on the host |
| `prefill_tok_s` | batch × input length / TTFT |
| `decode_ms_per_step` | Mean decode step time of a repetition (`decode_step_p90_ms` is its p90) |
| `decode_tok_s_per_user` | 1000 / `decode_ms_per_step` |
| `decode_tok_s_total` | batch × `decode_tok_s_per_user` (the total throughput) |
| `e2e_tok_s_total` | batch × 128 output tokens / (prefill + decode time) |
| `memory.dram_allocated_bytes` | Device DRAM allocated per chip after the run (also L1). The mesh allocates in lockstep, so every chip holds the same amount |

## Accuracy guard

The guard is optional. With `--golden` (`QWEN38_GOLDEN=<file>` for `run_bench.sh`), every repetition is checked against the golden file (format in `golden.py`). The check teacher-forces: the golden tokens are fed as the decode inputs, so each step's logits stay comparable after a first mismatch. Feeding a different token does not change the timing. Every result gets:

- `token_match_rate` and `first_token_mismatch_step`: argmax against the golden tokens
- `prefill_pcc`, `min_pcc` and `pcc_by_step`: logit PCC of the worst user, against the golden logits at the steps the file holds
- `passed`: `min_pcc` ≥ `--min-pcc` (default 0.95, the bound of `test_model_real_weights` for 48 layers)

The golden in use is the baseline's own output, recorded once with `--record-golden`: it catches an optimization that changes the numbers, while the model tests check the model against Hugging Face. `--record-golden <file>` writes the run's own free-running output in the same format: the first repetition of the largest batch for each input length, with logits at `--golden-logit-steps`. Record it once on the baseline, and later runs can be checked against it.

## Profile

The profile step runs under `python -m tracy -r -p`, on the stack of `QWEN38_STACK_LAYERS` layers. After warm-up it profiles one prefill (`QWEN38_PROFILE_ISL`, default 128 tokens, batch 8) and one decode step, each between signposts, and reads the device profiler before and after each. `instrument.py` wraps the model's modules in signposted regions:

- `embedding`
- `ple_ngram`
- `hyper_connection` (both per-layer hyper-connections and the final mixer)
- `gdn`
- `attention`
- `moe`
- `lm_head`
- `other`

`analyze_profile.py` charges each op's device kernel time to the innermost region and every collective to `ccl`. Per module, it reports the time on the slowest chip (the chips run in lockstep through the collectives), the mean over chips and the share of kernel time. It also lists the top 15 ops by device time. Host overhead is the host wall time minus the device busy time (firmware duration plus the gaps between ops on the slowest chip).

With `QWEN38_PROFILE_PYTHON=1` (the default) every Python call inside the profiled prefill and decode step is also a Tracy zone, so the host timeline shows what runs between the ops. The signposts and profiler reads add host time, so profile timings are never compared with the timing matrix. The stack step gives the same stack's unprofiled times. If a long prefill overflows the device profiler buffers (a profiler warning in `profile.log`), set `QWEN38_PROFILE_ARGS="--profile-flush-layers 8"`.

## Op counts on the simulator

This is the hardware-free proxy metric: the top-level TT-NN ops the host issues per prefill and per decode step, by module. It uses the same hook as the Gemma4 `sim_profile.py`, but does not count ops nested inside another op.

```bash
bash models/demos/qwen38_flash_next/sim/run_sim.sh models/demos/qwen38_flash_next/perf/test_sim_op_count.py
```

The simulator run uses seeded random weights with all 512 experts, because the MoE issues ops per local expert, so fewer experts would change the count. It covers layers 0–2: GDN, GDN + PLE, GDN. The attention layers do not run on the simulator (SDPA), so the extrapolation to 48 layers (`full_model`) stays incomplete until a hardware count supplies them:

```bash
python models/demos/qwen38_flash_next/perf/bench.py --count-ops --isl 128 --label op_count
```

The result goes to `op_counts.json`. The profile's `ops_issued` and `device_programs_per_chip` give the same count from the Tracy report.

## Comparing runs

Run the benchmark on each version to be compared, with the same arguments, then:

```bash
python models/demos/qwen38_flash_next/perf/compare.py <baseline>/timing <other>/timing ...
```

This writes `compare.md` / `compare.json`. For each configuration and metric it shows the other run's median, the change relative to the baseline (positive = better) and the noise floor. When the runs used a golden file, it also shows the worst PCC, with `FAIL` below `--min-pcc`.

## Time estimate

Measured with the demo: 48 layers, decode about 1.5 s/step without tracing, prefill of 128 × 8 tokens 6 s. One iteration is about 3.3 min (127 decode steps), and a configuration with 1 warm-up and 5 repetitions about 20 min. The 3 input lengths at batch 8 take about 1 h, plus the stack and profile steps (a few minutes each) and the model load from the cache (~20 s).
