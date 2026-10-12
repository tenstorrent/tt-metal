# #411: AdaLN precompute host numerics (step 1 of t407 PLAN task 5)

Host only, no device jobs. CPU run on blx01 (/var/tmp/fasth3/t411, ionice -c3, nice 19), base
weights /var/tmp/fasth3/models/MiniMax-H3/transformer, code from ttp/t400-adaln-seeds (/var/tmp/fasth3/t400/b).
Command: `python numerics411.py` -> numerics411.json, run.log; `python summarize411.py numerics411.json` -> summary.txt.

## Setup
- Turbo v1.0 768p working point: shifts video 6 / audio 3, 4 forwards (`set_timesteps(5)`), fl2va
  conditioning floor 0.999, single-time (r == t). Levels per step: 2, 3, 3, 3.
- The v1.0 adapter (lightx2v/Minimax-h3-Turbo, 624 keys) only targets to_q/k/v, to_out, ff in the 50
  blocks and the token refiner. It does not touch adaln_proj, time_embedder or norm_out, so AdaLN
  numerics depend only on base weights and levels. Adapter was fetched to blx01 and deleted after the check.
- Reference: float64 math on the bf16-stored weights (fp32 time_embedder), `+1` on scales exact.
- host: adaln_precompute.py as is (fp32 temb, fp32 silu -> bf16, CPU bf16 linear, bf16 out, +1 in bf16).
- dev (emulated resident_adaln): time_embedder operands truncated to tf32 (10-bit mantissa, fp32 HiFi4),
  silu -> bf16, HiFi2 drops the activation's last mantissa bit (srcB 7 bits), fp32 accumulate, bf16 RNE
  pack, +1 in bf16. Sensitivity: weight loses the bit instead (dev_wlsb), truncating pack (dev_trunc),
  N(0, 2e-3) temb noise (dev_noisy).
- Emulation check: emulated device temb max error is 1.0e-2; the device measured 8.0e-3 (t400 test,
  two-time levels). Same order, so the emulation is not optimistic. Not covered: device sin/cos error.

## Result (summary.txt)
| arm | blocks mean RMS err | worst max | elements > 1 bf16 ulp |
| --- | --- | --- | --- |
| host | 1.18e-3 | 0.062 | 2.1% |
| dev | 2.64e-3 | 0.098 | 32% |
| dev_wlsb | 2.59e-3 | 0.104 | 32% |
| dev_trunc | 4.40e-3 | 0.159 | 57% |

- Host is closer to the reference in 200/200 block (layer, step) pairs and 4/4 final-layer pairs.
  Device error is 1.8-2.9x host (mean 2.25x), on every step and all six params.
- Per element: host and dev differ in 62%; host is closer in 61%, dev in 1.7%.
- Cause: the device's tf32 time_embedder (temb error ~1e-2 vs 1e-6 on host) plus the HiFi2 bit loss.
- So the "on" (precomputed) arm is the more accurate one. #400's off-vs-on PSNR (25-30 dB) measures
  divergence between two roundings, not damage from precompute. A device A/B must judge both arms
  against a better reference (visuals, VBench, 5 seeds), not off-vs-on PSNR alone.

## Upstream #58676 (fbd0af7e10f, main, adaln_tilerow.py)
- Gathers AdaLN rows through the fused RMSNorm's tile-row map and folds the norm weight into the 1+scale
  rows. Bit-identical to main; -4.4%/step measured upstream (15 s, 50 steps).
- It keeps adaln_proj and the device temb: no DRAM saved, no change to the numerics above. Its schedule
  cache was pulled out over a trace-replay overwrite hazard (#59645; buffers allocated after a trace
  capture can be overwritten on replay; this also applies to any table allocated after capture).
- Not a replacement for the 38 GB cache. That 38 GB is the second device weight cache for the
  "precomputed_adaln" weight mode (`_dit_weight_mode`), not the table; the Turbo table itself is about
  0.1 GB (11 levels x 3 modalities x 50 x 6 x 5376 bf16). #58676 is orthogonal and could stack on either arm.

## Recommendation
Step 2 is worth running, as one small A/B, because host precompute is the more accurate arm and frees
26 GB of DRAM. Expected gain is small (~0.07 s/step, ~0.3 s of 7.96 s at 4 steps).
- It needs code first: on t400, `_precomputed_adaln()` is HyperFlow-only. Enable it for the fixed
  4-step Turbo schedule.
- Cost: a second ~38 GB weight cache entry; keep it on blx01 /var/tmp, not g15blx02 /home.
- Judge with visuals/VBench on seeds 0-4. Do not reject on off-vs-on PSNR.
- Port #58676 separately, as a bit-identical speed gain.
