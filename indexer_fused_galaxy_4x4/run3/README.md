# Fused indexer on Galaxy 4x4, run 3: the op's 4x4 test and a fused-stem layer re-run (PRs #67901 / #67936)

Host: bh-glx-110-a09u14, Blackhole Galaxy, 32 chips. Tested SHA: 57365bc45de (contains 31fd00b510a: `HAS_RUN3_CHANGES`).
Date: 2026-12-03. Slurm job 252548, in the tt-sbatch dev container.

Build: a shallow clone of this branch at the same SHA, built on prx-slurm-agent-01 (job 252547) **with the device
profiler** (`ENABLE_TRACY=ON`; no `--disable-profiler`), so every `test_galaxy_4x4` case was timed. Every run had
`TT_METAL_OPERATION_TIMEOUT_SECONDS=60` and the `timeout` wrappers from GALAXY_TEST.md. The device map
(`logs/pipeline_prefill_request_intragalaxy_2rank_4x4_sp1.bh-glx-110-a09u14.yaml`) was generated at the start of the
job on the idle Galaxy.

The op-test pytest processes held full host CPU clock (`hold_full_cpu_clock` from
`tt_py_test_utils_common/perf/cpu_clock.py`, loaded as a pytest plugin from outside the tree, `-p hold_clock_plugin`;
the test itself is unchanged). Each op log has its status line: `HOST-CLOCK: governor schedutil; uclamp_min 1024 on
68/68 threads`.

## Summary

| step | expected | result |
|---|---|---|
| 1, op test, tray top | 13 passed | 13 passed |
| 1, op test, tray bottom | 13 passed | 13 passed |
| 2, op test, sub-torus | 22 passed | 22 passed |
| 3, layer fused, tray top (Kimi K3.1) | 4 passed | 4 passed |
| 3, layer fused, tray bottom (GLM-5.3) | 4 passed | 4 passed |
| 3, layer fused, sub-torus | 16 passed | 16 passed |

- No failures, skips, hangs or timeouts; every exit code 0 (`logs/exit_codes.txt`).
- Op device time, production 4x4 stage (`tray-FABRIC_2D_TORUS_X-<model>-sp1-linear`), median over 10 traced replays:
  Kimi K3.1 34.74 us (top) / 34.73 us (bottom); GLM-5.3 51.64 / 51.27 us.
- Against the QuietBox 2 1x4 ring reference: Kimi K3.1 Ring 29.92-30.20 us here vs 29.3 us; Linear 33.14-35.30 us vs
  32-33 us; GLM-5.3 51.16-51.64 us either way vs 51 us. Ring is ~4 us faster than Linear for Kimi K3.1, and the same for
  GLM-5.3, as on the QuietBox 2.
- All 8 Ring-on-a-non-wrapping-axis cases raise `ValueError: topology=Ring needs a fabric that wraps the TP axis`.
- Layer: all 24 cases pass with the fused stem; every `indexer stem:` line says `_fused_stem` (`key_only False`);
  `grep -c "do not merge"` is 0 in every log; index-cache and output PCC are bit-identical to run 2's fused column
  (same full-precision values in the logs). The refusal changed nothing in the layer.

## Table 1: op test, `test_galaxy_4x4`

Device time of 10 back-to-back traced replays (`INDEXER-FUSED-PERF`), median / min / max. Each case first passed the
accuracy check over the three-chunk schedule on all 16 chips.

| run | case id | result | median / min / max (us) |
|---|---|---|---|
| tray top | tray-FABRIC_2D-kimi_k3_1-sp0-linear | PASSED | 34.74 / 33.13 / 35.36 |
| tray top | tray-FABRIC_2D-kimi_k3_1-sp1-linear | PASSED | 33.51 / 32.69 / 37.85 |
| tray top | tray-FABRIC_2D-glm_5_3-sp0-linear | PASSED | 51.19 / 50.91 / 51.65 |
| tray top | tray-FABRIC_2D-glm_5_3-sp1-linear | PASSED | 51.52 / 50.90 / 52.21 |
| tray top | tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp0-linear | PASSED | 33.95 / 32.30 / 34.61 |
| tray top | tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp0-ring | PASSED | 30.17 / 29.58 / 30.64 |
| tray top | **tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp1-linear** (production stage) | PASSED | 34.74 / 34.38 / 38.01 |
| tray top | tray-FABRIC_2D_TORUS_X-glm_5_3-sp0-linear | PASSED | 51.23 / 51.06 / 51.57 |
| tray top | tray-FABRIC_2D_TORUS_X-glm_5_3-sp0-ring | PASSED | 51.41 / 51.03 / 51.84 |
| tray top | **tray-FABRIC_2D_TORUS_X-glm_5_3-sp1-linear** (production stage) | PASSED | 51.64 / 51.03 / 52.35 |
| tray bottom | tray-FABRIC_2D-kimi_k3_1-sp0-linear | PASSED | 33.87 / 32.77 / 35.61 |
| tray bottom | tray-FABRIC_2D-kimi_k3_1-sp1-linear | PASSED | 33.70 / 32.24 / 40.00 |
| tray bottom | tray-FABRIC_2D-glm_5_3-sp0-linear | PASSED | 51.24 / 51.01 / 52.18 |
| tray bottom | tray-FABRIC_2D-glm_5_3-sp1-linear | PASSED | 51.32 / 51.15 / 52.36 |
| tray bottom | tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp0-linear | PASSED | 34.37 / 33.64 / 36.40 |
| tray bottom | tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp0-ring | PASSED | 30.02 / 29.19 / 30.90 |
| tray bottom | **tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp1-linear** (production stage) | PASSED | 34.73 / 32.91 / 36.95 |
| tray bottom | tray-FABRIC_2D_TORUS_X-glm_5_3-sp0-linear | PASSED | 51.29 / 50.91 / 51.69 |
| tray bottom | tray-FABRIC_2D_TORUS_X-glm_5_3-sp0-ring | PASSED | 51.30 / 51.08 / 52.14 |
| tray bottom | **tray-FABRIC_2D_TORUS_X-glm_5_3-sp1-linear** (production stage) | PASSED | 51.27 / 51.12 / 52.20 |
| sub-torus | subtorus-FABRIC_2D_TORUS_X-kimi_k3_1-sp0-linear | PASSED | 34.24 / 32.94 / 34.82 |
| sub-torus | subtorus-FABRIC_2D_TORUS_X-kimi_k3_1-sp0-ring | PASSED | 30.02 / 29.42 / 30.64 |
| sub-torus | subtorus-FABRIC_2D_TORUS_X-kimi_k3_1-sp1-linear | PASSED | 34.13 / 33.01 / 38.00 |
| sub-torus | subtorus-FABRIC_2D_TORUS_X-glm_5_3-sp0-linear | PASSED | 51.16 / 50.75 / 52.60 |
| sub-torus | subtorus-FABRIC_2D_TORUS_X-glm_5_3-sp0-ring | PASSED | 51.31 / 51.00 / 52.53 |
| sub-torus | subtorus-FABRIC_2D_TORUS_X-glm_5_3-sp1-linear | PASSED | 51.39 / 51.08 / 52.89 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-kimi_k3_1-sp0-linear | PASSED | 34.00 / 33.24 / 35.11 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-kimi_k3_1-sp0-ring | PASSED | 29.92 / 29.20 / 30.97 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-kimi_k3_1-sp1-linear | PASSED | 35.03 / 33.69 / 39.14 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-kimi_k3_1-sp1-ring | PASSED | 30.20 / 29.41 / 32.39 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-glm_5_3-sp0-linear | PASSED | 51.23 / 50.95 / 51.59 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-glm_5_3-sp0-ring | PASSED | 51.20 / 50.88 / 51.58 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-glm_5_3-sp1-linear | PASSED | 51.34 / 50.80 / 52.20 |
| sub-torus | subtorus-FABRIC_2D_TORUS_XY-glm_5_3-sp1-ring | PASSED | 51.23 / 50.95 / 51.57 |
| sub-torus | subtorus-FABRIC_2D_TORUS_Y-kimi_k3_1-sp0-linear | PASSED | 33.14 / 31.90 / 34.72 |
| sub-torus | subtorus-FABRIC_2D_TORUS_Y-kimi_k3_1-sp1-linear | PASSED | 35.30 / 33.51 / 39.23 |
| sub-torus | subtorus-FABRIC_2D_TORUS_Y-kimi_k3_1-sp1-ring | PASSED | 30.05 / 29.27 / 32.07 |
| sub-torus | subtorus-FABRIC_2D_TORUS_Y-glm_5_3-sp0-linear | PASSED | 51.21 / 50.99 / 52.05 |
| sub-torus | subtorus-FABRIC_2D_TORUS_Y-glm_5_3-sp1-linear | PASSED | 51.52 / 51.04 / 52.60 |
| sub-torus | subtorus-FABRIC_2D_TORUS_Y-glm_5_3-sp1-ring | PASSED | 51.35 / 51.17 / 52.15 |

## Table 2: op refusals, `test_galaxy_4x4_ring_refused`

| run | case id | result | error raised |
|---|---|---|---|
| tray top | tray-FABRIC_2D-kimi_k3_1-sp0-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |
| tray top | tray-FABRIC_2D-kimi_k3_1-sp1-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |
| tray top | tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp1-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |
| tray bottom | tray-FABRIC_2D-kimi_k3_1-sp0-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |
| tray bottom | tray-FABRIC_2D-kimi_k3_1-sp1-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |
| tray bottom | tray-FABRIC_2D_TORUS_X-kimi_k3_1-sp1-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |
| sub-torus | subtorus-FABRIC_2D_TORUS_X-kimi_k3_1-sp1-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |
| sub-torus | subtorus-FABRIC_2D_TORUS_Y-kimi_k3_1-sp0-ring | PASSED | `ValueError: topology=Ring needs a fabric that wraps the TP axis` |

## Table 3: the layer's 4x4 cases, fused stem

`test_sparse_mla_chunked_4x4_fabrics` with `DS_INDEXER_FUSED=1`; index cache = the indexer key cache, output = the
layer output, both PCC against the CPU reference. Run 2: `../run2/README.md`, fused column.

| case id | fused | index-cache / output PCC | run 2 fused | change |
|---|---|---|---|---|
| kimi_k3_1-4x4-tray-fabric_2d-sp0 | PASSED | 0.999933 / 0.997768 | 0.999933 / 0.997768 | same |
| kimi_k3_1-4x4-tray-fabric_2d-sp1 | PASSED | 0.999933 / 0.997768 | 0.999933 / 0.997768 | same |
| kimi_k3_1-4x4-tray-torus_x-sp0 | PASSED | 0.999934 / 0.997764 | 0.999934 / 0.997764 | same |
| kimi_k3_1-4x4-tray-torus_x-sp1 | PASSED | 0.999933 / 0.997768 | 0.999933 / 0.997768 | same |
| kimi_k3_1-4x4-subtorus-fabric_2d-sp0 | PASSED | 0.999933 / 0.997768 | 0.999933 / 0.997768 | same |
| kimi_k3_1-4x4-subtorus-fabric_2d-sp1 | PASSED | 0.999933 / 0.997768 | 0.999933 / 0.997768 | same |
| kimi_k3_1-4x4-subtorus-torus_x-sp0 | PASSED | 0.999934 / 0.997764 | 0.999934 / 0.997764 | same |
| kimi_k3_1-4x4-subtorus-torus_x-sp1 | PASSED | 0.999933 / 0.997768 | 0.999933 / 0.997768 | same |
| kimi_k3_1-4x4-subtorus-torus_y-sp0 | PASSED | 0.999933 / 0.997768 | 0.999933 / 0.997768 | same |
| kimi_k3_1-4x4-subtorus-torus_y-sp1 | PASSED | 0.999934 / 0.997764 | 0.999934 / 0.997764 | same |
| kimi_k3_1-4x4-subtorus-torus_xy-sp0 | PASSED | 0.999934 / 0.997764 | 0.999934 / 0.997764 | same |
| kimi_k3_1-4x4-subtorus-torus_xy-sp1 | PASSED | 0.999934 / 0.997764 | 0.999934 / 0.997764 | same |
| glm_5_3-4x4-tray-fabric_2d-sp0 | PASSED | 0.999923 / 0.995089 | 0.999923 / 0.995089 | same |
| glm_5_3-4x4-tray-fabric_2d-sp1 | PASSED | 0.999923 / 0.995089 | 0.999923 / 0.995089 | same |
| glm_5_3-4x4-tray-torus_x-sp0 | PASSED | 0.999924 / 0.995087 | 0.999924 / 0.995087 | same |
| glm_5_3-4x4-tray-torus_x-sp1 | PASSED | 0.999923 / 0.995089 | 0.999923 / 0.995089 | same |
| glm_5_3-4x4-subtorus-fabric_2d-sp0 | PASSED | 0.999923 / 0.995089 | 0.999923 / 0.995089 | same |
| glm_5_3-4x4-subtorus-fabric_2d-sp1 | PASSED | 0.999923 / 0.995089 | 0.999923 / 0.995089 | same |
| glm_5_3-4x4-subtorus-torus_x-sp0 | PASSED | 0.999924 / 0.995087 | 0.999924 / 0.995087 | same |
| glm_5_3-4x4-subtorus-torus_x-sp1 | PASSED | 0.999923 / 0.995089 | 0.999923 / 0.995089 | same |
| glm_5_3-4x4-subtorus-torus_y-sp0 | PASSED | 0.999923 / 0.995089 | 0.999923 / 0.995089 | same |
| glm_5_3-4x4-subtorus-torus_y-sp1 | PASSED | 0.999924 / 0.995087 | 0.999924 / 0.995087 | same |
| glm_5_3-4x4-subtorus-torus_xy-sp0 | PASSED | 0.999924 / 0.995087 | 0.999924 / 0.995087 | same |
| glm_5_3-4x4-subtorus-torus_xy-sp1 | PASSED | 0.999924 / 0.995087 | 0.999924 / 0.995087 | same |

## Failures

None.

## Box

No resets and nothing else done to the box. The job blocked in-container resets (a `tt-smi` shim; `tt-smi -s` passes
through) and would have stopped on a hang; none occurred. UMD logged `AICLK settled at 1337 MHz, within 5% of the
requested 1350 MHz` three times, at device opens.

## Files

- `logs/op_tray_{top,bottom}.log`: step 1 (the two halves ran in parallel); `logs/op_subtorus_top.log`: step 2.
- `logs/layer_tray_top_kimi_k3_1_fused.log`, `logs/layer_tray_bottom_glm_5_3_fused.log` (parallel),
  `logs/layer_subtorus_fused.log`: step 3.
- `logs/exit_codes.txt`, `logs/gen_binding.log` and the generated device map.
