# Fused indexer stem in the sparse MLA layer on Galaxy 4x4 (PR #67936)

Host: bh-glx-110-a09u08, Blackhole Galaxy, 32 chips. Tested SHA: d8818047b09. Date: 2026-12-02.

Slurm job 250623, in the tt-sbatch dev container. The build is of a shallow clone of this branch at the same SHA, built
with `--disable-profiler` and without ccache: the build nodes were nearly out of disk, and these tests do not use the
device profiler. Every run had `TT_METAL_OPERATION_TIMEOUT_SECONDS=60` and the `timeout` wrapper from GALAXY_TEST.md.
The device map (`logs/pipeline_prefill_request_intragalaxy_2rank_4x4_sp1.bh-glx-110-a09u08.yaml`) was generated at the
start of the job, on the idle Galaxy.

## Summary

| run | chain | fused |
|---|---|---|
| tray top, Kimi K3.1 (4 cases) | 3 passed, 1 failed | 3 passed, 1 failed |
| tray bottom, GLM-5.3 (4 cases) | 4 passed | 4 passed |
| sub-torus, both models (16 cases) | 12 passed, 4 failed | 12 passed, 4 failed |
| total (24 cases) | 19 passed, 5 failed, 0 skipped | 19 passed, 5 failed, 0 skipped |

- The same 5 cases fail with both stems, with the same error, in Kimi K3.1's output gate: a layer op outside the
  indexer (see Failures). The fused stem adds no failure.
- Stem lines: every `indexer stem:` line (all `key_only False`) says `_fused_stem` in the fused logs and `_chain_stem` in
  the chain logs, in all 24 cases.
- "do not merge" lines: 0 in every log.
- No skips, no hangs, no timeouts.

## Per case

PCC lines from `run_sparse_mla_chunked_case`: index cache = the indexer key cache, output = the layer output, both
against the CPU reference.

| case id | chain | fused | chain index-cache / output PCC | fused index-cache / output PCC |
|---|---|---|---|---|
| kimi_k3_1-4x4-tray-fabric_2d-sp0 | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 |
| kimi_k3_1-4x4-tray-fabric_2d-sp1 | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 |
| kimi_k3_1-4x4-tray-torus_x-sp0 | FAILED | FAILED | - | - |
| kimi_k3_1-4x4-tray-torus_x-sp1 | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 |
| glm_5_3-4x4-tray-fabric_2d-sp0 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-tray-fabric_2d-sp1 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-tray-torus_x-sp0 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-tray-torus_x-sp1 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| kimi_k3_1-4x4-subtorus-fabric_2d-sp0 | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 |
| kimi_k3_1-4x4-subtorus-fabric_2d-sp1 | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 |
| kimi_k3_1-4x4-subtorus-torus_x-sp0 | FAILED | FAILED | - | - |
| kimi_k3_1-4x4-subtorus-torus_x-sp1 | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 |
| kimi_k3_1-4x4-subtorus-torus_y-sp0 | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 |
| kimi_k3_1-4x4-subtorus-torus_y-sp1 | FAILED | FAILED | - | - |
| kimi_k3_1-4x4-subtorus-torus_xy-sp0 | FAILED | FAILED | - | - |
| kimi_k3_1-4x4-subtorus-torus_xy-sp1 | FAILED | FAILED | - | - |
| glm_5_3-4x4-subtorus-fabric_2d-sp0 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-subtorus-fabric_2d-sp1 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-subtorus-torus_x-sp0 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-subtorus-torus_x-sp1 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-subtorus-torus_y-sp0 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-subtorus-torus_y-sp1 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-subtorus-torus_xy-sp0 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |
| glm_5_3-4x4-subtorus-torus_xy-sp1 | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 |

- Every passing case reports the same PCC per model and stem: carve, fabric and SP axis do not change the numbers.
- Fused is above chain in every passing case: index cache +0.000012 (K3.1) / +0.000025 (GLM-5.3), output +0.000244 /
  +0.000272. The same as the 8x4 run's chunked cases.

## Failures

All five: **both stems fail the same case**, a gap in a layer op outside the fused indexer.

| case id | first error line (chain and fused identical) |
|---|---|
| kimi_k3_1-4x4-tray-torus_x-sp0 | `TT_FATAL: all_gather_minimal_matmul_async: Fabric2D Linear needs the line's far end routed along the line; this axis wraps, so use Ring` |
| kimi_k3_1-4x4-subtorus-torus_x-sp0 | same |
| kimi_k3_1-4x4-subtorus-torus_y-sp1 | same |
| kimi_k3_1-4x4-subtorus-torus_xy-sp0 | same |
| kimi_k3_1-4x4-subtorus-torus_xy-sp1 | same |

- The op is Kimi K3's output gate: `TtMLA._output_gate` (`models/demos/deepseek_v3_d_p/tt/mla/mla.py:2082`) fuses the
  TP all-gather into g_proj with `all_gather_minimal_matmul_async`. GLM-5.3 has no output gate and passes every case.
- It fails exactly when the TP axis wraps: SP on axis 0 puts TP on the X axis, which wraps under TORUS_X and TORUS_XY;
  SP on axis 1 puts TP on Y, which wraps under TORUS_Y and TORUS_XY. Every K3.1 case whose TP axis does not wrap passes.
  The gate's setup (`mla.py:2029`) takes its topology from
  `ttnn.get_usable_topology(self.g_proj_weight, self.tp_ccl_topology, self.tp_axis)`, which gives Linear here although
  the axis wraps, and the op rejects Linear on a wrapping axis. Why it gives Linear (the layer's `tp_ccl_topology` or
  the helper) was not traced: this run does not change the layer.
- The indexer ran before the failure in each case (its `indexer stem:` line is logged), and the test fails at the
  gate, before any PCC is computed.

## Box

No resets. GALAXY_TEST.md resets with `tt-smi -r` after a hang; on these tt-sbatch Galaxies a reset inside the job
container leaves the node undiscoverable, so the job blocked resets and would have stopped on a hang instead. None
occurred.

## Files

- `logs/tray_{top_kimi_k3_1,bottom_glm_5_3}_{chain,fused}.log`: step 1 (the two halves ran in parallel).
- `logs/subtorus_{chain,fused}.log`: step 2.
- `logs/exit_codes.txt`, `logs/gen_binding.log` and the generated device map.
