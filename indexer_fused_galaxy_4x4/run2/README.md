# Fused indexer stem in the sparse MLA layer on Galaxy 4x4, run 2: per-axis topology (PR #67936)

Host: bh-glx-110-a08u14, Blackhole Galaxy, 32 chips. Tested SHA: ab8509695cc (contains 9dc6d6ec9f6). Date: 2026-12-02.

Slurm job 250779, in the tt-sbatch dev container. Build: the same as run 1, a shallow clone of this branch built with
`--disable-profiler` and without ccache (the build nodes were nearly out of disk). Between run 1's d8818047b09 and
ab8509695cc only `test_sparse_mla.py` (3 lines: the 4x4 fabric cases pass `per_axis_topology(fabric_config)` to the
layer) and GALAXY_TEST.md changed, so run 1's build was reused, with the clone's sources moved to ab8509695cc. Every run
had `TT_METAL_OPERATION_TIMEOUT_SECONDS=60` and the `timeout` wrapper from GALAXY_TEST.md. The device map was
generated at the start of the job on the idle Galaxy.

## Summary

| run | chain | fused |
|---|---|---|
| tray top, Kimi K3.1 (4 cases) | 4 passed | 4 passed |
| tray bottom, GLM-5.3 (4 cases) | 4 passed | 4 passed |
| sub-torus, both models (16 cases) | 16 passed | 16 passed |
| total (24 cases) | 24 passed, 0 failed, 0 skipped | 24 passed, 0 failed, 0 skipped |

- Run 1's 5 failures (Kimi K3.1 with TP Ring, in the output gate's `all_gather_minimal_matmul_async`) all pass now,
  with both stems. Every case that passed in run 1 still passes.
- Stem lines: every `indexer stem:` line (all `key_only False`) says `_fused_stem` in the fused logs and
  `_chain_stem` in the chain logs, in all 24 cases.
- "do not merge" lines: 0 in every log.
- No skips, no hangs, no timeouts, no resets.
- The fabric derived the topologies of the table below in every case (`axis topologies derived as Y=... X=...` in the
  logs: Y is axis 0, X is axis 1).

## Per case

PCC lines from `run_sparse_mla_chunked_case`: index cache = the indexer key cache, output = the layer output, both
against the CPU reference. SP / TP: the topology the test hands the layer on the SP and the TP axis.

| case id | SP / TP | chain | fused | chain index-cache / output PCC | fused index-cache / output PCC | vs run 1 |
|---|---|---|---|---|---|---|
| kimi_k3_1-4x4-tray-fabric_2d-sp0 | Linear / Linear | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 | same PCC |
| kimi_k3_1-4x4-tray-fabric_2d-sp1 | Linear / Linear | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 | same PCC |
| kimi_k3_1-4x4-tray-torus_x-sp0 | Linear / Ring | PASSED | PASSED | 0.999922 / 0.997524 | 0.999934 / 0.997764 | failed in run 1 (output gate), passes now |
| kimi_k3_1-4x4-tray-torus_x-sp1 | Ring / Linear | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 | same PCC |
| glm_5_3-4x4-tray-fabric_2d-sp0 | Linear / Linear | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 | same PCC |
| glm_5_3-4x4-tray-fabric_2d-sp1 | Linear / Linear | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 | same PCC |
| glm_5_3-4x4-tray-torus_x-sp0 | Linear / Ring | PASSED | PASSED | 0.999898 / 0.994824 | 0.999924 / 0.995087 | passed; output PCC chain +0.000007, fused -0.000002 |
| glm_5_3-4x4-tray-torus_x-sp1 | Ring / Linear | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 | same PCC |
| kimi_k3_1-4x4-subtorus-fabric_2d-sp0 | Linear / Linear | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 | same PCC |
| kimi_k3_1-4x4-subtorus-fabric_2d-sp1 | Linear / Linear | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 | same PCC |
| kimi_k3_1-4x4-subtorus-torus_x-sp0 | Linear / Ring | PASSED | PASSED | 0.999922 / 0.997524 | 0.999934 / 0.997764 | failed in run 1 (output gate), passes now |
| kimi_k3_1-4x4-subtorus-torus_x-sp1 | Ring / Linear | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 | same PCC |
| kimi_k3_1-4x4-subtorus-torus_y-sp0 | Ring / Linear | PASSED | PASSED | 0.999921 / 0.997524 | 0.999933 / 0.997768 | same PCC |
| kimi_k3_1-4x4-subtorus-torus_y-sp1 | Linear / Ring | PASSED | PASSED | 0.999922 / 0.997524 | 0.999934 / 0.997764 | failed in run 1 (output gate), passes now |
| kimi_k3_1-4x4-subtorus-torus_xy-sp0 | Ring / Ring | PASSED | PASSED | 0.999922 / 0.997524 | 0.999934 / 0.997764 | failed in run 1 (output gate), passes now |
| kimi_k3_1-4x4-subtorus-torus_xy-sp1 | Ring / Ring | PASSED | PASSED | 0.999922 / 0.997524 | 0.999934 / 0.997764 | failed in run 1 (output gate), passes now |
| glm_5_3-4x4-subtorus-fabric_2d-sp0 | Linear / Linear | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 | same PCC |
| glm_5_3-4x4-subtorus-fabric_2d-sp1 | Linear / Linear | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 | same PCC |
| glm_5_3-4x4-subtorus-torus_x-sp0 | Linear / Ring | PASSED | PASSED | 0.999898 / 0.994824 | 0.999924 / 0.995087 | passed; output PCC chain +0.000007, fused -0.000002 |
| glm_5_3-4x4-subtorus-torus_x-sp1 | Ring / Linear | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 | same PCC |
| glm_5_3-4x4-subtorus-torus_y-sp0 | Ring / Linear | PASSED | PASSED | 0.999898 / 0.994817 | 0.999923 / 0.995089 | same PCC |
| glm_5_3-4x4-subtorus-torus_y-sp1 | Linear / Ring | PASSED | PASSED | 0.999898 / 0.994824 | 0.999924 / 0.995087 | passed; output PCC chain +0.000007, fused -0.000002 |
| glm_5_3-4x4-subtorus-torus_xy-sp0 | Ring / Ring | PASSED | PASSED | 0.999898 / 0.994824 | 0.999924 / 0.995087 | passed; output PCC chain +0.000007, fused -0.000002 |
| glm_5_3-4x4-subtorus-torus_xy-sp1 | Ring / Ring | PASSED | PASSED | 0.999898 / 0.994824 | 0.999924 / 0.995087 | passed; output PCC chain +0.000007, fused -0.000002 |

- FABRIC_2D cases, and every case whose TP axis is Linear: the same PCC as run 1 to 6 digits, chain and fused.
- TP Ring cases: the index cache is the same within 0.000001; the layer output moves by +0.000007 (chain) and
  -0.000002 (fused) on GLM-5.3, and K3.1's fused output reads 0.997764 against 0.997768 with TP Linear. The other
  ops' TP collectives now run Ring and reduce in a different order.
- Fused stays above chain in every case: index cache +0.000012 (K3.1) / +0.000025-0.000026 (GLM-5.3), output +0.000240 to
  +0.000272.

## Failures

None.

## Box

No resets.

## Files

- `logs/tray_{top_kimi_k3_1,bottom_glm_5_3}_{chain,fused}.log`: step 1 (the two halves ran in parallel).
- `logs/subtorus_{chain,fused}.log`: step 2.
- `logs/exit_codes.txt`, `logs/gen_binding.log` and the generated device map.
- Run 1: `../README.md` and `../logs/`, unchanged.
