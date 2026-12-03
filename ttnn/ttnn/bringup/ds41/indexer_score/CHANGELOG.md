# ttnn.bringup.ds41.indexer_score

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/indexer_score` (it stays for glm53 and hy4); `ring_indexer_score_dsa` is this copy's `ring_indexer_score` @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_indexer_score`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The non-ring `indexer_score_dsa` and `indexer_score_msa` entry points (API + bindings) and their unit tests (fp32_dest, key_stride), other models' cases, tests/source.yaml and its baseline (every carried source test used the non-ring frontend). The model's doc probes of this op (packed_glued, packed_onecall, owned_keys) are deleted: the copy always has lane_ranges / lane_rows / keys_gathered and 8 buffers. Left: the non-ring program factory (the device op's variant still selects it when there is no fused ring) and the tensor-start / index-cache arms (a later cleanup).
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/indexer_score`.
