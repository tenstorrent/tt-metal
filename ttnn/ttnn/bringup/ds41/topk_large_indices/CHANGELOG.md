# ttnn.bringup.ds41.topk_large_indices

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/topk_large_indices` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`
- Entered as: a copy to extend
- Python: `ttnn.bringup.ds41.*` (was `ttnn.bringup.*`)
- Made for: deepseek_v41_flash_d_p DS.2

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_topk_large_indices`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on.
- Why: the symptom it fixes or the feature it adds.
- Needed by: deepseek_v41_flash_d_p <task>
- Files: <paths inside this folder>
-->

### Moved from the legacy flat fork (DS.2)
- What: copy of `ttnn/ttnn/bringup/topk_large_indices` (fork_op.py --from), the legacy folder and its bind deleted.
  Nothing removed: the options deepseek_v41_flash_d_p does not pass (valid_length_tensor, valid_length_offset,
  subdevice_id, valid_end_tensor, dram_read_noc) are the stock op's own, kept so the copy stays diffable to main's op.
  tests/cases.py and tests/source_baseline.json carried as they were (DS41's cases only).
- Why: OWNER 2026-12-03, every custom op of DS41 in ttnn/ttnn/bringup/ds41 (DS.1 B1).
- Needed by: deepseek_v41_flash_d_p DS.2
- Files: the whole folder (mechanical renames); history before the move: git log of ttnn/ttnn/bringup/topk_large_indices.
