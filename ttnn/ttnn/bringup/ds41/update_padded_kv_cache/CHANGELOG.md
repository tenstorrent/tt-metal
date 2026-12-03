# ttnn.bringup.ds41.update_padded_kv_cache

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/update_padded_kv_cache` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`
- Entered as: a copy to extend
- Python: `ttnn.bringup.ds41.*` (was `ttnn.bringup.*`)
- Made for: deepseek_v41_flash_d_p DS.2

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_update_padded_kv_cache`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on.
- Why: the symptom it fixes or the feature it adds.
- Needed by: deepseek_v41_flash_d_p <task>
- Files: <paths inside this folder>
-->

### Moved from the legacy flat fork (DS.2)
- What: copy of `ttnn/ttnn/bringup/update_padded_kv_cache` (fork_op.py --from), the legacy folder and its bind
  deleted. Nothing removed: DS41 calls both forms (scalar: ratio-1 window caches; tensor: compressed caches, with the
  input row window on packed chunks); the rope / scales inputs it never passes are upstream's split-latent and
  scaled-fp8 paths, interleaved with the copy path in the kernels' compile-time args (left for a later cleanup).
- Why: OWNER 2026-12-03, every custom op of DS41 in ttnn/ttnn/bringup/ds41 (DS.1 B1).
- Needed by: deepseek_v41_flash_d_p DS.2
- Files: the whole folder (mechanical renames); history before the move: git log of ttnn/ttnn/bringup/update_padded_kv_cache.
