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

### Diagnostic phase timers (IZ.1)
- What: `device/kernels/indexer_score_zones.hpp` (new): per-phase wall-clock cycle sums a RISC (compute: matmul passes,
  relu pack, matmul / mul mode sets, gate MAC, mask, block max, untilize, key / q waits, loop, unit count; reader: ring
  gate, cb_k reserve, DRAM read, multicast send wait / send / receive, fused start, loop; writer: strip, row writes),
  emitted once at each kernel's end as device-profiler timestamped data `IZ-<phase>`. Scopes added in
  compute_indexer_score.cpp, reader_indexer_score.cpp, writer_indexer_score.cpp. The ring factory adds the define
  `INDEXER_SCORE_ZONES` to the three kernels only when env `DS41_INDEXER_SCORE_ZONES=1` (diagnostic; read when the
  program is built), and the timers compile only under the device profiler (`PROFILE_KERNEL`). Off by default: the
  macros expand to nothing, the default program unchanged.
- Why: IZ.1 (overseer, deepseek_v41_flash_d_p): where the score's 22 ms a chunk at 1M goes inside the kernel. A
  per-tile DeviceZoneScopedN would overflow the profiler's 125-zone L1 buffer (~1500 score tiles a core at 1M).
- Default path check: `check_block_max_compute` on the 8x4 held mesh (model test wrapper
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_fork_check.py): 2 passed, scores and block maxes exact on 32
  chips.
- Measured (results/IZ.1_report.md): ~6900-7000 cycles a score tile; math: qk matmul 58 %, gate MAC 19 %, mode sets
  7.4 %, block max 7 % (1M); timers cost +1.3..+1.8 % of the span.
- Files: device/kernels/indexer_score_zones.hpp, device/kernels/{compute,reader,writer}_indexer_score.cpp,
  device/ring_indexer_score_dsa_program_factory.cpp.
