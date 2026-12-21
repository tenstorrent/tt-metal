# ttnn.bringup.ds41.chunk_program

- Origin: moved from the legacy flat fork `ttnn/ttnn/bringup/chunk_program_ttnn` (a DS41-made op; the legacy folder and its bind deleted) @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_chunk_program`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: Nothing in the code: CU.2 / CU.3 already removed what DS41 does not use (derive.cpp ALIGN_ROWS 0 is gone, a static_assert keeps it out).
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/chunk_program_ttnn`.

### OP.1: mesh_program (one program for the mesh instead of one a chip)
- What: option `mesh_program` (keyword, default False: a program a chip, as before; in the program key). True: the
  per-chip programs (gather_engine ENGINE; chunk_program OWNED_SEND / DERIVE; every layer_send kind) merged into as
  few mesh rectangles as merge by `../common/mesh_program.hpp` (main's `ttnn::merge_per_device_program_descriptors`:
  the words that differ by chip - chip index, peers, fabric connection - become per-device runtime args). A rectangle
  merges only when every chip has the same patch slots and no slot lies in a per-device field; chips that differ in
  structure (layer_send GLUED's first / last chip: defines) keep rectangles of their own. Kernels unchanged; every core
  gets the args it got as its own chip's program. Build statistics: `ttnn.bringup.ds41.mesh_program_stats()`.
- Why: EG.1 / DS41-497: 32 per-chip programs cost 2-3x a one-program launch on the host (owned send 122-145 us,
  engine region 115-184, derive 167-195, layer_send 69-109 a call).
- Needed by: deepseek_v41_flash_d_p OP.1 (FABRIC_PROGRAMS=mesh, tt/settings.fabric_mesh).
- Tests: tests/unit/test_*mesh_program.py (the model's byte tests with FABRIC_PROGRAMS=mesh, builds checked merged).
- Files: ../common/mesh_program.hpp, device/*_device_operation_types.hpp, device/*_device_operation.{hpp,cpp},
  device/*_program_factory.cpp, chunk_program.{hpp,cpp}, chunk_program_nanobind.cpp, tests/unit/.

### SR.1: page_multi on a core grid (optional consts grid x, grid y)
- What: PAGE_MULTI plan consts may end with `(grid x, grid y)` (x y = cores): the program runs on that rectangle from
  (0, 0), core c at (c % x, c / x), the pages split over c as before, and the segments' args `[src, dst, s0, d0, n] x
  segments` are common runtime args (src / dst as common buffer bindings; page_multi.cpp compile-time flag COMMON at
  index 4, the accessors from 5). Without them (4 consts): the row of `cores` from (0, 0) and per-core args as before
  (COMMON 0).
- Measured: with per-core args on ~120 cores the copy cost ~1.9 ms of host a 4x2k chunk at 131072 (wall - device vs
  the 16-bit path); with common args the wall is below the 16-bit path's in every cell.
- Why: deepseek_v41_flash_d_p SR.1 (OWNER 2026-12-21): under COMPRESS_KV_SERVED=bfp4_rows the gather's record copy of
  the served records (RG.1, page_copy_many) ran on page_copy's 4 cores: 3.99 ms device a 4x2k chunk at 1M (3 calls,
  1.33 ms each) where the 16-bit path's pack of the same rows (ckv_bfp4_rows_targets, the data-movement grid) cost
  1.43 ms, and the gather engine's drain grew 0.58 -> 2.28 ms. On the data-movement grid: 0.82 ms (0.27 a call).
- Needed by: deepseek_v41_flash_d_p SR.1 (tt/page_copy.page_copy_many ``grid``, tt/history_gather._copy_records).
- Tests: the model's tests/test_compress_kv_served.py test_owned_gather_served / test_engine_gather_served (record and
  history buffers == the bf16 pack's on 32 chips; sources at nonzero slots and layer rows of one slab). No fork suite
  run (owner: none on the 8x4).
- Core map: data movement only (no matmul, agent rule 18): every core of the grid it is given (tt/cores.dm_grid: the
  whole compute grid, a gather-hide region's compute sub-device inside one).
- Files: device/chunk_program_program_factory.cpp, device/kernels/page_multi.cpp, README.md.
