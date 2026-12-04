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
