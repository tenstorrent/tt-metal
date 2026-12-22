# ttnn.bringup.ds41.gather_engine

- Origin: moved from the legacy flat fork `ttnn/ttnn/bringup/gather_engine_ttnn` (a new op of DS41's GE.1; the legacy folder and its bind deleted) @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_gather_engine`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### KC.1 (OT.1's fix): derive entry kind 3, the tails to the segment's end
- What: engine_derive.cpp: a derived entry of kind 3 (`D_TAIL_END`) reads its header segment's actual_end too and
  ends the tails at `hi = ceil(e / C) M`, `e = min(start + C, (actual_end / mul) mul)` (`mul`: the KV block, so `e` is
  the model's SegRun.run_end under PREFILL_END=cap); for the start value (SEG_VALUE: a single request) it is kind 2.
  Kinds 1 and 2 unchanged (same words, same bytes); the template's descriptor format unchanged (kind and `mul` words).
- Why: a packed segment near its slot's capacity (522240 + 2048 in a 524288 slot, chunk 8192) asked for 65 periods
  of a 64-period slab (`(c + 1 + (start % C > 0)) M`); the rows past the segment's end are never read. The host side
  (tt/history_gather.chunk_periods, gather_hide, sparse_attention._compressed) uses the same end.
- Needed by: deepseek_v41_flash_d_p KC.1 (results/OT.1_report.md "The fix"; tt/gather_hide._e_init).
- Tests: the model's tests/packed/test_served_isolation.py segment-end case (shipped end vs stock end, byte-equal),
  tests/packed/test_long_golden_packed_l02.py (the 512k case). A JIT kernel: no rebuild.
- Files: device/kernels/engine_derive.cpp, README.md.

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: Nothing: both programs are DS41's.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/gather_engine_ttnn`.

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
  device/*_program_factory.cpp, gather_engine.{hpp,cpp}, gather_engine_nanobind.cpp, tests/unit/.

### DT.1: DERIVE kind (the table derived on the device from a template and the chunk header)
- What: a third plan kind (`gather_engine_plan(2, ...)`, EngineKind::DERIVE; kernel device/kernels/engine_derive.cpp):
  one core a chip, one program for the mesh, io `[table, template, (header)]`, values `[header byte offset, start]`.
  It copies the template's table rows and rewrites each derived entry's `[lo, hi)` from its segment's actual_start in
  the chunk header (or the start value), clears empty entries and recomputes the piece's `[a, b)`. New behaviour only
  in the new kind: ENGINE and SIGNAL unchanged (same kernels, args and program keys).
- Why: OWNER 2026-12-04 serving rule (no host-side per-chunk derivation of tables): the model's table was rebuilt in
  Python and written every chunk.
- Needed by: deepseek_v41_flash_d_p DT.1 (GATHER_TABLE_SOURCE=device; tt/gather_engine.Engine.write_table_derived).
- Tests: tests/unit/test_gather_table_derive.py (the model's tests/test_gather_table_derive.py): 24 random tables
  (single and header, inline and alone) equal to the host's on 32 chips, 0 builds after warm-up. Regression of the
  existing kinds (the model's tests/packed/test_gather_engine_op.py with GE_PLACES=col11, tests/test_single_gather_op.py):
  2 passed, as before (bytes vs the host on every chip).
- Files: device/kernels/engine_derive.cpp, device/gather_engine_device_operation_types.hpp,
  device/gather_engine_device_operation.cpp, device/gather_engine_program_factory.cpp, gather_engine.cpp,
  gather_engine_nanobind.cpp, README.md, tests/unit/test_gather_table_derive.py.
