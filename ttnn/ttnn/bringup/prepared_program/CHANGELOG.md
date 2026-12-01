# prepared_program (ttnn.bringup.prepare_program / run_prepared; Python ttnn.bringup.prepared_program.generic_op)

- Source: ttnn/ttnn/bringup/prepared_program on mstaletovic/combine-lean-sender-llk @ 856d97d5864 (Milos Staletovic;
  added in d95eb046e13, changed in c6c1888efba), carried as is with Marko's MoE block (2026-10-27).
- New op, no TTNN source on this tree. Uses only the descriptor-era cache-hit hook every factory has
  (`override_runtime_arguments`, ttnn/api/ttnn/mesh_device_operation_adapter.hpp) and generic_op's
  `compute_program_descriptor_hash`; it does NOT need Marko's by-reference generic_op change (1bc1002c13d), which is
  not carried (owner decision D9, reports/moe_block_decisions_2026-10-27.md).

## Changes

imported, unchanged (C++ and Python as on 856d97d5864). The registration in `bringup_nanobind.cpp` sits after the
fork_op.py markers (a new op, not a fork), as on Marko's branch.

### Carried for DeepSeek-V4.1's MoE block A/B (2026-10-27)
- What: the folder, its two lines in `ttnn/ttnn/bringup/bringup_nanobind.cpp`, README.md, this file, the INDEX.md
  entry. No behaviour change: no existing caller.
- Why: Marko's token-split exchange (`models/demos/deepseek_v3_d_p/tt/moe/tt_k3_token_split_moe.py`) imports
  `ttnn.bringup.prepared_program.generic_op` at module load; the MoE block's fused head and fused tail call
  `prepare_program` / `run_prepared` directly.
- Needed by: deepseek_v41_flash_d_p, MOE_IMPL=block (models/demos/deepseek_v41_flash_d_p/tt/MOE_BLOCK.md)
- Files: all

### value_slots: per-run plain runtime args (2026-10-29)
- What: `prepare_program(desc, io, value_slots=[(kernel, arg)])` / `run_prepared(p, io, values=[...])`: the named
  runtime arg of a kernel, on every core that has it, is patched from the run's values on every call (create_descriptor
  and override_runtime_arguments); a value slot is never matched to an io address; the cache key hashes a marker for
  it instead of its value. `PreparedProgram.n_values`. Default (no value slots): the old behaviour and the old cache
  key (the hash walk is unchanged when no slot is named).
- Why: ttnn.bringup.ckv_bfp4's writer takes row0 (the table row it writes at), which changes every call; without a
  value slot each call needed a new descriptor (DS41-135: 1.33 ms host a call on 8x4).
- Needed by: deepseek_v41_flash_d_p P.7 (CKV_BFP4_PREPARED)
- Files: prepared_program.hpp, prepared_program.cpp, prepared_program_nanobind.cpp,
  device/prepared_program_device_operation.hpp, device/prepared_program_device_operation.cpp, README.md
- Tests: ckv_bfp4_ttnn/tests/unit/test_ckv_bfp4.py::test_ckv_bfp4_prepared (value slot, moved tensors, byte-equal to
  generic_op). The option-off regression (tests/test_prepared_program.py) has only 2x2 cases: skipped on the 8x4
  Galaxy (2 skipped, as before); the option-off users (fabric_reduce_scatter prepared, TailA2A prepared) run in the
  model's ladder.

### value_slots on common runtime args (deepseek_v41_flash_d_p MB.4, 2026-11-21)
- What: a value slot whose runtime-arg index has bit 31 set (`(kernel, 0x80000000 | i)`) names common runtime arg i of
  the kernel: written from the run's values once a kernel a mesh program (create_descriptor and
  override_runtime_arguments), never matched to an io address, its marker (3, slot) hashed instead of its value. New
  `CommonValPatch` / `Prepared::cval`; patch_count includes them. Default (no such slot): the old programs, patches and
  cache key (the hash walk adds nothing when no common value slot is named).
- Why: ttnn.bringup.ckv_bfp4_rows takes three per-run values on every core; as per-core value slots on 110 cores x 32
  chips one call cost 0.31 ms host in run_prepared alone (8x4, tests/perf/test_ckv_rows_host.py in
  deepseek_v41_flash_d_p), more than the slice + tilize + ckv_bfp4 it replaces (0.18 ms). Common args: one word a
  kernel a chip.
- Needed by: deepseek_v41_flash_d_p MB.4
- Files: prepared_program.hpp, prepared_program.cpp, prepared_program_nanobind.cpp,
  device/prepared_program_device_operation.cpp, README.md
- Tests: ckv_bfp4_ttnn/tests/unit/test_ckv_bfp4_rows.py (common value slots, moved values across 4 calls on one
  prepared program, byte-exact). The option-off regression (tests/test_prepared_program.py) has 2x2 cases only
  (skipped on the 8x4); the option-off users (ckv_bfp4 prepared, page copies, fabric_reduce_scatter, TailA2A) run in
  MB.4's ladder and no-rebuild check.

### common value slots (2026-11-21)
- What: `prepare_program(desc, io, value_slots=[(kernel, 1 << 31 | i)])`: a runtime-arg index with bit 31 set names
  COMMON runtime arg i of that kernel as a per-run value (ValueSlot.common; Prepared.cval): written once a program
  (create_descriptor / override_runtime_arguments: GetCommonRuntimeArgs), never matched to an io address, a marker in
  the cache key instead of its value. Per-core value slots and a prepare without common slots: unchanged (the same
  cache key and patches).
- Why: deepseek_v41_flash_d_p PB.9X: a whole-grid program whose per-run values are the same on every core
  (ttnn.bringup.unpack_fp8_rows) paid one patch a core a chip (~0.33 ms of host a call on the 8x4).
- Tests: ../fp8_rows_ttnn/tests/unit/test_unpack_fp8_rows.py::test_unpack_fp8_rows_common_values (a caller's bytes
  equal to the per-core form); this op has no unit tests of its own (README).
- Needed by: deepseek_v41_flash_d_p PB.9X (ttnn.bringup.unpack_fp8_rows common_values)
- Files: prepared_program.hpp, prepared_program.cpp, device/prepared_program_device_operation.cpp,
  prepared_program_nanobind.cpp, README.md

### RETIRED (2026-12-01, deepseek_v41_flash_d_p P1.8)
- What: the C++ op (prepared_program.cpp / .hpp, device/, prepared_program_nanobind.cpp, CMakeLists.txt,
  sources.cmake), its registration in `bringup_nanobind.cpp` and its tests deleted. `ttnn.bringup.prepare_program` /
  `run_prepared` are tombstones that raise (ttnn/ttnn/bringup/__init__.py); `prepared_program.generic_op` is an alias of
  main's `ttnn.generic_op`.
- Why: owner 2026-12-01: Python-built programs migrate to native C++ ops; the prepared mechanism goes. Every program
  that ran through it on deepseek_v41_flash_d_p's shipped and gated paths is a native C++ op (NC.1-NC.9; P1.8 ported
  the last one, tt/gather_hide.Stamps, to ttnn.chunk_program kind STAMP) or main's generic_op (load-time zero fill,
  off-path classes).
- Needed by: none (the alias: deepseek_v3_d_p's tt_k3_token_split_moe.py and moe_block's tail_a2a.py imports).
- Files: all of this folder but README.md, CHANGELOG.md, __init__.py; ttnn/ttnn/bringup/bringup_nanobind.cpp;
  ttnn/ttnn/bringup/__init__.py; INDEX.md.

### Brought to model_bringup (2026-12-01, deepseek_v41_flash_d_p MB.P9)
- What: the batching branch's Phase 1 step 8 for this fork (afa3196b270), brought to model_bringup in MB.P9's one
  batch (OWNER 2026-11-30 Phase 1 step 9): the C++ op, its binding and tests deleted; prepare_program / run_prepared are tombstones that raise. On this branch the shipped path's last prepared users were PageCopy with sp_stride (now the native GLUED_ROWS kind, one table: tt/page_copy._glued_pages), the IdsReorder / SnapshotSend / WindowSend test routes (deleted) and the capped zero fill (main's DRAMZeroFill.op on the whole grid, as on the batching branch).
- Why: one fork state on both branches (op maintenance only; the single-request path runs the same op code at 8192).
- Needed by: deepseek_v41_flash_d_p MB.P9 (model_bringup)
- Checked: tests/native/test_native_p18.py (zero-fill cases) on the held mesh; the MB.P9 gate (test_no_rebuild counts prepare calls).
