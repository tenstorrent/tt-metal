# chunk_program_ttnn (fork)

- Source: `ttnn/cpp/ttnn/operations/chunk_program`
- Source SHA: `280b6ce375bc2e2b8cac9604f0d2d2ef59af194d`
- Python: `ttnn.bringup.chunk_program`, `ttnn.bringup.chunk_program_plan` (was `ttnn.chunk_program`, `ttnn._ttnn.operations.chunk_program.chunk_program_plan`)
- Forked for: deepseek_v41_flash_d_p PK8.1
- Used by: deepseek_v41_flash_d_p

Mechanical fork changes (fork_op.py; by hand: the free functions moved from `namespace ttnn` into `ttnn::operations::bringup::chunk_program` so they do not collide with the source's): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_chunk_program_ttnn`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### Segment cap 6 -> 8 (PK8.1)
- What: derive plan consts `[chunk, SP, TP, R, block, align, nseg, hdr_bytes]` (PK8.1): `nseg` segment slots of the derive kernel (defines DERIVE_NSEG; its idx outputs vl / vlb|vlc / cap at args 1 + p, 1 + nseg + p, 1 + 2 nseg + p; ChipRows table slots phase p, keep nseg (1 + phased) + p, cand 3 nseg + 2 nseg long + nseg phased + p) and `hdr_bytes` header bytes read (HDR_BYTES, a multiple of 64, >= 128; CB 64 + hdr_bytes + 16384). Default (6 consts): 6 slots, 128 bytes, the source's program.
- Why: OWNER 2026-12-01, 8 requests a packed chunk (8 x 1024 tokens on 4 chips each); the source hard-codes 6 segment slots (and a 128-byte header in the derive), which the model's own path may not edit (the source is outside the task's paths: forked, agent rule 6).
- Needed by: deepseek_v41_flash_d_p PK8.1
- Files: device/kernels/derive.cpp, device/kernels/glued_ids.cpp, device/chunk_program_program_factory.cpp

### Source deleted; IDS_REORDER and the slow ckeep kernel removed (CU.2)
- What: (1) the source op ttnn/cpp/ttnn/operations/chunk_program and its `ttnn.chunk_program` registration are
  deleted: this fork is the op (it never included or linked the source). (2) kind IDS_REORDER (2) removed: kernel
  device/kernels/ids_reorder.cpp, the `!glued` arms of the factory's `ids()`, its count check and mesh range;
  `chunk_program_plan` refuses kind 2 (the other kinds keep their numbers). (3) derive.cpp's `#elif D_CKEEP` (the
  per-tile ckeep kernel without CKEEP_FAST) removed: the factory refuses a ckeep section whose ckeep_fast is 0, the
  kernel `#error`s. Every other kind's program is unchanged (the glued ids program builds the same descriptor).
- Why: OWNER 2026-12-02 cleanup: only removed switch values reached them (NATIVE_FUSIONS=off: the model's ids reorder
  is the embedding's reader; PACKED_CWRITE_FAST=off). Restore: `git show 38cc2102a44:<path>`
  (models/demos/deepseek_v41_flash_d_p/bringup/REMOVED.md).
- Needed by: deepseek_v41_flash_d_p CU.2
- Files: chunk_program.cpp, chunk_program.hpp, device/chunk_program_device_operation.cpp,
  device/chunk_program_device_operation_types.hpp, device/chunk_program_program_factory.cpp,
  device/chunk_program_program_factory.hpp, device/kernels/derive.cpp, device/kernels/ids_reorder.cpp (deleted)

### Chip-aligned lanes only: align 0 and the phase tables removed (CU.3)
- What: (1) derive.cpp: `ALIGN_ROWS` is required (`static_assert > 0`); the back-to-back extents (`ALIGN_ROWS ? .. :
  rows`) and the idx section's phase tables (slot p) and phased keep / candidate-keep tables (slots 2 nseg + p,
  3 nseg + 2 nseg long + nseg + p) are removed: only the keep and candidate-keep tables are written (the slots the
  model reads keep their places). The factory refuses a derive plan whose align is not R. (2) glued_ids.cpp: `ALIGN`
  is required (`static_assert > 0`); the gathered-input arm (NR = SP pages, the engine row by `(e / W) (W + HDR)`)
  is removed: each mesh row reads its own input page. The factory refuses align 0; its CB size is the align arm's.
- Why: OWNER 2026-12-03 ("I don't need dead code"): only PACKED_CHIPS=off (PB.9X's back-to-back glued layout, removed
  in CU.1) reached them; on chip-aligned lanes every phase is 0 and the phased tables equal the plain ones. Restore:
  `git show c2b9d61951b:<path>` (models/demos/deepseek_v41_flash_d_p/bringup/REMOVED.md).
- Checks: the model's CU.3 gate (cross-branch 0 diffs, determinism, contract) and CU.3P (8192 cross-branch, packed
  fast tier, strict no-rebuild, deep sweep); tests/packed/test_glued_derive_ops.py / test_glued_ids_ops.py now cover
  chip-aligned layouts only. Fork regression suites not run (CU.3 rule: none on the 8x4).
- Needed by: deepseek_v41_flash_d_p CU.3
- Files: device/kernels/derive.cpp, device/kernels/glued_ids.cpp, device/chunk_program_program_factory.cpp
