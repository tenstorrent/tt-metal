# layer_send_ttnn (fork)

- Source: `ttnn/cpp/ttnn/operations/layer_send`
- Source SHA: `280b6ce375bc2e2b8cac9604f0d2d2ef59af194d`
- Python: `ttnn.bringup.layer_send`, `ttnn.bringup.layer_send_plan` (was `ttnn.layer_send`, `ttnn._ttnn.operations.layer_send.layer_send_plan`)
- Forked for: deepseek_v41_flash_d_p PK8.1
- Used by: deepseek_v41_flash_d_p

Mechanical fork changes (fork_op.py; by hand: the free functions moved from `namespace ttnn` into `ttnn::operations::bringup::layer_send` so they do not collide with the source's): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_layer_send_ttnn`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### Segment cap 6 -> 8 (PK8.1)
- What: glued plan consts `[page, seg, nseg, window, batch, slot, q_rows, S, copy_batch, ring_pieces]` with S = 8 (PK8.1): the glued send kernel declares tail accessors t6 / t7 and reads 8 tail addresses (define GLUED_NS8). S <= 6: the source's program (6 tail slots).
- Why: OWNER 2026-12-01, 8 requests a packed chunk (8 x 1024 tokens on 4 chips each); the source hard-codes 6 segment slots (and a 128-byte header in the derive), which the model's own path may not edit (the source is outside the task's paths: forked, agent rule 6).
- Needed by: deepseek_v41_flash_d_p PK8.1
- Files: device/kernels/glued_send.cpp, device/layer_send_program_factory.cpp

### Glued send: a segment's carry copied only on the chips that read it (PK8.2, option GLUED_CHIP_FILTER)
- What: glued plan consts take an optional 11th value `chip_filter` (1 = on; absent / 0 = the program before). On: the
  RISCV_0 kernel gets its chip-linear index (a plan-time arg after chip_id) and per segment slot a chip range
  `[lo, hi]` (2 S per-call values after the ring pieces, so RISCV_1's value slots are unchanged); a chip outside a
  segment's range skips that segment's 128-row carry copy (define GLUED_CHIP_FILTER). Values `[1, 0]` = no chip.
- Why: deepseek_v41_flash_d_p PK8.2 (OWNER 2026-12-02): every chip copied every active segment's carry block (8 x
  128 KiB a chip and layer at 8 x 1k, on the one send core), though a carry block is read only by the chips holding
  its segment's first 128 rows (GluedGeo.region_lists); the copy grew with the segment count.
- Needed by: deepseek_v41_flash_d_p PK8.2 (GLUED_CARRY_CHIPS)
- Files: device/kernels/glued_send.cpp, device/layer_send_program_factory.cpp, device/layer_send_device_operation.cpp,
  device/layer_send_device_operation_types.hpp

### Source deleted (CU.2)
- What: the source op ttnn/cpp/ttnn/operations/layer_send and its `ttnn.layer_send` registration are deleted: this
  fork is the op (it never included or linked the source). No change to the fork.
- Why: OWNER 2026-12-02 cleanup: the model calls only the fork; the source was a dead duplicate. Restore:
  `git show 38cc2102a44:ttnn/cpp/ttnn/operations/layer_send/<file>`.
- Needed by: deepseek_v41_flash_d_p CU.2
- Files: none in this folder (CHANGELOG.md)
