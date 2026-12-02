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
