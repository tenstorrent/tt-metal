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
