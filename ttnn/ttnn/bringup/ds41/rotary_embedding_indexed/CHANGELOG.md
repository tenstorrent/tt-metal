# ttnn.bringup.ds41.rotary_embedding_indexed

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/rotary_embedding_indexed` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`
- Entered as: a copy to extend
- Python: `ttnn.bringup.ds41.*` (was `ttnn.bringup.*`)
- Made for: deepseek_v41_flash_d_p DS.2

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_rotary_embedding_indexed`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on.
- Why: the symptom it fixes or the feature it adds.
- Needed by: deepseek_v41_flash_d_p <task>
- Files: <paths inside this folder>
-->

### Moved from the legacy flat fork; upstream's row_major_output and the up_front_compile guard removed (DS.2)
- What: copy of `ttnn/ttnn/bringup/rotary_embedding_indexed` (fork_op.py --from), the legacy folder and its bind
  deleted. Removed `row_major_output` (no DS41 call passes it): the option in both forms, its validation, its two
  dataflow buffers and bindings, and the `#if ROW_MAJOR_OUTPUT` arms of the reader and writer (the define stays "0":
  the reused rotary_embedding_llama compute kernel reads it). Removed FIX.49's `__has_include("ttnn/up_front_compile.hpp")`
  arm (this tree has no such header: the program is built with the 2-argument constructor, as before). The chain
  compute kernel includes `ds41/common/kernels/ckv_round_bfp4.hpp` (a copy of ckv_bfp4_ttnn's header).
- Why: OWNER 2026-12-03, every custom op of DS41 in ttnn/ttnn/bringup/ds41, cleaned to what DS41 uses (DS.1 B1).
- Needed by: deepseek_v41_flash_d_p DS.2
- Files: rotary_embedding_indexed.{hpp,cpp}, rotary_embedding_indexed_nanobind.cpp,
  device/rotary_embedding_indexed_device_operation.{hpp,cpp}, device/kernels/dataflow/*.cpp,
  device/kernels/chain/compute_rope_chain.cpp, tests/unit/test_chain.py (the refusal's message)

### kernel_lib copies (MT.1)
- What: compute_rope_chain.cpp includes ds41/common/kernel_lib/tilize_helpers.hpp (ds41_compute_kernel_lib::tilize).
- Why: OWNER 2026-12-07, self-contained model PR: the ds41 ops must not depend on kernel_lib content that differs from main (ds41/common/kernel_lib/README.md). Same code, same calls in the same order: no behaviour change.
- Needed by: deepseek_v41_flash_d_p MT.1
- Files: device/kernels/chain/compute_rope_chain.cpp

### Checked against main @ 05a10441d31 (FK.1)
- What: no change. Main's source folder has no commit between the fork's sync `d8954a394ca` and `05a10441d31`
  (`git log d8954a394ca..05a10441d31 -- <source>` is empty; the fork_op.py copies at both shas are identical), so the
  fork is already main @ 05a10441d31 + its deltas. The diff vs main (files, lines, one line per delta) is in
  results/FK.1_report.md.
- Why: OWNER 2026-12-14 (agent rule 24): every fork of a main op is latest main + a thin diff.
- Needed by: deepseek_v41_flash_d_p FK.1
- Files: none
