# ttnn.bringup.ds41.layer_send

- Origin: moved from the legacy flat fork `ttnn/ttnn/bringup/layer_send_ttnn` (a DS41-made op; the legacy folder and its bind deleted) @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_layer_send`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The stale `combine_rf` reference in device/layer_send_device_operation_types.hpp (a comment). Nothing else: every kind is called by DS41.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/layer_send_ttnn`.

### Kinds TAIL and CHIP_ROWS (DS.4, rule 21)
- What: two new kinds (default: the existing kinds unchanged). TAIL (6): DECODER_SKIP=replay128's tail send
  (models/demos/deepseek_v41_flash_d_p/tt/tail_send.py TailSend, one plan a (a, pieces) pattern: per chip its core groups
  (fabric first hop or local) and their pieces; consts [page, seg, nseg, px, py], sems [the arrival counter]); io [src,
  dst] TILE. CHIP_ROWS (7): PACKED_GLUED_DYNAMIC=off's chip-row copies (tt/packed_glued.py ChipRows; consts [page, ppu,
  batch, cores, blocks, src / dst pages a block, seg bytes, copy x, copy y, table page bytes]); io [src, cst, dst],
  values [table byte offset, bytes a page]. Their kernels device/kernels/tail_send.cpp and chip_rows.cpp are the Python
  kernel strings verbatim; the programs are the Python _build loops. The ROW_MAJOR io check exempts the two kinds (TILE
  pages).
- Why: OWNER 2026-12-03 (DS.1 owner decision 2): TailSend and ChipRows ported to native C++; replay128 stays.
- Measured (8x4, models/demos/deepseek_v41_flash_d_p/tests/test_ds4_native_ports.py vs the Python routes): TAIL, streams
  bf16 [., 16384] and pre fp32 [., 24], (a, n) = (4992, 128), (5024, 96), (4128, 64): every chip identical, repeats
  identical, cache growth 0. CHIP_ROWS, uint32 row blocks, a bf16 row prefix, TILE bf16 / bfloat4_b: identical; and
  tests/packed/test_glued_ops.py (bit-exact vs the host) passes on the native kind. The Python TailSend failed on a
  second (a, n) pattern with another piece count (generic_op keys the structure only: "Runtime args size mismatch");
  the native kind keys a plan a pattern.
- Core map: TAIL core (g, 0) a group a chip (data movement, one fabric connection each); CHIP_ROWS the 11 x 8 copy
  rectangle (data movement). No matmul.
- Needed by: deepseek_v41_flash_d_p DS.4
- Files: device/layer_send_device_operation_types.hpp, device/layer_send_device_operation.cpp,
  device/layer_send_program_factory.cpp, device/kernels/{tail_send,chip_rows}.cpp, layer_send.{hpp,cpp},
  layer_send_nanobind.cpp
