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

### Kind SNAP_ONCE (SN.1, PACKED_SNAPSHOT_SEND=once)
- What: a new kind (default: the existing kinds unchanged). SNAP_ONCE (8): the served window snapshot of every segment
  of a layer in one call, for any segment count up to M (consts [page, k, M, wait_limit, groups a half]; io [ring x M,
  slab x M], the call's unused slots repeat a used tensor; values [n, (page0, ring rows, codes) x M]; sems [the arrival
  counter]; hops every (neighbour, link) of a chip). Each block's owner multicasts its 32 rows once as its four
  branches of a 2D fabric multicast (N / S Y trunks with E / W teeth, E / W half-rows: the gather engine's F_MCAST
  shape; on a line the extents run to the edges, the side named by the route tables) on every forwarding link of each
  direction (groups of k rows striped over the links), straight into every chip's slab rows (a packet a group when the
  slab holds it contiguously, else a packet a row); each packet carries its rows' arrival increment (fused). Every
  chip's home core copies its zero / local / own blocks and waits for the expected pages, then takes them back by
  an atomic add. No relay (SNAP_DYN / SNAP_MULTI forward each block hop by hop on link 0, store-and-forward).
  Kernels device/kernels/snap_home_once.cpp, snap_port_once.cpp (new).
- Why: deepseek_v41_flash_d_p PK.1 / PK.2: the multi-segment snapshot fan-out grew with the segment count (0.76-0.87
  ms a chunk at 1 segment, 2.10-2.31 at 4, 2.92-3.47 at 8): column 3 of the 8x4 holds every chip-aligned segment's
  last rows, and its X ports forwarded every block in series.
- Core map: home core (0, 0); port cores (1 + dir, link index), one a (neighbour, link): up to 4 x 4 on the 8x4.
  Data movement only, no matmul.
- Tests: models/demos/deepseek_v41_flash_d_p/tests/test_sn1_snapshot_once.py (fork wrapper tests/unit/
  test_snapshot_once.py): bytes vs the host and vs SNAP_MULTI / SNAP_DYN on every chip, program count, device us.
- Needed by: deepseek_v41_flash_d_p SN.1
- Files: device/layer_send_device_operation_types.hpp, device/layer_send_device_operation.cpp,
  device/layer_send_program_factory.cpp, device/kernels/snap_{home,port}_once.cpp, layer_send.{hpp,cpp},
  layer_send_nanobind.cpp, README.md, tests/unit/test_snapshot_once.py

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
  device/*_program_factory.cpp, layer_send.{hpp,cpp}, layer_send_nanobind.cpp, tests/unit/.
