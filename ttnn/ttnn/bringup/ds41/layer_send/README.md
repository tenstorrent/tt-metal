# ttnn.bringup.ds41.layer_send

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
moved from the legacy flat fork `ttnn/ttnn/bringup/layer_send_ttnn` (a DS41-made op; the legacy folder and its bind deleted) @ `0ecfeeca7c5`. Moved by DS.3 (OWNER 2026-12-03: every custom op of DS41 in ttnn/ttnn/bringup/ds41), cleaned to what deepseek_v41_flash_d_p calls (CHANGELOG.md).

## What it does
Fork of the native `ttnn.bringup.ds41.layer_send` (ttnn/cpp/ttnn/operations/layer_send): deepseek_v41_flash_d_p's per-layer fabric sends (the window neighbour send and its fused write, the window snapshot broadcasts, the glued window send; NC.3; the replay128 tail send TAIL and the glued chip-row copies CHIP_ROWS, DS.4) with the glued send's segment count up to 8 (source: 6 tail tensors). Everything else as the source op. CU.2 (2026-12-02): the source op is deleted (this fork is the op).

## Consider it instead of
`ttnn.bringup.ds41.layer_send`, when a packed chunk holds more than 6 segments (deepseek_v41_flash_d_p PACKED_SEGS_MAX 8).

## Options
- glued plan consts `[page, seg, nseg, window, batch, slot, q_rows, S, copy_batch, ring_pieces]` with S = 8 (PK8.1): the glued send kernel declares tail accessors t6 / t7 and reads 8 tail addresses (define GLUED_NS8). S <= 6: the source's program (6 tail slots).
- glued plan const 11 `chip_filter` (PK8.2; absent or 0 = off, the program before): 1 = per segment slot a chip-linear
  range `[lo, hi]` in the values (2 S after the ring pieces; `[1, 0]` = no chip): its carry block is copied only on the
  chips in it (define GLUED_CHIP_FILTER). The caller passes the chips whose rows read the block.

- kind SNAP_ONCE (8, SN.1): the window snapshot of 1..M segments in one call (M = consts[2], the model's
  PACKED_SEGS_MAX; io `[ring x M, slab x M]`, unused slots repeat a used tensor; values `[n, (page0, ring rows,
  codes) x M]`): each block's owner sends its 32 rows once as its four branches of a 2D fabric multicast (N / S trunks
  with E / W teeth, E / W half-rows; torus half-rings, line to the edges), on every forwarding link of each direction
  (rows striped over the links in groups of k), straight into every chip's slab; each chip copies its zero / local /
  own blocks and counts the arrived pages on one global semaphore (sems[0]). One program a slab geometry for any
  segment count and block pattern. Core map: home (0, 0); port (1 + dir, link) a (neighbour, link), up to 4 x 4.
  Data movement only, no matmul.
- `mesh_program` (call keyword, OP.1; default False = a program a chip, as before; in the program key): True merges the per-chip programs (every kind) into as few mesh rectangles as merge (`../common/mesh_program.hpp`, main's `merge_per_device_program_descriptors`): the words that differ by chip (chip index, peers, fabric connection) become per-device runtime args; the same kernels and per-core args. On the 8x4 torus: one program a call, GLUED 5 (its first / last chip differ in defines). Builds: `ttnn.bringup.ds41.mesh_program_stats()`.

## Measured
not measured at op level; the model's walls / ladder at 8 segments: deepseek_v41_flash_d_p results/PK8.1_report.md.

- kinds TAIL (6) and CHIP_ROWS (7) (DS.4): the ports of tt/tail_send.TailSend and tt/packed_glued.ChipRows (CHANGELOG.md).

## Limits
S is 6 or 8 for the glued kind (S 7 refused: the kernel reads 6 or 8 tail addresses). 8x4 Galaxy tested (deepseek_v41_flash_d_p PK8.1).

## How to call
`plan = ttnn.bringup.ds41.layer_send_plan(...)` once (the source's arguments), then `ttnn.bringup.ds41.layer_send(io, plan, values)`; the model's callers: models/demos/deepseek_v41_flash_d_p/tt/packed_glued.py (GluedSend), window_send.py, snapshot_send.py.

## Used by
deepseek_v41_flash_d_p only (moved / copied into ttnn/ttnn/bringup/ds41 by DS.3).

## History
CHANGELOG.md
