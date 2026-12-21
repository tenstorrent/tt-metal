# ttnn.bringup.ds41.chunk_program

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
moved from the legacy flat fork `ttnn/ttnn/bringup/chunk_program_ttnn` (a DS41-made op; the legacy folder and its bind deleted) @ `0ecfeeca7c5`. Moved by DS.3 (OWNER 2026-12-03: every custom op of DS41 in ttnn/ttnn/bringup/ds41), cleaned to what deepseek_v41_flash_d_p calls (CHANGELOG.md).

## What it does
Fork of the native `ttnn.bringup.ds41.chunk_program` (ttnn/cpp/ttnn/operations/chunk_program): the per-chunk programs of deepseek_v41_flash_d_p (page copy, glued RoPE rows, ids reorders, the glued header derive, the owned send, page copies of one page size, stamps; NC.7) with the glued chunk's segment cap a plan option: the derive kernel's and the glued ids kernel's segment slots, and the derive's header read, up to 8 segments (source: 6 and a 128-byte header). Everything else as the source op. CU.2 (2026-12-02): the source op is deleted (this fork is the op); kind IDS_REORDER (NATIVE_FUSIONS=off) and the derive's per-tile ckeep kernel (PACKED_CWRITE_FAST=off) are removed. CU.3 (2026-12-03): chip-aligned lanes only: the derive's `align` must equal R and the glued ids' `align` must be > 0 (the back-to-back layout, align 0, and the derive's phase / phased-keep piece tables are removed).

## Consider it instead of
`ttnn.bringup.ds41.chunk_program`, when a packed chunk holds more than 6 segments (deepseek_v41_flash_d_p PACKED_SEGS_MAX 8).

## Options
- derive plan consts `[chunk, SP, TP, R, block, align, nseg, hdr_bytes]` (PK8.1): `nseg` segment slots of the derive kernel (defines DERIVE_NSEG; its idx outputs vl / vlb|vlc / cap at args 1 + p, 1 + nseg + p, 1 + 2 nseg + p; ChipRows table slots keep nseg + p, cand 3 nseg + 2 nseg long + p; CU.3: `align` = R required, no phase or phased-keep tables written) and `hdr_bytes` header bytes read (HDR_BYTES, a multiple of 64, >= 128; CB 64 + hdr_bytes + 16384). Default (6 consts): 6 slots, 128 bytes, the source's program.
- glued ids plan consts `[W, SP, vocab - 1, header words, block, cap, align, nseg]` (PK8.1; CU.3: `align` > 0 required, the input is each mesh row's own page, no gather): `nseg` segment slots (define GLUED_NSEG; not a compile-time arg). Default (7 consts): 6, the source's program.
- page_multi plan consts `[page, batch, cores, segments(, grid x, grid y)]` (SR.1): with the grid, the program runs on the `x y` cores of the rectangle from (0, 0) (core c at (c % x, c / x); the same even split of the pages over c), and the segments' args are common runtime args; else on a row of `cores` from (0, 0) with per-core args as before (the 4 of tt/page_copy.NCORES). deepseek_v41_flash_d_p copies the served 320 B records into the gather's record buffers on its data-movement grid (tt/history_gather._copy_records).
- `mesh_program` (call keyword, OP.1; default False = a program a chip, as before; in the program key): True merges the per-chip programs (OWNED_SEND, DERIVE) into as few mesh rectangles as merge (`../common/mesh_program.hpp`, main's `merge_per_device_program_descriptors`): the words that differ by chip (chip index, peers, fabric connection) become per-device runtime args; the same kernels and per-core args. On the 8x4 torus: one program a call. Builds: `ttnn.bringup.ds41.mesh_program_stats()`.

## Measured
not measured at op level; the model's walls / ladder at 8 segments: deepseek_v41_flash_d_p results/PK8.1_report.md.
SR.1 (8x4 Blackhole, 4x2k packed chunk at 1M, real-time profiler): page_multi of the served records, 3 calls a chunk: 1.33 ms a call on 4 cores, 0.27 ms a call on the data-movement grid (deepseek_v41_flash_d_p results/SR.1_report.md).

## Limits
8x4 Galaxy tested (deepseek_v41_flash_d_p PK8.1, 8 segments: test_no_rebuild lanes8x1k / lanes8mix, test_packed_fast_tier chunk 4). nseg <= 8 with N_TABLES 64 (slot 55 at most); the ChipRows table page is 64 x 32 words.

## How to call
`plan = ttnn.bringup.ds41.chunk_program_plan(...)` once (the source's arguments), then `ttnn.bringup.ds41.chunk_program(io, plan, values)`; the model's callers: models/demos/deepseek_v41_flash_d_p/tt/glued_derive.py, page_copy.py.

## Used by
deepseek_v41_flash_d_p only (moved / copied into ttnn/ttnn/bringup/ds41 by DS.3).

## History
CHANGELOG.md
