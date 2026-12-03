# ttnn.bringup.chunk_program

## What it does
Fork of the native `ttnn.chunk_program` (ttnn/cpp/ttnn/operations/chunk_program): the per-chunk programs of deepseek_v41_flash_d_p (page copy, glued RoPE rows, ids reorders, the glued header derive, the owned send, page copies of one page size, stamps; NC.7) with the glued chunk's segment cap a plan option: the derive kernel's and the glued ids kernel's segment slots, and the derive's header read, up to 8 segments (source: 6 and a 128-byte header). Everything else as the source op. CU.2 (2026-12-02): the source op is deleted (this fork is the op); kind IDS_REORDER (NATIVE_FUSIONS=off) and the derive's per-tile ckeep kernel (PACKED_CWRITE_FAST=off) are removed. CU.3 (2026-12-03): chip-aligned lanes only: the derive's `align` must equal R and the glued ids' `align` must be > 0 (the back-to-back layout, align 0, and the derive's phase / phased-keep piece tables are removed).

## Consider it instead of
`ttnn.chunk_program`, when a packed chunk holds more than 6 segments (deepseek_v41_flash_d_p PACKED_SEGS_MAX 8).

## Options
- derive plan consts `[chunk, SP, TP, R, block, align, nseg, hdr_bytes]` (PK8.1): `nseg` segment slots of the derive kernel (defines DERIVE_NSEG; its idx outputs vl / vlb|vlc / cap at args 1 + p, 1 + nseg + p, 1 + 2 nseg + p; ChipRows table slots keep nseg + p, cand 3 nseg + 2 nseg long + p; CU.3: `align` = R required, no phase or phased-keep tables written) and `hdr_bytes` header bytes read (HDR_BYTES, a multiple of 64, >= 128; CB 64 + hdr_bytes + 16384). Default (6 consts): 6 slots, 128 bytes, the source's program.
- glued ids plan consts `[W, SP, vocab - 1, header words, block, cap, align, nseg]` (PK8.1; CU.3: `align` > 0 required, the input is each mesh row's own page, no gather): `nseg` segment slots (define GLUED_NSEG; not a compile-time arg). Default (7 consts): 6, the source's program.

## Measured
not measured at op level; the model's walls / ladder at 8 segments: deepseek_v41_flash_d_p results/PK8.1_report.md.

## Limits
8x4 Galaxy tested (deepseek_v41_flash_d_p PK8.1, 8 segments: test_no_rebuild lanes8x1k / lanes8mix, test_packed_fast_tier chunk 4). nseg <= 8 with N_TABLES 64 (slot 55 at most); the ChipRows table page is 64 x 32 words.

## How to call
`plan = ttnn.bringup.chunk_program_plan(...)` once (the source's arguments), then `ttnn.bringup.chunk_program(io, plan, values)`; the model's callers: models/demos/deepseek_v41_flash_d_p/tt/glued_derive.py, page_copy.py.

## Used by
deepseek_v41_flash_d_p (PK8.1: every call of the model's packed and single paths)

## History
CHANGELOG.md
