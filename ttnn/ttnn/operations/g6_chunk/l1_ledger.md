# L1 Ledger: g6_chunk

Schema: `.claude/references/l1-footprint-discipline.md`. The regime is the flat-page-range staged copy. The P = 1 identity regime has no program, so it uses no L1.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_page_stage` | `CB_DEPTH_BLOCKS * block_tiles`, where `block_tiles = min(BLOCK_TILES, core_pages_max)` | `CB_DEPTH_BLOCKS * block_tiles` (2 slots: one being filled by the reader, one being drained by the writer) | `{flat_page: spans → block_tiles per slot; outer, chunk, inner: folded into flat_page; piece: streams (decoded per page, no storage)}` | x.dtype (bfloat16). This is a raw byte container that never passes through DEST, so audit 2 does not apply: no unpack or pack happens. | reader | writer | whole program | None. It is the only CB, and there is no other buffer to alias with. Capacity above one slot is the deliberate double-buffer depth: an explicit pipelining decision, read/write overlap. |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `BLOCK_TILES` | 16 (host constant) | design constant; knob range 8–64 |
| `CB_DEPTH_BLOCKS` | 2 (host constant) | design constant; knob range 2–4 |
| `BANK_STAGGER`, `WRITE_BLOCK_ROTATE`, `READER_NOC`, `WRITER_NOC` | order / NoC knobs only (Refinement 1) | They change no CB size and no DRAM traffic. |
| `core_pages_max` | ≤ `ceil(total_pages / num_cores)` | split_work_to_cores. It enters only through `min(BLOCK_TILES, ·)`, so it never sizes a CB above `BLOCK_TILES`. |
| page size | `x.buffer_page_size()`: 2048 B for a bf16 tile | layout TILE (SUPPORTED) |
| `P` (common RT words, kernel-config region, not CB L1) | ≤ `MAX_PIECES = 256` (implementer: lowered from the design's 1024 — tt-metal's portable runtime-arg floor is `max_runtime_args = 341` words, `tt_metal/api/tt-metalium/kernel_types.hpp:50`) | host `ValueError` above the cap |

## Total per-core footprint

`L1_cb = CB_DEPTH_BLOCKS * min(BLOCK_TILES, core_pages_max) * page_size`

At Phase 0 this is ≤ 2 × 16 × 2048 = **65536 B**. That is 4.9% of the 1347776 B BB-05 leaves to the op, for every shape, because the CB never scales with the tensor.

What scales with what:
- the only term scales linearly with `BLOCK_TILES` × `CB_DEPTH_BLOCKS`;
- nothing scales with H, W, chunks or P.

The largest knob setting in the lamp range (64 × 4 × 2048 = 512 KiB) still fits. No BB-05 host refusal is needed for any shape.

## Data-movement budget (chosen split: flat input-page ranges over the full grid)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 (read) | The flat ranges partition x's pages, so each page is read by exactly one core exactly once. Nothing is re-read, because no page has two consumers. | none |
| piece_k (each) | 1 (write) | each output page is the image of exactly one input page | none |

Totals per tier:

| Case | DRAM | NoC cross-core | L1 per page |
|------|------|----------------|-------------|
| c1 | 18874368 B read + 18874368 B written = 37748736 B | 0 | 2 local touches (NoC write in, NoC read out) |
| c2 | 75497472 + 75497472 = 150994944 B | 0 | as c1 |
| c3 | 163840 + 163840 = 327680 B | 0 | as c1 |

> Cheapest-traffic split considered: flat input-page ranges, with a delta of 0 bytes on every tier against the minimum (x once, each piece once). Implemented: the same split, so the implemented split is the cheapest. No traffic-motivated deferral exists. The only `deferred` regime row, the L1 piece-address table for P > MAX_PIECES, has the same traffic.
