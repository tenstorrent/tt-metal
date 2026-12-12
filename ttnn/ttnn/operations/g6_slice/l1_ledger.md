# L1 Ledger: g6_slice

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes, from the Blocking Model in `op_design.md`: `out_a`, `out_b`, `out_h_tiles`, `out_w_tiles`. In R1 these four fold into the single extent `block_pages`; in R2 the extents are `1 × 1 × 1 × block_width_tiles` with `block_width_tiles ≤ block_pages`.

There is no compute kernel and no DEST, so `fp32_dest_acc_en` does not apply. Every page carries the input's own storage format: a dataflow-only payload, never converted (spec requirement).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_output_tiles` | `CB_DEPTH * block_pages` (Phase 0: 2 × 32 = 64 pages × 2048 B) | `2 * block_pages`: the block being filled by the reader plus the block being drained by the writer | `{out_a: R1 spans → folded into block_pages / R2 streams; out_b: same; out_h_tiles: R1 spans → folded / R2 streams; out_w_tiles: spans → block_pages}` | input dtype (bf16 → Float16_b), 2048 B tiles | reader | writer | whole kernel (both regimes) | R1: it **is** the destination of the DRAM reads (pack-into-destination; no staging buffer exists). Cannot alias `cb_staged_input_tiles`: in R2 both are live at once (assembly reads staging and writes the output slots) |
| `cb_staged_input_tiles` (allocated only when R2) | `STAGING_ROWS * (block_pages + STAGING_COL_HALO)`; `STAGING_ROWS ∈ {1,2}`, `STAGING_COL_HALO ∈ {0,1}` (host-derived from the begins; production: 1 × 32) | the same: one block's whole source window must be resident before any output tile of the block is assembled (≤ 4 sources per tile, scattered across the window) | `{out_a: streams (1 per block); out_b: streams; out_h_tiles: spans → STAGING_ROWS (block extent 1 + H halo); out_w_tiles: spans → block_pages + STAGING_COL_HALO}` | input dtype | reader | reader (private scratch, no push/pop) | per R2 block | Cannot be folded into `cb_output_tiles`: an output tile reads two source tiles whose other halves belong to the neighbouring output tile, so an in-place transform would overwrite sources still needed. Cannot alias `cb_output_tiles` (concurrent lifetime). Not allocated in R1 |
| (R4, deferred) `cb_begin_scratch` | 1 page of `align_up(r*4, dram_alignment)` B (constant) | 1 | `{all four axes: streams — constant}` | uint32 | reader | reader | kernel prologue only | could alias the first page of `cb_output_tiles` (disjoint lifetime: prologue before the first reserve); kept separate only if the R4 refinement measures a reason |

### Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `page_size` | ≤ 4096 B (float32/int32/uint32 tiles); 2048 B for bf16 | dtype ∈ TARGET (TILE) |
| `block_pages` | `max(1, 65536 // page_size)` ≤ 113 (bfloat4_b, 576 B pages); `block_pages * page_size ≤ 65536` for every dtype | host constant `MAX_BLOCK_BYTES = 65536` |
| `CB_DEPTH` | 2 | host constant |
| `STAGING_ROWS` | ≤ 2 | an output tile row spans at most two input tile rows (32 consecutive rows) |
| `STAGING_COL_HALO` | ≤ 1 | an output tile column spans at most two input tile columns |
| out bytes per core (L1-interleaved refinement only) | `ceil(out_pages / num_l1_banks) * page_size` | `memory_config == l1_interleaved`. Production maximum (1,1,16,8704) → 272 pages, ≤ 3 pages per bank |

### Total per-core footprint

```
footprint = CB_DEPTH * block_pages * page_size                                   # cb_output_tiles  (scales with MAX_BLOCK_BYTES, CB_DEPTH)
          + [R2] STAGING_ROWS * (block_pages + STAGING_COL_HALO) * page_size     # staging          (scales with MAX_BLOCK_BYTES)
          + [L1 out] ceil(out_pages / num_l1_banks) * page_size                  # refinement only
        ≤ 2*65536 + 2*(65536 + 4096) = 270336 B  (Phase 0 bf16: 131072 + ≤135168 = ≤266240 B)
```
This is ≤ 1347776 B (BB-05) for every golden INPUTS shape: the footprint does not scale with any tensor dimension. The host checks the expression and refuses the call if it is ever exceeded, which cannot happen for any golden INPUTS shape.

## Data-movement budget

Phase 0 split: contiguous ranges of flattened output pages across the full grid.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `x` (selected tiles only) | 1 (R1; R2 production) / ≤ 2 for the input tile rows of R2 calls with `tensor_out_h_tiles > 1` and `row_shift + min(32,M_h) > 32` (rule case only) / `1 + 1/w` along W when `col_shift ≠ 0` | R1 reads each source page exactly once into its output slot. R2 stages each window once per block; the H halo is not kept resident across output tile rows (R3 deferred) | none |
| `out` | 1 (write) | every output page is written once from `cb_output_tiles` | none |
| unselected pages of `x` | 0 | page map reads only source tiles of valid output rows/cols | none |

Totals for the perf-focus case 703 (`x` (16,4096,8704) → cols 4352..8704): DRAM read 278528 × 2048 B = 570425344 B, DRAM write 570425344 B, NoC cross-core 0 B, local L1 copies 0 B (R1).

> Cheapest-traffic split considered: contiguous flattened-output-page ranges (R1, plus R3 for multi-row shifted outputs) — R3 saves up to `(tensor_out_h_tiles − 1) × w` tile reads per column run on multi-row shifted outputs; 0 B on every production shape. Implemented: contiguous flattened-output-page ranges with R1 + R2. That is the cheapest-traffic split on every production shape. R3 is deferred because no production call has a shifted begin on dim r-2 together with more than one output tile row whose rows span two input tile rows (77/77 shifted calls read one input tile per output tile). R2's block structure keeps R3 reachable as its H-extent knob.
