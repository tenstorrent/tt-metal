# L1 Ledger: g6_slice

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes, from `op_design.md` → Blocking Model: `lead` (lead0·lead1, folded), `tile_row`, `tile_col`. Plus the per-regime source-footprint axis `src_row` (≤ 2 input tile rows under a row shift).

There is no compute kernel and no DEST, so `fp32_dest_acc_en` does not exist. Every page is a dataflow-only payload in the input's own storage format (audit 2: no DEST width to match).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_src_tiles` | `SRC_DEPTH × src_block_pages`, where `src_block_pages = block_pages` (ALIGNED_COPY), `= src_rows_max × (block_pages + [sw ≠ 0])` (ROW_SHIFT / COL_SHIFT), `src_rows_max = 1 + [sh ≠ 0]` | `SRC_DEPTH × src_block_pages`: the reader fills one block while the writer drains the other, so both are resident at once | `{lead: streams → 1 block at a time; tile_row: streams (aligned run may cross rows, no residency across rows); src_row: spans → src_rows_max; tile_col: spans → block_pages (+1 overlap column under sw)}` | input storage format (bf16 Phase 0), `page_bytes = x.buffer_page_size()` | reader | writer | whole kernel (ring of `SRC_DEPTH` blocks) | Shares with nothing. `cb_assembled_tiles` is live concurrently (assembly reads this CB while writing that one), and in ALIGNED_COPY this CB is already the write source, so pack-into-destination is applied: no second buffer exists there. Capacity = live set (the depth is double buffering, a stated mechanism reason). |
| `cb_assembled_tiles` (ROW_SHIFT / COL_SHIFT only; not allocated in ALIGNED_COPY) | `block_pages` | `block_pages`: a whole block is assembled, then its writes are issued and flushed once per block | `{lead: streams; tile_row: streams (1 per block); src_row: streams (not resident here: it is the output); tile_col: spans → block_pages}` | input storage format, `page_bytes` | writer | writer (NoC write source) | one block, reused after `noc_async_writes_flushed` | Cannot alias `cb_src_tiles`: concurrent lifetime (assembly reads source slots while writing staging). An in-place transform is rejected because rows move up across overlapping regions while the local NoC copies are in flight with no ordering. A 1-tile ping-pong would need a flush per tile instead of one per block. |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `block_pages` | `1 ≤ block_pages ≤ BLOCK_PAGES = 32` (Phase 0 host constant); runtime `block_extent = min(block_pages, pages_left_this_core [, out_w_tiles − tw])` | host constant; clamps in Mechanism caps |
| `SRC_DEPTH` | 2 (Phase 0) | host constant |
| `src_rows_max` | ∈ {1, 2} | `sh = b[r-2] % 32 ≠ 0` (regime predicate) |
| `[sw ≠ 0]` | ∈ {0, 1} | regime predicate COL_SHIFT |
| `page_bytes` | 2048 (bf16 Phase 0). Later ≤ 4096 (fp32/int32/uint32), 1088 (bfp8), 576 (bfp4) | dtype ∈ SUPPORTED |
| `out_bytes_on_core` | 0 in Phase 0 (out in DRAM). L1 placements (deferred): `ceil(out_pages_total / num_l1_banks) × page_bytes` (interleaved) or one output shard (width-sharded) | `memory_config` |

No whole-op dimension appears in any capacity: `N_d`, `M_d`, `out_pages_total` only set trip counts.

## Footprint total (per core)

```
L1_op = page_bytes × ( SRC_DEPTH × src_block_pages  +  [shifted] × block_pages )
```

| Regime | Expression | Phase 0 bytes (bf16, block_pages = 32, SRC_DEPTH = 2) |
|--------|-----------|-----------------------------------|
| ALIGNED_COPY | `page_bytes × SRC_DEPTH × block_pages` | 2048 × 64 = **131072** |
| ROW_SHIFT | `page_bytes × (SRC_DEPTH × 2 × block_pages + block_pages)` | 2048 × 160 = **327680** |
| COL_SHIFT (with sh ≠ 0) | `page_bytes × (SRC_DEPTH × 2 × (block_pages + 1) + block_pages)` | 2048 × 164 = **335872** |
| COL_SHIFT (sh = 0) | `page_bytes × (SRC_DEPTH × (block_pages + 1) + block_pages)` | 2048 × 98 = 200704 |

Scaling: every term is linear in `block_pages` and `page_bytes`, and the `cb_src_tiles` term is also linear in `SRC_DEPTH`. BB-05 check: `L1_op + out_bytes_on_core ≤ 1347776`. Worst Phase 0 case is 335872 B (25% of the budget), so no blocking solve is introduced. Worst later case at 4 KB pages: 671744 B, still inside. The host asserts the inequality and reports the plan (BB-08).

## Data-movement budget

Chosen split: page-contiguous ranges of the flattened output over the full grid (`op_design.md`, Traffic ranking).

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `x` (selected pages only) | 1 (ALIGNED_COPY). ROW_SHIFT: 1 on every production call (`M[-2] = 1` → `src_rows = 1`), ≤ 2 per straddled input tile row when `out_h_tiles > 1`. COL_SHIFT: `1 + 1/block_extent` along W. | Each output page maps to exactly one input page (aligned), so nothing is re-read. Unselected pages of `x` are never read (no whole-row reads). | 0 |
| `out` | 1 | Every output page is written once, from L1 | 0 |

Totals for the perf-focus case P1 (#703, `(16,4096,8704)` → `(16,4096,4352)` bf16): DRAM read 570425344 B, DRAM write 570425344 B, cross-core 0 B, local L1 0 B extra (ALIGNED_COPY stores straight from the landing CB).

> Cheapest-traffic split considered: page-contiguous flattened output split (tied on bytes with tile-row and tile-column splits) — delta 0 B DRAM, 0 B NoC. Implemented: the same split. The implemented split is the cheapest. The one regime with a byte delta is `ROW_SHIFT_WINDOW` (saves up to `out_h_tiles − 1` input tile rows per output tile column on shifted outputs taller than one tile row). It is deferred because no production call has such an output, so it saves 0 B on every production case. The structure keeps it reachable by giving the shifted block a `block_rows` extent.
