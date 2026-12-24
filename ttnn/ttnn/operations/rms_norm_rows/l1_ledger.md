# L1 ledger: rms_norm_rows

Block axes: `row` (extent `block_rows`), `col` (extent `block_cols`). Peers: `n = num_col_blocks`.
fp32_dest_acc_en is always on (the only supported corner), so intermediates that carry DEST results are Float32.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_x | block_rows*block_cols | block_rows*block_cols (read by A, then again by C1) | {row: spans → block_rows, col: spans → block_cols} | Float16_b (input bf16, never through DEST) | reader | compute | load..C1 | cannot alias cb_xg: concurrent during C1 (read x[i], write xg[i]) and different format |
| cb_gamma | block_cols | block_cols | {row: streams (reused by every row), col: spans → block_cols} | Float16_b (dataflow payload) | writer (GAMMA_FETCH_RISC=writer_shared; column peers remote-write their share) | compute | load..C1 | could alias cb_sq_partial region by lifetime? no — both live during A..C1 |
| cb_sq_partial | block_rows | block_rows (writer sends all rows in one exchange) | {row: spans → block_rows, col: reduced away} | Float32 (DEST accumulation result) | compute | writer | A..exchange | disjoint from cb_rstd lifetime but cb_rstd starts while sends may still be in flight on a slow writer; kept separate (8 KB) |
| cb_gather | block_rows*n | block_rows*n | {row: spans → block_rows, col: spans peers → n} | Float32 (raw partial sums) | reader (local push; data remote-written) | compute | exchange..B | remote-addressed: must sit at the same address on every core; never aliased |
| cb_aux_zero | 1 (constant zero tile for TileSum odd pair) | 1 | {row: none, col: none} | Float32 (matches gather format; avoids srcB reconfig) | reader | compute | B | constant — 4 KB, not worth aliasing |
| cb_rstd | block_rows | block_rows | {row: spans → block_rows, col: broadcast} | Float32 (DEST result, rsqrt in fp32) | compute | compute | B..C2 | see cb_sq_partial |
| cb_xg | block_rows*block_cols | block_rows*block_cols | {row: spans, col: spans} | Float32 (x*gamma kept unrounded so out is rounded to bf16 once) | compute | compute | C1..C2 | live with cb_x during C1 (different format) |
| cb_out | out_depth_rows*block_cols | block_cols (one row being written) | {row: streams → window out_depth_rows, col: spans → block_cols} | Float16_b (output dtype) | compute | writer | C2 | capacity 2x live set: double-buffering so pack of row i+1 overlaps write of row i |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| block_rows | ceil(Ht / num_row_groups) | `_choose_split` |
| block_cols | ceil(Wt / num_col_blocks) | `_choose_split` |
| n = num_col_blocks | ≤ num_cores, ≤ Wt | `_choose_split` |
| out_depth_rows | 2 (constant) | host constant `OUT_DEPTH_ROWS` |
| footprint | ≤ L1_BUDGET_BYTES (host constant, 1.2 MB) | host check in `_choose_split`; violating shapes raise RuntimeError |

## Footprint

`bytes = 2048*(block_rows*block_cols)            # cb_x
       + 2048*block_cols                        # cb_gamma
       + 4096*block_rows                        # cb_sq_partial
       + 4096*block_rows*n                      # cb_gather
       + 4096                                   # cb_aux_zero
       + 4096*block_rows                        # cb_rstd
       + 4096*(block_rows*block_cols)           # cb_xg
       + 2048*out_depth_rows*block_cols`        # cb_out

Scales with `block_rows*block_cols` (6 KB/tile: x + xg), with `block_rows*n` (gather), with `block_cols` (gamma, out).
640x5632 on 12x10 (block 1x30, n=6): 60+60+4+24+4+4+120+120 = 396 KB. 1280x5632 (block 1x59, n=3): ≈ 780 KB.

## Data-movement budget (640x5632, 12x10 grid, 20 x 6 split)

| Tensor | DRAM crossings | Bytes |
|--------|----------------|-------|
| x | 1 read | 7.21 MB |
| out | 1 write | 7.21 MB |
| gamma | row-0 fetch, once per tile (writer_shared): 176 x 64 B DRAM; forwarded to 19 column peers over NoC (≈ 0.21 MB NoC) | 0.01 MB |
| partial exchange (NoC only) | 120 cores x 6 tiles x 4 KB | 2.9 MB on NoC, 0 DRAM |

DRAM SOL at 512 GB/s: (7.21 + 7.21 + 0.01) MB / 512 B/ns ≈ 28.2 us.

Cheapest-traffic split considered: rows x hidden with the block resident (this one) — x and out cross DRAM exactly once; the only
non-minimal term is gamma, cut to row-0 fetches. The alternative with less NoC traffic (R5 root-reduce + mcast) is a deferred regime row.
