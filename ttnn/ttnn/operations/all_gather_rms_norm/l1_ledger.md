# L1 ledger: all_gather_rms_norm

Axes: t (tile-rows of this worker, extent `R = rows_per_worker`), c (tile-cols of this worker, extent `C = ncols`),
k (stats partials, extent `K = G * NG`), blk (compute block, `B = compute_block` = 4).
Page sizes: `Px` = x tile (2048 B bf16 / 4096 B fp32), `Po` = out tile (= Px), `Pg` = gamma tile, `P32` = 4096 B.

## Worker cores

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_x_tiles | R*C | R*C | {t: spans -> R, c: spans -> C, k: n/a, blk: n/a} | x dtype | reader | compute | whole call | none: resident across the stats exchange so pass 2 re-reads nothing (its point) |
| cb_scaler | 1 | 1 | {t, c, k, blk: constant} | Float16_b | reader | compute | whole call | none: constant read by every reduce (scaler slot of the FPU reduce) |
| cb_eps | 1 | 1 | {constant} | Float16_b | reader | compute | whole call | none: constant read per row |
| cb_gamma | C | C | {t: n/a (reused across rows), c: spans -> C} | gamma dtype | reader | compute | pass 2 | none: resident across rows, live together with cb_x_tiles |
| cb_x_squared | C | C | {t: streams (one row at a time), c: spans -> C} | Float32 | compute | compute | pass 1 | could alias cb_normed (disjoint: pass 1 vs pass 2) — kept separate: different capacity (C vs 2B) and the gain is <= C*4 KiB; recorded as a knob for L1 pressure |
| cb_partial | 2 | 1 | {t: streams -> 2, c: n/a} | Float32 | compute | writer | pass 1 | none: compute -> writer handoff (double-buffered so row t+1 reduces while row t is published) |
| cb_stats | 2 | 1 | {t: streams -> 2, k: spans (columns of one tile)} | Float32, UnpackToDestFp32 | reader | compute | pass 2 | none: zeroed once, columns >= K must stay 0 across reuse |
| cb_mean_sq | 1 | 1 | {t: streams} | Float32 | compute | compute | pass 2 | none: one tile per row between two chains |
| cb_rinv | 1 | 1 | {t: streams} | Float32 | compute | compute | pass 2 | could alias cb_mean_sq (sequential) — kept: one tile, separate ids keep helper wait/pop simple |
| cb_rinv_bcast | 1 | 1 | {t: streams, c: held across the row's blocks} | Float32 | compute | compute | pass 2 | none: held for the whole row while cb_rinv is reused |
| cb_normed | 2*B | B | {t: streams, c: streams -> 2B, blk: spans} | Float32 | compute | compute | pass 2 (gamma only) | none: live with cb_out_tiles; double-buffered |
| cb_out_tiles | 2*B | B | {t: streams, c: streams -> 2B, blk: spans} | out dtype | compute | writer | pass 2 | none: compute -> writer handoff |
| stats scratch (not a CB) | G * Mt * NG * 128 B, persistent L1 tensor sharded over the whole grid | all G slots | {k: spans, t: spans (all rows)} | raw fp32 bytes | hub multicast (+ own writer slot) | reader | pass 2 | none: one address on every core of every chip (the ports' landing and the hub's S are the same tensor); a row-only copy would need per-worker unicasts from the hub (slower) |

Page formats follow `fp32_dest_acc_en=True`: every intermediate is Float32 (stock's `interm_data_format`).

### Symbol table

| Symbol | Bound | Predicate |
|---|---|---|
| R | ceil(Mt / min(Mt, workers)); 1 when Mt <= workers (every INPUTS shape) | host plan |
| C | ceil(Wt / NG) <= Wt | host plan |
| K | G * NG <= 32 | NG = min(workers // n_row_groups, Wt, 32 // G) |
| B | 4 | fp32 DEST half-sync |

Per-worker footprint: `R*C*Px + 2*2048 + C*Pg + C*4096 + 2*4096 + 2*4096 + 3*4096 + 2B*4096 + 2B*Po` CBs, plus the
stats scratch `G*Mt*NG*128` (51 KiB on the perf case).
Perf case (R=1, C=9, bf16 gamma TILE, K=20): 18 + 4 + 18 + 36 + 8 + 8 + 12 + 32 + 16 = 152 KiB of CBs + 51 KiB scratch.
Largest INPUTS case on the worker side: (2048, 1280) per chip -> Mt=64, NG=1, C=40: 80 + 4 + 80 + 160 + 8 + 8 + 12 + 32 + 16 = 400 KiB (fits; host check raises above the allocator budget).

## Port cores

| Buffer | Capacity | Live set | Format | Producer | Consumer | Shares with / why not |
|---|---|---|---|---|---|---|
| cb_chunks | 2 * group * run_pages pages, <= 112 KiB | 2 batches | out dtype pages | port reader | port sender | none: the reader fills batch k+1 while the sender sends k (example measured 4 per batch best) |
| stats landing L[G] | G * Mt * NG * 128 B (persistent L1 scratch tensor) | G slots | fp32 bytes | upstream port (fabric) / own port (from hub) | own port sender | none: must sit at one address on every chip (fabric destination) |

## Hub core

| Buffer | Capacity | Format | Producer | Consumer | Shares with / why not |
|---|---|---|---|---|---|
| S[G] | G * Mt * NG * 128 B (same scratch tensor as the landing) | fp32 bytes | workers (own slot), ports (remote slots) | workers, stats ports | none |

## Data-movement budget (per chip, perf case)

| Tensor | DRAM crossings | Cross-core | Notes |
|---|---|---|---|
| x | read once (880 tiles) | — | resident in worker L1 for both passes |
| gamma | each worker reads its C tiles once: 44 distinct tiles, each read by the 20 row groups that own its column (880 tile reads) | — | reuse-shared along rows: a multicast is deferred (off the critical path: it overlaps the x read) |
| out own slice | written once (880), read once by the ports (880) | — | the read-back is the relay design's cost (perf lamp) |
| out remote slices | written by the fabric (2640) | — | relays read landed slices back: chip p relays sum over its schedule (<= 1760 tiles) |
| partials | none (L1) | 20 x 5 x 128 B to the hub, G-1 blocks from ports to the hub, one multicast of G x 20 x 5 x 128 B (51 KiB) from the hub to the grid | fp32 on the wire |

Cheapest-traffic split considered: R1 (normalize own slice, gather normalized slices) moves the minimum fabric bytes
(the slices themselves, + M*NG*4 B of stats per chip) and the minimum local work (each element normalized once in the
group); R2 (gather raw, normalize everywhere) moves the same fabric bytes and 4x the compute + a DRAM re-read of the
gathered rows — rejected.
