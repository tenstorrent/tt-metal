# L1 ledger: swa_halo_attention

Axes (op_design.md, Blocking Model): `m` query tile-rows (band per core), `h` q heads (HEADS_PER_CORE per core),
`n` key window (5 tiles), `d` qk dim (6 tiles), `v` v dim (4 tiles). Tiles: bf16 2048 B, fp32 4096 B, bf8 1088 B.

## Worker cores

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_q | 6·Q_DEPTH (Q_DEPTH=2) | 6 | {m: streams → 1, h: streams → 1, d: spans → 6, n: —, v: —} | bf16 | reader | compute | item | none: double buffer so the next head's q read overlaps compute |
| cb_k | 6·R_MAX (R_MAX = band_max + 8) | 6·R_MAX | {m: spans → band + 4 halo (+4 at a run boundary), d: spans → 6, h: — (shared by 4 heads), n: — , v: —} | bf16 | reader | compute | call | none: resident window region, addressed by base offset, must not wrap |
| cb_v | 4·R_MAX | 4·R_MAX | {m: spans → band + 8, v: spans → 4, h: —, n: —, d: —} | bf16 | reader | compute | call | none: same reason as cb_k (different page set, used in pv) |
| cb_mask | 5·MASK_DEPTH (2) | 5 | {n: spans → 5, m: streams → 1, h: — (held across 4 heads)} | bf16 | reader | compute | per qt | none: double buffer for the next qt |
| cb_col0 | 1 (constant mask) | 1 | {all: —} | bf16 | reader | compute | start | none: consumed once before cb_sinkt exists |
| cb_sink_in | HEADS_PER_CORE | HEADS_PER_CORE | {h: spans → 4} | fp32 (input tensor format) | reader | compute | start | none: read once |
| cb_scaler | 1 (constant) | 1 | {all: —} | bf16 | reader | compute | call | none |
| cb_meta | 1 page of 4·ceil16(band_max) B | 1 | {m: spans → band} | uint32 | reader | compute | start | none |
| cb_sinkt | HEADS_PER_CORE | HEADS_PER_CORE | {h: spans → 4} | fp32 | compute | compute | call | none: resident across all items |
| cb_s | 5 | 5 | {n: spans → 5, m/h: streams → 1} | fp32 (fp32 DEST) | compute | compute | item | could alias cb_o (disjoint lifetime) — kept separate: helpers own wait/pop per CB, aliasing two FIFOs corrupts state |
| cb_sm | 6 | 6 | {n: spans → 5 + sink} | fp32 | compute | compute | item | none: live across max and exp |
| cb_max | 1 | 1 | {n: reduced} | fp32 | compute | compute | item | none |
| cb_p | 6 | 6 | {n: spans → 5 + sink} | fp32 | compute | compute | item | none: live across sum and pv |
| cb_rsum | 1 | 1 | {n: reduced} | fp32 | compute | compute | item | none |
| cb_o | 4 | 4 | {v: spans → 4} | fp32 | compute | compute | item | see cb_s |
| cb_out | 4·OUT_DEPTH (2) | 4 | {v: spans → 4, m/h: streams → 1} | bf16 (output dtype) | compute | writer | item | none: double buffer for the write |
| cb_scalar_rd | 3 × 64 B | 3 | {all: —} | uint32 | reader | reader | start | none (private landing slot) |
| cb_mask_tbl | 5 (constant) | 5 | {all: —} | bf16 | reader | reader | call | none (private source of cb_mask copies) |

Symbol table: band_max = ceil(80 / cores_per_stream) = 3 (cores_per_stream = 29 on a 12×10 grid, ≥ 20 on any
grid the op accepts); R_MAX = band_max + 8 = 11; HEADS_PER_CORE = 4.

Footprint per worker core (bytes):
2048·(12 + 66 + 44 + 10 + 1 + 1 + 5 + 8) + 4096·(4 + 4 + 5 + 6 + 1 + 6 + 1 + 4) + 64·3 + 64
= 2048·147 + 4096·31 + 256 ≈ 301 KB + 127 KB = **~428 KB** (cb_k/cb_v scale with band_max; everything else is constant).

## Ring core

| CB | Capacity | Live set | Axis accounting | Format | Producer | Consumer | Lifetime | Shares with / why not |
|---|---|---|---|---|---|---|---|---|
| cb_rin | 20 | 10 | {kv tile-row of one kv head: spans → 10} | bf8 | ring reader | ring compute | phase A | none: double buffer |
| cb_rout | 20 | 10 | same | bf16 | ring compute | ring writer | phase A | none |
| cb_nin | 20 | 10 | same | bf16 | ring reader | ring compute | phase B | could alias cb_rout (disjoint phases) — kept apart for simplicity, ring core L1 is otherwise idle |
| cb_nout | 20 | 10 | same | bf8 | ring compute | ring writer | phase B | could alias cb_rin — same |
| cb_rmw | 1 | 1 | one ring tile | bf8 | writer | writer | phase B | none (private) |
| cb_scalar | 3 × 64 B | 3 | — | uint32 | each kernel | itself | start | none |

Total ≈ 20·(1088 + 2048 + 2048 + 1088) + 1088 + 192 ≈ 127 KB.

## Fabric cores

| CB | Capacity | Live set | Axis accounting | Format | Producer | Consumer | Lifetime | Shares with / why not |
|---|---|---|---|---|---|---|---|---|
| cb_stage | 20 | 20 | one kv tile-row, both kv heads, 10 col tiles | bf16 | fabric kernel | fabric kernel | per sent row | none (private staging) |
| cb_scalar | 3 × 64 B | 3 | — | uint32 | fabric kernel | itself | start | none |

Total ≈ 41 KB plus the fabric packet headers (pool, firmware-owned).

## Data-movement budget (per chip, perf case)

| Tensor | DRAM crossings | Bytes |
|---|---|---|
| q | 1 | 15,728,640 |
| out | 1 | 10,485,760 |
| kv | ~4.8 (band + 4 halo rows per core; 2 head-half streams per kv group) | ~15.8 MB |
| ring | read 1 (80 bf8 tiles), RMW ≤ 100 tiles | ~0.2 MB |
| scratch | ring-old 80 tiles written + read by ≤ 32 cores; peer rows ≤ 260 tiles written by the fabric, read by ≤ 32 cores | ~1-2 MB |
| fabric | ≤ 13 kv tile-rows × 20 tiles × 2 KB per chip | ≤ 532 KB |

Cheapest-traffic split considered: kv read once per kv group and shared L1-to-L1 between the head-half cores of a
band and the next band's core (kv ×1 instead of ×~5, -12.5 MB/chip): deferred (regime table), Phase 0 keeps cb_k /
cb_v as resident, never-wrapped regions so a neighbour could read them in place.
