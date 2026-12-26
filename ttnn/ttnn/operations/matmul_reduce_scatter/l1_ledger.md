# L1 ledger: matmul_reduce_scatter

Axes: m (bm per core), n (bn per core), k (kb per K-block, nkb = Kt/kb), slice (G steps per round), round.
`P = bm·bn` tiles (one piece). Tile bytes: A `ta` (bf16 2048, bf8b 1088), W `tw` (bf16 2048, bf8b 1088, bf4b 576),
fp32 4096, out `to` (bf16 2048 / fp32 4096).

## Matmul cores

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_act | resident: `nkb·kb·bm`; streamed: `D_STREAM·kb·bm` | resident: whole slab (reused by G MMs); streamed: 1 K-block + 1 in flight | {m: spans bm, n: —, k: spans Kt (resident) / streams kb, slice: resident across (scatter -1), round: streams} | A dtype | reader | compute | call | none: live with cb_wgt in every MM |
| cb_wgt | resident (scatter -2): `nkb·kb·bn`; else `D_STREAM·kb·bn` | same | {m: —, n: spans bn, k: spans/streams, slice: resident across (scatter -2), round: streams} | W dtype | reader | compute | call | none: live with cb_act |
| cb_spill | `P` if nkb > 1 else 0 | one piece between K-blocks | {m: spans, n: spans, k: —, slice: streams, round: streams} | Float32 (UnpackToDestFp32: lossless reload, exactness fact 1) | compute | compute | per MM | cannot share cb_partial: cb_partial must NOT be UnpackToDestFp32 (its tiles are FPU add operands, truncated to tf32 exactly as stock) |
| cb_partial | `n_partial·P` (n_partial ≤ G MMs that are summed later) | all summed pieces of a round (MM_LEAD = G) | {m: spans, n: spans, k: —, slice: spans n_partial, round: streams} | Float32 (exactness: partial packed fp32) | compute | compute | round | cannot share cb_send: both live during the add phase |
| cb_send | `D_SEND·P`, D_SEND = sends per round (≤ G-1) | sends of one round awaiting the port | {m: spans, n: spans, k: —, slice: spans sends, round: streams} | Float32 (wire carries fp32 partials) | compute | writer | round | spans the port cores too (same address everywhere; the port pulls it by address); not shareable with landing (live together) |
| cb_land_fwd | `D_ROUND·A_f·P` | arrivals of D_ROUND rounds | {m: spans, n: spans, k: —, slice: spans A_f, round: spans D_ROUND} | Float32 | writer | compute | rounds | spans the port cores; identical size on every chip so remote chips write it by address; distinct from bwd (separate arrival ordinals/counters) |
| cb_land_bwd | `D_ROUND·A_b·P` | same | same with A_b | Float32 | writer | compute | rounds | same |
| cb_sum1 | `P` if the final step has both arrivals | `add(P, F)` | {m: spans, n: spans, k: —, slice: one, round: streams} | Float32 (stock packs the intermediate fp32) | compute | compute | final step | could alias cb_spill (disjoint lifetime: spill lives inside an MM, sum1 inside the final add) — kept separate in Phase 0: the spill CB carries UnpackToDestFp32 and sum1 must not |
| cb_out | `2·P` | one piece + next | {m: spans, n: spans, k: —, slice: one, round: streams} | out dtype | compute | writer | final step | none |

## Port cores

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_stage | `D_STAGE·npk`, npk = ceil(P·4096 / pkt) | packets of 2 pieces | {m, n: spans (piece), k: —, slice: streams, round: streams} | raw bytes (fp32 tiles) | port reader | port sender | call | only CB on the port |

L1 scratch (not CBs): mailbox words on ports (`n_served · 16 B`), global semaphores (ready/credit on ports, arrival fwd/bwd on matmul cores).

## Symbols

| Symbol | Bound | Predicate |
|--------|-------|-----------|
| bm, bn | ≥ 1, chosen so the total ≤ L1_BUDGET | `make_plan` |
| n_partial, D_SEND, A_f, A_b, sum1 | group-wide max over the chips (every chip declares the same CB list) | `group_caps` |
| kb | divisor of Kt, ≤ KB_MAX = 16 | `_plan_split` |
| n_partial, D_SEND, A_f, A_b | ≤ G | schedule (every chip handles G slices per round) |
| D_ROUND | min(R, 2) | plan |
| D_STREAM, D_STAGE | 2 | constants |

## Total per matmul core

`res_or_stream(A) + res_or_stream(W) + 4096·P·(spill + n_partial + D_SEND + D_ROUND·(A_f+A_b) + sum1) + 2·P·to ≤ L1_BUDGET`
(scales with P = bm·bn; the resident slab with Kt·b). Perf focus, middle chip: A resident 229 KB + W 2·14·4·1088 = 122 KB
+ 4096·8·(1 + 4 + 3 + 5 + 1) = 459 KB + 64 KB out ≈ 874 KB.

## Data-movement budget

| Tensor | DRAM crossings | Cross-core / fabric |
|--------|---------------|---------------------|
| A | 1 (resident; streamed: ≤ G per round) | gx-way row multicast |
| W | 1 (scatter -1; scatter -2 resident) | gy-way column multicast |
| partials | 0 | one NoC read by the port per send, one fabric hop per send |
| out | 1 | — |

Cheapest-traffic split considered: the chosen one — partials never cross DRAM, A and W once each. The only cheaper
transport would compact the fp32 wire to the 24 significant bits the receiver's tf32 unpack uses (−25% link bytes);
recorded as a perf idea, not Phase 0.
