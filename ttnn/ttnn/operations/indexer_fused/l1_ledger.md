# L1 Ledger: indexer_fused (Phase 0, regime R0)

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes (from op_design.md Blocking Model):
`a_row`, `hs_k`, `kw_col`, `ln_ch`, `q_row`, `q_k`, `q_col`, `entry`. Device axes (`tp_rank`, `sp_chip`) never scale a
buffer and are omitted from axis accounting by construction (one program per device).

Symbols: `R = rows_per_a_core`, `E = 4 + Hw`, `Rb`, `Kt_a`, `kb_a`, `kb_q`, `C = q_cols_per_core`, `depth_q = depth_a = depth_port = 2`,
`R_fin_k ≤ R`, `L` links. Format widths: bf16 2048 B, bf8 1088 B, fp32 4096 B.

## Q core (64 cores)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_qr_block` | `depth_q·Rb·kb_q` | `2·Rb·kb_q` (one block computing, one landing) | {q_row: spans → Rb, q_k: streams → kb_q window, q_col: — (independent of columns), others: n/a on Q cores} | Float16_b (input dtype, never through DEST) | reader | compute | call | none — double buffering is the overlap lamp's subject; concurrent with `cb_wqb_block` |
| `cb_wqb_block` | `depth_q·kb_q·C` | `2·kb_q·C` | {q_k: streams → kb_q, q_col: spans → C, q_row: —} | Bfp8_b (input) | reader | compute | call | none — concurrent with `cb_qr_block` |
| `cb_q_interm` | `Rb·C` | `Rb·C` (the accumulating output block) | {q_row: spans → Rb, q_col: spans → C, q_k: — (accumulated over)} | Float32 if `fp32_dest_acc_en` else Float16_b (follows DEST) | compute | compute | call | cannot be `cb_q_out`: bf8 out would round every K-block spill |
| `cb_q_out` | `Rb·C` | `Rb·C` | {q_row: spans → Rb, q_col: spans → C, q_k: —} | Bfp8_b (output ABI) | compute | writer | call | could alias `cb_qr_block`'s first slot after the last K block, rejected: differing page format and the 11 KiB saving is not needed |

Q total: `2·Rb·kb_q·2048 + 2·kb_q·C·1088 + Rb·C·(4096|2048) + Rb·C·1088`.
Kimi (Rb 5, kb_q 8, C 2): 160 KiB + 34 KiB + 40 KiB + 10.6 KiB ≈ 245 KiB. Largest INPUT (S=2560, Rb 20, kb_q 8): 640 + 34 + 160 + 42 ≈ 876 KiB (fits; clamp `kb_q` if the budget shrinks). Scales with Rb·kb_q (q_row x q_k) and Rb·C.

## Injector cores (qr: 1, [wk|wp]: 1)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_qr_stage` | `depth_q·Rb·kb_q` | `2·Rb·kb_q` | {q_row: spans → Rb, q_k: streams → kb_q, q_col: —} | Float16_b | reader (injector) | reader (same kernel, multicast source) | call | single-kernel staging; must equal `cb_qr_block`'s page layout (multicast writes it verbatim) |
| `cb_wkwp_stage` | `depth_a·kb_a·max(ceil(4·1088/2048), Hw)` (2 KiB pages) | one wk or wp round x 2 | {hs_k: streams → kb_a, kw_col: spans → 4 or Hw, a_row: —} | raw bytes (bf8 wk rounds and bf16 wp rounds share it sequentially) | reader (injector) | reader (same kernel) | call | wk and wp rounds share one buffer: disjoint in time (wk stream completes first) |

## A core (num_a_cores; Kimi 20)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_meta` | 1 | 1 | {all: —} constant | UInt32 (32 B page) | reader | compute | call | constant-size scratch; cannot share with `cb_meta_writer` (different producer kernel) |
| `cb_meta_writer` | 1 | 1 | {all: —} | UInt32 | writer | writer | call | one producer/consumer per CB |
| `cb_hidden_band` | `R·Kt_a` | `R·Kt_a` (resident: consumed twice) | {a_row: spans → R, hs_k: spans → Kt_a (predicate: `R·Kt_a·2048 ≤ A budget`), kw_col: —, ln_ch: —, entry: —} | Float16_b (input) | reader | compute | both matmul passes | not double-buffered: resident by design (no second DRAM read); disjoint in time with the LayerNorm CBs but differs in format from all of them |
| `cb_wk_block` | `depth_a·kb_a·4` | `2·kb_a·4` | {hs_k: streams → kb_a, kw_col: spans → 4, a_row: —} | Bfp8_b (input) | reader (mcast credit) | compute | pass 1 | could alias `cb_wp_block` (pass 1 vs pass 2), rejected: differing page format and page size |
| `cb_wp_block` | `depth_a·kb_a·Hw` | `2·kb_a·Hw` | {hs_k: streams → kb_a, kw_col: spans → Hw, a_row: —} | Float16_b (input) | reader (mcast credit) | compute | pass 2 | see `cb_wk_block` |
| `cb_k_partial` | `R·4` | `R·4` | {a_row: spans → R, kw_col: spans → 4, ln_ch: spans → 4, hs_k: — (accumulated)} | Float32 (A DEST is always fp32) | compute | compute | call (partial → fin sum → centered, in place with real credit) | already absorbs the fin sum and the centered rows (in-place pattern) |
| `cb_w_partial` | `R·Hw` | `R·Hw` | {a_row: spans → R, kw_col: spans → Hw, hs_k: —} | Float32 | compute | compute | call | concurrent with `cb_k_partial` (k relays/fin run after the w matmul) |
| `cb_kw_send` | `R·E` | ≤ `R·E` (all sends of the call; the port pulls asynchronously, no wrap within a call) | {entry: spans → all entries, a_row: spans → R, kw_col: spans → E} | Float16_b (transport dtype; deliberate 16-bit page under fp32 DEST — partials may travel in bf16) | compute | writer | call | cannot alias landing CBs: concurrent (a relay reads landing and writes send) |
| `cb_landing_k_fwd` / `cb_landing_k_bwd` | `R·4` each | `R·4` each | {a_row: spans → R, kw_col: spans → 4, entry: one per row} | Float16_b (fabric payload, never through DEST) | reader (credit only) | compute | call | concurrent with each other (fin combines both); fixed same-address landing |
| `cb_landing_w_fwd` / `cb_landing_w_bwd` | `R·Hw` each | `R·Hw` each | {a_row: spans → R, kw_col: spans → Hw} | Float16_b | reader (credit only) | compute | call | separate from k landing so the k chain never waits on w arrivals |
| `cb_ln_stat` | `R` | `R_fin_k` (mean, then rstd — FIFO, disjoint) | {a_row: spans → R, ln_ch: — (reduced)} | Float32 | compute | compute | fin | mean and rstd share it (disjoint lifetimes) |
| `cb_k_sq` | `R·4` | `R_fin_k·4` | {a_row: spans → R, ln_ch: spans → 4} | Float32 | compute | compute | fin (center → variance) | could alias `cb_hidden_band` (band dead by then), rejected: differing page format; 16 KiB |
| `cb_gamma` / `cb_beta` | 4 each | 4 each | {ln_ch: spans → 4, a_row: — (row broadcast)} | Float16_b (input) | reader | compute | fin | constant (D = 128) |
| `cb_reduce_scaler` | 1 | 1 | {all: —} constant | Float16_b (packed scaler, pool-type-aware) | reader | compute | call | constant |
| `cb_k_cache` | `R·4` | `R_fin_k·4` | {a_row: spans → R, ln_ch: spans → 4} | Bfp8_b (cache ABI) | compute | writer | fin | pack into the destination format directly; no bf16 staging |
| `cb_weights_out` | `R·Hw` | `R_fin_w·Hw` | {a_row: spans → R, kw_col: spans → Hw} | Float16_b (output ABI) | compute | writer | fin | fin-w combine packs straight into it (no separate sum CB) |

A total: `R·Kt_a·2048 + 2·kb_a·4·1088 + 2·kb_a·Hw·2048 + R·4·4096·2 (k_partial, k_sq) + R·Hw·4096 + R·E·2048 (send) + 2·R·E·2048 (landing) + R·4096 + 8·2048 + 2048 + R·4·1088 + R·Hw·2048 + 64`.
Kimi (R 1, Kt_a 56, kb_a 4, Hw 1): 112 + 34 + 16 + 32 + 4 + 10 + 20 + 4 + 16 + 2 + 4.3 + 2 ≈ 257 KiB. S=2560 (R 3): ≈ 336 + 34 + 16 + 96 + 12 + 30 + 60 + 12 + 18 + 13 + 6 ≈ 633 KiB.
Scales with R·Kt_a (a_row x hs_k: the resident band — dominant), R·E (entries), kb_a (multicast rounds).

## Port core (2·L per chip with two neighbours)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_port_stage` | `depth_port·4` | `2·4` (one entry sending, one being pulled) | {entry: streams → 1 entry window, kw_col: spans → max(4, Hw) (one entry), a_row: —} | Float16_b (payload bytes) | reader (port) | writer (port sender) | call | none: the double buffer is what overlaps pull and send |
| `cb_port_mailbox` | `ceil(num_a_cores / L)` (16 B pages) | same | {entry: — (one counter per served A core), others: —} bounded by `num_a_cores` | UInt32 counters (not CB credit) | remote A writers (NoC incs) | reader (port) | persistent across calls, re-armed by subtraction | pins a same-address region; cannot be a semaphore array (16-id limit per core) |
| `cb_port_meta` | 1 | 1 | {all: —} | UInt32 | reader (port) | reader (port) | call | constant |

Port total ≈ 16 KiB + 16·ceil(num_a_cores/L) B + 32 B; fabric packet headers from the fabric header pool (not CBs).

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `Rb = S/(32·G)` | ≤ 20 for every INPUTS entry at G=4 (S ≤ 2560); ≤ 40 at G=2 | `S % (32·G) == 0` (ValueError otherwise); INPUTS max S = 2560 |
| `R = ceil(S_t / num_a_cores)` | ≤ 4 for S ≤ 2560 with ≥ 20 A cells | `num_a_cores = min(S_t, a_region_cells)`, host check `R·Kt_a·2048 ≤ A budget` |
| `Kt_a = Hs/32` | ≤ 56 (Hs ≤ 1792 in INPUTS) | `Hs % 32 == 0`; band predicate above |
| `Kt_q = Q/32` | ≤ 64 | `Q % 32 == 0`; only `kb_q` blocks of it are resident |
| `kb_a` | 4 | divisor of `Kt_a` |
| `kb_q` | 8 | divisor of `Kt_q`, `2·Rb·kb_q·2048 ≤ Q budget` |
| `C = ceil(H·4 / num_q_cores)` | 2 (H 32), 4 (H 64) | `H % 32 == 0`, `num_q_cores = 64` |
| `Hw = H/32` | 1 or 2 | `H % 32 == 0` |
| `E = 4 + Hw` | ≤ 6 | — |
| `L` | 1..`L_disc` | `num_links ≤ L_disc` (ValueError) |
| `num_a_cores` | ≤ 27 on an 11x10 grid | grid layout |

Per-core totals: Q ≈ `4·Rb·kb_q KiB + 2.1·kb_q·C KiB + Rb·C·(5.1|3.1) KiB` (dominant: q_row x q_k); A ≈ `2·R·Kt_a KiB + 30·R KiB + 8.5·kb_a KiB + 20 KiB` (dominant: a_row x hs_k); port ≈ 16 KiB. All ≤ 900 KiB on every INPUTS entry, under the 1.5 MB Blackhole L1.

## Data-movement budget (Kimi K3.1, S = 640, G = 4, per chip)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| hidden_states (2.29 MB) | 1 | each row band read once by its A core; the second matmul pass re-pushes the resident band | 0 |
| qr (0.49 MB) | 1 | read once by the qr injector | multicast once to 64 Q cores (one tree, ≤16 KiB transfers) |
| wk (0.24 MB) + weights_proj (0.11 MB) | 1 | read once by the [wk\|wp] injector | multicast once to the A cores |
| wq_b (6.68 MB) | 1 | each Q core reads only its columns | 0 |
| k_norm γ, β (16 KiB) | Rb (one read per A core holding a fin-k row; Kimi 5 per chip) | 16 KiB per fin core is below the cost of a third multicast channel; 80 KiB per chip | 0 |
| positions (12 B) | 1 per kernel that needs them | must be read on device every call | 0 |
| k / w partials | 0 | resident in L1 until sent or summed | A → port pulls: 15 rows x 10 KiB = 150 KiB; fabric: ring (G-1)/2·B per link direction (B = 51 KiB) |
| q (0.70 MB out) | 1 write | packed bf8 straight to DRAM | 0 |
| weights (10 KiB out) | 1 write | | 0 |
| cache window (21.8 KiB out) | 1 write | only this device's stripe rows in the window | 0 |

Totals per chip: DRAM ≈ 10.6 MB (reads 9.9 MB, writes 0.73 MB) → 20.7 µs at 512 GB/s (roofline.py DRAM bound 20.6 µs);
cross-core NoC ≈ 0.49 MB + 0.36 MB multicast + 0.15 MB pulls; fabric ≈ 0.15 MB sent per chip.

> Cheapest-traffic split considered: R0 (this design) — it is the minimum on DRAM and fabric; R3/R4 tie on DRAM and add NoC traffic. Implemented: R0. Nothing deferred for traffic reasons; R3/R4 are deferred for critical-path reasons (op_design.md Regimes).

### Data-movement search (`estimate.py sweep --phase Planner`, recorded in `dm_estimates.json`)

| Group (sweep id) | Rank | Knobs | pass_ns | tie_with_best | L1 B/core |
|------------------|------|-------|---------|---------------|-----------|
| wq_b stream (`b3912789`) | 1 | contiguous 2 cols, 64 cores, batch 8, NoC0 | 15673 | yes | 8704 |
| | 2 | batch 16 | 15676 | yes | 17408 |
| | 3 | batch 4 | 15821 | yes | 4352 |
| | 4 | 96 cores, batch 16 | 16019 | yes | 17408 |
| hidden stream (`fd7c65aa`) | 1 | 40 cores, batch 4, NoC0 | 5726 | yes | 8192 |
| | 2 | **20 cores, batch 8, NoC0** (Phase 0: one row per A core) | 5844 | yes | 16384 |
| q write (`085af8da`) | 1 | 64 cores, batch 10, NoC1 | 1910 | yes | 10880 |
| | 2 | batch 2 | 2025 | yes | 2176 |
| qr multicast (`6f5c20db`) | 1 | 16 KiB transfers, batch 4, NoC0 | 16851 | yes | 65536 |
| | 2 | 16 KiB, batch 2, NoC0 | 18063 | yes | 32768 |
| [wk\|wp] multicast (`09753f04`) | 1 | 16 KiB, batch 4, NoC0 | 15043 | yes | 65536 |
| | 2 | 16 KiB, batch 2, NoC0 | 15894 | yes | 32768 |
| per-tile multicasts (`59183906`, `8cdb02df`) | — | 2 KiB transfers | 72784 / 68343 | no | — |

Phase 0 builds rank 1 of each (hidden: the tied rank 2, which is the 20-core one-row-per-A-core layout the Blocking Model fixes; multicast: one ≤16 KiB transfer per round with up to 4 rounds between barriers). Refused by the tool: multicast transfers above 16 KiB (12 candidates per multicast sweep); the fabric transport (no family) is taken from `fabric_ring_exchange` measurements instead (relay 1 link: 128 B 5.38 µs, 32 KiB 7.33 µs per whole call; a second link does not help at these sizes).

## Implementation deltas (Phase 0 as built)

| CB / buffer | Change vs the plan above | Why |
|-------------|--------------------------|-----|
| `cb_kw_send`, `cb_landing_{k,w}_{fwd,bwd}` | backed by one persistent L1 height-sharded scratch on the A cells (`3·R·E` exchange tiles per cell; send at 0, landings after it) via `cb_descriptor_from_sharded_tensor` | the port and the neighbour's sender need host-known addresses, identical on every chip; one resource set per mesh, evicted on a shape change |
| `cb_port_mailbox` | a persistent L1 height-sharded uint32 tensor on the port cores (16 B per served cell), not a CB | remote incs target a host-known address; re-armed by subtraction |
| `cb_k_sum` (new, Float32, `R·4`) | the FIN sum is packed here instead of in place in `cb_k_partial` | rows of one cell have different roles; `cb_k_partial` stays resident (unpack-to-dest fp32, copy-only) for every role |
| `cb_k_cent` (new, Float32, `R·4`) | centered rows; reused as the gamma-product target | shares with `cb_k_sq` by alternating: sq -> var reduce (popped) -> `·rstd` into `cb_k_sq` -> `·gamma` into `cb_k_cent` -> `+beta` into `cb_k_cache` |
| `cb_port_desc` (new, 32 B pages, `DEPTH_PORT`) | per staged entry: destination cell, landing, counter, bytes; bytes = 0 ends the call | port reader -> sender handoff; ring in lockstep with `cb_port_stage` |
| `cb_port_meta` | `64 + slots·16·(1 + 2R)` B: position scratch + per-cell / per-entry tables | the tables overflowed the NCRISC stack (hang) |
| `cb_meta` / `cb_meta_writer` | 64 B / 3·64 B pages | one position word per 64 B (DRAM read alignment) |
| Q group CBs | also declared on the qr injector; A group CBs also on the [wk\|wp] injector | the injector's own CB is the multicast staging slot, at the receivers' address |
| `depth_port` | 8 (was 2) | the port batches every posted entry with one read barrier / one flush |
| `kb_a` | `KB_A_MAX` = 14 (Kimi: 4 multicast rounds instead of 14) | measured 55.1 -> 44.6 µs fastest chip (perf_measure, 5 experiments) |
| `kb_q` | largest divisor of `Kt_q` <= 8 whose Q footprint fits the free L1 (G=2, S=2560: 6) | mechanism cap; `kb_q` > 8 breaks the q tolerance at bf16 DEST |
