# L1 Ledger: indexer_fused (Phase 0 as built, regime R0)

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes (op_design.md Blocking Model):
`a_row`, `hs_k`, `kw_col`, `ln_ch`, `q_row`, `q_k`, `q_col`, `entry`. Device axes (`tp_rank`, `sp_chip`) never scale a
buffer and are omitted from axis accounting (one program per device).

Single source: every locally allocated Q / A CB size is defined once, in `_q_cbs` / `_a_cbs`
(`indexer_fused_program_descriptor.py`); the host L1 budget check and the program both read those tables.

Symbols: `R = rows_per_a_core`, `E = 4 + Hw`, `Rb`, `Kt_a`, `kb_a` (largest divisor of `Kt_a` ≤ `KB_A_MAX` = 14),
`kb_q` (largest divisor of `Kt_q` ≤ `KB_Q_MAX` = 4 that fits; Refinement 4: 8 → 4), `C = q_cols_per_core`, `DEPTH_Q = DEPTH_A = 2`,
`DEPTH_WQB = 1` (used only with `WQB_ON_WRITER`),
`DEPTH_PORT = 8`, `R_fin_k ≤ R`, `L` links. Format widths: bf16 2048 B, bf8 1088 B, fp32 4096 B.

## Q core (64 cores; the qr senders (`QR_SENDERS_MAX`, default one core on the free row below the Q rectangle) declare the same CBs: their `cb_qr_block` / `cb_q_rot` / `cb_q_trans` / `cb_q_rope_cs` slots are the multicast staging slots)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_qr_block` | `DEPTH_Q·Rb·kb_q` | `2·Rb·kb_q` (one block computing, one landing) | {q_row: spans → Rb, q_k: streams → kb_q window, q_col: —} | qr dtype (input, never through DEST) | reader (mcast credit) / injector (source) | compute | call | none — the double buffer lets the injector multicast block k+1 during compute of k |
| `cb_wqb_block` | `DEPTH_Q·kb_q·C` (`DEPTH_WQB·kb_q·C` with `WQB_ON_WRITER`, `WQB_READ_AHEAD·kb_q·C` when `WQB_READ_AHEAD` > 1; `wqb_depth()`) | `2·kb_q·C` | {q_k: streams → kb_q, q_col: spans → C, q_row: —} | weight dtype (input) | reader (writer with `WQB_ON_WRITER`) | compute | call | none — concurrent with `cb_qr_block` |
| `cb_q_interm` | `Rb·C` | `Rb·C` (the accumulating output block) | {q_row: spans → Rb, q_col: spans → C, q_k: — (accumulated)} | Float32 (Q DEST is fp32: `Q_FP32_ACCUMULATE`) | compute | compute | call | cannot be `cb_q_out`: a bf8 out would round every K-block spill |
| `cb_q_out` | `Rb·C` | `Rb·C` | {q_row: spans → Rb, q_col: spans → C} | Bfp8_b (output ABI) | compute | writer | call | aliasing `cb_qr_block` rejected: differing page format; 11 KiB |

rope_hadamard (Refinement 1) Q core: `C = 4·heads_per_core` (whole heads: GLM/Kimi 32 Q cores, DeepSeek 64), `rr = rope_rows`
(largest divisor of Rb ≤ `ROPE_ROWS_MAX` = 2 that fits, jointly with `kb_q`), `dr = min(DEPTH_ROPE = 2, Rb/rr)`:

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_q_interm` | `Rb·C` | `Rb·C` | as above | Float32 | compute (matmul, tile-row major) | compute (rope stage, indexed) | call | rope reads it by offset: the fp32 matmul output is the rope input (no extra copy) |
| `cb_q_out` | `dr·rr·C` | one chunk computing, one writing | {q_row: streams → rr window, q_col: spans → C} | Bfp8_b | compute (rope matmul) | writer (flush per chunk) | call | chunked so the writes overlap the rope compute (measured win) |
| `cb_q_rope_cs` | `dr·4·rr` | `4·rr` per chunk (cos rows, then sin rows) | {q_row: streams → rr} | Float16_b | reader (mcast credit) / qr injector (source slots) | compute | after the matmul | shared by every Q core of the chip: multicast once, never per-core DRAM reads |
| `cb_q_rot`, `cb_q_trans` | 16, 1 | 16, 1 | constant (D = 128) | Float16_b | reader (mcast credit) / injector source | compute (`build_rot_ext`) | rope stage | multicast once per chip |
| `cb_q_rot_ext` | 24 | 24 (`[T@Rot rows 0..1 ; Rot]`, 6 x 4) | constant | Float16_b | compute | compute (rope matmul in1, retained across chunks) | rope stage | one producer (compute builds both parts: matmul then copy) |
| `cb_q_rope_in` | `rr·heads·6` | one chunk | {q_row: spans → rr, q_col: heads x 6 K tiles} | Float16_b | compute (strided packs) | compute (rope matmul in0) | per chunk | bf16: the matmul's SrcB precision at HiFi2 |

GLM (Rb 5, rr 1, kb_q 4, C 4; kb_q 8 before Refinement 4): qr 80 + wq_b 34 + interm 80 + out 8.5 + cs 16 + rot/trans/ext 82 + rope_in 12 ≈ 313 KiB.
Kimi S=2560 on a 2x2 mesh (Rb 40, rr 2, kb_q 2): 320 + 17 + 640 + 17 + 32 + 82 + 24 ≈ 1.13 MiB (the case that forced the chunked
cs / output streams: whole-block cs + output was 1.51 MB at kb_q 1, over the ~1.30 MB budget).

Q total: `2·Rb·kb_q·2048 + 2·kb_q·C·w + Rb·C·(4096 + 1088)` (w = 1088 bf8 / 2048 bf16 weights).
Kimi (Rb 5, kb_q 4, C 2, bf8): 80 + 17 + 40 + 10.6 ≈ 148 KiB (kb_q 8: 245 KiB). S=2560 (Rb 20): 320 + 17 + 160 + 42 ≈ 539 KiB.
Scales with Rb·kb_q (q_row x q_k) and Rb·C; `kb_q` is clamped down when the budget does not hold it.

## A core (num_a_cores; Kimi 20; the [wk|wp] senders (`KW_SENDERS_MAX`, default one core at the port row's right end) declare the same CBs as their multicast staging slots)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_meta` | 1 (64 B page) | 1 | constant | UInt32 | reader | compute | call | one producer/consumer per CB |
| `cb_meta_writer` | 1 (192 B page) | 1 | constant | UInt32 | writer | writer | call | — |
| `cb_hidden_band` | `R·Kt_a` | `R·Kt_a` (resident: consumed by both matmul passes) | {a_row: spans → R, hs_k: spans → Kt_a} | Float16_b (input) | reader | compute | both passes | resident by design (no second DRAM read); bound: host check (ValueError when it does not fit; R ≤ 3 on INPUTS) |
| `cb_wk_block` | `DEPTH_A·kb_a·4` | `2·kb_a·4` | {hs_k: streams → kb_a, kw_col: spans → 4} | weight dtype | reader (mcast credit) | compute | pass 1 | aliasing `cb_wp_block` rejected: differing page format / size |
| `cb_wp_block` | `depth_wp·kb_a·Hw` (`depth_wp` = up to `DEPTH_WP_MAX` = 4, ≤ `Kt_a/kb_a`, as L1 allows; `DEPTH_A` without `EARLY_K_RELAY`) | `depth_wp·kb_a·Hw` | {hs_k: streams → kb_a, kw_col: spans → Hw} | Float16_b | reader (mcast credit) | compute | pass 2 | see above. Deep so the weights_proj multicast streams on while a k-relay cell waits for its k arrival (Refinement 3); Kimi: the whole pass (4 blocks) |
| `cb_k_partial` | `R·4` | `R·4` | {a_row: spans → R, kw_col: spans → 4} | Float32 (A DEST is always fp32) | compute | compute | call | resident for every role (unpack-to-dest fp32 copies read it by offset) |
| `cb_w_partial` | `R·Hw` | `R·Hw` | {a_row: spans → R, kw_col: spans → Hw} | Float32 | compute | compute | call | concurrent with `cb_k_partial` |
| `cb_k_sum` | `R·4` | `R_fin_k·4` | {a_row: spans → R, ln_ch: spans → 4} | Float32 | compute | compute | fin: sum → (x-mean)² → ·rstd | reused three times in FIFO order (replaces the former `cb_k_sq`); the 2nd/3rd reads are per-tile, so wrap is safe |
| `cb_k_cent` | `R·4` | `R_fin_k·4` | {a_row: spans → R, ln_ch: spans → 4} | Float32 | compute | compute | fin: x-mean → ·γ | concurrent with `cb_k_sum` (the square reads it while writing `cb_k_sum`) |
| `cb_ln_stat` | `3·R` | `R_fin_k` per push (mean, var, rstd) | {a_row: spans → R} | Float32 | compute | compute | fin | 3·R so no push wraps: the rstd read is indexed (Col broadcast, WaitUpfront) |
| `cb_gamma` / `cb_beta` | 4 each | 4 each | {ln_ch: spans → 4} | Float16_b | reader | compute | fin | constant (D = 128) |
| `cb_reduce_scaler` | 1 | 1 | constant | Float16_b | reader | compute | fin | — |
| `cb_k_cache` | `R·4` | `R_fin_k·4` | {a_row: spans → R, ln_ch: spans → 4} | Bfp8_b (cache ABI) | compute | writer | fin | packed in the destination format directly |
| `cb_weights_out` | `R·Hw` | `R_fin_w·Hw` | {a_row: spans → R, kw_col: spans → Hw} | Float16_b (output ABI) | compute | writer | fin | fin-w combine packs straight into it |
| `cb_kw_send`, `cb_landing_{k,w}_{fwd,bwd}` | `R·E`; `R·4` x2; `R·Hw` x2 | all entries of the call | {a_row: spans → R, kw_col: spans → 4 / Hw / E} | Float16_b (transport dtype; deliberate 16-bit page under fp32 DEST — partials may travel in bf16) | compute / writer (credit) | writer / compute | call | not local CBs: views into the per-call exchange scratch (below) |

rope_hadamard A cells (fin-k rows only use them; every cell receives the rotation multicast):

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_k_norm` | `R·4` | `R_fin_k·4` | {a_row: spans → R, ln_ch: spans → 4} | Float32 | compute (LayerNorm + β) | compute (rope, indexed) | fin | `cb_k_sum` / `cb_k_cent` rejected: their FIFO reuse wraps when `R_fin_k < R`, and the rope reads by offset |
| `cb_a_rope_cs` | `4·R` | `4·R_fin_k` (cos rows, then sin rows) | {a_row: spans → R} | Float16_b | reader (DRAM, own rows' positions) | compute | fin | per-row: not shared across cells |
| `cb_a_rot`, `cb_a_trans`, `cb_a_rot_ext` | 16, 1, 24 | same | constant | Float16_b | reader (mcast credit) / compute | compute | fin | multicast by the [wk\|wp] injector after the weights |
| `cb_a_rope_in` | `6·R` | `6·R_fin_k` | {a_row: spans → R} | Float16_b | compute | compute (rope matmul) | fin | — |

A rope adds `R·4·4096 + 4R·2048 + 41·2048 + 6R·2048` (R 1: 122 KiB; R 3: 202 KiB).

A local total: `R·Kt_a·2048 + 2·kb_a·(4·w + Hw·2048) + R·(4·3 + Hw + 3)·4096 + R·(4·1088 + Hw·2048) + 9·2048 + 256`.
Kimi (R 1, Kt_a 56, kb_a 14, Hw 1, bf8): 112 + 119 + 56 + 64 + 6.3 + 18 ≈ 375 KiB; plus the exchange scratch 30 KiB.
Refinement 3: `cb_wp_block` at `depth_wp` instead of 2 adds `(depth_wp − 2)·kb_a·Hw·2048` (Kimi: +56 KiB → ≈ 431 KiB).
S=2560 (R 3): 336 + 175 + 192 + 19 + 18 ≈ 740 KiB; plus scratch 90 KiB.
Scales with R·Kt_a (the resident band — dominant) and kb_a (multicast rounds).

## Exchange scratch (per call) and mesh resources (per mesh)

| Buffer | Size per core | Cores | Lifetime | Why |
|--------|---------------|-------|----------|-----|
| exchange scratch (`Exchange`) | `3·R·E` bf16 tiles: send `R·E`, landings `2·4R + 2·Hw·R` | A cells | allocated by each call (an op intermediate) | landing addresses must be equal on every chip: one mesh allocation gives that; the ready fence keeps every neighbour write inside this call's program |
| arrival counters (4 global semaphores) | 4 words | the whole A region | per mesh, never freed by a call | remote fabric incs; re-armed by subtraction |
| ready counter (1 global semaphore) | 1 word | the port row | per mesh | ready fence |
| port mailboxes | `a_region_cells·16` B (432 B) | the port row | per mesh | A writers' post counters; re-armed by subtraction |

Mesh resources do not depend on the call shape, so no call frees a buffer that an earlier call allocated (graph-capture
L1 accounting stays non-negative, and nothing is reallocated when the shape or link count changes).

## Port core (2·L per chip with two neighbours)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_port_stage` | `DEPTH_PORT·max(4, Hw)` | up to `DEPTH_PORT` entries (one batch) | {entry: streams → DEPTH_PORT window, kw_col: spans → one entry} | Float16_b (payload bytes) | port reader | port sender | call | the batch ring is what overlaps pull and send |
| `cb_port_desc` | `DEPTH_PORT` (32 B pages) | same | in lockstep with `cb_port_stage` | UInt32 | port reader | port sender | call | — |
| `cb_port_meta` | 1 page of `64 + slots·16·(1 + 2R)` B | 1 | per-call tables (served cells, entries) | UInt32 | port reader | port reader | call | the tables overflowed the RISC stack |

Port total ≈ 64 KiB + 256 B + `slots·16·(1+2R)` B.

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `Rb = S/(32·G)` | ≤ 20 at G=4 (S ≤ 2560), ≤ 40 at G=2 | `S % (32·G) == 0` (ValueError otherwise) |
| `R = ceil(S_t / a_region_cells)` | ≤ 3 for S ≤ 2560 on 27 A cells | host budget check on `_a_cbs` (ValueError) |
| `Kt_a = Hs/32` | ≤ 56 in INPUTS | band predicate above |
| `Kt_q = Q/32` | ≤ 64 | only `kb_q` blocks resident |
| `kb_a` | ≤ 14 | divisor of `Kt_a` |
| `kb_q` | ≤ 4 | divisor of `Kt_q` that fits (`_q_cbs` under the budget) |
| `C = H·4 / 64` | 2 (H 32), 4 (H 64) | `H % 32 == 0` |
| `Hw = H/32`, `E = 4 + Hw` | Hw ≤ 2, E ≤ 6 | `H % 32 == 0` |
| `L` | 1..`L_disc` | ValueError above `L_disc` |

All per-core totals ≤ ~900 KiB on every INPUTS entry, under the Blackhole L1 budget.

## Data-movement budget (Kimi K3.1, S = 640, G = 4, per chip)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| hidden_states (2.29 MB) | 1 | each row band read once by its A core; the second matmul pass re-pushes the resident band | 0 |
| qr (0.49 MB) | 1 | read once by the qr sender(s) | multicast once to 64 Q cores on NoC1 (`QR_MCAST_NOC`) |
| wk (0.24 MB) + weights_proj (0.11 MB) | 1 | read once by the [wk\|wp] sender(s) | multicast once to the A cores on NoC1 (`KW_MCAST_NOC`) |
| wq_b (6.68 MB) | 1 | each Q core reads only its columns | 0 |
| k_norm γ, β (16 KiB) | Rb (one read per A core holding a fin-k row; Kimi 5 per chip) | 16 KiB per fin core is below the cost of a third multicast channel; 80 KiB per chip | 0 |
| positions (12 B) | 1 per kernel that needs them | must be read on device every call | 0 |
| k / w partials | 0 | resident in L1 until sent or summed | A → port pulls: 15 rows x 10 KiB = 150 KiB; fabric: ring (G-1)/2·B per link direction (B = 51 KiB) |
| q (0.70 MB out) | 1 write | packed bf8 straight to DRAM | 0 |
| rope_hadamard: rotation + trans_matrix (34 KiB) | 2 (qr injector for the Q group, [wk\|wp] injector for the A cells) | the two groups have separate multicast channels | multicast once to each group |
| rope_hadamard: cos / sin rows | 1 per chip for the Q rows (Rb x 4 tiles, qr injector); 1 per fin-k row on the A side (4 tiles) | Q rows are shared by every Q core; A rows are per cell | Q: multicast once in `rope_rows` chunks |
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
| wq_b stream, Refinement 4 (`98a4efba`, real Q core list) | 1 | contiguous 2 cols, batch 16, NoC0 | 15658 | yes | 17408 |
| | 4 | `bank_stride` 2 cols (one 2-tile request per k-row), batch 16 | 17699 | no | 17408 |
| | built | `bank_stride` (`Q_COL_MAP`), kb_q 4: measured the faster map in the op (-3.2 µs), against the ranking | — | — | 8704 |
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

## Implementation deltas vs op_design.md

| Buffer | Change | Why |
|--------|--------|-----|
| `cb_qr_stage`, `cb_wkwp_stage` | not separate CBs: the injectors declare the receivers' `cb_qr_block` / `cb_wk_block` / `cb_wp_block` and multicast from them | source and destination addresses coincide |
| `cb_kw_send`, landings | views into the per-call exchange scratch (`cb_descriptor_from_sharded_tensor`) | identical address on every chip |
| `cb_k_sum`, `cb_k_cent` | the fin sum is packed into `cb_k_sum` instead of in place in `cb_k_partial`; `cb_k_sum` also carries (x-mean)² and ·rstd | rows of one cell have different roles, `cb_k_partial` stays resident |
| `cb_ln_stat` | `3·R` (was `R`) | no wrap under the indexed rstd read |
| `cb_q_interm` | always Float32 (`Q_FP32_ACCUMULATE`) | removes the bf16 K-block accumulation bias; measured free on the perf case |
| `DEPTH_PORT` | 8 (was 2) | the port batches every posted entry with one read barrier / one flush |
| `kb_a` | `KB_A_MAX` = 14 (Kimi: 4 multicast rounds instead of 14) | measured 55.1 → 44.6 µs fastest chip |
| rope_hadamard Q split | whole heads per Q core (`q_cols_per_core % 4 == 0`): 32 Q cores for H = 32, 64 for H = 64; nope keeps 64 x 2 | rope + rotation mix a head's 4 column tiles |
| rope_hadamard stage | RoPE folded into the rotation matmul (K = 6: `[x0·s, x1·s, x0·c, x1·c, x2, x3] @ [T@Rot(0,:); T@Rot(1,:); Rot]`) | one matmul instead of x@T + mul/add + @Rot; valid because cos/sin are pair-constant and T only mixes within pairs |
