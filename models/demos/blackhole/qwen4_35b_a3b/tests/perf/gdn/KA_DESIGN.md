# KA_DESIGN: the real K-A kernel (multi-row GDN verify, W <= 8, B = 4 first), v1 at G-A0b (D-711), v2 at G-A0c (D-719, 2026-12-15, fork), v3 = G-A0c on silicon + the cut of the fixed chunk overhead (section 12, D-719 addendum), v4 = the chunked round inside the wide model + the TI harness + the real-kernel gaps list (section 13, D-722), v5 = G-A1: the chunked kernel is the REAL round (section 14, D-725)

Worktree `/home/ttuser/ssinghal/wt/qwen4_dfl_ka` (ssinghal/qwen4-dfl-ka). Copy in the tree: `models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/KA_DESIGN.md`. Evidence tags: [M] measured (silicon G-A0, ttsim, host torch), [E] modelled, nothing here is a chip number for the new kernel.

## 0. Verdict

1. PRIMARY design = **chunked / WY batched form + V2 deferred write-back** (D-717, D-716). One launch per layer per round, the state S_0 of a (lane, head) item is read once into L1, written once, never re-read per row.
   The W rows are solved together with a (W x W) unit-lower-triangular system, not W dependent state updates.
2. Modelled per layer, B = 4 [E], v2 = the census of the G-A0c stub (section 3): t(W=4) 84.7 us, t(W=5) 85.8, t(W=8) 87.6 (band 76 .. 100 at +-40 % on the 29.4 .. 30 us chunk side) vs today's t1 = 65.86 [M] and the serial stub t8 = 156.81 [M]. Near flat in W (0.72 us/row from W = 4 to 8).
   Slope (t8 - t1)/7 = 3.1 us/row/layer (band 1.4 .. 4.8); W = 4: (t4 - t1)/3 = 6.3 (band 2.3 .. 10.2: ON the 6 line), W = 5: 5.0. Target <= 6, stop > 13: the model clears the line at W = 8 by 1.9x at the centre and 1.25x at the +40 % edge; at W = 4 it does not clear it. v1 said 80.2 / 2.05: the real pipeline needs 106 packs, not 25 (+6.9 us).
3. SERIAL per-row form (`gdn_step` repeated, or its G-A0b multi-row proxy) stays as fallback AND as the bit-level oracle. Its slope is 13.0 [M] (stub) or 7 .. 9 (optimised sequential [E]): it CANNOT meet <= 6 by construction.
4. The price of the batched form: results are no longer bit-identical to the serial chain (fp32 reassociation + tf32 operands). Operand ladder (section 7.1, 128 rounds): tf32 matmuls + tf32 solve = 1.45x the serial chain's own tf32 error vs fp64 (o 1.3e-3, S 1.0e-3 vs 9.4e-4 / 7.8e-4), no growth with W or rounds; it is the cheapest set that qualifies and the only affordable one (fp32-class = 3-pass, t8 = 115). A token-identity A/B gate (TI, section 7.1) is mandatory and needs the user's sign-off.
5. V2 is primary (K-B1, D-718: V1 commit 442 us/round vs V2 128 us at B = 4, W = 8; D-716: no S_1..S_{W-1} writes: 7 x 64 KB x 32 items = 14.7 MB/layer/chip = 32 us/layer = ~1 ms/round of snapshot traffic alone). V1 = fallback only.
0. **SILICON (section 12, chip 2, 2026-12-15): the first G-A0c window read t(4/5/8) = 103.8 / 106.1 / 115.1 us (AMBER, t8 over the 100 line); after the cut below the same stub reads t(4/5/8) = 76.5 / 80.2 / 83.8 us per layer at B = 4 (PASS; with the production fill lever F1 73.8 / 77.4 / 81.0), fit slope 1.67 us/row/layer, slope (t8 - t1)/7 = 2.5 us (D-716 line 6: PASS), B = 8 W = 4 79.8 (t_base 69.8; 77.1 with F1); ttsim + silicon smoke PASS.** The ~26 us above the model were not the 106 packs: 23 us were a lever missing from the bench (F1), the rest reader / writer RISC work on the critical path (section 12).
7. **Chunked round in the wide model, TI harness, G-A1 gap list: section 13 (D-722)**: `QWEN4_WIDE_GDN=chunk` (default off) runs the census stub in the wide round with K-B1's PENDING commit (timing path until `KERNEL_REAL`), the five-gate token-identity harness is a script for the G2 window, and 13.4 lists exactly what the stub still skips (conv from the stacked ring, rank-adv replay, W_j writes, table plumbing, row layout, prefill hand-off).
8. **G-A1 (section 14, D-725): the chunked kernel is the REAL round** (`QWEN4_GDN_CHUNK_REAL=1`, `gdn_step.KERNEL_REAL` True by default): conv from the stacked ring + the W_j ring writes, the ADV replay of the n pending records by the commit table, the carrier row layout `j B + u`, the prefill hand-off into `ring_stack` roles A B C, the live mask through the K-F adapter. ttsim PASS against the serial chain on a 10-case ladder (state PCC 0.9999998, gated 0.99999, records 0.99999+, ring exact; Neumann and SFPU solve; B = 4 W = 2 / 5 / 8, B = 8 W = 4, adaptive widths); **no chip number and no token evidence yet** (window `real_chunk_window.sh`, then TI).
6. **G-A0c is built** (host part DONE, section 9 / 11): the census stub of the chunked form is a REAL chunk on real data (ttsim PASS against the serial chain at B = 4 R = 4, 5, 8 and B = 8 R = 4, Neumann and SFPU solve), window script `rows_full_ga0bc_window.sh` (G-A0b then G-A0c on ONE chip, <= 40 min, NOT run). Pass t8 <= 100 us, stop > 150.

## 1. Contract with K-B1 / K-H / K-F (frozen; `ttnn/dfl/iface.py`, `ttnn/dfl/commit.py` on ssinghal/qwen4-wide-b 8b1ef27f45a; NOT redefined here)

| item | what K-A does |
|---|---|
| recurrence form (confirmed) | `S_j = g_j S_{j-1} + k_j u_j^T`, S is [dk = 128, dv = 128] fp32, `k_j u_j^T` = outer(k_j, u_j). `g_j = exp(neg_exp_A * softplus(a_j + dt_bias))` (fp32 decay, one per (row, head), NOT its log); `k_j` = the l2-normalised key after conv + SiLU (fp32, exactly the operand of the recurrence; no extra scale); `u_j = beta_j (v_j - g_j k_j^T S_{j-1})` with `beta_j = sigmoid(b_j)` (the delta after the beta gate, so the "v_read" uses the DECAYED state); output `o_j = (q_j S_j) * 128^-0.5` with q l2-normalised. This is `iface/commit.replay_records`: `S <- g S + outer(k, u)`, in G-A0b's host oracle bit-equal to the serial chain at every rejection position. |
| records (V2) | pending record of round row j of item (lane, head): page `item_page * 8 + j` (stride MAX_W = 8, NOT W, so a round of another width can replay its predecessor), 1088 B = `k fp32[128] (512 B) | u fp32[128] (512 B) | g segment (64 B)`; g segment word 0 = g_j (the contract), word 1 = ln g_j (K-A internal, used by the chunked commit pass; no extra bytes). 32 items x 8 pages x 1088 B = 278,528 B per layer per chip at B = 4 (8.4 MB over 30 layers). |
| ADV | `adv` = word `lane` of the commit table (uint32; 0 = IDLE lane: its state is not touched; the kernel clamps `min(word, W)`; the same word K-B1's ring commit reads). Round r + 1's prologue replays the first `adv_r` records of round r onto the stored state. Word 0 means no replay; a dead lane's state must come back bit-unchanged (section 6). |
| state | per (lane, head) fp32 [128 x 128] = 64 KB, in place. After round r the tensor holds S_0^r (the state at the START of round r, i.e. after the replay of round r - 1's accepted prefix), written EVERY round (one-round deferral); round r's own W records are pending. K-B1's commit moves NO state. |
| conv ring | ONE stacked tensor per layer `[1, 1, 32 (W + 3), 2048]` bf16 tile (page r = tile rows 32 r .. 32 r + 31, row = lane; role stride 64 tile pages): roles `A, B, C` (pages 0, 1, 2 = history rows t-3, t-2, t-1) are READ, roles `W1 .. W_W` (pages 3 .. W + 2) are WRITTEN with the conv INPUT row (the projection q|k|v row) of round row j - 1. K-A does no ring shift: K-B1's commit op makes (A, B, C) := (seq[adv], seq[adv + 1], seq[adv + 2]). |
| V1 snapshots (fallback only) | dense fp32 slab per layer, unit index `((lane (W - 1) + adv - 1) 8 + head)` x 64 KB (`iface.snapshot_index`), `S_W` is the live state in place. The G-A0b V1 proxy writes S_1..S_{R-1} to R - 1 separate tensors (identical bytes and NoC writes, different address arithmetic): if V1 is ever built, the writer takes ONE base + this index. |
| row layout | the verify block carrier row of (user u, row j) is `j B + u` (`iface.compact_row`). The G-A0b proxies use tile row `lane R + j` (user-major) for the plumbing; timing-equivalent. The real reader gathers each item's rows by `j B + u` into its own stack, so nothing in the compute depends on it; the writer merges `o_j` of user u into output row `j B + u`. |
| widths | W fixed per trace (adaptive K = one trace per W in the served set); B = 4 W <= 8 (<= 32 rows, one projection tile), B = 8 W <= 4. B = 8 W = 8 is 64 rows (two tiles): out of scope for the first version. |

## 2. Dataflow of one launch (per layer; one (lane, head) item per core, 32 items at B = 4; B = 8: 64 items on 110 cores)

Reader (RISC NoC1/NoC0 as p3 today) per item: S_stored 64 KB (chunked 4 KB reads, p3 split 4 tiles on NoC1) | previous round's first `adv` records (k, u as 64 B segment reads into rk / ru tiles, g segment) | the commit-table word | projection rows: q k v tile columns of the item (12 tiles), z, a, b of its W rows | ring pages A, B, C rows of the lane (12 tile columns x 3).
Compute stages (the census is in section 3):

- **P0 conv** (stack [A; B; C; x_0 .. x_{W-1}] of 3 + W <= 11 rows per tile, 12 tiles): the 4-tap causal conv of every row as 3 selection (shift) matmuls per tile (36 MM, constants Sh_1..Sh_3 in L1) + the tap-weight multiply-add, SiLU, q/k l2 norm, decay / beta gates vectorised over the W rows of the item (SFPU; the p3 prologue minus its per-token tap gathers: no NoC gather per row).
- **P1 replay (V2 commit pass)**: `S_0 = e^{cum'_{n-1}} S_stored + K'^T diag(gamma') U'[:n]` from the n = `adv_prev` pending records (primes = previous round): ONE rank-n update, 16 tile MMs + 16 decay scales + 16 adds, `gamma'_i = exp(min(cum'_{n-1} - cum'_i, 0))`, rows >= n and n = 0 selected out with SFPU `where` (never `0 * x`). Written to cb_snew (-> DRAM, the one state write) and read again as the matmul operand of P2.
- **P2 chunked verify** with S_0 in L1: `KS = K S_0`, `QS = Q S_0` (16 + 16 MM, S_0 read once for all rows), grams `K K^T`, `Q K^T` (8 MM), `cum = cumsum(ln g)` (triangular-ones MM), decay matrix `E_ji = exp(min(cum_j - cum_i, 0))`, `L_ji = beta_j E_ji (k_j . k_i)` strictly lower, `(I + L)^-1 = (I - L)(I + L^2)(I + L^4)` (L^8 = 0: 2 MM for W <= 4, 4 MM for W 5 .. 8), `R = beta (V - e^cum KS)`, `U = (I + L)^-1 R` (4 MM), `o_j = e^{cum_j} (q_j S_0) + sum_{i <= j} E_ji (q_j . k_i) u_i` (4 MM), times 128^-0.5; then the gated norm / output rows of the p3 tail (reused).
- **P3 records out**: k (4 tiles), U (4 tiles), g / ln g of every row to the record pages (the stub's `record_pack` + the writer's 64 B segment writes), the W conv input rows to roles W1 .. W_W, `o` rows to the output.

`U` rows are exactly the serial `u_j` (prefix property: U[:n] does not depend on rows >= n, oracle test), which is why the records of the batched form are interchangeable with the serial chain's and the serial replay in the oracle stays bit-equal.

## 3. Op census and modelled cost (per layer, per item = per core, units calibrated so one serial `gdn_step` recurrence row = 136 ops = 13.0 us [M, G-A0]); v2 = the census of the G-A0c stub (`chunked_round`, loop-expanded)

Unit costs used (calibrated on the stub, not on the new ops): MM 0.12 us, SFPU / copy (CP, SF) and FPU broadcast (FP) 0.075, pack (PK) 0.08, transpose (TR) 0.10. v1 of this section (G-A0b) used 25 packs for the verify core; the stub's real pipeline needs 106 (every stage hands a tile set to the next through a circular buffer) and the conv-shift stage needs 36 packs too: +6.9 us over v1.

| stage (stub op sequence, W <= 4; W 5 .. 8 adds 1 MM, 1 CP, 1 SF, 2 PK in the solve) | MM | CP | SF | FP | TR | PK | us |
|---|---|---|---|---|---|---|---|
| conv shifts (12 tiles x 3 selection matmuls; dummy operands, the real conv replaces the tap gathers) | 36 | | | | | 36 | 7.20 |
| V2 commit pass: k^T (4 TR + 4 PK), then 16 state tiles (copy, x g, += K^T U on the matmul unit, pack) | 16 | 22 | 16 | | 4 | 20 | 6.77 |
| K S_0 and Q S_0 straight from the state in cb_snew (the pass's result is also the DRAM write) | 32 | | | | | 8 | 4.48 |
| grams: K^T, G = K K^T, QK = Q K^T | 8 | | | | 4 | 6 | 1.84 |
| gate vectors: ln g, head column select (x one-hot), cum = M_incl ln g, cum^T, e^cum, beta e^cum | 3 | 4 | 4 | | 1 | 7 | 1.62 |
| E = exp(cum_j - cum_i) on the lane block, exponent masked BEFORE the exp, strict / inclusive masks | | 2 | 5 | 2 | | 2 | 0.84 |
| L = beta_j E G (strict), QKE = QK x E | | 3 | 2 | 1 | | 2 | 0.61 |
| (I + L)^-1 = (I - L)(I + L^2)(I + L^4): 2 products (W <= 4), 4 (W > 4); the L^2 / I + L^2 / I - L steps | 2 | 3 | 2 | | | 4 | 0.94 |
| R = beta V - beta e^cum KS, U = (I + L)^-1 R | 4 | | 4 | 8 | | 8 | 2.02 |
| o = e^cum QS + QKE U, x 128^-0.5 | 4 | | 8 | 4 | | 4 | 1.70 |
| V2 records out: k, U, g (the record_pack of G-A0b) | | 9 | | | | 9 | 1.40 |
| **total chunk side, W <= 4** | **105** | **43** | **41** | **15** | **9** | **106** | **29.40** |
| total, W 5 .. 8 | 107 | 44 | 42 | 15 | 9 | 108 | 29.95 |
| per-row RISC side (a/b/z reads, o merge, out rows, record + ring-role writes) | | | | | | | 0.6 / row |

The SFPU solve (`chunked=2`, `triangle_solve_tile`, exact fp32, 4 RHS tiles) replaces the solve row and the 4 U matmuls with 4 calls of X us each (unmeasured: the RISC splats the 496 strict-lower entries per call): t(chunk2) - t(chunk) = 4 X - ~1.1 (W <= 4) / 1.7 (W > 4); it pays only if X < ~0.3 us. The window measures it.

Non-recurrence part of today's launch = 52.86 us [M] (t1 65.86 - 13.0). The stub keeps the old conv in that part and ADDS the 7.2 us shift stage, so the stub is an UPPER bound of the real kernel on the conv (the real conv drops the per-row tap gathers).

| W | t(W) = 52.86 + chunk side + 0.6 W, us | (t - t1)/(W - 1), us/row/layer | band (+-40 % on the chunk side, +-11.9 us) |
|---|---|---|---|
| 2 | 83.5 | 17.6 (W = 2 has nothing to amortise: the plain serial pair is 78.9) | |
| 4 | **84.7** | **6.3** (on the 6 line) | t 72.8 .. 96.6; slope 2.3 .. 10.2 |
| 5 | **85.8** | **5.0** | DONE in G-A1 (section 14.1: reader gather, no shift matmuls; ttsim) |
| 8 | **87.6** | **3.1** | DONE in G-A1 (table CTA / RTA, `GdnShard.table` / `.committer` set after `_make_committer`) |

t(W) is nearly flat (slope 0.72 us/row between W = 4 and 8: only the 2 extra Neumann products and the 0.6 RISC per row depend on W). The G-A0c pass line (t8 <= 100) is exactly the +40 % edge of the model: a measured t8 above ~100 us means the unit costs are > 40 % optimistic. The window reads the slope band from t4 / t5 / t8 (`ga0c` record: fit slope + intercept).

Per-layer comparison, B = 4 (slope = (t8 - t1)/7, us/row/layer; x 30 layers / 1000 = ms/row):

| design | t8 | slope | ms/row (30 layers) | meets <= 6 |
|---|---|---|---|---|
| serial `gdn_step` stub (G-A0) [M] | 156.81 | 12.99 | 0.39 | no |
| G-A0b sequential proxy with per-row work (13 + the per-row extras; NOT measured yet) | > 157 | > 13 | > 0.39 | no (the proxy is a timing instrument for the extras, it is not the design) |
| optimised SEQUENTIAL (state in L1, q;k stacked, per-row records, no lazy decay: the lazy-decay variant overflows, test) [E] | 115 .. 129 | 7 .. 9 | 0.21 .. 0.27 | no |
| **chunked / WY V2 (this design, stub census)** [E] | **87.6** | **3.1** (1.4 .. 4.8) | **0.09** (0.04 .. 0.14) | **yes** (t8 line for G-A1: 107.9) |

Why the sequential form cannot win: each row needs `k S`, the delta, the rank-1 update and `q S` on the SAME full state (4 dependent tile-MM waves + 16 state tiles of SFPU decay / add per row); only the batching removes the per-row state sweeps (S_0 is swept 3 times per round in the chunked form: `KS`, `QS`, commit; about 3 W times in the sequential form).
Serial-dependency latency of the chunked form is already in the census (the Neumann products and the exp chain are issued in order; the model sums issue costs, it does not assume overlap between TRISCs).
D-249 precedent (honest caveat): the WY K1 variant at W = 2 FALSIFIED on silicon (in-situ 128.7 us vs ~120 modelled, S rel 1.3e-3, o rel <= 7.5e-3, TRISC binary +2 .. 3 us). That model missed by +7 %, and W = 2 has nothing to amortise; at W >= 4 the saving is per row. Nothing here is believed until G-A0c / G-A1.

## 4. Per-row roofline (B = 4, per layer, per chip, one extra verify row of all 4 lanes, W = 8)

| term | bytes | MAC | ops / launches | us (model) | bound |
|---|---|---|---|---|---|
| state read S_stored + write S_0 (once per ROUND, W-independent) | 4,194,304 (32 x 64 KB x 2) | | | 9.2 at 455 GB/s (overlapped with P0; inside t1 already) | DRAM |
| projection rows in (q k v z a b, 3,088 B x 4 lanes) | 24,704 | | | 0.054 | DRAM |
| output rows (1024 bf16 x 4) | 8,192 | | | 0.018 | DRAM |
| ring role W_j write (2048 bf16 x 4) | 16,384 | | | 0.036 | DRAM |
| records write (1088 B x 32 items) | 34,816 | | | 0.077 | DRAM |
| records replay read (worst case adv = W) | 34,816 | | | 0.077 | DRAM |
| **per-row DRAM total** | **118,912** | | | **0.26** | 4 % of the 6 us line |
| verify + commit MACs per row (3 state sweeps 3 x 16,384 + grams / solve ~3 K) x 32 items | | ~1.7 M (3.4 MFLOP) | | negligible: the work is ISSUE bound (tile ops pad W rows to a 32-row tile) | issue |
| tile ops per round per item (W-independent) | | | 105 MM + 43 CP + 41 SF + 15 FP + 9 TR + 106 PK = 319 | 29.4 (30.0 at W > 4) | issue |
| per-row RISC work | | | 6 reads / 3 writes | 0.6 | RISC |
| launches | | | **1 per layer per round** (serial chain: W per layer) | in t1's fixed part | |

Slope composition at W = 8 vs t1: replacing the 13.0 us recurrence by the chunk side (conv shifts 7.2 + commit 6.8 + verify core and records 16.0 = 29.95) = +16.95, per-row RISC 8 x 0.6 = +4.8: total +21.75 us over 7 extra rows = 3.1 per row.

## 5. Reuse, new buffers, L1 budget

Reused from `gdn_step` (all four p3 flags): reader state prefetch (chunked 4 KB, STATE_SPLIT 4 tiles on NoC1, OUT_SPLIT 4 tiles), z / norm weight reads, gall (gate tile) mechanism, conv constants, the tail (gated RMS norm, output rows), the writer's output merge, the G-A0b record pack (`record_pack`, 9 tiles per row-record) and `replay_pass` structure (transposes of rk, state-update pass with delta operand, pack to snew), record page layout, the host harness / oracle / ttsim ladder / mock compile of this commit.
New in compute: P0 shift matmuls + stack assembly, the ln g cumsum MM and decay-matrix chain, grams, Neumann products, U / o matmuls, `where`-masked commit, exponent clamp (`min(x, 0)` before exp: the unclamped upper triangle overflows to inf and `inf * 0 = NaN`; the oracle proved it, `test_chunked_form_is_finite_and_exact_for_strong_decays`). New in reader / writer: ring-role reads / writes from the stacked tensor, commit-table word read, ring role W_j writes (dedupe by `write_flags`), stride-8 record pages, ln g in the g segment.

Static CB bytes per core (`gdn_step.l1_bytes`, p3 preset, [M] host arithmetic):

| configuration | bytes |
|---|---|
| shipped p3 (DEPTH_OUT 2, DEPTH_IN 3) | 753,664 (CB region ends at 866,240 = 112,576 + 753,664) |
| DEPTH_OUT 1, state-in 1 deep (the stub's requirement) | 557,056 |
| + packed taps (E1: cb_t 5,184 B) | 463,936 |
| new buffers, NO reuse (v1 estimate): KS, QS 32,768 | U 16,384 | gram / solve 8 tiles 32,768 | shift consts 6,144 | record out 9 tiles 36,864 | rk, ru 32,768 | +157,696 |
| the G-A0c STUB as built (22 new CBs, 39 fp32 tiles = 159,744 B, not lifetime-pooled) + rk / ru 32,768 + record out 36,864 | 557,056 + 229,376 = **786,432** (mock compile / ttsim accept it) |
| the real kernel, tiles pooled by lifetime (masks 5, QS 4, R 4, U 4, grams 2, gate vectors 5, solve chain 3, L / QKE 2 live at once ~ 24 tiles = 98,304 B) [E] | ~ 557,056 + 98,304 + 69,632 = ~725,000 |
| **K-A real kernel, worst case** (557,056 + 157,696) | **714,752 (38,912 B under the shipped region)** |
| cb_t (48 x 2 KiB = 98,304 B in the stub) reduced to the 12-tile stack (24,576 B) | 641,024 |
| and rk / ru aliased onto cb_krow / cb_deltab | 608,256 |

DEPTH_OUT 1 means the new-state CB (snew / outs) is single buffered: the replay result is both the verify operand and the DRAM write (the same alias trick as cb_state / cb_smm); if the alias is awkward, 16 extra copies cost +1.2 us.

## 6. Trace safety

- Every per-round variable is DATA, not a runtime argument: `adv` (commit-table word `lane`, read by the reader through a frozen table address), the pending records, the ring pages. No branch on host state; word 0 / adv = W are the same program.
- Frozen across replays: tensor addresses (state, record buffer, stacked ring, table), W (one trace per served width), B. Record stride 8 pages so width changes between rounds (adaptive K) replay correctly.
- **NaN-0 hazard**: a dead / idle lane (word 0) or a lane at its first round has garbage (possibly NaN) records. A commit with weight 0 on a NaN record is NaN (0 * NaN). All row selection (`i < n`, `n = 0`) is `where`, never a multiply; the stored state of an idle lane must come back bit-unchanged. Test hook: poison the records with NaN, run `adv = 0` and `adv = n`, compare the state bitwise (host oracle has it for the serial replay; the kernel smoke needs the same).
- Lane release / admit: prefill writes the lane's state + ring pages A, B, C; the commit table word for the lane is 0 until its first round's verdict, so round 0 replays nothing.
- The exponent clamp makes every `exp` argument <= 0: no inf anywhere for any decay (test at cum down to -480).
- Records are read before they are overwritten inside the same launch (reader precedes the writer of the same item by data dependence); items of different cores touch disjoint pages.

## 7. Numerics: what the batched form adds, and how the oracle bounds it (measured on the host, `tests/test_gdn_rows_full_no_device.py`, real shapes: 8 value heads, dk = dv = 128, seeds 1 .. 3, W = 2 .. 8)

| comparison | o rel | S rel |
|---|---|---|
| chunked vs serial, fp32 | <= 3.6e-7 | <= 3.3e-7 |
| chunked vs fp64, strong-decay stress (cum down to -480), fp32 | <= 1.6e-6 | |
| serial vs fp64, tf32 matmul operands (device-like: operands truncated to 10 mantissa bits, fp32 accumulate) | <= 5.0e-4 | <= 4.8e-4 |
| **chunked vs fp64, tf32 operands** | **<= 5.1e-4** | **<= 9.8e-4** (W = 8) |
| chunked vs serial, tf32 operands | <= 5.8e-4 | <= 9.2e-4 |
| 128 rounds, random accepted prefix n in 1 .. 8, state re-fed each round (W = 4, 8, 2 seeds) | chunked S vs fp64 3e-4 .. 1.1e-3, no trend; serial tf32 2e-4 .. 5e-4 | |

Reading: the batched form adds at most about 2x the serial recurrence's own operand error (it reassociates `g_j .. g_i` into exp of differences and sums the W rank-1 terms in one fp32 pass), and the delta rule is contractive so the error does not accumulate (the 128-round test).
Risks: (1) one bf16 ulp of `o` is 3.9e-3, the tf32 difference 5.8e-4 is ~15 % of an ulp: ~10 .. 15 % of bf16 output elements may round one ulp differently from the serial chain, so greedy token streams are NOT guaranteed bit-identical to non-speculative AR on near-ties (the bit-exactness contract of KSPEC_KERNEL_PLAN / `gdn_step` is relaxed for the chunked path; V2's serial replay and V1 stay bit-exact). (2) slowly decaying heads (g -> 1) keep errors longer: the 128-round test used the real-shape random gates; the G-A1 chip run must repeat it with the real layer weights. (3) D-249: the previous WY attempt lost in situ at W = 2.
Gates (v1, superseded by the ladder definition in 7.1: o <= 2.0e-3, S <= 1.6e-3 = 2 x B1): vs the fp64 serial chain on a tf32-operand oracle, o rel <= 1e-3 and S rel <= 1.5e-3 per round, 32-round state drift S rel <= 3e-3; chunked-vs-serial (tf32) <= 2e-3; strong-decay finite; NaN-poisoned idle lane bit-unchanged; and an AgentX token-identity A/B (same prompts, K = 7 vs non-speculative greedy: token streams identical on >= N prompts, or the divergences all trace to documented near-ties) before the chunked path becomes the default. Fallback if the A/B fails and the bits matter: V2 with the SERIAL replay (bit-exact, `replay_pass` of this commit) while the verify rows use the chunked form for o only; cost +~6 us/replayed row/layer (modelled, D-708).

### 7.1 Operand ladder for the chunked round (G-A0c, D-719; `tests/perf/gdn/chunk_numerics_ladder.py`, result file `chunk_numerics_ladder.json`, host torch, 128 rounds x 2 seeds, W = 4, 5, 8)

Two kinds of matrix products: `matmuls` (K S_0, Q S_0, the grams, the cumulative sum of ln g, the o term, the commit K^T diag(gamma) U) and the `solve` ((I - L)(I + L^2)(I + L^4) and U = (I + L)^-1 R). Options: `tf32` (one pass, operands cut to 10 mantissa bits, fp32 accumulate: what `gdn_step` runs today at HiFi4), `bf16` (LoFi), `fp32x3` (three tf32 passes on a hi / lo split: ~fp32), and for the solve `sfpu` (`triangle_solve_tile`, exact fp32). Everything elementwise is fp32 on the SFPU in every row. Reference = the serial chain in fp64; each cell = worst over 128 rounds (random accepted prefix n in 1 .. W, state carried) and seeds of o rel / S rel (max |d| / max |ref|). Baselines: **B1 = the serial chain at tf32 operands (what runs today)**, B2 = the serial chain at exact fp32 (idealised; the kernel cannot run it: the matmul unit has tf32 source registers). Modelled us = the chunk side of the round at W = 8 from the stub census (section 3), matmul unit 0.05 (bf16) / 0.12 (tf32) / 0.51 (fp32x3 = 3 passes + hi / lo split) us [E].

| operands (matmuls / solve) | W=4 o, S | W=5 o, S | W=8 o, S | worst ratio vs B1 | vs B2 | chunk us (W=8) | within 2x of B1 |
|---|---|---|---|---|---|---|---|
| serial chain, tf32 operands (B1: today) | 9.4e-04, 7.8e-04 | 9.4e-04, 7.0e-04 | 9.6e-04, 7.8e-04 | - | - | - | - |
| serial chain, exact fp32 (B2) | 2.5e-07, 2.4e-07 | 2.7e-07, 2.3e-07 | 3.1e-07, 2.3e-07 | - | - | - | - |
| tf32 / tf32 | 1.3e-03, 9.9e-04 | 1.1e-03, 1.0e-03 | 1.1e-03, 9.7e-04 | 1.45x | 5.17e+03x | 30.0 | yes |
| tf32 / bf16 | 3.8e-03, 4.1e-03 | 3.9e-03, 3.8e-03 | 4.5e-03, 4.2e-03 | 5.45x | 1.78e+04x | 29.4 | no |
| tf32 / fp32x3 | 8.9e-04, 7.8e-04 | 9.7e-04, 7.6e-04 | 9.4e-04, 7.8e-04 | 1.09x | 3.59e+03x | 33.1 | yes |
| tf32 / sfpu | 8.9e-04, 7.8e-04 | 9.7e-04, 7.6e-04 | 9.4e-04, 7.8e-04 | 1.09x | 3.59e+03x | 4 X + 28.3 | yes |
| bf16 / tf32 | 8.1e-03, 6.2e-03 | 8.0e-03, 6.6e-03 | 7.9e-03, 7.0e-03 | 9.54x | 3.26e+04x | 25.5 | no |
| bf16 / bf16 | 1.5e-02, 7.2e-03 | 9.8e-03, 8.6e-03 | 1.5e-02, 7.4e-03 | 15.9x | 5.99e+04x | 25.0 | no |
| bf16 / fp32x3 | 8.1e-03, 6.2e-03 | 7.4e-03, 6.6e-03 | 7.9e-03, 7.0e-03 | 9.54x | 3.26e+04x | 28.7 | no |
| bf16 / sfpu | 8.1e-03, 6.2e-03 | 7.4e-03, 6.6e-03 | 7.9e-03, 7.0e-03 | 9.54x | 3.26e+04x | 4 X + 23.8 | no |
| fp32x3 / tf32 | 4.6e-04, 4.8e-04 | 5.6e-04, 4.9e-04 | 4.6e-04, 5.0e-04 | 0.698x | 2.13e+03x | 54.5 | yes |
| fp32x3 / bf16 | 3.9e-03, 3.7e-03 | 3.6e-03, 3.7e-03 | 3.9e-03, 3.9e-03 | 5.25x | 1.66e+04x | 54.0 | no |
| fp32x3 / fp32x3 | 6.1e-07, 4.3e-07 | 6.8e-07, 7.1e-07 | 8.7e-07, 5.6e-07 | 0.00103x | 3.05x | 57.6 | yes |
| fp32x3 / sfpu | 6.1e-07, 4.3e-07 | 5.8e-07, 7.1e-07 | 8.7e-07, 5.6e-07 | 0.00103x | 3.05x | 4 X + 52.8 | yes |

cheapest set within 2x of B1 (modelled): **tf32 matmuls / tf32 solve** = 30.0 us per round at W=8, 1.45x B1, 5171x B2
sets within 2x of B2 (exact fp32 serial): none (best fp32x3 / fp32x3 at 3.1x)

Reading:
- **Pick: tf32 matmuls + tf32 solve** (the stub as built): o 1.1 .. 1.3e-3, S 1.0e-3 vs B1 9.4e-4 / 7.8e-4 = **1.45x B1** (within the 2x budget), 30.0 us at W = 8. It is also the cheapest set at all: bf16 anywhere (matmuls or solve) is 5 .. 16x B1 and fails, and saves at most 5 us (bf16 / bf16 25.0 vs 30.0).
- The solve precision is cheap to buy: tf32 matmuls + fp32x3 solve (3 passes on 6 .. 8 products) is **1.09x B1 for +3.1 us/layer** (33.1 vs 30.0); with the SFPU solve (exact) the same error for 4 X - 1.7 us (X unmeasured, chunk2 window cell). That removes the solve's share of the error but not the matmuls' (B1 itself is tf32-class).
- Nothing is within 2x of B2: the best cell (fp32x3 matmuls + fp32x3 solve) is 3.05x B2 (6e-7 .. 9e-7 vs 2.5e-7 .. 3.1e-7) and costs 57.6 us (t8 = 115, slope 7.1 > 6, over the G-A1 line 107.9). **An fp32-class chunked round does not fit the budget; only tf32 qualifies.** Against the serial chain AS IT RUNS (B1) the chunked round is not worse than 1.5x, and the error does not grow with W (W = 4 .. 8 the same) or with rounds (no trend over 128).
- tf32 is exactly the class of the serial chain, but the rounding pattern is different (grams, cumulative sums and the commit as ONE matmul instead of W rank-1 updates): the token streams are not guaranteed identical to the serial / non-speculative path. That is a numerics-contract change that needs the user's sign-off:

**Token-identity gate TI (proposal; numbers to be confirmed by the user before the chunked path is the default):** AgentX A/B on ONE prompt set, greedy (temperature 0), same weights / chips / KV format, arm A = non-speculative AR decode, arm B = Dflash2 K = 7 with the chunked verify + V2 commit; >= 100 prompts x >= 256 new tokens (and the long-context set, where S carries the most history). PASS = (1) the first 32 tokens of every prompt identical to arm A; (2) token agreement over all prompts >= 99.5 %; (3) every divergence is a near-tie of arm A (its top-2 logit gap at the first divergent position < 0.1, i.e. inside bf16 noise); (4) the acceptance rate of arm B within 2 % (absolute) of the same arm with the SERIAL verify + serial V2 replay (a precision loss must not silently cost speed); (5) no NaN / Inf, an idle lane's state bit-unchanged. FAIL -> fallback 1 of section 8 (chunked verify for o only, serial V2 replay for the state, +~6 us per replayed row per layer). Optional insurance if (3) fails narrowly: the fp32x3 solve (+3.1 us) first, the 3-pass matmuls (+24 us, over the budget) last.

Pre-registered numeric gates for G-A1 (replaces the v1 absolute 1e-3 / 1.5e-3 by the ladder's definition): per round vs the fp64 serial chain, o rel <= 2.0e-3 and S rel <= 1.6e-3 (2 x B1's worst over 128 rounds, 9.6e-4 / 7.8e-4), 32-round state drift S rel <= 3e-3, chunked-vs-serial(tf32) <= 2e-3, strong-decay finite, NaN-poisoned idle lane bit-unchanged, then TI.

## 8. Fallbacks, ordered

1. Chunked verify + serial V2 replay (bit-exact state; o still chunked): +~6 us per replayed row per layer (+~20 us/layer at adv 3.4) [E].
2. Optimised sequential V2 (state in L1, per-row records): slope 7 .. 9 [E]: misses the <= 6 line, below the 13 stop line; K = 7 vs K = 4 break-even c < 0.98 ms/row (D-716) still holds with the other terms.
3. G-A0 serial stub = shipped-class cost (13.0 us/row): c_GDN 0.39 ms/row.
4. V1 snapshots (K-B1: 442 us/round commit + 32 us/layer of snapshot NoC writes): only if V2 is proven wrong.

## 9. Gates

- **G-A0b (this commit, host-only part DONE)**: ttsim ladder PASS (B = 4 R = 4, 6, 8; B = 8 R = 4; modes per-row, + V2 records, + V1 snapshots, + both, + replay of 3 / 5 / 7 pending records; V1 also at DEPTH_OUT 2), off-path ELF proof PASS (reader ncrisc, writer brisc, compute trisc0 .. 2 byte-identical to ssinghal/qwen4-1m-integ with the flag off), 39 host tests, mock compile of every variant. **Chip window written, NOT run**: `rows_full_ga0b_window.sh` (one chip, ~15 min). It measures the per-row extras of the SEQUENTIAL proxy (records, replay, V1) and V1 vs V2 in-kernel. It cannot test the primary design: the proxy repeats the recurrence R times (expected slope 13 + extras).
- **G-A0c (BUILT at D-719, host part DONE; window written, NOT run)**: the census stub of the chunked / WY form behind `QWEN4_GDN_ROWS_CHUNKED_STUB` (1 = Neumann solve, 2 = SFPU `triangle_solve_tile`; default off, the off path is byte-identical to the base, ELF proof; needs `QWEN4_GDN_OUTLINE=1` for the TRISC text to fit) with the real structure of section 3 (105 MM + 214 other tile ops, real data flow, the V2 record write, ONE state read + ONE state write per item, 22 new CBs) at B = 4 W = 4, 5, 8 and B = 8 W = 4. Window `rows_full_ga0bc_window.sh`: G-A0b (sequential proxy, the control) then G-A0c back to back on ONE chip, <= 40 min (budget guard, optional V1 bench last), cells stub / 3:1 (control at the same OUTLINE) / chunk / chunk2. **Pass: t8 <= 100 us per layer at B = 4; stop: t8 > 150; AMBER between**; the slope band is read from t4 / t5 / t8 (`ga0c` record: least-squares slope + intercept vs the model 84.7 / 85.8 / 87.6, band +-11.9; D-716 line: (t8 - t1)/7 <= 6).
- **G-A1 (real kernel on chip)**: PASS slope (t8 - t1)/7 <= 6 us/row/layer (t8 <= ~108 us at B = 4, the 0.20 ms/row GDN budget of D-716) AND the section 7 numeric gates; STOP > 13 (the stub's slope). A miss in (6, 13] allows one redesign iteration (fallback 1 / 2).
- **G-A2**: K = 7 end-to-end with K-B1's commit (V2 pending mode), token-identity A/B on AgentX.

## 10. Open items / risks (what would change the plan)

1. tf32 MM cost 0.12 us (calibrated on the stub's mixed ops) may be optimistic for the 16-tile accumulate chains; +40 % still passes. G-A0c is the test.
2. Aliasing cb_snew as verify operand and DRAM source (section 5); fallback +1.2 us.
3. B = 8 W = 8 (64 rows) is outside this design; B = 8 W = 4 fits (32 rows).
4. The numerics contract change needs the user's sign-off before the chunked path is the default (section 7.1: gate TI).
5. The G-A0b proxy's V1 writes to separate tensors, K-B1's slab is dense: addressing only.
6. (D-719) The stub is an UPPER bound on the conv (it keeps the old tap gathers and adds the 7.2 us shift stage) and builds its 5 mask tiles on the reader RISC (5,120 words, ~15 k instructions = ~11 us rolled, overlapped with the conv / norm stage; the real kernel keeps constants). It is a LOWER bound on dependency stalls: the model and the stub both issue the stages in order; the window number includes them.
7. (D-719) TRISC text: the stub does not fit the kernel config buffer without `QWEN4_GDN_OUTLINE=1` (72,096 B vs 70,688 B at OUTLINE 0, 2,480 B over; trisc0 / 1 / 2 = 18.0 / 22.7 / 21.0 KB). The real kernel has no dead stub code but the same 105 MM / 319 tile-op sequence: it needs OUTLINE >= 1 or the pooled / looped stages of section 5 (every KB of TRISC text costs ~0.17 us of binary load, D-249).
8. (D-719) W = 4 (K = 3) sits ON the 6 line (modelled slope 6.3); the case for K = 7 (W = 8, slope 3.1) is stronger than for K = 4. If the window shows t8 in 100 .. 150 (AMBER) the redesign levers are: fewer packs (alias the gate-vector chain into one stage, -20 PK), the Neumann products on 2 instead of 4 matmuls at W <= 6, the SFPU solve if X < 0.3 us.
9. (D-719) `triangle_solve_tile` (exact fp32 forward substitution) is supported by ttsim and compiles at OUTLINE 1; its cost X per tile is unmeasured and is the main unknown of the numerics-vs-time trade (chunk2 window cell).

## 11. G-A0c host results (D-719; worktree commit 7e8546ce2fe (code, tests, scripts; this file's copy is the next commit on ssinghal/qwen4-dfl-ka); all host-only, no chip)

- **ttsim ladder (`rows_full_chunk_sim.sh`) 6 / 6 PASS**: B = 4 R = 4, 5, 8, B = 8 R = 4 with the Neumann solve, B = 4 R = 4, 8 with the SFPU solve. The stub is a real chunk, so it is checked against the SERIAL chain on real data: pre-filled pending record replayed (state written = g_r S_0 + k_r u_r^T, PCC 0.99999996 at B = 4 R = 4), the R gated rows = the serial chain from that state (PCC 0.99999154), new records (k, U, g) = the serial chain's (k PCC 0.999996, u PCC 0.9999998, g max rel 9.3e-4: the stub copies g through the FPU, tf32), ring slot exact. This validates the census as the real algorithm, not just op counts (the WY structure, the exponent clamp, the Neumann inverse, the V2 record contract `S_j = g_j S_{j-1} + k_j u_j^T`).
- Found while building it (would have been silent on silicon): an FPU op reading a copy-only (unpack-to-dest) CB is undefined behaviour in ttsim (`cb_vread` = 22 as a bcast operand); the real kernel's FP32_COPY_CBS (5, 7, 18, 19, 22) must never feed an FPU op.
- Off-path ELF proof PASS (`rows_full_offpath.sh`: reader / writer / compute byte-identical to ssinghal/qwen4-1m-integ with the flags off; the chunked build differs from the same-OUTLINE G-A0b 3:1 build in every kernel); G-A0b ttsim ladder re-run on the final tree (see D-719); mock compile of every variant (B = 4 W = 4, 5, 8, B = 8 W = 4, both solves) and of all 18 bench programs (`rows_full_bench.py --compile-only`); host tests 14 (new `test_gdn_rows_chunked_no_device.py`: flag plumbing, CB ids / bytes, off path, static op fingerprint of `chunked_round`, census model, the committed ladder conclusions, the ladder code) + 39 + 12.
- Window `rows_full_ga0bc_window.sh` (NOT run; W-B0 holds the chips until ~13:00Z): `chips.sh acquire ga0bc 45 2`, `chips.sh run ga0bc -- bash tests/perf/gdn/rows_full_ga0bc_window.sh`, `chips.sh release ga0bc`.

## 12. G-A0c on silicon and the cut of the fixed chunk overhead (D-719 addendum, 2026-12-15 12:35-13:15Z, chip 2, 5 windows; worktree commits e644152cfba, 569e091a886, 8074f9fe701 + this file)

**First window** (`rows_full_ga0bc_window_v2.sh`, B = 4, F1 off, OUTLINE = 1): t(4/5/8) = 103.8 / 106.1 / 115.1 us/layer vs t_base 66.3, fit 2.86 us/row + intercept 92.1 (model 84.7 / 85.8 / 87.6, slope 3.1): AMBER (t8 > 100). SFPU solve (`chunk2`) worse (116.4 / 117.9 / 126.8).

**Instrument** (new, default off, host-only switches; all builds of the stub-off path stay byte-identical to the base ref): `QWEN4_GDN_CHUNK_ABL` (bitmask, garbage results, CB protocol kept: a skipped stage is a fake reserve + push) and `QWEN4_GDN_CHUNK_OPT` (real variants), bench variants `chunk@ABL`, `chunk+OPT`, `chunk~LoFi|HiFi2|HiFi3`, trailing `!` = `QWEN4_GDN_FILL_UNROLL=1`; window `rows_full_ga0c_abl_window.sh` (one lone job, <= 15 min, SMOKE=1|2 runs the chip smoke first).

**Where the time was** (B = 4, W = 8, per layer, us removed from t8 = 115.07 [F1 off] / 91.86 [F1 on] when the stage group is skipped; one group at a time, so overlap hides part of each):

| group (ABL bit) | F1 off | F1 on | | group (ABL bit) | F1 off | F1 on |
|---|---|---|---|---|---|---|
| conv shifts (1) | 5.96 | 5.97 | | reader mask build (32768) | **12.25** | 3.92 |
| commit pass (2) | 5.87 | 5.90 | | writer record NoC writes (4096) | **7.06** | 7.04 |
| KS / QS (4) | 1.88 | 1.90 | | writer o merge (16384) | 4.20 | 4.22 |
| K^T + grams (8) | 0.69 | 0.69 | | writer state write (8192) | 2.27 | 2.20 |
| gate chain (16) | 3.24 | 3.24 | | **all compute stages (4095)** | **40.13** | 32.26 |
| E / L, QKE (32 / 64) | 1.70 / 0.42 | 1.73 / 0.45 | | **all reader + writer bits (61440)** | **24.86** | 17.49 |
| R / solve / U (128 / 256 / 512) | 1.28 / 2.04 / 0.42 | 1.30 / 2.04 / 0.41 | | everything (65535) | 53.11 | 45.92 |
| record pack / o (1024 / 2048) | 0.60 / 2.07 | 0.64 / 2.10 | | | | |

Reading: (1) **the bench ran without the production lever F1** (`QWEN4_GDN_FILL_UNROLL=1`, ON by default at B = 4 / 8 in `ttnn/model.py`; the bench only runs `gdn_p3.configure()`): with it the stub is 91.9 (-23.2) and t_base 60.5 (-5.8): the reader's rolled fill loops (3 instructions per word; the chunk adds 14.3 k words: replay row tiles 8.2 k, decay 1 k, masks 5.1 k) were the critical path (the compute waits for `cb_cm` first). (2) The real pack count is the modelled 106 (static fingerprint test): the fixed overhead is NOT per-stage sync: fusing sections gains 2 us in total. (3) The compute chunk stages cost 32 (F1) .. 40 us on the critical path (model 29.4 + 0.6 W): the model was right about compute; (4) 25 us were reader / writer RISC work: the writer did R x (17 NoC writes + barrier) serially after o (7.1 us) and merged o row by row before the barrier (4.2).

**What was cut** (QWEN4_GDN_CHUNK_OPT bits, cumulative at W = 8, F1 off -> on; all six ttsim chunk cases + the chip smoke at B = 4 R = 8, B = 4 R = 5, B = 8 R = 4 PASS with all bits):

| bit | change | t8 F1 off | t8 F1 on |
|---|---|---|---|
| 0 | as measured | 115.14 | 91.91 |
| 1 | writer issues the state write + the R record writes (g words staged at word 16 j of the g tile) BEFORE it waits for o, ONE barrier | 109.69 (-5.45) | 86.48 (-5.43) |
| 2 | **the writer (idle until o) builds the chunk inputs: replay row tiles + decay + 5 masks, 16-word-unrolled fills; the reader skips them** | 86.26 (-23.4) | 83.50 (-3.0) |
| 4, 8 | o pushed tile by tile + merged as it lands; one conv init + no redundant pack reconfig | 86.27 / 86.27 (0) | 83.50 (0) |
| 16 | the four K^T transposes in one DST section, R and o two tiles per section instead of one | 84.30 (-2.0) | 81.54 (-2.0) |
| 32, 64 | cu / e^cum / beta e^cum in one section; fused Neumann sections | 84.17 / 84.11 (-0.1) | 81.41 / 81.35 |
| 127 | all | **83.85** | **81.08** |

**Result** (same bench, B = 4, per layer; t_base 66.3 [F1 on: 60.5], 1 row per lane):

| | t4 | t5 | t8 | fit slope / intercept | (t8 - t1)/7 | verdict |
|---|---|---|---|---|---|---|
| model (section 3) | 84.7 | 85.8 | 87.6 | 0.72 | 3.1 | |
| before, F1 off | 103.76 | 106.07 | 115.06 | 2.86 / 92.1 | 6.96 | AMBER |
| **after (`chunk+127`), F1 off** | **76.53** | **80.19** | **83.78** | 1.67 / 70.7 | 2.50 | **PASS (t8 <= 100)** |
| before, F1 on | 80.54 | 85.94 | 91.82 | 2.62 / 71.2 | 3.64 | PASS |
| after, F1 on | 73.77 | 77.36 | 81.03 | 1.68 / 67.9 | 2.10 | PASS |
| B = 8 W = 4, F1 off: before -> after (t_base 69.8) | | | 113.87 -> 79.77 | (t4 - t1)/3 = 14.7 -> 3.33 | | D-716 line 6: PASS |
| B = 8 W = 4, F1 on (t_base 64.1) | | | 90.27 -> 77.09 | 6.83 -> 2.44 | | PASS |

Per extra row at W = 8: 2.5 us/layer = 0.075 ms/row over 30 layers (was 6.96 = 0.21). t4 -> t5 costs 3.7 us (the long Neumann: 2 more products), t5 -> t8 1.2 us/row.

**What is left** (F1 on, +127, 81.0): all compute stages removed -> 63.8, i.e. 17.2 us of chunk compute on the critical path (conv 4.5, commit 6.0, gate chain 3.2, KS / QS 1.8, solve 1.8; the conv shifts are the stub's dummy 36 MM and the real conv replaces them); all reader + writer bits removed -> 73.5, i.e. 7.5 us of IO still exposed. Fidelity of the whole compute kernel: HiFi2 -3.8 us, LoFi -4.3 us at W = 8 (HiFi4 is not where the time goes; the ladder's tf32 verdict is a numerics decision, the time gain is small). SFPU solve + all bits (`chunk2+127`) = 95.8 / 93.0 [F1]: +12 us over the Neumann solve: stay on Neumann. Stub caveats unchanged (section 10): the conv is a dummy.

**For G-A1 (the real kernel)**: keep the structure of OPT bits 1 + 2 (the idle writer RISC builds constants / pending-record tiles; state + records out before o; one barrier), a deeper `cb_cm` / `cb_rk` / `cb_ru` for items > 1 (B = 8: item 1's inputs are built after item 0's round); constants as read-once tensors rather than fills; F1 stays ON.

## 13. The chunked round inside the wide model, the TI harness, the real-kernel gaps (D-722, 2026-12-15, host only; worktree `/home/ttuser/ssinghal/wt/qwen4_wide_h2`, branch ssinghal/qwen4-wide-integ2 = wide-integ + dfl-ka 66cadf38300; commits b103bb7997f (seam), 513feffc6a3 (TI harness), this file's copy = the next commit; nothing pushed)

### 13.1 What is wired (`QWEN4_WIDE_GDN=chunk`, default OFF = K-H's serial `gdn_step` stand-in, call for call)

`WideMixers.gdn` -> `ConverterLayer.mixer_chunk` -> `GdnShard.mixer_chunk`: in-projection -> ONE `gdn_step` launch per layer for the whole round (`gdn_step.chunk_round(w)`: the G-A0c census stub, `QWEN4_GDN_CHUNK_OPT` 127, Neumann solve, V2 pending records, record page stride fixed at 8 = `GDN_REC_STRIDE` so rounds of different widths replay each other's records) -> out-projection. K-B1's `GdnCommitWide` is built in PENDING mode (`_make_committer`, `QWEN4_GDN_COMMIT_WIDE=1`; the commit moves the conv ring only), ADV = the host's accepted counts via `commit_wide(pos, adv, live=None)` once per round after the last layer (the table word `lane`, 0 = idle lane: no replay).
Per GDN layer and chip, allocated by `GdnShard.enable_chunk` in the constructor BEFORE any trace capture (D-177 / D-315): `ring_stack` bf16 tile `[1, 1, 32 (W + 3), 2048]` (1,441,792 B at W = 8; the shape `GdnCommitWide` validates) and `rec` fp32 row-major `[B 8 MAX_W, 1, 1, 272]` (278,528 B at B = 4; 557,056 B at B = 8); no V1 snapshot slab (`snaps` None; the serial path's slab is (W - 1) B 8 x 64 KB = 14.7 MB at B = 4 / W = 8 per layer). 30 layers x (1,441,792 + 278,528) = 51.6 MB per chip. `reset()` zeroes the stack; the records need no reset (lane word 0).
The kernel's environment contract (`ttnn/dfl/chunk_plan.py`, `model.apply_lever_defaults` applies it only under `QWEN4_WIDE` + the chunk flag; explicit conflicting values are refused at build): `QWEN4_GDN_DEPTH_OUT=1` (an import-time constant: the p3 preset's default 3 would win if `gdn_step` is imported first, so the LAUNCH env sets it; `check_build` refuses otherwise), `QWEN4_GDN_DEPTH_IN_ITEMS=1`, `QWEN4_GDN_TAPS_PACKED=1`, defaults OPT 127, F1, OUTLINE 1 (>= 1 required; the measured stub config; the wide lever table's 2 compiles and passes ttsim too, but both arms of a timing A/B must pin the same value). L1: the static CBs are 786,432 B with the plain taps (over the model's 770,112 B = 882,688 - 112,576), **693,312 B with the packed taps (margin 76,800 B)** -> `TAPS_PACKED` is required and checked. `QWEN4_WIDE_ABLATE=gdn` and the process-wide row-stub flags are refused with the chunk flag; `QWEN4_GDN_CHUNK` stays K-H's refused placeholder name.
While `gdn_step.KERNEL_REAL` is False the stub is a TIMING path: its conv is the old per-row tap path, it replays one record, the projection rows of the trunk (`j B + u`) are read as the stub's user-major layout: `chunk` then needs `QWEN4_WIDE_TIMING_ONLY=1` (like K-H's `QWEN4_WIDE_ABLATE`) and its tokens are garbage by contract.

### 13.2 Tests (all host; none needs the chips)

- `tests/test_dfl_chunk_plan_no_device.py` 42 (flag, contract, refusals, buffer shapes vs K-B1's committer, row maps, L1 numbers, `chunk_round` / `rec_stride` / kernel-source pins) and `tests/test_wide_chunk_seam_host.py` 25 (mocked ttnn ops: `enable_chunk` shapes / dtypes / layouts, `mixer_chunk` = project -> reshape view -> ONE run inside `chunk_round` -> deallocate -> out-project and NO allocation in it, env restored on a raise, dispatch `WideMixers.gdn`, `enable_vk(vk)` one argument when off, `GdnCommitWide(gdn, mesh, W)` unchanged when off / `mode=PENDING` when on, `commit_wide` -> `set_adv(adv)` / `(adv, live=)`, `reset_state`, constructor order check -> allocate -> committer, lever env identical without the flag). With K-H / K-B1 / K-A suites together: 614 passed.
- `tests/perf/gdn/chunk_seam_mock.py` (mock device, JIT-compiles the real code): production env, B = 4 W = 4 / 5 / 6 / 8 and B = 8 W = 4 with 2 layers, B = 4 W = 8 and B = 8 W = 4 with **30 layers**: `SEAM OK` (shapes / dtypes / layouts, `check_build`, `mixer_chunk` at W, W - 2 and 4 = one program per (B, w) shared by the layers, `GdnCommitWide` PENDING program, buffer addresses unchanged after the rounds, no row-stub flag leaked). ttsim chunk ladder 6 / 6 PASS on this tree; off-path ELF proof (`rows_full_offpath.sh`) PASS after the `GDN_REC_STRIDE` kernel edit (reader / writer / compute byte-identical to qwen4-1m-integ with the flags off).

### 13.3 The token-identity harness (`tests/perf/gdn/ti_ab.py`, window `ti_ab_window.sh`, NOT run; 31 host tests `tests/test_ti_ab_no_device.py`)

The user sign-off gate TI of 7.1 as a script. Arms (one process each): **A** non-speculative AR (`Qwen4Model.generate`, the plain path; `--margins`: the top-2 logit gap of every position from the eager `head_logits`, self-checked against the emitted token), **B** `QWEN4_WIDE=8 QWEN4_WIDE_GDN=chunk` K = 7, **C** `QWEN4_WIDE=8` serial verify K = 7. B and C run `generate_wide(..., draft_hook=, force=)` with ORACLE drafts (arm A's next ids, corrupted at the G1 pattern `mixed` so every advance 1 .. W occurs, or `full`) and TEACHER FORCING: the committed stream is arm A's, a verify row whose argmax differs is a MISMATCH recorded at its stream index, the round is cut there and the next one continues from arm A's context. Free-running streams diverge for good at the first flipped argmax, so agreement would measure when the first near-tie falls; here every committed position is compared once, in arm A's context, through the chunked rows + V2 replay + commit at every ADV. Gates: (1) first 32 tokens of every prompt equal; (2) agreement >= 99.5 %; (3) every mismatch a near-tie (arm A top-2 gap < 0.1; no margins = UNDETERMINED); (4) acceptance of B within 2 % (absolute) of C under the same drafts; (5) token ids in range, GDN states finite, `--idle-probe N`: the last lane idle (table word 0) for N rounds, its state bit-unchanged; plus coverage >= 100 prompts x >= 256 tokens. Result PASS / FAIL / INCOMPLETE (a gate undetermined or coverage short) / **STUB** (the census stub: never a pass). The noise floor of arm C (the serial verify in the same loop) splits B's mismatches into those also in C (the reference path: G1 found the plain `decode_demo` reference differing from the wide path from token 0 on random-id prompts) and B-only (the chunked kernel's). Window: `PROMPTS=<json, >= 100 token-id lists> bash ti_ab_window.sh all` (<= 170 min of chips; a / b / c separately <= 70 min; `cmp` host only); the 16-prompt g0 sets are too small.
One edit outside the harness: `MtpWideModel.generate_wide(force=None)` (default unchanged) calls `force.first(x)` / `force.verdict(round, emitted, v, d, y)`.

### 13.4 What the census stub still skips vs the production shape = the G-A1 list

| # | item | census stub today | real kernel needs | status |
|---|---|---|---|---|
| 1 | all 30 GDN layers | one program per (B, w), only buffer addresses differ | same | DONE: 30-layer mock compile, host shape tests |
| 2 | head counts per chip | the production constants (8 value heads, QKV 2048 per chip), 32 items at B = 4, 64 at B = 8 (one per core on 110) | same | DONE (B 8 <= 110 -> B <= 13; B = 16 refused) |
| 3 | state dtype / layout | fp32 head-major DRAM-sharded `gdn_p3.alloc_state`, in place; the stub leaves S_0 + ONE replayed record | same buffer; S_0 + `adv` records | dtype / layout DONE, replay count = #6 |
| 4 | DEPTH_OUT / L1 | needs DEPTH_OUT 1 (p3 preset 3), packed taps, 693,312 B static CBs (+76,800 B margin) | same; the serial arm keeps 3 | DONE: contract + refusals; launch env must set it (import-time) |
| 5 | conv | old per-row tap path on `ring[0 .. 3]` + a dummy 36-matmul shift | conv inputs of the W rows from `ring_stack` role pages A B C + the round's earlier rows, real selection matrices (the stub already pays the matmuls: 5.96 us) | OPEN |
| 6 | ADV replay | replays exactly one record, fixed | prologue reads the lane word `adv` (commit table address as a runtime arg), replays records 0 .. adv - 1 as ONE rank-adv update with the decays (rows >= adv zeroed: fixed shapes, no data-dependent control flow), 0 = none; ~ one more commit-pass-sized stage [E +6 us/layer -> t8 ~ 90 us, still < 100] | DONE in G-A1 (writer prologue + compute `replay_real`; ttsim, the previous round's width may exceed this round's) |
| 7 | W_j ring writes | none | the new conv row of round row j -> role page W_{j+1} (page 3 + j) of `ring_stack`, lane = tile row (K-B1 layout, role stride 64 tile pages) | DONE in G-A1 (reader ring writes, role-striped over the head's cores; ttsim ring exact) |
| 8 | table plumbing | none | `GdnCommitWide.table` address into the reader / writer runtime args (stable: `check_addresses`) | OPEN with #6 |
| 9 | row layout | tile row `lane R + j` (user-major); the trunk carrier is `j B + u` (iface I1) | `chunk_plan.row_perm` / `perm_matrix` (host oracle, tested): reader row addressing + writer out rows, no permutation op | DONE in G-A1 (`carrier_row` in reader / writer; no permutation) |
| 10 | record page layout | page `(lane 8 + head) R + j` | fixed stride 8 so rounds of any width interchange | DONE (kernels, host, smoke, ttsim, mock, ELF proof) |
| 11 | prefill hand-off | none (`reset()` zeroes the stack) | the production prefill leaves the conv history in `ring[0 .. 2]` + the state; the chunked mode needs it in `ring_stack` pages 0 .. 2 (3 copies per layer at admission); the TI harness prefills through chunked rounds and needs no hand-off | DONE in G-A1 on host stand-ins (`sp4_dev.stack_hand_off` + `GdnCommitWide.clear_lane`); device ops untested on silicon |
| 12 | admission / idle lane | `commit_wide(live=)` -> word 0 (no replay) wired in the model; the K-F adapter calls `commit_wide(pos, adv)` (idle rows adv 1) | adapter passes `(pos, adv, live)`; harmless until admission, which resets the state | DONE in G-A1 (`commit_live` capability: the adapter passes `(pos, adv, live)` to a model that asks; 3 adapter host tests x modes) |
| 13 | shapes beyond | B = 8 W = 8 needs 64 projection rows > one 32-row tile; B = 16: 128 items > 110 cores | out of scope (B = 8 serves W = 4) | refused by `check_shape` |
| 14 | items > 1 per core | `cb_cm` / `cb_rk` / `cb_ru` one item deep | deeper only if B > 13 is ever served | out of scope |
| 15 | tokens | not the serial path's | `KERNEL_REAL = True` only after the 7.1 numeric gates (per round vs fp64, 32-round drift, strong-decay, NaN-poisoned idle lane) and TI | `KERNEL_REAL` flipped True in G-A1 on ttsim evidence; the sign-off stays the TI verdict (`ti_ab_window.sh all`); `QWEN4_GDN_CHUNK_STUB=1` keeps the census stub (timing only) |
| 16 | trace safety | `chunk_round` toggles `os.environ` in host Python at build / first call, never in a replayed trace; every persistent buffer exists before capture | | DONE (tests) |

Cheap fixes made now: the record stride (#10), the env contract + L1 refusal (#4), the `live` mask (#12 model side), the 30-layer / all-width compile evidence (#1 #2). Not cheap, and not attempted without a chip to validate: #5 - #9 (they change the reader / writer / compute prologue and need the chip numerics of the 7.1 gates).

### 13.5 Next windows

1. **Ablation run** (unchanged from section 12): one trimmed run of `rows_full_ga0c_abl_window.sh` (~4 min, one chip) for the 7.5 us of IO still exposed.
2. **Chunked-in-model first window** (after G1; <= 75 min, 4 chips): `ka_wide_chunk_window.sh` = `g1_run.py` twice in ONE claim, serial vs `QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 QWEN4_WIDE_TIMING_ONLY=1 QWEN4_GDN_DEPTH_OUT=1` (+ the contract), widths 8 / 6 / 5 / 4, no token gate: the GDN share of the round (serial minus chunk at each width) and the slope c. Prediction [E]: serial GDN = W launches x 65.9 us x 30 = 15.8 ms at W = 8 (slope ~2.0 ms/row), chunked 30 x 81 .. 84 us = 2.4 .. 2.5 ms (0.074 ms/row [M, stub]); never quote tok/s from it (garbage tokens).
3. **TI** (G-A1 landed, section 14: `KERNEL_REAL` is True; run `real_chunk_window.sh` first, then): `ti_ab_window.sh all`.

## 14. G-A1: the chunked kernel is the REAL round (D-725, 2026-12-15; host + ttsim, NO chip; worktree `/home/ttuser/ssinghal/wt/qwen4_wide_h2`, branch ssinghal/qwen4-wide-integ2; commits in the program DECISIONS D-725; nothing pushed)

### 14.1 What the real round does (`QWEN4_GDN_CHUNK_REAL=1`, kernels `GDN_CHUNK_REAL`; `gdn_step.KERNEL_REAL` is now True unless `QWEN4_GDN_CHUNK_STUB=1` is set at import = the census stub of sections 9 - 13 for timing comparisons)

| piece | where | what |
|---|---|---|
| row layout (#9) | reader `carrier_row(lane, j) = j B + lane` (the stub: `lane R + j`), writer likewise | the trunk's carrier rows are the kernel's rows, no permutation anywhere; the lane count is `projected rows // W` (the projection view is the B W logical rows) |
| conv (#5) | reader `read_conv_history` (replaces the stub's 36 conv-shift matmuls, compute skips `cb_sh`) | the three older conv-input tiles X(-k) (k = 1 .. 3) of the carrier layout are gathered from ONE tile column: rows d >= k B from the projection page rows d - k B (in-round shift), rows j B .. j B + B - 1 (j < k) from the history role `3 - k + j` of `ring_stack` (A = t-3, B = t-2, C = t-1). Runs stay inside one face row (16 rows) at both ends: 2 NoC reads of `n x 32 B` per run, ~360 small reads per item [E, unmeasured]. `conv_silu` and the packed tap image are unchanged. `chunk_plan.conv_gather_runs` is the host transcription (15 tests: every tile row covered once) |
| ring writes (#7) | reader t-loop | round row m < W: rows `m B .. m B + B - 1` of the conv-input tile -> rows 0 .. B - 1 of page `(3 + m) 64 + tile` (role W_(m+1)); the W round rows of a head are striped over its cores (`write_flags` bits 8 .. = `chunk_plan.ring_write_roles`, every row once, 49 tests) |
| ADV replay (#6, #8) | writer prologue + compute `replay_real` | the table (`GdnCommitWide.table`, runtime arg + `TensorAccessor`) word `lane` = n = rows advanced in the previous round (0 = idle / first round: replay of nothing; the kernel reads `min(word, 8)` = the record page stride, NOT this round's width: the previous round may be wider, K-F's adaptive widths). Records 0 .. n-1 of the item -> rows 0 .. n-1 of the k / u row tiles (rows >= n zero), their g words -> a scratch; the RISC soft-float suffix products gamma_j = g_(j+1) .. g_(n-1) fill a gamma tile (row j, every column) and the decay tile (G = g_0 .. g_(n-1)); compute scales the u rows by gamma on the SFPU (exact, copy + mul) and runs the existing replay (`S_n = G S + K^T diag(gamma) U`, one rank-n update). No data-dependent control flow in compute |
| L1 | `gdn_step.chunk_l1_bytes(real=True)` | 702,528 B with the packed taps (stub 693,312: -3 shift tiles, + decay tile + 4 scaled u tiles + 1 KiB table scratch), margin 67,584 B under the model's 770,112 B; the plain taps (795,648 B) still do not fit |
| env contract | `chunk_plan.check_flags(kernel_real=True)` | as before + `QWEN4_GDN_CHUNK_OPT & 3 == 3` (the writer builds the replay inputs and chunk masks; 127 is the model's); `QWEN4_GDN_SILU_ROWS` is ignored by the real build (full-tile SiLU: ~+1 us [E] vs the stub's row-limited SiLU); `QWEN4_GDN_CHUNK_REAL` is owned by `chunk_round` |
| model seam | `GdnShard.mixer_chunk`, `MtpWideModel.__init__` | real: `gs.run(view, None, None, ..., rec=, ring_stack=, table=)`; the committer's table and the committer itself are stored on every GDN shard after `_make_committer`; `check_chunk_real` refuses a ring stack that is not `32 (W_max + 3)` rows with W <= W_max (a narrower round runs on the widest round's stack), a missing table, a table < 32 words |
| prefill hand-off (#11) | `sp4_dev.gdn_hand_off` -> `stack_hand_off` + `GdnCommitWide.clear_lane` | a chunk shard (it has `ring_stack`): the 3 raw rows of `carry.history` go to tile rows `32 j + lane` of roles A, B, C as ONE masked update of the whole stack (every other element bit for bit: x * 1 + 0 * row), the state as before, and the lane's table word is zeroed (PENDING mode, idempotent: no upload when already 0) so the next round replays NO record of the lane's previous occupant on the fresh state |
| live mask (#12) | `server/wide.py` `commit_live` capability, `adapter._commit_wide`, `MtpWideModel.commit_live` | a model that advertises `commit_live` (the chunk model) gets `commit_wide(pos, adv, live)` / `commit=(pos, adv, live)` with the round's live-lane mask: an idle / padding lane gets table word 0 (no replay, the ring does not move). Models without the attribute get the unchanged 2-tuple |

### 14.2 Evidence (ttsim, functional, one thread; no timing, no chip)

`tests/perf/gdn/real_chunk_check.py` = the SMALL real-numerics check, one chip or ttsim: ONE launch of the real kernel on the previous round's W records (a mix of idle / partial / full lanes) and compares the state, the gated rows (carrier rows), the new records and the stacked ring with the SERIAL chain (`gdn_step.reference_step` row by row, the oracle of the serial-verify path); `--solve 1` = Neumann matmul solve (tf32 operands), `--solve 2` = SFPU `triangle_solve_tile` (fp32); `--prev-width` = a previous round of another width. Ladder `real_chunk_sim.sh` (10 cases): PASS b4w8 (adv 0,3,8,1), b4w8 full (8,8,8,8), one (1,1,1,1), idle (0,0,0,0), b4w5, b4w2, b8w4, b4w4 after an 8-row round, b4w8 after a 2-row round, b4w8 SFPU solve. Typical numbers (b4w8): state PCC 0.9999998 (every lane, idle lane bit-equal), gated PCC 0.99999 (every row j 0.99998 .. 0.99999, max abs 0.047 bf16), record k 0.999996, u 0.9999998, g max rel 8.4e-4 .. 1.0e-3, the ring exact. One bug found by the ladder: the lane count was `32 // W` for a W that does not divide 32 (the check built a 32-row projection; the model's view is B W rows) and the replay count was clamped to the CURRENT width (wrong after a wider round): both fixed and in the ladder.
Host (one thread): chunk_plan 134, rows_chunked 19, rows_full 39, wide-chunk seam 31, TI harness 31, mtp_wide 174, commit_wide 32, hand-off / clear_lane 12, wp0b 6, sp4 54, gdn_step oracle / tables / cb_sim 1 + 36 + 34, wide_plan 79, server 844 (+ 3 skipped: no vllm): all pass. Mock-device JIT compile of the real kernels (Neumann solve B = 4 W = 2 / 5 / 8, B = 8 W = 4; SFPU solve B = 4 W = 8) and of the stub: COMPILED; off-path ELF proof (`rows_full_offpath.sh`): PASS (flags off: reader / writer / compute byte-identical to qwen4-1m-integ).

### 14.3 What is NOT done / the risk to read before the TI window

- **No chip number for the real kernel** and no token evidence: `KERNEL_REAL` is True so that the TI harness (`ti_ab.py`, gate TI) measures the real round; the sign-off is the TI verdict, not this section. `ti_ab_window.sh all` needs a >= 100-prompt json and the chips (see D-725 for the command).
- **Cost (keep c: the 83.8 us/layer census must not come back):** added to the stub: ~360 small NoC reads per item (reader gather; hiding behind compute unmeasured), full-tile SiLU (~+1 us), gamma scaling of u (~+1.5 us), the RISC prologue (n <= 8 g reads + 8 soft-float multiplies); removed: the 36 conv-shift matmuls (-5.96 us at the stub). Net [E] ~ +0 .. +6 us per layer at B = 4 W = 8 (t8 ~ 84 .. 90 us, still under the 100 us line); `real_chunk_window.sh` Part B measures it per (B, W, solve) in ~10 min of one chip.
- The prefill hand-off and the live mask are host-tested on stand-ins (torch ops of `test_wp0b_handoff_no_device`, `FakeWide`); the device ops of the one-masked-update (`ttnn.multiply` / `add` over the 1.4 MB stack) are the ones `gdn_hand_off` already uses on a single slot. The TI harness prefills through chunked rounds and does not exercise it.
- B = 8 W = 8 (64 rows) and B > 13 stay out of scope (`check_shape`).

### 14.4 The window (ONE chip, <= 25 min, NOT run)

```
cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1          # claims=[] foreign=0
bin/chips.sh acquire ga1 30 2
bin/chips.sh run ga1 -- bash /home/ttuser/ssinghal/wt/qwen4_wide_h2/models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/real_chunk_window.sh ga1_$(date -u +%m%d_%H%MZ)
bin/chips.sh release ga1
```
Part A: 10 correctness cases (tf32 + fp32 solve at B = 4 W = 8 and B = 8 W = 4, the advance mixes, W = 5, the adaptive widths; a FAIL stops the window), Part B: per-layer time by trace replay (B = 4 W = 8 / 5 / 4, B = 8 W = 4, both solves), PASS t(B4 W8 tf32) <= 100 us, STOP > 150. Then the full TI: `ti_ab_window.sh all`.
