# KA_DESIGN: the real K-A kernel (multi-row GDN verify, W <= 8, B = 4 first), written at G-A0b (D-711, 2026-12-15, fork, host-only, no chip)

Worktree `/home/ttuser/ssinghal/wt/qwen4_dfl_ka` (ssinghal/qwen4-dfl-ka). Copy in the tree: `models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/KA_DESIGN.md`. Evidence tags: [M] measured (silicon G-A0, ttsim, host torch), [E] modelled, nothing here is a chip number for the new kernel.

## 0. Verdict

1. PRIMARY design = **chunked / WY batched form + V2 deferred write-back** (D-717, D-716). One launch per layer per round, the state S_0 of a (lane, head) item is read once into L1, written once, never re-read per row.
   The W rows are solved together with a (W x W) unit-lower-triangular system, not W dependent state updates.
2. Modelled per layer, B = 4 [E]: t(W=4) 77.6 us, t(W=5) 78.4, t(W=8) 80.2 (band 69 .. 91 at +-40 % on the modelled terms) vs today's t1 = 65.86 [M] and the serial stub t8 = 156.81 [M]. Near flat in W.
   Slope (t8 - t1)/7 = 2.05 us/row/layer (band 0.45 .. 3.6); (t8 - t2)/6 = 0.68 (band 0.3 .. 1.5). Target <= 6, stop > 13: the model clears the line by 3x at the centre and 1.7x at the +40 % edge.
3. SERIAL per-row form (`gdn_step` repeated, or its G-A0b multi-row proxy) stays as fallback AND as the bit-level oracle. Its slope is 13.0 [M] (stub) or 7 .. 9 (optimised sequential [E]): it CANNOT meet <= 6 by construction.
4. The price of the batched form: results are no longer bit-identical to the serial chain (fp32 reassociation + tf32 operands). Measured on the host oracle: o and S within 5.1e-4 / 9.8e-4 of fp64 (serial tf32 chain: 5.0e-4 / 4.8e-4); no accumulation over 128 rounds. A token-identity A/B gate is mandatory (section 7).
5. V2 is primary (K-B1, D-718: V1 commit 442 us/round vs V2 128 us at B = 4, W = 8; D-716: no S_1..S_{W-1} writes: 7 x 64 KB x 32 items = 14.7 MB/layer/chip = 32 us/layer = ~1 ms/round of snapshot traffic alone). V1 = fallback only.
6. Next gate recommended: **G-A0c** (timing census stub of the chunked form, section 9) before the numerics-bearing kernel is written; G-A0b (this commit) measures the V2 record / replay extras and V1-vs-V2 in-kernel.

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

## 3. Op census and modelled cost (per layer, per item = per core, units calibrated so one serial `gdn_step` recurrence row = 136 ops = 13.0 us [M, G-A0])

Unit costs used (calibrated on the stub, not on the new ops): MM 0.12 us, SFPU / copy 0.075, pack (PK) 0.08, transpose (TR) 0.10.

| stage | MM | SFPU/copy | PK | TR | us |
|---|---|---|---|---|---|
| conv shift matmuls (W-independent) | 36 | | | | 4.3 |
| verify core, W 5 .. 8 (W <= 4: -2 MM, -2 SFPU) | 53 | 40 | 25 | 5 | 11.9 |
| V2 commit / replay pass (16 state tiles) | 16 | 32 + aux | 16 | 4 | 6.3 |
| per-row RISC side (a/b/z reads, o merge, out rows, record + ring-role writes) | | | | | 0.6 / row |

Round totals: chunk core + commit = 17.7 (W = 2), 18.0 (W = 4), 18.2 (W = 5 .. 8). Non-recurrence part of today's launch = 52.86 us [M] (t1 65.86 - 13.0).

| W | t(W) = 52.86 + 4.3 + chunk + 0.6 W, us | (t - t1)/(W - 1), us/row/layer |
|---|---|---|
| 2 | 76.1 | 10.2 (W = 2 has nothing to amortise: the plain serial pair is 78.9) |
| 4 | 77.6 | 3.9 |
| 5 | 78.4 | 3.1 |
| 8 | 80.2 (band 69 .. 91 at +-40 % on the 4.3 + chunk terms) | 2.05 (band 0.45 .. 3.6); (t8 - t2)/6 = 0.68 (band 0.3 .. 1.5) |

Per-layer comparison, B = 4 (slope = (t8 - t1)/7, us/row/layer; x 30 layers / 1000 = ms/row):

| design | t8 | slope | ms/row (30 layers) | meets <= 6 |
|---|---|---|---|---|
| serial `gdn_step` stub (G-A0) [M] | 156.81 | 12.99 | 0.39 | no |
| G-A0b sequential proxy with per-row work (13 + the per-row extras; NOT measured yet) | > 157 | > 13 | > 0.39 | no (the proxy is a timing instrument for the extras, it is not the design) |
| optimised SEQUENTIAL (state in L1, q;k stacked, per-row records, no lazy decay: the lazy-decay variant overflows, test) [E] | 115 .. 129 | 7 .. 9 | 0.21 .. 0.27 | no |
| **chunked / WY V2 (this design)** [E] | **80.2** | **2.05** (0.45 .. 3.6) | **0.06** (0.014 .. 0.11) | **yes** |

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
| tile ops per round per item (W-independent) | | | 105 MM + ~70 SFPU/copy/PK/TR | 4.3 + 11.9 + 6.3 = 22.5 | issue |
| per-row RISC work | | | 6 reads / 3 writes | 0.6 | RISC |
| launches | | | **1 per layer per round** (serial chain: W per layer) | in t1's fixed part | |

Slope composition at W = 8 vs t1: replacing the 13.0 us recurrence by chunk + commit = +5.2, conv shift matmuls +4.3, per-row RISC 8 x 0.6 = +4.8: total +14.3 us over 7 extra rows = 2.05 per row.

## 5. Reuse, new buffers, L1 budget

Reused from `gdn_step` (all four p3 flags): reader state prefetch (chunked 4 KB, STATE_SPLIT 4 tiles on NoC1, OUT_SPLIT 4 tiles), z / norm weight reads, gall (gate tile) mechanism, conv constants, the tail (gated RMS norm, output rows), the writer's output merge, the G-A0b record pack (`record_pack`, 9 tiles per row-record) and `replay_pass` structure (transposes of rk, state-update pass with delta operand, pack to snew), record page layout, the host harness / oracle / ttsim ladder / mock compile of this commit.
New in compute: P0 shift matmuls + stack assembly, the ln g cumsum MM and decay-matrix chain, grams, Neumann products, U / o matmuls, `where`-masked commit, exponent clamp (`min(x, 0)` before exp: the unclamped upper triangle overflows to inf and `inf * 0 = NaN`; the oracle proved it, `test_chunked_form_is_finite_and_exact_for_strong_decays`). New in reader / writer: ring-role reads / writes from the stacked tensor, commit-table word read, ring role W_j writes (dedupe by `write_flags`), stride-8 record pages, ln g in the g segment.

Static CB bytes per core (`gdn_step.l1_bytes`, p3 preset, [M] host arithmetic):

| configuration | bytes |
|---|---|
| shipped p3 (DEPTH_OUT 2, DEPTH_IN 3) | 753,664 (CB region ends at 866,240 = 112,576 + 753,664) |
| DEPTH_OUT 1, state-in 1 deep (the stub's requirement) | 557,056 |
| + packed taps (E1: cb_t 5,184 B) | 463,936 |
| new buffers, NO reuse: KS, QS 32,768 | U 16,384 | gram / solve 8 tiles 32,768 | shift consts 6,144 | record out 9 tiles 36,864 | rk, ru 32,768 | +157,696 |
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
Gates (pre-registered; to be written into the G-A1 checker): vs the fp64 serial chain on a tf32-operand oracle, o rel <= 1e-3 and S rel <= 1.5e-3 per round, 32-round state drift S rel <= 3e-3; chunked-vs-serial (tf32) <= 2e-3; strong-decay finite; NaN-poisoned idle lane bit-unchanged; and an AgentX token-identity A/B (same prompts, K = 7 vs non-speculative greedy: token streams identical on >= N prompts, or the divergences all trace to documented near-ties) before the chunked path becomes the default. Fallback if the A/B fails and the bits matter: V2 with the SERIAL replay (bit-exact, `replay_pass` of this commit) while the verify rows use the chunked form for o only; cost +~6 us/replayed row/layer (modelled, D-708).

## 8. Fallbacks, ordered

1. Chunked verify + serial V2 replay (bit-exact state; o still chunked): +~6 us per replayed row per layer (+~20 us/layer at adv 3.4) [E].
2. Optimised sequential V2 (state in L1, per-row records): slope 7 .. 9 [E]: misses the <= 6 line, below the 13 stop line; K = 7 vs K = 4 break-even c < 0.98 ms/row (D-716) still holds with the other terms.
3. G-A0 serial stub = shipped-class cost (13.0 us/row): c_GDN 0.39 ms/row.
4. V1 snapshots (K-B1: 442 us/round commit + 32 us/layer of snapshot NoC writes): only if V2 is proven wrong.

## 9. Gates

- **G-A0b (this commit, host-only part DONE)**: ttsim ladder PASS (B = 4 R = 4, 6, 8; B = 8 R = 4; modes per-row, + V2 records, + V1 snapshots, + both, + replay of 3 / 5 / 7 pending records; V1 also at DEPTH_OUT 2), off-path ELF proof PASS (reader ncrisc, writer brisc, compute trisc0 .. 2 byte-identical to ssinghal/qwen4-1m-integ with the flag off), 39 host tests, mock compile of every variant. **Chip window written, NOT run**: `rows_full_ga0b_window.sh` (one chip, ~15 min). It measures the per-row extras of the SEQUENTIAL proxy (records, replay, V1) and V1 vs V2 in-kernel. It cannot test the primary design: the proxy repeats the recurrence R times (expected slope 13 + extras).
- **G-A0c (proposed, not built)**: timing census stub of the chunked form: the section 3 ops (69 MM + 36 conv MM + ~70 other tile ops per item, dummy numerics, same CB / NoC structure as `gdn_step`) behind the same default-off flag. One chip, 15 min. Pass: t8 <= 100 us at B = 4 (modelled 80.2, band 69 .. 91) i.e. slope vs t1 <= 5; stop: slope > 13. This is the cheapest test of the model that matters; recommended before the numerics are written (est. 2 .. 3 days host work).
- **G-A1 (real kernel on chip)**: PASS slope (t8 - t1)/7 <= 6 us/row/layer (t8 <= ~108 us at B = 4, the 0.20 ms/row GDN budget of D-716) AND the section 7 numeric gates; STOP > 13 (the stub's slope). A miss in (6, 13] allows one redesign iteration (fallback 1 / 2).
- **G-A2**: K = 7 end-to-end with K-B1's commit (V2 pending mode), token-identity A/B on AgentX.

## 10. Open items / risks (what would change the plan)

1. tf32 MM cost 0.12 us (calibrated on the stub's mixed ops) may be optimistic for the 16-tile accumulate chains; +40 % still passes. G-A0c is the test.
2. Aliasing cb_snew as verify operand and DRAM source (section 5); fallback +1.2 us.
3. B = 8 W = 8 (64 rows) is outside this design; B = 8 W = 4 fits (32 rows).
4. The numerics contract change needs the user's sign-off before the chunked path is the default (section 7).
5. The G-A0b proxy's V1 writes to separate tensors, K-B1's slab is dense: addressing only.
