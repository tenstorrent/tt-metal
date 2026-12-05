# MTP_PLAN_BATCH: batch-configurable plan, B in {4,8,16,32} x {plain, MTP k=1, MTP k=2} (b6-mtp-plan, CPU only)

Tags: [M] measured on this box or on the b5 real-text device chains; [C] calculated from measured bytes/specs; [E] estimate (new kernel, unmeasured). Supersedes the B=32 framing; the B=16 plan (`MTP_PLAN.md`) is the k=1 detail (exact MTP computation, acceptance method, GDN rollback options). Model: `tests/perf/mtp/mtp_batch_model.py` -> `mtp_batch_model.{json,txt}`; routing `mtp_routing.json`; k=2 `mtp_chain.json`.

## 0. Verdict (blunt)
1. **200 tok/s/u is not reachable at any B with levers buildable in ~3 days.** Best 3-day config: B=1..4 MTP k=1, 110-126 tok/s/u (B=4: 110 with serial GDN + stock AR, 116 with custom AR + 2-stage head [E]; total 440-460 tok/s). With EVERY known lever incl. the unbuilt QSA-P2, HC+AR fusion, key-split sdpa (about 10 more days, [E]): B=4 151, B=2 161, B=1 169 (176 at alpha 0.794). Plain B=4 is 74 tok/s/u today-kernels [M-derived].
2. 200 needs step <= 8.63 ms (k=1, alpha 0.726 [M]; 8.9 ms at 0.794) or <= 10.3 ms (k=2). The all-lever B=4 k=1 step is 11.4 ms [E]. The DRAM roofline of that step is 6.5 ms [C], so 200 means >= 75 % of roofline on EVERY op incl. per-layer fixed costs: that is the TARGETS "S6 everywhere" design (multi-week), not a plumbing job.
3. **k=2 can chain** (the HF layer returns its 4H output for exactly that): 2nd-draft acceptance given the 1st accepted = 0.457 (CI 0.428-0.485, 128 users; 0.442, 288 users, section 6) [M]; tokens/round 1 + 0.794 + 0.794 x 0.457 = 2.16 vs 1.79. On the alpha-0.726 basis of the table below k=2 is +2.5 % at B=4 (extra MTP pass + 3-row GDN = +1.9 ms); with the loop-faithful E of section 6 it is +7 % (stage A) to +12 % (all levers). Ship k=1 first, k=2 second; **k = 3..7, trees, one-pass drafting: section 6, not worth it** (on the mixed-text workload; GSM8K, section 7: a1 0.93, a2 0.61-0.66, same optimum k = 2, and 200 tok/s/u is reached at B=4 only with every lever).
4. Total-throughput view: B=32 plain 57 tok/s/u (1825 tok/s) -> B=16 k=1 92 (1465) -> B=8 k=1 103 (824) -> B=4 k=1 110 (438) [E, stage A]. Smaller B buys only +7..11 tok/s/u per halving below 16 because the B-independent floor is 89 % of the B=4 step (section 2).
5. First 'B=4 MTP' number: ~20 h wall (B-aware plumbing + MTP path with the existing GDN kernel twice, 100 tok/s/u [E]); serial GDN kernel (WP1, running) lifts it to 110.

Definitions fixed here: "A1" in `MTP_PLAN.md` (0.726, teacher-forced) is the planning value; its "A2 = 0.794" is NOT a second draft: it is the first-draft acceptance when the fed token is the main model's own pick (the decode-loop state, 46 % of positions) [M]. The k=2 second draft is `a2` = P(2nd draft == main top-1 | fed x[i+1] is main's pick AND draft 1 accepted AND x[i+2] == draft 1) = 0.457 [M, `mtp_acc_stats.py --chain`: pass 2 keeps the KV of slots <= i from pass 1 and chains only the new slot, i.e. the loop state; teacher-forced text, greedy; sampled decode lower, 0.55 first-draft bound [M]].

## 1. Config matrix (step ms, tok/s/u at alpha 0.726 [M]; k=2 uses a2 0.457; total = B x tok/s/u)
Stage A = today's kernels + B-aware plumbing (live-lane GDN, duplicate-fill dead rows) + serial 2/3-row GDN kernel + stock AR + native 2-tile forms where rows > 32. Stage B = A + custom one-phase AR, 2-stage head, HC read/write fusion, QSA-P2, key-split sdpa, GDN-P4, trimmed moe_compute [all E]. "step for 200" = ms the step must be. Roofline = DRAM bytes/chip at 455 GB/s [C: TARGETS s5 policy, real-text A] + custom AR 0.62 + host 0.5 + 0.46 launch.

| B | mode | rows | A step | A tok/s/u | A total | B step | B tok/s/u (0.794) | step for 200 | roofline step | roofline tok/s/u |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (ref) | plain | 1 | 12.56 | 80 | 80 | 8.46 | 118 | 5.0 | 4.56 | 219 |
| 1 (ref) | k=1 | 2 | 14.52 | 119 | 119 | 10.20 | 169 (176) | 8.63 | 5.15 | 335 |
| 4 | plain | 4 | 13.44 | 74 | 298 | 9.35 | 107 | 5.0 | 5.52 | 181 |
| 4 | k=1 | 8 | 15.75 | 110 | 438 | 11.43 | 151 (157) | 8.63 | 6.52 | 265 |
| 4 | k=2 | 12 | 17.85 | 115 | 461 | 13.31 | 155 (162) | 10.29 | 7.39 | 278 |
| 8 | plain | 8 | 14.23 | 70 | 562 | 10.13 | 99 | 5.0 | 6.45 | 155 |
| 8 | k=1 | 16 | 16.75 | 103 | 824 | 12.45 | 139 (144) | 8.63 | 7.72 | 224 |
| 8 | k=2 | 24 | 18.97 | 109 | 868 | 14.64 | 141 (147) | 10.29 | 8.79 | 234 |
| 16 | plain | 16 | 15.74 | 63.5 | 1016 | 11.66 | 86 | 5.0 | 7.81 | 128 |
| 16 | k=1 | 32 | 18.84 | 92 | 1465 | 14.94 | 116 (120) | 8.63 | 9.40 | 184 |
| 16 | k=2 | 48 | 23.61 | 87 | 1395 | 19.07 | 108 (113) | 10.29 | 10.69 | 192 |
| 32 | plain | 32 | 17.53 | 57 | 1825 | 13.81 | 72 | 5.0 | 9.75 | 103 |
| 32 | k=1 | 64 | 24.07 | 72 | 2294 | 19.55 | 88 (92) | 8.63 | 11.75 | 147 |
| 32 | k=2 | 96 | 30.30 | 68 | 2173 | 24.83 | 83 (87) | 10.29 | 13.39 | 154 |

alpha 0.6 (sampling-like) k=1 stage A: B=4 102, B=8 96, B=16 85, B=32 66.5 [E]. Stage A + only custom AR + 2-stage head (a 3-day-plausible subset, WY GDN): B=4 120, B=8 112, B=16 101, B=32 79 [E]. Naive GDN (existing kernel twice + state copy, Python only) k=1: B=4 100, B=8 93, B=16 81, B=32 62 [E+M: b2-gdn measured naive 298.8 us/layer at 32 lanes]. Anchor [M]: plain B=32 = 15.80 ms slice + 80 x 15.38 us AR + 0.5 ms host = 17.53 ms. Rows <= 32 (one M tile) for B x r <= 32: B=4/8 k=2 and B=16 k=1 need NO 64-row work; B=32 k=1 and B=16 k=2 do.

Reaching 200 needs, at B=4 k=1, 2.8 ms below the all-lever 11.4 ms. No known kernel provides it; candidates: per-layer megakernel (removes the ~66 us GDN front, ~140 us QSA non-sdpa, ~19 us MoE fixed, 2 x 22 us HC, launch gaps: [E] 2-3 ms, weeks), better draft head (alpha 0.9 -> 9.5 ms, still short [C]).

## 2. B-awareness audit: how each op scales with LIVE lanes/tokens, and the floor
Today `USERS = 32` is a constant (`tt/model.py:52`; lanes `88-107`, `layer.py:43,182-184`), dead lanes feed token 0, so a B=4 run today pays the full 32-lane GDN and the 32-row kernels. What actually shrinks with B:

| op (count) | cost vs live lanes L / tokens T | B=4 vs B=32 | plumbing for B<32 | floor? |
|---|---|---|---|---|
| gdn_step (30) | t(L) = 51.5 + 0.4 L + 15 ceil(L/13) us [M: b2-gdn fit, 8/16/24/32 lanes, +-1 us; 13 head-groups -> items per core 1 (L<=13) / 2 / 3] | 68 vs 109 us: -1.25 ms | state/ring rows = B instead of 32; conv-ring phase per lane (D-11 breaks once users advance differently: needs in-place ring or per-lane phase); kernel already derives rows from the projection shape | 66.5 us/layer fixed (2.0 ms) |
| moe_compute (40) | 29.2 + 3.97 A(T) us [M]; A real-text busiest chip: T=1 3.6, 2 5.7, 4 8.9, 8 13.5, 16 19.5, 32 26.6, 64 (32 users x 2) 32.6, k=2 B=32 36.3 [M]; uniform model would say 40.8/55.6 at 32/64 [C] | A 10.2 vs 26.6: -2.6 ms | already free today IF the 28 dead lanes are bit-identical (route to one shared token: A(B+1)); duplicate-routing in the router worker removes the +1.3 experts (+0.21 ms at B=4); measure in E-B | 29.2 us x 40 = 1.17 ms |
| QSA chain (10) | stock sparse_sdpa is per-core row-latency bound (keys split over 2L cores, ~8.5 GB/s each) below the ~300 GB/s gather ceiling: 123.6 us FLAT for L <= 16, then 7.0 us/lane ([M] at 16, [C] above); rest 139 us flat (+3 us/lane above 16 [E]). Chain 263 us at L=16 [M], ~259 at L=2, 411 at L=32 [E] | -0.04 ms (no gain) | lane packing: user u -> DP pair u // (B/2), a user's rows in adjacent lanes of ONE pair; B=4: 2 users/pair; B=2 1/pair; B=1 unbalanced (pair 1 idle) | 2.6 ms; only a key-split sdpa (b2-qsa P2 #1, 123.6 -> ~35 us at L<=4 [E]) shrinks it |
| HC read/write (80+80), dense/GDN/QSA/shared/router matmuls, LM head, PLE, embedding | weight-byte bound at M <= 32: flat [M: b4 groups: HC read 30.7, write 8-12, GDN in/out proj 19.8 us, head 288 us] | 0 | none | 4.50 ms (anchor minus the three B-dependent rows; HC ~2.5 after bf8) |
| moe_front / R1 tail / gr_* | 32-row wired, flat 17.4 / 8.8 us [M] | 0 | none | in the 4.50 ms |
| AR (80) / host | 15.38 us flat 1..32 rows [M] / 0.5 ms [M] | 0 | none | 1.23 + 0.50 ms |

**B=4 plain floor [M-derived, stage A]:** rest 4.50 + GDN 2.04 + moe_compute 2.58 + QSA 2.59 + AR 1.23 + host 0.50 = 13.44 ms (74 tok/s/u). B-independent part (rest, GDN fixed 2.0, moe fixed 1.17, QSA 2.5, AR, host) = 11.9 ms = 89 %. So B=4 is 4.1 ms below B=32 plain, and MTP (k=1) adds 2.3 ms at B=4 (MTP layer + head 0.92, GDN +0.85, MoE rows +0.5) [E].
**Levers to go below, all new kernels [E]:** custom AR -0.61 ms (b5-ringlite), HC read+AR-boundary fusion -0.9, QSA-P2 -0.88 and key-split sdpa -0.5 (b2-qsa), GDN-P4 -0.3, moe_compute fixed trim -0.4, 2-stage head -0.12/pass: sum -4.1 ms -> B=4 plain 9.35, k=1 11.43.

## 3. Work packages (batch-configurable order). Chips: one per WP at a time (4 chips). Hours [E].
| # | WP (owner) | chips | h | gate | needs sync audit |
|--:|---|--:|--:|---|---|
| 0 | **B-aware plumbing + sweep E-B** (b5-model): `USERS` -> B config, GDN state/ring rows = B, live-lane params to gdn_step/QSA, duplicate-fill dead rows (stock: token-0 fill first, +0.21 ms at B=4), host/sampler/KV maps for B | 1 | 10-12 | per-slice replay-only B=4/8/16/32 = 11.7 / 12.5 / 14.0 / 15.8 ms +-5 %; kill if B=4 > 12.7 | no (stock ops, Python) |
| 1 | GDN serial 2-row kernel + double-slot rollback (b2-gdn, running) | 1 | 30-40 | PCC S1/S2 >= 0.9999 at L=4,8,16,32; in situ <= fit + 13.1 x items + 15 +10 % (167 us at 32) | YES (reader slot select; L1: 1 item/core at B<=13 is easy, 3 items tight, 16 KB headroom) |
| 2 | MTP k=1 path (b5-model + b6): `Mtp` weights on device (bfp8 fc, bfp4 experts), embedding row, fuse, draft head chain, verify/accept, per-user position + KV/ring rollback, uniform trace selects draft row by accept flag | 1 | 12-16 | greedy output == plain greedy; acceptance on device within 2 points of 0.726; first B=4 number | no (stock ops); GDN slot select inherits WP1's audit |
| 3 | QSA lanes = (user,row) (b2-qsa): E2 small-L probe, per-lane positions, packing above | 1 | 6-8 | chain 258-263 us at L=2/4/8 (flat), 411 +-10 % at 32 | no |
| 4 | custom one-phase AR (b5-ringlite) | 2 (pair) | 30-40 | AR <= 8.5 us at 32 rows; -0.6 ms | YES |
| 5 | draft head chain, rows-2B greedy tail, 2-stage head (b2-embhead) | 1 | 10-12 | head rows 8..32 exact top-1; tail 44.1 us | tail: yes if protocol changes |
| 6 | stretch to 150+: QSA-P2 fusion + key-split sdpa (b2-qsa), HC-read+AR fusion (b2-hcdense/ringlite), GDN-P4 | 1-2 | 100-160 | each its own gate | YES (all) |
| 7 | 64-row forms, ONLY for B=32 k=1 / B=16 k=2 (b2-moeblock, b2-experts): moe_front 2-tile 16-24, R1 tail 8-12, gr_read 16-24, gr_write 6-8, moe_block combine 6-10, greedy_tail/head 6; E3/E4 first | 1 | 60-80 | per-op vs 32-row x 1.25 | YES (front, gr_read) |

Parallel plan: chip a = WP0 then E-B then WP2; chip b = WP1 (running); chip c = WP3 + E2 (3 h), E3/E4 (2 h), then WP4; chip d = WP5 then WP7. **Critical path to the first B=4 MTP number: WP0 + WP2 = ~20-24 h wall** (naive GDN, 100 tok/s/u [E]); with serial GDN: max(WP1 30-40 h, 24 h) + 4 h integration = ~2 days (110). To 116-120: + WP4/WP5 in parallel = ~3 days. To stage B (150+): +10 days, serial per kernel family. B=32 k=1 (WP7): ~3 days on its own chip, delivers only 72-88 tok/s/u: lowest priority.

## 4. Appendix A: 32-row readiness audit, needed only at rows > 32 (B=32 k=1, B=16 k=2)
Contract: every fused program carries one 32-row tile (`ttnn/fused/program.py:28,60-66`, `hc_program.py:29,61-67`). Fallback delta = step cost at B=32 k=1 vs native 2-tile forms (base 24.07 ms, 71.7 tok/s/u [E]).
| op | 32-row assumption | 64-row form | fallback if absent (ms/step, tok/s/u change) | new kernel h | sync audit |
|---|---|---|---|---|---|
| moe_front | `moe_front/__init__.py:48,72-73,435,729-735,755-756`: x [1,1,32,2048], 32 router workers = tokens | 64 token workers or 2-tile loop | call twice +0.5 (-1.5); stock chain 91.7 -> ~100 us/layer +3.3 (-8.7) [M 91.7] | 16-24 | yes (multicast counts) |
| R1 tail | `experts_tail/__init__.py:62` assert tokens == TILE; `xt_reader.cpp:41,83-87` | 2-tile loop | twice +0.35 (-1.0); stock +0.6 (-1.7) | 8-12 | yes |
| moe_compute | generic; `moe_expert_rows_select.cpp:349-366` shape_refusal: tokens x top_k <= kMaxRoutedRows (512 rows at 64) | none if it admits | A 32.6 already in model; if refused: two 32-token calls (2 x ~129 vs 159 us/layer) +3.9 (-10) | E3 decides | no |
| moe_block combine | `moe_block/__init__.py:6,226-259,287,323` | 2 tiles | +0.2-0.4 (-1) | 6-10 | no |
| gr_read / qsa_gr_read | `gr_read/__init__.py:6-8`, one semaphore (stats tiles landed, :71,303); `qsa_gr_read:74-76` | 2x stats tiles | twice +2.4 (+0.6 write: -6.7 together); stock 85 vs 30 us x 80 +4.4 (-9.9) | 16-24 | yes |
| gr_write | `gr_write/__init__.py:7,32,61-62` (flag-in-payload, no semaphore) | 2 tiles | twice +0.6 | 6-8 | payload layout only |
| gdn_step | rows from projection shape, flexible [M]; 2nd row = WP1; ring phase `model.py:88-107` | WP1 | naive +186 us x 30 = +5.6 (-14) [M] | WP1 | yes |
| QSA (`qsa_block:214,1200`, `qsa_q4`) | ROWS_MAX 32 lanes: 32 live lanes per pair = one full tile | none; per-lane positions | no kernel; sdpa 224 us at 32 lanes, chain 411 [E] (already in model: +1.5 ms) | 0 | no |
| greedy_tail / embedding_head | `greedy_tail:139-146`; `embedding_head.py:45-47,70,103-125,198,203` | 2 tiles | twice +0.1 | 6 | no |
| dense_stock / hc_stock | `dense_stock.py:88,96`; `hc_stock.py:146-150,178`: M padded to 32 | M=64 (stock handles) | +0.29 ms [E] | 0 | no |
Total native 2-tile surcharge in the model: +1.0 ms/extra tile [E]; all-fallback ladder at B=32 k=1 (alpha 0.726): stock chains 54 -> fused x2 64 -> native 72 -> + WY GDN, custom AR, 2-stage head 79 -> all levers 88 [E]. **100 tok/s/u at B=32 x 2 needs step <= 17.3 ms (alpha 0.726; 17.9 at 0.794, 19.0 at 0.9) vs best modelled 19.6: not reachable.**

## 5. Experiments that kill/confirm (smallest first; all one chip or one pair)
- **E-B (WP0, ~2 h/chip):** B=4,8,16,32 per-slice replay-only with live-lane params + duplicate fill. Predicts 11.7/12.5/14.0/15.8 ms. Also logs route_idx: dead-lane rows bit-identical? (A = A(B+1)). Kills the B-lever model if B=4 > 12.7 ms.
- **E1 GDN 32-lane probe (running, chip 1):** fit t(L) and naive 298.8 us already in b2-gdn [M]; the open number is the serial kernel (167 us at 32, 96 us at L=4 [E]).
- **E2 QSA small-L probe (b2-qsa):** layer chain at L = 2, 4, 8, 16, 32 live lanes per pair. Predict flat 258-263 us for L <= 16, 411 us at 32. If it falls with L the B=4 floor drops by up to 0.9 ms (and key-split sdpa is not needed).
- **E3 stock 64-row MoE chain:** stock front chain, topk/softmax, `moe_compute` at T=64 (checks `kMaxRoutedRows`), E[A] 32.6. Needed only for WP7.
- **E4 64-row AR:** extend `b0/ccl_probe.py` rows {32, 64, 96, 128} (payload 128/256/384/512 KB) on a 1x2 pair first (15 min), then the 1x4 ring. Stock AR is flat 1..32 rows [M: 16.1 us pair, 15.38 ring]; 64 rows unmeasured, model uses +25 % [E]. Decision: <= 17 us model holds; > 20 us costs +0.4 ms/step.

## 6. DEEP SPECULATION (chain depth up to 7, trees, one-pass drafting, cheap draft head, n-gram lookup)
Workload note: every number of this section is on mixed real text (docs); acceptance is workload dependent, GSM8K is redone in section 7 (higher acceptance, same optimum k).
Measured on 288 users x 49 positions = 14,112 positions of the b5 real-text device chains (`mtp_acceptance.py --chain 7`, `mtp_deep_stats.py`; CPU, greedy, teacher-forced text, MTP layer in device number format, shared bfp8 LM head). E = expected tokens per round. "Loop" = conditioned on the decode-loop state (every token the chain was fed IS the main model's own pick; n shown); "TF" = teacher-forced only (lower bound). Step times: stage A = today's kernels + serial GDN rows + stock AR + full draft head; stage C = all levers of section 2 + WY GDN rows + pruned 16K draft head [all E, ~10+ days of kernels]. Model: `mtp_deep_model.py`.

**Conclusion (8 lines)**
1. **More drafts do not pay.** Conditional acceptance of the d-th chained draft (loop): 0.79, 0.44, 0.24, 0.19, 0.18 for d = 1..5 [M]; d = 6, 7 have n <= 4 positions (no data; bounded by the d=5 CI, joint < 0.006). E = 1.79 / 2.18 / 2.30 / 2.32 / 2.33 for k = 1..5, k = 7 <= 2.34 [M]. One extra draft costs ~2.0 ms at B=4 (+12.7 %): **optimum k = 2** (+7 % tok/s/u over k=1 at stage A, +12 % at stage C); k = 5 is 97 vs k = 2's 122 tok/s/u.
2. **One pass cannot draft k tokens with this layer.** Placeholder rows (stale h_t + repeated or zero embedding) hit 4.2 % / 7.3 % at row 2 and 2-5 % at rows 3-4 [M]: a unigram guess. The layer saw only (h_i, e_{i+1}) -> x_{i+2}; parallel drafting needs a head trained for it. Jacobi/lookahead cannot be measured on CPU (needs main-model rows on wrong prefixes); its initial guess quality is the chain above.
3. **Tree: real coverage, small gain, not worth it.** Top-m coverage (loop): level 1 top-1/2/4 = 0.79/0.91/0.96; level 2 = 0.44/0.60/0.72 [M]. But [2] adds +0.12 tokens, [4] +0.17, [2,2] reaches 2.48 (N=6), [2]+chain2 2.41 (N=4) vs chain2 2.18 (N=2). At equal cost the best tree (178 tok/s/u, stage C, B=4) loses to chain2 (187) and needs two new kernels (GDN path-fork, QSA ancestor mask: 90-130 h) [E].
4. **Cheap draft head works but is worth ~3 %.** Frequency-pruned vocab, held-out users: K=16K costs 1.4 points of first-draft acceptance (0.711 -> 0.698), 8K 2.5, 32K 0.5; joint hit-1&2 -0.4 points at 16K (-1.0 at 8K) [M]. Head 288 -> ~34 us, draft pass 0.86 -> 0.58 ms [E]: net +2.3 % at k=2 (0.8 % E loss deducted), +1 % at k=1. A bfp4 head loses 3.5 points (0.676): reject.
5. **n-gram lookup is free to draft but only pays on repetitive text:** 5.8 % match and 0.03 accepted tokens/round on the 64-token real-text passages [M]; 0.45-1.27 tokens/round on repo Python / C++ / markdown (n=2,3; L=2..5) against the true next token [E: upper bound, no main model on CPU]. Each verified row costs 0.84 ms of serial GDN (0.33 with WY).
6. **200 tok/s/u is not reached at B = 4, 8, 16, 32 with buildable levers.** Best 3-day config: B=4 chain2, 122 tok/s/u (125 with the pruned head) [E]. All levers + WY GDN + pruned head: B=4 187, B=8 167, B=16 128 [E]; reference B=1 214, B=2 202 (QSA TP2xDP2 leaves a pair idle, 2 B=1 rows only).
7. **What 200 needs at B=4:** step <= 10.9 ms at E = 2.18 (modelled 11.6 ms: -0.7 ms more) or E >= 2.32 at 11.6 ms, i.e. a2 >= 0.67 instead of 0.44 [C]. The biggest upside with no new kernel is a 2-step-trained MTP head; the checkpoint has none (31 `mtp.*` tensors, `mtp_num_hidden_layers` 1, no Medusa/EAGLE heads [M]).
8. Unbuilt kernels behind the 187: custom AR, HC+AR fusion, QSA-P2 + key-split sdpa, GDN-P4, moe_compute trim, WY GDN rows, pruned head (sections 2-3, ~10+ days); trees add the fork/mask kernels and are not recommended.

### 6.1 Chain acceptance, k = 1..7 (288 users)
| d | a_d TF (CI) | a_d loop (CI, n) | E chain k=d TF | E chain k=d loop (CI) |
|--:|---|---|--:|---|
| 1 | 0.721 (0.712-0.730) | 0.790 (0.779-0.801, n=6448) | 1.72 | 1.79 (1.78-1.80) |
| 2 | 0.389 (0.378-0.399) | 0.442 (0.420-0.462, n=2810) | 2.00 | 2.18 (2.15-2.21) |
| 3 | 0.198 (0.184-0.212) | 0.238 (0.205-0.269, n=794) | 2.06 | 2.30 (2.26-2.33) |
| 4 | 0.161 (0.132-0.188) | 0.191 (0.130-0.252, n=141) | 2.07 | 2.32 (2.28-2.37) |
| 5 | 0.119 (0.067-0.171) | 0.182 (0.045-0.333, n=22) | 2.07 | 2.33 (2.28-2.38) |
| 6 | 0.133 (0.000-0.308) | 0.250 (0.000-1.000, n=4) | - | <= 2.34 |
| 7 | 0.500 (0.000-1.000) | 0.000 (0.000-0.000, n=1) | 2.07 | 2.33 (2.28-2.38) |

Top-m coverage of the head's top-m (loop, path so far inside a width-4 tree; n in brackets) [M]:

| level | top-1 | top-2 | top-3 | top-4 | n |
|--:|--:|--:|--:|--:|--:|
| 1 | 0.79 | 0.91 | 0.95 | 0.96 | 6448 |
| 2 | 0.44 | 0.60 | 0.67 | 0.72 | 3120 |
| 3 | 0.23 | 0.34 | 0.40 | 0.45 | 1267 |
| 4 | 0.17 | 0.27 | 0.32 | 0.35 | 382 |
| 5 | 0.17 | 0.27 | 0.31 | 0.36 | 108 |

### 6.2 Cost of ONE extra draft (B=4, stage A, chain; model `mtp_deep_model.py`)
| part | us / step | tag |
|---|--:|---|
| draft pass: QSA-type MTP layer (QSA 259 flat + HC/route/shared/MoE A(B rows) ~130) | ~390 | [M-derived] (505.7 us at A=41 minus the unused experts) |
| input fuse (embedding row + fc_embedding/fc_hidden stream + norms) | 50 | [E] |
| draft head chain (mixer 52.7 + LM head bf8 287.9 + greedy tail 44.1) | 385 | [M] b2-embhead |
| 2 all-reduces of the MTP layer | 31 | [M] |
| **draft pass total** | **~0.86 ms** (DRAM floor 0.42 ms: 26.3 MB layer + 4.5 MB fc + 1.77 MB x A(8..12) + 135 MB head at 455 GB/s) | [M-derived] / [C] |
| verify side, serial GDN: one more row per layer (13.1 us x 1 item + 15 front) x 30 | +0.84 | [E] (WY: +0.33) |
| verify side, MoE: A(B=4, r) - A(B=4, r-1) = 1.4-3.5 experts x 3.97 x 40 | +0.2-0.55 | [M] |
| QSA lanes (rows <= 32, <= 16 lanes/pair), HC/matmul (M <= 32), AR | 0 | [M] flat |
| **one extra chain draft** | **~2.0 ms = +12.7 % of the 15.8 ms k=1 step** (WY GDN + pruned 16K head: ~1.2 ms) | [E] |



### 6.3 One-pass drafting with this layer (128 held-out users, rows 2-4 of one pass, stale R_i + placeholder embedding, own + main-R KV only)
| placeholder | row 2 | row 3 | row 4 | reference |
|---|--:|--:|--:|---|
| repeated e_{i+1} | 0.042 | 0.021 | 0.027 | chained pass (real inputs): 0.389 / 0.198 / 0.161 [M] |
| zero embedding | 0.073 | 0.055 | 0.040 | |

CI half-width <= 0.006. Needs training: the layer's inputs at rows >= 2 are out of distribution; acceptance is no better than guessing a frequent token. Jacobi/lookahead: the verify of all drafts is already ONE main pass (rows in the spare tile, T <= 32), so the sequential part is only the draft chain (6.2: ~0.86 ms/draft, DRAM floor 0.42); iterating the guesses needs the main model's outputs on corrupted prefixes, which exist only on device: **E-J** (one chip): log main row outputs for rows with MTP-chain guesses and measure P(row output == true greedy | an earlier row was wrong).

### 6.4 Trees (E tokens/round, 288 users; N = draft nodes per user; rows/user = 1 + N; tile: B=4 N <= 7, B=8 N <= 3, B=16 N <= 1)
| shape | N | depth | E TF (CI) | E loop (CI) | n (loop) |
|---|--:|--:|---|---|--:|
| chain1 | 1 | 1 | 1.72 (1.71-1.73) | 1.79 (1.78-1.80) | 6448 |
| chain2 | 2 | 2 | 2.00 (1.98-2.02) | 2.18 (2.15-2.21) | 3163 |
| chain3 | 3 | 3 | 2.06 (2.04-2.08) | 2.30 (2.26-2.33) | 1668 |
| chain4 | 4 | 4 | 2.07 (2.04-2.09) | 2.32 (2.28-2.37) | 979 |
| [2] | 2 | 1 | 1.85 (1.84-1.86) | 1.91 (1.90-1.91) | 6448 |
| [3] | 3 | 1 | 1.90 (1.89-1.91) | 1.95 (1.94-1.95) | 6448 |
| [4] | 4 | 1 | 1.92 (1.92-1.93) | 1.96 (1.96-1.97) | 6448 |
| [2]+c2 | 4 | 3 | 2.19 (2.17-2.20) | 2.41 (2.38-2.45) | 1668 |
| [3]+c2 | 5 | 3 | 2.23 (2.22-2.25) | 2.45 (2.41-2.49) | 1668 |
| [2]+c4 | 6 | 5 | 2.20 (2.18-2.22) | 2.45 (2.40-2.49) | 625 |
| [3]+c4 | 7 | 5 | 2.24 (2.23-2.26) | 2.49 (2.44-2.53) | 625 |
| [4]+c3 | 7 | 4 | 2.27 (2.25-2.28) | 2.50 (2.45-2.54) | 979 |
| [2,2] | 6 | 2 | 2.29 (2.28-2.31) | 2.48 (2.46-2.50) | 3163 |
| [3,2] | 9 | 2 | 2.36 (2.35-2.38) | 2.53 (2.51-2.55) | 3163 |
| [2,2,2] | 14 | 3 | 2.42 (2.40-2.44) | 2.70 (2.66-2.75) | 1668 |
| [4,2,1,1] | 28 | 4 | 2.51 (2.48-2.53) | 2.74 (2.70-2.79) | 979 |

`[m]+cK` = m first-level candidates, then a K-chain from the rank-1 branch only; `[a,b,..]` = every node expanded to its top-a / top-b children. A path is accepted when each level's true token lies in that level's top-m of the head run on the correct ancestors (the teacher-forced pass IS that run). Siblings share the verify rows; [4,2,1,1] (N=28) and [2,2,2] (N=14) exceed one tile at B >= 4 and are shown for E only.
### 6.5 What a TREE needs (and does not)
- Draft cost is depth x pass, not N x pass: pass l runs one row per expanding node of level l-1 (B x n rows, <= 32). [C]
- **GDN cannot do tree attention.** The delta-rule state is sequential: every root-to-leaf path needs its own state chain. Cheapest form [E]: one (lane, head) item per leaf path (lanes B x P), each reading the user's committed S (fork = P x 64 KB DRAM reads per (user, head), 18 us/layer at B=4, P=4), serial rows = tree depth, root row recomputed per path, one state slot written per node (hidden under the chain), conv taps of a path-lane read through an ancestor-row table. Items per core stay 1 while B x P <= 13 (B=4: P <= 3; B=8: P = 1): the fork is nearly free at B=4 with <= 3 leaves and costs +16 us/layer (second item) beyond. A spine-only trick is impossible: GDN is 30 of 40 layers.
- **QSA tree mask:** each node is a lane; its sparse_sdpa index list = the selected context blocks + its ancestors' scratch KV slots (static per-shape ancestor table in L1, appended in `selection_row`); per-lane KV/index-ring append slots must differ for siblings (same position, different token), plus a commit copy of the accepted path into the real slots (pool write at 4-token boundaries). Lanes <= 16 per pair at T <= 32: sparse_sdpa stays flat. [E, 40-60 h; the indexer ring/pool commit is the risk]
- Accept/rollback: tree walk over node ids (device, <= 60 us), accepted-node GDN slot select (same indirection as WP1 double slot), KV commit copy. [E]
- Minimum NEW kernels for a tree: GDN path-lane/fork kernel (extends WP1: per-lane read/write slot + ancestor tap tables, 50-70 h), QSA tree selection + scratch/commit (40-60 h). Chain k needs only WP1 + QSA lanes=(user,row). Lookup needs neither beyond the chain verify.


### 6.6 Cheap draft head (128 held-out users; ranking from the other 160 users' tokens, then BPE id order; verify keeps the full head)
| draft head | a1 (TF) | joint hit1&2 | joint hit1-3 | head bytes/chip | draft head chain |
|---|--:|--:|--:|--:|--:|
| full bfp8 (62,080 cols/chip) | 0.711 | 0.273 | 0.053 | 135 MB = 297 us | 385 us [M] |
| top-32K frequent | 0.706 | 0.272 | 0.054 | 17.8 MB = 39 us [C] | 131 us [E] |
| top-16K frequent | 0.698 | 0.269 | 0.053 | 8.9 MB = 20 us [C] | 112 us [E] |
| top-8K frequent | 0.686 | 0.262 | 0.051 | 4.5 MB = 10 us [C] | 102 us [E] |
| bfp4 full vocab | 0.676 (0.663-0.689) | - | - | 71 MB = 156 us [C] | ~250 us [E] |

Held-out token coverage of the 8K / 16K / 32K sets: 90.3 / 94.1 / 97.3 % (ranking from a 10k-token sample, so a production list from a large corpus is better) [M]. Misses are rare tokens; acceptance loss is almost all at the first draft.

### 6.7 Host n-gram / prompt lookup (draft cost 0; verified by extra rows only)
| text | tokens | n | match rate | accepted tokens/round L=2 / 3 / 4 / 5 | target |
|---|--:|--:|--:|---|---|
| real text, 288 x 64-token passages | 14,112 pos | 2 | 0.058 | 0.033 / 0.036 / 0.037 / 0.037 | main top-1 [M] |
| python (repo files) | 37304 | 2 | 0.74 | 0.71 / 0.93 / 1.10 / 1.23 | true next token [E, upper bound] |
| python (repo files) | 37304 | 3 | 0.59 | 0.68 / 0.92 / 1.11 / 1.27 | true next token [E, upper bound] |
| cpp_kernel (repo files) | 7123 | 2 | 0.57 | 0.45 / 0.55 / 0.62 / 0.67 | true next token [E, upper bound] |
| cpp_kernel (repo files) | 7123 | 3 | 0.39 | 0.35 / 0.44 / 0.50 / 0.54 | true next token [E, upper bound] |
| markdown (repo files) | 13868 | 2 | 0.54 | 0.55 / 0.73 / 0.89 / 1.02 | true next token [E, upper bound] |
| markdown (repo files) | 13868 | 3 | 0.39 | 0.51 / 0.70 / 0.86 / 1.00 | true next token [E, upper bound] |

The real-text passages are 64 tokens (no long context), so repeats are rare; the repo samples are concatenated similar files (licence headers, boilerplate) and overstate typical code. Lookup rows share the chain's verify rows (take the longer accepted prefix).

### 6.8 Shapes at B = 4 / 8 / 16 (one 32-row tile, E = loop-faithful; every column [E] except E [M])
tok/s/u = E / step. "A" = serial GDN rows, stock AR, full draft head; "A+pr" = + pruned 16K draft head; "C" = all levers + WY GDN + pruned head; A+pr and C deduct the 0.8 % E loss of the pruned head [M]. Plain B: 13.44 / 14.23 / 15.74 ms (74 / 70 / 64 tok/s/u).

| B | shape | N | rows | E loop (TF) | step A ms | tok/s/u A | A+pr | step C ms | tok/s/u C | step for 200 |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 4 | chain1 | 1 | 8 | 1.79 (1.72) | 15.78 | 113 | 114 | 10.66 | 167 | 8.95 |
| 4 | chain2 | 2 | 12 | 2.18 (2.00) | 17.92 | 122 | 125 | 11.60 | 187 | 10.91 |
| 4 | chain3 | 3 | 16 | 2.30 (2.06) | 19.97 | 115 | 119 | 12.46 | 183 | 11.48 |
| 4 | chain5 | 5 | 24 | 2.33 (2.07) | 23.92 | 97 | 102 | 14.19 | 163 | 11.65 |
| 4 | [2] | 2 | 12 | 1.91 (1.85) | 16.59 | 115 | 116 | 11.47 | 165 | 9.53 |
| 4 | [3] | 3 | 16 | 1.95 (1.90) | 17.08 | 114 | 115 | 11.98 | 161 | 9.73 |
| 4 | [2]+c2 | 4 | 20 | 2.41 (2.19) | 20.86 | 116 | 119 | 13.44 | 178 | 12.06 |
| 4 | [3]+c2 | 5 | 24 | 2.45 (2.23) | 21.21 | 116 | 119 | 13.89 | 175 | 12.26 |
| 4 | [4]+c3 | 7 | 32 | 2.50 (2.27) | 25.51 | 98 | 101 | 15.98 | 155 | 12.48 |
| 4 | [2,2] | 6 | 28 | 2.48 (2.29) | 21.07 | 118 | 120 | 14.45 | 170 | 12.40 |
| 8 | chain1 | 1 | 16 | 1.79 (1.72) | 16.78 | 107 | 108 | 11.68 | 152 | 8.95 |
| 8 | chain2 | 2 | 24 | 2.18 (2.00) | 19.04 | 115 | 117 | 12.93 | 167 | 10.91 |
| 8 | chain3 | 3 | 32 | 2.30 (2.06) | 21.18 | 108 | 112 | 14.06 | 162 | 11.48 |
| 8 | [2] | 2 | 24 | 1.91 (1.85) | 18.64 | 102 | 103 | 13.43 | 141 | 9.53 |
| 8 | [3] | 3 | 32 | 1.95 (1.90) | 19.25 | 101 | 102 | 14.24 | 136 | 9.73 |
| 16 | chain1 | 1 | 32 | 1.79 (1.72) | 18.88 | 95 | 95 | 13.87 | 128 | 8.95 |

Reference B=1 / B=2 (not a supported config, same code with B as a parameter): chain2 stage C 214 / 202 tok/s/u, [2,2] 219 / 201, chain1 188 / 179 [E]; stage A 133 / 128 for chain2. Hours and gates for the unbuilt pieces are in section 3; the trees add: GDN path-fork kernel 50-70 h + QSA ancestor-mask / scratch-commit 40-60 h [E].

## 7. GSM8K workload (acceptance depends on the workload: the k decision redone)
Same MTP chain (`mtp_acceptance.py --chain 7 --prune 16384`, `mtp_deep_stats.py` stats via `mtp_gsm8k_stats.py`, `mtp_deep_model.py gsm8k`), new input: the 40-layer DEVICE backbone chain (4 slice models of one chip, host-sum oracle, base config `QWEN4_GDN_RING_DRAM=1`, segments 0:17 / 17:28 / 28:40 chained through the residual; `tests/perf/mtp/run_acc_device_min.py` = `run_acc_device.py` with minimal taps: R after layer 39 + final hidden, ~100 MB per segment instead of 7 GB; 3.5-7 min per 32-user batch) on **96 GSM8K test questions** (openai/gsm8k main, local HF cache, public data, no network; `gsm8k_batches.py`). Text = lm-eval `gsm8k` 0-shot prompt `Question: {q}\nAnswer:` + " " + the REFERENCE solution, 192 positions per user (no BOS), 3 batches x 32 users; kept the first 96 examples whose prompt is <= 90 tokens and whose text is >= 193 tokens (longer multi-step problems: selection bias toward harder items). Median prompt 74 tokens, so the **answer region** (origin slot i >= prompt_len-1: what decode generates) is 10,913 origin positions; the question region (the prompt, which decode only prefills) 6,079. "as-is" keeps the `<<48/2=24>>` calculator annotations; "clean" strips them (copy-like tokens would inflate acceptance: they do not, see 7.1). Definitions, CIs (bootstrap over users, 2000 resamples) and the TF / loop split as in section 6; headline = answer region; docs = section 6 (288 users, all positions >= 8).

**Conclusion (8 lines)**
1. **GSM8K acceptance is much higher, as the user expected, and all of the gain is in the solution text.** Answer region, first draft a1 = 0.905 TF / 0.934 loop (docs 0.721 / 0.790); second draft a2 = 0.579 / 0.611 as-is, 0.620 / 0.657 clean (docs 0.389 / 0.442); a3 0.38-0.41 (docs 0.20 / 0.24) [M]. The GSM8K QUESTION text behaves like the docs (a1 0.739 / 0.772, a2 0.418 / 0.451). Calculator annotations are not the cause (clean is higher at depth 2).
2. **Deep chain now has data to d = 7** (n = 101-106 at d = 6, 21-30 at d = 7; conditional acceptance flattens at 0.2-0.3 from d = 4). E[tokens/round] loop, k = 1 / 2 / 3 / 5 / 7: 1.93 / 2.52 / 2.75 / 2.84 / 2.85 (clean 1.93 / 2.56 / 2.84 / 2.95 / 2.96) vs docs 1.79 / 2.18 / 2.30 / 2.33 / 2.33; saturates at k = 5.
3. **The optimum k does not move for anything buildable in ~3 days: k = 2.** Stage A B=4: k = 1 / 2 / 3 / 5 / 7 = 123 / 141 / 138 / 119 / 103 tok/s/u (clean 122 / 143 / 142 / 123 / 107): k = 2 and 3 tie within 3 %; with the all-lever steps but serial GDN rows k = 2 wins (189-192 vs 181-187). Only at stage C (WY GDN rows + pruned head, ~10+ days) k = 3 edges k = 2 by 1.4-3 % (214 / 219 vs 211 / 212), inside the model error. k >= 5 loses 14-16 % at stage A (6-8 % at stage C). Docs: k = 2 everywhere.
4. **200 tok/s/u IS reached on GSM8K at B = 4 with every lever** (stage C: k = 2 211-212, k = 3 214-219, k = 5 194-200; the teacher-forced lower bound of E gives 209-213 at k = 2); B = 8 189-194 (just short), B = 16 135 [E]. Today's kernels + serial GDN rows (stage A) give 141-143 at B = 4, 132-135 at B = 8, 102 at B = 16: no 200 without the ~10 days of kernels of section 3. Docs-workload stage C was 187 / 167 / 128.
5. **The a2 threshold moves from 0.67 to ~0.5**: 200 at stage C B=4 chain2 (step 11.60 ms) needs E_loop x pruned-head factor >= 2.32; at GSM8K's a1 = 0.93 that is a2 >= 0.49 (as-is) / 0.52 (clean), measured 0.611 / 0.657 (TF 0.579 / 0.620 against a TF-a1 threshold of 0.54 / 0.57) [M]. The old 0.67 assumed docs' a1 = 0.79.
6. **The pruned 16K draft head stops paying on GSM8K**: it costs 3.0 % (as-is) / 3.9 % (clean) of E at k = 2 (docs 0.8 %, ranking built from docs tokens): stage A + pruned head = 141 vs 141 tok/s/u at B=4 k=2 (docs +2.3 %), stage C keeps its ~0.4 ms of step time but the E factor 0.970 instead of 0.992 costs 2.2 % (the 211 above already includes it).
7. **Caveat (teacher forcing on reference solutions is not the model's own greedy CoT).** The main model agrees with the reference next token at 82.5 % (as-is) / 80.6 % (clean) of the answer positions (docs 46 %): where it disagrees the real decode would continue differently, so TF is a LOWER bound for the style the reference has and an UPPER bound for any style the model does not share (a verbose reasoning model writes longer, more varied prose than GSM8K's terse solutions). Loop and TF agree within 0.03-0.05 on a1 and a2 because 82 % of the positions satisfy the loop condition (selection bias small). Selection also favours longer problems. The loop-faithful run (7.6, done) settles it: the model's own generations are as predictable or more (a2 0.65-0.67), so the teacher-forced numbers were a fair-to-low estimate.
8. Not measured: the GSM8K MoE routing of the verify rows (A_busiest in the step model is the docs routing; minimal taps carry no routing). Sensitivity: +-1 busiest-chip expert per MoE layer = 40 x 3.97 us = 0.16 ms of the 11.6 ms stage C step (+-1.4 %); the ring dumps of 7.6 do not carry routing either.

### 7.1 Acceptance per workload (docs 288 users vs GSM8K answer region, 96 users; a_d = conditional acceptance of the d-th chained draft)
| d | docs a_d TF (CI) | docs a_d loop (CI, n) | gsm8k a_d TF (CI) | gsm8k a_d loop (CI, n) | gsm8kclean a_d TF (CI) | gsm8kclean a_d loop (CI, n) |
|--:|---|---|---|---|---|---|
| 1 | 0.721 (0.712-0.730) | 0.790 (0.779-0.801, n=6448) | 0.905 (0.897-0.912) | 0.934 (0.928-0.940, n=9002) | 0.905 (0.897-0.913) | 0.931 (0.923-0.937, n=8794) |
| 2 | 0.389 (0.378-0.399) | 0.442 (0.420-0.462, n=2810) | 0.579 (0.563-0.592) | 0.611 (0.595-0.626, n=7393) | 0.620 (0.605-0.633) | 0.657 (0.639-0.674, n=7062) |
| 3 | 0.198 (0.184-0.212) | 0.238 (0.205-0.269, n=794) | 0.376 (0.361-0.391) | 0.377 (0.360-0.393, n=4081) | 0.405 (0.390-0.421) | 0.411 (0.392-0.429, n=4170) |
| 4 | 0.161 (0.132-0.188) | 0.191 (0.130-0.252, n=141) | 0.308 (0.283-0.332) | 0.293 (0.264-0.322, n=1389) | 0.315 (0.294-0.336) | 0.297 (0.270-0.324, n=1553) |
| 5 | 0.119 (0.067-0.171) | 0.182 (0.045-0.333, n=22) | 0.292 (0.252-0.327) | 0.278 (0.229-0.322, n=378) | 0.277 (0.243-0.311) | 0.263 (0.217-0.310, n=430) |
| 6 | 0.133 (0.000-0.308) | 0.250 (0.000-1.000, n=4) | 0.290 (0.217-0.360) | 0.228 (0.146-0.319, n=101) | 0.281 (0.223-0.344) | 0.283 (0.200-0.367, n=106) |
| 7 | 0.500 (0.000-1.000) | 0.000 (0.000-0.000, n=1) | 0.232 (0.133-0.333) | 0.190 (0.053-0.333, n=21) | 0.246 (0.141-0.345) | 0.233 (0.053-0.393, n=30) |

Question region of GSM8K (prompt text, both variants identical): a1 0.739 TF / 0.772 loop, a2 0.418 / 0.451, a3 0.251 / 0.264. Main top-1 == the reference next token: answer 0.825 (CI 0.812-0.837) as-is, 0.806 (0.793-0.818) clean; question 0.648; docs 0.46.

### 7.2 E[tokens/round] = 1 + sum of the joint chain acceptances, k = 1..7 (loop = conditional on the decode-loop state; CI over users)
| k | docs E TF | docs E loop (CI) | gsm8k E TF | gsm8k E loop (CI) | gsm8kclean E TF | gsm8kclean E loop (CI) |
|--:|---|---|---|---|---|---|
| 1 | 1.72 | 1.79 (1.78-1.80) | 1.90 | 1.93 (1.93-1.94) | 1.91 | 1.93 (1.92-1.94) |
| 2 | 2.00 | 2.18 (2.15-2.21) | 2.43 | 2.52 (2.50-2.54) | 2.47 | 2.56 (2.54-2.58) |
| 3 | 2.06 | 2.30 (2.26-2.33) | 2.63 | 2.75 (2.72-2.78) | 2.69 | 2.84 (2.80-2.87) |
| 4 | 2.07 | 2.32 (2.28-2.37) | 2.69 | 2.82 (2.78-2.86) | 2.77 | 2.93 (2.88-2.97) |
| 5 | 2.07 | 2.33 (2.28-2.38) | 2.70 | 2.84 (2.80-2.88) | 2.79 | 2.95 (2.90-3.00) |
| 6 | 2.07 | 2.33 (2.28-2.38) | 2.71 | 2.85 (2.81-2.89) | 2.79 | 2.96 (2.91-3.01) |
| 7 | 2.07 | 2.33 (2.28-2.38) | 2.71 | 2.85 (2.81-2.89) | 2.79 | 2.96 (2.91-3.01) |

Trees on GSM8K (answer, loop; N draft nodes): [2]+chain2 2.80 / 2.89 (as-is / clean; docs 2.41), [2,2] 2.77 / 2.79 (docs 2.48), [4]+c3 2.88 / 2.99 (docs 2.50) vs chain2 2.52 / 2.56 and chain3 2.75 / 2.84: trees still do not beat the chain at equal verify rows (chain3 has 3 nodes against N = 4, 6, 7), so section 6.4 stands.

### 7.3 tok/s/u at B = 4 / 8 / 16 per workload (docs / GSM8K as-is / GSM8K clean; model `mtp_deep_model.py <workload>`, GSM8K = answer region, E = loop; one 32-row tile: B=4 k <= 7, B=8 k <= 3, B=16 k = 1)
Stage A = today's kernels + serial GDN rows + stock AR + full draft head; "all levers" = section 2 levers, serial GDN rows, full head; stage C = + WY GDN rows + pruned 16K head, E x the measured pruned-head factor (docs 0.992, GSM8K 0.970 / 0.961). Plain B = 13.44 / 14.23 / 15.74 ms (74 / 70 / 64 tok/s/u). All [E] except E [M]. Files: `b6/mtp_deep_model_gsm8k.{txt,json}`, `..._gsm8kclean.*`.

| B | k | rows | step A / C ms | E loop (docs / GSM8K / clean) | stage A tok/s/u | all levers, serial GDN, full head | stage C (+WY GDN +16K head) | stage C, E teacher-forced |
|--:|--:|--:|--:|---|---|---|---|---|
| 4 | 1 | 8 | 15.78 / 10.66 | 1.79 / 1.93 / 1.93 | 113 / 123 / 122 | 156 / 169 / 169 | 167 / 176 / 174 | 161 / 179 / 179 |
| 4 | 2 | 12 | 17.92 / 11.60 | 2.18 / 2.52 / 2.56 | 122 / 141 / 143 | 163 / 189 / 192 | 187 / 211 / 212 | 173 / 209 / 213 |
| 4 | 3 | 16 | 19.97 / 12.46 | 2.30 / 2.75 / 2.84 | 115 / 138 / 142 | 151 / 181 / 187 | 183 / 214 / 219 | 165 / 211 / 216 |
| 4 | 5 | 24 | 23.92 / 14.19 | 2.33 / 2.84 / 2.95 | 97 / 119 / 123 | 124 / 151 / 157 | 163 / 194 / 200 | 146 / 191 / 196 |
| 4 | 7 | 32 | 27.73 / 15.79 | 2.33 / 2.85 / 2.96 | 84 / 103 / 107 | 104 / 127 / 132 | 146 / 175 / 180 | 131 / 172 / 177 |
| 8 | 1 | 16 | 16.78 / 11.68 | 1.79 / 1.93 / 1.93 | 107 / 115 / 115 | 144 / 155 / 155 | 152 / 161 / 159 | 147 / 163 / 163 |
| 8 | 2 | 24 | 19.04 / 12.93 | 2.18 / 2.52 / 2.56 | 115 / 132 / 135 | 149 / 172 / 174 | 167 / 189 / 190 | 155 / 188 / 191 |
| 8 | 3 | 32 | 21.18 / 14.06 | 2.30 / 2.75 / 2.84 | 108 / 130 / 134 | 137 / 164 / 169 | 162 / 190 / 194 | 146 / 187 / 192 |
| 16 | 1 | 32 | 18.88 / 13.87 | 1.79 / 1.93 / 1.93 | 95 / 102 / 102 | 120 / 129 / 129 | 128 / 135 / 134 | 124 / 137 / 137 |
200 at B=4 needs step <= E / 0.2 ms: k = 2 12.6 / 12.8 ms (GSM8K / clean) against 11.60 (stage C) and 17.92 (stage A).

### 7.4 What changes in the plan
Nothing in the build order: ship k = 1, then k = 2 (WP2 k=1 path is the base), because the stage-A optimum is k = 2 on both workloads and k = 3 needs the unbuilt N-row GDN kernel to win. What changes is the target: on GSM8K-like workloads (templated arithmetic reasoning, high-acceptance text) the all-lever B = 4 plan clears 200 with 5-10 % margin; on mixed real text it stays at 187. The two workloads bracket the deployed number (real traffic mixes both), so quote 140 (today's kernels, B=4 k=2) to 190-210 (all levers) depending on workload; the loop-faithful run (7.6) gives 139-142 / 186-191 / 207-211 (stage A / all levers serial / stage C) at B=4 k=2.

### 7.5 Loop-faithful variant (the model's own greedy CoT on the real 1x4 ring): the script and its cost (result in 7.6)
What it measures: acceptance on the sequences the model really generates (greedy device top-1 fed back, 256+ tokens per question). There the main top-1 IS the next token, so loop-conditional == teacher-forced and n does not shrink with depth (d = 6, 7 get thousands of positions).
- **Script ready, pair-smoked**: `tests/perf/mtp/run_loop_chain.py` (copy in the detached worktree `/home/ttuser/ssinghal/wt/qwen4_b6loop` at base 0d6604d67c6, which has RingHooks, `--tap-mc dram`, `l1_small_size=4096`): builds the ring model as `ringlite/run_ringlite.py mesh` does, `Qwen4Model.generate` (prompts fed token by token, lanes share the position, different prompt lengths are fine, then free-running greedy) in traced mode, taps R after layer 39 (persistent DRAM copy inside the step, the same trick as the hidden tap) and the final hidden, reads device 0 only (all four compared on the first 8 steps), cuts every batch to S = 345 positions (<= 90 prompt + >= 255 generated), writes `gsm_loop<i>_28_40.pt` (tokens, R, hidden, plen) in the layout of the teacher-forced dumps, so `mtp_acceptance.py --acc-pat` and `mtp_gsm8k_stats.py loop` run unchanged (the stats cut every answer at the lm-eval stop sequence `Question:` / EOS). Smoke on the pair (0, 1), 2 layers, 120 steps: PASS, taps identical on both devices, traced step 2.9 ms.
- **Tap cost**: host read of R (0.5 MB) + hidden (0.13 MB) from device 0 after each traced step = 0.33 ms median [M, smoke]; on the 17.2 ms ring step +1.9 %. The two in-trace copies (DRAM to DRAM, 0.6 MB) are ~10-20 us [E]; `--probe` prints the replay-only us with the tap inside the trace for comparison with the 16.16 ms V1 of ring-lite. Eager mode (`--no-trace`) costs a host sync per step and is not needed. No persistent L1 tensors are created (both buffers are DRAM, allocated in the first eager call).
- **Window**: chips 0-3 (V1 config: GDN aux in L1 + DRAM taps; fallback `QWEN4_GDN_RING_DRAM=1`), `b6/gsm8k/run_loop_window.sh` does acquire, run, release and then the CPU chain. Chip time ~10 min for 96 users (28 s model build per batch + 36 eager first-call steps at ~0.28 s + 310 traced steps at ~18 ms = ~1 min per batch); budget 45 min incl. a lone 4-layer smoke and one retry. It shares the window with the prefill collectives run (both need the ring up; not simultaneously). I take the chips only after the coordinator's message.
- **Then (CPU, no chips)**: `--chain 7` on S = 345 = ~7 min per 32-user batch with 12 threads (about 20 min for 96 users), stats ~1 min, `mtp_deep_model.py loop`. The same script takes a chat-template prompt file as a second pass if the window allows.


### 7.6 Loop-faithful vs teacher-forced: the model's own greedy generations on the real 1x4 ring (RESULT)
Run: chips 0-3 for about 4 min (released 22:29:47 UTC), base 012a237b76c from the detached worktree `wt/qwen4_b6loop`, ring V1 config (GDN aux in L1, DRAM taps), `run_loop_chain.py`, 3 batches x 32 GSM8K questions (the same 96 prompts), prompt fed token by token then free-running greedy device top-1 to S = 345 positions (38-44 s per batch incl. the 28 s build). A lone 4-chip smoke (layers 0,3, 100 steps) came first: PASS. Per step: traced wall 18.5-18.6 ms median with both taps, host read of the taps 0.26-0.33 ms, replay-only 17.69-17.73 ms with the R copy inside the trace (ring-lite's 16.16 ms V1 was an older base: the copy cost itself is not isolated); R and hidden identical on all 4 devices in all batches. Fidelity of the CPU chain on these dumps: mixer(R) vs device hidden PCC >= 0.99999; the host fp32 head's top-1 equals the token the device generated at 99.6 % of positions (CI 0.995-0.997), so the CPU main model reproduces the ring decode and loop-conditional = teacher-forced here (n does not shrink with depth). CPU chain `--chain 7 --prune 16384` on S = 345: 11 min per batch at 5 threads, 3 in parallel.
What the model writes: a GSM8K-style worked solution ("Step-by-step ...: 3 * 60 = 180 ... The answer is 366.") and then, instead of stopping, a new question in a format of its own choice (`Question:`, `[Question]`, `Q:`). Two cuts: **own generation** = all origins until the lm-eval stop string `Question:` / EOS (median 219 tokens of 271, 19,300 origins); **own first solution** = until the newline after "answer is" / "####" (median 141 tokens, 14,427 origins; the closest thing to a GSM8K eval decode). Question region (prompt): a1 0.740 TF, a2 0.411, same as 7.1 (ring vs one-chip numerics).

| d | reference text, TF (as-is) | own generation, 256 tokens (a_d, CI, n) | own first solution only (a_d, CI, n) |
|--:|---|---|---|
| 1 | 0.905 (0.897-0.912) | 0.902 (0.894-0.911, n=19215) | 0.925 (0.917-0.932, n=14374) |
| 2 | 0.579 (0.563-0.592) | 0.646 (0.634-0.657, n=17307) | 0.671 (0.658-0.684, n=13277) |
| 3 | 0.376 (0.361-0.391) | 0.417 (0.404-0.431, n=11164) | 0.428 (0.414-0.444, n=8895) |
| 4 | 0.308 (0.283-0.332) | 0.323 (0.307-0.337, n=4656) | 0.322 (0.306-0.338, n=3808) |
| 5 | 0.292 (0.252-0.327) | 0.283 (0.255-0.308, n=1501) | 0.294 (0.262-0.321, n=1226) |
| 6 | 0.290 (0.217-0.360) | 0.294 (0.245-0.341, n=425) | 0.308 (0.255-0.356, n=360) |
| 7 | 0.232 (0.133-0.333) | 0.272 (0.186-0.360, n=125) | 0.270 (0.184-0.357, n=111) |

| k | reference TF: E tf / loop | own 256 tokens: E (CI) | own first solution: E (CI) |
|--:|---|---|---|
| 1 | 1.90 / 1.93 | 1.90 (1.89-1.91) | 1.92 (1.92-1.93) |
| 2 | 2.43 / 2.52 | 2.49 (2.47-2.51) | 2.55 (2.53-2.57) |
| 3 | 2.63 / 2.75 | 2.73 (2.70-2.76) | 2.81 (2.78-2.85) |
| 4 | 2.69 / 2.82 | 2.81 (2.77-2.85) | 2.90 (2.86-2.94) |
| 5 | 2.70 / 2.84 | 2.83 (2.80-2.87) | 2.93 (2.88-2.97) |
| 6 | 2.71 / 2.85 | 2.84 (2.80-2.88) | 2.93 (2.89-2.98) |
| 7 | 2.71 / 2.85 | 2.84 (2.80-2.88) | 2.94 (2.89-2.98) |

tok/s/u at B = 4 / 8 / 16 (docs / TF reference / own 256 tokens / own first solution; E = loop = TF here; pruned-head E factor 0.965 / 0.962; same model, same [E] caveats as 7.3):

| B | k | rows | E loop (docs / TF as-is / own 256 tok / own 1st solution) | stage A tok/s/u | all levers, serial GDN, full head | stage C (+WY GDN +16K head) |
|--:|--:|--:|---|---|---|---|
| 4 | 1 | 8 | 1.79 / 1.93 / 1.90 / 1.92 | 113 / 123 / 121 / 122 | 156 / 169 / 166 / 168 | 167 / 176 / 172 / 174 |
| 4 | 2 | 12 | 2.18 / 2.52 / 2.49 / 2.55 | 122 / 141 / 139 / 142 | 163 / 189 / 186 / 191 | 187 / 211 / 207 / 211 |
| 4 | 3 | 16 | 2.30 / 2.75 / 2.73 / 2.81 | 115 / 138 / 137 / 141 | 151 / 181 / 180 / 185 | 183 / 214 / 211 / 217 |
| 4 | 5 | 24 | 2.33 / 2.84 / 2.83 / 2.93 | 97 / 119 / 118 / 122 | 124 / 151 / 150 / 155 | 163 / 194 / 193 / 198 |
| 4 | 7 | 32 | 2.33 / 2.85 / 2.84 / 2.94 | 84 / 103 / 102 / 106 | 104 / 127 / 127 / 131 | 146 / 175 / 174 / 179 |
| 8 | 1 | 16 | 1.79 / 1.93 / 1.90 / 1.92 | 107 / 115 / 113 / 115 | 144 / 155 / 153 / 154 | 152 / 161 / 157 / 159 |
| 8 | 2 | 24 | 2.18 / 2.52 / 2.49 / 2.55 | 115 / 132 / 131 / 134 | 149 / 172 / 169 / 173 | 167 / 189 / 185 / 189 |
| 8 | 3 | 32 | 2.30 / 2.75 / 2.73 / 2.81 | 108 / 130 / 129 / 133 | 137 / 164 / 163 / 168 | 162 / 190 / 187 / 193 |
| 16 | 1 | 32 | 1.79 / 1.93 / 1.90 / 1.92 | 95 / 102 / 101 / 102 | 120 / 129 / 127 / 129 | 128 / 135 / 132 / 134 |

**Verdict.** (1) Teacher-forcing on the reference solutions was a fair, slightly LOW estimate: the model's own generations are at least as predictable (a1 0.902-0.925 vs 0.905, a2 0.646-0.671 vs 0.579-0.620, a3 0.42-0.43 vs 0.38-0.41, E k=2 2.49-2.55 vs 2.43-2.47 TF); a model decoding its own greedy text is self-consistent, which is exactly what a 1-layer MTP head predicts best. The loop-conditional reference numbers of 7.1-7.3 (E k=2 2.52-2.56) over-state the own-generation value by 1-3 % (256 tokens, 2.49) and match it on the first solution (2.55). (2) a_d flattens at 0.27-0.32 from d = 4 and is now measured to d = 7 (n = 111-125 at d = 7): E saturates at k = 5 (2.83 / 2.93), k = 7 adds 0.01. (3) The optimum k does not move: B=4 stage A k = 2 139-142 vs k = 3 137-141 (tie), all levers with serial GDN rows k = 2 186-191 vs 180-185, stage C k = 3 211-217 vs k = 2 207-211 (+2-3 %, inside the model error); k >= 5 loses 14-15 % at stage A. (4) **200 tok/s/u at B=4 is reached only at stage C (every lever + WY GDN rows + pruned head): k = 2 207-211, k = 3 211-217** [E]; B=8 185-193, B=16 132-134; today's kernels 139-142 / 131-134 / 101-102 (B = 4 / 8 / 16). (5) Second-draft threshold for 200 at B=4 stage C (E x 0.962 >= 2.32 at a1 = 0.925): a2 >= 0.53, measured 0.671 (0.658-0.684); the docs-based 0.67 assumed a1 = 0.79. (6) Not covered: chat-template prompts (the plain lm-eval prompt only), GSM8K answer accuracy of the generations, and the routing of the verify rows (the step model still uses the docs routing). Trees: [2]+c2 2.79 / 2.86 (own 256 / first solution), [4]+c3 2.89 / 2.97 vs chain3 2.73 / 2.81: unchanged conclusion of 6.4.
Files: `b6/mtp_deep_loop.{txt,json}` (own 256 tokens), `b6/mtp_deep_loopsol.{txt,json}` (first solution), `b6/mtp_deep_model_loop*.txt|json`, dumps `b6/gsm8k/dev/gsm_loop{0,1,2}_28_40.pt` (R, hidden, tokens), `b6/gsm8k/dev/log_loop_ring.log`.

**Quality check of the device model on the same dumps** (CPU, `tests/perf/mtp/gsm8k_score.py` -> `b6/gsm8k_score.json`). Setting: 0-shot `Question: {q}\nAnswer:`, no few-shot, no chat template, greedy, 271 generated tokens, ring V1 numerics (bfp4 experts, HC bf8). Exact match against the reference `#### N`, 96 questions (the longer ones: reference text >= 193 tokens): **strict** (number after "answer is" / "####" / `\boxed{` in the first solution) **71/96 = 74.0 % (Wilson 95 % 64.4-81.7)**; **flexible** (strict, else the last number of the first solution) **76/96 = 79.2 % (70.0-86.1)**. 7 generations never terminate inside the window (4 of them still scored right by the last-number rule), 8 loop (a token 8-gram repeated >= 3 times), 1 has no number, 9 have no answer marker. Of the 20 wrong (flexible): 16 misreadings / logic errors with correct arithmetic (e.g. user 54: ref 260, model 240; user 11: ref 9360, model 8712), 2 cut at 271 tokens in a long step-by-step solution (users 73, 86), 1 multiple-choice hallucination ("Therefore, the answer is (d).", user 27), 1 degenerate ("Step(s) In Type Count Probability problem.", user 31). Numeric-corruption probe: 321 simple `a op b [op c] = d` equations in the generated solutions, 0 wrong (3 flagged by the checker are parse artifacts: "140 * 6 = $840", "4s + 4 * 4 = 4s + 16", "$40 + $120"), so the device arithmetic looks intact and the failures are comprehension. Published score: I do not know it (the local model card and config carry no GSM8K number), so no comparison is made; this is neither the lm-eval 5-shot setting (I believe its default `gsm8k` task is 5-shot) nor a chat-template eval, and there is no bf16 reference run of the same prompts, so a loss from the device formats cannot be separated from the model's own 0-shot error rate. At >= 60 % the prompt-vs-model triage was not needed beyond the above.
