# MTP_PLAN_BATCH: batch-configurable plan, B in {4,8,16,32} x {plain, MTP k=1, MTP k=2} (b6-mtp-plan, CPU only)

Tags: [M] measured on this box or on the b5 real-text device chains; [C] calculated from measured bytes/specs; [E] estimate (new kernel, unmeasured). Supersedes the B=32 framing; the B=16 plan (`MTP_PLAN.md`) is the k=1 detail (exact MTP computation, acceptance method, GDN rollback options). Model: `tests/perf/mtp/mtp_batch_model.py` -> `mtp_batch_model.{json,txt}`; routing `mtp_routing.json`; k=2 `mtp_chain.json`.

## 0. Verdict (blunt)
1. **200 tok/s/u is not reachable at any B with levers buildable in ~3 days.** Best 3-day config: B=1..4 MTP k=1, 110-126 tok/s/u (B=4: 110 with serial GDN + stock AR, 116 with custom AR + 2-stage head [E]; total 440-460 tok/s). With EVERY known lever incl. the unbuilt QSA-P2, HC+AR fusion, key-split sdpa (about 10 more days, [E]): B=4 151, B=2 161, B=1 169 (176 at alpha 0.794). Plain B=4 is 74 tok/s/u today-kernels [M-derived].
2. 200 needs step <= 8.63 ms (k=1, alpha 0.726 [M]; 8.9 ms at 0.794) or <= 10.3 ms (k=2). The all-lever B=4 k=1 step is 11.4 ms [E]. The DRAM roofline of that step is 6.5 ms [C], so 200 means >= 75 % of roofline on EVERY op incl. per-layer fixed costs: that is the TARGETS "S6 everywhere" design (multi-week), not a plumbing job.
3. **k=2 can chain** (the HF layer returns its 4H output for exactly that) but buys nothing: 2nd-draft acceptance given the 1st accepted = 0.457 (CI 0.428-0.485, 128 users) [M]; tokens/round 1 + 0.794 + 0.794 x 0.457 = 2.16 vs 1.79; the extra MTP pass + 3-row GDN costs +1.9 ms: net +2.5 % at B=4 [E]. Ship k=1 only.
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
