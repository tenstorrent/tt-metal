# Experiment record on 19 December from 09:34 to 15:00 UTC

## Experiments from 09:34 UTC, 19 December

#### 09:34 UTC • Intermediate prompt experts

CPU route alignment and negative tests passed (382 + 8 checks). The intermediate projection and planner work ran .31 agent h against 1–2 estimated. T1024/2048 routed matrix FPU floors .891/1.366 ms per layer, routed weights 1.568/2.409 ms or 1.449/1.900 ms after same-parity reuse. Predicted useful layer totals across the 28 expert calls 84–94/119–131 ms, giving 24–36 ms expected saving at T2048 vs the 155 ms estimate. Try nine opt-in schedules using ordered group records with 18624/25856-byte plans on the same 32-row panels as T4096. Explicit capacity 816/1136 groups, assigned to three lanes, rounded up independently. CPU results include 124 planner cases, 999 existing descriptor controls, 94 data movement and 42 compute builds. Estimate .04 h integration and .08 h device trials.

#### 09:36 UTC • Full extended pool and scan forecast

208bb6e8a75 passed 383 + 8 tests. 1797672700 (.0911 h) all 983040 usable KV slots, 16 requests, peak 16. 245631 and 15 × 49023 prompt tokens each followed by 129 generated tokens. Serial cold completions 161.997 s total. Longest prefill 52.2984 s and request 53.650 s. Concurrent APC hits 4.577 s with 980480 restored, all 2064 outputs matched, no preemption, 0/2220 host decode and 0/32 host first-token samples. 128 full-16 steps and 2092 B1. DRAM free 730716160 bytes per chip.

Cold admission from the first chunk to last sampled token, including earlier async chunks. Linear per-4096 cost fit to 49023 (6.331 s) and 245631 (52.2984 s) gives .4487 + .01434 × chunk index seconds. Interpolate paired six-shard BF16 times from 1797667758 and 1797661363. For .346/.370/.400 s other work per chunk that would save 16.30/14.86/13.06 s at 245631, but save .175/−.113/−.473 s at 49023. Across 1150 SWE100 chunks larger than 2048 forecast 52/24/−10 s. Gate this trial to the extended pool and compare accuracy, since canonical order above 32K can change logits. Estimate .09 h wiring and .12 h for window and full-context checks.

#### 09:38 UTC • BF16 extended scan trial

Use the same 7680 table entries and block size 32, with explicit refinement for all buckets and 8 × 512 windows at T4096. Require the 240K context, BF16 KV and six ordered shards. No table padding or capacity change. Compare with direct 512-row reference windows at P0, 28672, 32768, 81920, 196608, 241664. Then time the same cold and concurrent requests as 1797672700.

#### 09:41 UTC • Neighbor-to-neighbor attention index relay

051588d0275, 384 + 8 CPU checks. 1797673028 (.0642 h) sparse hit handling, all 35 partial and full output sets and seven caches identical. Relative to scalar hit processing, gains per layer at P32768/81920/196608/200704/262144/811008/1044480 were −5.72/−22.30/−21.45/−50.84/+15.43/+5.24/−37.17 µs. Leave it off.

Six disjoint chains, 16 readers per loader. Send six pages per group along adjacent workers. Eight groups in flight, advancing credit after retirement. Compared with the previous three-block relay this adds 245760 bytes of temporary storage and releases 131072 bytes under the single-block sum allocation. One-port lower bound 1.54 µs/query at P811008. A congestion model projects 4.20–4.65 µs for the shared interval with PACK scoring, assuming 430–600 cycles per page to feed it, vs 5.52 for the earlier MATH control. Prior loader cost may limit it to 5.1. Projection vs uncongested PACK is a .16 µs loss, congested .65–.82 µs gain. CPU implementation and verification .293 agent h vs 1.5–3.5 estimated. 4280 randomized transport cases, 1824 six-shard simulations. Both networks built with controls byte-identical. Estimate .05 h integration plus .19 h device replays and paired windows.

#### 09:44 UTC • Length-specific scheduling

7b4bb41fb4f, 384 + 8 CPU checks. 1797673260 (.0410 h) all eight P811008 replay outputs and IDs exact. Fused final ranking vs 1797663368 reduced scan 7.454→7.348 µs on 8/8 layers and index 8.949→8.746 on 5/8. Complete instrumented interval −.202 µs, host +.759 µs. Source order 1797666717 reduces the instrumented interval another .240. Wait for paired timings.

1797655417 spans 395 calls of 513–1024 tokens, 688 of 1025–2048. B16 × 128 also calls the fused T2048 path. Separate schedules can exploit the 816 and 1136 group limits independently of T4096. Estimate .04 h to wire this to the launcher and propagate it to the sweep and the worker, opt-in until measured.

#### 09:49 UTC • Prompt precision across six teachers

9adaf878658, 385 + 8 CPU checks. 1797673408 (.0424 h) FP32 compute and cross-program residuals, extended pool. All 2770 cold/restored logits identical across the two admissions. Mean/p95 KL and top-1 for the complete 720-token tool reply .001923/.009767/98.61% pass vs .001965/.010138/98.33% control. However the 128-token tool continuation remains outside .003/.010 at .004714/.025123/98.44%. Truncated stagger .215582/.887531/90.86% still fails, and agent_33811 .002204/.010655/98.83% misses p95. Short .001399/.005161/99.44%, long .001732/.005366/98.13%. DRAM free 504043520 B, down 216 MiB. Worst L1 remaining 3456 B. No default change. Separate compute-only trial will isolate storage.

Next reuse the four-tile destination across rank sum and all three gated residual writes. Saves a store/reload and register transfers, estimated 2–9 ms per 4096 under unchanged arithmetic. Exact comparison against 1797673408 required. Budget .04 h integration plus .10 h two device runs.

#### 09:51 UTC • Index loader lookahead

4c378c40df5, 385 + 8 checks. 1797673660 (.0339 h) T128 expert stack, 140 matching layer snapshots. Versus bracketing tail16-third, route-five-both wins 27/28, .955 ms saved. Dot-five wins 28/28, 1.015 ms. Dot-five-all wins 26/28, 1.086 ms. Warm control order fixed, await full-prompt comparison. 1797673783 (.0042 h) exact packets all four chips, two lengths. Scalar 692–697 cycles/page, twin PACK 411.53, K row 424.29, two-key 397.80 or 479.51 including transitions. Even with no overlap a 14-cycle difference saves at most .43 s per 1M, first test PACK with existing layout and live data. 1797673799 (.0153 h) T4096 GDP L2 direct8lead8/16/24/8 3750.0/3754.8/3769.1/3741.4 µs. No gain.

Feeder estimate .70 h development, actual .09 h + .028 h memory audit. A loader with 740 cycles per page could limit the chain to about 5.1 µs per query, versus 4.20–4.55 with 450 cycles. Pipeline two tagged bank reads within the existing SOURCE_RM allocation, then fence before each publication. 415324 simulated batches. Budget .04 h integration plus .14 h first real comparison and capacity check. B16 has 783744 B available. Old path at depth one uses 739328 B, depth three at lead 24 PACK requires 915456 B and chain PACK 1030144 B. Measure single-user before considering them for integration.

Parallel estimate 2–4 agent h to target .05–.15 ms/step inside single-user sparse attention at 32768.

#### 09:54 UTC • Single-user unmarked comparison and attention projections

ed98f656c2f, 385 + 8 host checks. 1797673855 (.0497 h) at B1 C32768, ten unmarked schedules. Feedback controls 6.3143/6.3139, stagger50 6.2582 ms (74.626%), gain 55.90 µs vs marked prediction 56.55. Forward controls 6.3026/6.3001, stagger50 6.2500, gain 51.35 µs. Ring48 costs 285 µs on feedback. All trials matched tokens, logits and route IDs. Include stagger50 in the combined candidate.

Estimated .05 h to verify timing signs and interpolate synthetic deltas only over the covered interval. Use report_windows.py on paired check_windows logs, requiring each partial-row, full-row and cache assertion. At eight layers per 4096-row chunk, integrating 1797670555 gives +7.1090 s for the KV layout, 1797673028 −.0050 s for sparse hits above 32K, 1797671948 +.0489 s for prompt W1 and 1797672005 +.0102 s for the joined projection on the first 32K. These are separate estimates with different controls. A change of plan within a sampling interval can bias interpolation. Check empirical results before enabling.

#### 09:57 UTC • GDP gate precision

840ac09328b, 388 + 8 CPU checks. 1797674034 (.0575 h) outputs exact at 35 row counts and seven prefixes including all caches. Reuse source order instead of a full chronological sort. At P32768/81920/196608/200704 changes +17/−72/−14/−72 µs. At P262144/811008/1044480 gains 1325/1412/1126 µs. Estimated saving +2.113 s after P32768, mostly in the longest traces, consistent with live P811008. Check compatibility with final scan choice.

GPQA length sensitivity, .006 h vs .03 h estimate. Use project_eval.calibrated_steps on 1797648519, gpqa() on 512 shuffles (Python seed 20261219) preserving every uncapped length and extending every capped reply. With 16 slots, medians at cap 65536/94208/122880/196608/237568 are 1.183/1.348/1.520/1.951/2.178 h, peak tokens 461K/597K/772K/1364K/1761K, over 983040 on 0/0/9/512/512 shuffles. This excludes recomputations and startup. Use conversation at 122880 for a longer test.

Widen only GDP gate to W2 with ten fraction bits. No extra DRAM or persistent history. Offline CPU .388 h through validation vs 1.42 h budget. Five layers and four histories show relative residual RMS .2525%→.2379%, versus .1772% for full W1 precision already queued. Frozen-history router margin RMS improves 6–7% across three corpora but mismatches 585→592 of 37600. No evidence yet of improved KL. 228 synthetic compiles, 57 byte-identical controls, 696 descriptors. Estimate .04 h integration and .10 h paired measurements plus teacher.

#### 09:59 UTC • Agent suffix localization

0a92267effc, 389 + 8 CPU checks. Gate work total .422 h. 1797674242 (.0348 h), 840ac09328b. All 31360 feedback route IDs exact at 32768. GDP stagger50, sparse48, 7 trials of 16 sampled steps. Versus 1797647431, 6.2186→6.0954 ms at 4096 and 6.3668→6.2474 at 32768. 74.737/74.754%, both marker effects −.0005 ms. At 32768 measured/floor in ms per stage, GDP 1.860793/1.347176, DSA 1.082227/.574104, dense .363267/.294960, MoE 2.385448/2.036153, vocabulary .520329/.417804, isolated sampler .040275. Adjusted for 10418688 B of next GDP weights read in MoE. Check served gains on combined schedule.

FP32 agent_33811 replay, .974 h vs 1.15 h estimate. Every one of 512 × 262144 logits bit-identical. Peak RSS 7.13 GiB. Saved 40 residual and routing checkpoints at positions 33811–34322. Use the four largest divergences for layer diagnosis on normal and FP32 prompt settings, estimate .17 h device. Keep all 512 tokens in the aggregate.

#### 10:00 UTC • Short sparse attention

4c915e59bfc release notes. 1797674368 (.0053 h) with four score consumers exact heads and rank-local IDs against direct full selection on six prefixes from 2027 to 32768. T384 throughput includes index readback, 1.7499 ms at P32384. 1797637019 uses different profiling, suffix and compact modes. No speed claim from comparison. Tie stress followed by matched windows at 0, 4096, 12288, 20480, 28672 and 32768 to check the proposed 16–42 ms savings, estimated .05 h device. In parallel estimate 2–4 h agent investigation of another .05–.12 ms step saving from GDP beyond stagger50.

#### 10:03 UTC • Complete session scoring and B16 startup

A dedicated report_sessions.py for the three supplementary tool continuations plus the original three fixed teachers verifies logged metrics against logits in 128-token position buckets. Enforce all prompt and teacher IDs, mask counts, expected position spans, actual prefix restoration, bitwise cold comparisons and the same .003/.010/97% limits (96% long). The standard 512-position report stays unchanged. 1797673408 independent recomputation failed agent_33811, tool-control, stagger-0, matching the original analysis. .007 h CPU and .024 h development against .05 h estimate.

1797674388 (.0483 h) batch 16 C32768, eight-step samples, three trials. Baseline feedback 19.8837 and 19.9196 ms. Selection only 19.5244. Priming only 19.7797. Both 19.5101 (68.42%), .392 ms improvement vs .3–.45 estimated. Eight DSA→E pairs contribute .1164 ms, twenty GDP→E .2734 ms. Forward marked expert improvement .3602 ms. Confirm on longer unmarked samples, because the feedback floor varies with selected expert count and this job uses a 13.3488 ms floor.

#### 10:06 UTC • Ordered long attention and staged pilot keys

28204bcd46c 391 + 8 tests. Rechecking 1797673408 through the committed report_sessions.py returned 1 for the same three failures. 1797674562 (.0389 h) eight captured P811008 layers exact against single-reader selection. Relative to 1797652907, direct span +.336 µs/query and selector +.322 µs/query saved on all eight, shared −.015 and through +.298. Host lost 1.019 µs/query on all eight. Check full-window paired measurements and rolling projections before accepting. Estimated .16 h device.

Enable the already tested ordered cutoff and fused selection together with skewed relay on the million path only by explicit option. Estimate .04 h integration plus .04 h for first paired device test. 1797674034 projects 2.11 s for ordering alone. Measure the effect of alternating projection workspaces in this configuration and check the combined outputs, ordered IDs and caches.

#### 10:08–10:12 UTC • Shared expert activation precision

76f6d64faf1 passed 391 + 8 host checks. Prompt replicas for the B1 staggered projection, 1797674703 (.0489 h), 11/11 tensors identical to 1797646190. T128/4096/32768 .049210/.424024/3.682255 s vs .046849/.419607/3.665403. GDP isolated +.63/+2.80/+20.53 ms. Other stages also slower, e.g. MoE +1.05/+4.86/+19.80. B1 .119 ms/step improvement would save 15.16 ms per 127 steps. Check actual HTTP gain.

1797674880 .0303 h. GDP L2 direct8lead8 T4096 first control 3753.3 µs, advance combinations 3746.4/3739.7/3748.9, repeat 3760.1. Other control 3702.3/3694.3 and header change 3705.1. Peak gain 17 µs/layer, .54 ms over 32 layers if transferable, smaller than the spread between runs with different existing options. Leave the header change off. Keep the advance candidate for comparison with other GDP results.

Optimistic CPU linear-only tool-control simulation, FP32 weights, nonlinearities, residuals and head. 10 fraction bits .001018/.005161, 99.22%. 15 fraction bits .000000098/.000000124 and 100%. Investigate the contribution of each activation type before combining changes. Estimate 1.15–2.15 h for seven-bit cuts in otherwise ten-bit arithmetic.

reference/shared_format.py, .009 h CPU, .02 h design vs .05 h total estimate. 64 scored token positions from each of tool-control, tool-reply, stagger-0 and short. Local residual RMS on shared FFN, input/activation/partial with 7/7/7 fraction bits .08988%, 7/10/7 .06885%, 10/7/7 .08107%, 7/7/10 .07044%, 7/10/10 .04034%, all ten .01123%. All 112 layer/corpus combinations improved at each cut. Dense .13706%→.11126% with the middle cut alone. This isolates the rounded transfer and TP split, holding all other operations at FP32. It cannot predict end-to-end KL by itself.

Decode --wide-shared, .04 h implementation vs .18 h including device check. Round live rows to ten fraction bits once and double on-chip payload only between the shared activation and W2. Increase 32 × 32 × 64 bytes per user and layer, injection floor 1.33 µs × B per step at 32 parallel sources and 32 B/cycle, unchanged DRAM. 256 host mock configurations, identical control descriptors, peak B16 shared worker buffers 735360 bytes, remaining 48384. Check live allocations and layer goldens before combining with routed changes.

10:13 UTC. First CPU suite caught a sweep serialization mismatch. A false option emits --no-wide-shared, which the one-sided flag rejected (112 errors). Added the explicit negative form to the launcher before any board test, keeping the option off by default. .009 h test attempt.

#### 10:15 UTC • Single-user residual update

17903c9cc81 passed 392 + 8 CPU checks after adding the negative argument form. 1797674990 (.0603 h, 76f6d64faf1). All nine schedules matched external routes on both legs. Feedback bracket 6.3108/6.3149 ms. Tail52, output52, both52, both48, both56, later52 and table52 changes in µs saved −62.05/−14.25/−11.05/−126.65/−46.35/−18.15/+.35. Table52 does not separate from the bracket noise. Drop all seven.

Two idle cores can update separate residual pages after each GDP rank sum. 1797674242 measured 4.325 µs from receipt to completion. Perfect three-way scaling saves .092 ms over 32 GDP blocks. At .60 µs transfers, .44 µs control and 1.35 µs arithmetic, expect .051–.062 ms including staggering. Same arithmetic and DRAM, opt-in on the measured B1 setting. CPU 360 controls, 720 variants, eight negative cases, 1024 sanitizer schedules comparing 44040192 result bytes. 38 synthetic builds including eight byte-identical control pairs. Estimate .04 h integration plus .15 h device against 1797666547 stagger50 and isolated controls.

#### 10:17 UTC • Overlap single-user index scans with projections

52255bda4b2 393 + 8 CPU checks. Parallel gains .247 agent h through offline verification vs .6–1.4 estimated at implementation. 1797675208 retained attention output weights on workers (.0331 h, 76f6d64faf1). All 11 tensors exact vs 1797646190. T128/4096/32768 .050123/.416879/3.646269 s vs .046849/.419607/3.665403. T128 path unaffected by this setting. Attention time 3.24/72.32/890.36 ms vs 3.20/76.19/922.21. T4096 stage −3.87 ms vs ~5 ms predicted. T32768 −31.85 ms stage, −19.13 ms uninterrupted. Keep in candidate stack.

1797662349 last W1 37.5 vs 37.3 µs while start of score moved from 41.42 to 61.43 under overlap. Permit query/key fanout ahead of nonessential W1 and split W2 into early and delayed packets. At 405.35 GB/s, 27 µs key stream and 5.07 µs histogram overhead, estimated 64/46 µs gain across eight layers for early 0/32 tiles. At 375 GB/s +3/−15 µs. CPU verified 1.57M ordered ID comparisons, 144 paired descriptors plus 39 invalid, 34 corruptions rejected, 256 semaphore and 17 bank states. Integrated the independent schedule lists by including both new experiments. Estimate .04 h integration and .19 h first device comparisons.

A separate trial aims to improve transmitted shared and dense partial sums without increasing wire size. Estimate 1–3 agent h. The local precision data suggest that after widening the shared activation, ten-bit partials could lower relative residual RMS from .06885% to .04034%.

#### 10:20 UTC • Conversation candidate for 128K and 240K

2167ff81575 passed 394 + 8 checks. DSA query release CPU work .450 agent h, 18 normal kernel object files identical, 1380 synthetic complete B1 histories. Estimate 2–4 agent h for a T128 expert study targeting another 1.5 ms.

1797675328 (.0608 h). PACK blend exact at every partial row count and every cache in the seven-prefix test but slower at all seven points (losses 247/54/279/297/246/1928/2122 µs per layer). Linear interpolation projects a loss of 2.1847 s from 32K to 1M despite gains on resident microbenchmarks. Do not enable this schedule.

Combine dot-five-all, front_peer, retained attention weights, tiled and joined W1, dense pipeline 18, sparse48 + stagger50, tall batch projections, early routing and priming, return 15 and inline snapshots. Based on isolated savings, estimate ~.035 s less per 4K prompt (.021 s MoE, .004 s output, .007 s tiled input and .001–.003 s joined projection and dense). Aim .10 ms and .40 ms off sampled B1/16 steps. Estimates from independent changes can double-count. Verify original three fixed sessions at full lengths through the adapter on both 983040-token profiles before conversation HTTP. Require exact logits vs accepted 1797653163 as well as cold restoration and memory audits. Keep the 240K scan change separate. Estimate .11 h for both jobs, .02 h launcher preparation.

#### 10:22 UTC • PACK on captured queries and dense activation budget

1797675548 (.0383 h) compared with 1797663368. Paired across layers, PACK added .132 ± .059 µs/query to scan, .159 ± .070 µs to scan through output, .866 ± 1.247 µs to host, consistent with synthetic prefixes. Keep off.

1797675208 (.034 h). Retaining the attention output weights gave T128/4096/32768 .050123/.416879/3.646269 s vs .046849/.419607/3.665403. 11 matched tensors vs 1797646190. Output timings 3.24/72.32/890.36 ms vs 3.20/76.19/922.21. Carry to joint serving tests.

Estimate .20 agent h for dense activation plus .06 h hardware. Increase from seven to ten fraction bits in the four dense decode FFNs only, with identical weight traffic. Idealized CPU replay projects residual RMS .137062% → .111256%, or .06456% if also improving TP. A separate 128-byte tile for each row before W2 adds 6144 B per worker per user to the existing all-to-all. Incremental 6144 / 32 / 1350 = .142 µs injection time per worker per site per user at peak, .57/9.10 µs through B1/16 all sites, excluding contention. Expect under .02/.10 ms additional time. Test separately and combined with TP precision.

#### 10:24 UTC • Rolling relay and TP sampler

1797675710 (.0422 h) skew relay, exact at all incoming cache sizes and partial counts. Six rolling waves saved 1595/1040/1326/1629 µs per layer at 32768/262144/811008/1044480 vs non-rolling in this variant. Projection 2.545 s from 32K to 1M. The integrated trial includes skew and comparison with the carried controls.

1797675862 (.0039 h). Eight groups of 16 at each of short, long, agent and tool-reply. Original and repeat 119.75/119.40, 112.86/111.48, 110.81/107.49, 100.62/99.90 µs. Rotating with region 128 took 76.38, 72.48, 71.55, 69.96 µs vs 8.192 µs data floor. Faster than both region 64 and score-first alone on all four. Exact token and position vs CPU on first and last iterations. Expect .03–.04 ms or ~.2% B16 integrated. Estimate .14 h for smaller buckets, penalties and 112 steps checked across schedules.

#### 10:26 UTC • Delivery to the short expert planner

a49a2081e3a queued sampler checks. Dense activation dry compile took .022 h for 120 Blackhole objects (all 40 disabled identical bytewise to baseline) plus 40 combined with TP. First script exited 1 because grep had no DIFFERENT lines after compiling 120. Verified counts.

Since 10:18:44, short expert estimate 2–4 agent h. Based on 1797673660, T128 dot-five-all costs 30.472 ms total, 358.2 + 9.535 × ceil(groups/3) µs/layer fit, mean absolute error 10.04. At mean 228.61 groups routed payload consumes ~730 µs/layer vs 615 µs floor. 1797666521 bank 0 waits on weights throughout, planner waits 43–46 µs on IDs. Target 1.21–2.06 ms total from 20 µs earlier overlap plus 431 → 445–465 GB/s. Try a local copy of selected routes with the DRAM mirror kept and a mix of NoCs, independently. For the new two-port schedules check the complete mapping of each core onto both movers against the per-bank mask. Original single-mover assertions retained for all existing schedules.

#### 10:28 UTC • Higher-precision projections without increasing TP traffic

4ba2fc8dc60 passed 394 + 8 host checks. New T128 paired movers reproduced all nine expected maps with and without profiling. L1 peak 725504 B. The follow-on experiment targets 5–25 µs/layer exposing the earlier selections. Estimate .25–.50 agent h.

Dense activation work 10:22:53–10:29:05, .103 h including interleaved work. All 240 dense binding trials with and without higher precision TP, two reader counts, six retention choices, BF16/FP32 residuals, and all batch sizes matched their controls with activation mode off. Enabling changes only W1/W2 exchange buffers and writer/compute flags. Worker L1 peak 609024/302592/340992/417792/573440 B for B1/2/4/8/16. Min margin 174720 B for a 783744 B arena. Independently selectable via `--wide-dense`. No extra program or additional weights.

For `--dense-tp` and `--shared-tp`, store the rank subtotal in the existing 16-bit pages as IEEE half shifted into the normal BF16 range by adding 128 to the bit pattern. Undo the shift and reduce in order at the receiver. The abs row sum times 256 of each rank's checkpoint is bounded by 52766 dense and 16695 shared vs max 65504, so no scale necessary. CPU mock compared 33937408 codec values, including deliberate overflow, 9142272 wire words and 4571136 ordered sums. Estimates +.08–.12 ms B1, +.03–.12 ms B16 with expansion overlap. Measured B1 expansion 4.43 µs, B16 31.31 µs. Check replicated words, TP sum and independent FP32 goldens on the chips at each physical batch before integrated trials. Estimate .14 h board for isolated cases, .10 h per six-teacher sweep.

#### 10:31 UTC • Million-token reference and probe configuration

1797675877 (40e7225113, 288.99 s, .0803 h). Prefix 1048064 took 194.024665 s through the adapter including recurrent checkpoints, from 236.742440 s on 1797635264. 42.718 s or 18.04% across multiple changes including ring → skew rolling, expert pipeline, wave64 and rolling GDP, five more BF16 GDP layers, router and RMS precision. No single-change attribution. Through all 512 decode steps with readbacks, 199.481 s. Same 482 scored rows, mean KL .002543 vs .001912, p95 .008393 vs .006748, top 1 both 478/482 (99.17%). Both pass aggregate .003/.010/97%. Buckets of 128, 98, 128, 128 scored rows had mean/p95/top 1 in % of .004049/.013828/100, .005375/.023455/98.98, .000844/.003175/99.22 and .000567/.003136/98.44. L0 and L23 GDP carry checked at 32768, 262144, 524288, 1048064 and 1048576. Final state relative errors .002477/.016809 and history .001877/.004953. 477845504 B DRAM free/chip, L1 static margin minimum 256 B. Final prompt speed uses the full 1048576 and no checkpoint probes.

2271a0e367e passed 396 + 8 CPU checks. 414 isolated TP builds, 138 control binaries identical. Direct probes using a trial module to set precision can lack a launcher environment. Preserve explicit direct choices unless the environment supplies an override. Add a test for absence plus both values. The launcher always exports each key and the four-chip worker still resets to its configured defaults. Estimate .025 agent h.

#### 10:33 UTC • Overlap short gate scores with selection

cbcde93e432 passed 396 + 8 checks. TP precision agent .29 h vs .6–1 estimate. Long-DSA structural study started 10:33 UTC. Target 5 s off a million-token prompt, ~.6 µs per token per DSA layer. Estimate 2–5 agent h.

1797676167 (4ba2fc8dc60, .0653 h). T128 integrated per-layer expert trace replay on real inputs, 11 repetitions, 28 layers. All four ranks byte-identical in each case. The original first/last brackets summed to 42.6693/42.4771 ms. Previously selected full64_late2 35.8542. tail16-third/its repeat 33.4778/33.4149. split-faces 32.6281, route-five-both 32.5417, split-overlap 32.5404, gate-split 32.3768, dot-five 32.3714, dot-five-all 32.2771. Last won 28/28 over full64_late2 and 27/28 over tail16-third. 1.169 ms vs tail bracket prediction 1.086. Retain dot-five-all for now.

Follow-on to local route delivery. Instead of pushing the score fragments to DRAM then gathering on a selector, put 16 × 128 B directly on the target selector and keep a full DRAM mirror. Release after 32 rather than 64 using a second credit test when the core has two rows. Estimated gain .14–.70 ms over local route delivery. Layout including profiling 739712 B, without 739456 for all eight variants. 1024 delayed gate schedules, 384 early previews, 12 deliberate faults, 147456 score rows and 8 projection cases verified on host. Agent hands-on .152 h first, .071 h second, ~.04 h final checks. Estimate .05 h board.

#### 10:36–10:37 UTC • B16 writebacks and 245248 reference

0d11289a57b, 396 + 8 host checks. Short expert agent total .262 h. 1797676403, .0347 h, 18 exact snapshots. L5/L27 tiler-mix baseline 7312.92/6836.72 µs. Best candidate among the variants on L5 lost 143 µs, L27 best gained 105 µs. The full mix lost 517/426 µs. Confirm over all 28 to test reversals. Estimate .075 h.

1797676528, .0308 h. All 36 DSA comparisons succeeded including index and KV write checks, at 11 active of 16 and L5. With pipeline 7 and tall 4, return modes 0/7/15 measured 299.169/287.506/283.100 µs at P32768, 178.462/168.815/163.265 at P2048 and 162.567/152.451/148.081 at P0. Mode 15 won 12/12 across other settings. Project .12 ms per B16 step and check the unmarked integrated run.

Disk-backed FP32 at 245248 completed 10:36:55, 16904.83 s (4.696 h in loop, ~4.70 h overall), 15c49205985. Verified 512 consecutive positions through 245759 inclusive, each with 262144 finite FP32 logits. Run extended-profile cold, restored and all physical batches. Expect similar KL to 32768 from both the 1M and 33811 checks. Estimate .08 h board.

Independent W1 precision study from 10:36:39, estimate .05 h CPU. The 128-token tool-control simulator with input and output matmuls at ten fraction bits gave KL .001018/.005161. Reducing GDP W1 alone to seven gave .002791/.015943, Wo alone .003164/.013358 and restoring the V-protected BFP8 approximation alone .003206/.017182. Prioritize GDP. A GDP rank payload study projects .2525% → .2385% local RMS by increasing just the W2 partial precision, at .16–.19 ms B1 and .20–.24 ms B16 if exposed. Agent estimate .85 h.

#### 10:39 UTC • GDP projection history representation

1797676640 (.0581 h) exact on all 28 TT layers. T4096 expert replays prefix32 first/repeat 212.875/212.608 ms vs columns_peer16 191.594, 28/28 wins vs first, projected 21.15 ms. This is close to 192.522 ms from front_peer on 1797670143. Compare against same peer and early-odd settings before deciding.

W1 CPU .071 h, estimated .05 h. Use five layers (34/32/29/25/36) from tool-control, tool-reply, stagger-0 and short, RMS across the 20 relative post-attention RMS values. Recomputed FP32 error .000017%. Mixed W1 .248914%, BF16 weights .176663%. With BF16 weights and input, increasing gate and TP precision together to ten bits leaves .131439%. Also improving W1 projection results before convolution leaves .049646%. IEEE binary16 cast reproduces this RMS. Restoring only the gate to seven fraction bits raises RMS to .090115%, only V to .088332%, and only beta to .052448%. Further improving normalized W1 input reduces the all-ten-bit result to .022049%.

Test keeping all four history taps and the projected gate in 16-bit pages to avoid 1408 B extra per head per tap. Existing raw-word format maps to A-family at both pack and unpack in this Blackhole JIT. Use pairs with matched exponent families for both arithmetic phases. Probe product packing, multiplication of known CPU words and roundtrip separately with 8192 values each at TP4. Require exact independent controls, judge both native and explicitly specified pack source. 11 synthetic objects plus nanobind descriptor built after correcting LLK namespace. Estimated .07 agent h + .01 h hardware.

#### 10:43 UTC • GDP reduction precision and convolution range

c2091b3ead1 passed 396 + 8 checks. Probe built in .026 h plus .01 h CPU cross checks. W1 operand scaling estimate .03 h. Across 32 GDP layers the largest Cauchy bound on W1 from BF16 RMS weights was 414.84, L63. Smallest nonzero convolution tap 7.28e-10, largest .90234. Across all 2162688 taps, unscaled IEEE half changes 2042, loses 10 entirely. Scaling by 4096 or 32768 preserves every BF16 tap exactly as IEEE half. If subnormal inputs are flushed, at scale 32768 one tap changes to zero (.0000000000099 relative L2). Added isolated subnormal read/write diagnostics after the original full roundtrips.

The independent GPU-free GDP W2 study tested 32 layers × 4 histories × 2 gate widths. A norm bound on each local weight shard gives maximum absolute rank value ≤287.05. Observed 245.96. All 256 local residual errors fell with binary16 TP. At 7/10-bit gate, BF16 TP RMS .081087/.057760%, half .057814/.010129%, FP32 .057360/.007166%. Of 940572672 partials per gate format, 87/106 tiny values lost with half. Verify TP replicas, decoded sums, fp32 goldens and cache equality across all batches. Estimate .04 h board plus .10 h six histories incl original 32768 suffix.

#### 10:46–10:48 UTC • Shorter long-context transfers

3a4e0f4321e passed 397 + 8 host tests. GDP TP agent .186 h. Higher precision GDP history estimated 1.5 h decoder plus .95 h prompt. W1 projection weights scaled by 64, convolution coefficients by 32768, undo 2^21 before SiLU. C++ under UBSan verified the separate beta and decay conversion on all 65536 binary16 inputs including NaN classification and both signed zeros. Estimated prompt cost 2.5–3.75 ms at T4096 before overlap.

1797676849 (.0884 h) B16 instrumented feedback at P32768/4096 mode 0,1,7,15,repeat. 20.5025/19.6279, 20.4557/19.5776, 20.4153/19.5282, 20.3918/19.5154, 20.4944/19.6182 ms. Mode 15 saves .1067/.1077 ms vs bracket, close to .12 ms projection. Logits, selected IDs and tokens identical in every comparison. Unmarked serving required. Retain mode 15 in combined trials.

1797677168 (.0269 h), 24 exact snapshots. T4096 residual delivery with pulsed data reduced 7495→7453 and 7242→7216 µs at L5/27. On the paired peer layout 7454/6716 µs control, ahead changed to 7461/6726, read to 7449/7107. Run all 28, estimate .05 h. 1797677266 (.0042 h) first early QK release passed byte comparisons against compact including state and history.

For 1M attention, replace peer pulls with a three-slot chain across neighboring groups. Credits are per link, maximum adjacent skew one page. Forecast shared scan at P811008 6.00 → 4.47–4.79 µs/token at 560 feeder cycles/page, or 4.93–5.13 at 710 cycles. With hits, possible 4.04–4.22. Modeled 739328 B fits 749824 B recorded span. 4280 UBSan transport simulations, 43.27 million ordered score/ID checks incl ties and 2/4/6 tails. Agent since 10:33:37. Estimate .17 h board for direct A/B plus paired windows.

### Dec 19 10:52 UTC · Sparse scheduling and the program cache

1797677281 compared paired selection with independent masks across seven sparse prefixes. Savings at 32K, 196608 and 262144 were 14.63, 48.39 and 135.37 µs per attention layer, but the final two prefixes cost 975 and 1458 µs extra. Interpolation gives a 0.987 s loss on the full prompt. Keep independent masks at long positions.

1797677443 stopped during the change from the original ordering to column scheduling, before producing a valid comparison. Blaze correctly reported a cached 9-word argument vector receiving 13 words. The relay has one or two 4-word records per mover. Reordering targets changes which movers get the second record. Pad the **end** after the two wait parameters to make the size constant while preserving every kernel offset and the cache check. Estimate .03 h plus .03 h device for this correction. No change to normal serving.

### Dec 19 10:56 UTC · Scaled history and W1

fe5e556bc8f took .025 h to fix and check the cache issue. The exclusive reset after 1797677443 completed before 1797677618. 1797677618 took .0217 h device. On all 28 layers at T128, gate-split, split-overlap and split-faces all beat the bracketed control in every comparison, by 1.0185, 1.0130 and 1.0831 ms across layers respectively, with identical snapshots. These are alternatives to other short-prompt kernel changes, not additive.

--gdp-history retains BF16 tensor containers and 16-bit packet lengths. CB16 and the convolution operand CBs switch to raw binary16. Use explicit pack source conversion only if the hardware probe validates it. B1 and batch share one path including the return to the W2 pack format. Prompt uses ordered W1 with separate W2 helpers. Disabled by default while testing. The decoder and checks took .160 h so far. Host checks included 176 synthetic Blackhole objects with 44 disabled pairs binary identical, 768 B1 plus 1536 multirow enabled descriptor comparisons and all finite half encodings including subnormals. Prompt CPU checks included 140 builds with 35 unchanged pairs, 1872 rank descriptors, C++ mocks on 528492 head-token rows with partial checkpoints and 541175808 pre-SiLU elements. This does not establish device correctness. 402 + 8 host tests passed.

Tool-control CPU simulation with seven-bit projection cuts yielded .002506/.010861 mean/p95 KL and 98.44% top-1. Widening both GDP projections to ten fraction bits reduced this to .001929/.007851 and 98.44%, while W1 alone gave .004066/.019646 and Wo alone .003226/.015019. Run both directions before selecting precision. Device work estimate .22 h including isolated, alignment and teacher checks.

### 11:04 UTC • Combined startup, normalized input and attention return

1797677696 (fe5e556bc8f, .0800 h), B16 feedback P32768, five unmarked trials with 8 sampled steps. Tall W1, shared ring 3, attention depth 4. Baselines 20.2411/20.2400 ms. Early selections and priming 19.8454. Attention return alone 20.1128. Together 19.7266. Adding the earlier router normalization or first tile release gave 19.6741 and 19.6890. Retain normalization in combined trials. At the fixed 13.6832 ms useful-byte floor, utilization increased from 67.60% to 69.55%. All six comparisons for forward and feedback matched 4194304 logits, 179200 routes and 32 returned tokens each.

1797677985 (fbabec48914, .0350 h), B1 P32768, 28 expert→GDP boundaries. Marked 6.4331/6.4407, group_down 6.4280, group 6.4346, write 6.4337, relay 6.4343, write_down 6.4393 ms. Largest observed saving 8.9 µs on the step versus 7.6 µs control drift. All 6 changes matched 262144 logits, 6720 routes and 2 tokens in each replay. Keep the control pending unmarked measurements.

GDP history prefill took .1714 agent h vs .95 h estimated. Next test normalized X at ten fraction bits with unchanged weight traffic. In a CPU model at ten bits for all linear boundaries, restricting only GDP W1 input or result to seven gives .001255/.008188 or .001468/.006490 mean/p95 tool-control KL. Restricting both gives .002791/.015943. FP32 delivery of X exposes an extra 32 × 6144 B from one B1 sender, 4.55 µs per layer at 43.2 GB/s or .146 ms per step before overlap. With 16 distributed senders, 98304 additional bytes per projection worker, 2.28 µs per layer at that link rate before contention. T4096 estimated sliced W1 122.88 vs 61.44 µs BF16 DRAM time per 128 rows. Decode study estimate .5 h. At .079 h the 156 synthetic builds include 52 identical disabled pairs. 384 B1 and 768 batch comparisons of program descriptors, peak 731136 B of unpinned CBs. Device margin remains unverified.

### 11:06 UTC • Admission timing and GDP normalized precision

1797678111 (fbabec48914, .0656 h) held all 11904 token IDs, text, seeds and usage fixed against 1797670917. Host 0/4431, no preemptions. Replaced single-chunk cohorts with cold completion, keeping finish bursts. B16 T128/4096/32768 yielded 51.6255/30.4441/155.9111 tokens/s/user, TTFT .2727/5.2146/37.5749 s and wall 2.7342/11.9286/72.2077 s. Median worst gap .0232/.4458/.0094 s, maxima .0448/.4509/.0111 s. At T32768 the existing 16 steps between eight chunks cover a 127-step reply. Serving those credits before the next long prompt means a response streams uninterrupted. Nearly unchanged 2032 decode steps and 29.71 aggregate tokens/s during generation. Mean TTFT still includes the wait behind earlier clients. Keep the faster 4K cohort policy for single-chunk admissions. Estimated .085 h for the combined HTTP comparison.

GDP normalized-input implementation, .134 h lead vs .5 h planned. Keep FP32 through packing at the end of normalization and round to ten fraction bits before the FPU unpack. B1 shares the batch leader's shard. Doubled input packet length, size of CB0, and gathering stride without changing the output widths or K order. Prompt sliced W1 resends weights to fit FP32 slices. Spread the input ring across the first 32 of 38 readers. Keep all diagnostic rows in one 48 MiB allocation per exchange. Mocked 1224 mesh plans, 4896 rank checks, highest W1 storage 745472 B. Synthetic Blackhole builds passed 99 objects with 18 identical disabled pairs. Compiled producer/consumer loops under sanitizers, verified 1882718208 activation lanes, 49545216 diagnostic words, 612864 tile reads and 8064 W1 math calls. Device estimate .1 h for alignment, layer and window checks before evaluating the precision bundle.

### 11:17 UTC • Decoder and prompt clocks

a87bc980002 passed 404+8 host checks. Wider GDP normalized prompt work cost .1703 agent h vs 2.15 estimated. Controls queued. In the separate CPU simulation on tool-control, the actual binary16 bundle, including wide gate, history, TP, full GDP weights and ten-bit normalized input gave .001846/.008930 and 98.44% top-1. With a seven-bit input .003150/.014022. Changing only subnormal handling changed the route history as early as L7. Retain full checks, including the 720-token comparison.

1797678348, .0332 h. The first combined trial, including front_mix16 and tail16-third, passed all 504 programs on isolated reference inputs. All four ranks agreed. Worst relative RMS 0.85653% on decode DSA30, 1.41345% and 1.26275% on expert 67 at T128 and T4096.

1797678491, .0636 h. Device clock versus 1797671216, all 11904 token IDs and responses exact across 93 clients with no host sampling in 4431 steps, all 3943 eligible adjacent steady pairs matched, none censored. B1 T128/2048/4096/8192/32768 device ms 6.1079/6.2125/6.2196/6.2479/6.3836. The gap to next device start was 7.9–8.0 µs, including the sampler tail, separate from delays due to prefill or scheduling. B16 at the three standard lengths 19.2196/13.6539/6.3826 ms on steady pairs, with variable physical batch and 19.3175/32.9213/30.2022 ms between client tokens. No sign of a material regression. Retain clock measurements for the evaluators.

1797678720, .0019 h. DSA two-face twin PACK 386.46 cycles per 32 keys, with transitions 455.46, compared with 637.73 for MATH twin, 688.79 combined metadata and 697.84/710.08 control. P811008 stream potential 4.15→2.74 µs/query if service keeps up. Exact packets at 24 and 264 rounds on every rank. Integrated comparison queued. 1797678728 (.0506 h) compares six rolling waves with nonrolling on MATH twin-score. All seven prefixes and five valid lengths per prefix matched, including cache. Interpolation gives 2.588 s saved for a cold million. Across the four shared rolling anchors versus 1797675710, .945 s projected additional gain. This last comparison is between separate runs.

### B16 GDP sender trial

1797666108 mean 95.65 µs per GDP following MoE, 55.17 to projected W1, 17.01 more to readout, 9.14 more to first TP receipt, 14.33 until the next program. Tail median 11.63. Layers 20 and 29 were consistently slow just before DSA. Their excess was 73.5 µs per step, versus six tails at +696.4 µs at 117 KiB (1797642676). Similar pattern +73.1 µs overall at B1 in 1797677985. Reserve more kernel configuration space for standard if real memory margins permit. A 24 KiB extension leaves 8576 B of 33152 in 1797675208, but would exceed the 256 B in 1797675877. Estimate .08 h per check.

Sender prototype estimate .25 h CPU and .15 h device, CPU .109 h through mock tests. For 49,152 B per sender, minimum 1.14 µs on one 43.2 GB/s NoC channel. Two 32-byte faces per projection and row, unchanged TP bytes. Compare direct deposition, header preparation, prefetching eight rows together, pushing the eight rows to the transmit core and optionally retaining the local copy directly. Saving 0.1–0.3 µs on each of seven intermediate waits gives .022–.067 ms for 32 layers, before any added contention. Placement relies on first static CB addresses on disjoint senders and projections. 34 synthetic Blackhole builds including 10 unchanged disabled pairs. 1152 TP rank programs verified. C++ simulation checked both links, 2/4/6 KiB packet caps, eight- and sixteen-row faces and both sends for every row under address and undefined behavior sanitizers. First mock kept only the leader in the row core set from a B1 fixture. Restoring all sixteen as in Boundary initialization established disjointness. No device claims yet.

0fadb66d698 passed 404+8 host checks. 1797678910, .0322 h, compared alternating KV bank phase 1 to two phase 0 controls in each of 8 recorded sparse layers at 811008. Exact ordered IDs and attention heads in all 24 comparisons against tp_filter_dual, mean trace increased 0.159 µs/layer. Scoring decreased 0.450 µs but selection increased 0.425 µs and other stages split. Keep phase zero.

### Standard configuration capacity

Estimate .05 h host and .15 h board. At 149 KiB, GDP after MoE from first TP receipt to completion shows 73.1 µs summed excess over the per-layer median on marked B1 (1797677985, 20/29/38/47) and 72.8 µs B16 (1797668425, 20/29). At 117 KiB B16 showed 693.9 µs (1797639082). Compare +24 KiB to 1797674242 B1 and 1797647486 B16 with direct equality of route arrays. Unmarked improvement may be zero if event writes cause the pressure. Smallest observed standard free L1 margin 33152 B in 1797675208 would leave 8576 B. Scope excludes the longer pools with much less space.

1797679166, .0272 h. Direct final ranking with skewed relay over the eight P811008 captures, all heads and ordered IDs exact. Versus 1797663368, mean mesh index 8.949→8.423 µs/query, of which scan 7.454→7.350 and remainder 1.495→1.073. Host 13.094→12.574, six wins. Need uninstrumented window test, especially the later layers (48/57/64 had +.27/+.21/+.29 µs after scanning).

Tool-reply CPU ablation, .2778 h. All 12 configurations within bounds on 720 tokens. Physical base .001236/.006754/98.75%, IEEE half GDP history and TP plus 10-bit input bundle .001163/.005653/98.61%. Every 128-position bucket of this configuration passed on both tool histories including the short final bucket. Check hardware separately.

### Long prompt expert multicast

1797676640 control 191.594 ms over all 28 expert layers at 4096. Per-layer averages 1535 groups, 520 reused weights, 1.397 GB routed weight traffic (2.73 ms DRAM floor), 1.408 GB routed activations, routed FPU floor at the assigned workers 2.33 ms. Use one tiler per lane and two four-worker column multicasts instead of individual transfers across eight banks on each projection. Expected injection .352 GB, same receiver volume. Estimated improvement 15 ms for 1.2 µs less per group and 8/6 µs off TP/combine per panel in the trace model. Relocation and competing reads can reverse it. Compare identical placement without multicast plus two lag depths across both layouts. Forecast .11 h lead integration and .15 h device checks.

1797679264 (.0319 h) twelve active rows, batch 16 P32768. MoE bypass inactive slots reduced measured feedback from 18.3074/18.3087 to 18.1196 ms, within .002 ms of the .187 ms forecast. Short inactive path only 18.2742. Exact tokens, 4194304 logits and 107520 routes. Next check with startup overlaps, full width and partial, plus unmarked service.

ed276a82c9a passed 405+8 tests. Both multicast depths passed instrumented C++ replays from zero to 592 groups and scheduled replays of 42979 real groups. 51 actor delay tests per depth completed and all 252 cases of omitted publication per depth stalled as intended. Hardware checks pending.

1797679379, .0069 h. T128 folded GDP at layers 0 and 2 took 366.380 and 311.865 µs. Controls 391.793/392.586 and 357.833/359.531. All 16 normalized inputs, updates, outputs, histories and states matched. Lag 367.501/312.516. Full-stack projection 1.48 ms saved if other layers resemble layer 2. Estimate .08 h to expose fold/lag and short/bypass to the adapter and test launch and sweep settings, .21 h board for dynamic prompts, uninterrupted full traces and B16 tests. Use first slot idle and scattered holes (0xdf76) as well as all active on the combined path. Need both because the initial three weight reads use the first active row.

7a6549d897c passed 406+8 tests. In .41 h the multicast study checked 979 legacy descriptors, 29 mover signatures and nine TRISCs, and extended the host simulations to 5058 schedules, 840 omitted signals and 480 premature credits. All injections detected.

### Dec 19 11:27 UTC • Paired cold prompts

Alternating order, six pairs each way after one warm pair. Timings include the model prompt through the adapter, synchronized. Exact outputs during timing, complete state compared again at the end. 95% paired t intervals summarize within-run variation.

| Job | Device h | T4096 change | Control ms | Candidate ms | Mean saved ms | Candidate first | Candidate second | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1797679405 | .0400 | wave64_lag_compact_x24 | 423.727 | 420.133 | 3.594 ± 1.321 | 2.935 | 4.254 | 12/12 |
| 1797679550 | .0253 | front_peer | 424.486 | 404.952 | 19.534 ± 1.584 | 20.637 | 18.431 | 12/12 |

Stage sums for GDP 119.931→115.661 ms and experts 216.166→193.362 ms. Compare against prior expected savings 4.03 and 20.97 ms. Estimate .055 h integration and .19 h device for combined T128/4096/32768 and prefix 1048064. Budget 23.13 ms improvement at T4096 before other changes, about 5.92 s per million prompt plus .945 s for paired-page score processing with rolling skew compared with 1797675877. The 24-stripe input layout needs BF16 prompt X on the helpers. Wide X uses a different layout on W1 cores, so pair that path with wave64.

555a50223b5, 406+8 host tests. 1797679641 (.0428 h), all 35 window comparisons and seven caches exact. The deeper score lead saved 10–15 µs/layer up to P200704, cost 78 at 262144 and 1742/1749 at 811008/1044480 vs two-page lead. Projected 1.778 s slower to 1M. Keep the shorter lead.

### Dec 19 11:30 UTC • Vocabulary reader on the adapter

1797679796 (.0045 h). All 22 isolated comparisons exact. B1 controls 503.510/504.168 µs, K24 at two requests in flight 458.886, K32 single 460.802. B16 657.303/656.703→642.189 and 637.232. Floor 417.804. Expected unmarked gains .045 ms per B1 step and .020 ms per B16 step before interference with the other programs. Test both independently in each width, optionally select by row count. Inactive on BF16 stripes. Estimate .07 h integration and .15 h board. B1 control uses the 48K staggered schedule, B16 includes early routing and GDP normalization staging.

The first host suite reported one error. The adapter imported the terminal head while the fixture supplied only fake dense, expert and mixer dependencies. The import guard blocked ttnn. Extend that CPU fixture to cover the head and assert every deployed vocabulary setting.

1797679812 (.0339 h), seed 1M. KV phase plus TP packets 8.0327 ms unmarked, 70.740% of 5.6823 ms floor. Marked 8.0356, .0029 ms overhead. Matched all 31360 forward and 31360 autoregressive expert IDs against 1797646932 on both traces. Versus that control, .2403 ms saved of which .2366 in DSA. TP packets alone previously saved .0205 marked, so combined result agrees with isolated forecast .222+.0205. 1797678910 on real captures showed no speed win. Estimate .085 h to repeat the actual 1048064 prefix and carry checks from 1797675877 with only KV phase changed.

409+8 tests passed with the head fixture. First commit hook stopped when an ignored Python file under .work/proj-long10/base/prefill/__pycache__/bins disappeared during the repository-wide scan. No broken Python links remained on inspection. Keep scratch paths stable and rerun the same hook.

1797679935 (.0042 h), B1 routed precision 3 at 5/27/66 and positions 0/17/235/511, exact local and FP32 decisions in all 12. Max relative error .006149 routed output and .002507 layer output. Isolated profiled median 161.99 µs, L1 margin ≥366464. Measure the accuracy change at full sequence lengths.

2a0a886216d passed all checks after the file scan completed. Vocabulary trial queued. 1797679950 (.0317 h) T4096 half-panel expert transfers, all snapshots exact against all_late2. L5/L27 half-peer-base 7313.314/6773.143 µs. Pull and receive together saved 96.707/51.025 µs. Pulse saved 90.796/83.808. Expect 2.44 ms across the model if representative. Compare within all 28 layers (.06 h).

### SWE concurrency bounds

Estimate .07 h CPU. For 1797655417, 168347 of 214901 accounted decode steps at 9–12 active slots. B16 bypass at 12 suggests ~32 s saved over those steps. The current release candidate uses 13 workers on the larger context pool. Check remaining benefit of further specializing 12 slots. Separately price a two-token verification step. A history-only n-gram predictor can only improve latency if its fraction of successful verifications pays for the extra work. Compare against measured 2/1 and 16/8 batch ratios and count only matches usable on nonoverlapping steps. Do this before designing a kernel.

1797680065 (.0411 h), all 504 layer checks passed, B1 through B16 and T128/4096, minimum decode PCC .9999626. 1797680213 (.0269 h), idle bins and 24-page lead, all eight recorded P811008 queries reproduced. Versus 1797652907 the scan improved .109 µs/query, postprocessing .044, instrumented span .111, but the full interval increased .261 µs. No standalone gain.

History-only forecasts took .012 h plus .014 h for integration review. Look back through up to 64 occurrences of the preceding token for the longest matching suffix (1–16 tokens), most recent tie break. Draft one, advance by two only on a match. Price each attempt as B2 instead of B1 and charge nothing for proposal, rollback or waiting. In the three 128-in/128-out trials of 1797671216 (381 post-prefill steps), best minimum match length four, 47/49 attempted continuations matched. Proxy saving (47 − 49 × (9.8962/6.0954 − 1))/381 = 4.32%. All 13 single-user prompts, 407/428 on 1651 tokens, 8.49%. These prompts reuse the same 512-token source. SWE 1797655417, 2116 calls, 2035704 post-prefill tokens. At four, 222283/317255 matches, proxy saving .18% at 32K using B2/B1 10.5526/6.2474. At eight 118469/140222, 1.07%. Independent optimistic single-row projections only. Even one proposal for every user would exceed the 16-row trace at nine users. No proposed change to the server. The plugin SPEC_DECODE_CONTRACT requires consecutive verification and acceptance, forbids logit_bias and restricts min_p. Device ID verification would also lose logprobs. Keep existing API coverage and ordinary async overlap.

### GDP progress and normalization

Rechecked 1797669939 lag and X24. Earlier W2 release is hidden by ~7–10 µs of previous sends and 19–29 µs to the heartbeat. Instead issue to whichever of the two links has space while keeping independent FIFO order, persistent headers and existing barriers. Sender active ~41 µs worst rank vs 28 best. Recovering 60% of spread could permit .16 ms/layer before W1 limits it. Separately fold entry normalization and residual gains, rounding both products before the sum. Estimate .9 h design and checks, .06 h integration and .14 h board. CPU evidence includes 66 synthetic Blackhole objects with 21 unchanged controls, 1296 sender trials, 720 unmodified and 1680 opt-in rank layouts and 1216 paired-mode cases. Static standard X24 shadow and first BF16 layer audit 737280 B per worker leaving 12544 at 1M, no extra activation buffers.

ea241852e62 CPU checks 409+8 passed. GDP supplementary testing took .367 agent h of 1.05 estimated. 3670016 bitwise arithmetic checks included 22333 FMA-sensitive values. 120 complete randomized four-rank schedules, 25406400 events and 60 deliberate omissions caught. 78 synthetic Blackhole objects including 27 identical disabled pairs.

1797680311, T4096. Triple queues matched all 26 snapshots. At L5/27 the three wins in µs against 7288.555/6756.945 were 31.829/−99.179 (same), −159.260/−333.375 (ahead), 13.881/−157.880 (high). Drop all three. 1797680427 routed precision 7 vs 1797679935 precision 3. Same 12/12 selected IDs. 161.99→164.09 µs. Maximum routed error .006149→.005126 and layer .002507→.001981. 1797680440, three relay credits with idle bins and 24-page score lead, 35 exact snapshots and seven caches. All seven prefix timings improved versus one credit, projected 2.099 s at 32K–1M. Since lead alone lost 1.778 s, separate it before deployment (.04 h device).

### Prompt entry and TP exits inside the rolling DSA program

1797648181 P811008 W1 and entry 462.268 µs, W2 and TP 491.497 µs and scan 7213.142 vs 7293.907 µs overlapped. Forecast saving 4.79 s gross less 1.64 contention and .38 short prefixes, 2.77 s at 1M. Design and simulation .25 agent h vs .90 planned, integration .04 h, .05 h device estimate. Use 11 programs instead of 19, +3 MiB temporary. In scan i put entry i+1 on six spare cores and exit i−2 on the two query senders after exchange, with an extra dense-path barrier. First W1 and last W2 standalone. Two banks of eight BF16 rows per link, two fragments from three peers plus local credit, release only after DMA. 9024 rank programs, 192 cooperative skew replays (1179648 fragments, 24576 barriers and 2359296 rank tiles), 32 FIFO simulations, 15 synthetic Blackhole builds, disabled sender unchanged. Peak CB bytes 739328 scan, 735232 entry and 471040 sender. Require all existing row counts, caches, projections and both dense and sparse prefixes.

### Conversation decode headroom

Partial batches. At 13 workers the measured inactive-row bypass projects 4622.96→4593.71 s for 24 SWE orders. Even another .74 ms saved at B12 scaled by missing rows would yield 4513.57 s. GDP already skips inactive state work, active pairs need a solve, attention still has a longest query, 12 still uses two panels of eight or a tile of 16. Four dense blocks could save at most .089 ms. No dedicated B12 trace for now (.07 h estimate, .025 h investigation).

Measured workload replay (1797655417, 100 tasks, 2116 admitted calls, five terminal rejects counted separately), 16 shuffle orders, 245760 context, 983040 usable tokens, inline restore, observed service fit and .188 ms per four missing rows above eight. Wall estimates in seconds. At 13/14 workers 4592.90/4464.95 with 0/2 preempting runs. Adding 8% prompt and output gives 4998.68/5032.59 and 2/4. The vLLM watermark alone misses the first admission while TTScheduler hides active decodes, same 2/4 at 49152 tokens. Including those decodes, 49152 reserve projects 4592.86/4457.68 at recorded lengths and 4995.33/5037.92 with growth, all zero preemptions, versus 5325.55 and 6117.47 with growth and 15/16 workers. 24576 also avoided preemptions in these samples. Choose 49152 as margin against uneven growth, capping it by remaining output page demand on admitted rows so short bounded replies still fit. No changes to the scheduler outside this model. Keep 13 for growth risk until pressure tests. Estimate .09 h code, .08 h board.

3d87499e6e3, 410+8 CPU checks passed. Two follow-up speed estimates to prioritize further work once the current schedule comparisons finish. T128 routed experts 1.3 agent h, target ≥3 ms off full TTFT. B16 expert decode 1.35 agent h, target ≥.5 ms off the 19.674 ms step. Require a bound before kernel work.

1797680600 (.0386 h) full GDP, 512 limit. Fixed short/long/agent means .0018595/.0021763/.0018685 and p95 .0050993/.0050509/.0071356 pass. Tool control .0027892/.0130998 fails p95 despite 128/128 top-1. Stagger-0 truncated to 512 of 514 .20687/.84898. No tool-reply, not a six-case validation. 1797680740 (.0411 h) BF16 head, six full spans, strict check failed. Short KL .0011882/.0035349, 98.870%, long .0019914/.0042835 98.548%, agent .0022346/.0080225 99.023% pass. Control .0050070/.0265888 98.438% fails, reply .0019498/.0095315 98.333% passes, stagger-0 .2402494/1.4812604 89.300% fails. Keep investigating.

0941429e85e passed 414+8 CPU checks. Reserve logic .046 h host vs .09 estimated. 1797680888, .1325 h device. All 45 stagger, solo and replay records, 76202 output IDs exact vs 1797653528, including 53792 cache hits. 138127 prompt tokens computed, 44 saved snapshots, none skipped, peak 16, 0/49144 host decode and 0/45 host first tokens. Sum of request intervals (overlap included) 789.726→785.381 s. This confirms the prefix-inline path, before adding admission headroom. Both precision diagnostics still count as failures.

### Longer relay queues in existing decode scratch

At P811008 on 1797679166 the 8.423 µs/query mesh index comprises 1.467 direct, 5.872 shared and 1.084 overhead (parts and total independently averaged). HiFi4 32×32×128 floor ~256 cycles per page for Q8 × four heads, 1.57 µs/query shared before screening. Repriced the chain event model on 1024 proxy queries (eight layers, 32 total timing and hit scenarios per tile cost). At 390/504/695 cycles per page the shared interval projections for five single-block credits are 4.251/4.233/4.916 µs, three credits of two blocks 4.228/4.217/4.913, two credits of three 4.260/4.247/4.932, five credits of three 4.044/4.040/4.837. The compact six-block variant saved at most .023 in these means. Drop it. Full projected gain .08–.21 µs at 811K, roughly .4–1.0 s for 32K to 1M with linear scaling, prior paired 2.099 s included a different score lead.

1797675877 minimum free 749824 B with all decode bindings, 256 B worst margin across the prefill traces, 10496 B on the 739328 B index scan. Adding 131072 B CB20 for the deeper rings cannot fit. Instead map 15×8192 bytes per core in the 80 BF16 page sharded workspace that passes immutable weights between adjacent programs in decode. A decode trace and a 512-row scan use separate invocations on the same ordered queue. No weight staging survives the final head. The pilot and suffix stay in the original allocation. All payload publication fences, peer notifications, credit intervals, table refresh, final read barriers and arithmetic stay unchanged. Estimated .12 h design, .12 h integration and .15 h device. Initial model and source investigation .074 h.

1797681366 (.0166 h) T2048 expert trial, all 20 layer/variant snapshots exact. L5 and L27 control 5484.340/5465.154 µs, medium_lead 4496.952/4128.384. Project 32.54 ms less over 28 blocks. Verify integrated traces including replica, gate and stream controls. Estimate .075 h board. 414+8 tests on preceding commit.

047b04a70ae 414+8 passed, 160 CPU program descriptor comparisons using the model's shim stubs. Integrated workspace at CB58, 122880 of 163840 B on 102 readers and loaders per rank. Unchanged static CBs and semaphore sets. Integration and review .049 h vs .12 estimated. Device test queued.

1797681427 (.0126 h), 7680-entry extended scan verified 30 windows plus six caches with no layout change to KV. P0/28672/32768/81920/196608/241664 took 10.829/23.530/25.460/29.869/37.844/38.879 ms per 4096 rows. Full-pool HTTP comparison with 1797672700 queued.

1797681472 (.0297 h), eight-slot chain, 8/8 exact head and ordered-ID captures. At P811008 compared to 1797671809 the shared phase increased 5.523→13.579 µs/query, mesh index 8.444→16.483, host 13.887→20.587. Loader data over 48 streams show why. The feeder fell from .861 to .022 and payload 1.894→1.099, but waiting on the first reader's credits rose 1.657→11.451 µs/query. Reader issue cost including blocking rose 4.244→11.888. Drop the long chain. Keep the queued shorter version as a comparison against the original two-page score lead.

1797681580 (.0436 h). Fused-window selector compared to local with rank window and skew. Exact at 35 row sets and seven caches. Losses at all seven prefixes, 476–1382 µs/layer. Projected loss 1.609 s. Drop this option. Reporting while the last prefix was still running correctly failed for missing timing, then passed after exit.

Single-chunk scheduling .022 h of .05. Simulate B16 T4096, 127 remaining steps, .397 s prompt and measured 6.10/9.9/12.28/15.93/19.68 ms by bucket. The two groups of eight project 4.528 s mean TTFT, 3.389 s mean generation time and 10.659 s wall. Annealed insertion counts under constraints on last-start, active and wall time found 4.478/3.389/10.602 at best. Bound seen ~1.1% TTFT, .5% wall, no meaningful generation gain. Keep uniform within-group steps instead of tuning this queue to one length.

### Distributed expert terms and concurrent shared reads

Observed 1797666975 and 1797668425. W2 readers consume 24×20480 B on one hot source per row (11.38 µs injection at 43.2 GB/s). Rotate storage across 10 of 16 lanes by term and release whole or half rows, still consume in original order. Event model on 1120 feedback layer rows in 1797677696 estimated 5–9 µs/layer net, .14–.25 ms per decode. Also move shared W2 and/or expansion reads to idle BRISCs after X. Current split 20.45 MB NoC1 and 4.72 MB NoC0 before routed reads. Possible ~12 µs/layer more against 53 µs floor at 475 GB/s. 1.35 agent h estimate design, .04 h integration, .12 h board. 21384 synthetic programs, 702720 or 702848 B static, 64 Blackhole object builds with 10 identical controls, 15 invalid CLI cases rejected. ASan/UBSan simulations of 256 producer schedules, 4096 masks, 2359296 notifications and 264145920 stripes. Require exact rank outputs, routing, token IDs and full-step gain.

326c9d7203d 415+8 passed. Isolated B16 weight and activation moves queued with an all-model paired comparison conditional on success. 1797681737 (.0028 h), synthetic resident four-head index scan A/B/C/B/A with all query low bits zero. HiFi4/3/2/3/4 682.20/609.35/535.17/609.63/688.07 cycles per page and 4.106/3.667/3.221/3.669/4.141 µs/query projected P811008. Packets exact on all four ranks on these common products, relative error .000324. No change to real scores. The actual query LSB matters for the selected set (EXPERIMENTS_05.md 05:43), and twin PACK at full fidelity already measured 386.46 cycles.

1797681748 .0495 h with --prompt-precision compute, BF16 residual storage. Restored and cold logits match on all six. Short/32768/agent mean KL .0014376/.0024084/.0021266, p95 .0043490/.0063975/.0086713, top-1 99.435/98.340/98.438%. Tool reply .0019856/.0092297 and 98.056% passes. Strict report failed tool-control (.0044472/.0218244, 96.875%) and clipped history (.2215366/.8627177, 89.689%). Insufficient as a fix.

### Keep T128 latent and products on chip

Initial bound 1797673660. 30.472 ms expert total and 172 repeated groups, perfect reuse alone <.55 ms. 431→475 GB/s alone ~1.90 ms. Need to recover ≥39.5 µs/layer beyond that for 3 ms. Model predicts 3.23 ms at 55 µs startup saving and 470 GB/s, 1.98 at 40 and 450. Retain packed latent rows on the W2 workers in CB28, send ordered products directly to eight sum workers through CB1. Saves 3.93 MB/chip and 10240 DRAM writes. Trim live activation faces (113.8→77 MB with original packet count or 41.5 MB with 1.88× packets). Keep old schedule assumptions for all controls. Design budget 1.3 agent h, .05 integration and .11 board. CPU 76 synthetic data movement objects, 208+1018 legacy snapshots unchanged, seven groups of 47 schedules, four negative probes. 743808 B per marked worker at peak.

e16ef97935b passed 416+8 tests. T128 latent path trial queued. 1797681927 (.0197 h), original 1M profile T4096 prompt .435887 s, 18.265% FPU, single sample. B1 trace allocated 58400768 B of 96010240 B, DRAM free 482220032 B per rank. T512 dense layout 11, 17 static CBs, high water 749568 B, minimum remaining L1 320 B. The 149 KiB kernel ring is unchanged.

1797681998 (.0056 h) L2 marked GDP at T4096, mode 59957577149168189435, 3914.112 µs, 737280 B static. All five comparisons exact, 9437184 native shadow entries identical. FP32 normalized/update/residual relative deviations .002356/.004972/.002357. Rank 2 last entry W1 scan W2 output at 3377.9/3433.4/3516.4/3641.0/3723.6 µs. 1797682019 (.0072 h) layer 5 T384, implicit first and spare KV. Eight out of eight exact outputs and IDs. P11904/11905/16384/19584/19585/24576/32384/32385 took 1.043/0.983/1.191/1.238/1.257/1.305/1.555/2.823 ms including readback. Crossing 32768 cost 1.268 ms in this path.

### Reuse the address of dense W2 output storage

The dense W2 input is always read remotely. On those 32 workers, CB52 is only a base address for 32 W1 workers, but reserves 3 × 16 BF16 tiles alongside six output tiles in CB16. Alias the six output tiles with an independent CB52 pointer before allocating weights on the two grids. The 32 helpers and 32 W1 workers still have 3 × 16 tiles. All three regions start at the same address. Peak total then falls from (288 + 24 + 48 + 6) × 2048 to (288 + 24 + 48) × 2048 = 737280 B (12288 B saved). DSA at 739328 B then sets the expected whole-model peak. No expected speed change. Estimate .04 h integration and .05 h validation. Test both packet schedules, including trace replay and ordered comparisons at all four dense layers.

The first CPU validation of the flag stopped before any device job. The generic option forwarder emits --no-dense-alias for an explicit false, which store_true did not parse (119 test errors including a dependent mock). Use BooleanOptionalAction with the same default behavior as the other switches and test both spellings.

### Sequential long teacher replay progress

The 1797682045 restored and cold 33,811-token agent teacher matched (512 scored, KL .002291/.008177). The independent token-at-a-time history then made no visible progress for 200 s and hit the idle watchdog at 12:12:19, SIGKILL 12:12:28 and automatic QB2 reset. No replay comparison from this attempt (.084 h). At 6.25 ms × 34k, over 212 s of silent work is expected even before readback. Print progress after each completed 1,024 actual replay tokens to distinguish lack of logging from a stall. Keep both watchdogs, observations and bitwise checks unchanged. Estimate .025 h engineering + .10 h board. The preceding dense alias candidate passed 417 + 8 CPU tests and is queued for exactness and capacity checks.

1797682451, .0039 h, resumed after automatic reset at 12:14:11 UTC. Existing direct and compact T384 forced ties checked against full selection, every ID and output head equal. 3be516c1b98 passed 417 + 8 CPU tests. Replay progress implementation and validation .027 h, requeued.

### Direct parallel selection through 49,152

Estimate .22 agent h, .03 board h. 1797682019 one-token crossing of 32768 costs 1.268 ms/window. Four ranks compute in parallel, an affected full 4096 prompt has 10 T384 windows per DSA layer. SWE100 1797655417 steps.jsonl has 465 prefill steps ending in (32768,49152], 955365 tokens, 190.63 s. With 8 such windows per 4096, proportional to these tokens alone, reclaiming 1 ms/window would save about 1.87 s per DSA layer across the run. Check measured gain vs control including unaligned crossings before deciding. No promise of gains near 1M, or on the standard <=32K sweep.

Reuse the dormant 160 KiB decode buffer (CB58), store a 96 KiB list of 16-bit tie positions plus the fourth raw 48 KiB row. SORT retains two rows, SUMS above the 8 KiB IQ at +16 KiB stores the third before the release barrier and IDS publication. CUTOFF holds original histograms, the full 192 KiB score vector and four histogram copies. No change to ranking, stable handling, synchronization or the number of static L1 pages. Restrict to full four-row groups on 384-row windows with four-way scatter. Partial groups above the old boundary retain compaction. CPU .work/wide12/host.py checks the extra alias, same static CBs, semaphore descriptors and defines on 120 mocked launches plus row, scratch and transfer bounds at 16,384 lengths.

Wide direct design and mocked validation .041 lead h, commit tests 417 + 8. First patch check for the independent rank trial incorrectly prepended model directory twice, fixed working directory and verified both patches from repository root.

1797682466 .0283 board h, P811008, exact all eight captures. Rank window with pilot lanes, pool and band cutoff against 1797679166. Direct part 1.467→1.110 µs/query, scan 7.350→7.078. Complete index instead rose 8.423→8.592 and complete attention host 12.574→13.020. Reject combination.

1797682568 .0344 board h, rolling 16 with fused window, rank, source order and relay skew. Exact at 28 row counts and four KV caches. Savings 2992/1344/2520/3015 µs per layer at P32768/262144/811008/1044480, estimate 4.328 s on that interval. Values compare with the same selector and table. Test the edge gains separately. The slower fused-window selector from 1797681580 remains excluded from release.

### Parallel expert selection at B16 and packet lengths for T128

Independent CPU development for the B16 split .40 agent h within a 1.35 h estimate, integration .025 h, device .1 h estimated. In 1797666975 start 3 L5/66 gate done 55.44/55.75 µs, latent 66.72/66.61, join 72.93/73.16. Even halving 17.5 µs after gate exposes only ~6.4 µs × 28 = .179 ms before overlap and synchronization. Divide 512 scored IDs across two movers, then stably merge the local tens. Preserve complete sigmoid and Q25 bias, tie by global ID. 15,552 descriptors, 40 kernel objects with 8 byte-identical controls, 110 recorded sigmoid rows and 98,304 adversarial/synthetic rows, 38,032 tied boundaries, 18,895,488 record words exact under sanitizers. Compare masks 0 and 9, repeat control and check full route feedback.

T128 extra .3–.5 agent h planned and .02 h board. At 15 groups of separation the actual planner captures 155 of 172 available repeats on 28 short FP32 routes, saving 213.3 MB/chip of weight reads. Gross .305–.493 ms bound across all 28 before planning. Also split the 21 × 4096 B payload into 2/4/8/16 KiB packets and test lane assignment. 806 sanitized plans, 12 delayed weight reader paths, three 56-actor transfers with four signal faults per case, 64 offline Blackhole DM builds, 226 T128 and 1018 T4096 prior layouts checked. Device comparisons keep the full tensor checks.

### B1 index and recurrent reduction measurements

1797682693 .0036 h is **B1** wide shared at positions 0/17/235/511, fast dual stripe unpack 3. 75/75 same comparisons, L5/27/66 162.045/162.294/162.019 µs. Retain as a precision option pending fixed teachers. 1797682706 .0042 h two-port GDP gains. At L70/36/7 without replicas 67.146/67.201/67.260 and with replicas 64.207/63.777/64.005 µs. Bitwise control snapshots passed in all 24 cases. Both timed variants have the parallel reduction, so these differences measure replicas only. The isolated floor for the helper's TP/residual bytes is .5215 µs vs 4.3253 µs measured serial stage on 1797674242. No more than .122 ms/step possible from the 32 layers. Check no helper vs one and two ports, then tune offset with the identical routed outputs.

1797682721 .0042 h. Concurrent B1 key/query index reads L5, VC0. Checked all ordered IDs and KV writes for each mode. At C32768 serial 130.774 µs, overlapping 16 KiB packets 116.078 and 4 KiB with 0/32/64 early W2 tiles 117.164/116.284/116.513. At C2048 102.418→93.414, 93.821/93.808/93.999. At C2047 93.103→92.331, 92.944/92.500/93.376. Upper estimate .118 ms across eight DSA layers at C32768. Test complete uninstrumented sampled step with the expert reads live. Allow .08 h for two six-way integrated probes plus .02 h analysis.

8946b8e5d36. Expert schedule integration .037 h, 418 + 8 CPU checks. Both isolated comparisons and their dependent full replays are queued. 1797682737, .0364 board h, combined standard optimizations on the conversation pool with inline restores and wave64. All 1408 restored and cold logit vectors equal accepted 1797653163. On scored positions short n354 mean/p95 KL .001265/.003938, top-1 98.87%. C32768 n482 .002027/.004116, 98.13%. Agent n512 .002291/.008177, 99.02%. Lowest measured L1 margin 28,032 B. Aggregate checks pass. Agent 33920–34047 mean .003271, p95 .009437, 97.66% remains the highest mean of its full buckets.

1797682868 .0467 h. The report script rejected the incomplete run while the last timing was still in flight. Completed with 35 exact row checks plus seven caches. Compared with MATH blend the alternative lost 1689/2324 µs on P811008/1044480, estimated loss 1.6385 s at 1M. Retain MATH blend.

### Standard worker allocation during seeded decode

Estimated .07 lead h and .10 board h. No kernel change or predicted speedup. Existing decode-one sizes the worker for one request, standard decode sizes the worker for sixteen but shrinks both page tables and DRAM to the measured length plus step and padding allowance. New pool-b1 and pool-b16 retain an active batch of 1 or 16 with the standard sixteen-way placement, GDP state slots, 589312 usable KV tokens plus 16 page guards, width 2304 and server weights. Enforce both context and physical page limits. Use these for the primary single and multi-user decode numbers upon validation. Existing comparisons and aux replays remain available. Seeding the additional physical rows changes random draws for subsequent layers. Do not use a different arena size as an exact-ID control. The within-run instrumented and plain variants share identical cache contents. HTTP remains the measure of time under scheduling, including the other traced batch buckets.

7cffc7d200e. Full-pool harness changes took .048 h through validation. 419 + 8 CPU tests passed. C4 pool probes queued. For long-index throughput, independent CPU kernel study started 12:28 UTC, estimate 1.5–2.5 h. Target the largest remaining synchronized stage, 155.37 s DSA vs 8.95 s of useful math on 1797633366. Retain exact ordering.

### Results through 12:26 UTC

- 1797683037 .0047 board h. Pack rounding both paths on L0,32,70. All normalized, projected and convolution history values matched across B1, B16, T512. B16 vs B1 matched later fields too. The chunked recurrence still differs from sequential. T512 state relative deviations .000324/.000293/.000322 vs B1 and residual .002538/.001393/.001306. T512 residual vs FP32 .003025/.002529/.002407, B1 .002966/.002523/.002377. Rounding alone leaves those differences.
- 1797683054 .0031 h. Four groups each, exact sampler token and position checks. Score-first with page rotation and 64-value region on B1/B4/B8 short 21.104/37.459/65.917 → 18.214/28.181/46.836 µs and agent 19.155/35.053/56.163 → 16.055/25.245/40.797 against .512/2.048/4.096 floors. Region 128 faster on prior B16 trials. Compare both via integrated trace, penalties and eager checks, .13 h estimated.
- 1797683066 .0081 and 1797683111 .0053 h. The whole-network comparison parser found no records on the two isolated layers. Read the fused prompt timings associated with verified snapshots. All 22 + 24 snapshots exact. Dot-five-all 1545.132/926.814 µs L5/27, local-split 1503.629/892.325. Switching W1 gate placement loses over 49 µs on both. Second trial 1542.625/926.249, split-rows56 1501.776/889.160 and split-rows32 1502.928/888.262. Estimated 1.06 ms across all 28, compare both and local delivery via adapter. Achievable lead is smaller if the expert counts at those other layers are lower.
- 1797683095 .0017 and 1797683102 .0025 h. Dense L1/3/69/71. Wide hidden 94.841/94.973/94.825/94.836 µs, traced outputs pass. Wider TP separately 99.937/100.122/100.104/99.994 µs, traced outputs pass. Compare with the original only at equal precision budgets.

### Independent CPU precision follow-up

3.99 agent h total for accuracy_root5 including 2.35 h of 2.5 estimated for extension. Reconstructed 134217728 agent logits bitwise at 33811 and read back 40 layer files. Matched tool-control and reply gate in 17/44 common cases and every scored bucket in seven. Inverse widening GDP alone in the ideal model .001929/.007851 and .001176/.005623 respectively. Four-rank projection simulation (exact checkpoint, FP32 residual and output head, ten-bit normalized input, binary16 W1 and rank results, BF16 beta/decay) .001846/.008930/98.44% and .001163/.005653/98.61%, vs .003816/.019295 and .001236/.006754 at seven-bit cuts. Do not infer measured TT behavior from the surrogate. Paired DSA trial corrected for CPU GEMM grouping differences on the common prefix. No prompt state, ID or weight drift after sharing. Scaled half DSA TP only improves 720 reply .001820/.008990 → .001682/.007817 but fails to generalize to the other histories. Leave off. On stagger-0 even ideal 15-fraction-bit non-router projections had 403 continuation routing changes, .008745/.007278. At 18 bits all routes match and 512 mean/p95 KL 5.76e−10/1.86e−9, 100%. This is diagnostic, the repetitive history remains outside bounds.

1797683131 .0689 board h. Extended C245248 482 scored of 512, mean KL .00261485 p95 .00846644 top-1 97.303%, cold and restored equal. Remapped through all lanes of B2/4/8/9/16 active, 2560/2560 complete logit vectors bitwise equal to solo at positions 245248 through 245759. BF16 pool (983552 total slots), B16 trace allocated 86679552 B, 25321472 free, 730716160 DRAM free/chip. This validates the original extended settings. The combined extended candidate has a separate test.

### Start B16 expert reads using first selector result

CPU design and verification .64 agent h within 1.35 h for this stream, .03 h integration and .12 h board estimated. First eight users receive gate results on completion of tile 1. Selector 0 sends its top three IDs in one 32-bit atomic. After both gate tiles drain, prefetch the first three cold experts into the high cache slots while waiting for the remaining selectors and latent join. No early credit to compute. One cold read of expert 0 on inactive row 0. At most 8.1 µs DRAM for three reads, expected 3–6 µs per layer or .084–.168 ms per active B16 step. Test normal and tagged with ordinary and bisected selection. 48 offline BH objects including 12 byte-identical control pairs. 6912 descriptor programs. All 65536 masks, 2240 recorded routes, 65536 randomized coordinator schedules. Identical 32,532,480 credits, 54,062,146 ordered requests and 98,414 ranking inputs. No added CBs or semaphores.

334d88e02d4. Lead implementation and related CPU probes .77 agent h for all four B16 candidates vs 1.35 estimated. Integration .033 lead h through 420+8 checks. A subsequent audit found an inadmissible combination if transfer bit 8 were enabled manually with untiled tails and no split expansion. 24 CB5 pages cannot accommodate 72 posted pages in that configuration, which would stall. Add a pre-launch assertion. All scheduled probe descriptors use tiled output.

1797683379 .0442 board h. Compared output bytes on every rank for all 28 expert layers, T4096. Two front_peer totals 193.152/192.684 ms. Tiler_single 192.429, paired mean saving extrapolated over these 28 layers .488 ± 1.063 ms (descriptive 95% t interval across layers, not independent prompt trials), 16 wins. Tiler_pair 192.907, up2 192.991, far 193.026, ahead 194.476, full 202.581. Retain front_peer pending end-to-end data.

1797683538 .0022 h. Unmodified IEEE half arithmetic probe failed the original strict equality assertions. All four chips agreed. Of 8192 ordinary values, 64 BF16 and 343 native half pack differences vs torch round-to-nearest-even. Replaying the same seeded operands on CPU, adding half an ulp then truncating reproduces both counts and relative norms .00018337629/.00004809464. With torch-packed IEEE half operands, truncating the first input from ten to nine fraction bits reproduces 3336 convolution differences and .00025375769 relative norm. Explicitly overriding pack source with Float16_b is wrong (7973 mismatches, .999036 relative). Subnormal sweep native lost all 7168 nonzero values below the smallest normal. Keep all checks, including original unmodified mode. Probe two new implementations with SFPU nearest-even before pack. Reverse operand order so the BF16-derived tap occupies the shorter input or use SFPU multiply directly. Estimate .10 lead h and .012 h device. Do not promote either without normal-case exactness and model qualification. Subnormal flushing needs separate analysis. Offline compiler .work/half12/bh built all 27 TRISC objects using the device job's CB formats.

1797683547, full GDP BF16 W1 with scaled TP, L0/34/70 98.078/98.066/98.074 µs, checked compact snapshots. 1797683556 B16 C245759 return modes 0/7/15 at L5 took 1039.519/1027.726/1023.541 µs. KV and index writes verified on 16 lanes. 1797683601 early QK 2 without/with replicas L70 68.868/62.521, L36 68.723/62.457 and L7 68.756/62.574 µs. 1797683612 three-slot chain P811008 exact heads and rank-local IDs, shared scan 9.585 µs vs 5.523 in 1797671809 and 13.579 on eight-slot chain. Host 15.941 vs 13.887. Discard.

1797683699 .0203 h marked sparse expert wave launch C32768. Baseline 6.2431/6.2441 ms. Original32 6.2020, column24/32/40/48 6.1875/6.1884/6.1867/6.1788 ms. Best 75.585% of 4.6702 ms DRAM bound. 8400 expert IDs identical in each feedback and forward comparison. Allow .03 h for unmarked repeat.

8124ffa260d 420 + 8 CPU checks. Midpoint correction probes took .086 h through hooks. 1797683773 .0164 h first paired_late_unmarked replay failed loading a recorded route path with the checkout prepended twice. That reference also had 30 steps against 112 requested. Correct to the accepted 112-step trajectory 1797674242/unmarked. Found another pair (index_lead_unmarked and parallel_gains_unmarked) still queued with 50 steps against 30. With the system Python's pidfd support (absent in python_env), verified my waiting command and its shell, PID, ownership, exact command, pending lock at queue position >30 and no device child. Retired only that unstarted pair before lock acquisition, scheduled 112 steps with the same accepted reference. Preflight both trajectories across all measured contexts by path and dimensions before mesh allocation. All eight queued comparisons with saved reference routes passed this preflight at 12:39:37. Original exact per-step checks remain mandatory. Estimate .02 h implementation and .08 device h. Two rotated sampler region 128 checks were queued via separate command lists. Treat the second as a repeat.

### Balance expert transfer traffic on the two networks

B16 lane variant estimated 8.6 µs/layer for 385→450 GB/s when a projection streams alone, falling to 2.9 µs at 2% aggregate loss. Move one W1/W2 stripe pair per bank across physical NoCs, and optionally reverse odd banks, retaining 768 tiles total in both directions. Same compiled programs with new disjoint placements. Validated 6912 synthetic rank descriptors, 24 layouts, 19 invalid inputs. Included in the .77 agent h noted above. Estimate .12 board h.

T128 pulse study estimated .3–.5 agent h and .04 board h. Keep first gate reads on the original route and move only nongate traffic on the busiest banks. Target 9.7→9.0 µs per group or 1.49 ms across 28 layers at 76 groups. Also test earlier eight-row release and exact routing shortcut. 72 offline DM builds, 244 prior short and 1018 long layouts unchanged. 806 plans ×4, 122880 exact Q25 rows, 188 complete transfers between 56 actors, 8144 delayed pulls and 48 intentional missing signals verified.

### Candidate C4 through HTTP and cold prompt controls

1797683832 (.0571 h) on 334d88e02d with the full standard pool, front_peer, dot-five-all, staggered input, dense depth 18, folded route reads, packed mixed prompts, tiled up, join first, finish burst, cold finish and cohort decode. 93/93 returned strings match 1797647996 for the same prompts and seeds. That earlier checkpoint did not retain token IDs. The table reports means across all repeats. Zero of 4346 timed steps sampled on host. Earlier medians for B16 T128 were 276.011 ms and 55.96 t/s/user. B1 T128 mean improves by 6.77 t/s and 2.145 ms. B16 T32768 users see 160.12 t/s after admission because requests complete mostly one at a time. Time to first token and wall throughput still reflect queueing. B1 prompt unions are replays from 1797625205 checked by input digest and recomputed from recorded traces, so the earliest two TTFT floors are estimates for this candidate.

### HTTP job 1797683832-334d88e02d

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 48.186 | 25.945 | 53.84% | 5.8882 | 4.5084 | 76.57% | 169.831 | 169.831 | 160.788 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 258.216 | 44.088 | 17.07% | 6.0927 | 4.5473 | 74.64% | 164.130 | 164.130 | 124.022 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 395.464 | 84.171 | 21.28% | 6.0976 | 4.5555 | 74.71% | 163.998 | 163.998 | 109.405 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 802.562 | 164.506 | 20.50% | 6.1156 | 4.5719 | 74.76% | 163.517 | 163.517 | 81.047 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3452.857 | 651.260 | 18.86% | 6.1709 | 4.6702 | 75.68% | 162.052 | 162.052 | 30.212 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 274.858 | 20.265 | 7.37% | 17.8975 | 12.3560 | 69.04% | 55.874 | 893.621 | 803.466 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4560.902 | 676.002 | 14.82% | 26.9918 | 8.4529 | 31.32% | 37.048 | 196.747 | 190.533 | 0/282 | 0/16 |
| 16 | 32768 | 128 | 1 | 35330.023 | 5494.865 | 15.55% | 6.2454 | 4.6705 | 74.78% | 160.117 | 31.569 | 30.143 | 0/2032 | 0/16 |

T128 expert unions across layers were 6680, 6449, 6480.
The 128/128 point meets **COMPLETE**, with 90.29% of the BF16 decode ceiling (188.095 tokens/s) and 0.567× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11448, 11465, 11542.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797683832-334d88e02d.
Preemptions 0, recomputed prompt tokens 0.


1797684038 (.0233 h) front_mix16 and tail16-third control, standard 16-user pool. Cold T128/4096/32768 .044637/.408389/3.578904 s, 5.48/19.49/18.07% FPU. Last 4096 rows with 28672 cached took .471968 s. 1797684123 (.0023 h) wide GDP decode input, L0/34/70 each passed four positions 0/17/235/511 with zero differing bytes against compact, 92.345/92.272/92.390 µs.

Column waves launcher (.04 h estimate, .021 h implementation) exposes 24/32/40/48 first-wave pages only with the tested 48k sparse delay. Upper estimate .065 ms from marked trial. Still off until the unmarked comparison and integrated checks.

T128 planes experiment after pulse (.35 agent h estimated, .05 board h). Move selected low-plane expert traffic from weight workers to activation workers after the initial five groups. Estimated 0–1.3 ms at 460 GB/s. 75 offline builds, 262 short and 1018 long snapshots, 953 worker bodies and 2016 mappings preserved. 112 actors, 47 plans and five dropped signals per candidate tested the new handoff.

### Native exponent history with corrected projection rounding

423 + 8 CPU checks on a36d1a3625f. Reuse the 10-fraction-bit SFPU nearest-even operation on each active W1 destination tile before binary16 packing. Swap convolution operands, retaining ten significant fraction bits of the W1 signal while multiplying by an exact BF16 tap. Checkpoint bounds and exponent rescaling unchanged. No weight, tensor or packet growth. Expected precision gain conditional on the normal probe in both directions. Tiny binary16 inputs can still flush, so the model also needs direct validation. Expect an added 32 vectors per projection tile, about 0.15–0.30 µs per tile at 6–12 instructions per vector and 1.35 GHz, roughly 20–50 µs across 32 GDP layers at 4–5 W1 tiles apiece in decode before overlap. Estimate .12 h CPU. 72 Blackhole builds passed in 24 pack/math/unpack triplets, including cached, unpaired, short, B1, B16 and the paired history reader. Off by default.

1797684131 (.0247 h) twin-pack on recorded 811008, eight layers, all heads and rank-local IDs exact versus single-sender full selection. 6.9617 ms per 512 rows including index readback. Mesh last index arrivals 4.502–5.391 ms dominate. 1797684248 (.0386 h), paired direct rank windows T4096 split at 512, 35 exact update, residual and normalized comparisons across seven prefixes 32768–1044480. Continue long-window checks.

1797684220 (.0076 h) B16 sender releases L70 and L36 with exact controls and unchanged inactive lanes. Staging (2) 100.103/100.119 µs vs 101.322/101.543 before and 101.693/101.469 after. Direct (1) 100.972/101.113, gather (3) 100.492/100.698. Push (4) 110.481/110.523 and replicate (5) 114.175/114.595 lose. Projected .045 ms gain per step, test unmarked against the 40-step route snapshot.

### Standard B1 overlap and prompt controls

fd287a2b029, 423+8 CPU passed. History rounding implementation took .060 h through commit. Trial conditional on the strict native controls. The later comparison of 1797683832 with the prior ID-retaining 1797678111 matched 11904/11904 sampled tokens over 93 requests. The planned expert study for 4096-row chunks targets another 10 ms over 193 ms against 42.71 ms useful matmul floor, 2.4 agent h estimated.

1797684387 (.0397 h) 173 KiB configuration ring costs .0204 ms in unmarked sampled B1 at 32768, 6.2678 vs 6.2474 ms. At 4096 costs .0174 ms, 6.1128 vs 6.0954. Marked 6.2642/6.1116. All 31360 routes in each forward and feedback trial matched the respective inputs from 1797674242. GDP and DSA totals at 32768 1.870/1.083 ms, MoE 2.400 ms vs 2.385 previously. Keep 149 KiB.

Bring the sparse index lead into automatic dispatch for standard BF16 capacity only. Exposure estimate .118 ms using L5. Keep benchmark overrides strict, suppress lookahead for B2–B16 sharing the same module as B1, and test interactions with the 48-page two-wave expert transfer. Integration estimate .066 h. 63 CLI tests passed. An initial unittest invocation used the package-local report module prefix and failed import before tests, then used the standalone unittest module.

1797684531 (.005 h) GDP depth-eight short W1. L0 control 391.429/391.585 µs, prep 377.353, compact 368.541, fold 365.935, lag 366.029. L2 357.455/356.677, 317.283, 311.867, 310.008, 310.372. Five tensors identical across the 12 snapshots. Projected .0256 + 31×.0471 = 1.49 ms T128 saving from fold before any contention.

5015c0ec29b, 424 + 8 CPU checks. Integration .061 h. 1797684549 (.0322 h) multicast at T4096. All 28 snapshots matched exactly on L5 and L27. Controls bracket 7272–7310 / 6738 µs. Placement alone 7690/7025 or 7770/7072. Moving activation traffic to multicast increases time to 8030–8282 / 7812–8248 µs. Drop.

1797684666 (.0078 h) T128 folded recurrence, 81 dynamic windows on L0/2/70, all three state, history, live update and output comparisons exact, including count zero and changes of physical bucket. 1797684694 (.0314 h) standard mixed T128 dot-five-all, T4096 front_peer plus wave64_lag_compact_x24. Cold median 43.612/387.427/3413.816 ms, FPU 5.61/20.55/18.94%. Synchronized T128 measured GDP/attention/experts 13.407/3.184/31.955 ms. At T4096 115.889/65.130/192.485 ms. At T32768 933.057/838.355/1553.249 ms. Suffix 4096 at 28672 453.214 ms. The change from 1797684038 is −1.025/−20.962/−165.087 ms. The two TTFT speedups should not be added to that of 1797683832, which already has the expert schedules.

Dense causal attention investigation .025 h vs .05 h. Window groups of eight already fill 32 rows with four heads, and the key/value loads span the active prefix. Halving the group would double KV bytes per window with unchanged causal length and worker-pair critical path. Even eliminating 512 local 32-byte transposition reads at an estimated 10 cycles/issue and 43.2 GB/s delivery would yield at most ~.17 ms on the first five dense windows over eight layers. Focus on expert and GDP throughput.

1797684808 (.0056 h), routed precision 3 at B2/4/8/16, fp32 checks passed for L5/27/66, isolated smallest CB margin 67136 B. B16 times 602.552/494.975/490.418 µs. Need session accuracy.

### Prompt plane ownership

T128 carry experiment .35 agent h estimate, .050 device h. No numerical change. During steady state, the high plane accounts for 64.3% of the payload (60.1% including fixed startup). Move those packets to NoC1 after five groups. Compare with low planes, four KiB bursts and five-slot reuse with exact rank selection. Same 0–1.3 ms envelope as planes. All 20 options passed 112-actor simulation with 47 plans and five dropped-signal controls each. 165 synthetic offline builds, 392 bindings, 4480 worker maps, 1018 prior long and 280 short layouts passed.

### Resident index queries at long prefixes

f8fa8020760 passed 424 + 8 CPU tests. Resident-four integration estimate .05 h plus .1 h for recorded captures. At P811008, score each key page against four adjacent resident query groups on a single reader. Keep the existing six-shard mapping and all pilot and suffix boundaries. Over eight pages, each lane takes two key pages and sends three other groups their scores. Per page the key pulls fall from 8192 to 2048 B and the score incurs 1536 B remote + 512 B local transfers. At 43.2 GB/s each port needs at least 64 cycles. The model with loaders costing 560 cycles/page estimates 4.3–4.6 µs per query against 5.5–6.0 observed, or 4–7 s off 1M above P524288. The earlier 740-cycle loader could consume all of the improvement.

CPU study began 12:28:31 UTC with 1.5–2.5 agent h planned, .44 elapsed through first validation. Checked all starts 524288–1049088 on 96 workers by four TP ranks and three layouts. Cross-built five enabled and two disabled versions on both data movement and three compute processors. Disabled objects identical. 1080 synthetic layouts, 144 rolling assignments and 56265219 ordered synthetic score and ID pairs passed, including 36 simulations and three undefined-behavior sanitizer replays. The new path uses two additional worker semaphores and aliases the inactive data and table regions. Test the first full-score replay in isolation before any timing conclusions.

12:58 UTC. CPU checks passed 424+8. The first commit attempt failed in check-models-do-not-import-tests. During the full models/ scan, a CPU experiment removed the temporary __pycache__/geometry/orig_trial.py it had just copied into .work/expert4096_13. Confirmed a stable directory, no dangling Python links, changed the scratch copy procedure and reran the same commit checks with no exclusions.

1797684828 (5015c0ec29b, .0678 h), unmarked B1 vocabulary streaming. T4096 control/short/narrow/control 6.0854/6.0434/6.0409/6.0853 ms, T32768 6.2431/6.1989/6.2003/6.2414. Short saved .04335 ms at 32768 vs .045 ms projected. Short and narrow within 2.5 µs of one another. All 16 route comparisons (31360 choices each) and 12 repeated logit comparisons (262144 values each) exact. Favor split (short on B1, narrow for multiple rows) given isolated 1797679796 and the longer context. Await integrated B16 and served sweep.

### Partial groups at T4096

1d0edec9169 completed all hooks and retained all existing checks. 1797685073 (.0456 h) T4096 all 28 layer snapshots matched for each variant. Release the first 64 partial sums and start normalization on the first 64 arrivals. This changes scheduling only. Front_peer 193.178/192.199 ms, half_pull 190.488 ms, half_receive 191.832 ms, half_both 189.761 ms. Half_both won 24/28 with a paired saving 2.927 ± .919 ms (t interval on layer contributions). Test on both cold insertion orders.

The 28 FP32 group lists yield a mean 275.8 of 1535 routed groups with at most 16 live rows. Omit unused lower activations on both calculation and peer reads. Estimate 5.8 ms less FPU work across the model and 126.5 MB less peer traffic per chip and layer. Target 3–7 ms combined with half_both. CPU .18 h vs .35–.60 estimated, integration estimate .05 h and board .03/.07 h. Offline SFPI validation includes 45 data mover and 60 compute variants and 21 + 12 identical controls. 1018 existing layouts preserved. Sanitizer checks covered all group counts 0–592 and all 84 measured lanes per variant and detected six injected faults.

### Joining packed attention projections

98f43b1b321, 425+8 checks passed. 1797685237 (1d0edec9169, .0553 h) cold completion plus cohort scheduling with front_peer and tail16-third, all 11904 HTTP IDs match 1797683832. Host 0/4346 steps. B1 128/4096/32768 169.777/163.903/160.523 t/s and 48.919/401.826/3488.515 ms TTFT. B16 55.731/36.754/160.052 t/s/user and 271.226/4626.845/35785.594 ms. B16 T128 .0036 s faster on first token but slightly slower decoding, 4096 and 32768 full-path TTFT regress. Keep the newer attention and expert schedules from 1797683832.

Packed B16 T128 has four groups with their own lengths, slots and page tables. Twenty-four boundaries (three × eight DSA layers) can run one fused previous W2 plus next W1. The 384-row plan projected 130–210 µs per boundary for comparable weight streams. At 512 rows the W2 matmul floor alone on 24 workers at HiFi4 is ~97 µs. Target 3.1–5.0 ms saved per group of sixteen before contention. Same 512-row producer and consumer arithmetic as ordinary adjacent DSA, shared projection scratch, separate attention calls. Preserve each per-group completion boundary and the four-user fallback. Check every attention residual in the packed-vs-serial harness in addition to both expert layers, full cache and logit comparisons. Estimate .11 h CPU, .075 h board. 66 focused CPU checks passed.

### Reproducible control teachers

c753d616044, 428+8 CPU checks. Pinned prompts and continuation IDs from 1797653528 row 0 (first 514 output tokens) and the two 197-token tool controls including 1797665298 (full natural stop). Fixture covers teacher-forcing past the truncation and common prompt, independent of subsequent free generations. CPU control verification matched every token tensor, all 514 + 128 + 720 positions and finite fp32 logits with the original local goldens. The original stagger run forced continuation regardless of stop. Use reference.controls, serving.release tool-replay and horizon per README. Implementation and verification .030 h vs .06 h estimated. No serving path change.

1797685437 (.0397 h) idle histograms exact over 35 checks. T4096 at prefixes 32768/81920/196608/200704/262144/811008/1044480 took 25.636/30.006/38.317/38.323/39.310/62.569/71.277 ms vs 25.639/29.993/38.234/38.253/39.518/63.699/72.214 ms. Favor for long prefixes. 1797685580 (.0164 h) seven direct8lead8 controls and variants 3.609–3.629 ms at T4096, spread exceeds improvements. 1797685640 (.00556 h) routed precision 7 at layers 5/27/66 B2/4/8/16 gives exact top sets on all 180 reported rows including repeats.

### Shorten T4096 top-ten selection and hand off directly to the planner

429+8 checks at the previous commit. 1797685660 (.0459 h) rolling W1/W2 in the six-shard BF16 path with score-ahead 24, three relay slots, idle histograms. 49 activation comparisons plus seven full cache comparisons exact. Controls at prefixes 32768/81920/196608/200704/262144/811008/1044480 took 25.638/29.990/37.721/37.753/38.834/58.735/65.940 ms. Rolling 23.874/28.212/36.208/36.242/37.293/57.187/64.104 ms. Consistent savings 1.51–1.84 ms per layer and chunk. Across 2048 attention passes, project about 3.2 s.

At T4096 plan completion 1.46–1.50 ms vs latent ~1.15 ms, ~.33 ms/layer available. Four parallel integer keys, threshold rechecked in ID order, push 64 B/row from selector to planner L1 after ranking to avoid 4096 DRAM reads. Full IDs and weights still written to DRAM. Bracket using half_both and rank_repeat. Estimate 5.1–8.5 ms saved across 28 experts assuming .225–.325 ms earlier planning and shared finish 2.85–3.02 ms. Offline 1051 unchanged descriptor snapshots, 68 SFPI mover builds, sanitizer replay of 16384 adversarial plus 114688 recorded routing rows with synthetic scores in eight configurations matched including the 121152 B lane plan. Seven injected faults caught. Cost .16 agent h vs .35 estimated plus integration .04 h and device .03/.06 h estimates.

### Split long-page loads over both NoCs

430+8 CPU tests. 1797685825, full GDP and BF16 vocabulary, .0373 h. All 2048 teacher rows matched exactly on cold and restored sessions. The 512-limit short/long/agent KL mean .001783/.002142/.001836, p95 .004677/.005234/.007347 and top-1 98.31/98.76/99.22% pass. Compared with 1797680600 the short control improves slightly, but complete tool-control p95 .01310→.01449 still fails (mean .002805, all 128 top-1 exact), truncated stagger 512 mean .20677 p95 .85127 and top-1 90.04%. The BF16 vocabulary by itself does not resolve these. Continue tracing GDP precision. Keep original sharded vocabulary.

Dispatch four of sixteen shared page reads on NoC0 on even shards on streams of at least 2048 pages. The existing NoC1 loader takes the other twelve. Use 64 KiB alias of the SUMS CB before the W2 phase on each loader. Project .54 µs/query at P811008 based on 1797684131, ~2.18 s across T1M, possibly nil with a well-balanced tagged loader. Verify against its own control first. No additional persistent or static L1. 49 offline object builds, 43658475 key and ID pairs in 30 integrated host simulations, 132 traces with 12305152 reader pages and 144 rolling layouts. Host work .230 agent h vs .58–1.08 estimated, integration .04 h, board estimate .11 h.

### Fused attention entry and TP exit in the million-token profile

430+8 checks. 1797685960 (.0517 h) used MATH twin score, short packet, sparse table, relay skew and tail 16. All 56 activation comparisons and eight KV caches exact. Control → fused both, ms per T4096 on one layer, at P0/32768/81920/196608/200704/262144/811008/1044480. 16.508→20.104, 23.750→23.929, 27.979→26.729, 36.319→34.740, 36.397→34.852, 37.952→36.452, 57.720→56.374 and 65.208→63.680. Piecewise linear interpolation over chunks 8–255 for eight layers gives 94.099→91.351 s, plus ~.135 s penalty on the first eight chunks. Project 2.61 s net vs 2.77 estimated. Eleven launches replace nineteen on full chunks. Only the million profile amortizes the P0 cost. Also test in combination with three relay slots and idle histograms, using the decode workspace. Integration estimate .04 h. Budget .06 h paired windows and .1 h for the full teacher.

### Rank reductions and the B1 expert residual

Previous edge commit 430+8 checks. report_windows.py validated every recorded value and projects 1.1885 s for idle bins (1797685437), 3.1753 s for rolling (1797685660) from P32768, and 2.6145 s for both edges from P0 (1797685960). Different controls, no addition.

1797686146 (.0236 h) prefix32 / full64_late2, all 11 saved tensors (last values plus suffix routes) matched both 1797684038 and 1797684694. T128/T4096/T32768 took .047877/.409365/3.584954 s with 5.11/19.45/18.04% FPU, slower by 4.27/21.94/171.14 ms than 1797684694. Use front_peer and dot-five-all pending further trials.

B16 T4096 traffic model with 397 ms per prompt, 128 outputs. Enumerate all ordered partitions of 16 into up to five groups and fixed intervals 1,2,4,8 between admissions, holding all waiting at entry. Require no worse first, active, wall or last start than plain 16-step insertion. Two groups of eight, two-step insertion gives 4.529 s mean TTFT, 10.661 s wall and 37.48 t/s/user. Groups of 8,1,7 at one step give 4.805 s, 11.321 s and 40.31 t/s. Keep 8,8. Forecast exploration .012 h vs .03 h estimated, no added device trial.

B1 schedule. Three idle workers start from one retained tile each, wait for shared sums, and preserve the order of the three contributions before the original join. Expected negligible gain at 100k cycles because the following GDP weight load is on the critical path, .055–.076 ms saved at 96k, .072 ms at 94k pending contention. 30 offline Blackhole objects, nine identical old/new controls. 216 old and disabled and 864 opt-in layouts. 1024 sanitizer runs, 44040192 exact host bytes. Host work .207 agent h vs .6–1.5 estimated. Integrate .04 h and verify exact layer and external route reference .005–.01 h plus .045–.07 h per sweep.

1797686232 (.0708 h), inline restore and active decode reservation together. All 983040 KV slots used, 245631 and 15 × 49023 prompt tokens plus 129 per response. All 2064 cold output IDs matched warm and matched 1797672700 on the same input hashes. Serial cold total 161.9970→160.4093 s, longest 53.6499→53.3991 s. Concurrent completion 4.5774→4.3274 s, mean 4.2662 s. 980480 restored, 240 snapshots, 0 skipped, 0 preemptions, peak 16 users, 0/2176 decode steps and 0/32 first tokens on host. Exactly 2048 solo and 128 full steps. Retain this combination pending serving/evaluation confirmation. B1 tail controls and both 112-step external replay references checked before dispatch.

### Peer-read scheduling and 1024-token verification

B1 expert-tail integration 431+8 CPU checks and route shape validation. 1797686487 (.0122 h), T1024. All 20 layer snapshots exact on L5 and L27. Dual 3979.067/3637.348 µs, medium_plan 3214.400/2854.034, medium_lead 3167.729/2821.863, medium_replica 3173.523/2823.423, medium_stream 3269.248/2924.699. Project 22.78 ms saved over 28 layers vs dual, just .10 ms vs medium_replica. Test T1024 integrated, .07 h estimated.

B1 decode remains above the 50% utilization target. T4096 W2 tagged peer responses cost 2.61/1.97 µs vs .92 µs expected for transmission and routing. Writers wait 2.40/2.07 µs. Keep the DRAM channel while shifting the tagged channel for peer traffic and serving ready peers first. Model with 384 bank/rank samples yields ~0–2 ms from polling. Recovering one quarter of excess tagged response time projects .20–.45 µs per group, ~2–5 ms over 28 layers after overlap. Use half_both and rank_sort controls. 1075 unchanged descriptors, 40 offline Blackhole builds, 12 unchanged controls, delayed replay on 84 lanes, 396 delayed graphs each, eight negative cases caught. Host cost .20 agent h vs .30 estimated, integration .04 h, device .04/.08 h estimated.

### Compact attention score queues in decode staging

432+8 CPU checks. No changes outside the model in tt-metal since bringup-base. Confirmed the plugin uses model capabilities, including device_sampler_full_vocab which the bringup-base model tree did not declare. Retain original stack plus six opt-in commits above.

At 811008, rolling 16 with three relay slots, idle histograms and 24-page lookahead took 13.962 µs/query, vs 14.230 with twin scores. Unpaired, ~1.4 s potential at 1M. An additional .32 µs at the pilot stage seen twice projects at most ~2.0 s. To fit both at 739328 B, stage 15 relay blocks in decode CB58 and use the vacated 64 KiB SUMS allocation for both short score aliases, retired before attention. Move the 8 KiB index query and suffix above it to OUT. Keep prior checks for other layouts and require the short format, three relay slots, 24-page lookahead and disjoint aliases. Check real 811008 replays, then T4096 at seven prefixes. 56 offline object builds, seven disabled and five active controls byte exact. 1296 descriptors plus 144 rolling plans, 10.8M host schedule cases, maximum 17 suffix entries and 31 score pages. Design and simulation .109 agent h vs .2–.4 h estimated. Integration estimate .04 h, measured captures budget .16 h.

### Check numerical changes under the extended scan

786f8b0f916, 432+8 CPU checks. 1797686532, .06946 h full pool, same 983040 usable KV entries, 980480 restored and zero preemptions. All 2064 warm IDs matched cold. 0/2176 decode steps and 0/32 first tokens sampled on host. Cold serial 155.1040 s, longest 45.2768 s, warm concurrent 4.3187 s. Against 1797672700, −8.3731 s at 245631 and +.0987 s (SD .0077) over fifteen 49023 prompts. Fit difference per 4096-row chunk .04209 − .00616 × (prefix / 4096) seconds, using 12 and 60 chunks, equal decode cost. For the 1150 SWE100 prefill calls above 2048 tokens in 1797655417 this gives 12.38 s saved, 8.08–16.68 s allowing ±50 ms per-request overhead uncertainty. Applying only at profitable positions gives 26.25 s projected savings. Limited evidence for other buckets.

Across these two schedules, the token comparison failed on 5/16 requests, rows 0/7/10/11/12. First disagreement at zero-based output 4/119/52/16/18. Prompt hashes identical. Greedy long row shared teacher history through the first four outputs. At 245634 the teacher predicts 3771 then 35787 with p=.5107 and .4560. The earlier HTTP run chose 3771, extended chose 35787. Even 1797683131, earlier schedule with a shorter prefill boundary, predicts 35787 first here (.4959 vs .4719). Investigate the dependence on that boundary without changing any scored token, role mask or threshold. Full 245248 reference plus a second replay with prefill ending at 245630. To prepare capacity_245630 use long_245248/tokens.pt unchanged and clone the last 130 rows of positions and logits from its logits.pt. Verified all 130 scored, finite. Estimate .04 h investigation plus .17 h hardware with every decode bucket.

### Shorten B1 normalization and scale delivery

1797686782, .0253 h. Three credits with lookahead 24, pack blend, idle bins and short packet on recorded prefix 811008. Eight exact head and rank-local ID comparisons. Mean T512 6.50651 ms (range 6.3737–6.7221) with index readback. Separate twin pack trial 1797684131 6.9617 ms. Require a comparison with all decode buffers allocated before choosing.

100 scale fills, ~3072→572 issued instructions per fill in the relevant mover, then reuse folded one-row wide and gate computation with an optional register RMS at the gate. Project .02–.06 ms beyond the residual schedule, joint .09–.13 ms for 96k/94k timing. 648 identical defaults, 1944 E and 256 wide bindings. 3145728 scalar sanitizer checks including fills, 102 offline Blackhole objects and 32 identical disabled controls. Preserve the existing five outputs and add the shortcut and router scores to the exact comparison in all three new isolated checks. Host effort .14 agent h vs .3–.7 estimated, integration .04 h, .005–.01 h per layer trial then .06–.10 h per combined sweep.

### Native 245760 context with 512-row rolling projections

The 7680-entry table uses 32-token pages, 512-wide BF16 cache, 4096 physical rows, six shards with explicit refinement and sparse rank tables. Give it its own layout predicate, preserve the existing large table requirement on the million path. Compare against ordinary adjacents with the same rank and score settings, then interleave entry and exit. For a 245631 cold request, P32768 and up accounts for 52 chunks. From 1797685960 and 1797678728, 1.5 ms less per layer for projections plus up to 1.5 ms for fused edges gives an upper estimate of 1.25 s. Evaluate the first eight chunks separately given the ~3.6 ms penalty per layer for edges at zero prefix. Against 1150 SWE100 chunks the equivalent upper estimate is 27.6 s before the short-prefix penalty. Estimate .05 h development, .04/.04 h isolated tests.

62c62396c60, 433+8 tests passed. B1 expert tail and input studies .42 agent h total including documentation and independent reruns. Extended rolling layout integration and dispatch tests 434+8 passed. 1797686874 .0450 h, three credits versus one in the served decode buffer, exact all eight prefixes and complete KV. Per-layer savings 2.90/27.33/44.53/567.02/542.41/130.34/1601.30/1414.19 µs at 0/32768/81920/196608/200704/262144/811008/1044480. report_windows.py estimates +1.7391 s from 0 to 1048576. Keep in combination trials.

### Verify comparison queue and direct FP32 residual delivery

The host reached its 64-session limit. Before lock acquisition two waiting processes disappeared, 763329 (T384 pipe-kv and row-exp) and 907904 (early QK B1). Neither appeared in the device ledger or opened the mesh. Confirmed the earlier lock queue snapshot against the original payload scripts, all 38 and 47 arguments, before restoring both with the other comparisons. Hold new jobs until space clears. No device restart.

1797687036 (.0120 h), B16. All 60 comparisons had 16/16 matching expert sets. L5/L66 deep control 523.316/416.210 µs (mean of brackets). Transfer 2 513.848/402.172 µs and transfer 10 515.651/401.801 µs. Splitting in halves projects .329 ms across 28 layers. Unmarked full trace queued against the same routes.

1797687080 (.0470 h), direct fp32 prompt update vs 1797673408. All 2770 teacher rows bitwise equal to cold replay and earlier fp32 delivery. Independent report_sessions.py correctly returned failure. Mean/p95 KL and top-1. Short from 128 .001399/.005161 and 99.44%, 32768 .001732/.005366 and 98.13%, complete 720-token tool reply .001923/.009767 and 98.61%. Failing 33811 agent .002204/.010655 and 98.83%, complete 128-token tool control .004715/.025123 and 98.44%, clipped 514-token stress .215582/.887531 and 90.86%. Reject this change to default precision. Replaying the same rows with a new delivery method leaves the errors unchanged. Audit and reconstruction .025 h vs .04 h estimated.

### Reservation parity between replay and serving

155c6c970a4 direct comparison failures above. Restored both missing comparison payloads through the job supervisor, with the DSA tie and paired windows and the early QK unmarked test conditional on their respective isolated successes. The new scanner waiter is present in the lock queue. Follow the jobs through execution before taking credit.

The turnover harness carried inline and consumed options explicitly but lacked the active decode reservation. Forward the shared feature list including the reservation flag. Tests parse the actual replay arguments and the same server flags in both conversation profiles with both options independently on and off. Check each flag count and resolved values. 435+8 passed. .025 h vs .05 h estimated. No default policy change.

1797687249 (.0249 h), feed-ahead with pack blend, all eight rank and attention comparisons exact. Mean T512 at P811008 6.44464 ms vs 1797686782 6.50651 ms, .06187 ms saved. 1797687339 (.0047 h) normalized W1 cadence T4096 4.0217 ms, window agreement through 511 and the next empty tail. 1797687356 (.0083 h), T128 24 exact expert snapshots. Hold-early 1475.569/857.432 µs vs dot-five-all 1544.602/924.982 on layers 5/27. Estimate 1.91 ms across 28, requires full measurement.

1797687387 (.0164 h), 48 dense outputs with identical replay. Pipeline 1→18 T128/T512/T4096 four-layer means 373.15→337.01, 704.43→672.80, 4035.51→3886.78 µs. At depth 18 alias increased total time .74, 5.74, 42.32 µs respectively. Keep depth 18 and decline alias.

### One candidate for serving and validation

2971b50dc77 fixed reservation propagation. The process-session limit also displaced the older C1 concurrent accuracy waiter (937289) before obtaining the lock. Preserved its complete command and verified absence of a launch against the job ledger. Holding new submissions until the queue drains. No interruption to an open mesh.

The validation option in serving.release builds the prior HTTP combination from the four profile definitions. Keep previous parser, range and opt-in checks and exercise every action and profile pair twice. The standard launch has the same set of model arguments as the queued HTTP comparison. 437+8 passed including scheduling, resolution, unique options and consistency between HTTP, validation, eval and serving. Engineering estimate .08 h, actual .036 h through tests. The changes below are conditional on the pending performance and accuracy results.

- All profiles use front_peer at T4096, dot-five-all at T128, wave64_lag_compact_x24, pipeline 18, short folded GDP and the split vocabulary stream. Project an additional 1.49 ms off 128-token prefill from 1797684531 and about .044 ms per B1 decode from 1797684828 vs HTTP 1797683832. Check interaction with the reserved pool and full traces.
- Standard B16 includes the prompt and decode overlaps of 1797683832 plus the partial batch skip. The two conversation profiles use the same layer choices with consumed prefix preference, inline checks and active decode reservation as verified in 1797686232. Keep the existing conversation attention order while the alternate layout is under numerical investigation.
- Million uses the three-credit workspace with fused TP and normalization and the existing GDP weight protection. No stagger at that precision. Based on the paired tests 1797686874 and 1797685960, expect ~4 s from combined overlap and relay depth if independent. Check the horizon and memory use before selection.

1797687446 (.09335 h) compared 34322 sequential admissions with chunked prefill on fixed agent text. Range 33811–34322. Chunked mean/p95 KL .002291/.008177 vs single .001881/.008513, both 99.023% top-1. Replayed chunked logits exact on all 512 positions after instrumenting 72 residual boundaries and 28 gates at the four highest cold KL positions. The comparison below selects those four, so the lower single KL there is not an unbiased performance measure.

| Position | KL chunked / sequential | Changed expert sets vs FP32, chunked / sequential | First FP32 margin on chunked path |
|---|---:|---|---:|
| 34001 | .12502 / .00862 | 42 58 62 / 42 62 | .002828 |
| 34293 | .04933 / .02354 | 24 37 60 / 24 26 60 | .000120 |
| 34099 | .04577 / .01353 | 35 40 42 49 55 / 35 | .001022 |
| 34003 | .03365 / .00718 | 17 19 58 67 / none | .000085 |

Top predictions agree on all eight. reference.ingress_report reproduces every expert set using the observed scores. All 15 + 6 changes already occur with FP32 gate and normalization on the device residual. Zero additional set changes at normalization or final scoring. Relative residual L2 error through layer 15 below .0038 in both. Chunked final relative error at these four .0750/.0330/.0756/.1130, sequential .0373/.0261/.0367/.0589. Continue investigating the earlier residuals. 1797687782 (.0120 h), four consumer layout loses at five of six prefixes, projected 8 ms slower through 36864 tokens. Drop.

266afbb4b25, common opt-in schedules .098 h through commit, 437 + 8 CPU. C1 waiter resubmitted from the saved arguments. The coverage check on the lock queue at 13:46 UTC showed no additional missing commands.

- Paired check 1797687826 (.0444 board h) ran the rank window with shared pilot lanes and pool vs original using exactly the same KV. All residual and normalized input checks passed, including sparse and tied inputs. At 262144/811008/1044480 saved 1176/1452/1190 µs per layer of 4096 tokens. Below the 262144 switch P32768/81920/196608/200704 gave +13/−59/−45/−10 µs. Trapezoid projection +2.072 s over a million tokens. Retest with the chosen relay and score pipeline before adoption.
- Router replay 1797687985 (.0058 h) on L5/27/66 B2/4/8/16. All 12 diagnostic rows match the FP32 expected top ten in order, including device sorting. Saved 12 gate tensors. 1797688007 (.0043 h) B1 parallel gains with near values. All 24 device snapshots matched compact, three-layer means 66.95/63.84 µs without/with a mixed replica. Timing includes the replica difference. Compare at fixed placement in trace. 1797688022 (.0096 h) local KV and implicit first assignment. All 11 T384 output and rank index checks through P60032 exact. With index readback 1.033–3.913 ms.

### Convert the common pilot stripes once per shard

Estimate .45–.80 agent h, .185 h CPU implementation plus .05–.10 h integration, .07 h per device leg. Sharing BF16 pages still converts them once per query. Let each reader fetch and convert fifteen pages to tiled layout into its existing table, then issue eight at once to consumers. Reuse the old pilot FIFO, preserve out-of-interval reads and pair boundaries. Avoiding the duplicate conversions could save a further .95–1.63 s per 1M, possible regression .84 s for congestion. Compared 2.53M shared pages and 481M histogram, mask and carry words in 150 simulations with 288 actors. All exact, 56 BH object checks including seven unchanged disabled cases. Verify the real cache and the combined rolling path on hardware.

bdeb56ce097, 437+8 host tests. Integration through commit .068 h.

- 1797688057 (.0092 h) B1 sorted IDs and cache verified on all 80 layer checks. With projection VC 11, W2 lead of 32 tiles and later 4096-byte packets gives 92.735→93.290 µs at 127, 97.738→95.310 at 4096, 122.340→114.174 at 32768 and 157.116→144.337 at 65536. Forecast .0653 ms saved across eight layers at 32K relative to VC11. Verify in the sampled trace.
- 1797688090 (.0350 h), 245760 context and 983040 KV with extended-route both14. Prefix reuse matched fresh prefill bitwise on all 384/512/512 rows. Short KL .001265/.003938 at 98.87%, 32768 .002027/.004116 at 98.13%, agent .002291/.008177 at 99.02%. Passed the explicit reference comparison to 1797653163.
- 1797688217 (.0070 h), B16 two-mover rank. 28 checks at 16/16 matching sets. Deep L5 mean of controls 525.713 µs, split 522.686, rank 9 and split 523.878. L66 416.620/415.712/415.537. Up to .055 ms on 28 layers. 1797688242 (.0062 h) T128 exact all 24 snapshots. Early issue L5/27 1477.34/860.14 vs 1544.02/928.48 µs dot-five-all. Additional flow-8 1459.38/866.80, flow-16 1456.18/879.39, mixed 1486.90/864.78. Check across layers before adoption.
- Region 128 sampler repeats 1797688265/1797688300 (.0047 h combined). Four policies passed for each of B1/2/3/4/8/16. Card policy B1 17.342/17.454 µs vs .512 floor, B16 76.946/76.962 vs 8.192. 1797688274/1797688288 (.007 h combined) dense wide only / TP only, four layers, maximum relative output errors .002495/.002435. Mean B2/4/8/16 93.630/95.663/100.977/132.435 µs vs 98.852/101.103/106.407/130.142. Carry both to the six teachers.

### Spread T4096 expert traffic across virtual channels and reader ports

Estimate .42 agent h, implementation .19 h plus integration .05 h and .09 h board. Use fixed per-lane reader masks for both projections inside the fused layer. On 329 maps with four routing assumptions, predicted peak 443.4→351.4 KiB and eighth busiest link 359→301.1 KiB for unrestricted port choice. At wire speed 2.18 and 1.37 µs per group. Expect 3–7 ms per 4096-row prompt for 20–40% realization. Other links may get worse. Keep half_both, rank-peer and repeated controls. No change to bytes or arithmetic. 8640 simulated placements against an independent model, 1108 legacy snapshots, 32 identical per-port SFPI controls and eight negative checks. Host suite 438 + 8.

1797688308 (.0494 h) score-first sampler with rotation at B16 32768. Region 128/64 took 20.1910/20.1817 ms vs 20.2245/20.2412, 67.80% best vs 13.6832 ms DRAM. Identical 4194304 logits, 5120 draws and 179200 route IDs. Marginal .0511 ms gain at 64. Include in serving comparison.

### Projection precision at the original 514 clipped reply positions

Agent feasibility study .42 h of 2.4 h ongoing. One source of error alone suffices to miss this stress gate. In FP32 with the two expert activation operands rounded at each routed layer, simulated mean and p95 KL are .10336/.46044 with BF16, .02128/.04277 with ten bits and .03506/.18455 with two block planes. Three block planes gave zero expert set changes and below 1e-10 mean KL. This isolates a single cause. With all other layers at device precision the benefit could be much smaller. Raising only the first 20 mixers to 18-bit cuts with the remainder at ten leaves .00667 mean KL, vs .0000164 through the first 30. These are estimates, with ideal accumulators and no intermediate rounding beyond the indicated cuts.

Estimate .03 h for the independent L1 check, .015 h actual. At 48 B per 32-element vector per block plane, the three-plane option costs 80 B extra per W2 activation vector. For 320 vectors and 24 readers that adds .398 ms of B1 sender work across the stack at 43.2 GB/s if fully exposed. Worker CB2 increases 25600/51200 B at B1/B16 with separate planes and B16 pipelining. B16 cache level six LATENT projection at 22×32 weight tiles uses 630784 B split, activation queue 92160 B, up to 8192 B of temporary vectors plus credit and auxiliary queues. The row scratch growth is more critical. In 1797688090 measured span 783744 B, high water 770048 B, 13696 B slack. Three planes need 46080 B, beyond the reused 16 pages by 13312 B or seven more full pages. The naive rounded allocation therefore exceeds available space by 640 B. Two planes fit in the existing shared mixer output and the third fits in 15360 B of the 18432 B endpoint, disjoint because the first and last model layers are not routed. Check liveness and address layouts on both profiles if the complete arithmetic model warrants a trial.

305d96d4ae1, 438+8 tests, .107 h integration of expert reader choices through commit including wait for a free launcher.

### Reassign reader networks at one million

Estimate .3 agent h for design and .05 h for integration. Actual attention studies 1.44 h total vs 1.5–2.5 estimated. In 1797687249 one shard took 725 cycles per relay page. Model six harvested layouts with four axis orders. Redistributing the same 96 workers 51:45 cuts peak link load 9.6–29% in simulation. If half the variable service time scales with that pressure, save about .4 µs/query at eight layers for later prefixes, roughly 1.6 s total, less if the reader or compute is limiting. Check separately from split-feed. 720 semantic launch pairs, 48 rolling schedules, unchanged seven compiled objects and 174 rejected invalid launches. 438+8 CPU checks passed. Compare 1797687249 and 1797685960 using the saved real and rolling inputs and change just the reader assignment within a paired invocation.

### B1 sampled stage breakdown with the standard pool

1797688487 (.0397 board h), matched the unmarked stream to the instrumented stream at both contexts, 7×16 advances and 31360 route IDs at each. The 32K stage gap of 1.5734 ms contains .5141 ms GDP and .5089 ms attention, 65.0% together. Continue testing the index read overlap and GDP W2 return against these gaps.

Sparse attention reads 52,428,800 B/chip of the following expert weights.
Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 135,571,968 useful B of the next GDP input (138,313,728 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.

### feedback B1 C32768, 10.00 experts per layer, marker effect +0.0041 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006899 | +0.006887 | 0.17% |
| GDP | 1.347176 | 1.861268 | +0.514092 | 72.38% |
| DSA | 0.574104 | 1.082994 | +0.508890 | 53.01% |
| Dense | 0.294960 | 0.363213 | +0.068253 | 81.21% |
| MoE | 2.036153 | 2.385328 | +0.349175 | 85.36% |
| Head | 0.417804 | 0.532942 | +0.115138 | 78.40% |
| Isolated sampling | 0.000000 | 0.040722 | +0.040722 | — |
| Unassigned difference | 0.000000 | -0.029767 | -0.029767 | — |
| Uninterrupted | 4.670209 | 6.243600 | +1.573391 | 74.80% |

### feedback B1 C4096, 10.00 experts per layer, marker effect +0.0046 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006899 | +0.006887 | 0.17% |
| GDP | 1.347176 | 1.861336 | +0.514160 | 72.38% |
| DSA | 0.459416 | 0.926713 | +0.467297 | 49.57% |
| Dense | 0.294960 | 0.363336 | +0.068376 | 81.18% |
| MoE | 2.036153 | 2.385360 | +0.349207 | 85.36% |
| Head | 0.417804 | 0.532942 | +0.115138 | 78.40% |
| Isolated sampling | 0.000000 | 0.040722 | +0.040722 | — |
| Unassigned difference | 0.000000 | -0.033107 | -0.033107 | — |
| Uninterrupted | 4.555521 | 6.084200 | +1.528679 | 74.87% |

1797688630 (.0523 h) all 28 T128 expert layers, 11 trials per schedule with reversed order on alternate layers. Verified intermediate outputs on the fixed activations. Cumulative dot-five-all 32.006 ms. Local route control 31.679/31.685 ms, split rows 32/56 took 31.135/31.163 ms, respectively, faster than the local midpoint in all 28 layers. Project .871 ms gain relative to dot-five-all before the additional early weight changes. Solo scores rows32 31.567 ms, gate and edge variants above 33 ms. The 54.690 ms uninterrupted prompt includes the original 42.33 ms expert path.

1797688819 (.0081 h) B16 all 36 checks 16/16 expert sets. At L5/66 deep controls 523.63/416.32 µs, standard lead 1 and 2 both above 530/419. With two movers and rank 9, 521.42/416.00 before lead vs >532/422 with lead. Reject extra overlap here. 1797688849 (.0064 h), GDP TP precision. 12 snapshots identical with scheduling on vs off, maximum relative update error .004928 against FP32. Mean B2/4/8/16 114.29/119.45/130.30/167.18 µs. 1797688872 (.0276 h) hit-path attention at 811008 exact on all eight layers. With rank readback 6.593 ms per 512, 12.877 vs 12.587 µs/query in 1797687249. Issue 4.195→2.190, wait .036→1.103, consume .784→1.229, scan 6.938→7.122. Reject this combination.

### Serve the score-first sampler

Estimate .10 h CPU and .07 h board. Bound from 1797688308 .051 ms per B16 step at 32K, less at B1. Use a single option to set the region and rotation policy on the existing device sampler before capture. Each runtime has its own instance. The baseline remains the control until HTTP, exact trajectory and penalty tests.

439 + 8 host checks passed after integration of the sampling option, .042 h. 1797688972 (.0212 board h), B1 C32768, 3×10 steps. Unmarked controls 6.2510/6.2448 ms. Original two waves 6.1941. Column-first 24/32/40/48 pages 6.1880/6.1839/6.1864/6.1895. Best saved .0640 ms vs .065 projected. 8400 expert IDs and 262144 logits identical. Select 32 within this group and verify with index lookahead and the full-width prefill profile. 4.6702 ms floor, 75.522%.

The first two dry-run sweeps could not resolve split-rows32, then only exposed in layer probes. Registered this and hold-early in the model-wide list and tested round-trip parsing. CPU checks again passed 439 + 8. HTTP trials proposed with the same 589312 KV, 149 KiB ring and verified return IDs as the candidate. T128 gain estimate .87 ms. B1 32768 decode .064 ms before combining with index overlap, B16 .051 ms. Preserve all earlier profiles.

e0a77e70502 exposed the reader and sampler changes. B1 C32768 1797689048 (.0731 h) old mixed layout, 32896 KV without stagger. Unmarked 112-step controls 6.3062/6.3035 ms, paired 52K tail 6.3107/6.3098, late direct 6.2785/6.2806, split 48 6.2961. 31360 identical expert IDs, 262144 logits. Tail plus direct saves .0253 ms here. Prioritize the alternative 32-page sparse waves which gave .0640 ms on stagger.

### RNE projection storage and the four-tap convolution

1797689312 (.00278 h) matched all 8192 values of each normal-range pack, source product and roundtrip on all four chips for both the BF16 control and native binary16 candidate with reversed FPU operands. This removes the 64 and 343 rounding differences in the old pack, plus 3336 native input differences. Explicit pack still wrong on 7973. Native binary16 subnormal case still loses 7168/8192. Keep exponent scaling, do not assume gradual underflow. 1797689322 (.00250 h) with an SFPU multiply failed the strict assertion. Native unpack and roundtrip differ at 2727/8192 values, relative error .00001562. Exclude this alternative. Proceed to check nearest with reversed operands in the existing programs across B1–B16 and physical prompt chunks.

### Activation arithmetic, mixed-path controls

Estimated primary benefit near the expert matmuls. CPU arithmetic checked 30 native expert matrices, 94371840 weight values all represented exactly. On 256 output coordinates per matrix with aligned partial products, simulated relative RMS after W1/W2 at BF16 .001620/.001427, ten-bit .000248/.000205, two block planes .0000271/.0000153, three .000000576/.00000223. The last result is local to one projection.

Across the clipped 514-token diagnostic with optimistic ten-bit dense layers, BF16 routed inputs gave .064074/.23612 KL at 93.39% top-1. Three planes alone .082195/.30329 and 92.80%. Widening the normalized input and up projection with three activation planes .061724/.23694, 95.91%. Ten-bit activations with the same widening .045294/.14740, 95.91%. All seven variants first disagreed on an expert set at L5 position 3. On the complete-prompt tool control baseline .001336/.005688. Ten-bit activations alone .001694/.006793, widening the input and up projection alone .000809/.004204. Reject three planes as a standalone solution given the simulated KL regression and added .398 ms sender traffic. In five histories a BF16 pair with one product per group of eight brought isolated dense errors from .0002004 to .000001656. Achieving comparable error on prompt with a three-plane weight expansion would cost at least another 503 MB/chip through 30 mixers, .982 ms B1 DRAM time and 39.4 ms FPU time per T4096. These estimates exclude the recurrent, attention and expert changes needed to achieve this accuracy end to end.

### 112-step B1 overlap checks

- 1797689332 (.0325 h). Projection VC11 with sparse expert staging starting at 48k cycles. Unmarked C32768 controls 6.2407/6.2409 ms. Late 16 KiB, late 4 KiB, early 32 and early 64 gave 6.3030/6.2965/6.2989/6.3204. All 31360 routes and 262144 logits identical per replay. This reverses the .065 ms forecast from 1797688057. The full trace adds 6553600 B/chip of early expert reads inside the DSA program, 12.8 µs/layer minimum service. Competing with the index and W2 is plausible, not established by the end-to-end timing. Compare the alternate handoff markers after key reads and KV gather. Do not use early32 for now.
- 1797689449 (.0364 h) identical outputs, same 31360 routes. B1 GDP residual, controls 6.2411/6.2445 ms. Helpers sharing one port 6.1989, two ports with expert delay of 50/49/48k 6.1963/6.2002/6.2103. Choose two ports at 50k, .0465 ms reduction. The three helpers including the original output worker handle disjoint tiles. No change to rank reduction order.
- 1797689581 (.0092 h) B16 exact expert sets on 48×16 rows. Every lane swap lost. L5/66 means of controls 524.006/416.114 µs, best new 529.082/422.164. 1797689614 (.0042 h), overlapping ten-bit normalized decode inputs. Twelve mixer snapshots equal to their scheduling controls, FP32 update relative error ≤.004875, means B2/4/8/16 109.82/116.23/129.38/171.05 µs. 1797689630 (.00584 h) 26 prompt comparisons exact, pulse-zero L5/27 1431.217/863.655 vs 1478.649/858.901, pulse-join 1468.324/851.416. Await the 28-layer comparison.
- The 896 captured router sites on 16 high-KL positions matched the expected top-ten sets at the TT residual using FP32 for the gate on the corrected device shortcut. Device scoring itself disagreed with that high precision replay twice, both at clipped position 237. The FP32 reference trajectory changes 256 sets before the last gate arithmetic. No change to gate policy.

1797689651 (.0120 h) T128 planes-all 1386.328/847.568 µs at L5/27, matching 26 snapshots. 1475.926/860.140 µs for early issue controls. Carry to the paired all-layer check. Keep split-rows32 in the first HTTP run while waiting. Gains launcher estimate .08 h, implementation and test .04 h. 440 + 8 CPU checks passed. For the combined HTTP comparison, use split-rows32, gains 2, score region 64 and sparse waves 32. An additive forecast of the changes to decode is .11 ms at B1 C32768, less with shared resources. Compare returned IDs including both B16 prompts at 4096 and 32768.

9b9f43e267e, integrated the B1 gains configuration. Combined C6 HTTP test queued. The release audit had reconstructed the original serve settings even when the action explicitly named the candidate. Retain the schedule choice through the audit, check both workers and the full vLLM command, and reject an original run posing as the candidate. Estimate .05 h, actual .016 h to passing the full suite (441+8). A new fixture needed its own temporary launch view per invocation to avoid trying to recreate the same tokenizer symlink.

1797689674 (.0825 board h) B16 32768, 179200 route IDs and 4194304 logits exact per comparison, 13.6832 ms DRAM. Control 19.6823/19.6698 ms, direct 19.6694, staged 19.6596, gather 19.6772, push 19.9609, replicate 20.0524. Best improvement .0165 ms, .084%, close to control spread. Retain current choice pending a stronger separation.

Activation and route study .80 agent h total vs 2.4 estimated. 43 comparisons, 256 tensor checks, five exact prior controls. Independent short control, 354 scores. Optimistic mixed baseline .000755/.002112 KL, top-1 98.59%. Three planes .000574/.001701 at 98.87%, ten-bit widening .000383/.001152 at 100%. Tool control degraded with three planes alone from .001336/.005688 at 100% to .002089/.009559 at 99.22%, consistent with rejecting isolated widening on clipped KL. Keep probing upstream GDP changes. New standard-prompt study estimate 1.5–2.5 agent h. Target at least 5 ms of the 59.45 ms T4096 attention gap in 1797684694 via the adjacent 384-row projections. Measured ablation prior to retaining W2 and tiling W1, job 1797646683, exposed 203 µs per boundary or 14.6 ms through nine equal pairs in eight layers.

### 173 KiB ring on the B16 full pool

1797689972 (.0722 board h), 589312 KV tokens and the 1797647486 row12 schedule, changing 149 KiB to 173 KiB, leaving 62912 bytes of L1 margin. Both 7×16-step feedback tests reproduced 501760 routes of 1797647486 per context. The profiled replays also matched all routes, end tokens and 4194304 logits each. Reductions in total times were .0341 ms at 32768 and .0331 ms at 4096 across commits. The 32768 GDP reduction of .0620 ms was offset by .0688 ms more in MoE. Keep 149 KiB with more L1 for the new schedule. The MoE share of the gap at 32768 is 48.0%, GDP 23.8%, DSA 18.6%. Residual includes gaps between programs and variation in separately measured stages.

### feedback B16 C32768, 124.67 experts per layer, marker effect +0.0260 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014349 | +0.014157 | 1.34% |
| GDP | 1.564045 | 3.209096 | +1.645051 | 48.74% |
| DSA | 0.963176 | 2.251784 | +1.288608 | 42.77% |
| Dense | 0.294960 | 0.471633 | +0.176673 | 62.54% |
| MoE | 10.760644 | 14.083714 | +3.323070 | 76.40% |
| Head | 0.417804 | 0.603132 | +0.185328 | 69.27% |
| Isolated sampling | 0.000000 | 0.186926 | +0.186926 | — |
| Unassigned difference | 0.000000 | 0.098066 | +0.098066 | — |
| Uninterrupted | 14.000821 | 20.918700 | +6.917879 | 66.93% |
### feedback B16 C4096, 123.53 experts per layer, marker effect +0.0143 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014349 | +0.014157 | 1.34% |
| GDP | 1.564045 | 3.209135 | +1.645090 | 48.74% |
| DSA | 0.504424 | 1.544483 | +1.040059 | 32.66% |
| Dense | 0.294960 | 0.471609 | +0.176649 | 62.54% |
| MoE | 10.674484 | 13.936157 | +3.261673 | 76.60% |
| Head | 0.417804 | 0.603132 | +0.185328 | 69.27% |
| Isolated sampling | 0.000000 | 0.186926 | +0.186926 | — |
| Unassigned difference | 0.000000 | 0.163308 | +0.163308 | — |
| Uninterrupted | 13.455909 | 20.129100 | +6.673191 | 66.85% |

1797690233 (.0294 board h). Sparse waves 32 and early index reads compared on a 112-step B1 32768 replay, unmarked. Control 6.1832/6.1800 ms (75.530/75.570%), late16 6.2407, early0 6.2392, early32 6.2357, early64 6.2418. Identical 31360 route IDs per comparison. Two waves saved .0592 ms vs mean unmodified 1797689332 controls across commits. Under either expert schedule the isolated index win did not survive full decode. Retain waves in C6 and the original index read order.

SWE audit estimate .05 agent h. Ensure the release audit checks both harnesses against the actual worker and the saved generation policy. In particular reject an r1 job offered as r2 even with unchanged weights, and require the actual task order, bridge network, server URL, prompt tool settings, generation cap, retry count and agent steps.

SWE release audit .025 h implementation, all 442+8 CPU checks pass. Accepted saved launch policy for 1797644933. Correctly rejected 1797655417 as an r2 job due to its r1 image tag. The report retains the actual r1 score.

1797690339 (.0570 board h), T4096 four-worker multicast on all 28 expert layers with unchanged output bytes. Controls 192.318 and 193.402 ms. Layout alone 198.967 and 200.834 ms, neither won on any layer vs the bracketing mean. Best actual multicast 219.332 ms, worst 231.676. Reject all. Follow-up structural worker study estimate 1.5–3 agent h, aim for 5 ms total versus half_both's 189.76 ms (1797685073) by overlapping the routed stream, shared and TP phases. Standard DSA projection study revised target 365–400 µs per pair, 5.2–8 ms off T4096 subject to validation.

7147cb7f1f6. 1797690545 (.0192 board h), T128 depth-eight GDP fold, row12 standard pool and full64_late2 expert control. All 32 recurrent outputs on every rank, 28409856 recurrent bytes and final logits matched. Median 46.2753 → 44.7799 ms in alternating whole traces. Mean of 12 paired differences 1.4965 ± .0495 ms (95% t interval, range 1.3855–1.6078) vs 1.49 ms expected. Retain folded path for HTTP comparison.

1797690614 (.00583 h), isolated T128 L5/27, all 26 comparisons exact. µs, hold-early 1474.767/858.108 and 1476.448/857.649. Split-rows32 1502.778/889.653. Planes-all 1388.562/845.191 vs carry-low 1386.910/839.724. Carry-reverse 1400.500/869.220, -first 1419.692/872.504, -mix 1408.045/867.980, -full 1536.751/925.515, -all 1534.206/935.320, -four 1551.967/930.792, -trim 1516.029/914.849. Only low beat planes on both. Use 28-layer comparison to distinguish them. A full 28× average saving of 3.56 µs is .1 ms.

B16 vocabulary weights 1797690636 (.0411 board h). 5×8 sampled steps at C32768, 13.6832 ms DRAM. Control 19.6640/19.6843 ms, short 19.6413, narrow 19.6295 ms (69.707%). All 4194304 logit comparisons and all 179200 route IDs per path exact. Narrow saved .04465 ms vs bracketing mean, comparable to .04335 ms for short at B1. Keep the split in C5/C6, short on one row and narrow otherwise.

1797690784 (.0236 board h) four resident query groups with PACK twins, real cache at 811008, eight layers. Every output head and local ID matched the full selector. Average host/index/scan/shared segment 11.032/7.175/5.698/4.270 µs per token vs 12.587/8.393/6.938/5.409 on 1797687249 and 12.877/8.613/7.122/5.649 on 1797688872. Different feeder, depth and PACK schedules, so isolate resident grouping. At 1.139 µs difference in shared work over only the upper half of 1M × eight layers, maximum saving at this rate 4.78 s, ~2.4 s if half translates. Estimate .06 board h paired and .07 h for the rolling combination.

T4096 adjacent projection integration estimate .08 h host, .03 h isolated trial and .06 h per paired prompt. Agent .24 h to first patch vs 1.6 h forecast. Bound 18.09 MB of redundant W2 reads per 384-row window, 35.33 µs at peak DRAM, and 14.16 MB W1 warmup competing with W2. Reuse TP headers in eight-row writes, stage one 4-row span per W2 worker in each of four groups, prefetch W1 concurrently and vary NoC assignments. 1440 CPU descriptor checks, 96 interleaved layouts with undefined behavior checks, 497664 symbolic MACs and 21 offline kernel objects. Compare four schedules and the old program with the same accumulating order and exact checks.

Adjacent host validation .277 agent h vs 1.6 estimated, including 31 final offline kernel builds, six unchanged binaries and 297 incompatible combinations rejected. Integration .025 agent h through 442 + 8 CPU tests. Begin with three prefixes, marked and unmarked split comparison under the standard memory layout.

419fb5a7c34, isolated adjacent timing pending. 1797690870, 7147cb7f1f6, .0722 board h vs .085 estimated. Prefix through 1048064 on skew_rolling_adjacent and smaller TP packets, now with KV bank phase, 193.474890 vs 194.024665 s in 1797675877. Saved .1965 s through 524288 and .5498 s through the prefix. Total with 512 readbacks 198.102 vs 199.481 s, or 9.037 vs 10.657 ms per forced readback. This includes host synchronization. Both logits files matched in all 536870912 bytes, all 512 positions identical, all 10 carry snapshots have identical relative errors. FP32 gate 482 scores .0025428/.0083926 KL, top-1 99.17%. The second block still has .0053748/.0234552 KL on 98 decisions. No change to earlier bounds. Unlike the 811008 isolated study, both the integrated replay here and the seeded decode showed a benefit. Include KV phase in the million HTTP trial.

1797691131 (.0283 h), all 24 T4096 MoE pipeline snapshots match, L5/27 controls 7349.812/6869.152 µs. Two-face up 7401.731/6826.908, both 7512.847/6789.626, partial-faces 7429.290/6739.969. With half transport 7237.481/6795.895 vs up 7244.820/6738.390, both 7411.492/6693.367, faces 7376.401/6728.707. Contradictory between layers, use full-stack check. Paired resident key comparisons scheduled, then rolling depth three with pilot pooling.

### Arithmetic at 1048064

Estimate .03 host h, .08 board h per configuration. 1797690870 has 477845504 B/chip free, 55562624 B largest block per bank. Per additional BF16 GDP input, 3840×3072 low-plane scalars × 960/1024 additional bytes and 768×3072 shadow scalars at 2 bytes freed. Net 6340608 B per chip per layer. With the physical padding counted, relative to the five-layer addition, wide (+7) and full (+26) need 44384256 and 164855808 B/chip, adding .1512 and .5616 ms to the peak B1 weight transfer time. Keep KV phase. Also test the mixed control with no extra protected layers, saving .108 ms physical traffic. Earlier 1797635264 had .001912/.006748 KL and 99.17% agreement with other changes. Hold scalar precision, TP packets, skewed six-shard rolling reads and prompt expert settings fixed against 1797690870. All three worker options passed CPU resolution. Planning .024 agent h.

a4db20fecd7 queued the 1048064 precision controls after the commit. B16 DSA study estimate 1–2 agent h with .025 h isolated and .07 h paired device. Target .10 ms lower by bringing forward the second group's index reads and rescheduling W2. In 1797621090 prefetch 8 reduced latest score duration 102→89 µs but delayed latest start 68→76 µs. W2 reads 6 MiB per chip or 12.29 µs peak.

1797691233 (.0592 h), 12 packed cases all exact with the eight attention layer outputs and first and last expert intermediates checked on the ten short cases, plus all logits and cache tensors on all twelve. T128 B16 median of three, serial 973.971 ms, four groups of four 518.428 ms, joined width 16 268.530 ms. B9–15 range 265.675–269.699 ms. Earlier width 16 without joined boundaries 284.593 ms (1797626012, two trials). Need matched revision since this difference exceeds 3.1–5.0 ms estimate. Control without joins queued. Mixed 128 and 193 lengths 372.581 ms, mixed 8–255 took 982.921 ms.

Selector parallelism. Reassign the idle reader processors of 16 TP helpers to select rows and signal the planner, retaining all original routed lanes and arithmetic in the fused program. From 56 to 72 selectors with 216/288-row releases. Target 5.23–6.21 ms off T4096 versus half_both, 2.86 ms versus the estimated sorted control. CPU design .26 h vs .35–.60 estimated, integration estimate .06 h, device .04 h plus .06 h full trace. 1138 unmodified descriptor cases, 131072 rows under five selection modes and six negative controls under address and undefined behavior checks, 51 offline candidate builds and 28 control objects unchanged.

443 + 8 CPU tests passed. 54 full-configuration selector bindings across two layers and three coordinate maps, including gate fraction 3 and scalar RMS in both phases, correct helper IDs and matching descriptors for gate fraction 0. Selector integration .022 h through CPU tests. First report and integration command was interrupted before dispatch by a concurrent completion. Verified a clean tree before starting it.

1797691446 (.0164 board h), L2 T4096 direct eight-row links with cadence markers, 35 comparisons passed. Control 3629.637/3610.246 µs, fold 3612.976, gains 3637.045, fold and gains 3627.380, duplex 3676.934, duplex and fold and gains 3619.880. Peak apparent gain 6.97 µs relative to a 19.39 µs control spread. Keep the previous cadence.

1797691506 (.0219 h), standard capacity T4096 with exact logits. The two half-panel transfers at expert entry cut mean cold time 405.5515→403.4425 ms, 11/12 paired wins. Paired mean difference 2.1091 ± .8902 ms (95% t interval). Synchronized expert stages 196.668→194.893 ms. The earlier five-repetition projection from 1797685073 was 2.93 ms. Include half_both in the next combined sweep pending selector and reader changes.

1797691585 (.0089 h) T1024/T2048 expert baseline controls. Six exact dual comparisons. L5 3974.098/5474.167 µs, L27 3635.641/5456.448, L66 3742.080/5540.620. 1797691618 (.0206 h), 18 exact selector snapshots L5/27. Rank-base 7222.446/6714.858 µs. Peer 7230.515/6688.632, pair 7229.676/6722.237, sort 7214.782/6677.385, unroll 7170.240/6726.580, block 7087.427/6710.888, push 7227.461/6698.596, block-push 7089.273/6699.065. Mean of these two layers suggests 2.08 ms saving across 28 with block-push. Verify with all layers. First selector commit hook trimmed a trailing space in this report, preventing dependent device launches. Keep hook edits and run full checks again.

997fa8b680a, 72-worker selector harness committed, measurements queued. 1797691692 (.0390 board h) T4096 three-block depth, seven matched prefixes, all 35 updates and seven cache comparisons exact. Layer savings 22.86/3.66/570.20/503.33/59.48/995.16/1081.75 µs at prefixes 32768/81920/196608/200704/262144/811008/1044480. Interpolating the differences across all layers for chunks 8–255 gives 1.1468 s. Keep depth three pending the combined rolling test.

HTTP C7 estimate .04 h host and .07 h board. Relative to C6, use half_both for 4096 rows, medium_lead at 2048, joined projection groups and carry-low for one T128. Forecast .0021 s benefit per 4096 rows from 1797691506, .0325 s at 2048 from the isolated 1797681366, .003–.005 s from the packed joins. Two isolated T128 layers improved 115.9/49.9 µs versus split-rows32. Expect 1–2 ms single-user T128 gain before overheads. Test all flags and verify identical IDs, include a distinct plane assignment for the comparison. Adjacent projection report must verify all eleven valid lengths in each prefix, including six checks at window boundaries. Estimate .02 h.

1797691834 (.0242 board h), 811008 prefix with both loader ports. Eight exact heads and ordered selections. 12.493 µs/token incl readback, of which mesh index 8.483, scan 6.972, shared segment 5.494, vs 11.032/7.175/5.698/4.270 with four resident groups in 1797690784. Keep resident groups ahead of this combination for full-chunk trials. One-port control queued.

445 + 8 CPU tests passed. Three HTTP command dry runs accepted, worker settings independently reconstructed with the full launch environment, including PACK_JOIN which is outside weight_environment. Shared controls use half_both and medium_lead, joined attention, two GDP gates, 32 sparse pages and region 64. Compare carry-low with the C6 schedule for the combined trial. Host .023 h through verification.

1f8dee3880d. C7 queued with carry-low. Additional B16 index work estimate .50–1 agent h plus .04 h integration, .03–.05 h isolated trial and .07–.13 h paired replay. The last W1 credit normally waits on the first W2 issue. Use a final tagged barrier to release W1 independently. Hold 6 MiB W2 per layer until each of 24 index workers releases a dedicated reader, and test initiating the second group’s lookahead before key normalization, on immutable history only. Project 11–19 µs/layer reduction (.088–.152 ms) from 12.29 µs peak read time plus recovery of delayed scan start. Check ordered winner IDs independently on all user and rank slots. Skip IQ sharing alone at a 1.47 µs upper bound. 1024 cooperative CPU launches, 2304 plans and 21 offline Blackhole objects.

### Million-token twin projection teacher and expert tail

1797691921 (.0714 h) vs 1797675877. Twin-score kernel with both adjacent projections, same TP packet plan, half carry protection and 256 blocks. 189.5893 vs 194.0247 s through 1048064 (4.4354 s or 2.29% saved vs 2.61 projected). At 786432 the gain was 3.241 s, at 917504 it was 3.835. Through 1048576 including forced readbacks, 194.198 vs 199.481 s. All ten carry comparisons and all 536870912 bytes of fp32 logits identical, as were the position arrays. 482 scored, .0025428/.0083926 KL, 99.17% top1. Same sub-block limitations. 474.37 MB free per chip after capture (474372096 bytes), largest free extent per bank 55521664. Promote to HTTP testing at this length. Same numerical result as 1797690870 which separately tested the KV rotation. Host verification .014 h.

1797692179 (.0049 h), expert tail 12/12 exact L5,27,66 × P0,17,235,511 each with 20 shard comparisons. All 15 logged route checks exact including repeat. 75 rank-equality checks passed. Wait for full trace comparisons. B16 index prep actual .217 agent h + .038 review and integration. 446+8 CPU tests.

1797692196, .0384 h vs .07 h estimate, T1024. 28 expert layer comparisons on the same prompt with five-trial timing. Dual before/after 106.280/106.191 ms, medium_lead 83.224, medium_after 83.334, medium_replica 83.358, medium_plan 84.585. All exact. 23.01 ms improvement relative to midpoint vs 22.78 projected. Lead saves .683–.927 ms per layer vs first. Target conversation and extended prefill suffixes with 1024-row buckets. Standard profile does not enable this bucket. Host review .009 h.

### Low-plane transfers on the activation writer

Estimate .45–.75 agent h, .04 host h integration, .03–.06 h isolated, .07–.13 h integrated. Instead of moving whole workers, keep 54 KiB on the reader and put 30 KiB on the activation writer, for 24 selected lane-bank pairs per rank. UNPACK consumes CB2 before CB0 so two CB0 slots bound outstanding issues to the two CB2 slots even across parity reuse. Gate with compile time masks. No changes to activations, dequantization or arithmetic. Peak directed link estimate on 329 placement maps with 66.2% misses and three stripes moves 443.4→338.1 KiB and the eighth busiest link 359.0→291.5. At 43.2 GB/s and 20–40% exposure this gives .32–1.00 µs per group or ~3.6–7.7 ms through 28 layers. Extra writer traffic can delay TP and scatter. Probe W1, W2, both, fixed, balanced and with team-three. Agent .17 h, 1153 unchanged snapshots, 54 bindings, offline 40 signatures plus 16 controls and 24 paired equivalences, ASan/UBSan on 0–592 groups, 84 saved lane plans, 9 negative tests.

Low-plane controls 447+8 CPU tests passed. .018 host h. Keep disabled pending timings. 1797692335, .0245 h, twin-score with idle histogram, three relay slots and decode workspace at 811008. Earlier summary attempt just before completion failed its eight-result assertion. All eight complete, ordered IDs and heads exact. 12.570 µs/query with readback, mesh index 8.741, scan 7.246, shared tail 5.783 and wait 1.737 vs 11.032/7.175/5.698/4.270/.314 for the four-resident plan. Departing from the paired-depth result at younger contexts needs evidence over the full prefix. 245248 scan under test against 1797683131.
