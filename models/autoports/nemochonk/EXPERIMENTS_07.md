## Experiments from 15:00 UTC, 19 December

### 245248 extended scan failed a fixed KL bound

1797692423, .0603 h vs .08 h estimated, review .028 h. Only change from 1797683131 was extended-scan. Keep it off. The six-shard configuration adds near-threshold score refinement and canonical token order above 32768, changing the winner computation and attention reduction order relative to native compact selection. It improved admission for 245631 by 8.37 s, but the conditional mean KL exceeded .003. All 512 cold and restored predictions exactly equal, 245248 reused, and 2560/2560 exact comparisons in rotating lanes at 2/4/8/9/16 active. Independently recomputed each score in float64 on the original role mask and checked all IDs and positions. The divergence persists with the same restored prefix and repeated cold runs, outside the remap and sampler.

| Start | Count | Mean KL | p95 KL | Top 1 |
|---:|---:|---:|---:|---:|
| 245248 | 128 | .006898 | .017012 | 97.66% |
| 245376 | 98 | .003136 | .010362 | 100% |
| 245504 | 128 | .000669 | .002552 | 98.44% |
| 245632 | 128 | .003721 | .008729 | 97.66% |
| Full | 482 | .003635 | .008987 | 98.34% |
| Native full | 482 | .002615 | .008466 | 97.30% |

The sum of KL increased by .491706, of which .267337 was position 245733 and .106538 position 245267. At 245733 FP32 favors ID 1032 with .5541 vs .4451 for 157370. Native favors 157370 at .6148 and extended favors it at .8089. At 245267 both predict 34 at .8633/.9126, FP32 .7382. The same final 130 tokens at 245630 score .001383/.007860/96.15% native and .003664/.008655/97.69% extended. First top-1 disagreement between TT variants on those rows is 245738. At 245634 both favor 35787 (.49594/.50022) over 3771 (.47191/.46679). FP32 prefers 3771 (.51071 vs .45602). The next test moves the prefill boundary to the HTTP prompt end. The fast extension stays out even though top-1 improved. The standard profile, the original extended profile and the 1M BF16 profile use separate schedules.

d47fd44f06d. Dry-run C8 commands validated for standard teacher, conversation six-teacher, extended horizon, million HTTP and decode. Estimate .02 h host integration and .08/.05/.08/.16/.05 h board time respectively. Combine 2-port GDP gains and sampler region 64, half_both, carry-low, and medium_lead for 2048 and where supported 1024. Standard also uses pack-join, non-million uses sparse waves 32. For million combine KV phase, fused twin with adjacent projections, packetized TP, half protection and wave64_lag_compact_x24. Forecast first admission ~190 s from 1797691921, minus .5 s for expert reads and the remaining GDP reduction, with HTTP overhead to measure separately. Compare 8.0327 ms for seeded million decode. Verify register settings before submission.

### Early activation gathers in the expert prompt program

C8 dry runs all propagated the chosen options through launch, including both 1024 and 2048 on the conversation profiles. All model environment values equal between million HTTP and offline decode. The 245760 profile uses the original native scan. Device validation pending.

From 384 observations in 1797679950, W1 waits for PACK 2.419 µs, W2 send takes 1.891 µs. Assuming .8/.55 ready stripe fractions and .45–.65 utilization of 1.35/1.89 µs windows gives 4.1–5.45 ms/28, at .5/.3 readiness 2.56–3.79 ms. Probe early gathers into already reserved slots, issue only released stripes and leave pending reads with the existing wait and fence. Test W1 polling for up to four passes before CB16 is available, W2 latent issue right after CB25 release, independent and joint combinations with selector and low plane controls. Use wall cadence for comparisons since the early work charges different timing categories. Agent .17 h vs .25–.50 estimated. 1171 preserved snapshots, 72 full paired bindings, 18 modified signatures, 12 exact control objects, 84 saved plans, 0–592 groups, eight negative tests. Integration .04 h estimated, layer probe .04 h and full comparison .08 h.

448+8 checks passed .018 host h. 1797692641 (.0234 h) chained attention relay. Eight ordered rank and head checks pass. Compared to 1797687249, 12.587→19.323 µs per query at 811008, mesh index 8.393→15.511 and tail 5.409→12.615. Packet issue 4.195→10.814. Reject. 1797692725 (.003 h) B1 input mode 1 passed 12 comparisons ×28 shard arrays and 15/15 routes exactly. 75 rank equality checks. Await modes 2 and 3 and full timing.

Horizon verifier. Estimate .05 host h and .04 actual for implementation and testing. 450+8 CPU checks, including wrong batch order, repeated lane, wrong count, shape, dtype and position negatives. Recomputed both completed 245248 teachers against the same original reference including the shared 130 predictions. `python -m models.autoports.nemochonk.report_horizon <gold> <job> [<job> ...]` exits 1 on the comparison, as expected for the failed extension. The second pair uses exactly the same input IDs and gold rows by construction. For diagnostics, report the paired tail even if the full-session gate fails. The original fixed six-session command retains the same gates and spans.

1797692736 (.0397 h), T2048 across 28 experts at five trials. First and last 154.9078/154.8875 ms. medium_replica 117.8289 ms (37.07 ms saved vs 32.54 forecast), medium_after 118.2328, medium_lead 118.4334, medium_plan 123.6690. All layer outputs matched exactly. Replica wins 21/28 vs lead with a .6045 ms total advantage. Use replica at 2048 in C8r and retain lead for T1024. All five modified dry runs passed and every million-profile model environment variable agrees between HTTP and decode. Remaining validation includes same logits and HTTP results with these settings. Integration .009 host h.

0aef6bf7b36. B16 index isolated checks planned with and without ordered ID readback across P32768/4096/2048/511, a mixed inactive control, then all eight schedules and unmarked feedback and forward against the norm_joined routes.

### B16 activation transfer and shared projections

1797692879, b2d8499b03f, .0914 h vs .07–.13 h estimated. Unmarked 5×8 steps C32768, 13.6832 ms sampled DRAM. 20/20 matched 179200 earlier route IDs per replay, 18/18 paired comparisons of all 32 token slots, 4194304 logits and 179200 routes exact. Saved .3333 ms sampled with halves and shared expansion vs .329 ms expected from 1797687036. Forward likewise saves .4175. Benchmark used startup 3, stage 1, return 15, shared depth 3, physical B16 and full idle row execution.

| Schedule | Forward ms | Feedback ms | Feedback saving µs vs midpoint |
|---|---:|---:|---:|
| First | 16.1760 | 19.6832 | −3.5 |
| Distributed | 16.1091 | 19.5899 | 89.8 |
| Half rows | 15.8677 | 19.3931 | 286.6 |
| Down | 16.1035 | 19.6398 | 39.9 |
| Expansion | 16.0648 | 19.6125 | 67.2 |
| Both | 16.1894 | 19.6966 | −16.9 |
| Down and halves | 15.7970 | 19.3723 | 307.4 |
| Expansion and halves | 15.7603 | 19.3464 | 333.3 |
| Both and halves | 15.8651 | 19.4316 | 248.1 |
| Repeat | 16.1796 | 19.6761 | 3.6 |

C9. 70.727% isolated for mask 10. Expect up to 1.7% gain on B16 decode, no gain for B1. Validate with full bypass on inactive rows. Extend the layer sweep with 14 mask checks at each deep setting in addition to all existing patterns. Include inactive rows at the start, inside the batch and at the end. Require exact active IDs, gate weights and four-rank output, zero inactive route entries and finite activations. Both counters for a skipped row still advance when no terms are emitted. Test all eight integrated alternatives on the C8r worker, then HTTP with mask 10. 451+8 CPU checks passed, release parser and driver pass all flags through to the worker. C9 dry run differs from C7 in mask 10 and the 2048-row choice. Estimate .04 host h, actual .036, .025/.095/.07 board h for the three tests.

1a774b0df47, C9 validation chain queued at 15:15:46. 1797693209 (.0212 h), rolling adjacents at six prefixes with the 7680-entry extended cache. 42 layer comparisons and six exact cache checks. Savings per layer −5325/−2852/+1702/+1673/+1254/+1061 µs at 0, 28672, 32768, 81920, 196608 and 241664. Project .3410 s saved through 60 T4096 chunks, .6027 s if restricted to chunks 8–59. The extended-scan accuracy regression excludes that branch for now.

1797693286 (.00445 h), the originally lost T384 check with pipelined KV and per-row exponent handling, confirmed relaunched. Seven of seven exact output heads and index arrays. P0/2027/2047/8192/16384/32384/32671 including readback .508/.656/.660/.801/.985/1.441/2.691 ms. Vs .1–.2 ms larger 1797682019 at shared P16384/32384, that earlier trial used spare KV. Keep tie cases and the full 4096 paired comparison in the queue before attributing any speedup.

1797693302, .0235 board h. Chain relay plus feed-ahead, all eight rank/head checks exact at 811008. 19.393 µs/query with index readback vs 19.323 without feed-ahead, 15.511 mesh index, 14.035 scan, tail 12.621, issue 10.804. Reject both. C8r million decode and HTTP chain queued at 15:17:40, references 1797679812.

### Recurrent gate precision

1797693386 (.0442 board h), wider gates in both paths. 2770 cold rows identical to restored. Strict report recomputed every bucket and exited 1 on two failures. This isolated change cannot solve the control or the forced extension. Continue with normalized inputs, projection history and TP precision. Review .015 host h.

| History | Scored | Mean KL | p95 KL | Top 1 | Gate |
|---|---:|---:|---:|---:|---|
| Short | 354 | .0010565 | .0039576 | 98.588% | Pass |
| 32768 | 482 | .0019496 | .0055637 | 99.170% | Pass |
| Agent 33811 | 512 | .0020855 | .0076033 | 99.219% | Pass |
| Tool control | 128 | .0035346 | .0209503 | 99.219% | Fail |
| Tool reply | 720 | .0018343 | .0095705 | 98.333% | Pass |
| Clipped forced continuation | 514 | .2092568 | 1.0245909 | 89.105% | Fail |

T4096 GDP follow-up estimate 1.6–2.5 agent h, started 15:18, .02–.05 h layer, .04 h paired. 1797691446 observations suggest each wave costs ~50 µs, split W1 stripes last to write in roughly 80%, roughly 49 µs each for W1 and scan and 52 for W2 at nominal clocks. Ranks have different local cycle rates. Target 2.6–5.2 µs saved/wave ×64 ×31 layers = 5.2–10.3 ms on full prompts by reducing backpressure on multiple paths together.

1797693546 (.0439 h), T128, 11 trials. Compared all 28 layer outputs. Aggregate expert time 31.109/31.118 ms split-rows32, hold-latent 31.057, hold-products 30.688, hold-both 30.652, hold-early 30.237, hold-trim 30.186, hold-faces 30.208, hold-twin 30.310, hold-banks 31.688, hold-lanes 32.016, dot-five-all 31.983. Holding plus earlier panels saved .876 ± .033 ms (paired t interval across layers), vs ~.84 ms extrapolated on L5/27. Trimming adds .051 ms to the benefit, small compared with ~1.4 ms projected from planes-all/low. Await all-layer plane timings. 28/28 wins over midpoint for both hold-early and hold-trim.

1797693704 (.0150 h), B1 T4096 on million pool, dense pipeline 18 plus output alias. All 262144 logits at prompt end bitwise exact vs 1797681927. .433119 s vs .435887 on one sample, 18.382 vs 18.265% FPU, synchronized dense .015571 vs .015987 s. The two changes together raise minimum measured free L1 from 320 to 2368 B. CBs 737280 for dense, 739328 for attention and peak 747520 on another program. Earlier layer timings 1797687387 attribute the improvement to pipeline 18. Keep that setting, omit alias unless a measured L1 need changes. Review .009 h. Low planes and opportunistic gather probes queued on 1a774b0df47, including paired full-prompt replays.

### B16 remap and terminal accuracy checks

1797693759 (.0236 h), concurrent C1 four teacher streams with twelve independent distractors over 512 physical steps. All 1920 rows equal to 1797647910 including unscored rows, 2013265920 logit bytes and corresponding positions compared bitwise. FP32 scored counts 482/354/482/512 at short 0/128, 32768, agent 33811. Mean KL .0017361/.0010805/.0018706/.0023181, p95 .0050411/.0041242/.0060213/.0069832, top 1 98.55/98.02/98.13/99.22%. All pass. This replaces the lost prelaunch concurrent check. Follow-up candidate remains queued.

Horizon-tail release command, host .04 h estimate and .031 actual. Extract last 130 prediction rows of the original reference in memory. Require original contiguous positions and mask counts and leave the existing full command intact. Independent comparison against the saved capacity_245630 fixture matched all 245760 tokens and mask entries, 130 positions and 136314880 bytes of logits. 453+8 CPU checks. Added the reproduction commands in README. Archived the experiment record from 09:34 to 15:00 with an exact check on all 821 lines.

1797693845 (.0447 h), rotating 16 rows under pooled pilot and pilot lanes at 1M. Compared to the same pilot without rotation, savings in µs per layer at P32768/81920/196608/200704/262144/811008/1044480 of 1772/1762/1505/1451/911/1608/1565. All 49 residual and activation cases exact, all seven cache checks exact. Project 2.7757 s through the last 248 chunks. This comparison shares launch savings with other rolling designs, so use the absolute paired timing when comparing across variants. Host .006 h.

### Shared branch precision

1797694006, 1a774b0df47, .0356 h on device, .006 h review. Wide shared projections, all 2770 restored logit vectors reproduced cold. Strict six-teacher command failed on the three tool cases. KL mean/p95, top 1 in % follow in the same order as the gate study. Short .0009913/.0038142, 98.305. C32768 .0028745/.0057897, 98.340. Agent .0022613/.0090645, 99.414. Tool control .0052498/.0279546, 98.438. Tool reply .0019044/.0104323, 98.472. Clipped .2012956/.7932747, 89.494. Leave this independent change off.

1797694135 (.01945 board h), instrumented B1 C32768 3×10. Control 6.2445/6.2458 ms, one port 6.1994, two ports 50/49/48 kcycles 6.1972/6.2024/6.2133. Midpoint gain .04795 ms vs .0465 measured unmarked in 1797689449. GDP 1.8603→1.8127 ms, attention 1.07985→1.0784, MoE 2.38565→2.3876, dense .3635→.3636. 8400 feedback routes, 262144 logits and both token entries exact. 75.360% at 6.1972 using 4.6702 ms floor, different staging from the pure sparse-waves optimum. Review .008 h.

1797694205 (.0036 h), T384 direct index ties. Exact ordered IDs and heads at P32385/32768/48768/48769/49152. Stress timings with readback 5.6014/5.6699/8.0796/8.0795/6.4793 ms. Ordinary data 1797688022 at those positions 1.6491/1.6539/2.0596/3.1094/3.3513. Keep normal timings separate from adversarial ties.

Estimated .08 host h to centralize the C9 and million C8r schedules behind one release validation flag. Keep all baseline and first candidate checks, extend action coverage, compare settings independently against the queued commands. B16 transfer forecast .33 ms, B1 two-port gains .047 ms, concurrent effects still under test. No release default decision from this wiring change.

### Combined launch and long-cache controls

1797694219 (.0212 h), marked B1 using explicit attention events, no stagger and no sparse expert staging. 30 steps, 4.6702 ms floor. Control 6.4327/6.4289, late16 6.3827, early0/32/64 6.3907/6.3788/6.3822 ms. Attention time .9234→.8525 ms, GDP 2.00575→2.0309. Early32 saves .0520 ms on this baseline, 73.214%. Tokens, 262144 logits and 8400 routes matched. Retain the two sparse waves instead since 1797690233 shows a .0541 ms penalty when both are active on the faster baseline.

1797694295 (.0242 h), paired pilot lanes with three relay slots. Eight exact ranked selections and heads at P811008. Compared with 1797692335, host 12.570→12.406 µs/query, mesh index 8.741→8.381, direct 1.450→1.114 and tail 5.783→5.758. The four-group resident control (1797690784) remains faster at this prefix, 11.032 µs/query. Host review .010 h.

The --tuned launcher resolves each worker using one profile across all measurements. 454+8 CPU checks. Compared the worker environment with the previously composed C9 standard command, C8r million and C9 conversation/extended settings. The first comparison attempted to create two views with the same temporary name and stopped at an existing tekken link. Created independent views, verified all 100/96/98/98 model fields respectively including each view's burst marker. The C8r session commands lack the new transfer mask by design, the two C9 sessions include mask 10. Host integration .035 h. Approval of defaults still depends on served and precision comparisons.

In a separate GDP study, an agent's git apply --check under a scratch path returned invalid path with parent directory components. Another inspection was aborted before dispatch around context rollover. Neither was retried. No recorded automatic approval rejection on these two operations.

1797694383 (.0506 h), 179200 identical routes per replay, 8 paired checks each 4194304 exact logits, 32 token entries and 179200 route IDs. Control B16 C32768 feedback midpoint 19.66865, split 19.6585, fast 19.6698, split-fast 19.6565. The .01215 ms best gain (.062%) comes with a .0145 ms loss in forward time. Prefer the transfer experiment at .3333 ms benefit. No rank override.

### Reduce W1 edge packet count and redundant gate products

5d3ef637a36 launcher committed. GDP handoff .28 agent h vs 1.6–2.5 estimated. Owner review and integration .025 h estimated, .022 actual. Under X24, measured 454 of 576 last writes on stripes 24 and 30. Late split cost 6.84–7.11 µs vs regular 3.59–3.73. Phase medians corrected across ranks, W1/scan/TP 49.95/51.24/51.90 µs. Combining the three changes projects .76–8.45 ms, center 5.56 ms over 31 layers at T4096 if the links do not set the pace. Device estimate .02–.05 h for individual modes and .04 h full pairs.

- Bit 83 combines W1 edge stripes into 2048 B packets. 2688→2016 packet writes/wave, +86016 B.
- Bit 84 compacts four query rows from sixteen into a gate product buffer in parallel with scan. Only two products instead of eight.
- Bit 85 reuses scatter destination offsets across the four rows per token. Same packet order.

Reviewed the generated kernels and integrated the nine synthetic source files with exact before and after manifest hashes. The scratch relative-path check remains unexecuted past its initial error. Offline 49 Blackhole objects, seven controls byte-identical. 1728 scanner interleavings, 8388608 products, 16777216 normalized outputs CPU exact. 454+8 checks passed. Start with all three single modes plus edge+query, all, and all with rolling adjustment, control on both ends.

### Check short reads and routed precision

1797694566 (.0414 h). Paired against hold-early and its repeat, flow-16 wins all 28 layers, sums to 29.620 ms, saving .601 ms (.076 ms paired 95% t half-width). Flow-8 saves .468, reuse .395 and both .364. Two and four lose .323 and .052 ms, one-sided changes lose at least 3.5 ms. Compare the winner against the low-plane path for end-to-end TTFT.

1797694715 (.0028 h). Region 128 with penalties passed the exact steps, B4/8/16 47.66/249.71/366.26 µs vs compulsory reads 4.096/8.192/16.384 µs. Penalty-free timings decide the greedy default.

Routed precision review .016 h estimated, .013 actual. Both variants already passed isolated L5/27/66 at B1/2/4/8/16. The six teachers have only seen other changes to date. The lead-stripe variant precludes this experiment, and is disabled here. Bit 1 splits the latent, 2 widens expert inputs, 4 adds scaled FP16 transport. Compare 7 then 3 with the same conversation flags, .04 h board each. This tests decode, leaving the prompt fixed.

### Combine short read bursts with route reuse

Correction to the preliminary progress note. The unit of flow-16 is KiB per packet, not tiles. Per 96-tile expert read each worker fetches 55296 and 30720 bytes. The split-reader loop in plane_transfer.hpp uses twelve packets per plane when packet sizing is absent. The 16 KiB configuration uses four then three including seam handling. The .601 ± .076 ms gain and .395 ± .104 ms for slot reuse are upper estimates before overlap. Try both, separately with the existing two-network low and high plane variants, with 8 KiB as intermediate. Project 0–.60 ms over reuse alone, at most about 1.25% of B1 48.19 ms TTFT. Estimate .025 h implementation and .037 h board.

1797694726 (.0411 h). The wide dense teacher run restored all 2770 positions bit for bit against cold. Short, long and agent pass, p95 .0038424/.0062695/.0080532. Tool-control .0052272/.0262639, tool-reply .0022583/.0117906, and clipped stress .2393828/1.1278685 all fail. Reject this remedy. 1797694874 (.003 h) dense TP at L1/3/69/71 takes 98.713–99.109 µs with 74.39–74.69% DRAM. 1797694885 (.002 h) region 128 penalties again passed exact, B16 366.39 µs. Packet implementation .015 h plus tests.

67fdff4b413. 455+8 host controls passed. 1797694892 (.0259 board h) reproduced 24 snapshots at T4096. Control L5/L27 7221.467/6723.230 µs versus hop changes 7235.756/6701.494 and ranking on the peer 7230.127/6665.709. Mixed paths, including both rank variants, took 8030.797–8807.137 µs. Individual path changes cost at least 717.68 µs. Await the full sequence before retaining a ranking change. Host comparison .006 h estimated, .005 actual.

### B16 timing controls

Measure whole-program instrumentation cost at 4096 and 32768 with standard pool and seven 16-step trials. Expected timing spread within .2 ms on a 20 ms step, estimate .08 h board. Compare unmarked feedback to full sampled measurements.

1797694985 (.0375 h), pool-b16. All four replays match, each 501760 route IDs, 4194304 final logits, 32 token values. At C4096/32768 forward 15.3324/16.0582 ms. Feedback 18.9983/19.8869 ms against 13.4544/14.1114 ms, 70.819%/70.958%. Forward marker changes −.0020/−.0019 ms, feedback +.0070/−.0017. These are measured at different expert unions than the 8-step tests. No marker correction applied to unmarked times.

### Sixteen long-document arrivals

One independent million-token prompt with output budget needs 1048608 × 10240 bytes including one guard page per chip (10.0003 GiB). Sixteen require 160.005 GiB per chip before weights. The capacity substitution in the speed skill uses B1 for seeded decode. For HTTP additionally time sixteen simultaneous clients against the single-slot worker, and include waiting in TTFT. Project 16 × 190 s, .85–1.05 h on device. The server admission limit stays at one. The service cannot serve 1048576 input plus 128 output within its context. Test 1048448 plus 128 over HTTP.

Found a launch error during review. The release command for the million profile asked for a multi-row route audit which requires at least two worker slots. A pre-existing queued experimental script has this flag too. Leave the recorder's arity guard intact. Use it for standard traffic and use the known union of exactly ten distinct expert IDs at each physical B1 step for million. Independently verify each actual slot, context in order, payload length, active count, preemption, and number of physical steps. Forecast .08 h development and control replay.

458+8 CPU controls passed. The new single-slot accounting validates saved 1797629800 at T128/32768/1048448, 127 steps each, reconstructing 4.371200/4.532220/5.449407 ms DRAM time for those older weights. Missing steps, incorrect position, stale metadata, multi-row submissions, and host fallback all trigger errors in new tests. The tuned dry run for http-queue resolved 16 clients at 1048448 + 128 with a single 10737745920-byte pool per chip. .046 h host through validation. Measure the queue when release settings are fixed.

1797695121 (.0408 h), local-split delivered a .825 ± .030 ms T128 gain over dot-five-all with its repeat (paired t, 28/28 wins). Route-only .285 ± .045, 27 wins. 31.142 ms vs 31.967 midpoint control. The later flow, plane and packet probes already include local-split.

### Rolling DSA with pooled pilot reads

39d53ec7d2d. Started DSA study at 15:49:24 UTC with a strong xhigh agent. Allow 2.6 agent h for a new exact plan using CPU checks only. The owner will test hardware.

1797693845 saved an estimated 2.776 s for ordered rolling over 7 prefixes. 1797687826 separately projected 2.07 s benefit for the pooled pilot. 1797690784 estimates up to 4.78 s for four resident groups versus previous long-window controls, pending the paired result. These estimates overlap. Test pooling with the exact default candidate's twin score, six rolling scans and fused projection endpoints at full T4096. Forecast .07 h board, .06 h host. Preserve the current schedule for shorter layers.

Three combinations added off by default. pooled_twin_adjacent uses the sample lanes and pool only. resident_twin_adjacent uses four resident groups, PACK, idle counters, hit path and early feed. resident_pool_adjacent combines them. Each uses the twin scan with one-deep relay and both rolling edges, no extra decode workspace. Run all across P0–1044480. Estimate .07 h each on hardware. .029 h host implementation and review through passing 458+8 CPU controls.

1797695269 (.0664 h), B16 C32768. Reference 19.6667/19.6664 ms feedback. Earlier expansion slots cost .2272/.2320 ms. Split ranking plus earlier slots costs .1866/.1799 ms. Split fast alone 19.6507 ms, .01585 ms gain, .01135 ms forward cost. All 14 route checks against saved 179200 IDs and twelve paired exact logits, tokens and routes. Keep earlier choices.

### Relay, resident and history precision checks

defd9c9e0c7. All three one-slot combinations queued. 1797695508 (.0039 h) GDP wide gate and TP, full plus masked. B16 L2/34/70 126.216/126.179/126.287 µs. Exact replicas, 1003–1134 of 49152 output words differ from nearest BF16 diagnostic per replay. Seven nonconsecutive inactive lanes retained state at each layer.

Based on 1797690784, an earlier cutoff for the resident path could save 1.0–1.2 s at 1M under linear scaling from the 811008 result. Overlap of histogram work in the resident loops targets another .7–1.8 s (hide .12–.30 µs over 6.0 million queries). Delegated CPU studies estimated .35–.6 h and .5–1.1 h, respectively.

Queue planning .012 h host actual vs .02 estimated, using historical job lengths and active wait order to include the rest of each script. About 165 minutes at recent medians, subject to different trace and cache costs. Reserve separate trials for final acceptance.

1797695523 (.0386 h), 7 exact cache comparisons and 35 exact updates, normalized inputs and residuals. Initial summary at 15:54:06 made before the final cache check failed as designed. After completion the strict report found the chained two-page relay slower at all seven prefixes. Losses of .127/16.593/12.261/18.850/19.838/22.475/18.973 ms per layer project a 38.6866 s increase over the million-token sweep. Reject.

T4096 DSA previously used 76.192 ms against 5.683 ms FPU floor. Commissioned a complementary CPU kernel study on short prefixes with a strong xhigh agent at 15:54:40 UTC. Allow 2.4 agent h to look beyond the adjacent projection trials.

1797695662 (.0239 h) at 811008, balanced readers and blended packing. All eight exact ordered IDs and output heads pass. Mean time including readback 11.5494 µs/query, index 7.4737, scan 5.9986 and shared segment 4.5652. Four resident groups remain ahead at 11.0320/7.1749/5.6984/4.2704. Earlier timing parser used field 5 including the unit. Corrected to read the numeric fourth index and independently reproduced 1797687249 and 1797690784.

### Restore decay broadcasts after the input format changes

1797695748 (.0031 h) at L0 failed the unchanged FP32 check, despite bit equality with the compact control. First step .003188 relative update error. Position 17 .206411 with gain .853840, first four .996094/.503906/.648438/−.324219. 1797695760 (.0033 h) T512 prompt windows still pass. Protected six-teacher 1797695772 has 46.53% top-1 on the full tool reply and p95 KL 6.912, while restored and cold agree.

Hypothesis from CPU replay with saved FP32 state and convolution taps. Discarding all history gives relative error .66446, removing all state gives .70538. Halving prior state gives .20797 but misses the first four entries. Replacing the three decay operands with zero gives a constant decay of exp(−exp(0) × softplus(0)) = .5. This predicts .20530 relative error and .85559 gain, first four .9945/.5042/.6531/−.3244, close to measured within projection precision. Decay cannot affect the all-zero initial state. BF16 scalar broadcasts go through SrcB. The compact path restored only SrcA after configuring both source formats for binary16. Match the existing prefill rule and restore both in this mode before the broadcast. The release controls with BF16 history compile unchanged. Estimate .08 h investigation and repair plus .015 h isolated and .05 h per session trial. .042 h actual through diagnosis.

The strict report for 1797695772 (.0464 h) failed all six accuracy bounds. Top-1 short/long/agent 47.175/34.025/29.102%, tool control/reply/clipped 46.094/46.528/43.385%. Confirmed scalar uses B2D in tt_metal/hw/inc/api/compute/bcast.h. CPU suite 458+8 passed. Launch an unchanged test with the two-source fix before either protected or standard mixed precision teacher comparison. All failures remain in the ledger.

The earlier three-phase DSA study has a first incremental patch at .17 h, 35 offline builds. Defer integration until after submitting the history fix.

### Carry the long-window resident path into the middle range

25e8e2ebd27. After the position-17 failure the B1 correction replay is ahead of the two wide normalized input comparisons. Separate B2/4/8/16 tests and prompt alignment cover the three controls that did not run past the original assertion. Later teachers without widened normalized input will also see the new source at snapshot time.

The three-phase case applies to full windows starting at 262144–491008. The final 81920-per-shard cutoff lies at or beyond the common upper bound. Use the existing four-phase case from 524288, and the established fallback elsewhere. Preserve exact input counts, choices and outputs. The barrier target is twice the live phase count times four resident lanes plus one. Change off by default. Preflight 753666 starts, 1080 descriptors, 144 rolling assignments, 23899415 ordered key and ID comparisons, 35 offline builds. Estimate .025 h integration, .046 h comparing eight actual heads at P262144, .045 h synthetic boundary tests, .06 h for the first paired T4096 probe. Estimated .97–1.17 s at T1048576.

1797695940 (began 15:59:00 before the fix), unprotected GDP. Reproduces the same failure. Mean KL 2.1520 short, 2.8514 long, 3.5787 agent, 2.0223 tool-control, 2.4065 tool-reply and 2.5999 clipped. Six strict failures. These two faulty precision runs will never serve as speed or quality candidates.

Three-phase implementation review and checks .025 h, .025 estimated. 458+8 checks passed and the formatter condensed one constexpr function. Verified the P262144 capture files exist before launch. Paired and rolling probes use 258048, 262144, 327680, 393216, 487424, 491520, 524288, 811008, 1044480. The separate synthetic trials include 491008 and partially filled windows at transition points.

### Limit the weight cost of more precise recurrent projections

26a098225c1 queued real, tied and short-window transfers and paired six-shard traces. Also started the xhigh output scheduling study at 16:04:47 UTC. Allow 2.4 agent h for exact T4096 MoE output and TP improvements. Baseline half_both takes about 190 ms versus FPU floor 42.7 ms.

1797680600 with all 31 later GDP layers promoted reduced mean and p95 KL on the 128-token continuation of the complete tool prompt to .002789/.013100. Mean passes. P95 remains above .010. Evaluate partial protection on the same six teachers against the tuned baseline, distinct from trials changing the history format. Reuse the existing 4096-row FP32 sensitivity ordering. Preserve the five or twelve most sensitive layers, leaving other weights unchanged. With 3364 more BF16 columns instead of 1.0625-byte weights, each promotion adds 3364 × 3072 × .9375 / 512000 = 18.9225 µs to the per-chip read floor. Five, twelve and all cost 94.6125/227.070/586.5975 µs respectively. The first two move the floor by about 2.03% and 4.86% at B1 C32768. In all cases disable stagger only when the launcher requires it for the alternate weights. Dry run verified identical measurements and 67 identical weight flags, only protection and stagger differ. .02 h estimate host, .016 actual. .05 h board per setting.

1797696098 (.0877 h) per-stripe routing at B16 C32768, 20 × 179200 identical route IDs versus saved readback. 18 paired exact logits, tokens and routes. Control and repeat 19.6688 and 19.6684 ms feedback. Lanes 1–8 add 53.1/1.7/38.9/36.6/192.2/328.4/542.5/577.6 µs. Forward also regresses by 130.5–425.6 µs. No change to lane placement.

1797696414 (.0041 h) wide normalized input with mixed shadow W1, 512 rows. L0 and 34 exact on all normalized inputs, projections and history words. B1 and B16 match throughout. Prompt state versus decode relative .000389/.000378. Prompt residual relative to FP32 .003243/.002739 versus B1 .003122/.002685. This uses the original history representation. 1797696429 initial aggregation while compiling failed on an empty sample list. Require 28 layer records after job exit for any decision.

### Release pass sizing

Prepared a local command ledger for the acceptance pass in .028 h vs .04 estimated. Only the supervisor launches board jobs. It uses the same trajectory as the original served check, references the actual solo snapshot for the concurrent comparison, and records each output directory. Dry-ran both combined and original schedule resolution. An initial short preview closed stdout after the first line. The complete per-group dry runs succeeded. Based on prior elapsed times with allowances for capture and the new long-document burst, plan 35.3 device minutes for the standard group, 33.5 for long document checks, 46.2 for sessions and agentic replays, 20.5 for short evals, 64 for API plus queue and 200 for long evals. Sum 399.5 minutes excluding separate verification. No new results claimed yet.

1797696429 (.0436 h) T128. At 28 layers pulse-zero saves .486 ± .226 ms (24 wins), pulse-up .480 ± .177 ms (24), pulse-eight .235 ± .020 (28), pulse-join .228 ± .023 (28), and pulse-all costs .701 ± .116 ms (no wins). All deltas use two hold-early controls. Compare pulse-eight with the best burst plus dual-queue options after the split-plane runs.

### Dense attention page reuse

T384 DSA L5 in 1797693286 spends 179.4/187.0/330.4 µs gathering sparse projections at P8192/16384/32384. Dense at 2048 has 48.55 µs QK and PV FPU floor at HiFi4 on the last worker versus 180–230 µs inclusive of gather and softmax. Have 48–64 workers each stage a 32-token dense KV page once and read the existing tilized bytes thereafter. Estimate 1.3–2.9 ms off cold T4096 and 6–12 ms off T32768 above pipe-kv. No change to sparse ordering. Independent follow-up will use otherwise idle scratch for more local KV pages.

Estimated .6–1.1 agent h for dense pages, .255 actual to first patch. 4596957184 source bytes compared, 2129920 ordered tile MACs, 32768 modeled schedules, 1248 mock rank descriptors, 28 offline builds with seven unchanged controls. Owner review and integration estimate .03 h, .035 h isolated trial, .07 h each paired. Demand all ten additional partial-length checks from the window report.

Verified SHA256 and changed only the scheduled DSA sources and report checks. 459+8 CPU tests passed. Owner integration .022 h. Use the isolated twelve-prefix trial followed by paired T4096 at five prefixes on the pipeline, then four prefixes without pipeline. Each launch remains conditional on success of the preceding command.

* 16:14 UTC, 1797696587 (0.0439 device h). T128 planes-all took 28.872 ms across 28 expert blocks. Savings against paired hold-early were 1.343 ± 0.379 ms (95% t interval across layers, 28 wins), trim 1.125 ms and dual 1.088 ms. Retest in combination and end to end before selecting.
* Resident-bin test (CPU forecast 0.5–1.1 h, actual 0.23 agent h and integration ~0.04 h, device estimate 0.14 h). Model of feeder costs from 1797690784 and 1,024 rows at P811008 predicts saving 0.125–0.250 µs/query or 0.52–1.05 s over the last 524288 queries and eight layers. Advance the private histogram only after issuing all four score packets or both reads, retain cursor checks, reset on compaction and fall back to a fresh count on short progress. CPU cooperative simulation checked 78,336 histograms, 27,260,495 ordered key and ID pairs and 15,095,257 reused counts. Two monotonic or wide-range fixtures had no reuse, verified fallback and added separate positive checks. All 14 disabled offline objects match. Synthetic tests require real-board validation. Off by default.

### Combined schedules and product addresses, 16:16 UTC

3cc584b951d, 459+8 host tests passed. Resident-bin exact, tie, tail, paired and rolling cases queued. At T128 a four-row activation fetch with handoff conflicts with the short_eight guard. Keep the guard. Isolated four-row gain 0.235 ms is well below the 1.343 ms from handoff. Varying the handoff distance 2–4 on dual changed the 28-layer sum by just 0.016 ms. Limit the search to permitted packet and handoff choices already queued.

C6 1797696745-fca2076f12, .0556 h. Applied batch-idle 2, GDP gains 2, fold, wave64_lag_compact_x24, sample region 64, split-rows32, sparse waves 32 and split vocabulary to 1797683832. All 11904 HTTP token IDs identical. B1 T128/4096/32768 now 173.405/169.629/165.714 t/s with .045115/.389830/3.413430 s TTFT. T128 meets COMPLETE (92.19% BF16 speed ceiling and .531× TTFT limit). B16 56.008/37.243/164.262 per user, 895.790/198.081/31.948 total decode, .270231/4.511828/34.927340 s TTFT. At T32768 requests largely complete in series. Host sampling 0/4346 timed steps, 0/93 first tokens. All six speed and TTFT pairs improved.

Product addresses. Estimate .4–.9 agent h (.20 h to first patch), .04 h integration, .06 board h. Interleaved eight-bank table plus unicast state reuse saves 19 instructions per W2 output, 9 per latent read. At 26.7 rows and 1.35 GHz this prices at .55 µs/group, 3.3–5.2 ms per full prompt chunk conditional on W1 overlap. Keep the CB17 drain, acknowledgments and watermark. CPU checks covered lane lists for all 28 layers, counts and nine mutations with sanitizer and offline Blackhole compilation.

609eccfa832. Product table host 460+8 tests passed. 1797696946 B16 C32768 active mask df76 (.0454 h) unmarked controls 17.3844/17.4064 ms feedback, short 17.3673, bypass 17.2348. Gain .1606 ms feedback and .1326 forward with bypass. Six matching sets of 179200 routes, 32 IDs and 4194304 logits. Favor bypass for staggered decodes.

### GDP prompt rank products

Estimate .25–.50 h integration, .02 h isolated and .14 h paired accuracy. The four-rank CPU replay with binary16 W1 and W2 rank outputs and ten-bit normalized inputs projected .001846/.008930 on tool control and .001163/.005653 on tool reply. Existing --gdp-tp alters only decode. Cover the helper projections in the fused prompt as well. Same bytes and synchronization. SFPU costs at T4096, 32 workers, 1.35 GHz and about 20 instructions per 32 values for encoding are ~182 µs per layer, plus a four-input decode estimated at 40 instructions or 364 µs, ~17.5 ms across the 32 layers if fully exposed. Compare against unchanged prompt and decode separately. Leave disabled pending accuracy, cohort parity and throughput tests.

461+8 CPU checks. GDP prompt partials added in helper-down kernels only. The SFPU encodes all four 16×16 faces before the existing untilize and decodes before either ordered pairwise sum. Preserve BF16 for non-helper diagnostics. Test against mixed and fully protected GDP W1. Integration .031 h. T128 1797697110 (.0500 h). All 28 low-plane cases improved over hold-early, sum 28.596 ms vs control 30.217, 1.621 ± .316 ms paired 95%. High plane under the same reuse and fast rank conditions cost 1.395 ± .080 ms. Keep low pending the packet and HTTP tests. The interim report before all 28 layers were present failed its completeness check as intended.

### Adjacent K and V reuse

Use the existing 80-page early-weight allocation while decode is idle for the first 15360 rows, and CB52 for the 12288 most recent rows. Every independent prompt chunk starts fresh. 28 synthetic Blackhole builds, 5632 mock descriptors and 970 schedules per gather with partial tails passed. Disabled binaries unchanged. Agent .425 h through the first patch. Owner review and integration estimate .06 h and isolated + paired .13 board h. Sum of reads across windows assuming uniform attention, 512 selected rows per token per chip, predicts a reduction of about 62 ms at T32768 before overlap, plus 5.67 ms from carrying contiguous prefixes across 384-token windows. The latter contributes just .236 ms at T4096. Check all IDs, cache and projections. Full-prompt probe requires model-owned scratch shared with the head and each decode projection, no borrowers between windows.

1797697290 (.0253 device h) P811008, twin-pack relay depth 1 without resident-four. Eight exact heads and rank ID checks. Mean host 12.5361 µs/token and latest index arrival 8.6501. Adding resident-four alone in 1797690784 yielded 11.0320 and 7.1749. Confirm on rolling prefixes.

d0acb661cb1 accepted. Both held and whole-prompt probe patches applied with recorded SHA256s. An interpolation mistake in the local command string dropped the end quote of the unit-test discovery expression. No tests started from that line. Using the intact discovery function gave 462+8 tests passed, including all twelve mandatory extra edges in held-window reports. Estimated .06 h integration, actual .033 h.

1797697382 (.0150 h). Paired split projection over ordinary adjacent with profiling. All required edges, caches and outputs passed. The change lost 67.45/81.49/21.67 µs per layer at 0/12288/28672, estimated +3.8 ms at 32K. Do not enable.

### Recover source order after ranking

Dry-run of the original patch found three conflicting host hunks after adding the held workspace. Apply the regenerated patch against this tree. Two read-only tool calls (sum header inspection and patch comparison) aborted before dispatch as agent updates arrived. No command ran in either case.

Estimate .4–.9 agent h (.13 h to first patch) plus .05 h integration and .12–.17 device h. At P811008 the modeled instruction count on 1024 rows falls 107038→49624, including mapping, compaction and local copy. Conditional gain .082–.189 µs/query or .52–1.19 s after 262144 over eight layers. Preserve the original tail positions in the unused end of ID memory only when ≤5120 total candidates. Check order and cardinality before committing. The radix fallback still handles inversion, repeated ranks and insufficient space. P811008 proxy reproduced 8388608 IDs on 4096 rows, including the two inversions, and 57176 rescores. 311 negative configs, 26 CLI cases and 432×3 descriptors. Disabled ordinary and resident builds identical for all 14 objects.

e204d06d271 passed 462+8 host tests. 1797697436 at d0acb661cb1 (.0525 h), T4096 28-layer partial-row sums. Paired front_peer control and repeat 193.973/192.034 ms, half_both 189.974 (3.030 ± 1.054 ms saved). partial_half_dots 189.800, only .173 ± 1.320 ms ahead of half_both with 13 wins. Keep half_both. The long attention agent reports a supplemental comparison of the older fused source-order pair aborted before dispatch, unrerun. The later held layout checks cover 316 negative CLI cases, enabled binaries identical to the previous patch.

### T4096 weighted sums

Estimate .3–.6 h, first handoff .13 agent h, integration ~.05 h, isolated .02–.04 board h and full .03–.06 h. On eight sum workers move product pulls to NCRISC. Read 16 gate pages in one contiguous request and allow two buffered writes while draining both halves at the original watermarks. Replay with 20–40 µs/panel saving projects .56–1.12 ms with full exposure or .10–.56 ms accounting for the TP half-panel dependency. Test on top of the unchanged peer and product paths. 44 offline Blackhole signatures, 22 controls unchanged, 1213 unmodified launches and 72 paired bindings, 14 schedule tests, 3-thread sanitized replay and 11 mutations. No precision change.

463+8 CPU tests passed. Also bound the next resident trial using the 1024-row feeder simulation. Three relay credits rather than one with resident bins forecast .52 s additional saving (.19–.81 s) above 524288 for a 1M prompt. Estimate .04 board h. Changing R2/W2 lead with six slots would yield only .02 s and R3/W2 with seven slots .22 s at most in this model, so avoid additional allocations.

d528229eb9a. 1797697626 (.0403 h) controlled comparison of resident-four against ordinary pulls on seven prefixes, projected 5.2937 s saved at T1048576. Loses .472–.568 ms/layer per chunk on the five points through 262144. Saves 5.549 and 6.898 ms at 811008 and 1044480. Separate compiled traces under 262144 would reclaim about 0.27 s based on these measurements. Check early resident scheduling before adding trace storage.

### Reuse peer coordinates on contiguous attention ranges

Long attention agent total .66 h. Held + dense + coordinate agent .558 h at first quick handoff. Estimated .3–.55 agent h for the latter incremental change, .04 h integration and .1 h device. At P8192 in 1797693286, K delivery took ~74 µs, 27–36 scalar instructions per half-row plus spills. Hoisting 96 peer coordinates and unrolling the all-local path leaves 12 instructions/row or 16 with the larger held layout. Estimate 10–18 µs per sparse window, .45–.85 ms at T4096, 2–4 ms T32768 or 4–9 ms with held K/V. 8308 eligible and 17570 fallback rows simulated, 768 descriptors, 35 offline builds including 7 byte-identical disabled objects. Keep the sparse hole and partial tail path. Require the same 12 extra verification lengths as for held rows.

464+8 host tests. Add the 1048064-token carry trial with the new tuned flags except resident_twin_adjacent, half GDP protection and KV phase retained. Estimate .09 h device at the measured ~190 s prefill plus load. Compare all 512 rows to the previous checkpoints.

### Through the adapter, 16:32 UTC

b40f3fe0fdf. Dense, held and coordinate agent finished in .62 h. Add --window-kv for compatible standard 16-slot prefill only, .07 owner h estimate and .039 h to working integration. 465+8 CPU checks. Only T4096 binds select the changed layout. Preserve every smaller window and the packed cold path. Explicit empty env overrides stale flags. Require fresh CPU parse through server, sweep and worker. Plan .04 device h per configuration using 1797684694 with unchanged logits as a baseline.

1797697771-e204d06d27, .0731 h, unprotected GDP. 193.3263 s through 1048064. Recomputed FP32 at 482 scored positions and the strict check rejected mean KL .0048471 at p95 .0087730 and 98.96% top 1. Against the only flag difference in 1797690870, half protection, mean was .0025428, p95 .0083926 and top 1 99.17%. Gain of removing protection is only .149 s in this sample. Keep protection. The KL increase totals 1.110666, of which .904810 is at position 1048273 and .167060 at 1048083. At 1048273 the reference gives .6111 probability to token 14236, protected .3593 and unprotected .0768. Check wide and full on the same prefix before release. Estimated .02 host h, actual .012 h. A piped cost summary hit a broken pipe after four lines, use the complete ledger at the next checkpoint.

1797698035 (.0509 h). 12 independent and mixed prompt packs verified over three trials, including overwritten slots, caches, logits and layer replay on all-short sets. No reported differences. 16×128 packed 273.616 ms vs 517.648 ms at width four and 973.503 ms serial. Nine through fifteen active 128-row prompts took 271.100–274.779 ms. One 193-token row with 15 short took 378.193 ms vs 1015.215 serial. Width-16 mix with lengths 8–255 took 988.415 ms vs 1189.041 serial. Earlier queue bound confirmed. Keep the packed policy. Product, sum and fanout CPU studies finished .55 h combined.

### Reuse Blackhole unicast notification state

Estimate .25–.45 agent h, first delivery .19 h, integration .06 h, isolated .02–.04 board h and full .04–.08 h. 1797679950 measured .877 µs in W1 publication and .990 µs in W2 reorder and publication per group. One full nonposted atomic establishes address and wrap. The next seven in the same burst change only the destination coordinates and launch bit, with all original counters, sanitizer, debug, waits and barriers. 56→21 MMIO writes. 26→16 instructions per additional target, .052 µs before stalls or .13–.30 µs with 3–9 stall cycles/write saved, approximately 1–3 ms at T4096 if exposed. Register replay matched 4194304 command images with partial credit sets, late acknowledgements, busy command buffer and wraparound. 24 disabled Blackhole signatures identical, 26 opt-in, 1231 descriptor snapshots, 96 paired launches, nine variants sanitized on 28 route tables and lengths 0–592, twelve protocol mutations. Requires real pressure tests.

3cb7606e366 applied. Fanout 466+8 CPU controls passed, unchanged comparison and timing gates. 1797698218 (.0161 h). 35/35 checks T4096 L2, eight-row links. Unmarked controls 3783.916/3737.101 µs. Fold 3810.559, gains 3738.491, both 3756.075, duplex 3766.525, all 3814.315. Best improvement 22.018 µs vs control range 46.815 µs. Different winner from 1797691446. Retain prior cadence.

### Release settings, first selection at 16:40 UTC

3763399b02e queued the fanout tests. HTTP 1797698277 (.0550 h), 11904 IDs identical to 1797696745 across 93 requests, host decode 0/4346 and first tokens 0/93, no preemptions or prompt recomputations. B1 128/4096/32768 tokens/s 171.018/164.985/161.365 with TTFT 45.955/390.953/3432.924 ms. B16 55.828/37.065/161.112 with 270.527/4548.450/35229.836 ms. This was the control without 32 sparse waves, GDP gains 2 or sampler region 64 and with dot-five-all. Faster on all six points with those settings plus split-rows32 in 1797696745. 1797698475 (.0236 h) ordinary W1 vs tiled at the 8 aligned prefixes through 28672. All cache, projection and partial-length checks passed. W1 tiling won all eight by 601–748 µs/layer, saving 43.9 ms over the 32K prompt. Keep.

Schedule and audit work estimated .15 host h, .042 h through tests. The default model setting starts with the tuned combination while per-flag validation continues. Preserve the historical profile with --baseline, including all original flag expectations and failure cases on that configuration. Exercise every action and every permitted profile with each of the four schedules. Audit negative controls include substituting a different HTTP worker for a recorded baseline. GPQA now defaults to conversation (122880 budget instead of 65536, 11 capped losses previously). SWE defaults to extended (245760 context vs 131072, 13 concurrent workers in SWE100). The original comparison presets keep their original evaluation geometry. 468+8 tests passed. The dry run of qualification and both sizes of both evals estimates 399.5 device minutes, plus independent verification. No earlier result is attributed to this selection.

### Resident options and paired rank comparison

f28fa43130d. Estimate .08 h host for the scan modifier path and tests, .035 h actual. 469+8 CPU tests. Expose the three-phase start, idle count, ordered tail fallback and buffered relay to both one-user scan variants, with exactly one allocation for the latter from the previously validated decode workspace. All 30 nonempty combinations propagate through the worker. No modifier by default. Prior component projections .5–1.8 s per option need combined verification with actual prompts.

1797698561 (.0450 h) rank schedules, T4096, 28 expert layer outputs matched. half_both control 191.998/190.439 ms. Four simultaneous loads 187.352 (23 wins, paired 3.866 ± 1.465 ms). With direct planner copy 187.228 (22 wins, 3.991 ± 1.514 ms). Simple rank_pair control 190.502. Whole prompt estimate 2–4 ms saving before interaction effects. Compare direct vs half and blocked vs direct on the selected worker using 16 pairs and the unchanged exact assertions. Estimate .04 h device each. Selector gains are judged on served measurements.

### Locate distribution changes

54f0c415fbf. 1797698723 (.0244 h), 18 exact snapshot sets on 4096 rows. L5/L27 time in µs, rank-base 7229.5/6711.6, rank-sort 7203.6/6685.7, 216-row team 7124.1/6688.5, 288-row team 7161.5/6729.6, team-sort 7046.8/6694.2, team-overlap 7104.2/6664.0 and team-unroll 7061.7/6701.2. Do not infer a whole-worker improvement from these two layers. 1797698812 (.0233 h) repeated 1797697290, exact on all eight captures, 12.4633 vs 12.5361 µs/query P811008, latest index 8.6331 vs 8.6501.

Position report, .08 h estimated and .04 actual to tested CLI. 471+8 tests. Recompute FP64 log-softmax on all scored rows at the same reference positions. CLI also checks input IDs for session files. Run alongside the full role and cold-restored checks. For example from checkout root, `python -B -m models.autoports.nemochonk.report_positions "$MODEL_DIR/reference/_local/tool-control" "$MODEL_DIR"/.work/{1797672542,1797693386,1797680600}-*`. Throws on any aggregate miss.

* 1797690870→1797697771, exactly reproduced the 1.1106664 total increase at 1048064. 1797672542→1797680600, complete control, protected weights reduce the reference probability error on token 40223 at position 315 from .16635 to .05555. That row accounts for .06260 of the .27021 KL reduction. Mean .0027892, top-1 128/128, p95 .0130998 fails.
* 1797693386, wide gates. At 255 KL dropped .050337→.016038. Reply aggregate .0018343/.0095705 and 98.33% passes despite KL .067341 at position 350. The control fails .0035346/.0209503 and 99.22%. The clipped teacher p95 fell 1.48389→1.02459 but remains a failure. KL changes include −6.997 at 376 and +6.183 at 234. The masked position comparisons preserve every scored row, including these outliers. All four supplemental commands containing at least one failing run returned status 1 as required.

bc5de5429e8. First disagreement in teacher input IDs between full tool reply and control is at position 259. Positions 196–258 have identical TT logits for all three controls 1797672542, 1797693386 and 1797681748. Cross-check and bibliography update .02 host h forecast, .014 h actual. At 16:51 UTC reviewed the [current model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [Mistral 5 Nano documentation](https://docs.mistral.ai/models/mistral-5-nano) and [upstream reference results](https://github.com/mistral/Mistral5-NemoChonk-Preview#reference-results) again. Confirmed the recommended sampling. SWE-Atlas-QnA-AA and HLE-Diamond on the card are different task sets. No official GPQA Diamond or SWE-bench Verified scores found for comparison.

### Packed short prompts and edge projections

1797698896 (.0542 h), C8 vs C6 1797696745. Pack join, carry-low reads, half_both in place of front_peer and medium_lead at 2048. All 11904 token IDs identical, no preemption or recomputation. B16 T128 improved 270.231→232.324 ms, B1 T2048 256.897→225.557. B1 T4096 389.830→392.338 ms and T32768 3413.430→3408.339 ms. Keep the short and packed changes. Check medium_replica and batch transfer on C9.

### HTTP job 1797698896-54f0c415fb

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 44.867 | 25.945 | 57.83% | 5.7642 | 4.5084 | 78.21% | 173.484 | 173.484 | 164.739 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 225.557 | 44.088 | 19.55% | 5.8694 | 4.5473 | 77.48% | 170.376 | 170.382 | 131.817 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 392.338 | 84.171 | 21.45% | 5.8775 | 4.5555 | 77.51% | 170.142 | 170.147 | 112.394 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 794.222 | 164.506 | 20.71% | 5.9289 | 4.5719 | 77.11% | 168.664 | 168.665 | 82.725 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3408.339 | 651.260 | 19.11% | 6.0661 | 4.6702 | 76.99% | 164.850 | 164.850 | 30.631 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 232.324 | 20.191 | 8.69% | 17.8548 | 12.3560 | 69.20% | 56.007 | 895.726 | 818.854 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4516.978 | 676.072 | 14.97% | 26.8287 | 8.4679 | 31.56% | 37.274 | 198.071 | 191.986 | 0/282 | 0/16 |
| 16 | 32768 | 128 | 1 | 34910.018 | 5494.599 | 15.74% | 6.0876 | 4.6705 | 76.72% | 164.270 | 31.962 | 30.517 | 0/2032 | 0/16 |

T128 expert unions across layers were 6680, 6449, 6480.
The 128/128 point meets **COMPLETE**, with 92.23% of the BF16 decode ceiling (188.095 tokens/s) and 0.528× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11448, 11465, 11542.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt.
Batched DRAM time weights measured step floors by active users in 1797698896-54f0c415fb.
Preemptions 0, recomputed prompt tokens 0.

1797699092 (.0495 h), 3-deep rolling with both edges. Exact on all eight prefixes, including scratch poisoning and four-way checks. Estimated full T1048576 saving 3.0841 s vs rolling without edges. P0/32768/81920/262144/811008/1044480 per-layer savings in ms −3.565/−.200/1.245/1.586/1.803/1.821. This supports keeping both edges for the million profile. The first-prefix penalty applies only to a fraction of prompts at this length. Validate final timing with the chosen relay depth.

Trace audit .03 host h forecast, .024 actual. This isolated attention harness prints allocator.cpp:141 once before the first replay. Its persistent buffers are built and warmed before capture. Later inputs and scratch poisoning use in-place copies, with no deliberate device allocation. The warning is per thread across traces, and by itself does not establish a live overlap. Queued a two-prefix repeat (.025 h forecast) with TT_METAL_TRACE_ALLOC_TRACKING and TT_METAL_TRACE_ALLOC_TRACEBACKS both 1 to verify before replay. Serving launch already enables the tracker.

### B1 expert residual split

At 16:56 UTC started two strong CPU-only studies, estimated 2.65 agent h for alternative T4096 MoE arrangement (190 vs ~43 ms floor) and 2.50 h to isolate further rounding error on both tool histories. No board work by agents.

1797699270 (.0550 device h), marked 112 steps, B1 C32768. Both control forwards 6.1821/6.1793 ms, feedback 6.2035/6.2023. Three expert residual workers at offsets 100/98/96/94k cycles saved 42.3/70.7/74.4/57.7 µs feedback and 42.4/67.5/72.7/53.5 µs forward. Best 6.1285 ms (76.205%), floor 4.6702 ms. All 12 route checks of 31360 IDs each agree with 1797674242, plus ten exact comparisons of 262144 logits, 2 tokens and every route.

Allow .06 host h and .06 board h for exposing this schedule for HTTP, ~1.2% B1 target based on the profile. Host .018 h actual to 472+8 checks. The --b1-tail option only applies to B1 staggered reads and BF16 shared rank partials. Also wired --b1-input for the scaler and fused normalization trials on all 72 B1 layers. Both remain off pending unmarked and HTTP checks.

1797699469 (.0278 h), 26 exact snapshots on T4096. L5/L27 in µs for ready-base 7212.2/6719.1, both 7218.7/6703.0, all 7241.3/6819.5, rank-sort 7134.3/6675.5, ready-rank 7213.7/6637.7, ready-rank-mix 7163.4/6711.6. Rank-sort saved 121.5 µs on the pair. Additional readiness signals did not beat this combined result. Leave them off. Analysis .004 h, forecast .01.

Commissioned another CPU study on the remaining T1048576 DSA gap (allow 3 agent h from 16:59 UTC). Earlier stage timing 155.37 s vs 8.95 s FPU floor, latest uninterrupted ~190 s for the entire prompt at 1048064, versus an earlier 260 s for 1048576. Compare across the same prefixes with exact ordered top-k and trace workspace.

56c3f208550. C9 HTTP with split96 queued. 1797699569 (.0289 device h), P811008, all eight layer outputs and ordered IDs exact. Relative to the same 3-deep twin-score workspace in 1797692335, 24-row score prefetch improves the index 8.7413→8.5211 µs/query and its final shared segment 5.7832→5.6022. Measured host time including index readback worsened 12.5701→12.8995. Resident-four achieved 11.032/7.1749. Leave score lookahead off. Measurement review .02 h estimated, .016 h actual. Double-checked GPQA timeouts, 1800 s is the maximum socket inactivity, not a total duration on long streamed replies. Prior capacity simulation and limit remain applicable.

### Horizon test repair and GPQA provenance

1797699673 exited 1 (.0461 h). The extended scan at P245630 matched all 130 cold/restored rows, restore 245600, initial .0018797/.0082004 KL and 96.923% top-1. The aligned-only bucket setup rejected P245630. The independent horizon summary also failed on the missing bucket results, as required. No final credit for the incomplete run. The native follow-up was not started by the chained command.

Preserve the aligned input guard and add a separate terminal-page path. Allocate the original teacher's exact page permutation from the restored full-page boundary. Check the hit equals that boundary and all 31 prompt tokens on the last page reach prefill. Each companion still owns fresh pages and supplies a contiguous suffix of 129 tokens. Four page crossings alone cannot expose all sixteen lanes, so remap at each initial step through one complete rotation before resuming the page-boundary checks. Retain the full bit equality check on every logit in every bucket, including the final prompt row. Tests reject a shortened hit, a nonmatching span, B8 capacity and unaligned input to the original planner. Forecast .07 host h and .10 device h to repair and test both layouts. Actual .022 h host, 474+8 checks.

Strengthened the GPQA audit (.035 h estimated, .014 actual). Regenerate each prompt, shuffled choices and gold answer at the pinned revision. Verify manifest order, CSV digest, settings, labels, visible final answers and scores including uncapped and capped responses. Replay against 1797644400 and 1797648519 verified 10 and 198 records. Unit cases include final-answer revision and adversarial prompt, label, prediction, score and inventory changes.

### Independent plane reads and register normalization

1797699840 (.0411 h), paired three-block relay at seven prefixes. Exact caches, updates, residuals and normalized inputs. Measured losses .683/21.097/21.792/25.755/27.703/27.730/25.055 ms/layer project 51.10 s added from 32768 to 1048576. Reject alongside the two-block chain.

1797699988 (.0022 h), L5/27/66 at 0,17,235,511. All twelve expert residual and input comparisons exact on 28 shards per case, matching gate choices and FP32 routes. 1797699997 (.0139 h), B16 integration of index modes 0/1/2/3/7, position 32768 268.32/272.36/272.09/273.42/270.00 µs. At 4096, 183.28/180.12/185.25/180.50/180.49. At 2048, 158.31/165.24/158.45/167.02/166.91. At 511, 148.67/152.31/148.63/152.17/152.29. All 20 ordered ID and 20 cache checks passed. Mode zero remains best overall.

Expert study .15 agent h to first patch (.5–1 h forecast). C4096 M32 group time ~4.4–5 ms vs 2.73 ms DRAM, ~2.33 ms busiest-lane FPU. Rank-block push L5/27 credits waited 1.22–2.22 µs per group. Split credits and retirement of dual exponent planes on the reader with separate activation transaction. Forecast 2–4.1 ms per prompt exposed benefit for 28 layers. Eight byte-identical disabled cases on synthetic Blackhole builds. .025–.05 device h probe, .05–.10 full. Allow .06 host h integration with the RMS probe.

Routed normalization: a second BF16 rounding of the 768-component sum before the FPU RMS introduced a gain bias in the CPU arithmetic model. Keep the sum, squares and reciprocal in FP32 registers and emit BF16. Preserve zero padding. Paired 100 layer/history cases, 58080 rows, 47120 scored. Default decode gain −318→−7 ppm, 387→308 scored routing disagreements. Prompt −323→−9 ppm, 410→339. Higher precision mode 7 −360→−7 ppm, 261→247. Avoid 20–24 KiB of L1 reads and writes, charge ~700–1200 SFPU cycles on the local worker, check wall cost before accepting. Forecast .01 device h isolated, .09 h for two full teacher jobs. No changes to release settings.

Integrated both default-off changes. Host .045 h including patch review through 476+8 checks. Tool-control per-layer mismatches on the three RMS path models above changed 22→15, 22→16, 14→16. Mode 7 has mixed evidence on this teacher. Disabled RMS objects unchanged in 13 Blackhole build pairs. Device checks still required.

### Release source audit and transfer controls

d094e7a66f6. Queued RMS isolated, paired six-teacher and independent credit probes against the reviewed patch set. Also commissioned a CPU bound for retaining beta and decay beyond BF16 (estimate .15 agent h plus .5–.9 if useful). Check the format reset from 25e8e2ebd27 throughout.

1797700047 (.0270 device h) six rolling extended prefixes exact, projection endpoints save .407 s projected from zero to 245760. Losses 3.585 ms per DSA at P0 and .098 at 32768. Win 1.36 ms at 196608. The extended scan remains off due to full-window precision. 1797700145 (.0069 h) T384 tied-index cases, pipe and exponential schedules. All heads, ordered ties and transport checks matched at P0/2027/2047/8192/16384/32384/32671.

1797700170 (.0200 h), B16 C short. Sixty 16/16 expert-set checks and 624 padded measurements, including bypass on inactive rows. Layer 5/66 all-active control 524.22/416.29 µs averaged across two samples, mask 2 514.77/403.37 and mask 10 515.64/402.28. Mean gains versus both local controls over all 28 bypass cases for each mask are 9.55/9.03 µs for 2/10. Subset of partial batches 9.04/8.54, full 12.6/12.0. Difference small, prefer full-model results. Other bypass cases 1/4/5/6/8/9/12/13/14 save 2.20/−3.94/−1.37/5.39/.05/3.02/−7.30/−4.72/1.85 µs per layer. Review .015 h planned, .010 h actual.

Allow .05 host h for a guard against mixed release settings and revision drift. Added --defaults to compare all tracked non-Markdown model files against each frozen job, reject experimental presets, verify the GPQA/SWE deployment profiles and compare the run specification byte for byte with bringup/run_spec.json. Failed jobs remain failures and require separate diagnostics.

478+8 checks passed at 17:11 UTC. Frozen spec byte match confirmed. Host work .035 h including tests.

### Late key reads at one million

59821a85ade. The release audit passed against HEAD and rejected the prior revision lacking routed_rms.hpp. 1797700243 (.0370 h), B1 C1048576, matched the saved 31360 route IDs per path and preserved all logits and tokens with instrumentation. Compared with 1797679812 forward 7.9992→7.9162, sampled 8.0327→7.9509 ms. Stage deltas in µs, GDP −47.01, DSA +6.00, dense −.10, MoE +3.91, head −41.49, isolated sampler −2.56. Most of the measured gains come from faster GDP residual and vocabulary work. Seeded feedback has reserved pages to advance to 1048688. This does not change the exposed context limit.

### feedback B1 C1048576, 10.00 experts per layer, marker effect +0.0024 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006901 | +0.006889 | 0.17% |
| GDP | 1.505787 | 2.084721 | +0.578934 | 72.23% |
| DSA | 1.389208 | 2.426734 | +1.037526 | 57.25% |
| Dense | 0.294960 | 0.363706 | +0.068746 | 81.10% |
| MoE | 2.074554 | 2.554899 | +0.480345 | 81.20% |
| Head | 0.417804 | 0.478294 | +0.060490 | 87.35% |
| Isolated sampling | 0.000000 | 0.037495 | +0.037495 | — |
| Unassigned difference | 0.000000 | -0.001850 | -0.001850 | — |
| Uninterrupted | 5.682325 | 7.950900 | +2.268575 | 71.47% |

1797700376 (.0267 h), T4096 18 exact snapshots across layers 5 and 27. Baseline rank 7226/6777 µs, low-up 7583/7226, low-down 7592/7229, both 8129/7673, fixed 7548/7216, balanced 7629/7268, team-three 7063/6670, low-team 7478/7221. Retain team-three as a probe. Drop all five plane variants and the combined low-team.

Recorded 1797661030 warm8 latest arrivals, projection 80.08, scoring 132.76, selection 28.94, TP transfer 17.74 and merge 19.16 µs, with profiling overhead. DRAM floor for all 64 MiB of index keys is 131.07 µs per DSA layer. First 8 of 128 pages overlap projection. NoC0 channels 0/2 scored in 110.6 µs vs 129.6 µs for channel 1 and 119.4 µs for NoC1. Measured score wait 3.6/22.65/12.37 µs respectively. Worker location also varies. Weighted stripes reduced scan time by 7.57 µs but consumed the saving in ranking and merge. Keep equal-size stripes and vary only the channel of each steady reader. Ideal gain bringing the 132.76 µs tail to 122.88 µs at eight attention layers ~79 µs/step. Target 20–50 µs. Measure on all 112 steps against the prior exact routes, two controls bracketing the changes. .06 h host and .11 h board forecast.

479+8 host tests passed, including all eight layer substitutions and restoration of the control. Host .028 h through the new schedule and CPU checks.

### Paired controls and forced HTTP teacher capture, 17:18 UTC

1797700473 (59821a85ad, .0500 h) C5 at standard geometry passed 504 layer checks. Minimum PCC .9998723 and maximum relative error 1.41345% (MoE 67 T128). 106 worker settings verified. 1797700653 (.0191 h) unmarked B1 C32768 30 steps, controls 6.2468/6.2402 ms, one port 6.1956, two with cutoffs 50/49/48 at 6.1885/6.2007/6.1997. Two at 50 saved .0550 ms vs midpoint, 75.466%. All twelve ×8400 route checks and ten paired comparisons of tokens and 262144 logits exact. Supports two-port gains.

92235c0e52. 1797700722 (.0065 h) spare KV transport, 11 exact ordered rank IDs and head checks at 11904, 32384, 32385, 32768, 34048, 40832, 47000, 48768, 48769, 49152, 60032. 1797700746 (.0223 h) B1 C32768 marked DSA, index read lead control 6.2741/6.2685 ms vs late16 6.2415, early0 6.2404, early32 6.2389, early64 6.2622. Same twelve route and ten paired logit and token checks. At most 32.4 µs saved, pending unmarked. 1797700826 (.0303 h) P811008 distributed pilot lanes and tiles, eight exact ordered ID and head checks. Host 12.7647 µs/query and latest index 8.4598, scan 6.3255 and shared 5.1561. Slower than 1797690784 at 11.032/7.1749/5.1401/3.6779. 1797700936 (.0206 h) GDP T4096 direct8lead8 cadence sweep, 40 exact slice checks and eight PCC controls. Measured 3608.824/3673.783/3635.768/3607.517/3657.514/3663.170/3652.329/3620.438 µs. Best gain 7.114 µs against 11.614 µs control range. Leave unchanged.

Served replay forecast .35–.60 agent h and .05–.08 device h for one HTTP capture. Host implementation and checks .11 h. Keep the frozen short SWE inputs from 1797597639 including tool results. For each task replay five calls in order, scoring up to 512 generated tokens per turn (4018 complete logit vectors, about 3.9 GiB). For this diagnostic only, run a custom V1 sampler processor, recording input before forcing the next recorded ID. Verify exact prompt and output IDs, position counts, finite logits, restoration counters, and 100% host sampling. Report each token's two argmaxes and KL against the earlier build and require byte-exact logits for equivalence. Compare to adapter teachers separately. These timings and forced outputs are excluded from scores and throughput. Normal launches have no processor option. CPU 482+8 tests passed, including duplicate, premature removal, shifted prompt, length, finite and output guards.

### Attention selection and expert activation overlap, 17:27 UTC

* Long attention (attention17, .40 agent h CPU, integration forecast .05 h, .03–.06 board h per pair). Four resident groups, hit path only. Eight-page append from the existing score masks, falling back near the guard. Measured offline compiled instruction dependency model 74.8→52.9 cycles/page at seven-cycle load dependence. Charge 30 cycles per group for the guard and allow for reader overlap. Estimated T1048576 gain .60–1.14 s at relay depth 1 or .55–1.07 s at depth 3, if not hidden by other work. 17.5M simulated pages, 245760 boundary cases with UBSan including 560 full-hit rows, 63 offline Blackhole builds and 14 byte-identical disabled objects. Enable for study with the append member of --resident-options. Compare the same prefixes with and without this single specialization.
* Expert activation gathers (expert17, .30 incremental agent h, .49 h inclusive of independent weight queues, integration forecast .04 h, .03 and .07 h board). The next group gets one early grant into a larger activation buffer. Tagged peer reads and latent reads can run under the preceding computation. Existing waits imply 1.6–4.05 ms potential T4096 savings across 28 layers. Control for the overlapping projected benefit of weight read queues by testing peer, latent, combined and buffer-only cases. CPU checks cover 1276 prior snapshots, 16 synthetic objects and eight identical disabled builds, 0–592 counts, 84 activation lists, 12 protocol faults detected.

650ffe4f86f captured the replay contract, pending device. Static replay validated 10 prompts of length 1167–20119 and all 2017 recorded Xarray teacher positions against 1797653163. Attention and gather integration .033 host h including review, 483+8 CPU tests. No schedule changes for published profiles.

### Preserve recurrent controls, 17:31 UTC

1797701010 (.0961 device h), B16 C32768 112 sampled steps per schedule, 14.0008 ms DRAM floor. Controls 20.7661/20.7735 ms. Region128 20.7229 and region64 20.7207 ms, latter saves .0491 ms vs midpoint (67.569%). All three candidate and repeat comparisons matched 14336 IDs, 501760 route IDs and 4194304 logits. Supports the C9 region64 choice.
Correction to the RMS plan at d094e7a66f6. Its first pair of session jobs replays the three stress cases with layer inspection. The six-case series with full control precision includes standard short, 32K and 33811. Both sets use the original labels and masks.

The precision17 study (.5–1 h forecast, .55 agent h through sensitivity and CPU build checks, shared with RMS, .05 integration estimate and .01 h isolated plus .05 h per six-case board test) found an extra BF16 rounding of four local GDP controls. Under --gdp-history nearest, preserve three beta coefficients and the decay input at the W1 output width. Decode on SFPU before the nonlinearities. Same physical CBs, packet sizes and constants. Estimate 21 extra instructions/vector or .024 ms B1 and up to 5 ms T4096 for the combined option if fully exposed. The study checked all 65536 binary16 words and 28 compiled objects with identical off controls. On 128 saved GDP projections, local update error .058379→.047323%, routed cutoff RMS 48.56→40.21 ppm and 72→65 changed sets. On a dynamic CPU replay of the short complete tool control, protected GDP and routed normalization together scored .002852/.008323 before widening the controls. Widening raised p95 to .011858, and three more pairs also regressed. The simulator also exposed CPU matrix grouping differences across two teacher lengths with an identical prompt, now being isolated. Do not select on these local improvements alone. The unchanged served teacher gates decide.

Host .040 h through integration and 484+8 CPU checks. The switch is off for all released profiles. Verify L0/34/70 in isolation and T512 L34 before interpreting the integrated run.

### Separate the common tool prefix and the two continuations, 17:35 UTC

1797701357 (650ffe4f86, .0611 h) routed precision 7 matched cold execution on all 2770 rows. Independent FP64 rescoring against FP32 recomputed all masks, positions and aggregates. Short, long, agent, reply mean/p95 KL .000898/.003184, .001795/.005844, .002179/.007741, .002010/.009576 and top-1 99.15, 98.34, 99.02, 98.33%. Control .005422/.028582 97.66% and clipped .233180/1.099424 89.49% still fail. Keep this precision change disabled.

The two complete conversations share 259 tokens (197 prompt and 62 generated). All 7252 shared FP32 route sets matched in the saved tensors. First disagreement is input 259. TT must give identical distributions for decisions 196–258. Compare as integers including signed zero. CPU FP32 references differed by at most .00056648 logit, RMS .000013266, all 63 argmaxes equal. Both 1797693386 and 1797701357 match bitwise between the two TT histories. In the latter the 63 shared control predictions have .004909/.029389 96.83%. The other 65 have .005920/.023790 98.46%. The full reply continuation after that shared span has .001732/.008661 98.48%, explaining the better full-reply aggregate. Control high-KL positions 315,255,258,220 and 299 also fall in the baseline's worst seven. Report both breakdowns under the original strict aggregate check. Forecast .08 h for analysis, implementation and tests, .064 actual. 485+8 checks and an independent successful reproduction of both expected failures.

1797701578 (.0036 h) dense binary16 product trial with retention mode 7, 16 exact replica and replay cases (layers 1/3/69/71 at B2/4/8/16). 98.66–99.56/100.84–101.70/105.81–106.88/136.11–136.75 µs. B16 weight utilization 53.92–54.17%, 771–872 of 49152 differs vs nearest BF16. Minimum L1 margin 198592. 1797701592 (.0022 h) sampler 24 checks passed for B1/2/3/4/8/16 across greedy, card, mixed and unbounded. B1 greedy/card 15.354/16.734 µs vs .512 µs DRAM, B16 63.155/73.306 vs 8.192.

1797701601 (ef9c5cfbf6, .0697 h) 28 expert layers T4096, exact paired outputs. Context-specific paths experiment. Half controls 190.339/190.732 ms. Hops 190.060 saves .476±.743 ms (16/28 wins), rank_peer 189.135 saves 1.401±1.097 (22/28). Other routing schedules 215.055–227.953 ms, no wins over the control pair. Neither replaces the stronger simultaneous loads candidate. Reported .473484 s for the all-layer diagnostic uses the slow first schedule. Exclude from release TTFT.

GDP B1 characterization (gdpgap17) budget 2.15 agent h. Early QK first replay remains chained behind DSA job 1895424 and retains both matched controls. The current 32-layer gap is approximately .53 ms after two-port gains, with 11.66 µs recurrence between W1 and W2 on the expert-adjacent layers.

### Direct endpoint FP32 coverage and T128 packets, 17:40 UTC

Check raw HTTP logit distributions before forcing each next ID. Forecast .15–.25 h client, tests and scorer, .04–.13 h per device job, actual .067 h host through initial checks. Independent host reconstruction from the frozen reference files passed 16 request shapes and all expected input IDs. 487+8 CPU tests passed. Invoke serving.release http-accuracy and score via serving.report_distributions, with the corresponding adapter job for independent bitwise comparison. This is the same diagnostic host sampler as the SWE replay. These runs do not supply throughput or ordinary sampled output.

HTTP scoring handles prompt ingress exactly like each adapter run. Standard and million use cold prompts of 1/128/32768/33811 tokens and score the full 512/384/512/512 raw distributions, mask counts 482/354/482/512. Conversation and extended replay 129/32769/33812 including the first prediction from the last prompt row. When capacity permits, a final forced ID 2 is only returned after the last distribution and is never fed to the worker. At 245760 and 1048576, HTTP cannot return another token after processing the final input. Preserve those full 512-row checks on the adapter. HTTP reports 511 rows, 481 scored, ending at 245758 and 1048574 respectively. No skipped rows are imputed.

1797701853 (d60241b360, .0589 h). Packet sizes on 28 T128 expert layers, paired exact outputs. Controls carry-low/low_repeat 28.605/28.616 ms. Packet-low-16 28.517, saving .093±.026 ms (26 wins). Packet-low-8 28.577. High 31.078–31.318 and joint 29.316–29.434. This bounds the potential T128 TTFT gain at ~.21% of C8. First schedule for the diagnostic 54.819 ms end-to-end, 4.46% FPU.

### Overlap earlier QK and weight forwarding, 17:45 UTC

1797702066 (56cd4e6e49, .0545 h). Six-case comparison with full GDP, wide gates on both paths and binary16 decode TP. All 2770 rows identical cold and restored. Short/long/agent/full reply .002178/.004447, .001761/.004926, .002350/.008482, .001943/.009504 KL and 98.87/98.76/98.83/98.47% top-1 pass. Control .004463/.018972 98.44% and clipped .186610/.749493 90.47% fail. The common 63 decisions are identical across both tool histories but control p95 .031033, the other 65 have .016869. Lower aggregate p95 does not resolve this.

gdpgap17 .169 agent h through first delivery vs 1 h forecast, integration estimate .05 host h, board .03/.06 h for marked/unmarked. Three to seven readers forward their weights remotely. Reading the 20 packets takes at least 12.8 µs. The 17.72 µs observed tail includes a serial ~3.79 µs remote copy. Issue all reads, forward each consecutive pair or group of four as soon as its transaction completes and retain final write barrier. Estimated remote tail 14.46 µs. With QK replica release (isolated 1797677266 11.60→7.81 µs and 1797683601 11.63→8.27 µs) projected savings .052–.079 ms at B1 C32768. Compare gains mode 2, two delays past 50K cycles to check W2 contention. Only the 28 expert-adjacent GDP layers can move QK this way. CPU 28 offline objects with 12 byte-identical disabled pairs, 27 control and 54 new placements, 81 invalid cases, 1536 ASan/UBSan mock schedules and 251658240 bytes verified. Mock clock symbol conflict fixed. Multi-file formatter hit socket path limit in scratch. Apply repository checks to the patch.

488+8 CPU checks, integration .026 h. Release profiles unchanged. HTTP candidate C10 includes the C9 schedules with the three residual helpers at 96K cycles, plus packet-low-16 at T128 and rank_block_push at T4096. Compared with the identical tail96 C9 control, isolated estimates .093 ms at 128, 3.99 ms at 4096 and 31.9 ms at 32768 if replicated. Require exact matched output IDs and no regressions on the accuracy gates. Estimate .015 h preparation, .055 h service. Offline CLI verification passed after converting optional million KV to bool for the planner. No real launch failed in this check.

80f796cbfb9 queued tagged and early projection comparisons and C10. 1797702263 (.0647 h) pooled pilot with two lanes and fused rolling edges. All eight cache and 56 update/residual/normalization checks exact. First invocation of the timing report correctly rejected the incomplete last sample. Final paired rolling comparison saves −3559/−182/+1237/+1803/+1747/+1850/+2213/+1819 µs per layer at 0/32768/81920/196608/200704/262144/811008/1044480. Projected +3.5913 s saved over all 256 chunks by linear interpolation. Rank floor comparisons must use directly measured totals because of overlap. A special first-eight-chunk trace can save at most .228 s at the observed worst difference over 64 layer invocations. Keep one trace.
