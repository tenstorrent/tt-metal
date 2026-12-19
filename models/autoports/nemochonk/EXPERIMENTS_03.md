# Experiment record from 18 December 20:28 to 19 December 01:15 UTC

## Experiments from 20:28 UTC, 18 December

20:28 UTC. 1M latency curve, estimate 0.06 h to analyze the entire slope. Separate the first short attention windows, compare eight 131072-position bands with previous 1797600720, and use the measured DSA stage times and corresponding FPU floors to estimate savings from shaving 10% off position-dependent costs.

20:29 UTC. Cold 1797625358 at aceda326b5 completed T1048576 in 259.859397 s or 4035.17 tokens/s. At 27.726562 s useful FPU floor this gives 10.670%, 34.36% less time than 1797600720. Through profile collection, report_curve.py 0.013 h. First 131072 positions wall 23.32 vs 29.02 s, final 131072 38.34 vs 61.19. Preserve 1M sweeps with server weights as standalone measurements.

Estimate 0.14 h to support using native BF16 cache data for replay. Existing 1797603235 stores 272 int32 values per pair. Decompression does not restore lost bits or the actual key selection from a BF16 history. For later scheduled profiling passes copy the last full 512-row attention window of selected 4096-row chunks and its valid page IDs from the actual translated scheduler table. Keep the capture out of uninterrupted measurements. A 1M cache of K/V plus index occupies 10 GiB across all eight exported layers on one rank. At two 1M runs and one capture per run, less than 2% of 1.3 TiB free. Account for readback overhead separately. Only enable on request.

20:31 UTC. Native capture through tests took 0.025 h. --record-dsa is limited to complete 4096-token chunks in a single BF16 million-context profile. It checks that projected KV and index bytes match the newest cache window on every rank, that the first-rank cache contains finite values and no invalid, duplicate or reserved pages were requested. The original packed replay still requires explicit expansion or a packed cache. All 208 host tests and 7 SWE image selection tests passed. Test native replay in the next complete million-token profile. The extra captures will be 20.90 GiB for chunk ends 65536, 262144, 815104 and 1048576, plus eight 512-row input and output tensors per end.

20:33 UTC. 1797625358 exited 1 after successful cold prompt and synchronized profiling through 1032192. At 1044480 the first 128-row extension tried to replay after creating a snapshot store. The allocation tracker correctly refused to replay with live history, state and generic-op cache buffers 9525/9527/9529. Exclude the cold timing from release evidence until both passes match. The partial measurement remains useful for diagnosing performance. Estimate 0.06 h to reserve and warm these buffers before capture, 0.04 h for a short device regression plus 0.17 h to repeat the full run. No changes to trace validation. Explicitly save the actual current GDP state on each measured extension, independently of the warmup copy. Prepare the alternate T4096 expert programs before persistent traces too. Actual implementation and host checks 0.020 h, 209 host and 7 image tests passed. In the million configuration, first check a 4096-token trial and four extensions with a native window at end 4096. The next full cold and synchronized pass must include the same suffix checks.

1797625958 L5 B16 C4096/32768 digit modes 0,1,2 times 214.59/211.52/217.70 and 311.43/305.45/311.16 µs. Mode 1 upper bound ~48 µs per step. 1797625996 two-phase stripe unpack both matrices saved 5.3/6.4/21.0 µs on L27 B2/4/8 with exact IDs, scores, activations and outputs checked against the controls.

20:35 UTC. Estimate 0.02 h to add three variants to the pending B16 in-process run. 1797625958 L5 digit 1 and 1797625300 histogram 1 are the isolated winners. Their additive bound is 8 × (5.985 + 3.001) = 71.9 µs out of 23552.5 at 32768. Keep the original paired controls for the nonadditive case. 1797625996 L5 B8 also saved 17.1 µs for both-stripe unpack compared to control.

20:35 UTC. 3cf5fdb78f6 attention comparison staging 0.008 h. B16 expert traffic analysis estimate 0.15 h, prototype if warranted. At 1797624473 C32768 MoE 16.10 ms vs 10.33 ms DRAM. Replaying 120.79 unique selections instead of 160 accesses on 28 layers with 896-byte tiles bounds a saving of 2.95 ms per step before cache and overlap. Check traffic under the latest batched unpack before changing scheduling.

20:38 UTC. 1797626012 a6a527b677 packed DSA, GDP and head. Width 16 full 128×16 median 284.59 ms vs 284.22 without packing the head, so leave head packing off for now. One 193 with fifteen 128 at width 16 took 380.22 vs 1017.14 ms serial, highly mixed 8–255 took 993.99 vs 1190.42 ms. No differences across 98 packed groups. 1797626213 3cf5fdb78f overlap B1 C4096/32768 feedback 6.5800/6.7965 vs 6.6688/6.8826 in 1797621945. Exact 44800 route IDs. Improvement 88.8/86.1 µs. Validate combined with split decode.

1797624473 C32768 sampled B16. At three credits farthest-use eviction over the 1120 layer-steps leaves 123.505/121.874/121.272 reads in the 19/22/24-slot W2 and two W1 caches, 0.132 ms wasted. At 21/26/26 and 22/28/26 the residual is 0.064/0.045 ms. Analysis 0.047 h. Estimate 0.045 h to implement and 0.015 h device. Try enlarging the split streams alone by at most 86 KiB above 628992 bytes in 1797623581, still below 721152 observed in 1797595960. Expected 2–3 µs per layer, with potential extra gains when unblocking W2.

20:40 UTC. bfd829ed1ad larger cache staging 0.017 h. Prompt MoE startup analysis estimate 0.18 h. In 1797617535 L27 T4096 the routing front end took 1.78–1.94 ms of 9.48–9.64 ms, including 1.42 ms to start shared W1. At 28 layers each 0.1 ms of exposed savings yields 22.4 ms at T32768. Investigate repeated residual reads and normalization before modifying the schedule.

20:41 UTC. Startup analysis 0.026 h. In 1797623013, L5 at 4096 with split expert weights, gate and latent output completed after 1699.8 and 1705.3 µs. At 32 B/cycle from each of the sixteen tilers on each NoC, gate and latent input distribution need at least 583 and 874 µs. The first gate input cannot start until 256 rows of the shortcut are delivered. A pure arithmetic floor is 583 µs. The projection reconfigures matmul and row packing on every output tile. At 128 rows of tiles, eliminating even 0.45 µs per iteration gives 57 µs. A similar amount on shared W1 (2048 µs) could be hidden under the expert path. For the shared W2 and expansion the activation tilizer changes configuration on each iteration. Only test the gates, latent projection and shared W1. Estimate 0.10 h implementation, 0.04 h device.

20:42 UTC. 1797626298 3cf5fdb78f eight simultaneous sessions over the first five xarray turns vs 40 cold replays. Each warm prompt restored 0/1312/2208/7744/11776 tokens by turn. All 184320 cached rows hit, 161684 new rows, 75 snapshots saved, zero skipped. All completions matched the cold requests. No sampling fallback in 126 concurrent and 780 cold decode steps. Static projection implementation 0.013 h, testing paired controls and both single and joint changes.

20:43 UTC. 1797626496 bfd829ed1a compact KV replay, P811008 × 512 × all eight DSA layers. Exact rank-local indices and all output heads vs direct full selection. Relative to 1797622523 host 24.228→21.898, index 17.697→15.242, shared stream 12.353→9.731 µs/query. Paired multicast saves 2.33 µs per layer or 19.55 s if that rate held throughout a 1M prompt. At a linearly growing context this estimates 12.65 s. Estimate 0.14 h for BF16 replay and stage configuration plus 0.04 h device. Compare with the same capture expanded as in 1797622852, pilot bins and pairs of three, with and without tail handoff. Keep 512-row windows. Native captures and full-profile timings are required to choose it.

20:45 UTC. BF16 ring and cutoff schedule selection through both launchers, 0.035 h. All 210 CPU tests and 7 image tests passed, dry-run flags retained handoff on million. Schedule the native 4096-row wrap and prefix check in addition to the replay. 1797626554 bfd829ed1a PACK activation control / reload / retain, L5 9662.08/9659.82/9656.67 and L27 9693.50/9700.21/9683.61 µs, exact. Under 0.11% even for the fastest. Leave off.

1797626619 5f85f75c06 seeded B1 with split operands and overlap. All four alternative schedules exactly matched 44800 route IDs, four final vocabulary tensors and four token pairs each.

| Schedule | C4096 sampled ms | C32768 sampled ms |
|---|---:|---:|
| Control | 6.5561 | 6.7723 |
| W2 stripe | 6.4695 | 6.6973 |
| Both stripes | 6.4519 | 6.6729 |
| DSA VC11 | 6.5083 | 6.7006 |
| Both and VC11 | 6.4117 | 6.6118 |

Combined, C32768 saves 160.5 µs (170.9 µs additive). Forward 6.3829/6.5806 ms, step floors 4.4173/4.5320 ms. Estimate 0.08 h to expose the faster single-row schedule in the adapter and measurements, preserve independent selection of the 1M key scan. Run HTTP comparison before choosing it for release.

20:47 UTC. Single-row schedule through 210+7 CPU tests 0.021 h, expected 0.05 h device. Verify on a 16-user 32896-context server, under the short prompt packing and 1:16 scheduling flags, at 1 × 128/4096/32768, three repeats. Bound vs 1797622135 approximately 0.18 ms per step or 4 tokens/s/user at 150 tokens/s assuming unchanged host gaps.

20:50 UTC. 1797626729 at 5f85f75c06 C32768/4096 sampled ms (control 23.3421/22.5012, W2 unpack 21.9336/21.1670, both 22.0264/21.2056). Incomplete run, fourth schedule (B16 tags 4) stalled after KV seeding at 20:48:30. Do not count earlier comparisons for validation. Investigation estimate 0.18 h. The phase-tag initialization contributes four arrivals each to semaphores 8 and 9. The count exchange correctly starts from four, but the final ID barrier currently waits for 16 on semaphore 9 with four already received. Thus only 12 of 16 producers may have finished before reading arbitrary page IDs. This defect is specific to the opt-in tagged B16 schedule. Record watchdog evidence before concluding whether it explains the stall.

Concurrent flow-control and paired matmul changes for million-token prompt attention. See tt/dsa/prefill/MULTICAST.md for throughput bounds and 0.26 h of CPU evidence. Target 1–2 µs/query at 811008, test expanded BF16 against existing eight-layer capture.

20:51 UTC. Initialize the B16 tagged column epoch at SIDE, as for rows. With noc_semaphore_wait_min on semaphore 9 the goal for selected IDs is now 4 + 16 = 20. Source and mask tests covered all 65536 arrival subsets per barrier. The previous column target could release with an incomplete set in 2516 cases. The new target accepts only the full mask. CPU checks 210+7 passed. Engineering 0.022 h. Add the 2×1 and 2×1×1 W2/digit/histogram combinations for the B16 paired replay because W2 alone beat both by 93 µs in the provisional C32768 result. First retest the complete layer at three positions, three histogram schedules, both KV pipelines, with and without key prefetch.

20:52 UTC. 1797626729 watchdog at 20:51:40, status −9 after triage at 20:51:49, runner reset and cooldown. Device 1 worker 12-7 (8,5) had CB44 selected IDs 1 pushed / 0 popped, CB21 KV 0/0. All fifteen others visible in the group consumed CB44 1/1, CB21 64/64 and CB24 4/4, consistent with an invalid gather on a stale ID. Triage also flagged unrelated BRISC NoC indices as 3 or 128. No causal claim pending device retest. Commit dbd9a5d7ef9, 0.032 h including observed recovery start.

20:52 UTC. Estimate 0.14 h development and 0.025 h device. The largest B1 gap in 1797626619 combined is GDP at 2.1655 vs 1.3560 ms. Its 31 mixed layers still fetch 13 padding columns each. Replicate 12 BFP8_B columns into bank 7 and leave one unused, as for full BF16. Each omitted column saves 96 × 1088 bytes. Per-chip time bound 2.652 µs/layer, max-bank time −1.632 µs/layer or 51 µs/step. For B16 the same placement could expose 0–51 µs. Keep paced W2 and BF16 V projection widths unchanged. Exact validation against the unrebalanced mix on both paths.

20:53 UTC. Mixed GDP trial staging 0.015 h. Simulated all rotations and target offsets for depth 4/10. The new mapping covers 147 distinct columns with the original format. Each of the eight BF16 rings wraps exactly and the W2 global pacing still uses the protected reader on every bank. Physical W1 read time at peak 39.840→37.188 µs (max bank 38.208).

20:56 UTC. Prefix replay, estimate 0.035 h CPU + 0.06 h device. Actual 0.014 h to extend the offline launcher with a session-only mode using the selected snapshot count, check physical capacity and exercise 211+7 CPU checks. Require bitwise cold vs restored at all positions in addition to the fp32 gates. The 32-slot prompt-only pool, consumed eviction, T4096 and eight-lane shape target high reuse under SWE. Replay three teachers and five real xarray turns, with a maximum of 512 predictions per case. No direct timing gain assumed. An uncached prompt at 4096 costs around 0.49 s in 1797617933.

20:58 UTC. B1 C1048576 seeded BF16, 1797627213 at 3087a90a3c. Forward/sampled ms for control 8.8391/8.8373, X parity 8.3755/8.4092, X<5 8.3680/8.4073, parity + projection VC11 8.3816/8.4122, parity + pull exchange 8.3502/8.3678. All 24 final token, logit and route tensors identical. The last variant raises sampled DRAM utilization from 61.66% to 65.13%, and takes DSA from 2.977 to 2.546 ms vs 1.389 ms floor. 0.0625 h device. Integration estimate 0.025 h, actual 0.018 h including CPU tests (211+7). Select this combination with stripe decode and BF16 million. Projection VC11 stays on for shorter contexts under stripe decode. HTTP estimate 0.12 h with 1048448 in / 128 out so the request fits the model length. Full-length prompt-only timing uses all 1048576 positions.

20:59 UTC. 1797627439 at 649be31e6c T4096 GDP layer 2 with shadow V, cumulative control then mode bits 36,62,59+58, then remove 36. 3997.44 → 3906.93 → 3892.21 → 3890.94 → 3933.96 µs. Five full local and 128-row replay checks passed, device 0.022 h. Preserve 36 and 62 for a whole prompt test. 1797627519 B16 publish 0..7 exact L5/L27 at 649be31e6c in 0.009 h. Mode 3 saves 8.35 µs on L5, costs 1.69 on L27. Projection 0.09 ms/step average gain pending a wider sample. Default off.

21:00 UTC. A T4096 split prompt weight reader in 1797621868 L27 lane 0 spends 9.12 µs/group waiting for room, 0.54 issuing and 4.43 at the barrier. Independent activation issue/read/service/notification times 1.90/1.26/10.05/0.89 µs. W2 takes ~9.78 µs reordering four rows at a time and ~6.35 with normal gathers. With no lead, W1 math follows the gather in series. For ~514 groups per lane a one-group lead bounds savings at 1.62 ms/layer before W2 and shared path constraints. Estimate 0.04 h CPU, 0.06 h device. Actual analysis 0.027 h. Previous 2048 single-plane gain only 22 µs. Recheck at 4096 with two-phase split math and weight slot reuse, and the reduced address work in row gather 3. Defer changing the weight queues until this test.

21:01 UTC. Long scan trial, delay a shared threshold update by 16384 keys. See tt/dsa/prefill/MULTICAST.md for its bound and 1100 paired CPU scans, 1920 descriptor pairs. The standalone steady-projection trial queued earlier passed a singleton nonzero --shared-ahead. That omits its required baseline. Leave the parser rejection intact and submit both 0 and 1. Withdrawal of my pending command before launch was unavailable via os.pidfd_open on the host Python.

21:02 UTC. 1797617535 L27 T4096 W2 projection finishes at 1700 µs, plan release at 1941, plan copy at 1991 and first activations at 2180 with slot reuse 256. Splitting the planner cannot gain more than ~241 µs given that the release waits for the slowest projection. Instead cover the 4096 × 64 B read of each worker's own latent column under the existing barrier. Bound 189 µs per layer (~42 ms at T32768) less startup for eight groups. Aggregate bandwidth minimum 12.288 µs/chip. Estimate 0.11 h engineering and 0.06 h device. The same worker writes and rereads its column in DRAM. No worker can read the others until after the existing three-way handshake.

21:02 UTC. Prototype and host proof 0.012 h. The 24 projections × 4096 row addresses matched the post-plan source, and all 98304 destinations fit beyond the W2 ring in CB16 or in CB23. The planner and route builder have disjoint buffers. Both waited for the same data before, so the three-way barrier remains necessary even with all stores drained locally.

21:04 UTC. 1797627553 at 7bbb4fc4e7 interleaving 1 prefill and 8 decode steps, 0/3366 timed decode steps on host, no preemptions or recompute. Route audit saved and report_served checked the 1797625205 prompt unions. B1 128/128 149.444 tok/s 68.704 ms, COMPLETE. B16 T128/4096/32768 44.84/20.38/14.55 tok/s per user, mean TTFT 0.417/5.178/42.004 s. T32768 vs original 1:1 means 3.58→14.55 tok/s/user but 29.46→26.55 total decode/s and 37.45→42.00 s TTFT. 0.079 h device including load. Compare 1:16 and account for simultaneous active requests before selecting an interval.

21:04 UTC. Whole-stack GDP comparison, estimate 0.06 h implementation and 0.07 h device. Layer 2 on 1797627439 saved 105.23 µs from a 3997 µs baseline, which projects to 3.37 ms per 4096, about 0.69% of cold prefill. Require identical final logits, recurrent history and memory through every GDP layer. No application to shorter buckets without separate evidence.

21:05 UTC. Added an exact comparison of all 256 GDP shard buffers on the live lane alongside the paired final-logit assertion. CPU 212+7 checks including rejection of incomplete options. Setup took 0.013 h. The dry run retains 192000000 trace bytes as at B16 C73728.

21:05 UTC. B16 BF16 conversation pool estimate 0.30 h engineering and 0.16 h validation. Provisional replay estimates ~25% SWE wall improvement from B8→16 with enough KV to avoid cache churn. B8 1797626298 retained 5.413 GB per chip. The 884736-token B16 pool adds 3693608960 bytes over B8 plus additional state and scratch. The split expert layout saves 4227858432 bytes per chip. Keep standard allocation checks including 5 GiB for ordinary snapshot pools. Only admit the new fixed B16 configuration after checking runtime free DRAM, largest free allocation, actual physical pages and full BF16 format. Target exact logged turns warm vs cold.

21:07 UTC. Fixed conversation pool development 0.024 h including CPU capacity, minimum-free and fragmentation boundary tests. 214+7 checks passed. Warm/cold turn replay should restore 369152 prompt tokens in 160 calls. Added a concurrent CPU projection of SWE100 pressure and latency with the new pool, estimate 0.55 h.

1797627840 at 2c62ee5e9e ran in 0.041 h, all eight BF16-expanded proxies exact at P811008. Adding both striping and load balancing to binned pilot (1797622852) reduced host time 26.538→20.625 µs/query, index 20.921→15.291, shared stream 16.668→11.083. Native BF16 prompt integration pending.

21:09 UTC. **Reject** the proposed split weights plus both shadow V and protected shared W1 in 1797627990 at 793d5b20e9. Device run 0.0345 h. All 1920 saved logit rows read back and rescored. Mean KL/p95/top-1 short .001624/.004750/98.76%, suffix .001493/.004284/99.44%, long .002106/.004664/98.34%, agent .002636/.011472/99.22%. Fails the 0.010000 agent p95 limit. Earlier scheduled trials at this precision are diagnostics only. Retain passing references 1797616852 for standard and 1797621161 for 1M. Isolate shared W1 and GDP independently at the same B16 geometry and check the full BF16 projection control there. Estimated 0.10 h CPU + 0.11 h device, restoring 24 shared matrices costs 138 µs/step at peak, restoring the 104284 BFP8_B GDP columns costs 586.6 µs of useful traffic. Require the same bounds on all four cases.

21:10 UTC. Relative to 1797621161 the KL increase in 1797627990 is concentrated on individual agent predictions, e.g. +0.06418 at 34001, with matching top token. Position 34283 flips top1 from “ omit” to “ remain”. reference.outliers measured mean teacher KL .001770/.002228/.002416/.002636 for 1797621161/1797616852/1797624985/1797627990, respective maxima .04101/.07626/.19607/.09984. CPU analysis 0.024 h. New estimate 0.11 h CPU and 0.035 h board. Rank shared W1 layers on the 4096-token diagnostic from reference/prompt_trace.py using the squared residual error injected by each layer in isolation. Keep enough BF16 to remove 80% of the squared error on those inputs. Each layer costs 5.76 µs B1 at 512 GB/s. Test without changing the reference or the evaluation gates.

21:13 UTC. CPU measurement took 108.43 s. W1 matrices 45, 32, 30, 36, 41, 34, 27, 43, 61, 66, 59, 64, 25 and 23 in decreasing order cover 80.079% of 0.000104738 summed squared error over all 28 shared expert residuals in the fp4096 trace. The other 14 matrices could retain BFP8_B and save up to 80.64 µs per step relative to full BF16 W1. The largest relative residual error was 0.003531 at 45. Sorting by norm would lower total energy 8.59% but requires 15 protections to reach 80% and changes the accumulation order. Keep the original order. The --protect-4k switch is additional to --protect-shared. Measured CPU integration and checks 0.037 h overlapping the trace. 215+7 tests passed including negative counts, layer identity, pinned launch args and floor metadata.

21:13 UTC. 1797628115 2fd3e06a9c single-plane 1:16 completed 4447 timed decode steps on device, 0 on host. B16 T128/4096/32768 per-user 44.44/27.33/28.44 tokens/s. Mean TTFT 0.459/5.970/43.861 s. After first tokens at T32768 all contexts occupied only one decode lane at once. Total 25.36 tokens/s including interleaved prefill vs 26.55 under 1:8 vs 29.46 original. At T4096 total 158.28 vs 173.05 and 192.72. Wall and fairness need both metrics. Device 0.079 h, no preemptions or recomputation. Counts verified from the saved route audit. See .work/http8115.md.

21:16 UTC. Packed prefill diagnosis, 0.02 h estimated, 0.018 h actual. In 1797622135 the three 16×128 fully admitted prefill calls spent 407/400/399 ms inside the worker and mean TTFT was 431 ms. In 1797628115, 397 and 400 ms then a 12+4 split. In 1797619490, width 16 segmented GDP with mixed admission, BF16 W1, split expert weights and 12 ms coalescing took 276/277/279 ms in the worker and 301 ms mean HTTP TTFT. Thus the observed opportunity from that combination is 130 ms. One-element packing alone cannot explain this. Keep 12 ms and segmented GDP in the release comparison. Use the existing standard sweep for total TTFT and joint sampling checks.

1797628489 a4dde42c3c compact GDP with DST feedback matched compact control bytes on all four positions on each of L70/36/7 at 68.842/69.190/68.364 µs. The L70 gain vs 1797619380 is 0.265 µs in the predicted range, about 8 µs/step if sustained. Retest in stack after nearby workers. 1797628401 at 813345cd48 with ordinary planner 2, lane cursor 3 saves 1028/994 µs at L5/27 with stalls enabled but costs 131/181 µs without them. With planner 4 costs are 141/218 µs. Do not promote from instrumented runs. Measure combination with smaller releases on all 28 live inputs in 1797628504.

21:18 UTC. Larger chunk estimate 0.04 h, actual 0.026 h. CPU reference/chunk_bound.py on 1797617933 suffixes at 4096 and 32768, pooled in both orders as a proxy. Per 4096 rows, routing makes 1535.29 groups at 4096. Normalized to that work, 6144 and 8192 need 1450.89 and 1409.09. Saved DRAM 6.35/9.50 ms per 4096, projected 11.48/17.17 ms from (9.4 ms − 1.94 ms startup) / 1535.29 ≈ 4.86 µs per group. Overlap with tile reduction remains uncertain. 8192 would also invalidate 16-bit slot addresses beyond 6553 rows, local plan headers and the 20 arrival digits of 280 rows each.

1797628504 at a4dde42c3c took 0.049 h. Median cold T4096 486.743 ms. The same four-rank layer inputs and output bytes on 28/28 experts. Control before/after 271.737/272.128 ms. Shared prefetch 272.483, slot reuse 272.402, quarter and four-row release 272.463, plus planner 4 270.164. Lane planner with both lags, planner 4, W2 quarter releases, shared prefetch 1 and four-row publish won 28/28 layers, sum 263.251 ms, −8.682 ms per 4K. Project −69 ms for 32K. Integrating as --local-plans, estimate 0.05 h engineering plus 0.05 h device. Check with BF16 shared W1.

21:19 UTC. Added --local-plans in 0.011 h and passed 215+7 host tests. Earlier and smaller buckets retain the original schedule. 1797628682 failed in save_native at validation offset 2112 on 4096 rows, with clean board teardown. Estimate 0.15 h to isolate projection storage vs live KV mismatch.

21:21 UTC. The failed comparison at 2112 was the start column for raw index projections. prefill/read.cpp:150 feeds this vector through index_norm::LayerNorm before publishing to the BF16 keys. Keep raw projections for independent replay with that normalization enabled. On diagnostic captures only, mirror the output of CB32 on each rank to a separately addressed linear stream, then verify that against the paged keys after logical reordering. Validate all four raw projected key vectors agree too. KV comparison unchanged. 216+7 host tests including corrupted raw inputs and normalized outputs pass. Diagnosis and capture changes 0.029 h. No timing claims from instrumented captures. 1797628826 was an argument check failure for --steady-projection with only --shared-ahead 1. Both 0 and 1 in the comparison remain required, corrected command already queued.

21:24 UTC. 1797628744 split B16 unpack with cache levels 4/5/6 on L5 525.394/519.269/517.576, L27 499.101/498.599/498.141 and L61 496.948/495.017/496.011 µs. Average 3.24 µs saving with level 6, predicted 2–3. 1797628830 ring expanded K/V on eight captures 20.057 µs per query vs 20.625 µs without, 14.119 vs 15.291 µs index. Compact handoff 1797628768 20.124 vs 21.898 µs in 1797626496. Both transport comparisons passed.

Batch timing probe estimate 0.09 h CPU, actual 0.037 h. 1797610541 B16 split L5 (97 experts) before unpack optimization 561.56 µs shrank to 462.39 with both sets of weights static in L1, 474.12 when computing single inner tiles. Compare now with unpack both on 16 rows spaced 32 apart from the 4096 reference. Layer-average 108.43 selected experts in fp32 for those rows vs 77.25 for adjacent, 120.79 in one seeded served replay. Keep all tiles and accesses except the part under test. Worker trace records on one rank address 180 non-overlapping 64-byte slots after the selections and end within 16768 of 20480 bytes. Only timing mode increases storage. 226+7 CPU tests passed.

21:25 UTC. Tail analysis estimate 0.07 h. Job 1797628401 W2 latest of all three lanes to weighted sum finish 67–80 µs (e.g. L5 8674→8742 µs in the staggered schedule). Three-way split using the 16 shared tilers after their turn would save at most about 50 µs. Instead the remaining sum to wide completion on that path is 747–843 µs, vs 275–519 in the control. Measure per-panel deadlines including other ranks before choosing a change.

21:27 UTC. Tail analysis actual 0.046 h. With lane 3 and planner 2, L5 T4096 at 1797628401, the final 256 rows received, normalized, expanded and combined at 9476.5/9497.3/9559.9/9586 µs. Late windows spaced 220–222 µs per 256. TP receive combines both sides of each 128-row panel and blocks reuse through the last write. Since its 110 µs interval equals the entire receive-to-combine path, the helpers are saturated. Current two-slot producer can issue first 64 rows earlier by retiring one half of a slot after the first combine. Upper bound ~30 µs per panel, but the helper path itself still takes 110 µs. Reduce first-expansion latency as well by releasing 32 or 64 normalized rows to expansion before the full 128. That removes up to 16 or 10 µs of exposed input time × 32 panels. Target 100–250 µs per layer if sums block later windows. Try on the locally planned, staged, quarter-release combination. Estimate 0.14 h CPU + 0.03 h device.

21:29 UTC. Candidate normalization and send credit schedules 0.027 h engineering. Preprocessing branches balanced for ordinary, paired and both split points. Checked 1024 first-release worker indices (16×32 panels×2 sizes), all 1920 sender notifications/rank, both link parities and all previous-slot ownership. Both halves retain the existing global heartbeat. Every publish still waits for its own sixteen helpers. 226+7 Python tests passed.

1797628981 at a08e21df76, 11 T4096 windows using the ring scan, residual, update and normalized input exact for all live lengths tested. P811008/1044480 took 19.949/22.842 µs/query, interpolating to about 131 s of DSA for 1M on these inputs. 1797629184 HTTP at 6363d78cc5 single user on B16, split weights, striped decode and shadow V with four BF16 shared W1 layers. Cold 128/4096/32768 TTFT 67.64/516.08/4202.60 ms, 156.38/147.88/150.70 tokens/s, three runs each with 128 outputs. Host sampling 0/1143 after first tokens. Fast, excluded for 1797627990 long-agent p95.

21:31 UTC. Layout feasibility analysis 0.03 h estimated, 0.023 h actual. At 8192 the latent staging ring plus a 64-byte slice per row needs 589824 B and two expert payloads need 172032, total 761856 B before any routing plan, input, or output. Existing 4096 layout high water 729536. Sharing 24 columns across paired W1 workers would recover 131072 B each by reusing the output ring after the eighth slot, half the required increment. DRAM source estimate for half of 8192 is 4096 × 10 × 1536 = 62.91 MB, 123 µs DRAM per layer plus packet pressure or ~246 µs with 32 B accesses rounded to 64. Group reduction estimate 2 × 613 µs across those 8192 rows leaves enough room to test. Use T4096 and direct reads of the first half, second half or all. Compare mature steady-state throughput with 1797628504. Estimate 0.08 h engineering, 0.025 h device.

21:32 UTC. --dram-reorder modes 1–3 address test across 8192 rows × 48 faces of 32 bytes, all aligned. Checked every tile destination, Python 226+7 passed. Added --layouts to tt.audit to examine the exact allocator rectangles independently. 0.017 h engineering. Full T8192 scratch estimate +606 MiB/chip retaining existing prompt traces, fits standard B16 at 589312 KV tokens but exceeds 318 MB headroom on BF16 million. Use T4096 for that profile. Based on L2 1797627439 rolling W1 reaches 1024/2048/3072/4096 in 833/1723/2585/3461 µs. At 876 µs per 1024 rows, predicted T8192 7397 µs vs two at 3892, or 6.2 ms saved per 4096 rows of GDP. Measure on a single layer first. 1797629310 69f4c0e6e3 flow-ring with paired/window stream, eight expanded captures, 19.404 µs/query with 13.532 µs index, −0.653 vs 1797628830.

21:33 UTC. For T8192 with 81920 destinations the capacity bound is floor((81920+31×512)/32) = 3056 groups. Keep 68-byte records to limit each lane to 69440 B. In a group the assignment numbers are strictly increasing, so counts of total and high (≥65536) destinations recover each 17th bit. Use six bits each in the count halfword. A planner entry uses a 17-bit halfword offset, six-bit count and six-bit high count. Two records before the first tile store 64 watermarks plus total. Slice at 448 rows to fit 19 releases into the existing 20 six-bit fields. Reuse the ID scratch after each slice, keeping 512 counters outside it. Expected new cost under 10 RV instructions/assignment, up to 607 µs per layer without overlap. Estimate 0.17 h including test. Non-expert study 0.049 h agent, GDP rolling mode supports 8192 in the host model, embedding will require 96 helpers, and DSA has a 512-row window followed by 20 × 384.

21:35 UTC. Planner and address reconstruction 0.052 h. A C++ host harness compiled the grouping loop in plan.cpp with the actual lane_plan.hpp and route_slice.hpp under ASan+UBSan. For 128 sets of routes at each length, all assignments and all three copies of every panel mark matched independent grouping by first use. 8192 rows 10,485,760 assignments including the exact 3056-group limit. 4096 rows 5,242,880 assignments and 1776-group limit. New code inactive on production shapes. 1797629601 mixed GDP replicas on B1 L70/36/7 measured 69.511/69.205/68.778 → 66.340/66.084/67.193 µs. All 24 comparisons unchanged vs compact control. Projected 84 µs saved over 32 layers. 1797629462 restored B16 tag protocol passed 36 probes L5 including all 12 C32768 modes (histogram 0/1/4, pipeline 0/7, prefetch 0/8). Fastest 295.574 µs at 1/7/8 vs 313.310 control.

21:41 UTC. Expert binding, 32-panel coordination and f32 comparison test 0.085 h. At T8192 keep the first 3584 projected rows in two L1 buffers with the rest gathered from DRAM. Counters 8–15 cover the 32 releases on 16 tilers and 40 consumers, with parity acknowledgements on free tiler counters 0 and 3 before reuse of the 512-row input ring. Preserve all fp32 tolerances, exact expert IDs and exact stage comparisons vs two T4096 runs of the same layer. Reran sanitized planner and host tests, 226+7 passed. Embedding 548096f75be uses 96 helpers for T8192, estimate 0.30 h actual 0.058 h. Host mocks checked 32768 stripes and 24576 output addresses for each link count. Budget 0.24 h to validate these buckets on device, longer queue wait. No default changes.

21:43 UTC. HTTP 1797629800 at dde5efd4a3, 0.099 h device, 0.025 h analysis vs estimate 0.04 h. BF16 million capacity, dual split, striped decode, overlapped loading, XOR, 24 shared W1 rounded and shadow V, each request with 128 outputs.

| Prompt | TTFT s | TTFT floor s | Step ms | DRAM ms | Share | Tokens/s/user and total | Host steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
|128|0.063329|0.00886–0.04665|6.9086|4.3702|63.26%|144.747|0/127|
|32768|4.512528|0.64638|6.7730|4.5320|66.91%|147.645|0/127|
|1048448|260.563925|27.72772|8.5787|5.4493|63.52%|116.567|0/127|

The last row filled the context to 1048576, no prefix cache hit, no preemptions. Streaming client measured 261.654 s total including prompt (0.489 outputs/s). Using serving.grading for the floor, T128 meets COMPLETE, 76.95% of BF16 decode ceiling and TTFT 0.745× the limit. Its TTFT floor is bounded by 10–512 experts per layer, no route recorder in this job. The longer two are FPU limited even at the maximum union. Checked the 381 scheduler records individually. The last call into prefill took 53.372 s because it fences all outstanding nonblocking replays. At T32768 the first seven calls returned in 0.012 s and the last took 4.473 s. End-to-end HTTP times include the fence.

This sweep only recorded usage and timings. Adding response text to all future sweeps and checking the stream with a CPU test took 0.012 h vs 0.02 estimated, 226+7 passed. This precision combination remains disqualified. Job 1797629617 dc4ecffd0a restored all eight B8 sessions exactly but missed the agent p95 gate at 0.011895 even cold. The restoration test isolates cache behavior from precision.

T8192 integration estimate 0.18 h after separate binding work, opt-in for the standard arena. Budget one extra prompt trace and about 606 MiB/chip. Compare with two T4096 calls at identical length, including fp32 before adoption. Retain 4096 for the million-token arena until memory is measured.

21:45 UTC. 0.034 h for --prefill-8192, standard BF16 cache, 32K–128K context, local plans, no snapshots. A separate 48 MB trace reserve over the T4096 allocation, in addition to scratch. 227+7 host checks passed. At B16 a 192 MB reserve in 1797627990 had 29.5 MB free after capture and 4.833 GB of DRAM free/chip. The synchronized breakdown also captures the 74 sublayer traces, so allow an extra 80 MB for that diagnostic job. Direct comparison deferred until the standalone launches are checked.

1797630155 e522ad9fc2 delaying tail selection by 16384 keys at prefix 811008, mean index 13.238 vs 13.532 µs in 1797629310, host 20.237 vs 19.404 µs/query. Of the 0.861 µs saved in cutoff work, extra issue and consume costs 0.241 + 0.374 µs. Keep the original cutoff pending handoff trials.

21:47 UTC. T128 service study, estimate 0.19 h plus 0.05 h on device and 0.16 h for GDP analysis in parallel. 1797617933 T128 57.487 ms, serialized parts measured MoE 42.262 and GDP 15.626 ms. Prior T128 1797608368 L5 finished at 2047 µs. Three W2 lanes finished at 1805/1808/1777 µs, about 1550 µs after routing. With 374 distinct experts the minimum payload is 514.72 MB or 1005 µs/chip. Four streams can at best save 388 µs here. At the typical 234 experts the expected saving is 120–200 µs/layer, about 3.4–5.6 ms over all 28 layers, if projections overlap. At T128 there are sixteen unused cores and no shared W1 input staging, unlike the 4096-row shape that gained nothing from a fourth stream. Assign those cores the independent shortcut computation followed by an 8+8 expert stream with up to 536 M32 groups in the shared plan and two 64-row outputs. Require exact snapshots and the same fp32 tolerances.

1797630312 d583994de0 early latent column fetch, T4096, L5 and L27 with shared prefetch off and on, stall instrumentation enabled. Four-phase mean 11501.8→11351.5 µs. Two phases original ordering 9650.9→9574.9, slot reuse 256 9562.8→9467.3. Gains below the 189 µs bound. Next test with local plans where the lost time is on the critical path.

21:49 UTC. Four-stream T128 candidate 0.033 h. Keep the T128 planner layout (48 halfwords, 51552 B) including both 64-row watermarks. Matched credit counters with the eight existing sum workers. Verified ownership of 143136 expert assignments per schedule with cuts after 3, 24, 48 or 96 groups, every possible readiness watermark, offsets and order under UBSan plus 759416 assignments for the original T4096 case. Host checks 227+7 passed.

1797630433 b333e6960e, T4096 through B16, weights with shadow V, split experts and full shared W1. Extra GDP mode bits 36 and 62 produced identical final logits and all 28409856 recurrent bytes (history and state). Paired breakdown GDP 127.697→124.711 ms, whole prompt synchronized 497.527→493.772 ms. The 2.986 ms GDP gain is close to 3.37 ms projected. Original uninterrupted 485.197 ms. Estimate 0.05 h to test the candidate through the adapter on T4096 before carrying through to HTTP.

T128 GDP feasibility 0.047 h engineering, 0.16 h estimated. Old 1797570069 measured about 73 µs entry, 113 µs W1, 100 µs until first gate panel, 53 µs W2 tail, 56 µs TP and residual and 53 µs unmarked. With 38 workers a 12-tile K slice and two 64-row panels use eight FP32 destination tiles. Compute bound 91.0→72.8 µs, BF16 bank bound unchanged at 122.88 µs, mixed 79.68→88.32 µs. Prefetch during entry can cover 23.04 or 16.56 µs, recurrence overlaps the second panel. Estimated total gain 50–90 µs/BF16 layer, less on mixed. Authorizing an isolated 0.30 h implementation and a 0.03 h device profile.

21:50 UTC. Added --rolling-gdp (0.015 h), with 228+7 host checks. Restrict to 4096-row GDP launches on the tested split and shadow V combination. Retain the earlier schedule on every smaller and larger bucket. Reject overlapping overrides in the paired comparison. Compare 1797630433 and the local plans control, then time with HTTP if still faster.

21:53 UTC. B16 NoC study estimate 0.14 h and a 0.04 h job. L5 at 1797616424 between ID availability and last stripe, gates 83.59→399.13, dedicated up 84.96→368.98 and down 82.63→494.91 µs. First 20 W2 stripes take 112.71 µs including waits, about 65 µs behind W1. All 56 expert readers use NoC0 as seen in tt_metal/impl/kernels/kernel_types.cpp. NoC1 carries traffic for the activations. 120.79 distinct experts per layer on B16 C32768 mean 166.24 MB or 324.68 µs in reads, independent of placement, and activation fanout is 16 × 10 × 2048 × 24 = 7.864 MB. The alternate network has room to carry some of the 83.12 MB W2 reads. A quarter of the 96 µs observed tail is 24 µs/layer, +0.67 ms potential on a full step. Keep DMA and waits on their existing processor and change only network assignments. If the measured hot weights or bank counters show a smaller bound, discount accordingly.

1797630501 b333e6960e balanced scan matched residual, update and normalized input through all windows. P262144/811008/1044480 took 12.892/21.783/25.100 µs. Slower than 19.949/22.842 µs on the ring at the latter prefixes. Analyze additional overlap in the scan and work outside it, budget 0.21 h.

21:53 UTC. Batched role placement and controls 0.044 h, 228+7 CPU checks. Modes independently reverse weight and traffic NoCs for the latent (bit 0), dedicated expert up (1), router (2) and shared (3) groups. RISCV_0 keeps mailboxes and activation traffic, RISCV_1 handles weights. Every comparison retains a mandatory mode 0 control and identical results checks on four ranks.

21:56 UTC. 1797630712 at d5c31a8402. In 80 concurrent replies (16 users × 5 turns) compared to individual cold requests, all 3240 token IDs matched, warm sampled 0/264 and overall 0/3424 on the host, all 160 first tokens on the device. Peak active 16, 154 GDP snapshots saved using 32 slots, none skipped, 369152 restored and 323176 computed prompt tokens. Verified exact prompt digests, inspected decoded samples on every wave, coherent discussion of xarray. Warm waves 59.127 s combined, sequential cold calls 118.915 s. The project_pool estimator on the measured sequence of admissions predicted 64.753 and 123.819 s respectively, 9.5% and 4.1% high. Validation 0.034 h vs 0.05 estimated. Same precision as 1797627990, so repeat with passing weights.

Pool extension estimated 0.09 h and 0.075 h device. 1797630712 after B16 trace capture DRAM free 1657739264 B/chip, largest 202822016 B per bank. Adding 98304 BF16 slots consumes 1006632960 B, expected remainder 651106304 B/chip. Preallocation guard still requires contiguous space for KV, 32 snapshots and 1 GiB spare, observed 43427584 B/bank beyond the required free bytes for the new layout. Keep the existing 884736 layout. On 20 permutations of the SWE-short transcript projected to 100 tasks at B16, increasing the pool to 983040 has no impact at the recorded lengths (4611 s, no preemptions). With prompts 20/35/50% longer it reduces projected wall time from 5038/6402/9140 to 4886/5266/6768 s. Preemptions drop from 0.60/3.45/9.45 to 0/0.40/3.0 per evaluation. These are sensitivity estimates, not evaluation results.

21:58 UTC. Added a second explicitly sized conversation layout with identical allocation and prefix guards. CPU tests verify both shapes, the 983552 physical slot count, contiguous allocation and one-byte guard boundaries. 229+7 passed. Implementation 0.026 h excluding commit queue. The next replay uses BF16 shared W1, as the previous precision is ineligible.

1797630978 at 20b303fd8a on the one-user BF16 million service, shadow V and 24 rounded shared W1, failed agent KL p95 .0104214, mean .0024301, top-1 99.61%. In the 512 agent rows 2 top choices differed vs standard B16 capacity 1797627990, and all predictions had changed logits starting at 33811. The remaining 1408 logits rows on the two short tests and long_32768 were exactly equal. CPU recomputation of the four gates and comparison 0.012 h. Selection on long prompts changes to a six-shard reduction layout above 32768 under the million-token profile, so check both profiles.

87cf1e18de0 trial 38-worker T128 GDP W1 implementation 0.12 h including hooks vs estimate 0.30 h. CPU simulations include actual W1 source and 38 readers in all six schedule and precision variants. 624640 bytes per worker at depth 12. Await on-device timing with --short-w1-depths 0 4 8 12.

22:03 UTC. 1797631059 at 20b303fd8a, B16 standard capacity and split experts with BF16 shared W1. All 1920 teacher rows checked. Shadow V passes all four tests, so advance this before considering the rest. Report calculation 0.006 h, board 0.026 h.

### 1797631059-20b303fd8a

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0016642 | 0.0038365 | 98.96% | pass |
| short | 0–127 | 128 | 0.0026166 | 0.0033630 | 98.44% |  |
| short | 128–255 | 105 | 0.0025753 | 0.0099184 | 99.05% |  |
| short | 256–383 | 121 | 0.0009388 | 0.0034765 | 99.17% |  |
| short | 384–511 | 128 | 0.0006501 | 0.0016888 | 99.22% |  |
| short | all from 128 | 354 | 0.0014090 | 0.0047416 | 99.15% | pass |
| short | 128–255 | 105 | 0.0029556 | 0.0184196 | 100.00% |  |
| short | 256–383 | 121 | 0.0010928 | 0.0038084 | 97.52% |  |
| short | 384–511 | 128 | 0.0004393 | 0.0017897 | 100.00% |  |
| long_32768 | all from 32768 | 482 | 0.0019413 | 0.0050703 | 98.34% | pass |
| long_32768 | 32768–32895 | 128 | 0.0043971 | 0.0106544 | 98.44% |  |
| long_32768 | 32896–33023 | 98 | 0.0017950 | 0.0098157 | 96.94% |  |
| long_32768 | 33024–33151 | 128 | 0.0006794 | 0.0023577 | 97.66% |  |
| long_32768 | 33152–33279 | 128 | 0.0008596 | 0.0033161 | 100.00% |  |
| agent_33811 | all from 33811 | 512 | 0.0024422 | 0.0088837 | 99.02% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0023194 | 0.0097710 | 97.25% |  |
| agent_33811 | 33920–34047 | 128 | 0.0028956 | 0.0085167 | 100.00% |  |
| agent_33811 | 34048–34175 | 128 | 0.0032469 | 0.0086668 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0014921 | 0.0057918 | 98.44% |  |
| agent_33811 | 34304–34431 | 19 | 0.0010716 | 0.0057013 | 100.00% |  |

Estimate 0.20 agent h and 0.05 h board. T4096 MoE 1797628401 starts shared W1 after 1415 µs, the last gate projection releases after 1750 µs. Each of 16 workers reads 256 rows of a residual. In 1797617767 assisting only on the shortcut advanced W2 but regressed the last sum. Use 24 workers per input to reduce both times, preserving precise RMS and all panel order. Max 85 rows per worker saved ×5.4 µs ≈459 µs/layer, 12.85 ms at T4096. Aim 150–300 µs/layer after contention. Keep the larger B16 workload and existing TP paths unchanged.

22:04 UTC. Shared and shortcut readout schedule --early-shared 2 implemented in 0.029 h for T4096, off by default. Eight shared workers per input join 16 readout workers, each participating in credits for 16 panels of 256 rows. Host checked each of 8192 row assignments and 32 panel counts. Same normalization kernel and scalar arguments as the two principal groups, 229+7 host tests passed. Device replay compares with local plans, probes both L5 and L27 and retains full exact comparison.

1797631154 at 85c2e168a8 diagnostic packed and interleaved HTTP with rejected precision. TTFTs at B1 128/4096/32768 means 67.043/492.517/4226.385 ms. B16 287.220/5825.812/42945.071 ms and 49.768/27.721/29.200 tokens/s/user. No preemptions, no repeated prompt chunks, 0 host steps of 4431 (including B1 2048 and 8192). No host first tokens. 0.065 h board. T32768 runs 2032 decode steps for 16×127 continuations. User speed benefits but barely overlaps completions. Preempting those steps every 16 verges on sequential service here.

22:06 UTC. 1797631388 at 85c2e168a8, split, shadow V, protected 14 shared projections. All 1920 teacher rows checked in 0.006 h CPU and 0.023 h board. KL p95 short/short suffix/32K/agent .007117/.004011/.007128/.009722. All pass but agent margin is only .000278. 1797631472 at 85c2e168a8 with local plans and BF16 shared W1 achieved T128/4096/32768 56.886/480.096/4156.050 ms (4.27/16.46/15.44%). Median of 3. Board 0.022 h. Versus 1797617933 at earlier settings the 32K drop of 70.1 ms agrees with 8×8.7 ms predicted, but this comparison includes weight changes.

Estimate 0.22 h for a single launcher for the validated standard, conversation and million-token geometries. Use consistent weights, context, chunking, scheduler, trace sizing and packing in the service and benchmark commands. Keep the lower-level interfaces for individual kernel and allocator tests. Simulate every selected command with device imports prohibited. In parallel review 1:16 vs 2:1 interleave from prior HTTP samples (0.10 h estimate). Long-attention relay proof estimate 0.40 h host and 0.08 h device. Reclaim six workers for pilot overlap and reduce broadcast congestion by storing 16 separate pages among peer receivers and rotating gathers in six-page groups. CPU model estimates 0.63–1.07 µs/query and up to another 1 µs/query if pilot preparation can overlap, around 7–10 s at 1M.

22:09 UTC. 1797631551 at 7da478ce81. Captured and checked the normalized cached keys versus live paged reads at row 3584 of all eight DSA layers, and saved raw goldens for independent replay. 0.019 h board including load. Unprofiled T4096 506.965 ms on the one-user million layout. No guard changed. The longer repeat with the same weights will be a timing control, since the 24-rounded-shared-W1 setting failed agent KL.

8d7b918889c six-shard relay implementation. 3066 host schedules, 36542944 received pages and 640 descriptor comparisons checked before requesting the device. Pilot bound updated to 3.4–4.6 s above 393216 only if relay costs are small, because helpers must finish inside 12 µs/query and the measured direct cost for 7680 keys is 16.11 µs. Four cohorts sharing their pilot keys would cut traffic from 180 to 45.6 MiB/chip.

serving.release combines all prescribed measurements and evaluations with three concrete launch profiles in serving.profiles. Defaults for trials are BF16 shared W1, mixed GDP and split experts, local expert plans, 4K chunks and prompt packing on standard, 983040 shared KV slots plus guards on conversation, BF16 ring and XOR on million. Startup options, including snapshot count, come from the same definitions. Explicit mode options remain available in the engineering tools. CPU checks parse every public action with the destination parser and compare all model and scheduler arguments to the launcher's resolved values. 232+7 checks passed. Implementation and validation 0.056 h. Await device checks before release.

22:10 UTC. Interleave estimate from 150 simulated B16 waves at 128–32768 prompt and 64–1024 output tokens. Compare standard 2:16 prefill to decode scheduling vs default plugin 2:1. Project mean user 26.0→31.0 tokens/s with total 184→176 and TTFT 10.7→12.3 s. At 4:32 projected 31.3 per user but paces longer bursts of 2.64 s vs 1.49 s of prefill. At 1:16 measured in 1797631154, long sessions actually serialized decode. Trial 2:16 for standard here to limit burst latency. Conversation and single-user profiles retain plugin scheduling.

1797631619 with handoff and no flow relay matched all 8 P811008 captures, index 13.430, direct 2.410 and attention 1.127 µs. Wall time 21.130 µs/query, slower than 20.057 at 1797628830 without handoff. Keep ring before the flow test. 0.046 h board with expanded pilots.

22:11 UTC. 1797631784 (8d7b918889) B16 stride 32 over FP32 captures, L5/27/61 distinct experts 140/107/88. Isolated timing, masks make invalid outputs. Layer times 599.40/513.60/472.36 µs. Keeping both projections hot 353.95/352.17/354.53, keeping W1 hot 410.76/389.78/386.18, W2 hot 437.59/405.16/400.14. With all reads but minimal K and no SFPU 590.38/489.56/441.80. Board 0.007 h. Focus on bandwidth. B16 L5 issued weights by 83.45 µs. First 20 stripes finish by 174.78 µs on the slowest W1 worker and 207.80 µs on W2. The 32 shared readers fetch only one of three W2 stripes before this, and finish up to 180.54 µs in. Opportunity to prefetch 32×(64+72)×2048=8912896 B (17.4 µs at peak) under route calculation. Increase CB3 to 64 or 96 tiles. Trial expected 5–12 µs per layer, up to 0.34 ms B16. Static per-worker peak 701440 B by summing CB descriptors for 96. Estimate 0.07 h and 0.012 board hours.

22:11 UTC. B16 CB3 depth 1/2/3 and stride comparison in 0.012 h, 232+7 host checks. Three CB sizes leave the kernel read and consume loops unmodified. Two-deep credits allow W2 column 2 to overlap output of column 1. Three-deep credits allow all 96 tiles to arrive before W2 and the expansion weights to overlap W1. Per-comparison exact selected IDs, scores and output for all ranks, plus independent fp32 checks before and after timing. Device run queued with the same stride and layers as the mask study.

22:12 UTC. 1797631810 at 8d7b918889 expanded replay, 8/8 exact, handoff with --flow-ring --pair-stream --window-stream averaged 16.953 µs/query, index 13.067, attention 1.114, direct 1.444. Against 1797629310 without handoff 19.404 µs/query and 13.532 µs index. Wall timing exceeds kernel local gains so do not rely on a full 2.451. Estimate 0.03 h to set up and check an unexpanded T4096 measurement at 11 prefixes, 0.05 h board. Potential ~0.45 µs/query × 8 layers × ~1M, 3.6 s. Prior 1797628981 ring control at P811008 19.949, P1044480 22.842.

22:13 UTC. 1797631914 at 0da9047831 took 0.019 h. All twelve T4096 prompt variants matched the reference program bytes at L5/27. First 128/64/32 normalized rows 9339.17/9311.98/9285.90 µs L5 and 9339.27/9358.00/9336.33 L27. Returning half credits 9340.68/9299.78/9291.56 and 9360.37/9343.53/9341.80. Sending after 32 saves an average 28.1 µs or 0.79 ms of 480.10. Check across 28 layers after choosing larger layout. No gain for shorter credits.

22:13 UTC. Estimate 0.10 h maintenance. Service and harness runs already shut down via SIGINT to the owned vLLM parent with a 90-second grace period. The outer job supervisor previously treated Ctrl-C as an exception, unconditionally killed the process group and could skip post-job diagnostics. Forward an interrupt during the supervised child lifetime, retaining the existing deadline, stall and unclean-exit handling. CPU test with an isolated child. Document daily use, cache budgets and reproducible launcher commands.

22:14 UTC. 1797631981 05bd36b1e0 T4096 --dram-reorder 1 failed routed output at L5 (relative .700134, PCC .749139). Gate, latent, shortcut, shared and FFN input all still correct. The address simulation counted bytes but missed a transport constraint. Like 52448ca894 earlier, 32-byte DRAM reads had inconsistent low address bits. In 32 rows and 3 columns the source face addresses are at 0 and 32 modulo 64, whereas both destination faces are at (row % 2)*32. Exactly 96 of 192 reads violate congruence. Stage 32×192=6144 B in the unoccupied column space, then issue local reads after the DRAM barrier. T8192 sacrifices another 96 column rows. Estimate 0.09 h, no extra L1. Keep the original fp32 and exact program tests.

22:14 UTC. Aligned staging 0.020 h through host checks. All 192 faces target distinct aligned addresses with staging in the skipped column rows. Checked all eight banks at every row in 4096 modes 1,2,3 and 8192 modes 2,3, including that all scratch rows lie inside the DRAM-backed range. A first barrier retires local and off-chip source reads before splitting staged rows into faces. A second barrier still precedes publication.

22:16 UTC. Service control, invocation examples and CPU verification took 0.044 h active, apart from fixing gather alignment. The supervisor sends SIGINT only to its own application at the first termination request. Existing watchdog and diagnostics remain in force and include a 90 s ceiling for application shutdown. A child in a separate process group exited 0 and prior handlers were restored, and a second signal could not extend the deadline. 234+7 host checks passed. The user documentation now names serving.release as the primary launcher and gives the exact acquisition and validation commands.

22:18 UTC. At 1797631914 T4096 L5 the three W2 lanes finished at 7990/8697/8739 µs with equal-length lists. L27 7972/8560/8670. Use 1955 µs for the start, mean 6030 vs 6720 µs, about 11.4% higher throughput on lane 0. Across all 12 runs lane 0 finished 627–796 µs ahead of the slowest. Giving it about 9 groups per 8 on each other lane projects about 240 µs off the final scatter (6.7 ms per 4K). Final receive trails scatter by ~190 µs, so only part may translate into full-layer time. Estimate 0.16 h development and 0.04 h board. Add optional biased lane lists preserving all group creation order, local lookahead, panel boundaries and weights. Keep the general balance control at zero. Pair 7/9/12/16 rounds against even lists.

22:19 UTC. Implementation and testing of --lane-bias 0 7 9 12 16 took 0.024 h through CPU validation. reference/check_lane_plan.cpp built using g++ -std=c++17 -O2 -fsanitize=undefined with each NEMO_LANE_BIAS value 7 through 16 plus equal lanes. Checked planner offsets and replicated headers, lane sizes, assignment order and release watermarks across 1777 possible group counts per version and all 3 lanes. Maximum list length 646 records plus header (44032 B) vs 592 records plus header (40384 B) for the control. 234+7 host checks passed.

22:23 UTC. 1797631999 at C32768 B16 feedback control 23.3447 ms, down unpack 21.9439, both 22.0188, down with single-bit plan flags and compact histogram 21.8919, both compact 21.9756. Forward times down compact 19.1377, both compact 18.3268. Favor down compact pending comparison with release weights in service. All eleven schedules left outputs identical. 1797632527 L27 T8192 passed the reordered projections and produced exact intermediate snapshots vs control at mode 3.

22:23 UTC. GDP throughput study took 0.11 h of 0.30 estimated. At T4096 1797627439 cadence 107.1 µs/128, scanner 96.5 service, W1 99.2. Saving 5.8 µs on scan saved only 1.3 across the layer. TP grouped send and direct slot placement estimate 0.45 h. Removing the loopback send saves up to 4.55 µs per link/64 and removing the DRAM round trip saves 786432 B/64. With 48 µs TP per 64 and 94 µs W1 per 128 the schedule projects 3491 vs 3892 µs/layer.

22:23 UTC. Overlap research and first trial estimate 0.30 h. At B1 C32768 1797626619 GDP averages 67.67 µs including TP after projection workers finish around 45.6 µs. MoE averages 92.25 µs, floor 71. Reading 72 of 96 tiles early per gate and latent worker shifts 5.90 MB (11.52 µs at peak) into the preceding GDP program. Allow 3.4 µs per worker for local copies. Target 5–10 µs/pair at unchanged weights and outputs.

22:26 UTC. Weight lookahead 0.056 h through 235 + 7 tests. Replaced the proposed local copy with a pinned first operand of 80 tiles per worker, moving 6.55 MB (12.80 µs at peak) into the GDP tail. Only a worker busy on GDP gets a relay. Each relay uses its own shard and targets the busy worker's distinct allocated shard. Program completion covers remote writes. The 44–62k delay cycles control contention only. The untimed replay executes all programs in order. No cross-layer storage survives the paired layer. Randomized tests covered 512 placements plus duplicate and capacity errors.

22:26 UTC. 1797632610 row gather 3 regressed T4096 9.77 to 9.95 ms and 9.30 to 9.43, neutral at 10.58. Drop. 1797632502 GDP B16 replicas matched including inactive lanes. 1797632760 two T128 GDP layers 438 and 399 µs, output relative .0040 and .0024. 1797632774 short fourth rejected at argument parsing because the VC sweep requires 512+ rows, no execution.

22:27 UTC. Estimate 0.02 h to fix T128 test setup. controls() added a HiFi4 baseline then repeated "inherit" in the VC mode list. Deduplicate the VC labels while keeping every trial and all checks including the minimum length for a VC sweep. Test all combinations of arithmetic, store and reuse controls. Actual 0.012 h.

22:28 UTC. 1797632777 L5/27/61 mean µs B16 across network masks 0/1/2/3/5/6/7/8/9/14/15 were 503.43/503.89/508.91/522.48/534.52/506.15/600.24/517.34/509.40/489.71/610.22. Reversing all except latent in mask 14 saves 13.72 µs on that sample, projects 0.384 ms for 28 layers. Pair with both leading unpack options and the compact histogram. Estimate 0.03 h for harness and checks.

22:31 UTC. Harness through CPU verification 0.016 h. All 235+7 tests pass with both matrices, VC controls retained and no device imports. 1797632796 69c42599d8, B16 sessions on 884736 slots with 4 protected W1 projections. Reuse matches cold exactly, including all five recorded turns. Agentic p95 .0118957, same defect as the eight-user case, retain full W1.

22:31 UTC. 338e5208eaf direct TP prototype, 32 descriptor controls, 160 variants and eight C++ host simulations passed. See tt/gdp/notes.md. Separate instrumented and throughput runs to quantify interference.

22:32 UTC. GDP direct placement implementation + checks 0.13 h (estimate 0.39 h) plus experiments in queue. At 1797632610 two phases with W1 lag, slot reuse, shared prefetch and original row gather (runs 14 and 30, averaged over both layers and four ranks), B3 lane 2 W1 read barrier took 7.242 µs/group and compute wait 5.464, vs B2 on the same lane 4.541 and 1.133. Three W2 barriers on lane 1 took 6.579/7.231/6.452 µs for B1/B3/B6 vs 3.533 on B7. Bank and lane indices are zero based. Reversing entire networks hurt earlier trials. Redirect just the expert read VC of the slow streams to preserve projection timing. With ~510 groups on a lane, the ceiling is the 627–796 µs spread measured across lanes at T4096. Aim to cut 0.15–0.30 ms, estimate 0.06 h CPU, 0.04 h board. Compare original, 3 hotspot assignments and uniform settings independently. Keep all controls.

22:33 UTC. 0.012 h through 236+7 CPU tests. The ten schedules target the four slow readers separately or together and include uniform VC0/2/3 controls. All 480 choices checked for exact stream selection. The profile run also checks incoming, assigned and restored channels on both stages and each rank.

22:34 UTC. 1797632965 dd8875fb2a 983040 BF16 pool with 32 prefix slots, consumed-first, full shared W1, before local plan integration. Check time 0.008 h of 0.02 h estimated. 80 recorded completions at 16 users matched cold exactly on 3240 generated tokens. Warm pass 58.988 s, cold solo replays 119.050 s. Readable replies through turn five. 369152 tokens reused, 323176 computed on warm run, 154 snapshots saved, zero skipped. Host sampling 0/3424 steps and 0/160 first tokens across both. Warm pass alone 0/264. Exact equality also checked on prompt hashes.

22:34 UTC. Estimate 0.06 h for teacher checkpoint coverage, 0.10 h device. The adapter uses chunks of 4096 rows, then a final partial prompt up to 1048064 followed by 512 forced steps. The saved 1046528 carry lies inside that last prompt call. Read the other five available positions at both L0 and L23, preserving the serving bucket boundaries. Check relative state, convolution history and worst head, plus 512 final logits vs CPU. The older layer-isolated runs 1797590837 and 1797593833 used 2048 buckets with the then-current weights. They give independent diagnostics without inherited layer error.

22:35 UTC. Carry report and CPU checks took 0.016 h, 237+7 tests passed, including missing or duplicate ends, nonfinite values, wrong head and lane. Isolated coverage 12/12 points through 1048576 with relative state L2 .002904/.003272 at L0/L23 and update .003878/.006124 there. The live teacher output report requires ten measurements.

1797633211 1f61ae95a4, B16 with no shadow V and 4 protected shared projections, all gates pass. Agentic mean .001831, p95 .007273 and 99.41% top-1. Short suffix top-1 97.18% vs 99.15% with mixed GDP and BF16 shared. Precision study, no change to selected path. Runtime 85 s.

22:36 UTC. 1797633297 1f61ae95a4 T128 projection ring depths 0/4/8/12 in µs. First GDP layer 441.54/416.34/394.74/389.32, mixed layer 399.62/362.98/359.65/361.48. Expected across 1 BF16 and 31 mixed layers 1.286 ms saved with depth 8 vs 1.235 with 12. Aim to recover 2% of T128. Compare all state bytes and logits on the same input. Estimated harness and service integration 0.10 h, board 0.05 h.

22:37 UTC. Paired short comparison implementation 0.021 h, 237+7 CPU tests passed. Bind both in the full 4096-prompt allocation. Retain each non-GDP callable, compare all 32 outputs at all four TP ranks, history and state, logits and alternating whole-stack traces before release. 1797633317 early shared 2 cost 79/122 µs on L5/27 vs 9382/9381 µs so drop it.

22:39 UTC. Accounting correction, estimate 0.05 h. Earlier cold floor reports included GDP projections and omitted the recurrent matrix products. In reference/fp32.py each token does three 128×64 state predictions, three 128×64 rank-one updates and a final 128×64 query read per head. This adds 7 × 128 × 64 × 6 × 32 = 11010048 useful MACs per chip per token or 0.1448 µs at peak. Score mixing, decay, activation and other vector operations run on SFPU or data movers and are excluded. Account for split two-plane expert products as two HiFi2 passes at 32 cycles each, equivalent to one HiFi4. Keep the old records and their original checks reproducible. Estimated change at T4096 +0.593 ms of floor, or +0.12 percentage points at 480 ms. Timing and DRAM usage are unaffected.

22:40 UTC. Corrected prefill accounting and compatibility checks took 0.011 h. 239+7 CPU tests passed. report_speed reproduced all four historical floor totals at 1797617933 and 1797600720 including the original suffix traffic checks. New prompt records identify their recurrence work explicitly. The independent per-chip count is 336 HiFi4 tile equivalents/token.

22:43 UTC. Serving schedule integration, estimated 0.07 h actual 0.025 h. Keep control profiles stable through paired tests. Candidate switches --batch-route down/both, with suffix 14 for exchanged expert networks, apply lookup and compact bins only at B16. The existing B16 compact trial predicts ~1.45 ms savings per step. --short-projection selects 38 readers on the T128 trace and accounts for the additional 22444 protected per-layer columns summed across the model. --million-scan flow combines handoff and paired streaming, with an expected 3.1 µs/token gain at 811008 over ring per attention layer. Flags and metadata pass through the HTTP sweep and standalone worker. 240+7 CPU tests passed.

22:46 UTC. T4096 resource analysis 0.044 h, estimate 0.08 h. At 1797633317 L5 control there are 1515 groups at fp32 routing. Two split projections read 1515 × 2 × 768 × 896 B in at least 4072 µs. The activation workers on the first lane finish at 8011 µs. All lanes finish by 8716 µs. The last two TP readiness events for sum are 8589 and 8796 µs, last receive at 8903 µs, local combination 9008 µs. The 16 shared workers need ≥1165 µs for each of W1, W2 and expansion at peak. Observed W1 2100 µs, W2 1350 µs before expansion. A first sum at 3752 vs last W2 at 4963 leaves ≥1.2 ms of early sums unused, but the last sums reach the fabric just in time. Accelerating shared W1 in isolation can at best recover the last 107 µs between sum and receive. Combine lane balancing with earlier shared release before more work on either.

1797633366 at 981fae0e81 passed all timing and replay checks including the corrected suffix replay, 575 s board. Cold time 260.153 s vs 395.859 before the revised expert representation and streaming DSA. Historical 10.66% becomes 10.72% with recurrence. CPU reference completed in 76357.09 s at 22:46, all 512 rows and 262144 logits finite. Last position 1048575 top ID 22296 matched, KL 0.00001961. This is a single-row diagnostic on an older precision profile. Check all scored positions from the last 512 using the BF16 shared projections. Estimate 0.12 h board, 0.03 h for validation.

1797633941 at 95bfbf9bd2 relay failed the nonnegative counter assertion in report_scan. No measurements accepted. The relay sender left two reserved words unwritten. Keep all counter checks and test complete initialization.

22:47 UTC. Release standard worker at 95bfbf9bd2, 1797633960, 63 s on board plus 0.006 h CPU of 0.03 h estimated. All 1920 logits rows exactly equal to 1797631059 with the same fp32 scores, including 512 agent tokens. Local routing plans preserve accuracy in this configuration. Relay counter diagnosis and poison test took 0.016 h. All 19,888 simulated restores wrote the eight-word record completely.

22:49 UTC. K/V delivery trial, estimated 0.14 h engineering and 0.05 h board. At P32384 1797594172 median issue/barrier on V and K 52.3/105.9 µs, up to 196 µs at the barrier. The DRAM floor is 393 µs for all 96 workers with no staging. The actual reads depend on which rows miss the 12288 L1 entries. At P8192, all resident, the 43.2 GB/s injection floor is 48.55 µs per worker across both halves, issue/barrier 52.3/31.3. A one-page lookahead using tagged reads can cover roughly 30–50 µs per 384-token window at 32K, 20–34 ms/prompt. Compare two 16 KiB slots with four, the latter paid from local KV (9216 resident rows), first with the unmodified schedule at each prefix. Every query, rank and chosen ID must agree with the same direct gather.

1797634023 95bfbf9bd2 dual ring, P811008 BF16 8 real captures mean 16.393 µs/token vs handoff 16.953, shared stream 8.063 vs 9.532. Board 140 s. Approximate saving across the final 786432 tokens 3.52 s. Check integrated T4096 if it clears all prefix boundaries. 1797634164 eecf60950c B16 stride 32 shared depth comparison halted in the control. 15/16 fp32 route sets at L5 with relative residual error .000801. No depth changes accepted. Replay the gate on the extracted shortcut and measure the 10th and 11th score margins, estimated 0.15 h in parallel.

22:53 UTC. Tagged K/V implementation and CPU checks 0.058 h. Simulated all lengths 1 through 2048 with a delayed consumer at each of two and four slots. Verified that outstanding, published and retired slots remain ordered without alias on partial last pages or K to V transitions. 240 host and seven SWE image tests pass. The standalone comparison must also verify every result against the original algorithm.

22:54 UTC. Eight-thread independent 16K replay through L48 matched the million-token prefix exactly on 150994944 residual values. 388.70 s CPU. See reference/notes.md. Attention investigation estimate 0.30 h. 1797634174 passed exact T4096 outputs with prefixes through 196608, including full cache at 196608. Repeated timing stopped after the 512-row control at 22:51:22. At this position handoff is disabled in the running kernel. Isolate the pilot cutoff and shared data paths. One tool inspection request was aborted before dispatch. No changes resulted.

22:56 UTC. 1797634174 tripped the watchdog at 22:54:27. Triage completed and QB2 reset with 60 s cooldown, next job at 22:56:20. Diagnosis and prototype 0.055 h. Chip 3 BRISC multicast at (6,0) waits inside noc_async_write_barrier at ring.hpp:77, missing 16 ACKs. (10,8) waits to post a multicast, missing 32 ACKs. Both have one unsent request on NoC 0. Their readers have all received 116/111 groups respectively and returned enough credits. This rules out a blocked selector on those paths. The two streams crossed wrapping routes. The opt-in placement keeps each multicast in a separate two-column strip. Source shares the first receiver column and injects toward increasing x,y on NoC0 or decreasing x,y on NoC1. No packet wraps an edge. For this grid each of five ordinary streams still has a single destination rectangle, same injection floor as before. Cost of avoiding the hang should be small. 364 simulated 11-column maps verified all 110 worker assignments and direction constraints, 241+7 CPU checks passed. Test repeated exact windows at both pilot thresholds and maximum. The 0.103 h CPU router investigation predicts 357→78 at row 64 with a score difference of 0.00006035 before rounding, diagnostic queued.

22:58 UTC. 1797634580 at 733f63981b T4096 aligned reorder pass, exact L5/27. Control / first half / second half / both 9309.45/9243.74/9209.03/9194.42 and 9330.31/9238.70/9233.57/9180.31 µs. Mean gain 133 µs projects to 29.7 ms at T32768. 1797634617 same commit and two layers passed. L5 lane bias 0/7/9/12/16 9315.12/9288.40/9298.74/9274.24/9306.80. L27 9329.87/9282.40/9312.12/9302.41/9295.10 µs. Bias 7 or 12 alone may save 8 ms at T32768, below the 54 ms predicted because shared expansion remains on the critical path. Board 36 and 44 s. Test the interaction with reordering across all 28 layers. Estimate 0.06 h host and 0.05 h board.

22:58 UTC. Reorder scheduling 0.010 h, 242+7 CPU tests passed. 1797634661 at 89551b4316 T8192 dense local replay identical, 7877.4 µs or .962 µs/token. Verify integrated prompt after DSA and other stage checks.

23:01 UTC. Conversation profile 1797634674 at 89551b4316, 125 s board. Short from 128, 32768 and agent from 33811 pass, KL mean/p95 and top-1 .001192/.004473/98.87%, .002398/.004854/98.76% and .002362/.009080/99.02%. Five restored turns (prefix 0, 1312, 2208, 7744 and 11776) all match cold, zero KL on 2017 positions. Check time 0.004 h. 1797634800 at f0b8d04a21 measured steady projection variants across L5 and L27, 104 s. At L5 best change for two phases with shared read-ahead was 12.44 µs of 9601. Negligible next to the 115–150 µs reorder, leave steady projection off. Resident probe implementation and checks 0.19 agent h of 0.35–0.50 estimated, eight configurations and 884736 packet transfers simulated. See tt/dsa/prefill/MULTICAST.md for cost model and controls.

23:02 UTC. Estimate 0.06 h for worker options and tests. Keep the control unchanged until rerunning exact output and HTTP tests. Limit the DRAM layout change to T4096 with local plans. Give the isolated ring its own mode to distinguish the routes in logs.

23:03 UTC. Worker options 0.010 h, 243+7 tests pass. 1797634904 at 3582da2a69, full shared W1 B1 C32768. Board 47 s. With 80 pages starting at 44/50/54/58/62k cycles, sampled 7.2193/7.1705/7.1545/7.0952/7.0439 ms vs control 6.9792. Gate only 7.2127, 64 pages at 56k 7.1200. At 62k, E goes from 100.13 to 90.14 µs, GDP from 73.13 to 83.72. First GDP output point rises from 51.15 to 61.23 µs. At 1350 cycles per µs the last tested start (45.93 µs) still competes with projection. Try 64–76k cycles for 80 pages and smaller transfers in that window. Maximum gain with that 10 µs reduction in E and no GDP cost 0.28 ms per step. Estimate 0.02 h engineering, 0.02 h board.

23:04 UTC. Delayed GDP start options 0.010 h. 1797634951 at 3582da2a69 T4096 GDP with sender markers, 60 s, exact on five windows per mode. Control/pull4/pull8/batch4/batch8/direct/direct4/direct8 µs 3923.5/3887.0/3903.3/3932.2/3944.9/3892.8/3933.8/3894.1. Rank 0 link 0 direct4 publication barrier cost per 128 rows fell 21.26 to 5.77 µs, but heartbeat and credit rose from 23.06 to 44.15 µs, more than absorbing the gain. Verify the three fastest without profiling. B1 M replay analysis in parallel estimated 0.30 h, gap 30.8 µs/layer at 1797634904. Target 5–10 µs with the same V precision.

23:04 UTC. 1797635011 at 5d0a4efc9f T128 fourth stream exact L5/27, 15 s. Two-phase control 2035.56/1237.08 µs. Adding a fourth stream at group 3, 24, 48 or 96 yielded 1856.31/1200.18, 1871.71/1207.80, 1885.60/1216.09, 1910.98/1233.88, respectively. The earliest cut saved 108.07 µs/layer on average. Project 3.03 ms over all layers before accounting for the lower active expert count on natural text. Estimate 0.05 h integration. Compare combined with depth 8, validating all 60 changed outputs, logits and state on every rank.

23:05 UTC. T128 pairing and service integration 0.017 h through 243+7 CPU tests. 1797635027 at 5d0a4efc9f (71 s). All channels and outputs exact on first and second layers tested. L5/L27 T4096 µs, VC1 control 9323/9337, late0 9196/9260, late2 9181/9244, late3 9181/9286, late02 9169/9266, late20 9187/9233, up2 9373/9327, down2 9227/9227. Uniform VC0/2/3 9342/9374, 9342/9346, 9332/9334. The targeted change to W2 alone gives most of the gain. Upper estimate 120 µs × 28 × 8 = 27 ms saved on 32768, may overlap the 30 ms attributed to activation placement. Test the two changes together, exact four-rank residuals, original control brackets. Estimated 0.05 h engineering and 0.03 h board.

23:06 UTC. Response channel comparisons took 0.014 h through 244+7 CPU checks. Same whole-model warmup, 28 measured layers in alternating orders and four independent rank comparisons on every schedule.

23:07 UTC. 1797635098 at 5d0a4efc9f standard, no mixed GDP, BF16 shared W1, all pass, long KL .002937/.006580, agent .002061/.007765. 1797635158 at e5b0db1fb9 million, mixed GDP and BF16 shared W1, failed agent p95 .0102109. Mean .0024941 and top1 99.02%. Against 1797631059 with the same arithmetic but shorter capacity, bit-identical 1408 rows on the short and long cases, including 512 decode steps beyond 32768. All 512 agent rows differ from the first returned logits on, four argmax differences. The 1043-row agent suffix above 32768 uses the long prefill selector, which orders winners chronologically there. First test full BF16 GDP inputs with identical long-context ordering, estimated +31 × 3840 × 3072 × 960/1024 = 342.8 MB at most before shadow savings, within the 514.8 MB free after capture. Rerun scored suffix gates. Estimate 0.12 h diagnosis, 0.02 h device.

23:08 UTC. First comparison and memory analysis 0.016 h. 1797635217 at 9540e8c21d, both T128 GDP projections produce exact outputs at all 32 layers on all ranks, 28409856 identical recurrent bytes. Median trace 54.353→53.489 ms saves 0.864 vs projected 1.286. Board 46 s.

At 1797634904 a B1 mixed GDP input projection completes 5.65 µs later than 1797626619. M kernels unchanged, but switched shared weights in MoE and projection channels in DSA. On Blackhole the dedicated fast reads for state can inherit channels across launches. Test all four fixed channels, head-based rotation, placement, separate W1 assignment, and a combined variant with register-based solve. Target 32 × 5 µs = 160 µs, estimate 0.09 h for implementation and 0.04 h for tests.

23:09 UTC. B1 GDP analysis and implementation 0.09 h, harness 0.017 h, host simulation passed 2808 configurations. All nine control layouts equal the original. Test inherited channels first since an explicitly set channel can persist into later programs.

23:09 UTC. Output projection sensitivity estimate 0.07 h. A full BF16 vocabulary adds 188.74 MB per rank (368.64 µs floor), a 40-tile BF16 stripe adds 29.49 MB (57.60 µs). The controller currently uses BFP8_B, real full projection increment about 370 µs in earlier paired sweeps. Fit the final hidden inputs to uniformly spaced FP32 output rows and estimate the effect of weight rounding at fixed hidden state. Measure reconstruction error on held-out output rows before relying on estimates. This is a CPU diagnostic, never a substitution for new device logits. No prompts or vocabulary IDs selected using validation results.

23:10 UTC. Head diagnostic 0.016 h engineering, 0.005 h CPU. 1797635158 agent, RMS on 8192 held-out columns is 8.03e-7 fp32, .00100 from fitted device inputs, relative .000296. Head rounding alone p95 .0001504. Estimated p95 after correction .010087 using fp32 inputs or .010188 using fitted inputs. Mixed head .010007. Do not pay the extra bandwidth for these estimates. Try restoring BF16 on GDP inputs ranked by the isolated residual relative errors. Score only the fixed 4096-row and 512-row fp32 layers, independent of predictions. Additional DRAM floor about 19 µs per restored layer. Protect up to the smallest set covering 50% or 80% of squared residual error. Estimate 0.07 h for sensitivity and 0.12 h for an optional setting if concentrated.

23:13 UTC. Sensitivity diagnostic 0.015 h engineering, 0.019 h CPU. L0 control error under 1.1e-7 in update, state and residual. On both fixed CPU traces the three highest squared residual errors are L34, L32 and L36. On the 4096-row trace, protecting these and L66 and L29 covers 51.90% of the squared relative errors. The first twelve cover 82.62%. The two incremental DRAM floors are 94.61 and 227.07 µs. Worker flag, layout verification and floor accounting 0.025 h through 245+7 CPU tests. The initial worker mock detected a third argument on the plain verification call. Preserved the original two-argument check on that path. Require all corpus gates and a new long check on any selected configuration.

1797635264 at 9540e8c21d, ring, BF16 KV, full shared W1 and mixed GDP. Prefill through 1048064 took 236.742 s, 269 s board wall. Aggregate accuracy passes. The first 128-position bucket has elevated KL, then KL declines. No cumulative increase in state error across the checkpoints. This run does not clear the separate agent-text defect on 1797635158.

### 1797635264-9540e8c21d

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| long_1048064 | all from 1048064 | 482 | 0.0019123 | 0.0067483 | 99.17% | pass |
| long_1048064 | 1048064–1048191 | 128 | 0.0038057 | 0.0131620 | 100.00% |  |
| long_1048064 | 1048192–1048319 | 98 | 0.0025568 | 0.0091930 | 100.00% |  |
| long_1048064 | 1048320–1048447 | 128 | 0.0008576 | 0.0039624 | 98.44% |  |
| long_1048064 | 1048448–1048575 | 128 | 0.0005801 | 0.0026706 | 98.44% |  |

### GDP teacher carry · 1797635264-9540e8c21d

Errors are relative L2 against FP32, after consuming the given number of tokens. Head numbers start at zero.

| Layer | Tokens | State | History | Worst head | Its error |
|---:|---:|---:|---:|---:|---:|
| 0 | 32768 | 0.003212 | 0.002164 | 1 | 0.005055 |
| 0 | 262144 | 0.002822 | 0.001988 | 10 | 0.004996 |
| 0 | 524288 | 0.002867 | 0.002032 | 14 | 0.004533 |
| 0 | 1048064 | 0.003070 | 0.001898 | 19 | 0.007292 |
| 0 | 1048576 | 0.002525 | 0.001911 | 2 | 0.004697 |
| 23 | 32768 | 0.014963 | 0.016687 | 23 | 0.046793 |
| 23 | 262144 | 0.013121 | 0.007355 | 22 | 0.023841 |
| 23 | 524288 | 0.018407 | 0.016241 | 12 | 0.039283 |
| 23 | 1048064 | 0.014182 | 0.007691 | 23 | 0.023171 |
| 23 | 1048576 | 0.016508 | 0.006331 | 19 | 0.021407 |

23:14 UTC. 1797635533 HTTP B1 32K measures ~6.97 ms, close to the 6.98 ms instrumented measurement. The measured payload of 72 × 8 × 4 bytes of markers is negligible (about 0.005 µs at DRAM peak) but reading the clock, registering the destination and switching state can bias a marker-heavy trace. Even 50 cycles per mark at 6 marks per layer is 16 µs. Compare complete marker-free and instrumented trials with identical routes, tokens, final scores and positions. Keep separate signed differences for the timings. Estimate 0.10 h through CPU checks and 0.03 h board.

23:15 UTC. Marker comparison harness and reprocessing took 0.015 h. Restored the 1797634904 control table independently, including all route unions. All 246+7 CPU checks pass.

23:15 UTC. 1797635533 at e863e66ac6, 171 s board, standard profile HTTP. B1 T128/4096/32768 TTFT 59.47/480.44/4131.58 ms, 151.64/147.77/143.48 tokens/s per user. B16 T128/4096/32768 mean TTFT .268/4.880/40.172 seconds and 50.08/21.84/16.09 tokens/s/user. At 1 prefill to 16 decode 1797631154 (earlier weights) the last two were 5.826/42.945 seconds and 27.72/29.20 tokens/s/user. The 2 to 16 cadence admits more prompts early, with longer gaps on decoding requests. No preemption and no sampled steps on the host. Estimated 0.05 h CPU review and 0.02 h board replay of the six short B1 expert unions. 0.011 h for the missing release action and first checks, 246+7 passed. Served decoder routes are in served_routes.pt. Reading a prompt union file from this job failed because it belongs to the separate offline replay.

T4096 MoE structural overlap and bottleneck investigation in parallel. 0.30–0.50 h estimated. A 9.3 ms expert layer vs ≥4.07 ms for routed weight reads, with much of layer setup preceding them, leaves a large remaining fraction of T4096 latency. Seek another 10–20% reduction within the same fused program while retaining the same checkpoint representation.

23:17 UTC. HTTP replay model 0.021 h. 1797635533 medians for decode-only intervals at 1/2/4/8/16 lanes were 6.75/10.55/12.22/15.50/19.89 ms. With 16 simultaneous requests for 32K+128 the model predicts 2:16 mean TTFT 39.93 s, user rate 16.09, mean completion 47.82 s, maximum stream gap 1.04 s. At 1:16 the same estimates are 41.54 s, 29.91, 45.79 s, .52 s. For mixed 128/512/2048 outputs it predicts 72.54 vs 71.99 s mean completion. At 4096+128 1:16 also improves estimated mean completion 10.80 to 10.07 s, but increases TTFT 4.90 to 5.66 s. Give 1:16 preference for the reduced stream stalls and compare on matching weights before selection.

1797635790 e8da74f536, 4 s failed validation. Router L5 position 64 mismatch confirmed. fp32 biased sigmoid scores for 357/78 .152647436/.152587086, shortcut CPU replay .152798161/.152744874, device .152777418/.152799532. Selection order matches the device scores. Error occurs before top ten selection. Separate high/low accumulators cost nominally .095–.285 µs per gate group with no extra DRAM. Estimate 0.13 h in parallel. 1797635794 same commit 30 s, 18 direct attention comparisons exact. T384 µs per token with 0/2/4 K/V slots at P0 1.343/1.312/1.345, 2027 1.862/1.896/2.045, 8192 2.307/2.327/2.381, 16384 2.857/2.924/2.905, 32384 4.090/4.008/4.073, 65536 14.976/15.035/14.943. Near P32384 the two-slot option saved ~31 µs per window, but full-prompt gains are bounded by the few such windows. Keep the original until testing over the whole length.

1797635704 690a495f6b passed the 8/8 expanded long captures. 85 s board. At P811008 six relays achieved 15.705 µs/token vs 16.393 on the dual ring and 16.953 on the single ring with handoff. The six relays already send data directly to peers, but ready counters still multicast. 16 × 4-byte notifications per block of 16 × 8192-byte pages add under 0.05% payload. Even with 40 cycles per extra signal the 260 groups take 0.23 µs/query. Remove crossing multicast notifications by giving each loader 16 one-worker packets. No new device code or allocation. Estimate 0.06 h integration and host checks, 0.04 h board.

23:19 UTC. 1797635824 at e8da74f536 disjoint loaders, all 35 comparisons passed, including repeated launches at the previous stall. P196608/196577/200704/261923/262144/811008/1044480 measured 9.530/9.594/9.641/11.195/11.263/18.140/20.875 µs per query. Improvement over ordinary ring at P811008/1044480 1.809/1.967 µs per query. 82 s board. Direct peer signaling implementation 0.019 h. Verified all 16 destinations under 420 physical translations and gaps, plus missing, overlapping and wrong-worker tests. All 247+7 CPU tests passed. Gate accumulator controls now have an exact 512-score comparison over every overlapping row and rank, in addition to the existing validation.

23:20 UTC. 1797635906 e8da74f536, 75 s, T8192 all 25 DSA updates, residuals and inputs identical and caches identical at five prefixes. P0/2027/24576/28672/32768 2.518/2.900/4.335/6.383/8.278 µs/token. Integrated latency test queued on the standard pool with an extra 128 MB of trace allocation for the per-part probes. 451244eab4d gate changes and checks 0.045 h vs 0.13 estimated. Verified 192 source-tile assignments for all four lead sizes, 36 gate kernel flag combinations, and the score comparison caught injected one-bit drift. Test two accumulators on batches 2/4/8/16 and four on the shared-depth sweep with B16 occupancy checks.

23:22 UTC. 1797635982 at 451244eab4, 106 s board, real T4096 activations, controls before/after 262.413/262.621 ms over 28 split expert layers. Exact four-chip bytes on all 168 variations. Reorder first half 260.381, second 259.866, both 258.662. Bias 7 alone 261.041. Both halves and bias 7/12 258.375/257.916. Best saves 4.602 ms (28 of 28 layer gains), projects to 36.8 ms at 32768. Estimated earlier 37.7 ms. Compare targeted channels plus reorder and bias. 1797636088 same commit 11 s, paired control/resident IQ/with exchange/with DRAM 691/702/712/754 cycles per page. Identical packets at all four ranks, relative error .000323. The final stream 4.54 µs/query excludes selection vs 8.60 including selection on the relay. Estimated 0.25–0.40 h for production feasibility and 0.7 h implementation if profitable. Joint analysis and scoring 0.014 h.

23:22 UTC. HTTP 1797635533 full B16 steps, 11088 route records from 396 steps. Mean 110.80 distinct. Simulated farthest eviction, 3 credits, cache depths 19/22/24/26/28 give 116.53/114.06/112.79/111.89/111.32 reads per layer. Replacing 19 down, 22 dedicated up and 24 gate slots with 22/26/28 saves 0.162 ms at peak over 28 layers. Isolated measured saving in 1797628744 3.24 µs/layer ≈0.091 ms. Test both unpacks under both placement masks with all active users. Estimate 0.05 h and 0.023 h board.

23:24 UTC. B1 late reads 1797636099 at 451244eab4. Control 6.9575/6.9748 ms forward/sampled. A 72k-cycle lead threshold for 64 pages gives 6.7510/6.7702 ms (69.178/68.982%) saving .205 ms. At 76k cycles 6.7887/6.8139, dropping to 48 pages at 72k gives 6.8360/6.8565. Use a width-sharded 80-page allocation instead of the 80-page leader-only projection scratch at capacity 16. The leader still has 80 pages and never takes a prefetch slot. Same CQ and no added L1 height, estimated .05 h integration and .04 h to check teacher and batched decode. B16 1797636165 same revision 96 s ran before depth changes landed. 21.8087 ms control, 21.4702 down14 and 21.4728 both14. Fixed-input forward was 18.5399 vs 19.2406 and 18.4840. Prefer both14 so far. Integration of the depth comparison took .02 h. Rerun with level 6 available.

23:25 UTC. 1797636262 at 008eada72a, 35 s. Unprofiled GDP TP plan control 3902.499, pull4 3890.684, direct 3890.207, direct8 3896.483 µs for 4096. Best projected saving at 32 layers 0.393 ms, below 0.1% of prefill. Keep control. Early read integration .021 h with 249+7 CPU tests passed.

23:26 UTC. 1797636297 at 008eada72a (52 s), T128 paired 28 E + 32 M joint fourth lane and depth 8. Exact residuals at four ranks, 28,409,856 recurrent bytes, identical logits. Trace regressed 54.396 to 55.230 ms. Drop fourth lane for release. Retain the isolated depth 8 candidate from 1797635217. Test it with the new prefetch buffer, both14, bias12 and rolling projection before promotion. Estimated .04 h board. A team status listing was aborted before dispatch, no retry. The ongoing expert investigation reported directly.

23:26 UTC. Expert analysis .18 h, model based on every 128-row panel deadline from 28 T4096 layers. Chip traffic 2.91 GB, 5.68 ms DRAM floor. 12.7 µs per group includes 6.7–6.9 in latent reordering. A 192-byte contiguous fetch plus hardware tilization instead of 192 short requests is estimated at 1.5–2 + 1–2 µs for reordering. Move shared W2 to the 16 retired W1 tilers to advance first TP 4.97 to 3.85–3.95 ms. Reorder each compact lane independently with a 96-record window protecting the last 64. Reuse only exact resident weight matches. Simulated hits 1.32 to 359.57, saves .492 GB/chip (.96 ms). Combined predicted 8.23–8.44 vs 9.21 ms measured, .17–.22 s reduction at T32768. Estimate .32 h kernels + .14 h lane reuse + .15 h CPU checks and .08 h validation. Opt-in, require unchanged outputs.

23:28 UTC. 1797636349 at 008eada72a, 118 s board, four-chip outputs matched across all 28 layers. Control brackets 262.466/262.356 ms. Late2/20 alone 259.100/258.613. With reorder 255.751/255.799 and 255.815 with late02. With reorder, 7/12 bias and late20 262.669/258.444. Choose all_late2, 6.659 ms saved or ~53 ms at T32768. Keep the existing queued accuracy run on bias12 as a comparison.

23:28 UTC. 1797635794 direct selector P32384 median score stream ~397 µs, IDs ~215 µs, K/V ~357 µs in each 384-token window. Existing owner reads four score and histogram rows. Split stable scattering on the same four shard boundaries and send two ranges to TRISC while matrix work has stopped. At 6–9 scalar cycles/score a 16K range costs 73–109 µs. Four-way scatter could recover 36–55 µs per full window or 11–17 ms at 32768 after excluding small windows. Preserve increasing order by using independent prefix counts of winners and cutoff ties for each shard. No traffic increase off core. Estimate .13 h code and host checks, .037 h board. Larger payoff if usable on the longer compact path.

23:30 UTC. 1797636467 at 11620e8abb (56 s) with rolling GDP. 11 of 11 logits and suffix route tensors exact against 1797631472, 55.078 ms/.473094/4.105286 s at 128/4096/32768, improving 1.808/7.01/50.76 ms in separate jobs. 1797636524 same revision 50 s BF16 GDP without shadowing at million capacity passes all four 482/354/482/512 comparisons. p95 .005437/.004095/.006580/.007231, top1 98.76/98.87/98.55/99.02%. The agent failure is sensitive to BFP8 GDP. Prefer mixed if the protected subset passes. Runs and gate analysis .035 h combined.

23:30 UTC. Direct-selector prototype 0.036 h to first host validation. Sanitized C++ scatter vs independent stable reference on 71,173,345 positions, 4096 cases including 1128 filling the quota exactly, all match including 256 refinement counts. Test full and partial groups across both dispatch boundaries. BRISC and NCRISC retain the outside ranges. UNPACK and PACK return mailbox acknowledgements for the two interior ranges before BRISC reads their histograms.

23:31 UTC. 1797636574 at 11620e8abb, 84 s. Identical forward and feedback probes across all 16 schedules. B1 C32768 control 6.9510/6.9760 ms vs near-row placement 6.7189/6.7322, alternate state VC 5 alone 6.7402/6.7694, combined 6.6721/6.6956 (69.996/69.750%). W1 maps 10/11 slower at 7.0852/7.2343 ms sampled. Row + state + W1 map 11 took 6.7217 ms sampled, register readout 6.7065. The mean GDP program now finishes after 65.42 µs instead of ~73.1. Test a 72000−7.68×1350 ≈62000 cycle delay with ~4 µs either side, 48/64/80 pages. Separate prefetch gain .205 ms projects to 6.49 ms if additive. Estimate 0.03 h work and 0.03 h board.

23:32 UTC. GDP placement + early-read comparison 0.015 h host with 249+7 tests. 1797636658 at 11620e8abb (53 s board + .002 h CPU) kept BF16 on 5 ranked GDP layers beyond layer 0. It meets all short, long and agent bounds, avoids 492 µs of DRAM floor per step vs retaining all 31 and has a .00227 p95 margin on agent data. Choose --protect-gdp half for the million profile and check it on the full carry. Standard and conversation already meet the bounds without this additional bandwidth.

The resident attention study over 1024 captured rows measured projected worker stalls with 754-cycle score service and three independent slots. Worst shared portion ~5.37–5.89 µs/query plus checkpoints vs 8.597 for relay in 1797635704. Reassigning two dense rows from the last shard to the second reduces to 4.95–5.20 but needs candidate exchange at checkpoints. Relay + handoff expected ~6.6 (2 µs terminal ranking moved to reducers) so measure that control before a new .9 h resident pipeline. Peer readiness unicast when measuring to ensure suitability for the full length. Estimate .024 h board.

23:32 UTC. 1797636711 at 9d1351295c, marker-free control vs instrumented 6.9516/6.9520 ms forward and 6.9747/6.9781 sampled at 32768. At 4096 measured 6.7641/6.7661 and 6.7836/6.7850. Exact logits and token comparisons. Adopt the paired measurement for release and compute rates from the unmarked trace. Estimate .055 h release work and .08 h device for short/long teacher and dual timing checks.

23:34 UTC. Release changes .032 h, 250+7 CPU tests passed. Current candidate uses all_late2, 8-deep short projection, rolling GDP, single-row placement with state mode 5, interleaving 1:16 on standard and five additional BF16 layers on million. 1797636766 at 9d1351295c, 33 s, reproduced all six prompt route unions and logits for e863e66ac6. At 128 took 25.851 ms TTFT floor with unions 6688/6464/6494 vs 59.47 measured. 2048 floor 44.088 vs 259.364 ms. See local reconstruction .work/http1797635533.md.

1797636799 at 9d1351295c four accumulators (9 s) failed L5 position 64, 15/16 exact. Device biased scores 357/78 .152776942/.152798474 vs captured-shortcut replay .152798161/.152744874. 1797636808 same revision two accumulators (10 s) passed B2 then failed at B4, 3/4. Device .152777210/.152799055. Both dropped. Investigate a separate gate matmul probe to isolate FP32 accumulation from exponent evaluation before another arithmetic change. Estimate .14 h plus .025 h board.

23:36 UTC. 1797636818 at 9d1351295c in 145 s. Forward/sampled B16 C32768 ms, control 18.5500/21.8084. Down unpack with placement 14 19.2414/21.4544, deeper 19.2278/21.4126. Both unpack with placement 14 18.4797/21.4780, deeper 18.4365/21.4258. Select deeper both14 to avoid paying .7913 ms extra for more concentrated expert sets while within .0132 ms of the best dispersed step. Its .0522 ms gain over shallower both14 corresponds to 32% of the projected .162 ms upper bound. Verified full scored outputs by paired replay. Deeper both14 51.867/61.713%.

23:37 UTC. 1797636963 at 48d79c0577, 55 s board, .004 h CPU. With early reads, both14 and bias12 all 1920 teacher rows match 1797633960 exactly at all vocab entries. Agent p95 .008884, top1 99.02%. 1797637019 same revision, 19 s, eight windows match full selection on every head and ordered ID. Median worker ID µs P8192/16384/32384 improved from 107/155/215 to 95/129/172, near predicted 36–55 µs at full window. Window wall 886/1097/1571 vs 862/1073/1600 µs. Verify wall time on a full trial including projections before deciding. Capture of FP32 gate inputs to sigmoid in the diagnostic striped program .047 h to implementation including diagnosis. No new memory for served runs.

The six-page peer read takes 1.714 µs/query for issue and .785 waiting. Two tagged groups could hide .2–.6 µs/query, saving 1–3 s at T1M by issuing ten pages earlier. Estimate .18–.25 h + .04 h board. Host checks passed for 640 descriptors and 3066 loader schedules. Add the peer flag to direct replay and clear it in window controls. Trial once peer + handoff control completes.

23:39 UTC. 1797637038 at 48d79c0577. Joint comparison in 71 s. Row + state sampled 6.6953 ms, 62k/64 pages 6.5002, 62k/80 6.4661 and 64k/80 6.4643 ms. Best forward 6.4442 ms at the selected 64k/80 schedule (72.472% forward, 72.246% sampled). Benefit .231 ms vs .205 projected, .518 ms vs control. All paired records identical, verify on standard, conversation and million profiles with the actual serving allocation. Integration of paired complete-window comparison .024 h, separate caches and original independent reference. Estimate .025 h board.

Prompt pipeline host work .21 h since the analysis, .39 h total. Opt-in variants, layouts and proof in tt/moe/prompt/pipeline.md. Shared and tiler worker maximum 759936 B. Sanitized 3861 synthetic and 1008 real schedules, all 32 progress boundaries. CPU graph tested 1880829 events and all lane lengths to 646. Check two real layers with all_late2, individual changes, the combination and packing. Two-group relay design .20 h and host implementation .08 h, all 7248 CPU transfer schedules, 640 descriptors and 696 liveness simulations passed. See tt/dsa/prefill/MULTICAST.md.

23:41 UTC. 1797637109 at 7c7aadd93d (90 s) eight expanded long captures all exact. P811008 average 14.151 vs 15.705 µs/query, scoring through index 10.126 vs 11.794, shared interval 6.736 vs 8.597. Concurrent selection 2.744 vs 4.756. This is close to the 6.6 prediction. 1797637199 at f16bff50c4 (87 s), seven prefixes and 35 valid-count checks passed with unicast notifications and no tail handoff. P196608/200704/811008/1044480 9.582/9.588/15.782/17.710. This reaches both longest suffixes safely on the earlier stall case. Try unicast + handoff with and without tagged prefetch.

Batched weight lookahead, estimate .24 h code + checks and .06 h device. B16 C32768 1797636818 spends 107.29 µs in GDP per layer vs ~49 µs DRAM floor, W1 ready by 64.72. 503.30 µs expert vs ~360 at these routes. The shortcut can use the previous input, but the GDP projection, 16 boundary and 48 recurrence workers leave only 14 spare cores, short of 40 projections. Prefetch immutable weight prefixes in the last ~25 µs via up to 28 data movers. 40 × 80 × 2048 B at 512 GB/s floor 12.8 µs per pair, up to 320 KiB per mover at 43.2 GB/s 7.59 µs ingress and 7.59 egress, static scratch up to 640 KiB. Try 48–80 tiles with varying start delays. Keep math order. Aim to recover 5–10 µs per affected pair, as at B1. Separate CPU study of B16 GDP reader placement and residual overlap, 0.25–0.45 h estimate.

23:42 UTC. 1797637287 at f16bff50c4 failed T8192 warmup in gdp/connection.py:376. Program 160 CB region ends 944064, 5760 B beyond the start of live allocations 938304. Wrapper classified the TT_THROW as unclean and initiated reset at 23:42:07. Try kernel configuration ring 117 instead of 149 KiB to restore 32 KiB of capacity. Previous bound still applies, check that any expert grouping gain pays for the smaller ring. No changes to runtime checks. Estimate .006 h for the setup change and .04 h device. B16 final residual overlap study in parallel. B1 measured savings of 2.902 µs per ordinary residual and 3.381 µs per expert would save .222 ms at B16. Additional CB18 36 KiB on each boundary worker.

23:44 UTC. Automatic reset and cooldown took 103 s. 1797637430 at f16bff50c4 in 9 s reproduced all 15 correct assignments and the same failure. Diagnostic logit capture of B16 L5, mean/max absolute difference before sigmoid .000176415/.000942945. CPU sigmoid of captured logits vs device 1.50e−9/5.96e−8, so the error is in projection. Relative RMS projection error .00006698, correlation −.0312 with the low term, .494 with the total. The low term is present. Next isolate FPU rounding from weight and input delivery. Gate investigation and capture .047 h plus .005 h analysis.

Batched lead prototype 0.053 h. CPU checks on 55 simulated placements with 10–64 available workers and 2–16 decode slots, including cardinality, disjointness and page splits. B16 residual retention .017 h implementation after .047 h analysis, 512 CPU descriptor comparisons including 64 enabled cases. 252+7 host tests passed. First paired integration includes static CB checks and compares every sampled output and route.

23:47 UTC. 1797637439 f16bff50c4 (77 s) P811008 tagged prefetch 14.207 µs/query vs 14.151 handoff alone, 8.339 vs 8.187 in scan. Drop prefetch. Extend handoff validation to 35 cases from 32768 through 1044480. Host configuration and tests .03 h estimate. 1797637516 f16bff50c4 (65 s) T4096 L5/27 all 14 pipeline snapshots exact. Control 9076/9048 µs, split+tilize 8777/8808, plus lane reuse 8854/8704, plus packing 8840/8814. Potential saving 7–9 ms at 4096. Compare all 28 layers with alternating order and exact rank checks before selecting. Estimate .04 h implementation + .04 h device.

1797637581 f16bff50c4 (54 s) paired four-mover DSA 50 exact synthetic checks. At prefixes 0/4096/8192/12288/16384/20480/24576/28672 saves 52/179/208/285/240/277/298/364 µs per DSA vs two movers. Sum times the attention depth gives the 32K upper bound on TTFT improvement. No gain at 32768 where the native schedule switches. Qualify in the standard layout, estimate .03 h.

23:48 UTC. Standard 1797637636 (58 s, 689b167f32) passed all 1920 rows. Agent p95 .008884. Enable four scatter on standard and session 384-row windows only, expected 15.2 ms saving across 8 attention layers at 32768. Configuration plus unit tests .012 h, pipeline and handoff .021 h. Independent CPU HiFi4 projection model reproduced all 8192 captured FP32 values exactly. The discrepancy vs fp32 is alignment within groups of eight products. Correction analysis estimate .14 h.

23:51 UTC. 1797637694 2fb31f2174 passed 8192-row trace captures at 117 KiB configuration ring in 57 s. Median T128/4096/8192/32768 .05577/.47527/.94494/4.00258 s vs .05689/.48010/–/4.15605 s at 4096 before rolling GDP, expert and DSA changes. Test accuracy, workspace and first-token latency before changing the serving chunk. 8192 interleaves at twice the granularity and may worsen per-user time despite better bulk throughput.

The ISA gate model attributes 99.98% correlation to group-of-eight product alignment. Two high passes for even and odd plus low reduce RMS from .000222 to .000145, but add a 96-tile HiFi4 product and a masked stream. Try using three explicit fractional bits in the primary operand with the rounded BF16 remainder computed from FP32. Predicted .000160 RMS and corrected L5 margin +32e−6. Preserve ordinary BF16 for latent channels. One SFPU pass of ~96 vectors on the normalization worker can emit both streams and eliminate the FP32 spill and second read. Extra row write 6144 B at 43 GB/s ~0.14 µs. No extra weight traffic. Estimate .12 h development and .06 h measurements. Keep all route and fp32 checks. Re-evaluate end-to-end accuracy before accepting a change.

Mixed W1 trial design and CPU work .19 h total including retention, estimates .06 and .20 h, .05 h direct device. B16 low stream credits 6 to 12 predicted W1 64.42 to 59.88 µs, 58.15 if effective read bandwidth improves with row placement. See tt/batch/mixed.md for 19,872 pair checks and 504 descriptors.

23:53 UTC. 1797637751 2fb31f2174, 177 s. All batched lead replays passed exact validation, B16 C32768 feedback 21.414 ms (61.748%) control, 84k cycles 48/80 pages 21.511/21.587, 94k 21.502/21.521, 104k 21.593/21.688. Drop for B16. Hold on B2–8 until investigating the stage costs. Gate SFPU implementation .039 h, same high+low input size and weight streams at every gate reader. B16 also checks rank and overlapping row identity of raw scores and consistency of the three streams.

23:54 UTC. 1797637928 dacf32e130 108 s. B16 C32768 measured feedback 21.4232 / 21.2829 / 21.2942 / 21.1478 ms, exact, for neither / regular / expert / both residual retentions. Save .2754 ms (predicted .222), utilization 62.524%. Select both for standard and conversation with 16 physical users. Expected .025 h wiring and CPU tests. Batched lead breakdown control 107.24 µs GDP and 503.18 µs expert. 94k/80 increases GDP to 115.41 and reduces expert to 497.82. 94k/48 increases GDP to 111.05 and reduces expert to 501.62. The read and forward overhead exceeds the savings on both. Gate model and validation in reference/isa_gate.md, .26 h estimate and .112 h actual.

23:55 UTC. 1797638037 9c8123a0da 84 s. All 35 reference windows and seven cache checks exact with handoff and peer notifications. T4096 at P32768/81920/196608/200704/262144/811008/1044480 took 6.494/7.556/9.559/9.570/10.652/15.793/17.756 µs/query. Similar times to plain peers on synthetic inputs, but faster on real replay. Validate the combined path on real prompts. The 1M layout can gain ~0.8 s per .1 µs/query improvement across the eight attention layers. Unit tests for residual retention and gate controls passed, 256+7. Wiring .017 h actual. Next structural investigations target a 3–5 µs/query reduction in million-scale index time (~25 s), a 1 ms improvement per T4096 expert layer (~7 s), and the B1 decode DSA gap (~0.16 ms), with parallel host analysis.

23:56 UTC. 1797638121 d63449f6be (55 s) T4096 pipeline A/B, static CB audit stopped execution at program 480 on worker (2,5), end 954304 vs live allocation at 949056, overlap 5248 bytes. TT_THROW, job wrapper reset at 23:56:16. Compare at 117 KiB ring with 32 KiB more L1, including early weights and retention. Check capacity again with prompt packing. Estimate .01 h setup + .04 h device. Capture only the schedule being served after selecting a candidate.

23:58 UTC. Early route design, .22 h engineering, .07 h device estimate. Handoff overlaps 40 immutable streams but after GDP the shortcut still needs readout, projection, selection and notification. At B1 C32768 in 1797637038 row64_80 GDP 66.58 µs, expert 89.35, pair 155.93. Of 110 workers, 32 projection + 6 recurrence + 1 boundary leave 71 spare. The normalized shortcut, 16 gate and 24 latent columns all depend only on the same input as GDP. Compute them and the full decision on 41 spare workers. Costs 7.864 MB/chip (15.36 µs ideal) vs 6.554 MB (12.80) already prefetched. GDP + new work has a combined DRAM floor ~57.7 µs, remaining expert traffic ~61 µs. Optimize the overlap by issuing the 16 gates earlier than the 24 latent reads to hide ranking. Goal 6–10 µs per adjacent pair or ~.15–.22 ms at B1. Use the same layer weights, order, precision and ownership. Keep same CQ and completion boundary. Compare generated IDs, actual routes and logits via paired generator.

23:58 UTC. Reset and cooldown after 1797638121 took 103 s. Use the spare expert scheme with 12288 fewer static bytes in the queued pipeline trials. The FP32 normalization result and BF16 shared down projection are disjoint in lifetime. T4096 maximum on those workers drops from 759936 to 747648 bytes. Existing route and residual checks unchanged. Planned .04 h, host audit replayed both layouts.

00:00 UTC, 19 December. Early routing prototype .038 h, descriptor assertions plus CPU tests for disjoint placements on 110 shifted maps. The selection uses the same two halves and fixed-point arithmetic. Program completion protects all 40 results and the decision. The consumer drops the gate workers and old activation reads, launches expert weight reads immediately, retains the existing W1 / W2 pair synchronization. The extra gate shortcut pages now share the same scratch across physical batches.

00:01 UTC, 19 December. 1797638279 45c5e7dc69 (177 s) through HTTP below. Includes both retained batch residuals and four-way scatter, 1 prefill per 16 decodes. Comparison vs 1797635533 B1 T128 151.64→161.26, T32768 143.48→153.55 t/s/user and TTFT 4.132→4.035 s. B16 T32768 improves 16.09→30.69 t/s/user with TTFT 40.17→40.78 s. Aggregate 27.70→27.35. B16 T4096 21.84→28.92 with TTFT 4.88→5.57. Evaluate cadence again after kernel selection.
### HTTP job 1797638279-45c5e7dc69

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 57.915 | 25.978 | 44.85% | 6.2010 | 4.5084 | 72.70% | 161.264 | 161.264 | 151.385 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 257.994 | 44.088 | 17.09% | 6.3220 | 4.5473 | 71.93% | 158.179 | 158.179 | 120.644 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 467.266 | 84.171 | 18.01% | 6.3316 | 4.5555 | 71.95% | 157.938 | 157.938 | 100.672 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 951.985 | 164.506 | 17.28% | 6.3580 | 4.5719 | 71.91% | 157.281 | 157.281 | 72.746 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 4034.680 | 651.260 | 16.14% | 6.5125 | 4.6702 | 71.71% | 153.552 | 153.552 | 26.328 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 266.481 | 20.384 | 7.65% | 19.9344 | 12.3401 | 61.90% | 50.164 | 802.395 | 731.674 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 5573.476 | 676.242 | 12.13% | 34.5743 | 7.9113 | 22.88% | 28.923 | 167.679 | 162.618 | 0/367 | 0/16 |
| 16 | 32768 | 128 | 1 | 40782.911 | 5494.842 | 13.47% | 32.5824 | 4.6705 | 14.33% | 30.691 | 27.348 | 26.132 | 0/2032 | 0/16 |

T128 expert unions across layers were 6688, 6464, 6494.
The 128/128 point meets **COMPLETE**, with 85.74% of the BF16 decode ceiling (188.095 tokens/s) and 0.681× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11415, 11465, 11536.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797638279-45c5e7dc69.
Preemptions 0, recomputed prompt tokens 0.

1797638456 at 242d74b5e9 in 13 s, L70 isolated B16 protected GDP, TT_FATAL at named_kernel_args.cpp:238 while switching from control to near placement. Cached 8 runtime args vs 11. The BF16 reader has three additional peer coordinates when output pacing is enabled. Moving it to another worker without changing the program key aliases differing per-core runtime layouts. Add an explicit per-placement define, then verify all cases on the same input. Estimate .03 h, diagnosis + implementation .011 h. Job wrapper reset at 00:01:09.

00:04 UTC, 19 December. 1797638572 ea545749ba after 103 s automatic reset, 11 s device. Gate with 3 leading bits recovers 16/16 L5 exact sets, predicted logit RMS .000160 vs measured .000159 and control .000222. Emulator again exact on 8192/8192. Position 64 margin +.0000340. Isolated final residual rel .000107 vs .000801. The latent input is bit-identical. But biased scores over 8192 vs the original reference have RMS .0000596 vs .0000562. Across 16 rows, fitting a gain from the fp32 shortcut to the captured corrected input differs from chopping the reference reciprocal to 10 fraction bits by only .000000332 on average, explaining the ~.0004 gain error. At position 64 reference 40.8108 becomes 40.78125. Transfer the packed FP32 statistic via UNPACK to MATH as a scalar, use a full precision scalar multiply, and check fractions 3 and 7. Similar math count, replaces the scalar tile broadcast, one extra L1 word and mailbox transfer per row. Estimate .07 h, .04 h device.

B1 DSA trials in tt/dsa/scan.md. Sharing copies of the table has a 4.16 µs budget at bank 0, avoiding read contention another 4–10 µs, stripe unpack 1–3 µs. .23–.38 h estimate + .08 h device, .13 h CPU work including 7360 reader checks and 9696 tile pairs.

00:05 UTC. 1797638583 ea545749ba all 28 layers, all ranks exact through 168 variations. Alternating order and 5 repeats. Controls first/last 262.168/262.470 ms. Previous all_late2 255.636, split+tilize 248.611, reuse64 246.052, reuse96 245.481, split+tilize+pack 248.771, reuse96+pack 247.820. Select reuse96 and the tested 117 KiB configuration ring, 10.155 ms improvement on real T4096 layer inputs vs predicted 7–9. Verify at full workload with packing and the session profile. 102 s device. Scale correction via UNPACK to MATH after CB9 arrival .018 h host. Use at all nonzero --gate-fraction settings. Test 3-bit and 7-bit after this change.

Earlier shared W1 probe. Expected .35–.85 ms per expert layer by consuming first 1024–2048 rows as panels arrive. Keeping normalized panels in helper L1 saves 142.6 MB/chip or .279 ms ideal. Estimate .25 h + .05 device. CPU work .17 h with 82026 modeled events across six variants, maximum 747648 bytes.

B16 DSA unpack trial .04 h estimate, .024 h implementation. Normalized W1 math 20.62 µs vs 6.83 floor and W2 9.25 vs 3.03 on 1797629462. Estimate 8–14 µs gain per attention block. Host check matched 19968 tile pairs.

00:07 UTC, 19 December. 1797638686 ea545749ba, 89 s, all 9 precomputed routes passed exact paired checks but lost. Control 6.4637 ms (72.253%), best 30k/56k launch 6.8732 ms. GDP 66.57→79.99 µs, expert 89.33→88.59. Releasing the whole expert weight request at once did not help enough to offset earlier contention and extra program work. Keep the gate and latent projection in the expert program. Retained scan pair microprobe 1797638775 f30406d57b, 9 s, exact across all ranks. 695.53→650.17 cycles/page, saving .273 µs/query in the compute-only bound at P811008, less than estimated, hold until exposed over selection.

1797638784 4d3c08654b, 52 s, L70/36/7 B16, no cache collisions across 14 schedule changes. Control 113.677 µs. Default placement depths 8/10/12 113.451/115.511/117.467. Nearest BF16 113.938. Row placement depths 6/8/10/12 110.053/109.427/108.740/107.950. Stripe unpack 113.522 default, 115.621 depth10, 109.500/108.918/107.904 on row 8/10/12. Improvement 5.77 µs × 31 = .179 ms potential at B16. Compare the two deepest on real traces.

For non-gate RMS normalization the same ten-bit truncation affects the scalar bcast once per layer, up to ~.1% before BF16 rounding. Try the FP32 scalar path for all exact wide reads with the same mean and epsilon. Replaces one scalar broadcast and three binary tiles with a single word mailbox transfer and three scalar multiplies. If this saves even 100 cycles per decode boundary, ~5 µs total, or reduces end-to-end drift, compare on the server. Estimate .085 h implementation + .1 h device. Probe decode, prompt and combined, including the independent shortcut change.

00:09 UTC, 19 December. 1797638836 4d3c08654b, 77 s. Calibrated 3-bit shortcut with the new scalar and no other normalization changes passes short (.001533/.004435, 98.96%) but fails 32K KL mean .0040044 and agent p95 .0101345. Do not select. Check full normalization, 7 bits and previous arithmetic. 1797638914 same commit (12 s) B2 passes both full and traced, then static audit stopped B4 before submission. Diagnostic CB28 covers a broad range and aliases 64 B of CB6 on (0,0) at offset 446208. Use per-role ranges as at B1. No change to the checker or shipping program. Estimate .015 h, actual .006 h plus replay.

### 00:11 UTC • Gate residual and long attention

The full-scale three-bit split recovers L5 P64 twice (1797638949).
A seven-bit high part still selects 78 over 357 by 0.00000583
(1797638958, 15/16). Reject it. The three-bit route alone on the
149 KiB profile misses 32K mean KL (0.0040044) and agent p95 (0.0101345,
1797638836). Test normalization at all stages, decode alone, and with
additional recurrent protection on the compact profile (estimate 0.20 h).
In parallel, the mask packing simulation found 27,064/155,470 pairs
eligible for compaction. Even a 17% reduction in that traffic can only
help the part of the 14.151 s replay limited by those loads. Budget
0.15 h to measure it and check selection.

00:12 UTC. Scan tests 1797638926 and 1797639051, 56 single-user
and 12 batched points passed. At 32K, B1 VC11 control 122.528 µs,
share 121.839, share with delayed W2 120.171, with stripes too
120.062. B16 best saves 0.30 µs at 32K and loses at 4K, drop.
Paired B1 eight-layer expected saving about 19 µs at 32K, estimate
0.05 h. MoE job 1797638964 ran 107 s. L5 norm24 saves 0.36 ms
over compact, which gives a 10 ms projection across 28 layers.
Prefix reads lose at least their 0.60 ms saving in planner time.
Use norm24 with affinity as in tt/moe/prompt/pipeline.md.

00:14 UTC. 1797639082 b5d2841220 took 113 s (0.0314 h) for the four
B16 paired runs. Forward and sampled decode logits (4,194,304 values
apiece), selections (107,520) and tokens identical. Sampled control
21.8472 ms, row10 21.7753, row12 21.7478, row12_stripe 21.7480.
Recurrent layer 125.36→122.56 µs, versus isolated 5.8 µs potential.
Use row12 on the 16-user service for the HTTP comparison. Paired
expert trace next, predicted ~10 ms T4096 from the norm change with
0–12 ms additional from affinity. Estimate 0.08 h, CPU + replay.

1797639195 b5c31baa58 14 s. Diagnostic timer fix works for all four
batched widths at L5 and L27, exact expert sets on full and traced
paths. I supplied 67 as the last checkpoint index instead of 66.
The type assertion rejected that index before running a layer.
Recheck the whole matrix using checkpoint 66 (execution index 67).

00:15 UTC. 1797639210 b5c31baa58 74 s, --gate-fraction 3 --rms-scale
both at standard capacity. Recomputed all four saved teacher tests using
report_accuracy.py. Cold mean .0017361 p95 .0050411 top-1 98.55%, after
128 .0010805/.0041242/98.02%, 32K .0018706/.0060213/98.13%, agent
.0023181/.0069832/99.22%. Compared with the isolated gate change, the
32K mean fell 53%, agent p95 fell 31%. All four pass. Check this setup
at million and conversation capacities and through HTTP.

Relay pilot (0.18–0.32 h engineering estimate, plus 0.03 h for paired
tests). Sharing 240 common pages across 16 receivers would eliminate
176.95 MB/chip per 512 queries, 0.675 µs/query of peak DRAM time.
Measured direct phase 1.439 µs/query. Estimate 0.3–0.55 µs/query
saved from 256K on. Compare the 811K prefix, independent of mask pairs.

00:18 UTC. 1797639284 and 1797639340 at 37a857c9b1 pass after
independent recomputation. With both scalar paths and BF16 on five more
GDP layers, cold .0015371/.0048560/98.76%, after 128 .0009605/.0043442/
98.02%, 32K .0018646/.0054014/98.13%, agent .0021940/.0078231/99.02%.
Decode alone .0017361/.0050411/98.55%, .0022836/.0045851/99.15%,
.0021038/.0059595/98.76%, .0025402/.0089859/98.63%. 1797639403 at
7ce0884eb3 default matched earlier 1797637636 metrics. Total 262 s
device (0.073 h) for all four. Use both scale changes with the unchanged
GDP selection pending latency, cross-profile and isolated checks.

GPQA planning at 16 users (0.02 h estimated, 0.019 h). Resampling
1797592235 ten-task pairs 512 times with serving.project_eval,
GPQA198 median 1.08 h, p90 1.18 h, peak page occupancy p90 333178
tokens. Zero simulations over 589312. SWE100 from the two tasks
of 1797597639 with T1024 suffix times 1797603646 and other sizes
1797617933. Replaying 32 consumed-first snapshots, 983040 tokens,
chunk 4096, estimated 1.383 h (3718 s decode +1245 s prefill), peak
748192 tokens. At 1.25× and 1.5× prompt scale, 1.48 and 1.84 h
with 0 and 74 overcommitted turns. At 14 users those three times are
1.48, 1.55 and 1.61 h. Keep 16 pending actual workloads. This planning
model uses older service timings, omits verification and does not
simulate preemption stalls. Allow at least 4 h each and verification.

Isolated accuracy sweep (0.12 h estimate). Verify the service's actual
bindings by restoring FP32 input before each separate residual boundary,
including both source streams for routed experts. Compare all ranks to
each other and outputs to each layer's FP32 golden at position zero and
across a real prompt. No kernels, clocks or precision variants added.

00:19 UTC. CPU implementation 0.022 h + 0.013 h binding review.
The new layer check uses each live physical decode binding and prompt
programs at 128 and 4096, original dense thresholds and rank agreement.
Device time budget 0.07 h. T128 expert queue bounds from L5 and L27
1797635011, ~80 groups/lane at 12.4–13.0 µs vs 8.06 peak, expect
160–220 µs/layer from earlier high-plane transfer and plan overlap.
Agent estimated 0.17 h CPU, actual 0.11 h, 0.04 h device estimate.
1797639473 7ce0884eb3 mask pairs 94 s. Across expanded replay
13.777 vs 14.151 µs/query, index 9.788 vs 10.126, consumption
2.744→1.897 traded for score wait 0.895→1.743. Check complete
windows. Combine with adjacent projections on long shards if validated,
expected 0.3–0.65 µs/query based on seven fewer launches at T4096
and hiding the two projection times. Estimate 0.05 h.

00:22 UTC. 1797639567 7ce0884eb3 71 s. All two-layer affinity
candidates give exact snapshots. L5/L27 in µs compact 8876/8745,
norm24 8499/8391, prefer4 8402/8306, prefer8 8409/8294.
1797639707 bdb0b28998 9 s, 24/24 exact expert sets (each whole
batch checked) at L5/27/66, B2/4/8/16, traced and full.

1797639638 bdb0b28998 69 s board. Eight DSA layers at 32768,
control 114.65 µs and trials 1,3,7 at 113.37,112.36,112.31.
Fused outputs exact. Sampled model 6.6377/6.6598/6.6648/6.6609 ms.
GDP regressed 71.29→72.60 µs on trial 7. Keep all three off. Control
already slower than 6.4643 at 149 KiB. Test 117,133,149 KiB for B1,
fixed routing split and RMS scaling. Recovering the 4.71 µs GDP delta
would save 0.151 ms/step. Check the L1 margin separately for batched
service. Estimate 0.025 h preparation + 0.05 h board.

00:23 UTC. Estimate 0.11 h code and 0.04 h device for B16 router
projection overlap. L66 1797639707, shortcut readiness 25.21 µs,
weights ready 35.08, input ready 46.16, last gate output 64.83, IDs
83.02. The gather transposes 384 32-byte pieces locally then exchanges
two 8-row groups before MATH consumes any of them. 196608 B per gate
worker is 4.55 µs at 43.2 GB/s. Offer the first group as soon as all
of its stripes arrive, target 6–9 µs hidden before the second group
(0.17–0.25 ms per step). Also try direct 32-byte reads to final local
slots. SRAM held through the unchanged sem 3 on both schedules. Compare
all ranks, real FP32 gates and traced outputs, then the whole step.

00:25 UTC. 1797639717 bdb0b28998, 145 s board, T4096 paired trace
on all ranks, 28 layers and 10 variants. Every residual bit identical.
First/last control 262.479/262.707 ms. all_late2 256.271, reuse96
245.661. norm24 234.971 (10.69 saved vs 10 expected), prefer2/4/8
233.271/233.015/233.266 (1.96 further saved vs 0–12 predicted).
Choose prefer4 for the next service comparison. CPU route input
change took 0.028 h. ASan/UBSan mock of the actual stripe_inputs
function checked all six gate/latent × direct/overlap/combined paths,
including offsets, every activation byte on 40 replicas per trial,
notification counts and CB credits. No time or message interleaving
in the mock. GDP additional diagnostic estimate 0.20–0.35 h, 0.15 h
agent implementation. 105.1 µs W1 per 128 rows vs 94.8 µs for scan,
target 95 µs. Measure the entry and exit stages per 64 rows.

00:26 UTC. Assembly of validation commands 0.02 h planned, 0.012 h
actual, CPU 259+7 passed. Standard and conversation now request
three-bit high and signed residual only for gate input (latent still
BF16), full normalization scalars on both prompt and decode, and all
profiles select the exact prefer4 schedule for physical 4096 rows.
Million remains on the existing arithmetic pending validation. Compare
16-user concurrent teachers, with moving indices, to job 1797639210
that used the same arithmetic before the two bit-preserving scheduling
changes. Keep the exact-logit check and run on the final commit too.

00:27 UTC. 1797639862 e622db89d7 (125 s), conversation, BF16
983040-token pool and 32 snapshots. After 128 .0012651/.0039381/
98.87%, after 32768 .0020268/.0041155/98.13%, agent .0022905/
.0081773/99.02%. Each restore matched its respective cold logits
exactly, including all 170+311+512+512+512 rows on five real SWE turns.
Free DRAM 731748352 B per chip at B16 capture. Trace margin 25452544 B.
Session planning and cross-check .036 h board + .004 h CPU.

Expose paired masks with optional relay pilot through the million
service for timing on long inputs. Estimate .045 h host, .12 h full
carry test. At 811008 the measured 0.374 µs saving per query projects
to an optimistic ~3.1 s across 8 attention layers at 1M.

00:28 UTC. 1797639987 at 768aa12da7 62 s, BF16 million-slot arena,
gate fraction 3 and both full scalar paths, five protected GDP layers.
All four fp32 checks recomputed. Cold .0015371/.0048560/98.76%,
after 128 .0009605/.0043442/98.02%, 32K .0018646/.0054014/98.13%,
agent .0020857/.0072976/99.61%. Apply the same correction as standard.
Retain BF16 on the five extra layers pending a speed and KL comparison.
Implementation for paired, pilot and adjacent options 0.015 h plus
259+7 CPU tests.

00:29 UTC. 1797640049 at 91cddb32cb 91 s board, A/B against
1797637109. Direct pilot phase fell 1.439→1.343 µs/query versus
0.3–0.55 predicted saving. Overall 14.151→14.231, all 8 exact.
Leave relay pilot off. Paired masks remain fastest at 13.777.

For T4096 shared MLP, overlap the first and second projection using
a three-panel ring on the 16 W1 cores. Reuse the existing W2/tiler
cores in round-robin order. The current W1 and W2 panels take 65
and 43 µs. Removing 142.6 MB DRAM round trips and earlier TP startup
are worth an estimated 350–700 µs per layer (10–20 ms/prompt).
Estimate 0.18–0.26 h implementation + .04 h device. Agent took .095 h
and checked 32 stragglers plus induced overwrites under a simulated
schedule. Compare to norm24 and prefer4, with and without PACK.

00:30 UTC. 1797640141 62ba5f8818 85 s. Overlapping long-window
projections saved .313/.297/.293/.306/.290/.320/.385 µs/query
at prefixes 32768,81920,196608,200704,262144,811008,1044480 against
1797638037 (estimated .3–.65). Exact 35 updates, normalized inputs
and outputs, all 7 KV and index comparisons. Test combined with paired
masks. Estimated saving ~0.69 µs/query at 811008, .03 h.

00:33 UTC. All 504 isolated residual checks passed in 1797640226
4e2363a8cb (103 s). Decode B1/2/4/8/16 maximum relative error
.008565 layer 30. T128 and T4096 max .014135 and .012627 layer
67, minimum PCC .9998723. No inter-chip differences. Repeat on
final schedule. Retain paired mask fragments across adjacent queries
to bound scratch traffic on deep prefixes, see tt/dsa/prefill/MULTICAST.md
for design and preflight checks. Estimate .03 h per experiment. Measure
the single-row and full capacity release entrypoints (.04 h each),
route counts (.01 h) and standard cold prompt and accuracy (.05 h).

00:34 UTC. 1797640329 4e2363a8cb 20 s, T128 all 20 trials exact.
Lag saved 235/96 µs in layers 5/27. Full-pack brought 2038/1240 µs
down to 1738/1114. Expect 4.77 ms/prompt at 76.5 groups on the
longest lane. Compare lag, pack with early planner, then queued
requests and increased input parallelism across 28 real layers
(.04 h). 1797640349 53 s T4096 all 10 exact. Reject earlier requests
on long prompts. Queue 8478/8371 µs vs control 8470/8370, larger
queue 8771/8523 and shorter packets 8712/8519.

00:35 UTC. 1797640403 b1fd937064, 85 s. Mask pairs alone were
bit-exact on 35 windows and all seven caches, but gain across
32768/81920/196608/200704/262144/811008/1044480 prefixes only
−.004/−.014/−.020/−.023/.090/−.001/.145 µs/query. Compare the
combination with overlapping projections before selecting. T128
comparison harness preparation .021 h, 259+7 CPU tests passed.

149 KiB ring may save .15 ms vs the 117 KiB control if it fits.
Inspect the bottom contiguous free region per L1 bank at model
warmup and subtract each static high-water mark before trying larger
rings in packed service. Estimate .04 h + .03 h device.

00:36 UTC. 1797640488 9c4721004c, 46 s 117 KiB, B1 at 32768
6.6106/6.6325 ms forward/feedback, .0021 ms sampled profiling
penalty. 1797640534 9c4721004c 20 s paired B16. Publishing each
8-row segment separately (mode 2) brought L5 592.745→584.807
and L66 481.855→474.628 µs. Under both14 L5 571.873→564.688
and L66 462.026→454.998. Gate IDs available 7.60 and 6.82 µs
earlier. Direct reads (1/3) and gate-only (5/6/7) slower. Estimate
.199 ms sampled step saving at 28 layers. Test across the full model.
L1 inspector preparation .012 h. 261+7 CPU tests passed.

00:37 UTC. 56/56 exact full batch expert sets on 1797640534, all
gates under ordinary and both14 networks and all 7 input schedules.
Replay the baseline and two split variants (both inputs, gate alone)
against identical weights and positions at B16 context 32768, five
trials. Estimate .02 h code, .04 h board.

00:38 UTC. 1797640612 9e00aa668a 58 s. Concurrent teacher test
against 1797639210, changing active slots on B16. 1920/1920 rows
identical, all 262144 logits. Independent scored-token gate rerun.


### 1797640612-9e00aa668a

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0017361 | 0.0050411 | 98.55% | pass |
| short | 0–127 | 128 | 0.0014823 | 0.0058595 | 97.66% |  |
| short | 128–255 | 105 | 0.0036335 | 0.0166837 | 99.05% |  |
| short | 256–383 | 121 | 0.0011339 | 0.0049759 | 98.35% |  |
| short | 384–511 | 128 | 0.0010027 | 0.0016432 | 99.22% |  |
| short | all from 128 | 354 | 0.0010805 | 0.0041242 | 98.02% | pass |
| short | 128–255 | 105 | 0.0019666 | 0.0081694 | 100.00% |  |
| short | 256–383 | 121 | 0.0010320 | 0.0035428 | 96.69% |  |
| short | 384–511 | 128 | 0.0003996 | 0.0016352 | 97.66% |  |
| long_32768 | all from 32768 | 482 | 0.0018706 | 0.0060213 | 98.13% | pass |
| long_32768 | 32768–32895 | 128 | 0.0035265 | 0.0104755 | 97.66% |  |
| long_32768 | 32896–33023 | 98 | 0.0026354 | 0.0089012 | 97.96% |  |
| long_32768 | 33024–33151 | 128 | 0.0009388 | 0.0033726 | 97.66% |  |
| long_32768 | 33152–33279 | 128 | 0.0005610 | 0.0027636 | 99.22% |  |
| agent_33811 | all from 33811 | 512 | 0.0023181 | 0.0069832 | 99.22% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0018361 | 0.0086060 | 98.17% |  |
| agent_33811 | 33920–34047 | 128 | 0.0031967 | 0.0070716 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0015979 | 0.0068359 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0027476 | 0.0060409 | 99.22% |  |
| agent_33811 | 34304–34431 | 19 | 0.0011245 | 0.0042412 | 100.00% |  |

00:38 UTC. GDP measurements 1797640555 and 1797640577, 22 and
35 s at 9c4721004c. Shortened TP send stage 40.2→25.8 µs but
heartbeat wait grew from 12.8→28.9 and total 3885.3→3890.7 µs.
Other four trials exact 3966.7/3870.7/3922.3/3924.0 µs. Hold
W1 until TP moves earlier. Try sending the next heartbeat 4 or
8 rows earlier, keeping registration and a wait per 32 rows,
target 3.3 µs/wave at 1.66 µs/row. .12–.20 h prototype. HTTP
1797640670 standard .05 h estimate. Next measure projection-only
use of six otherwise idle workers (.4–.7 h prototype, .04 h board).
Ideal additional saving below 1.3 µs/query against a 2.465 µs
projection floor. Compare with concurrent cost to attention.

00:39 UTC. Estimate .18 h + .04 h device for overlapping the
B16 exchange with the end of the expert computation. 1797640534
L66 mode 2 both14, final latent W2 stripe sent 376.41 µs,
all ranks finished normalizing at 408.18, output returned to row
workers by 421.52. Start sending after rows 8,12 or 14, optionally
all three, with independent semaphores on the boundary cores.
The first wave waits for all 32 shared and 24 down workers, later
waves for 24 down workers each. Two links, 8192 B/row, ~3.93 µs
link floor including forwarding at 25 GB/s. Aim to recover 8–14
of the 31.77 µs post-scatter exchange/normalization time, .22–.39 ms
at 28 layers, without changing reduction order or buffers.

00:41 UTC. B16 early TP prototype .025 h. Initial CPU mock compile
failed signed comparison in an assertion. Fixed expected count to
unsigned. ASan/UBSan passed 57,344 shuffled delivery schedules on
the production header and 261+7 CPU checks pass. No change in the
unselected kernels. 1797640670 90b49c0180 173 s, first HTTP gate
on the combined accuracy defaults. Standard capacity, 117 KiB.
B1 128/4096/32768 TTFT .05772/.45036/3.87796 s, 153.37/152.46/
149.89 t/s. B16 .26791/5.47755/39.61664 s and 48.35/29.00/
31.52 t/s/user. No preemptions or host decode sampling. Against
1797638279 B1 T4096 saved 16.9 ms, T32768 saved 156.7 ms, but
B1 128/128 lost 7.9 t/s. Measure the ring before attributing this
to added gate work.

00:42 UTC. 1797640844 e6663eb88d, 67 s. Both hidden4-pack
trials matched every recorded tensor, 8161/8038 µs vs prefer4
8477/8353. Expect ~8.8 ms per 4096-row chunk ~70 ms per 32K.
Static maximum 747648 B with or without panel pipelining. Check
28 layers including the effect of moving W1 activation to PACK
without panel pipelining, estimate .04 h code and .04 h board.

00:43 UTC. 1797640911 662b50e0d0, 84 s. Paired masks + projection
overlap saved .308/.290/.276/.276/.375/.372/.467 µs/query at
32768/81920/196608/200704/262144/811008/1044480 vs 1797638037.
All 35 updates and all seven caches exact. At 811008 shortfall
.318 µs vs prediction. Select paired_adjacent to save about 3 s
over all eight attention layers if average .36 µs persists. Full
profile budget .10 h carry, .035 h accuracy, .05 h decode,
.2 h prompt, .2 h HTTP, plus .04 h retained metadata replay.
T4096 hidden comparison setup .015 h and 262+7 CPU checks.

00:44 UTC. Retained-pair probe 1797640995 entered first attention
replay at 00:43:25 with no progress in 55 s, watchdog running.
This changes clearing during PACK and is disabled in service.
Paired_adjacent selects only data movement and overlap, as in
1797640911. CPU release checks passed 262+7. GDP early signaling
prototype .083 h, 304 sanitizer cases, 48 controls, 144 candidate
descriptors, 1,075,200 reordered notifications. Stale CB test over
800 consecutive programs counted 6,761 early global arrivals and
384,000 odd arrivals on initialized senders. Lead4/8 timing bounds
4.95/9.28 µs per wave before contention, W1 caps expected gain
at 3.3 µs. Device estimate .03 h. All 32 local registrations,
buffer ownership and heartbeat waits remain required.

00:45 UTC. Shared W2 reader probe .10 h planned + .03 h board,
.04 h prototype. Aim to recover .15–.35 ms per T4096 expert from
the 220–304 µs W1 regression during overlap. Move 134 MB of hidden
reads to the other processor while W1 gathers 402 MB. Layout
747648 B. 372352 events per replay and two induced overwrite
failures checked, ASan/UBSan, 16 workers × 27 runtime arguments.

00:46 UTC. Estimate .08 h CPU to verify measurements use the release
defaults from the actual worker log, plugin revision, physical plan
and scheduler configuration. The 55 Nemo settings in 1797640612
and 1797640670 differed only in two per-job paths, the burst hint
and statistics file. Audit the evaluated profiles too, including
the smaller physical decode capacity for single-row timing.

00:47 UTC. 1797640995 at 39df1b4a89 lasted 208 s including 185 s
stall timer and triage. Mesh hang on L12 P811008 after index.
224 TRISC1 workers stopped in the SFPU exponential and 224 TRISC2
in PACK. Watchdog terminated the job at 00:46:43, reset started
00:46:43.864. Retained-pair mode remains off. The release worker
audit and its tests took .022 h, 266+7 passed, including detection
of a wrong plugin, altered gate arithmetic, altered measurement
arguments, incorrect scheduler config path and unsuccessful exits.

00:48 UTC. Reset and cooldown took 103 s. All four chips opened
for 1797641306 at 00:48:28. Prepared full B16 exchange comparison
for after the isolated check, .02 h estimate, .007 h coding, .045 h
board. Compare all five masks plus input pipeline and unmodified
controls under identical routing. The latent expansion starts after
output exchange, so inspect its start against marks 4–6.

00:50 UTC. 1797641306 9401a6316e, 53 s B1, 117 KiB, audited
worker flags and exact route replays. Sampled step 6.5294 ms at
4096 (69.77%) and 6.6338 at 32768 (70.40%), profiler added
.0037/.0015 ms. At 32768 GDP gap .925 ms, DSA .448, MoE .392,
head .101, dense .068, sampling .040, embedding .007. Retained
metadata diagnosis .09 h in tt/dsa/prefill/MULTICAST.md. All score
pages accounted for but UNPACK incomplete on two of six shards.
Expected opportunity .14 µs/query on average, keep off. Launch
settings for short prompts, router input and early TP estimate
.06 h and .04 h validation. Subsequent shared FFN trial estimates
.10–.15 h CPU and .04 h device. Delivering expansion directly to
the receiving helpers avoids 50.33 MB at 512 GB/s (98.30 µs)
plus 32 turnarounds, .12–.30 ms per T4096 layer. Also test early
gate releases at 56 rows, T128 (.10 h, target 75–105 µs).

00:50 UTC. Short read and pipelined route selectors .025 h. 267+7
CPU checks passed including combinations through sweep flags,
adapter and worker initialization. None enabled until verification.

00:52 UTC. 1797641360 c2232017a6 B16 took 114 s. 4096
forward/feedback 17.5648/21.3837 ms, 48.04/62.93%. 32768
18.3222/22.1871 ms, 49.05/63.10%. The 32K feedback union
124.67 experts/layer vs 58.07 on the fixed position trace. DRAM
floor 14.001 ms, exposed gaps 3.824 ms MoE, 2.362 GDP, 1.291
DSA, .175 dense, .183 head, .014 embedding, .187 sampling, .151
unassigned. Markers added .0075 ms at 32K. All routes exact.

B1 32768 1797641306 117 KiB GDP last event 61.12 µs, next program
at 71.28. In 1797637038 at 149 KiB last event 60.96 next 66.58.
B16 at 117 KiB last event 89.51 of 122.69. Additional dispatch
room may recover .15 ms at B1 and .32–.50 ms at B16. To make
space, overlay the 10-page expert activation buffer with the
16-page mixer output, and the 3-page attention normalization
scratch with the 9-page expert shortcut. These are accessed via
raw addresses on the same boundary workers by separate layers
of a serialized command queue. Both B1 and B16 use those arenas.
The global B1 index buffer stays separate. Never reuse TP landing
pads, residuals or the output of a weight prefetch. Save 26624 B
per bank. Estimate .08 h and .06 h of validation.

00:53 UTC. 1797641474 at c1d47e40fd 61 s standard cold prefill,
T128/4096/32768 0.054247/0.443161/3.866080 s and 4.51/17.97/
16.72% FPU utilization. At T32768 GDP/DSA/MoE synchronized
.98547/.91360/1.88173 s vs .21726/.05515/.34165 floors.
1797641535 c1d47e40fd, 54 s, repeated standard gates exactly
reproducing the 1797640612 table. Scratch sharing prototype .023 h,
270+7 CPU tests passed. Verify 1920 concurrent rows exactly and
measure headroom against the earlier configuration at 117 KiB.

00:55 UTC. 1797641589 c1d47e40fd, 31 s. All six prompt route
replays exact. Standard HTTP 1797640670 reaches COMPLETE for
128/128. Refreshed reports (.04 h estimate, .018 h actual).
Shared FFN and gate prototype .07 h vs .20–.25 h estimated.
All 128 long and 38 short descriptor combinations, seven 437920
event simulations and the helper overwrite negative control passed.

00:55 UTC. 1797641621 c1d47e40fd 79 s. T128 all 28 layers exact.
11 replays per trial. Paired controls 42.320/42.273 ms, lag won
28/28 at 39.085 (3.211 ms total saved). PACK saved .812. Queue
and full lost on all 28 (45.350 and 45.556 vs predicted ~37.5).
Compare the effect of the production response channel assignment.
Take lag into HTTP timing.

00:56 UTC. 1797641700 09df147d55, B1 at 32768. At 133 KiB
6.4751/6.5001 ms forward/sampled vs 6.6106/6.6325 at 117 KiB.
GDP 68.03 µs with last event 61.09. Recover .1324 ms of .15 ms
predicted, primarily dispatch. Select the exact lag schedule on
128-row prompts as a candidate, 270+7 CPU checks pass.

00:57 UTC. 1797641747 09df147d55, 117 KiB standard B16, tracked
unreserved bank 1,386,560 B. Peak static layout 749568 B, lowest
free extent with that layout 788864, margin 39296. Raising the ring
to 149 KiB leaves 6528 B before sharing and should leave 33152 B
with sharing. Check B16 exactness and margin at 149 KiB with the
new T128 lag option (.02 h). Short channel probe, estimate .05 h
prototype + .03 h device. At 1797641621 lag cost 10.27 µs per
group plus 610 µs, queue 13.65 plus 575 vs the isolated 9.8. Try
setting and restoring channel 1 and the late2 placement to recover
50–120 µs/layer. The short trial previously inherited channels.

00:59 UTC. 1797641805 4735ff82bb, 130 s. B16 C32768 sampled
control 22.0302, split 21.8425, gate 21.8417 ms. Expert stage
512.12, 505.37, 506.41 µs. Select split (2) in the early exchange
comparison since the layer gain is larger and the step difference
between the two candidates is under 1 µs. Short channel host prototype
.04 h incl ASan/UBSan, 186 descriptor checks, 170 regression, 270+7
CPU checks. Integrated estimate .04 h device for 11 schedules.

01:00 UTC. 1797641943 b6fc710d30, 22 s. 48 B16 layer checks,
all chips matched. The 14 network, split input, TP mask 7 at L5/66
557.43/446.93 µs vs 564.86/454.35 split alone, 571.93/461.81 control.
Projects .208 ms for TP and .412 ms including split, just below the
.22–.39 ms TP estimate. Test full model. Six-worker probe 1797641936
stopped before timing when the compile arguments differed across
shapes. Pass metadata for all three distinct widths and verify each
layout and the matching 3072 widths (correction .012 h CPU). If added
contention stays below .25 µs/query, the projected saving is 2–3.3 ms
per 4096 per attention layer vs adjacent for .35–.55 h integration.

01:01 UTC. 1797641965 b6fc710d30, T4096 paired traces. 28 layers
prefer4 233.004 ms, prefer4_pack 237.064, hidden_pack 225.146,
hidden4 226.228, hidden4_pack 223.176. Every rank bit-exact at every
layer. Hidden4 with PACK saved 9.828 ms vs 8.8 predicted and won
28/28. Without the on-chip transfer PACK lost 28/28. Use hidden4_pack
for the next release. Integrated reader and expansion comparison .02 h
planned, .012 h setup, .05 h board estimate. Target another .12–.30
ms/layer on expansion and residual gain arithmetic, subject to the
.425–.526 ms/tail upper bound in tt/moe/prompt/pipeline.md. 270+7
CPU checks passed. Compare all eight settings on identical residuals.

01:03 UTC. 1797642062 6226295496, 36 s. T4096 control 3867.310 µs,
lead4 3861.090, lead8 3837.083, direct8lead8 3808.057. All exact.
Delay waiting for input fell from 7.8 to 1.3 µs per 128 rows but W2
data time increased. Project 1.9 ms per T4096 across 32 layers,
paired check budget .05 h CPU + .025 h device. Compare recurrent
state bytes after all 32 layers, repeat synchronizations separately
to control for the impact of changed NoC channel assignments on MoE.
1797642099 bd2a4b969d, 54 s, paired_adjacent million profile passed
short/after 128/32K/agent 33811. Worst p95 KL .007298 on agent.

01:03 UTC. Paired GDP transport implementation .012 h. Check
control, direct8lead8, direct8lead8 and control in order. Also
select hidden4_pack in launch profiles after 1797641965.
1797642153 bd2a4b969d, seeded 1048576 unmarked 8.4206/8.4510 ms
forward/sampled for 67.481/67.239% of 512 GB/s. 117 KiB config.

01:05 UTC. Reverse direction of the B1 lead. Target GDP gap after
expert layers. GDP takes ~66 µs vs ~42 µs at DRAM peak. Its own
tail is already staging 6.55 MB of MoE weights. The 32 shared
workers finish their weights before routed work and have a distinct
unused shard each in the existing 80-page arena. Let each stage
6 BF16 or 12 BFP8_B chunks (12 tiles each) for the following GDP,
1 high and 3 low per bank, 4,939,776 B/chip or ~9.65 µs peak.
Send the first queries for the next layer to their L1, protecting
the shards from future gate and latent transfers. Compare delayed
release times near 62–73 µs and 2/3 coverage. Estimate .20 h code,
.05 h host and .04 h device. Expect 2–6 µs per eligible pair net
of congestion. Unchanged decode program count and arithmetic.
1797642231 bd2a4b969d 58 s T4096 reader4-pack 7977/7771 µs vs
hidden4-pack 8113/7948, W1 completed 342/268 µs earlier.

01:05 UTC. GDP W1 split into 64-row halves, queue 1 or 2 if
ready without stalling. Expect 50–120 µs/layer with earlier
transport, simulated final relief 45–50 µs. Analysis and M2
rebase .064 h vs .13–.27, previous scratch .08 h vs .26–.39.
488 controls, 24 candidate descriptors, 24 timing parser cases,
12 negative checks. ASan/UBSan 38 workers × 3 depths × 3 arrival
patterns. Estimate .012 h device to compare lead8 + M2.

01:06 UTC. 1797642289 b1333cca35 58 s, 117 KiB ring with
reuse_mixed. Margin 65920 B (+26624 exactly), all 1920 teacher
rows identical with concurrent users. Direct expansion bypasses
the routed scratch read by the diagnostic check. Keep a diagnostic
mirror of the consumed CB14 rows on the isolated validation run
only, then poison the output and check traced equality with no
mirror for timing. 12 descriptor checks and 4 × 256 ASan/UBSan
rows. Estimated .04 h extra, actual .02 h.

01:06 UTC. 1797642348 21d8ca31b0. 149 KiB ring 6.4376 ms
forward 6.4590 sampled vs 6.4751/6.5001 at 133. Combined saving
.1735 sampled vs 117 at 32768. Choose 149 if B16 holds. All
timing claims for these probes use the unmarked replay.

01:08 UTC. 1797642395 55abe130c9, 19 s. All 22 T128 snapshots
exact. L5/27 full64 1696/1074 µs vs full-pack 1736/1115. Moving
planner 245→151 µs saved only 22–27 µs on lag. 1797642414
55abe130c9, 62 s. All 14 T4096 cases exact. Reader4-both
7821/7609 vs reader4-pack 7997/7781 µs, within .12–.30 ms
prediction. Hidden4-both 7973/7799 vs hidden4-pack 8137/7967.
Try four tagged in-block input reads before each release. Tiler
874 µs floor vs measured 1720. Estimate 120–250 µs/layer for
.14 h CPU + .03 h board.
B1 shared staging setup .05 h including 271+7 CPU tests.
Validated all 64 stripe and depth combinations, both packet sizes
and column rotation. Keep only if results and timings hold. Board
comparison budget .05 h. The delay governs contention only.

01:09 UTC. 1797642476 55abe130c9 61 s at 149 KiB with lag on
T128 and reuse_mixed. 33152 B minimum margin, 0 mismatches in
1920 concurrent rows. Use 149 KiB, enable sharing when capacity
is 16. CPU configuration and checks .015 h planned.

01:09 UTC. Profile change .006 h, 271+7 CPU tests. 1797642538
50b7941d71, 14 s. T128 channel controls 20 exact. Full64-late2
1684/1043 µs on L5/27 vs full64-one 1692/1069, inherited lag
1801/1142. Inspect integrated channels and retest the leading
explicit assignment if it wins on production residuals.

01:10 UTC. At 12 paired layers in 1797642552 full64_one saves
146 µs per layer and lag_gate64_late2 saves 117. Compare
full64_late2 and gate64_late2 in place. Expect 8–26 µs more,
.015 h CPU, .04 h board. B1 long DSA timing 1797627213 pull:
latest projection 46.91, score scan 153.12 (131.07 floor),
local select 29.32, TP 18.03, merge 18.40, QK 31.43,
probabilities 5.64, PV and output 3 µs. At 1M use the TP rank's
own page range to fetch history before projection ends. 8/16
pages per worker move 4.19/8.39 MB from the scan (8.19/16.38 µs
at peak per chip). Expect 5–12 µs/layer if table fanout and
bandwidth allow. Estimate .12 h CPU + .06 h board. Preserve the
current page until all ranks have published. No arithmetic change.

01:12 UTC. 1797642552 50b7941d71 124 s. Production T128 first/
last controls 42.706/42.812 ms, lag 39.674, full64_one 35.901,
gate64_one 36.347, lag_gate64_late2 36.494, full 45.628. The
new best won all 28 comparisons, saving 135 µs/layer vs lag.
Paired channel hook .008 h. Tagged T4096 setup .06 h incl 122880
ordered input turns, ASan/UBSan on eight projection loops and
190 unchanged controls. See tt/moe/prompt/pipeline.md for bounds.

01:13 UTC. Four-rank key lookahead implementation .023 h. Limit
to the padded TP bitmap path, grow CB39 from 2 pages to 4–16.
At 16 the modeled DSA static size is below the T4096 maximum.
C++ with ASan/UBSan verified 94,471,168 cases with the actual
stripe function for all table sizes from 2048 through 32800 pages
and 1/17/32 valid keys on the last page. All 271+7 CPU tests pass.

01:13 UTC. T4096 full comparison hooks, .015 h planned, .007 h
actual with 272+7 CPU checks. Device budget .05 h. Cross the
reader and gate selection with input arithmetic and require exact
outputs from every layer on all ranks before timing is accepted.

01:14 UTC. 1797642676 135164931a (175 s board) B16 32768 using
the short 3 × 8 window. 21.7320 ms sampled control, split+mask
0/1/2/4/6/7 21.5406/21.4246/21.3731/21.3238/21.3342/21.3361.
All final tokens, logits and routes exact. Mask 4 saves .2168
ms over split alone vs .208 predicted, .4082 over control. Timer
for E 500.77→486.71 µs. Choose split + 4 to avoid two unnecessary
waves. Select full64_one on T128 for now. Profile and GDP
transport switches estimate .04 h, test on every launch type.

01:14 UTC. Profile selection and launch changes .015 h. All
273+7 CPU tests passed. Measure the selected release once the
current board comparisons drain. Reserve .035 h isolated layers,
.02 h teacher check, .05 h for isolated decode, .025 h prompt,
.055 h HTTP, .18 h for GPQA-10 and .20 h for SWE-short before
the first full evaluations.
