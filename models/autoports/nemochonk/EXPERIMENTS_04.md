# Experiment record on 19 December from 01:16 to 05:36 UTC

## Experiments from 01:16 UTC, 19 December

01:16 UTC. 1797642851 2973b6850e, 64 s. Exact isolated and coupled
projections on six unused workers. DSA at P32768/262144/811008/
1044480 slowed .285/.871/1.053/.965 µs per query vs necessary
≤.25 for the projected gain. Defer until the loader finishes its
high-traffic pilot. Current production plan stays adjacent.
CPU budget .05 h to extend release audit to API and session probes.
Check exact server command, TT plugin commit, all worker settings,
diagnostic mode and logging. Refresh the release record for H24.

01:17 UTC. Audit work .02 h, 274+7 CPU tests. Three initial
fixture errors from recreating the tokenizer symlink in one
directory. Allocate an independent view per test, reject each
induced change to server diagnostic mode. Updated current prompt
program counts. Prior attempts in EXPERIMENTS_03.md.

1797642916 195b4fccb9 126 s. T4096 hidden4_pack 223.942 ms,
reader 218.359, reader + direct 215.569, reader + gain 216.251,
reader + both 213.937. All checks exact. Combined vs reader
alone saves .158 ms/layer vs .12–.30 expected. Select reader
with both and PACK, saving 10.005 ms through 28 layers, all
won. Six-core gate variant estimates .05 h CPU, .025 h board.
First projection requests wait for the pilot, goal ≥1.6 µs
per query after accounting for slower attention and before
edge costs. 512 placements, 1M CPU registrations and 384 C++
schedules checked.

01:18 UTC. 1797643042 195b4fccb9 39 s. Across all 32 GDP layers
in forward/reverse order, T4096 control M 123.754/124.571 ms vs
direct8lead8 121.824/121.328. 57/64 layer pairs won vs .059 ms
expected per layer. E times 226.244/225.688 vs 226.784/226.143.
Net 1.39–2.79 ms saved in M+E. Same final logits and 28,409,856
bytes of state, repeated in reverse. Select direct8lead8 with the
rolling trace. Validate with the shorter schedules in the served
stack. Prior 274+7 CPU checks passed with direct expansion.

01:18 UTC. 1797643081 977a18d601 29 s. All three projection and TP
schedules exact. Control 3831.496 µs, one and two possible next
slices 3787.154 and 3720.075. Best gain 111.42 µs vs 50–120
projection. Estimate .04 h code + .015 h board for second paired
transfer trial. Expected maximum .00357 s per T4096 if this holds
on every layer. Check the actual state and total expert overlap.

01:20 UTC. 1797643110 977a18d601, 67 s. Every variant exact.
B1 32768 sampled control 6.4594 ms. At depth 6 and delay
80/86/92/98k cycles 6.7349/6.7443/6.6809/6.5491, at depth 4
92/98k 6.6120/6.5256. Reject these. Staging at 98k depth 4
cost 1.66 µs on the expert and .34 µs on the GDP stage. W1
reached the projection barrier .57 µs later. Hypothesis: all 32
workers start with their peer reads, so the 3.29–4.94 MB moved to
the local network serialize before DRAM. Stagger per bank, 0–8–16–
24 chunk starts or pull the final chunks from the peers. At 43 GB/s
the largest 156672 B L1 read takes 3.64 µs vs 9.65 µs removed at
DRAM peak, and we have to cover the following layers' loads too.
Try 100k cycles with a 59 or 64k next gate. Target 1–3 µs net at
28 pairs after overlap. Budget .055 h CPU, .035 h board.

01:21 UTC. 1797643178 b3ea973901, 88 s. Full64_late2 at 149 KiB
35.599 ms beats full64_one 35.886 (24 of 28, 10.25 µs/layer vs
8–26 expected), gate64_late2 36.095, gate64_one 36.329, lag
39.178. Choose full64_late2. Staggered peer implementation .016 h,
192 packet descriptor combinations and 274+7 CPU checks. The
layer replay keeps the unchanged control on both measured paths.

01:24 UTC. 1797643266 b3ea973901, 75 s. All 18 snapshots
matched. At T4096, untagged both readers 7856/7611 µs at L5/27,
transaction tags 1/2/3 took 7890/7602, 8104/7830, 8098/7848.
RMS overlap saved 283/285 µs on normalization, 227/219 µs on W1
but delayed planning 193/168 µs. Net 7922/7611, leave off.
Check this on all 28 layers. Next hypothesis for the W1 path
(.12 h coding and .03 h board) is notification after 32 rows.
TP receipt trails last sum by 537/592 µs. Starting expansion
during the 20–29 µs of normalization has a 14–16 µs/panel upper
bound. Replaying the panel arrival times with a 125 µs minimum
delay from sum to receipt projects 124–248 µs/layer if we can
save 4–8 µs/panel.

01:25 UTC. TP history 1797643341 c1df5e9c63, 149 s. All variants
match terminal logits, tokens, positions and routes. B1 at 1048576,
instrumented sampled 8.3546 → 8.3431/8.3383/8.3376/8.3399 ms at
4/8/12/16 pages. The initial projection is 31.81 µs later at
12 pages, consuming almost all the scoring gain (160.15 to
126.99 µs). The 17 µs net trails the expected 40–100 µs.
Check uninstrumented 84 steps each, repeat control at end. Allow
.02 h coding, .05 h board. Select only if clear of the control spread.

01:27 UTC. 1797643490 c1df5e9c63, 135 s. At T4096, 28 layers,
all responses exact. Existing schedule 213.604 ms. Untagged shortcut
mix saved 0.131 ± 0.743 ms (16 wins, normal 95% across layers),
shared lost 0.248 ms, both lost 0.533 ms. Tag 1 lost 1.385 ms
with 6 wins. Deeper tags lost on every layer. Keep the current
hidden4_reader_both_pack for 4096 rows. Unmarked TP history trial
implementation .013 h, 274+7 CPU tests. Allow .08 h for release
layer and teacher-forced tests, .15 h for decode and prompt checks,
.13 h HTTP. Short evals .32 h and conversation replay .04 h.

Allow .04 h to turn per-layer results into a reproducible CPU check
of the exact paths, checkpoint symbol at every layer, four-chip
agreement and extrema on each path. Keep the device thresholds.

01:28 UTC. Standard 1797643626 at 0772d752bc took 88 s.
504/504 passed with the selected launch parameters and plugin
6b5d58cb06a. CPU report implementation .014 h. Its check rejected
the in-progress log at 484/504. Both capacity profiles pass the unit
test with malformed, missing and duplicate rows rejected.

01:29 UTC. Normalization handoff prototype .08 h CPU, verified
32 schedules and sanitizer checks. Use semaphores 5/6 for the
32 or 64 row prefix and complete 128-row group. Retain the CB14
destination in semaphore 7. Project 124–248 µs/layer on real
routes. Test L5/27 with the selected reader and then all 28
layers at fixed weights and routes. Budget .05 h for full sweep.

01:30 UTC. 1797643714 0772d752bc, 78 s. All 1920 teacher-forced
positions match 1797641535 exactly across the vocabulary. Cold,
after T128, T32768 and agent KL p95 .0050411, .0041242, .0060213,
.0069832, top1 98.55%, 98.02%, 98.13%, 99.22%. Launcher audit
passed both release jobs. 276+7 CPU checks after registering the
prefix variants. Batched GDP W1 trial estimate .35 h. T16 with
BF16 inputs measured 3.45 µs/column in 1797583076 vs 6.8–7.8 µs
now, but ~50 µs sustained DRAM at current mixed precision vs 61.6
µs measured end in 1797642676. Target 0.31–0.34 ms for 32 layers
by starting mixed W1 earlier while retaining the measured state VC.

01:32 UTC. 1797643792 c7c9d85ebe (56 s). Uninstrumented
forward/sampled at C4096 6.2785/6.2974 ms, C32768 6.4354/6.4627,
sampled utilization 72.339/72.264%. 112-step trajectories. B1 GDP
2.128 vs 1.356 ms floor, DSA .919 vs .472, expert 2.506 vs
2.130, dense .363 vs .295 and head .520 vs .418 ms.

B16 expansion trial estimate .16 h CPU, .05 h board. The first
eight rows finish roughly 180 µs before the last. Currently W2
waits until all activations arrive to begin TP. Each row's partial
is independent. Send rows 0–7 while W2 is active on 8–15, exchange
the normalized vectors and complete their 24 × 3 expansion on
the 32 shared workers. At 1797642676 the expert program ended
44.34 µs after first receipt on row zero. The mean expansion
and return took ~13 µs. Relative to the early TP control this
can only save half the computation, 72 tiles at 64 cycles plus
1536 B per row × 8 × 32, ~3.41 µs compute, .29 µs ideal local
delivery at 43 GB/s per receiver, plus 8 return scatters and
the last 7 row-pair scatters. Aim for 4–8 µs/layer net (.11–.22 ms).
Use disjoint group and return counters. Keep W2 matmul order and
pairwise summation unchanged and reject on any logit or route change.

01:34 UTC. 1797643848 1413d4534e (107 s). B16 C4096 and
32768 sampled 20.3532/21.1445 ms at 66.112%/66.215%.
C32768 124.67 unique routes per layer. GDP 3.272 vs 1.564,
DSA 2.255 vs .963, MoE 14.189 vs 10.761 ms. 1797643955 same
commit (53 s) cold T128/4096/32768 .046847/.423767/3.706754 s
or 5.22/18.79/17.44% FPU. Exact final logits and all eight suffix
route tensors vs 1797641474. Saved 7.4/19.4/159.3 ms with
full64_late2 and hidden4_reader_both_pack at 149 KiB. The
expert portion alone removed 6.70/19.52/159.26 ms.

Expansion trial integration .034 h. ASan/UBSan with 90,112
reordered deliveries across complete and half-panel sends passed.
The first eight normalized rows use counter 2 on row zero, the
remainder use 1. Shared input tilers use separate counters 2 and
3, the first after the original FFN exchange. Every CB holds both
panels. The last return still requires all 32 columns.

01:34 UTC. 1797644008 1413d4534e, 62 s. Starting the six spare
workers at relay registration saved at most 1.599/1.355/.969/.835
µs/query before integration overhead at prefixes 32768/262144/
811008/1044480. Corresponding concurrent intervals 5.389/9.951/
15.312/17.267 µs/query. All projection, normalization, residual
and cache comparisons matched. Leave off. Moving projection
reads later to reduce interference estimated .3 h agent work.

01:35 UTC. 1797644070 1413d4534e 30 s, ordinary prompt route
unions with trace-logit checks. Verify all six by hash against
1797644100. Allow .04 h CPU to check the reported per-level
confidence intervals against archived short runs, require raw and
audited subtotals and task denominators to reconcile with totals.

01:36 UTC. Difficulty checks .014 h. Raw and audited subtotals
match both archived short runs. The test rejects missing levels,
incorrect counts and rates, invalid intervals and increases in
audited solves. 277+7 CPU checks pass. Checkpoint refresh estimate
.04 h. Offline measurements audited against 6b5d58cb06a, reused
across commits that add only CPU reporting or inactive trials.

01:37 UTC. In 1797642676 the control used 117 KiB. The fresh
149 KiB control 1797643848 reaches W1 at 61.69 µs per layer,
recurrence at 78.47 and first TP at 88.66. GDP total falls from
122.73 to 102.24 µs. [T16 projections](tt/batch/tall.md) study
and host checks .17 agent h vs .55 estimated. Project .2–.3 ms
over 31 mixed layers by processing 16 rows at once, deeper W1 ring or
both. Static peak with markers 529408 to 618496 B. Repeat control
at 149 KiB. Board estimates .01 h isolated and .03 h paired.

01:38 UTC. 1797644100 f58415b9fa (174 s), 16-slot HTTP sweep.
Six prompt hashes match the traced route job. B1 128/128 improves
153.37 to 161.46 t/s, .05772 to .05132 s TTFT. B16 128/128
48.35 to 51.30 t/s per user. T32768 B1 TTFT improves .175 s.
B16 T32768 mean 37.897 s still 6.90× its relaxed floor. No host
draws in the 4431 timed steps. Checkpoint refresh .033 h, 277+7
CPU tests. The standard profile audit covers all seven jobs.

01:38 UTC. 1797644274 f58415b9fa (39 s). 64-row W1 halves win
61 of 64 layer-pairs. Over T4096 direct8lead8 took 123.469 and
123.741 ms of GDP vs wave64 119.567 and 119.597 ms. Saving
3.902 and 4.144 ms vs 3.57 ms predicted. Identical final logits
and 28,409,856 history/state bytes. Select wave64 for the next
HTTP comparison, with an expected .032 s gain at 32768. The
01:38 standard profile audit was recorded before this change.
Budget .02 h for integration and .18 h for adapter and HTTP replay.

01:40 UTC. 1797644313 f58415b9fa, 87 s. All variants identical.
Control B1 32768 sampled 6.4654 ms. Staging at 100k, four/six
chunks, expert lead 59k cycles. Spread 6.4122/6.4390 ms. Tail
6.4095/6.4266 ms. Four chunks with 64k lead took 6.4812 ms and
59k lead alone 6.6193 ms. Tail4_59 improves 2.00 µs/pair vs 1–3
target. The input read occupies 1.84 µs extra in E to start GDP
compute 4.29 µs earlier. At depth 6 it cost 2.91 µs, starts 6.38
µs earlier but cuts GDP time by only 4.31 µs. Bound a 2 µs/pair
opportunity for deeper transfers by moving the expert read ahead
2.07 µs × 1350 cycles/µs and using later staging. Target .02–.05
ms extra on B1. Allow .035 h design, .04 h board. Recheck control
without instrumentation. 1797644400 GPQA-10 on the wave64 release
at 183e0deff3 budget .13 h based on the prior 457 s.

01:43 UTC. Estimate .12 h for a DSA timing probe, .025 h
device. At T32768 DSA 921.6 ms vs 55.1 ms peak. Each of 576
adjacent pairs uses 384 rows. W1 BF16, 2304 output columns
on 24 workers, is 164 µs at HiFi4. Six reads of 14.16 MB cost
166 µs at 512 GB/s. Retaining the weights would save at most
138 µs per pair or 79.6 ms total. Remote staging of 192 tiles
cost 3.460 vs 3.380 µs/token at P12288 and 4.547 vs 4.479 at
P28672 (1797620520 vs 1797620232). Before further work, time
independent omissions of weight reads, matrix work and input
transfers in the actual pair with its concurrent W2. Exclude
all altered outputs and restore the correct program and verify it.

01:45 UTC. DSA projection diagnostic .029 h implementation.
Test all four credit slots on both BF16 stripes in 384 and 512
rows. The 384-row device trial restores unaltered projection,
update and residual tensors after the diagnostic. All modified
computations are isolated after the normal correctness suite.

01:45 UTC. Split worker schedule for long-context attention.
CPU study and implementation .17 h vs .30 h planned, allow .03 h
hardware. W1 on spare cores starts 40 blocks before the end of
the relay. Each of the six loaders begins W2 after draining. At
P811008/1044480 expect 1.639/1.611 µs gross per token before
integration overhead. Require >1.6 for both and full exactness.
See tt/dsa/prefill/MULTICAST.md. The earlier diagnostic added
arguments to the same parser, so the new argument and
guards were merged with the existing checks by hand.

01:46 UTC. Long eval planning allowance .05 h CPU. Calibrate the
GPQA timing projection with server step intervals. Use the measured
B1 and B16 HTTP sweep plus the intermediate batches occupied as
the short evaluation drains. Compare to the earlier estimate using
the older service times. Resample 198 requests for KV pressure.

01:49 UTC. GPQA-10 1797644400 (183e0deff3) 10/10 Wilson
72.25–100%, all ten stopped, no scan flags, 61 worker parameters
checked. 137647 outputs in 482.24 s (285.43 total, 71.69/user,
1.011 s TTFT), host 0/47792. No recompute or preemptions.
At 16 users with HTTP 1797644100 and this run, context-normalized
service intervals B1/2/4/8/16 are 6.0781/9.6150/11.4003/15.9593/19.4678
ms. For 512 resamples of 198 calls the projected p10/median/p90
wall is .97/1.07/1.17 h vs 1.16/1.28/1.40 with the old costs.
Median final drain 594 s. Peak live tokens 338356/377227/433697.
None exceeded 589312. This small sample cannot bound unseen
long replies. Retain full concurrency, watch preemptions.
Calibration .043 h actual including response check, CPU 278+7 pass.
SWE-short 1797644933 in flight. Allow .20 h including verifier.

01:50 UTC. Allow .04 h for a single-pass SWE audit export.
The last two-task reply archive was 6.2 MiB. At the same rate
asking for full evidence individually on 100 tasks would read
about 30 GiB and repeat all joins. Target one scan and one
detail pass. Keep the per-task output and verdict process.

01:50 UTC. Full export .006 h elapsed. On 1797597639, 57 ms
including interpreter startup. 37 turns (22 and 15), 12 retrieval
flags, both patches and all capture IDs accounted for. CPU 279+7
pass, including exact evidence equality with individual exports.

01:50 UTC. In parallel with SWE-short, budget .5 agent h each
for GDP and expert prefill feasibility and experiments under
the wave64 schedule. At 32768 the measured stage gaps are
.76 s GDP and 1.38 s experts. Recovering 10% of either gap
would reduce single-user TTFT by .076 or .138 s and the
last of sixteen cold TTFTs by 1.2 or 2.2 s before interleave.
Require a schedule bound before implementation.

01:52 UTC. On paired relay job 1797639473 the means of last
scan across eight captures were 7.047/7.149/7.253/7.236/7.277/
7.847 µs/query at 811008. Reassigning .6 µs from shard 5 to the
first four equally would predict 7.536 instead of 7.847 for the
average maximum, holding each other cost fixed. Allow .18 h to
study bounded shifts preserving the pilot, checkpoints, relay
credits and stable ordering, .04 h for board validation. Also
budget .35 agent h for optimizing the 1.94 µs/query from final
scan to index arrival. Aim to recover .35 µs of that.

01:54 UTC. Relay study .025 h design through CPU checks.
Start at 524288 keys. One extra page in 24 moves from the
last shard to the first four, capped at 384 pages. At 811008
this moves 373 pages with a score time of .375 µs/query at
695 cycles per page. The boundary grows no faster than 7/8.
Host UBSan verified 3148806 shard ranges including every total
523776–1048576. Max skew 448 keys fits the existing 15-page
relay allowance. Longest span 177856 keys. All four cutoff
points fit. Local pilot disjointness at and above 811008 and
all six sample ranges verified. No new L1, no change to the
SOFTMAX order or per-query KV addresses. CPU 279+7 passed.
Require the exact winner and attention checks on all layers.

01:56 UTC. 1797644933 at bb5a63c5ef completed the two
concurrent SWE tasks on the conversation profile, 401 s board
including launch. Both submitted, no preemption and 92.80%
prompt hits. All 44 captured responses accounted for. No sign
of external fixes after 57 requests and 43 xarray commands.
15 alert turns all on requests. Xarray patch exactly matches
1797597639. Verifier in progress. Both wave64 short eval
launch settings match, 61 and 59 worker parameters.
Estimate .06 h to simulate SWE-100 at 983040 requested tokens,
using short-run decode intervals and suffix measurements.
Assess preemption and cache churn before committing concurrency.

01:57 UTC. SWE wall and page study .023 h through CPU 280+7.
Replay 100 tasks at 983040 KV, 32 consumed snapshots,
4096-row chunks. Suffix costs from 1797617933 with the extra
1024 bucket from 1797603646. Decode curves from 1797644100,
1797644400 and 1797644933. For the last two trajectories alone,
12/14/16 workers project 1.776/1.623/1.635 h, 842880/943232/
1016608 peak reserved tokens and 0/0/17 overcommitted turns.
Across both short runs (4 trajectories), 12/14/16 imply 1.619/
1.460/1.383 h, 727072/778240/846208 peak. At 25% longer inputs
1.684/1.531/1.663 h with 0/0/58 overcommitted turns and at 50%
even 12 workers can overcommit (92 turns). Overcommit estimates
exclude time for real scheduler preemption and recovery. The
four trajectories cover only two tasks. Start at 12 clients for
SWE-100, 16 physical slots unchanged, and monitor actual pressure.
Compared to 8 workers, expect .32 h saved on the latest pair.
Implementation and launcher checks allowance .03 h.

01:58 UTC. 1797644933 solved requests only, raw and audited
1/2. See checkpoint. SWE verification and audit overlap other work,
.156 h elapsed since launch. The first concurrency implementation
read an SWE-only argument for GPQA clients. The long socket
timeout test caught both cases before deployment. Read the field
only for SWE. Added direct harness checks for the 12/16 choices.
CPU 281+7 pass, implementation .019 h.

Conversation 1797645334 at 112cad059a, 124 s (.034 h). All
five logged turns (2017 positions) and three reference suffixes
match cold logits. FP32 short, long and agent mean KL
.0012651/.0020268/.0022905, p95 .0039381/.0041155/.0081773,
top-1 98.87/98.13/99.02%. All buckets pass. No shift in
accuracy on this profile with the 64-row transfers.

01:59 UTC. Shared expansion CPU study .14 h vs .24–.35 h
estimated. After the last hidden panel, use idle W2 workers
for alternating 32-row output blocks. Keep the K traversal.
Additional weight traffic 4.72 MB/chip, ~9.2 µs peak, no L1
growth. Replay 1797643266 predicts 357–362 µs per layer saved
at 7 µs extra contention, 219–222 at 10 µs. See
[projection pipeline](tt/moe/prompt/pipeline.md) for the
schedule and validation. Budget .03 h stand-alone and .05 h
28-layer board, .04 h to integrate paired trial.

01:59 UTC. Split-expansion integration .010 h. The 192
slow-worker schedules passed and deliberate count errors
were caught. CPU 282+7 pass. Compare 0/256 row delay with
full-panel or 64-row prefix publication against the current
28-layer control with matched allocations.

02:00 UTC. 1797645458 112cad059a (168 s). Unmarked B1 C1048576
decode sampled 8.3612/8.3559 ms controls. Prefetch 12/8 historical
pages per worker ahead of IQ gives 8.3438/8.3426 ms (68.11%).
Forward 8.3261/8.3211 controls vs 8.3118/8.3102. All token,
logit and 23520 routing entries identical on forward and feedback.
Agreement with the marked 1797643341 test at eight pages,
8.3546 to 8.3383. Choose eight for smaller active CBs and
.016 ms paired gain vs .04–.10 ms expected. This applies only to
TP bitmap scans including history longer than the switch. Budget
.04 h integration, .05 h decode and .1 h fp32 checks. Verify on
full 1M HTTP before final selection. Additional .02 agent h for
shared expansion sanitizer recheck (152 total builds).

02:01 UTC. Eight-page history prefetch integration .011 h.
Only the single-user million-token profile sets the switch.
Old worker groups clear inherited overrides. 282+7 CPU checks
pass. Remeasure cold and seeded decode before keeping it.

02:02 UTC. GDP prefill host work .193 agent h vs .50
estimate. For 1797643081, TP ranks 2/3 are limiting cadence
at 52 µs per 64 rows. Reorder normalization between the
previous TP output halves and pipeline W1 release. If the
scan keeps up at 47–49 µs, the estimated saving over 32 layers
is 6.02–9.19 ms per chunk. Allow .03 h isolated, .05 h paired.
B16 DSA experiment budget .30 agent h and .03 h board.
At 1797639051 W1/W2 cost 20.62/9.25 µs of math. Halving
the tile count with one 16-row operand could save up to
14.94 µs per layer before weight contention and taller tile
cost. Aim for 6–10 µs/layer.

02:03 UTC. 1797645626 at 1aa250219a (50 s), exact snapshots
on L5 and L27. Prefix32 saves 60.885/78.311 µs over reader4-both,
prefix64 −7.324/+59.958. 1797645677 same revision, 101 s.
Paired all 28 MoE layers on T4096. Exact outputs, aggregate
control 214.430 ms vs 212.512 prefix32 (22 wins) or 212.546
prefix64 (24 wins). Gains of 69 or 67 µs/layer below 124–248
estimate. Project .015 s for 32768. Compare against the shared
expansion measurements before choosing a prefix length.
GDP paired replay integration .006 h plus the host study. 400
randomized four-rank simulations, 17.7M events, 96 paired
bindings, CPU 282+7. Keep activation slot n+7 unread until
W1 completes n−1 by dependency through the first TP receipt.

02:04 UTC. 1797645778 3a185810ea 57 s. Sixteen concurrent
teacher rows through 512 steps vs 1797643714 solo controls
have zero mismatched logits rows on all four checked suffixes.
At 128/32768/33811 KL mean .001081/.001871/.002318, p95
.004124/.006021/.006983 and top-1 98.02/98.13/99.22%.
All pass after the wave64 change. Expansion trial 1797645835.

02:04 UTC. Budget .5 agent h for the next short prompt study.
T128 experts 35.599 ms with 1797643178 vs about 20–21 ms for
the full weight pass on the HTTP prompts. At 75 µs/layer a
saving of 2.1 ms would trim ~4% from single-user TTFT. Require
the gain on a matched 28-layer comparison and the routed HTTP
points. Earlier fourth-lane idea lost in full replay despite
good isolated results, so use the full64_late2 baseline.

02:05 UTC. Final attention ranking and rescore study .20
agent h vs .35 planned. Rescore candidates on five processors
per worker, use two histograms and an exact small sort before
the unchanged tie repair and chronological sort. Fall back for
oversize groups. Across 4096 proxy queries, simulated maximum
33.75 rescored keys per mover to 11.38. Estimate .315 µs/query
saved plus .10–.18 from shortlisting before communication.
Host 7168 schedules matched including 1825 fallbacks.
See [long attention](tt/dsa/prefill/MULTICAST.md). Allow .04 h
for eight-layer replay. CPU binding and launch tests 282+7
plus five strict summary tests. Image manifest digest unchanged.

02:06 UTC. Integration estimate .04 h. With TP mask 5 and
the first send after 16 or 10 rows, B16 C32768 sampled
20.4780 or 20.4840 ms vs 20.6516 in 1797645835. Mean expert
486.41 to 480.51/480.38 µs. Add a guarded switch only for
16-row programs on the measured batched route. No behavior
change for smaller decode buckets. Await remaining comparisons.

02:07 UTC. 1797645835 at 0cb6df5c11 179 s. 36 exact comparisons
(tokens, 4194304 logits and 107520 routes for each of forward
and sampled at six settings). Mask 5 after 16/10/12/14 rows
20.4780/20.4840/20.5014/20.5009 ms, masks 1/7 at 10 rows
20.5880/20.5099. Control 20.6516. Select mask 5 at 16, also
best forward at 17.4036 vs 17.5737 ms. Hardware gain .174 ms.
For prefill use prefix32 (.034 ms ahead of prefix64 over 28
layers) on the next accuracy and HTTP checks. Reconsider if the
new expansion trial wins. CPU 283+7 pass, integration .020 h.

02:07 UTC. 1797646014 061c5cfc34, 21 s. Mean B16 GDP layer
over L70/36/7 row12 108.093 µs, deeper 107.536, 16-row tile
101.485, both 103.897. Expect .205 ms across 31 mixed layers
from the single 16-row tile, near the previous .2–.3 ms estimate.
Queue paired 149 KiB test with the selected split expansion.
The queued layer job 1797646036 took the prior commit immediately
before 150c04e8f2 landed. Keep the numbers separate and repeat
with the active profile.

02:08 UTC. Eval wall time accounting, estimate .14 h CPU
development and .06 h board for B2/4/8 combined. The two
prescribed seeded batches leave intermediate occupancy
unmatched against the device. Use the same physical decode
traces at 4096 and 32768 and additionally 65536 for these
three buckets. Pair these with the unmarked prescribed B1
and B16 measurements. Differences in context, active expert
unions, inactive rows and asynchronous dispatch make this
a host gap estimate, with signed residuals.

02:10 UTC. 1797646036 061c5cfc34, 100 s. Prior controls
all 504 layer points passed, minimum PCC .9998723 and maximum
relative residual error 1.41345%. Repeat on selected prefix32.
Interval measurement and accounting changes .022 h through
285+7 CPU tests. With B1/B16 only, 18066/47759 GPQA steady
intervals matched, −.164 ms estimated gap. SWE 29820/40661
and +.222 ms. Dispatch time share from prompt calls .20%
and 6.88%. Use the unmarked passes of timing pairs to avoid
including the cycle-counter overhead. These are preliminary
controls until the missing buckets are measured.

02:12 UTC. 150c04e8f2 1797646136, 54 s. Selected prefix32,
early TP 5 and split expansion 16 reproduce 1797643714
bitwise across all 1920 teacher logits vectors. Agent mean
KL .002318, p95 .006983 and top-1 99.22%. 1797646190,
~100 s, cold 128/4096/32768 46.849/419.607/3665.403 ms,
FPU 5.22/18.97/17.64%. Three cold outputs and all eight
extension route tensors exactly match 1797643955.

02:12 UTC. Estimate .30 h, .145 agent h to design and
test B16 DSA projection tile height 16. Keep K order,
use 4/6/8 blocks of 32 tiles in the weight FIFO. At
59.375 GB/s/bank with two tags per reader, model predicts
control 59.61 µs (observed 59.44 max). At 2/3 cost per
pair of T8 slices expect 3.21/9.84/10.16 µs saved per
layer, before contention. ASan/UBSan confirmed product,
packet and row order. 286+7 CPU checks. Budget .10 h
to check on device including paired replay if it gains.

02:14 UTC. 1797646248 route replay and 1797646281 served
sweep, d051d0b671, 33+163 s. Relative to 1797644100, B1
TTFT changed by −.603/−3.332/−36.640 ms at 128/4096/32768
and B16 by +2.171/−34.536/−321.270 ms. B16 short decode
51.303→51.763 t/s/user. B1 short 161.462→161.523. Keep the
new schedules. The four most recent standard checks match
all 61 worker parameters. No host sampling.

### HTTP job 1797646281-d051d0b671

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 50.720 | 25.990 | 51.24% | 6.1911 | 4.5084 | 72.82% | 161.523 | 161.523 | 152.916 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 259.717 | 44.088 | 16.98% | 6.3152 | 4.5473 | 72.01% | 158.349 | 158.349 | 120.543 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 422.801 | 84.171 | 19.91% | 6.3227 | 4.5555 | 72.05% | 158.159 | 158.159 | 104.415 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 861.515 | 164.506 | 19.09% | 6.3505 | 4.5719 | 71.99% | 157.468 | 157.468 | 76.734 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3666.256 | 651.260 | 17.76% | 6.5109 | 4.6702 | 71.73% | 153.590 | 153.590 | 28.487 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 269.638 | 20.388 | 7.56% | 19.3189 | 12.3560 | 63.96% | 51.763 | 827.947 | 751.815 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 5188.754 | 676.228 | 13.03% | 32.7435 | 7.9577 | 24.30% | 30.540 | 177.509 | 172.414 | 0/367 | 0/16 |
| 16 | 32768 | 128 | 1 | 37575.912 | 5494.796 | 14.62% | 30.1344 | 4.6705 | 15.50% | 33.185 | 29.616 | 28.321 | 0/2032 | 0/16 |

T128 expert unions across layers were 6689, 6475, 6496.
The 128/128 point meets **COMPLETE**, with 85.87% of the BF16 decode ceiling (188.095 tokens/s) and 0.597× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11469, 11479, 11558.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797646281-d051d0b671.
Preemptions 0, recomputed prompt tokens 0.

02:14 UTC. Budget .04 h to expose the 100k/59k overlap
(1797644313, 55.9 µs gain at depth 4). Candidate is opt-in
pending the unmarked sweep and HTTP checks. Launch,
recording, round-trip and negative tests .009 h. 287+7
CPU tests passed.

02:15 UTC. 1797646444 c0569c3cc1, 51 s. Streaming,
visible answer, tool invocation and JSON probes passed.
Host sampling 115/345 across deliberately mixed controls.
Allow .03 h board to check 32-row TP and 16-row weighted
release on T128. See [pipeline](tt/moe/prompt/pipeline.md)
for bounds 65–82 µs/layer plus ~25 µs from deeper DMA,
host work .18 h of .20–.30 estimated within .5 h study.
ASan and UBSan, 64 arrival schedules and three plane modes
passed locally as well as 287+7 CPU regressions.

02:16 UTC. Final host verification of TP publishers .01 h.
Share one trial table with full-model replay, .03 h estimate,
.009 h initial work, 287+7 CPU checks. Include all twelve variants
in the 28-layer comparison to expose expert-load sensitivity.
Layer 5 is unusually heavily loaded. Estimate 12 × 11 paired
timings in 28 layers with 13 ms/schedule setup per layer, ~.04 h
including trace construction and loading. 1797646496 first
control 6.4624 ms, four-block variant 100k/57k at 6.3918 ms.

02:17 UTC. At six blocks and delay 100k, advancing the
gate and latent read 59→56→54k saved 44.6 then 12.1 µs.
Both planes leave <17 KiB/shard, too little for another
paired block. Try 46–52k and 96–100k, expecting up to
8k × 6.05 ns/cycle = 48.4 µs per step if that slope
continues. Anticipate regression once the new requests
impede the prior program. .02 h estimate implementation,
.005 h initial changes through 287+7 CPU checks, .05 h
estimate board. In parallel allow .40 agent h for a
new exact attention study targeting >1.5 µs/query.

GPQA-198 planning. The ≥50% trigger has been met.
512 resamples of GPQA-10 1797644400 with HTTP 1797646281
steady intervals give median 1.06 h, p10–90 .96–1.16 h.
Median peak 377227, p90 433697 tokens within 589312.
A 592 s underfilled tail and 24.68 s prefill are included.
Reserve 4 h given the variance in answer lengths and
additional board setup. Cost of projection .003 h.

02:18 UTC. 1797646496 78b66af8d6, 187 s (.052 h).
All 72 token, logit and expert route comparisons exact
(B1, 262144 logits, 16800 expert IDs per case). Sampled
controls 6.4624 and 6.4600 ms. At four blocks, 100/59,
100/57, 103/58 and 106/58 thousand cycles, 6.4134, 6.3918,
6.4004 and 6.4092 ms. Six at 100/59, 100/56, 100/54, 102/56,
104/56, 104/54 and 106/56, 6.4278, 6.3832, 6.3711, 6.3979,
6.4200, 6.4033 and 6.4489. Select six at 100/54, 90.1 µs
improvement vs mean control, 38.4 µs better than 4 at 100/59
within the 20–50 µs estimate. Forward 6.3471. Integration
.01 h estimate and .004 h through 287+7 CPU tests. Allow
.09 h for accuracy and HTTP before relying on it.

02:19 UTC. 1797646683 505076a1b7, 22 s. T384 adjacent DSA
projections in µs. Controls 609.516/609.393, all 12 rank
tensors restored. W1/W2/both when eliminating most reads
571.501/542.691/530.366, activation copies 572.651/564.105/
547.522, all but the first K block 618.151/600.155/612.713,
all three omissions 470.919/509.257/406.418. Compute-only
savings are negligible. The combined effects are nonadditive.
Bound W2 read reduction at 66.76 µs/pair × 576 = 38.45 ms
at 32K. Test existing retained W2 under four-scatter, .01 h.
Timing implementation and board check within .12+.025 h.

02:19 UTC. 1797646705 505076a1b7, 68 s. Releasing W1 at
40 blocks left with W2 on retired relays. Exact projections,
gross savings 1.763/1.654/1.532/1.560 µs per query at 32768,
262144, 811008, 1044480. Just below the 1.60 threshold at
long prefixes. Try 16, .02 h device. If interference scales
with lead this recovers .203/.178 µs, but leaves ~2.04 µs
for W1 at selection (1.55–2.58 µs measured before KV).

02:21 UTC. In 1797646773 1fcd34ab94, 89 s, skewing the relay
reduces 811008-prefix mean 13.777→13.424 µs/query, index
9.788→9.422, stream 6.395→6.000 and issue 1.776→1.155 on
eight captures. Meets .3 estimate. Repeat on 35 windows
and seven complete caches before enabling.

B1 DSA overlaps. Each of eight attention layers precedes an
expert. The 110 workers less 24 projections, 2 normalization,
64 scan, one leader and one optional fabric endpoint leave 18
free. Move 40 × 80 × 2048 bytes (12.8 µs peak) per expert
into the previous 115 µs attention block. Target 4–8 µs
per pair after contention, 32–64 µs per step. Both NoCs
transfer at most two columns apiece from private CBs to
the existing pinned expert workspace. The chip-wide limit
on static CBs is unaffected if 4 × 80 × 2048 bytes fit.
Only delay the start of these independent reads, and rely
on program completion for readiness. Budget .12 h engineering
and .05 h for a full paired replay.

02:22 UTC. B1 attention to expert relay implementation and
287+7 CPU checks .019 h. Share the two-NoC dispatcher with
the batch trial. Its host checks cover all spare worker counts
10–64, both NoCs, with unique destinations and full coverage.
Try 48k–88k delays at 80 pages plus 64k and 80k at 64 pages.

1797646862 fe22798253, 70 s. T4096 join64-late 7716.113
and 7542.074 µs vs prefix64 7785.024 and 7552.650 on L5
and L27. Marginal gains 68.9/10.6 µs, below idealized
contention model. Project 1.11 ms at 4096 across all
experts. Compare all layers before selecting, .04 h device.

02:24 UTC. 1797646932 fe22798253 at 1M, 74 s, 8.2730 ms
sampled vs 8.4510 earlier. Stages updated above with guard
size and exact-position timing. Refresh .011 h of .02 h.
Largest gap 1.26816 ms in DSA. 1797647006 a2a3fa7cea, 35 s,
exact across all 20 comparisons. T4096 GDP layer 2 wave64
3759.152 µs, rolling 3722.602, mixing 3723.959, joint
3752.734. Expect ~1.1 ms over 31 layers for either change
alone. Measure both against wave64, .04 h device together.

The [sparse table trial](tt/dsa/prefill/MULTICAST.md) reduces
initial scanner mapping traffic 9.74→.15 MB per chip at
811008 with an estimated .29–.43 µs/query saving. .11 h
agent time vs .12 h estimate, .08 h device budget.
287+7 CPU checks passed. Compare against skewed full reads.

02:25 UTC. The full-file formatter twice deindented an
unrelated pilot call while the repository hook restored
the original indentation. Keep the hook's result. Split the
sparse-read fallback out of an if crossing a preprocessor
boundary. No device execution between these edits.
1797647042 a2a3fa7cea, 87 s. Eight 811008 replays with
parallel refinement and shortlisting show 13.364 vs
13.777 µs/query, index 9.339 vs 9.788, scan 7.845 vs 7.847.
Expect an additional .35 µs/query from relay skew if
independent. Budget .03 h replay plus .03 h window tests.

02:26 UTC. First long GPQA run queued after the release
checks. Keep the current standard defaults stable for this
evaluation. Earlier changes and opt-in trials will be tested
in the next cohort. Timing estimate .96–1.16 h above.
SWE-100 projection at 12 workers, 32 consumed-first snapshots,
983040 KV, nominal/1.25×/1.5× prompt lengths 1.765/1.921/
2.942 h. Peak estimates 824352/1026981/1237943 tokens.
Based on SWE-short 1797644933 and step samples from that run,
1797646281 and 1797644400. The latest standard extension test
uses a 28672 prefix for a full legal bucket so it cannot supply
an exact 32768 baseline. Use the older 1797617933 and 1797603646
extension timings in this forecast. Allow at least 4 h and
additional verifier time. Projection .01 h, .02 h planned.
Before SWE-100 allow .2 h for saved-turn replay, stagger
and teacher checks with the selected B1 staging.

02:28 UTC. 1797647129 a2a3fa7cea, 102 s. All 18 paired
comparisons exact. B16 at 32768, GDP average µs and sampled
step ms for row12 102.18/20.4812, ring 101.83/20.4913,
tall 95.96/20.2911, tall with ring 100.11/20.4332.
Candidate tall saves .1901 ms vs .205 projection. Check
in HTTP and accuracy after this evaluation cohort.

Million B1 TP selector plan, .12 h host and .05 h device.
1797643341 warm8 used 17.99 µs reaching the last TP peer.
Existing sender gathers 4 × 256 B 16 times, each with a
round-trip barrier. At 300–550 cycles apiece this costs
3.56–6.52 µs. Assemble the existing 16 KiB by absolute
shortlist offset on the sender as workers complete the
local reduction. The ready semaphore already requires all
64 local workers. Only the final merge consumes a gather
row, so skip local gather credits in that arm. Retain the
original source until both directions finish. Separately
measure releasing all 16 local packets together. Expect
4–9 µs/layer (32–72 µs over 8 layers).

02:30 UTC. 1797647324 47a3c855e2 B2 auxiliary host gap
timing stopped at reserve_mixed during construction because
I passed active rows as total worker capacity. Drivers closed
cleanly. The serving worker always has 16 slots. Keep that
capacity in the auxiliary benchmark and seed KV for the
measured rows. Keep the arena check unchanged. Estimate .02 h
to fix, .08 h to rerun. 1797647231 same revision, 92 s, all
504 layer checks passed, minimum PCC .9998723, maximum relative
residual error 1.41345%, outputs equal across four chips.

02:31 UTC. 1797647389 and 1797647409 47a3c855e2 (20+21 s)
had the same worker-capacity error before the corrected
commit 665d4ae4c6. All three requeued, initial fix .009 h.
Direct shortlist transfer implemented in .031 h through
mocked sender verification. All 4096 partitions per mode,
including each possible single worker owning 2048, passed
ASan/UBSan on address arithmetic, complete single ownership,
32-bit slot alignment, source bounds, rank routing, both
broadcast and local release. The local wave writes into
16 distinct CB slots. Even the one-worker extreme is
exactly 16384 B, within a single burst. Each writer drains
before signaling TP_READY. The final gather still waits for
32 positions. The TP path omits one local prefix credit
epoch since it has no initial gather. Check via paired full
replay before retaining. SWE-100 queue follows conversation
checks and the intermediate profile reruns.

02:34 UTC. 1797647431 47a3c855e2 (55 s) and 1797647486
d1b8a33272 (105 s), 4096/32768 sampled on the release.
B1 6.2186/6.3668, B16 20.1622/20.9528 ms. B1 vs 1797643792
at 32768 improves 95.9 µs. GDP time 2128→1952 µs although
expert time rises 2506→2584. B16 improves 192 µs vs the
earlier 117 and 149 KiB transition's 1797643848. Attribute
useful staged weights to the fetching programs, including
shadow precision, column rotation and the 5 extra protected
layers at 1M. Total unchanged, standard B1 net shift 11.56 µs
from expert to GDP, 1M 55.21 µs. CPU estimate .05 h, elapsed
.035 h including report refresh, 288+7 checks. Separate studies
of B16 timing .50 agent h, T4096 W2/TP .60 agent h in progress.

1797647591 d1b8a33272 31 s. B16 DSA T16 at depths 4/6/8
saves 6.72/4.94/7.31 µs on L5 at 32768, 4.75/3.52/7.93
at 4096, 7.86/6.15/5.82 at 511. All 12 cache checks passed.
At depth 8 W2 math 9.25→4.80 µs and median normalized W1
math 20.62→10.60 µs, but W1 completion 59.12→58.81.
Check all 8 layers, estimated .058 ms saved at depth 8.

02:37 UTC. T128 expert output, 1797647622 d1b8a33272
25 s, exact on 26 comparisons. L5/27 full64_late2
1688.920/1046.043 vs tail16-deep 1567.628/959.505 µs.
Estimated 2.3 ms saved. At the same commit 1797647647
143 s, total of 28 trace times 35.731→33.221 ms for
tail16-deep, 33.160 for tail16-third with all 28 ahead.
Try tail16-third in the next full release comparison.
T128 GDP .40 h estimated. Of 361 µs for mixed (1797633297)
W1 takes 99, another 42 until W2 starts. Two bank passes
at peak 88.32 µs. Keeping all 384 low tiles, i.e. 417792 B
in shared-format L1, saves 19.58 µs of bank time at peak
but does not reduce the 72.8 µs math bound. Look for
10–20 µs/layer including earlier prefetch across 64 rows.
T4096 MoE sender diagnostics opt-in, .12 agent h to date
including host tests, allow .04 h device. Measure which
of heartbeat, credit and waiting for the next W2 rows can
explain the gap before committing to scheduling changes.

02:38 UTC. T128 GDP trial codes 32–34 reuse 32 low slices
and prefetch 0–2 X slices. Enter the second panel only after
32 helper arrivals in each of the first two bytes. Keep the
8-slot reader on protected layers. Also probe bits 58 and 62
from longer scan trials since the 42 µs first panel wait can
absorb savings on W1. Expect up to 5 µs preparation gain given
the prior 90.68 vs 96.51 µs scan window. Corrected bank saving
to 3 × 384 × 1088 / 64000 = 19.58 µs. Implementation and
analysis about .038 agent h, allow .05 h for the paired job.

02:42 UTC. B1 32768 timing offsets 1797647790 6f14f0dc96
120 s, exact all. Control/repeat 6.4585/6.4664 ms, (100,54)
6.3660. At 100/52–46 measured 6.3910/6.6254/6.6695/6.6778.
98/54–50 6.3646/6.3946/6.6187, 96/52–50 6.4038/6.6265 and
102/52 6.4057. Keep 100/54. Accuracy 1797647910 6b9712ce20
53 s, all four saved arrays identical to 1797646136. Short
and suffix, long and agent p95 .005041/.004124/.006021/.006983.

Model-only admission trial. Estimate .08 h design plus .09 h
HTTP. At 1797646281 the active reply pauses through seven
later prompt chunks at B16 32768 with 128 outputs. Median B1
step 6.401 ms. For an already started partial prompt the
remaining token count divided by 4096 rounded up gives a
lower bound on remaining prompt iterations. Multiply by 16
to bound the decode work ahead of prompt completion. When
a lone response has that many or fewer tokens left and fits
in 96 steps (about 615 ms), give it those steps together.
Count already issued work against the allowance, deduct
async placeholders and preserve plugin handoff and progress
on empty steps. The existing scheduler subclass selection
allows this in the model without changing the plugin.
serving/interleave.py --finish-burst predicts 33.24→75.95
tokens/s/user, 41.08→38.93 s mean completion, 37.26 s TTFT
and 71.67 s total unchanged. Same throughput at 512 and
2048 outputs and at 4096 inputs. By contrast a fixed 32
steps extends mean T4096/128 TTFT 5.19→6.29 s. CPU time
.055 h including forecasts, 292+7 checks passed. Opt-in only.

02:43 UTC. Six-block update, routes 1797647964 (32 s) and HTTP
1797647996 (165 s) 6b9712ce20. Single-user 128/2048/4096/8192/32768
decode improves 6.191→6.133/6.315→6.239/6.323→6.247/6.351→6.274/
6.511→6.417 ms against 1797646281. B16 128/4096/32768
19.319→19.351/32.743→32.646/30.134→30.026. No preemptions,
no recomputed prompts. Keep six. Strict release audit found
1797646190 has a different NEMO_STAGE_INPUT (the B1 decode
setting). Keep those prompt numbers labeled until the identical
worker configuration completes. Review .02 h.

1797648161 10602953fa 20 s exact at 15 DSA endpoints and
3 KV comparisons, retained down rows 2.112/3.356/4.397 µs
at prefixes 0/12288/28672 vs 2.272/4.559 at 0/28672 in
1797646683. Implied saving 42 ms at T32768. Check all lengths
before adopting.

B16 shared W2 depth small trial. 1797640534 shared reads
8.91 MB with 31–32 µs slack, estimate 13.82–15.24 µs/layer
or .387–.427 ms/step at B16 C32768 before gate contention.
CPU .189 agent h vs .50 estimate. 864 rank descriptors,
54 static layouts, 1728 sanitizer schedules, 5557248 ordered
products, 702848 B high water with markers. Isolated .02 and
paired .04 h planned. Parallel DSA score FIFO feasibility
.356 h vs .40 including sparse table. Allow .38 h for
PACK probe, predicted 0.94–1.15 µs/query with deeper FIFO
and faster issue if 480–540 cycles/page at P811008.

02:47 UTC. Tail-six 16 1797648181 at 10602953fa (55 s)
gross 1.658/1.705/1.677 µs at P262144/811008/1044480 and
all reference comparisons exact. Meets the integration gate.
Estimate 1.3 agent h to wire the rolling projections.
Relay skew 1797648237 892d155bf1 (83 s) 35 endpoints and
7 cache pairs exact but +.072/.067/.058/.049/.101/.145/.226
µs vs 1797640911 across increasing prefixes. Hold for
real-capture and combination checks, do not enable from
the first index-only gain. Isolated PACK blend engineering
.14 h vs .22–.35 estimate. Synthetic -O3 builds, 14 mocks,
70 rejected corruptions and 320 ownership schedules pass.
A diagnostic -Os non-LTO build failed at the existing LLK
datacopy in the control. Use the standard JIT for device
probe, budget .03 h. B1 DSA decode study next .55 agent h
and .025 h device to capture index timing at 4K/32K.

1797648320 892d155bf1, 99 s. T4096 28-layer sum in ms
213.946 reader plus gains and direct expansion. Join,
join64, join_late, join64_late 212.582/211.960/212.621/
211.855. Join64 late beats this control on 24 layers, only
.657 ms ahead of separately timed prefix32 212.512.
Use the same control in a later timing before replacing it.

SWE-100 queued at 02:45 after release session checks. At
02:44 matched all 26 environment and 100 instance IDs with
the frozen image manifest. Docker 29.2.0, one bridge, 1.2 TiB
free and 93 GiB available RAM for 12 concurrent agents.
Image summary suite passed 5 tests. Check .02 agent h.

02:49 UTC. 1797648419 892d155bf1 99 s, stage 80 expert
pages per reader during sparse attention, B1 C32768. 54
exact route/logit/token comparisons. Sampled ms control
6.3686, repeat 6.3690, times at 48/56/64/72/80/88k cycles
6.3024/6.3105/6.3176/6.3033/6.3173/6.3151. 64 pages
6.3529/6.3482 at 64/80k. Best vs control 66 µs vs expected
32–64. Attention 114.74→135.61 µs while all experts average
92.31→85.17 µs, GDP 61.02→59.97. Net improvement and
need for unmarked validation. Earlier launch could avoid
about 2 µs of final KV conflict per sparse layer (16 µs total)
but also contend with key fetch. Allow .05 h to compare.
Paired down timing test for all four standard physical
prompt sizes, .04 h board. Both implemented with 293+7 CPU
checks in .02 h vs .05 budget. T4096 W2 overlap study
.35 agent h actual vs .60. Updated estimate .14–.35 ms per
layer at 1 µs faster per group and 10 µs per TP interval
depending on helper contention. Sender measurements pending.

GPQA-198 job 1797648519 started 02:48:39 UTC at 111915076a.

### Prompt residuals in registers, 02:49 UTC

Earlier combined mix removed 283/285 µs of normalization at
T4096 in 1797643266, but added 193/168 µs of planner cost on
L5/27. Both layers together lost .533 ms over 213.604 ms
end to end in 1797643490. Try keeping the work on the original
24 helpers per side, at most 171 rows each. Mode 1 eliminates
one 4096-byte tile round trip per row, equivalent to 32.4 µs
of traffic at 43.2 GB/s. Mode 2 removes four such round trips
and associated register waits (129.7 µs of traffic). Expect
50–180 µs shorter normalization, with possible regression
in the gate if full register synchronization hurts it.
Estimated .18 h, actual .12 h plus .04 h projected device.
All nine processor/variant cross-compiles passed. Host
arithmetic under ASan/UBSan matched 1,048,576 comparisons.
199 prior descriptor snapshots unchanged, 24 additional
layouts checked, 293+7 tests passed. Preserve FP32 reciprocal,
round each square before addition and measure each side alone
before combining.

Long seeded KV caution from the CPU index replay (.work/b1-index-next).
For 128 queries against the 512 repeated noisy keys, on average
1920 of 2048 winners hit the busiest bank vs 275 for 811008
real keys. At 64 GB/s per bank for 1024 bytes per winner this
amounts to a 30.72 vs 4.4 µs single-bank lower bound. Keep the
seeded benchmark unchanged and compare to real served prompts.

### Expert output and TP overlap, 02:57 UTC

Bound and agent hours above. Integration estimate .025 h,
actual .012 h. Allow .04 board h for a marked comparison
using prefix32 and the production reciprocal. Keep the
scatter in flight during the next gather, separate the
tilizer notification from the latent slot credit, and
announce the midpoint barrier 8 or 16 rows early. Both
cross-rank waits and all slot credits remain mandatory.
Sem7 is initialized by the program. No remote signal can
reach it until all ranks have sent the initial heartbeat
on the persistent word. Host integration reran all 199
prior schedules, 209760 dependency events and eight
asymmetric rank simulations. 499 arrivals before local
initialization touched only the persistent word. Both
links and four ranks passed the three sender chunk sizes
in the C++ harness. 593 group counts × 24 worker slots
checked under each scatter policy. 293+7 unit tests pass.

### Long decode stripe balance, 02:58 UTC

The real 1M warm8 scan spread was 36.73 µs. Five measured
classes separate worker start time and NoC/VC cost. Replay
of the second eight samples and warm4/warm12 jobs after
fitting the first eight predicts a 212.91→199.75 µs latest
finish, up to .105 ms per step. Compare 75% and 100% of
the page shift with matched control and repeat. The order
of keys is preserved and each rank with fewer than 131072
keys retains the old split. Largest bitmap fits the existing
32 KiB KV staging. Host verification checked 94,471,168
stripe-depth combinations per schedule and replayed
46,520,327 scores, 516,096 local pairs and 129,024 merged
indices per mode including ties, concentrated winners and
partial pages. 294+7 unit checks pass. CPU investigation
.18 h against .55 planned including short contexts, another
.01 h for integration against .025 h, board estimate .02 h.

### Long attention cutoffs, 02:59–03:05 UTC

Estimate .08 h for modelling and .15 h for implementation,
actual .067 and .043 h. 1797647042 spent 9.339 µs/query
through the index, 1.156 applying attention and .248 returning
it. Last scan worker charged .697 to cutoff, with additional
skew appearing as ring waits on other workers. Approximate
FP32 scoring on 128 queries per layer in 1797603235 estimates
2089/2465/8751 scores on the busiest mover at 8192, 32768
and 81920 keys. The .work/cutquant event model charges
695 cycles per page, 21 cycles per key and a 24500 cycle
histogram setup per mover. Dropping those exchanges costs
.123/.231/1.255 µs/query due to extra candidates. Moving to
one early exchange at 12288 costs .222. Omitting final
contributions from shard five or both four and five costs
.364/1.104. All six options lose across two score speeds
and three candidate service rates. Offloading the last
shard's four histograms to the four reducers at the final
checkpoint saves .067–.116 before synchronization variance
and conflicts with remote readout. Keep all three exchanges.

Instead use two counters per bin in the upper half of each
row. Clear the scratch by local NoC. Fold each sign into
512 buckets and expand into the original 2048 fine and
32 coarse counts. Any score outside the two intervals forces
a full recount with the original saturating code. The pilot
and the number, order and payloads of exchanges stay fixed.
Blackhole assembly for four entries drops from 58 to 54
instructions, avoiding four range branches and separating
loads from dependent increments. At 2–6 cycles per entry
plus 1–2k cycles of reduced clear work per row, estimate
.06–.15 µs/query if not hidden. Board allowance .03 h
for eight layers. 32768 histograms with 74575869 scores
matched byte for byte including saturation under ASan and
UBSan. Six simulated cooperating workers retained all
thresholds, score lists and selected indices across 110 cases,
3003520 pages. 294+7 CPU tests passed.

### Rolling million-token projections, 03:06 UTC

The [long-attention notes](tt/dsa/prefill/MULTICAST.md)
give the bounds and conditions. Start W1 on the six spare
workers 16 blocks before end of scan, then W2 on the six
retiring relay workers. Keep projected and mixed pairs in
distinct buffers. Shared preparation and TP exit reuse a
single partial in order. On the two long prefixes the
projection estimates range from 1.11–2.02 ms saved per
4096-row DSA layer. The 262144 point could lose .54 ms.
288 mocked schedules covering 10080 rank descriptors and
1536 C++ relay replays with UBSan passed. Agent .27 h vs
.65–1.0 estimated. Integration .006 h vs .025 h. 294+7 CPU
tests passed. Allow .04 h board for checks with partial
lengths, NaN scratch and both caches. Also compare each
with the ordinary adjacent-window control in the same trace
session. Use absolute paths to the external oracle.

### Preload attention W1 on the previous GDP, 03:06 UTC

B1 32768. In 1797647431 median GDP W1 is 36.98 µs in a
59.52 µs interval. Use spare workers for 44 × 64-tile shards
(5.77 MB per rank) starting 48/52/56k cycles in. At
475 GB/s plus 1 µs setup expect completion at 52.76 µs for
52k and the heaviest W1 bank floor to fall 31.81→19.52 µs.
Alternative 56 shards, 7.34 MB, finish 56.42 with a 15.36 µs
bank floor. After 6.07 µs of residual NoC budget expect 6–12
µs per attention layer before GDP contention. Program order
ensures completion. On the overlapping expert→GDP edges the
32 live input shards are excluded. For this test reject
overlap with attention→expert staging because 21–30 output
shards can alias the attention input. Of the .55 h total
estimated study, .33 h elapsed through this patch. Integration
.004 h vs .025 h, .04 h board estimated. Synthetic descriptors
covered 24 edges, including 21 with previous shared workers.
ASan and UBSan covered 18432 producer bursts, 7272 consumer
chunks and 9216 peer reads. 296+7 CPU tests passed.

### GPQA-198 timeout and anomaly check, 03:07 UTC

Read-only spot check, .02 h estimated, .032 h actual. At
03:07:45 UTC 63 complete with normal stops (subject to
completion-order bias). Two ordinary wrong answers, Physics
5392 tokens and Chemistry 35705. One repeated 24-word
passage flag in recDDxpS9s8cwkqfq Chemistry 18907, correct
309-character final. The last 512 words had 489 unique
24-grams, and 61 of 124 normalized characters in the most
repeated passage match a contiguous span of the prompt.
No terminal loop. Two active streams over 56k tokens showed
all 489 last-window grams distinct too. Minimum completed
throughput 48.303 t/s implies 1357 s at cap against 1800 s
timeout. 16 active streams at 03:08:35, 282348 SSE chunks
(~48% of KV capacity before accounting for prompts, padding
and non-token chunks). A scratch JSON inspection using
splitlines split U+2028 within a string. Confirmed the
tracked analyzers read physical lines and parsed every task.

### Replicate T4096 shortcut stripes, 03:09 UTC

Matched prefix32 controls in 1797645626 show 570–581 µs
of planner stalls after the ~315 µs first gate interval.
Allow .31 ms/layer of potential improvement, conditional on
the front end remaining on the critical path. Early panels
hold 128 rows. On each of 16 stripes a distinct W2 replica
serves 12 of 24 latent readers, optionally also 4 of 16
gate readers. The 11×10 placement heuristic lowers directed
hop counts 5388→3514 including writes, and 16.4% for
the gate. Contention and timing have to be measured. In
particular, compare prefix32 with front-control to quantify
the timestamps in otherwise idle stall words. Agent .33 h
vs .5 h expected to integration, .006 h integration vs .02 h,
.05 h board forecast. Checked 271 unchanged configurations,
151 placements, nine ASan/UBSan host C++ replays with
15 schedules each. Maximum 747648 B with profiling,
747520 without. 296+7 tests pass.

### Reconstruct expert scale headers, 03:10 UTC

Each 896-byte pair includes two sets of 64 shared exponent
bytes. The low exponent is exactly three less than the high,
and in each operand two 16-byte scale groups are repeated
across the left and right faces. The CPU cache traversal
(.work/exps/verify.cpp) compared each byte and both packed
arithmetic directions on all 88080384 tiles in 448 original
bank files, completed at 03:11:51. All matched. 832 bytes
would save 7.14% on the routed planes, 0.670 ms of peak
time at 124.67 active experts on each of 28 layers. The
price is issuing one 256 or 512 byte packet per tile on the
abbreviated plane and restoring 16 header words from eight
loads plus eight packed adds per tile. At 32 instructions
per tile, 24–32 tiles cost at least .57–.76 µs per miss
per reader vs 2.688 µs per full expert at peak. Compare
pipelining and which header to omit. No change to packing,
B1 or prompts. .05 h study estimated, .021 h actual.

### Paired B1 lookahead, 03:11 UTC

Control, sparse alone, projection alone and three combinations.
To avoid overwriting live W1 source shards, each input reader
sends one release per distinct aliased relay after draining
all tags. Relay writers wait only on ports that actually
overwrite an input, using private scratch for preceding reads.
No reader waits on a relay. At most three extra increments
per reader (about .05 µs at 20 cycles each). Hope to retain
the prior 66 µs gain plus 48–96 µs from earlier projection.
Agent .09 h vs .22 h, integration .008 vs .03 h, device
estimate .04 h. Host replay covered 96 descriptors, 9888
subsets, 384 C++ launches with sanitizers and 9216 handoffs.
Also split the new front-only profiling flag on shared_io.cpp
from the expert flag because the same translation includes
both bodies. Corrected before any board execution. 297+7
host tests pass.

03:12 UTC. First GPQA length stop rec5rjeLsEq5Fg7Oj, 65536
generated tokens with no final answer. 38091 words and no
24-word sequence occurring three times. A visible output cap
miss, scored wrong. Retain the predeclared limit.

03:12 UTC. Estimate .18 h to build paired isolated schedules
and .15 h host verification. Target .2–.5 ms across the 28
B16 experts if sufficient reader slack, .04 h board.

03:14 UTC. Expert scale trial, .014 h implementation plus
.021 h host validation against .18 and .15 h estimated.
At each cache miss, transfer one stream in full and issue
fixed-stride packet reads skipping the other stream's header.
Fill that header after the barrier before credit. With
tags, issue the next request first. CPU ASan and UBSan
replayed the reader with out-of-order return within each
tag, 224 batch routing matrices from 1797647486 plus four
high-reuse cases. Both planes were byte-identical at every
publication (145920 W1 and 109440 W2 per setting). W1
payload 1689612288→1568925696 B, packets 471432→1964300.
W2 1718857728→1596082176 B, 479592→1978317 or 2038266.
297+7 tests, checking all eight isolated B16 plans including
release and repeat via the host parser separately.

Final correction to preceding estimates. Paired handoff
investigation .135 h including 4096 randomized layouts,
61314 relays and 407600 signal subsets. Shortcut replica
agent .39 h total, serialized destination floor 619 µs vs
874 original source, revised target .10–.20 ms through
planner. Timing notes in .work/moe-front4096/STUDY.md.

### GDP workers prepare B16 router rows

Study 03:17:58–03:19:08 UTC (0.12 h estimated, 0.020 h used).
In 1797640534 the last route timeline shows 21.77 µs to normalized
shortcuts, 55.63 to both projections, 73.01 to selection. Gate traffic
finishes the two input stripes at 45.55. Over the 20 GDP→expert edges,
hiding normalization alone bounds a 0.435 ms gain. Hiding also the
transposes could save up to 0.911 ms before the remaining reads. Gate
activation pulls of 192 KiB/worker need at least 4.55 µs per 43.2 GB/s
endpoint. DRAM contention from ahead-of-time weights slowed B16 in
1797637751. Try only L1 activation preparation plus 8 × 6 KiB gamma
per edge (<0.1 µs peak DRAM). Eight otherwise unused workers handle two
rows each. For the tiled case each issues 1,152 short writes. Even at
40 cycles/issue this adds 34 µs to two ~22 µs normalizations, within the
~100 µs predecessor. Estimate 0.5 h development, 0.2–0.5 ms net per
step if peer traffic leaves GDP and shared FFN timing intact. Require
paired route and sampled ID equality and count the predecessor cost.

Development 03:19:08–03:20:54 UTC (0.030 h actual). Host replay
checked all 9,216 unique 32-byte writes, then 196,608 bytes on each of
16 gate destinations and 98,304 on each of 24 latent destinations in
exact legacy face order. CPU suites 297 + 7 pass. The experiment
preserves the original bias and inactive-row handling, router join,
top-ten, and split streams. Awaiting paired device replay.

### T384 DSA index distribution

1797637019 and 1797642290 put the paired score consumers near
316–321 µs per 16,384 keys versus a 48.55 µs HiFi4 product floor.
Try four consumers. Move two rows to PACK and UNPACK one page behind
and hold their source ring via an aliased credit queue. No extra tile
storage. Bound 158 µs/window at fixed per-key mover cost. Expect
50–130 µs on late windows or 16–42 ms per cold 32K prompt.
Combined DSA work estimated 0.7–1.2 agent h. The index path took 0.24
agent h and 0.005 h integration. The CPU FIFO mock matched all
35,515,768 scores under UBSan, with equal histogram and ring state.
MATH binaries matched. Require exact device transport before window
timing. Details in tt/dsa/prefill/MULTICAST.md.

03:24 UTC. Mid-eval review and floor audit, estimated .08 h,
actual .033 h. At 103/198 two capped chemistry answers had
no final response and no duplicate 24-word subsequences.
Two repeated passage flags both answered correctly. The second
(recYA3LPsCvF1fTMI) quotes the question, with all 489 trailing
24-grams unique. Count both cap misses as wrong.

The T32768 projection, recurrence and expert gaps in 1797646190
are 0.867, 0.731 and 1.368 s for DSA, GDP and MoE respectively.
Investigate when the MoE W2 lane order delays output. The 4096
FP32 lists average 1535 groups, 520 local parity-slot hits,
~2.73 ms of expert weight transfers at peak DRAM, ~2.34 ms
busiest-lane FPU floor. Measured cadence near 9.3 µs/group
puts 512 groups at 4.76 ms ignoring startup and tail. Another
1 µs/group saves at most .512 ms per layer and only .106 ms
in the calibrated replay with fixed panel timing. Test if smaller
early lookahead and a wider middle can advance critical panels.
Estimate .15 h host study. Require net release gains, including
the effect of lost cache hits on per-group cadence.

03:25 UTC. Route ordering study .15 h estimated, .025 h actual.
Calibrated panel replay on the 28 FP32 lists reproduces the control
at 519.8 parity hits/layer. Opening the last 64 records to reuse
increases hits to 610.6 but delays panel 26 by 21.46 groups and
the modeled completion by 26.1 µs. At lookahead 128 this becomes
684.6 hits and 90.6 µs slower. A different limit keeps the next
candidate within 96, caps the pending displacement at 32 records
and contracts it as the actual backlog divided by 4 or 5 with an
8-record tail. Predictions 563.1/547.7 hits, 35.3/45.8 µs saved
per layer. 9.1/10.1 µs if workers get .75 µs/group faster and TP
10 µs/panel faster. Test those schedules and a 40-record cap on
actual routes. Setup .12 h expected, .04 h device.

03:26 UTC. Bounded displacement prototype took .013 h. ASan
and UBSan on lane_reuse.hpp matched all 32 panel marks, slot
orders and group maps for 2,412 lane schedules including every
FP32 layer's routes. 298 + 7 CPU tests passed. Queue the
prefix32 control on both sides of the paired device test.

03:27 UTC. T384 historical KV. 1797637019 at prefix 32384
spent 362 µs gathering versus 237 µs on local rows. Two
eight-layer traces project a 37.46%→9.84% miss rate with
7,680 additional historical rows. This avoids ~109 µs peak
DRAM traffic at ~15.4 µs of additional staging. Aim 25–65 µs
per eligible window, 10–26 ms total at T32768. Conditional
on end ≤32768 and available helpers. UBSan verified
209,725,440 positions and 51,613,624 gather addresses,
including short gaps. Existing CB0 address packets end
before the independent PACK mailbox. .15 agent h within
.7–1.2 estimated combined work plus .005 h review and
.025 h expected device. Paired trace gate follows exact
isolated transport. No release change.

03:30 UTC. Million DSA review estimated .12 h, actual .048 h.
Earlier cold million run 1797633366 spent 155.37 s on DSA,
8.95 s useful FPU floor. The later paired 1797640911 trace
at 811008 takes 15.421 µs/token for a complete DSA layer.
On real keys 1797646773's replay consumes 13.424 µs/query,
9.422 in index, 7.448 through scan and 6.000 in its stream.
The last worker spent 2.130 µs waiting for scores, 1.367
consuming and 1.061 updating cutoffs. After moving pages off
shard 5, mean scan across shards lies between 7.182 and 7.394.
The direct pilot and private part cost 1.427. Sharing pilot
pages saved .096 and lost .08 overall earlier. Attention and
output cost 1.102 and .242. Prioritize index arithmetic.

Paired HiFi4 score generation took 695.53 cycles/page including
256 FPU cycles. The BH disassembly of the mask blend has ten
bubble instructions per SFPU row from the shift/add dependency
chain and four redundant loads of weights duplicated across
the two column faces. Interleaving two independent mask reductions
and sharing each weight bounds 56 cycles/page at four rows.
At 4160 pages per 512 queries, peak .337 µs/query; cold million
mean 2509 masked pages, up to 1.70 s. Expect .5–1.0 s exposed.
Allow .18 h to code and inspect, .02 h to time. Require
unchanged arithmetic and exact 4-rank records and masks.

03:32 UTC. .034 h spent. First probe build hid add_shift
from the unchanged inverted path, so leave that helper visible.
All six synthetic Blackhole objects now compile. PACK and
UNPACK are binary identical. Expanding SFPU replays gives
272→244 instructions per page. Loads 76→60, nops 40→28
because shuffles remain padded. All 32 ReLUs, 8 multiplies,
24 MADs, 8 comparisons and 28 shifts retained. Revise the
ideal gain to .168 µs at P811008, .85 s cold 1M. Compare
unchanged control on both sides of --fold-mask. PACK blend
and this probe are independent and off by default.

03:33 UTC. The T384 P8192 gather in 1797637019 costs 238.2 µs,
41.6 beyond credits, issue and barriers. Issue 16 translations at
a time alongside K reads. In sparse groups only 16 heads are
active. Skip 128 unused exponential faces, 25,600 SFPU instructions
or 19 µs. Expect 20–45 µs joint per window if exposed. Host DMA
mock matched 52.58 million events, 1,024 descriptors unaffected
without the options. The 3 control compute objects matched. Time
.08 agent h and .004 h integration, .025 h device expected.
Total short DSA trial engineering .47 h vs .7–1.2 estimated.

03:34 UTC. Load 28 of the next 40 expert columns directly in
B1 DSA. Prior 1797648419 spent 20.85 µs of expert savings in
the DSA stage. The busiest bank needs 12.8 µs to read its
five local 80-page columns. A 48/32 split needs 7.68/5.12 µs
at peak within 13.66 µs of selection and 8.64 µs estimated
tail slack. Expect .05–.10 ms over relays if these reads
overlap. The W1 join orders writes to each active scanner's
L1 shard. The 12 other destinations keep explicit handoffs
when paired with projection reads. ASan/UBSan replay verified
40,874,168 prior events, 1,126,400 new packets, 192 paired
launches and 384 descriptor cases. Time .29 agent h vs .60
estimated and .007 h integration. Budget .07 h device. Keep
disabled until the unmarked trace and accuracy checks.

03:35 UTC. T128 shortlist against tail16-third. In
1797647622 the worker-zero W2 list read took 20.43/21.15 µs,
with 17.47/29.54 further µs until eight latent groups on
L5/27. Per-layer planner fanout 2,474,496 bytes shared across
48 reads, down to 589,824 with three lane lists and ~253,366
for populated records. The 28 FP32 panels average 228.68 groups
and 614.7 µs of routed weights at peak. Splitting gate and
latent responses onto both networks lowers the 45.51 µs busiest
tiler bound to 27.31. Test with early gather, overlapped faces
and a separate tilize path. Expect 25–65 µs/layer, .7–1.82 ms
at T128. Checked 506 synthetic and 28 recorded panels, 816
delay schedules, 215 older bodies and all legal latent counts
0–536 on 24 workers. Agent .35 h vs .50 estimated, integration
.006 h, board budget .04 h. Prior direct B1 host tests 301+7.

### GPQA generation headroom

At 133/198 completions in 1797648519, 7 of 14 misses consumed
65,536 tokens with no final answer. All seven had zero repeated
24-grams. The pinned card specifies Max effort for its score
tables but no GPQA cap. Do not replace answers or recompute the
first score with retries. Freeze an additional full run at
122,880 output on the conversation profile, which is BF16 with
983,040 KV tokens and 131,072 context. The maximum of 198 input
lengths in the native template is 2,831, so no clipping is
required. Apply the same recipe to its paired GPQA-10. Keep
the original fixed setup available with the standard profile.

Sizing study .05 h estimated, .018 actual. First 135 completed
jobs, including 18 ≥32K and 7 capped. Bootstrap 400 complete
sets with replacement, seed 22171. Extend censored lengths
using an exponential tail of mean 32768/ln(18/7) = 34,695
tokens. This extrapolation excludes the unfinished requests
and is for allocation only. Wall replay uses 1797647996 and
1797648519's full-occupancy steps. With 16 users, median time
1.12→1.29 h, p95 1.30→1.53 h. Peak live tokens p99 583,623
→843,966. The extended load exceeds 589,312 in 154/400 and
983,040 in 0/400. Estimated mean clipped count 10.4→2.0.
The new comparison includes a server profile difference. Report
both full sets independently with the actual cap counts and
intervals. Allow .06 h engineering and 1.8 h for the full run.

03:38 UTC. Extended GPQA wiring .017 h. Re-tokenized all
10/198 prompts, maxima 263/2831. Existing manifests agree
with both standard recipes. Two CPU tests initially failed
because the helper sent an explicit cap with the standard
task. Preserve that original command and only pass the new
cap with the conversation pool. Tests now check both commands,
including the cap and context guard. All 302 + 7 CPU tests
pass. A synthetic manifest test rejected six individual
corruptions to the recorded configuration. For the final
extended runs use serving.release gpqa10 or gpqa198 with
--profile conversation. Run all questions once at each cap
on release settings and keep these runs distinct.

#### Recurrent head release, Dec 19 03:42 UTC

1797647431 B1 32K shows mean GDP events at 8.51, 38.04,
49.73, 55.09 and 55.15 µs with 4.336 µs to residual
and 1.584 to the next program. 61.01 vs 42.74 µs across
32 GDP layers leaves 0.585 ms. The 11.69 µs W1 completion
through recurrence includes a central join across all 32 workers
and six serialized head starts. Each head needs just five
or six writers. Signal those reads from their producers after
the BF16 writes drain, leaving the layer-wide join for timing
and the second projection. Only 35 increments vs six at the
leader, now spread over 30 senders. At most 374 µs per step
can be hidden here, expect 1–2 µs/layer (32–64 µs per step)
from earlier starts, less if the tail waits for one slow
writer or the extra atomics delay W2. Estimate 0.15–0.35 h.

03:44 UTC. Preparation took 0.09 h including the marker
inspection. Compare whole-stripe signals and splitting the
five crossing stripes after a head's last rotated tile.
C++ simulation under ASan and UBSan checked both writer
variants across 32 stripes. Every increment observed all
its head's inputs behind a completed write barrier, exactly
5, 6, 6, 6, 6, 6 increments. All 303 + 7 CPU tests pass.
Device gain pending.

#### Four-way zero cutoff, Dec 19 03:44 UTC

Layer 39 had a tie of size 1913 in 1797631551. Measure
short-circuiting the terminal radix passes when the crossing
bin is proved entirely zero, preserving input order. See
tt/dsa/prefill/MULTICAST.md for the counts, fallback proof
and physical byte floor. Optimistic 74 ms per 32K prompt
against ordinary selection, ~10 ms vs repeat-exit. New
384-row check compares the tail to native outputs including
the earlier rows in history. The mock reproduced 8,388,608
IDs including 1,617 low-bit fallbacks. 303 + 7 CPU tests
pass. Estimate 0.7–1.2 h across four short-path trials,
actual 0.65 h including 0.15 h on the zero case plus
0.01 h integration. Time on real, tied and synthetic
data before any decision. Defaults unchanged.

#### Projection activation delivery, Dec 19 03:45 UTC

Measured W2 interval 5.36 µs per GDP layer in 1797647431
includes 32 serialized increments before the last worker
starts reading the 768-byte activation on the boundary core.
At 43.2 GB/s one port takes ≥0.569 µs to serve these 32
copies. The ceiling for eliminating other work here is
153 µs per step before mandatory W2 math. The measured
~95 cycles per increment and barrier share in the GDP
prompt study (tt/gdp/notes.md) suggests saving up to 21
such sends with eight independent groups of four workers
(1.48 µs at 1.35 GHz). Allowing for the extra hop, aim
for 0.4–1.0 µs/layer. Try both W2 alone and W1 too, and
a direct 32-way write of the phase number in place of
the atomic increment. Each phase has just one sender
per receiver and W1 globally drains before W2. Estimate
0.12–0.2 h.

03:47 UTC. Implemented five phase delivery variants with
atomic increments or a nonposted four-byte semaphore write
from the stable source word. The local word on the boundary
core remains private. Receivers use a single producer per
phase and the first W2 signal requires all 32 W1 arrivals.
The relay source therefore cannot change during a copy.
The C++ host simulation exercised both kernels on 200 shuffled
placements per mode, 64,000 worker-phase deliveries with
exactly one sender each. ASan, UBSan and 303 + 7 CPU tests
clean. Preparation 0.04 h plus device comparison pending.

#### Chronological sparse attention merge, Dec 19 03:49 UTC

1797646773 P811008 takes 13.424 µs per query including
7.448 through the scan and 9.422 to index arrival. The
remaining 1.974 µs between these events includes transport,
ranking, refinement and two stable 10-bit passes over
2,048 selected positions per owner row. Focus on the last
operation. Remapping offsets to absolute positions and two
histogram sweeps load 8192 words of IDs or counters plus
two TOP loads of the positions being counted. Fuse both
histograms with remapping to remove 4096 reads and two loop
branches per winner. Bounding 20 cycles per winner at
1.35 GHz and 512 queries per program gives 0.059 µs/query
or 0.43 s over 917,504 rows × 8 layers (ceiling for this
assumption). Expect .02–.05 µs per query. Reuse CUTOFF
above the still-live IDs. Apply only at 131072–1048575,
retaining the bitset path below 131072. Estimate .10 h
engineering plus .02 h on-device. Study of selection,
transport and earlier results took .022 h.

03:50 UTC. Host ASan/UBSan comparison matched 8,388,608
positions across 4096 rows, 4 and 6 shards. Includes exact
collisions in both histograms, repeated positions, endpoints,
partial last bins, preservation of original candidate IDs
and scratch canaries. All 303 + 7 CPU tests pass. 0.016 h
implementation after the study. Compare to the paired
mask, skew, team-refine and rank-window trace unchanged.

#### Evaluation coverage, Dec 19 03:52 UTC

Reviewed 187 responses in 1797648519, .013 h of .03 h
estimated so far, plus ledger refresh including 1424 completed
device jobs. Two more repeat flags in completed solutions
(recnTTKdBzfuoZ7w7, recwW1A85nfyQpReG) both reproduce prompt
material, have 489 distinct 24-word spans in their final 512
words and score correctly. New caps reck4G4xxv3YnpbtQ and
recl1UtgTVKishAq4 have no final answers. The former has no
triply repeated 24-word span, the latter revisits the prompt
and ends with 489 distinct spans. No evidence of looping.
Estimate .05 h to add per-domain accounting and verify task
IDs, score reconciliation, cap hits and missing answer counts
before comparing two budgets. No changes to grading.

03:53 UTC. Added report_eval GPQA rows per subject and
in total with 95% intervals, output totals, tokens spent
on capped responses and disjoint miss counts. The report
verifies task list, recorded answer, token budget, output
totals and overall and difficulty results before printing.
Six independent corruption tests and correct capped and
request-error precedence cases pass. Reproduced 137,647
outputs in 1797644400 and regenerated its comparison with
1797644933. 304 + 7 CPU tests pass. Actual .015 h.

#### Dense prompt, Dec 19 03:54 UTC

1797617888 L1 mode 1 377.019 / 3999.742 µs for
128 / 4096 rows. Mode 9 with full 64-row input panels
373.752 / 3904.068 µs. Each up/down pair reads
2 × 3072² BF16 weights per chip for 73.728 µs at
512 GB/s. Give W1 the first 24k, 48k or 72k cycles,
saving at most 36.864 µs at that rate. W2 starts only
after 64 rows of W1, at least 27.31 µs at HiFi4 on
32 workers, and the down read can overlap this work.
16 KiB packets take 12 vs 16 issues per column. The
arithmetic path spends 7,864,320 SFPU vector visits
across 4 layers × 32 W1 cores at 4096 rows on five
SFPU walks per activation. Use one pass through all 32
register groups/tile as in the shared expert, preserving
FP32 arithmetic. At 16 saved issues per group that is
145.6 µs/layer before overlap. Aim for ~25–55 µs/layer
at T128 and 150–350 at T4096. Estimate .13 h CPU and
.025 h device. Inspection took .015 h.

03:56 UTC. Implementation and CPU checks .021 h.
Modes 12 and 13 use the exact shared activation on top of
modes 1 and 9. Modes 14 and 15 add 16 KiB weight packets
to those. Modes 16–18 further delay W2 in 15. Both decode
weight layouts and packet sizes visit all 2,304 distinct
tiles per bank exactly once. Synthetic T4096 Blackhole compile
yielded identical UNPACK and PACK objects and MATH text
2876 → 2440 bytes. 304 + 7 tests passed. Require all ranks
and eager vs trace to agree, bitwise normalized inputs,
updates and residuals vs the ordered control on the device
and the original FP32 thresholds.

#### Two-face FP32 score packets, Dec 19 03:56 UTC

Earlier masked score cost 695.53 cycles including a HiFi4
floor of 256. The 2,509 mean shared pages use ~30.45 ms
per saved cycle across one million tokens and eight layers.
Saving 8 s would require ~263 cycles/page before overlap.
Halve the local PACK output traffic from 4096 to 2048 bytes
per score tile and double the queue depth within the original
32 KiB. Try the two metadata payloads in opposite faces of
one BF16 tile, avoiding an unpack. Test the serial cases first
and the PACK processor only after validating its separate
probe. Keep all output and mask checks. Aim for 25–65 cycles
(~0.8–2.0 s) as part of a larger study of the score loop.
Estimate 1.5–2.5 h total agent work, first stage .13 h and
integration .006 h so far. 22 synthetic Blackhole objects
compiled, including all 441 identical SFPU words in serial
vs PACK and exactly 56 expected address differences vs
control. All 304 + 7 CPU tests pass.

03:59 UTC. Audited 1797648519 GPQA-198, 0.036 h for reply
review, comparison and planning vs .05 h expected. 29 replies
used at least 32768 output tokens, 19 at least 49152 and 11
hit the cap. Refit the continuation projection on all completions
using seed 22171, 500 resamples. The estimated mean excess
above 65536 is 33802 tokens. Standard median/p95 1.17/1.34 h
vs 1.15 h measured. The 122880-token sensitivity run projects
1.34/1.56 h, median/p95 peak 580316/751088, two caps on
average. 234/500 exceed the standard token pool, none exceed
983040. Use the 16-user conversation profile, keep the original
question order and report both runs. These are planning estimates.

#### 04:01 UTC. Sparse page-table replay

1797652723 vs 1797652818, P811008, 8 layers, identical
all-rank IDs, cache and attention. Both use the rebalanced
ring. Average median-worker table and cache-to-barrier
timings dropped .1931/.1842 → .0219/.0540 µs/query.
Average max-worker table .3316 → .0257, consistent with
the saved 9.59 MB at 64 GB/s. Overlap absorbs much of
this change. Host 13.2864 → 13.2373 including readback,
5/8 faster, mean gain .0491, median .139. Compared with
earlier control 1797646773, 6/8 faster and mean gain
.1866. Last scan 7.448 → 7.443 and last index within
.002 of the new control. Actual board .026 and .025 h,
analysis .036 h. Keep as a candidate only.

Team refinement in 1797647042 improved all eight captures
vs 1797639473 by .413 µs/query mean including .446 in
post-scan merge. Try the two improvements together with
adjacent projections, both with and without relay skew.
Skew alone reduced host mean 13.778 → 13.424 on captured
long keys but cost .049 to .226 µs/query in every 1797648237
synthetic window vs 1797640911. Combined expectation ~.4–.7
µs/query at P811008, ~2.5–4.4 s at one million if sustained
over the last 786432 positions. Budget .03 h CPU and .09 h
device. Compare full windows and check tails and cache
before considering release.

04:02 UTC. Added three explicit opt-in schedules to the million
launcher. The team alone, team with sparse startup, and both
with skew preserve adjacent projections and the original six
shards. No default changes. 304 + 7 tests pass, .008 h CPU.

04:03 UTC. 1797652907, .025 h device. The skewed
team-refine and rank-window combination passed all 8
transport checks and full recorded outputs vs 1797652818,
13.2864 → 13.0097 µs/query. Mean/median gain .277/.270,
7/8 faster. Last index .439 µs/query sooner, post-scan
merge .449 sooner. The parallel work again saved time
even with different shard boundaries. Tentative until the
complete prompt, accuracy and HTTP tests.

04:04 UTC. Six-page relay pull. 1797639473 spent 1.740 of
6.395 streamed µs/query on DMA issue including credit waits.
The 16 readers, five generations and six packets yield a
240-request repeating schedule. Precompute it into 2880 dead
bytes in SUMS. Synthetic compile shows ~302 → 172 instructions
per six pages excluding setup. Upper projection along with
short packets .26 µs/query at P811008 or ~1.3 s over cold
million at 2509 mean pages. Try the pull alone before combining.
See tt/dsa/prefill/MULTICAST.md for packet and address checks
(36.54M pages, 3066 schedules). Total of .25 h agent work
so far of 1.5–2.5 estimated plus .01 h for integration.
304 + 7 CPU tests clean. Both switches default off.

04:05 UTC. 1797652997 at 9517dd0df9, 89 s, identical T4096
logits and 28,409,856 state/history bytes. GDP control
119.405/118.951 vs wave64_roll 119.348/119.310 ms. Pairing
each layer across both orders gives 15/32 wins and median
-0.84 µs saving. The trial adds 151 µs per prompt overall
vs anticipated 1.1 ms saving from the earlier isolated layer.
Drop the rolling variant. Analysis .005 h, board .025 h.

04:06 UTC. 1797653087 at 0e1267c0a7, 76 s. Wave64_mix matched
logits and state, 118.930/120.210 → 119.108/118.511 ms for
32 GDP layers. Mean saving 760 µs across the layers vs
1.1 ms expected. 24/32 wins averaging over both orders,
median 29 µs per layer, but one of the two pairs regressed.
The first 16 layers saved 793 µs, the others cost 33.
Try 12 full pairs timed in ABBA order, for the same cold
adapter run with no profiling or inter-layer synchronization.
Use both steady traces in the same process, keep the cold
logits check and compare the full recurrent state again.
Expect <0.2% at 4096 and ~6 ms at 32768 if sustained.
Budget .08 h coding, .04 device including model load.

04:07 UTC. The optional --cold-pairs measure uses the same
prefill admission and request release as the cold adapter
benchmark. One unmeasured warmup and one final pair with
all history and state reads surround the balanced ABBA
interval. Compare every output to the cold reference and
retain the earlier per-layer synchronized checks. 305 + 7
tests including order, final verification, rejected counts
and error cleanup passed. Implementation .019 h.

04:08 UTC. Conversation 1797653163 at 0e1267c0a7, 122 s,
60 launch parameters verified. All three FP32 gates pass.
Recomputed every position bucket. All cold/restored session
logits agreed, including five consecutive agent turns with
0/1312/2208/7744/11776 restored tokens. Also compared every
input, position and logit in all eight session files against
1797639862. Zero differing logits. Review .015 h of
.03 estimated. Corrected earlier issue accounting to 1.740
µs/query for streaming plus .036 for direct reads.

#### Additional direct W2 delay and W1 overlap

At 1797647006 W2 cadence was 53.5 µs per 64 rows,
consistent with (77 µs transport + 29 response and norm)
over two iterations. Trade one of the six entry leads for
another panel of reduction lag. This would give ~35 µs
at three iterations with independent sender work around
40 µs. Entry n+8 still requires all helpers to have retired
n, as entry lead plus lag stays seven. Also try using the
idle BFP8 weight reader for activation pulls and notifying
each head from its W1 workers. 184/220 slowest W1 sends
were resident BFP8, 107/220 crossing head boundaries.
Include the padding worker in the last head's wait.
Improving ~53 to ~47 µs over 62 intervals in 31 layers
would save 11.5 ms before drain. Initial estimate .85 h,
actual .31 agent h so far plus .01 h integration. 400
randomized four-rank schedules with 20.8M events, host
W1 address checks, sanitizer and synthetic Blackhole
compilation passed. 305 + 7 CPU tests clean. Require
isolated checks and uninterrupted paired replays.

**Partial batches, 04:09 UTC.** Estimated .025 h, actual .045 h.
In 1797648519, excluding the first four intervals per steady run,
B16 means at 9 through 16 active rows were 17.836, 18.174, 18.458,
18.806, 19.275, 19.542, 19.802 and 20.156 ms. Inactive expert work
is already skipped. Only 9,151 intervals had 9–12 rows (2,073,
2,035, 3,928, 1,115), vs 174,127 at 16. Even assigning the entire
1.858 ms jump from full B8 to B9 to a removable cost in each such
interval gives 17.0 s (0.41% of GPQA wall). Linear interpolation
between 15.978 ms at B8 and full B16 suggests ~0.74 ms at 12.
These are estimates confounded by context. No gain at either spec
batch. Recheck for SWE concurrency before building a 12-row path.

**DSA twin blend.** 44 fewer SFPU instructions per pair of
vector halves per masked page (272 to 228, vs 244 fold) with
no immediate swap hazards in the emitted trace. At ~2,509
pages/window, 44 cycles on the critical path could save
1.34 s in the million-token prompt, before other bottlenecks.
All 24 symbolic score and mask vectors checked including replay.
Estimate .02 h integration, actual .01 h plus agent design and
queued resident trial. Keep PACK separate pending its control.

**Conversation replay.** 1797653286-02fb46dd22 matched
all 80 replies cold vs warm in five 16-user waves. Example
replies followed the expected repository inspection and edit
reasoning. Warm 53.260 vs cold 104.638 s (projected 64.558 vs
123.819). All 60 plugin settings for replay and teacher checked.

**T4096 GDP preparation.** Worker prepares eight tokens in
34.8 µs including ~12.92 µs convolved tail. Skip unused
activation lanes, off-diagonal beta and the unused decay
rows. Assembly saves 6 × 47 cycles/token and 2 × 268/chunk
on SiLU and sigmoid alone, about 2.1 µs per eight. A serial
upper estimate is 34 ms (512 chunks × 32 layers), ~7 ms if
divided across five preparation workers. Recheck critical
path with paired modes. Host masks and live lanes exact over
2,048 synthetic chunks, compiled for both input modes.
Estimate .3 agent h design plus .02 h integration.
Integration .012 h, 305 + 7 CPU tests clean.

#### 04:15 UTC. Forced completion diagnostics

Stagger job 1797653528 starts each request at a distinct offset
in the long repository source. These are not chat prompts.
Greedy output continues past EOS up to a fixed length. Row 0
stops at token 958 but is forced to 10241. Rows 3 and 4 cover
only 514 and 150 distinct 32-grams before their fixed 2080
and 1920 ends. Row 1 contains highly patterned lists. Check
FP32 next-token choices on all four exact trajectories and
separate repeated histories from those after stop. Select by
prior 32 tokens only. This diagnostic cannot prove how the
trajectory would have started with a different precision.
Estimate .06 h host engineering and .18 h CPU. Initial tool
.009 h. No change to the serving test or to its comparisons.

1797653528 row 4 includes generated imports with increasingly
long names. It matches FP32 top-1 on 1919/1920 outputs,
including all 1738 after repeated 32-token histories. The
one disagreement has FP32 logit gap .142220. Add bounded
rescore and first disagreement positions to reference/forced.py
and check the start of the loop separately. Estimate .025 h,
actual .014 h host changes. First full CPU trajectory .026 h.

1797653528-a6bdc513fd stagger passed all 45 requests,
76,202 output tokens including 37,269 both batched and
solo. All 16 prompt/token sequences match, 30,771-token
prompt continued and five agent turns restored exactly.
53,792 tokens restored as expected, 0/49,144 host decode,
0/45 host first tokens, peak 16, 60 parameters audited.
439 s board vs .2 h allowance across three checks (122,
242, 439 s, actual .223 h). Use these histories for comparisons.

Row 4 prefix rescore took 81 s and identified the only
divergence at zero-based 12, after ttnn.model_preprocessing.
TT chose .common vs FP32 .pre, .1422 logit margin.
Row 3 matched 2072/2080, including 1534/1534 after repeated
32-grams. This shows reference continuation on synthetic
histories, without establishing identical free generation.

#### 04:19 UTC. SWE replay data

Earlier 2-task pressure models projected a speedup of about
9% for 14 workers if cache capacity holds. Need all 100 task
lengths, actual turn times and prefix matches before choosing.
On 44 turns and 1741331 tokens in 1797644933 the existing
non-streaming path serialized IDs at 61.8 ns/token (eight
CPU repetitions). At 100M tokens estimate 6.18 s CPU vs
6353 s wall and about 538 MB disk. Include logging on the
12-worker release run and repeat for final results. No
sampling or server model parameters change. Logging change
estimate .04 h actual .016 h, 305 + 7 CPU tests clean.
Replay plan estimate .17 h, compare modeled 12 vs observed
before using higher concurrency estimates.

04:21 UTC. Added concurrent_tasks to project_eval. One
streaming pass validates each token log against all requests
and sidecar timestamps. Preserve tool delays within each task,
estimate initial setup delay by pairing each new task with the
oldest free worker. Projected order remains shuffled with a
fixed seed and ±5% delay jitter. With 1797644933 this recovers
the earlier loader's 44 turns, 1689570 prompt and 51761
completion IDs counted, and exactly the same gap estimates.
Tests include overlapping tasks and 9 invalid inputs. 306+7
CPU tests clean. Implementation and CPU checks .02 h.

1797653968-8c7155bb65 62 parameters audited. Sampled B2 at
4096/32768/65536 takes 9.8962/10.5526/11.2317 ms (54.031,
52.798,51.917% DRAM) on the standard B16 allocation.

#### 04:22 UTC. GDP normalization offload

Two spare cores on the 11 × 10 grid can take three recurrent
heads each. 6 × 3.1 µs per 64 rows at measured normalization
cost fits in the 47 µs cadence target. Removing two flushes
from each scanner would save up to 6.2 µs × 64 × 32 = 12.70 ms
at T4096. Test RMS alone and elementwise gate plus RMS, both
on top of wave64 and after the earlier changes. Credits prevent
premature overwrite of the eight-deep ring. A forwarding
timestamp replaces the old flush in these two modes. Use
W2 ready to assess gate completion. Host checks covered 96
descriptors, 1,769,472 transfers under sanitizers and 4.57M
events. Synthetic compute and dataflow builds passed. Static
CB at most 532480 on the spare vs 737280 at preparation.
Estimate .5 h offload, total GDP trial work .53 h so far,
integration .018 h, isolated board allowance .05 h. 306+7
CPU tests pass. No release change pending device results.

1797654100-e8cf348225 62 parameters audited. B4 sampled
4096/32768/65536 11.9924/12.3731/12.6063 ms at
55.123/55.465/55.255% DRAM. B2 and B4 ran during CPU
FP32 continuation scoring. Device trials use seven timed
trace groups and report the median.

#### 04:23 UTC. Pilot reads

The repeated setup cost of single-page pilot transfer can
be reduced using two groups of eight pages, in an unused
128 KiB sort buffer. The 7680 common keys save .675 µs/query
at peak, goal .3–.55 µs/query exposed, 1.9–3.5 s in a
million-token prompt. Keep the 16 edge pages on the raw
path. Test exact full capture first and then across windows.
Host address, credit and schedule tests in MULTICAST.md,
306 + 7 CPU tests pass. Estimated .25–.38 agent h, actual
.16 plus integration .008. Estimate .06 h device.

#### 04:25 UTC. T4096 expert input and scatter

1797648320 measured 211.855 ms for all 28 join64_late
experts vs controls 263.894 and 264.216. At ~360–710 µs
additional savings/layer the opportunity is 10–20 ms. Try
sharing three stripes of reads between the two data movers
and batching four groups' setup and notification. The latter
can remove at most ~1.34 µs reorder or ~1.36 µs publication
per group, with overlapping intervals. Traffic model suggests
~65% lower overlap on TP links but a 3–10% higher peak on
NoC0. Model with 1 µs/group and 13/8 µs TP service relief
early and late predicts ~9–12 ms. Include an alternate route
which guards high utilization links. Measure sender service
and group costs together.
Actual C++ simulations across 17 configurations and 0–592
groups ran >56.9M worker groups. All 1,146,880 scatter rows
in fp4096 match. Integrated verify_peers.py passed 256 stripe
sets, 592 reservations and 593 lengths. 306+7 tests pass.
Estimated 1.5–2.5 h, .5 h through design, .01 h integration
and .04 h planned for the first device sweep. Defaults unchanged.

1797654230-336253c81e B8 sampled 4096/32768/65536
15.9838/16.6182/17.1501 ms, 57.588/57.829/57.331%.
Every steady interval matched. GPQA10, SWE-short, GPQA198
estimated server minus benchmark −.4782, +.2248, −.8345 ms.
B8 board .048 h. Host accounting .008 h.

#### 04:27 UTC. Stress case 0

The 127-token greedy stress prompt truncates a tool result
after the first two source file headers at “# SPDX”. Output
starts with repeated words and later answers coherently,
requesting the actual source file. FP32 teacher disagrees
on 62/958 before and including stop (896/958 agreement)
and 37/9283 after stop. Only 5 of the first 958 histories
repeat length-32 spans. Among 7446 repeated histories after
stop, 7439 agree. The first mismatch is zero-based output 2,
with .895 logit gap. The ninth index has gap 7.879 and
the maximum 16.675 is at 198. FP32 full, 958-output
and 514-output recomputations agree on the maximum gap
within .0001. The last uses the exact 127 prompt IDs
and first 513 model outputs, saving FP32 layer traces
and logits from position 126. CPU .126 + .042 + .033 h.

This is an unexplained accuracy excursion. Diagnose with a
single layer-0 residual cast followed by FP32, then replay
the same teacher on the frozen conversation profile both
cold and with a restored 96-token prefix, at 512 outputs.
Estimate .15 h investigation, .06 h CPU and .05 h board.

#### 04:30–04:33 UTC. Propagation controls

1797654405-f9f701a03c, .068 h vs .05 h estimate. Million
B1 latest TP exchange reduced 17.77 / 17.85 → 15.13 µs by
assembling the 16 KiB packet on arrival. Measured step
8.2631 / 8.2516 → 8.2368 ms, 68.987% DRAM, 20.55 µs saved
vs 32–72 expected. 8 × 2.68 µs = 21.44 µs predicted from the
markers. Local release alone 16.05 µs and 8.2556 ms.
All six comparisons matched 262144 logits, 6720 routes
and both output IDs. Include assembled in the combined
million-token trial. Review .01 h.

Reproduce the stress diagnostic from reference/ using
`forced.py ../.work/1797653528-a6bdc513fd --rows 0 --limit 514 --golden _local/stagger-0`
then `perturb.py _local/stagger-0 OUT --mode bf16`. The CPU
goldens include 640 FP32 inputs. Round the first GDP+dense
residual once, run the rest of the checkpoint in FP32.
514 logits KL mean/p95 .077671/.357944, top-1 93.39%.
Mean relative output error .00165 after the cast, .0011
at layer 20, .01454 at 30 and .08281 at 70. With ten
fraction bits instead, KL .006438/.002053 and 99.42%,
mean error .01123 at 70. Long tail despite low p95.
This case is very sensitive even without quantizing weights.
Free greedy reconstruction with --greedy 40 uses only the
original prompt and CPU recurrent state. Allow .25 h CPU.
Script work .05 h, BF16/19-bit CPU .023/.031 h.

04:34 UTC. The same unmodified CPU replay (control mode)
recovered every layer exactly and KL 0 at all 514 positions.
Independent free generation, row 0, first 40 tokens, about
.074 h CPU. The reference begins with “ files, __init__.npy.npy”
and goes on to repeat “odd_prompt_injection”. The first two
tokens and the FP32-preferred token at position 2 agree
between CPU free and forced runs. Both CPU and served generation
show repetition and reference suspected injection when the tool
content ends mid-header. This does not remove the need to check
accuracy against FP32 on the adapter.

04:34 UTC. Expose --tp-packets for the million-token profile
with eight historical key pages. Off without the flag. Enabled
only for trials at present. Implementation .015 h, tests
include unsupported profile and depth rejection.

1797654651-a9fe4e1113 (.074 h). At B16 32K, DSA average
per-layer times 282.91 µs vs 273.79/274.95/276.45 for tall
depths 4/6/8. First projection 62.02 vs 56.75/58.7/60.61.
All directions and controls match output IDs, 4194304 logits
and 107520 routes. Sampled step 20.5124 vs 20.5334/20.4377/
20.4614. Depth 4 was best on forward at 17.3451 vs 17.4193.
Time 4 and 6 again over seven groups of 16 steps without
markers alongside row12_tall. Predicted savings .190 ms GDP
and another .064–.073 ms DSA. Integration .023 h vs .04 h,
308+7 CPU tests, budget .09 h for device. The round-trip
launcher test needed the normal explicit prefix slot count
on its conversation case. Added it and kept the check.

1797655009, T128, 25 s. For the second GDP mode the
mixed layer 2 took 349.40 µs at depth 8 and 360.51,
359.76, 358.80 at 32/33/34. For the first mode,
358.50 vs 368.94/369.52/368.22. On BF16 layer 0 the
best gain was only 1.51 µs. Reject larger depths.
Full FP32 stress row 1 10208/10228, all 2244 after
repeated histories. CPU .170 h. Initial four trajectories
.350 h combined vs .18 h estimated, concurrent with device.
GDP and expert agents finished at .65 h each and attention
at .70 h, including CPU validation and handoff.

#### 04:38 UTC. Expert sender publication

1797654917, .026 device h, analysis .02 h. L5/27 total
through last combine µs for all_late2 8899.6/8796.6,
prefix32 7316.6/7046.2 and join64-late 7255.8/7128.5.
All snapshots exact. At join64-late a sender window took
115.93/128.69 µs mean excluding startup, with credit
1.26/11.40, first heartbeat 9.25/10.08, second 14.80/12.39,
pull 7.12/7.48, fence 8.68/9.24 and other publication
74.82/78.10. Repeated header writes currently flush before
every part of every row. At 128 packets/sender/window even
100 cycles exposed per packet give 9.48 µs/window or
8.2 ms/28 layers before masking by other stages. Aim to
save 2–5 ms. Compare one header per inflight packet
reusing after payload drain and immutable headers across
the 256-row address cycle. Guard the 16-worker,
128-row-window, two-link case. Estimate .14 h implementation
and checks, .04 h device.

The C++ sender simulator ran all 48 combinations of two header
lifetimes, two links (ordinary and early odd), four ranks and
2048/4096/6144-byte chunks under ASan and UBSan. It checked
every send's addresses, distance, packet length, generation,
count, payload offset, semaphore and acknowledgements over all
4096 rows and 16 reuses. 308 CPU tests and 7 image tests passed.
Implementation and checks took .075 h so far. Hardware pending.
SWE100 entered the exclusive device queue's active slot at
04:43:37 UTC on 6ff4361793c, job 1797655417.

#### 04:45 UTC. Prompt replay and finish scheduling

1797655240, .017 h. All 62 release settings and all 11
logit and route tensors matched 1797646190. T128/4096/32768
46.968/421.447/3685.965 ms, FPU 5.21/18.89/17.54%.
1797655035 vs 1797647996, .057 device h and .02 inspection.
All 93 completions identical by seed, usage and text.
B16 T32768 per-user decode 33.305 to 78.057 tok/s, total
29.714 to 29.784, mean TTFT 37.468 to 37.471 s. Individual
TTFT min/median/p95/max 3.701/37.454/67.889/71.271 s to
3.786/37.461/67.817/71.196. First-to-last token duration
.814/4.012/4.021/4.022 to .814/1.681/1.684/1.686 s.
Completion median 41.467 to 39.142 s, last 72.085 to 72.011.
No preemption, prompt replay or host fallback. B16 T128
51.678 to 51.775 tok/s per user, T4096 30.632 to 30.634.
A single running response may consume credits early only if
it can finish inside the remaining chunk budget, bounded to
96 steps inclusive, with a prompt already progressing.
Plan separate token-ID verification, .12 device h.

Shared W2 1797655303 (.004 h) all reported output PCC
.9999946, relative error .002770. 1797655316 (.028 h)
feedback 20.4963/20.3974/20.1518 ms for 1/2/3 stripes,
expert 480.60/476.94/468.07 µs, forward
17.4137/17.3440/17.1358 ms. Identical tokens, logits
and all 107520 route entries. Three stripes save .3445
ms vs .387–.427 expected. Expose for B16 only and repeat
without markers bracketing both depths with controls.
Estimate .08 h host, .04 device.

#### 04:48 UTC. Precision controls

Reader-depth and token-ID test plumbing took .025 h, 309
unit tests and 7 image checks passed. For a direct tool
control, keep the user request and system text and finish
the two headers. Use the pinned Mistral chat template with
a named read_files call, complete tool result and maximum
reasoning effort. Measure free CPU greedy (128 outputs or
EOS) and FP32 teacher on that continuation, then both adapter
paths. The template adds tool definitions, model settings
and delimiters. Its 197 IDs start generation with [THINK].
Estimate .07 h host work, .3 h CPU, .04 h device. For
the broken-input teacher, replace just the ranking bias
during perturbed FP32 diagnostic replay to hold each expert
list in original top-10 order. Mixture weights still come
from the actual perturbed input. Expect relative residual
error to stay near .0016 if routing dominates, climb to
.08 if attention amplification dominates. Check a fully
unperturbed replay first. Estimate .08 h host and .09 h CPU.

All-GDP BF16 control (--protect-gdp full) restores 31
layers. Replacing 3840 BFP8_B columns and eliminating 768
duplicate BF16 columns per layer costs net
31 × 3072 × (3840 × .9375 − 768 × 2) = 196558848
bytes/chip. Physical cold read penalty for the B1 step
without duplicates is at least 342835200 bytes or .670 ms
at peak. After warmup 1797655417 had 731633664 bytes/chip
free and largest 90407296/bank. Estimate .04 h hardware
for a matched conversation-profile replay.

Three-thread control stopped at layer 2 at the exact
equality check, before the first intervention. With four
OMP and MKL threads, as used for these goldens, every
residual was identical and all 514 next-token distributions
gave KL 0. Control cost .015 h. The check stays exact.

04:50 UTC. Replay with expert choices fixed and weights
recomputed, .014 h vs .045 h. The single BF16 cast after
block 0 followed by FP32 now gives mean relative error
.000375 at layer 30 and .000603 at 70 rather than
.01454 and .08281. KL mean 5.1483e−6, p95 1.5942e−5,
all 514 top-1 match. Natural top-10 switches account for
nearly the entire KL difference in that CPU experiment.
They can affect future rows through attention and GDP. It
does not attribute all served error to the router kernel.
Diagnose cutoffs and compare a later cast at 30 (forecast
less than half the KL if the early routes dominate) with
a matched four-thread replay from zero. Estimate .06 h
host, .06 h CPU.

04:52 UTC. After the BF16 cast at 0, the first affected
positions at L5 were 3, 365, 403, 529, 586 of 640.
Maximum displaced rank 10/11 gap .000196 vs median gap
.002159. All sets match direct FP32 recomputation on
their own inputs. Changed memberships by L21/30/41/61/66
grew to 9/47/140/240/234. At 30 the maximum displaced
margin reached .020508. Final distributions reproduce
the original CPU perturbation scores. .015 CPU h.

Add an independent diagnostic switch on the accuracy
runner for BF16 output projection. That leg adds
188743680 bytes/chip or 368.64 µs at peak. Full GDP
and vocabulary combined leave nominal headroom
346331136 bytes/chip at the conversation pool allocation.
The head cannot change any previous route on a fixed teacher
and provides a useful KL control. Verify the loaded stripes.
Estimate .05 h host, .09 h device beyond the GDP-only run.

Moving the CPU cast from layer 0 to 30 reduced mean KL
to .00313635, p95 .007909, 507/514 matches, .007 CPU h.
The layer-70 mean relative error .01918 is still 32×
the value when holding routes fixed throughout. Host .03 h.
Added --bf16-head only to the diagnostic teacher runner.
Dry-run plans match required geometries and enable full
GDP with a 192/112 MB trace respectively. 309+7 CPU checks
passed. Implementation .012 h.

04:54 UTC. The complete tool prompt gives an opportunity
to test greedy API generation without forcing past EOS.
Use its exact IDs twice with an empty and populated
prefix cache. Match prompt, response IDs and cache counters.
Keep this separate from the original 45 stagger cases,
which deliberately ignore EOS and enforce exact lengths.
Generate a fresh FP32 teacher on the unmodified API reply
if it diverges. Estimate .1 h implementation, .035 h device,
.025 h CPU.

04:55 UTC. The CPU control generated 128 greedy tokens in
.18 h including trace replay. All 128 target IDs agreed
between sequential and one-pass FP32. The first BF16 cast
perturbation took .008 h. L66 changed 61 of 324 sets. L70
mean relative residual error .03911. Here the vocabulary
distributions are much more stable than for the incomplete
header, KL mean/p95 .0010875/.006626 and 127/128 match.
The framed response describes the limits of the files read.
Added a separate cold/warm HTTP check and --reply for
teacher generation. 311+7 CPU checks pass, .022 h host.

04:56 UTC. Parallel CPU work. Remaining stage gaps on 1797655240
T128 experts 35.778 vs 1.335 ms useful work, with about 20 ms
physical weight floor and best measured 33.160 ms. At T32768
experts 1719 vs 342 ms. At 1M the earlier 155.37 s DSA towers
over the 8.95 s FPU floor, even after the 23 s recent improvement
in overall time. B16 GDP is 3.271 vs 1.564 ms, DSA
2.255 vs .963 ms. Investigate changes independent of existing
queued work. Estimate 1–2 h/agent, first .1 h each checking
feasibility and bounds.

#### 04:58 UTC. Snapshot at the last full page

First 790 seconds including the launch probe of 1797655417.
At 12 active decodes, 16015 steady intervals averaged
18.923 ms with mean max context 65717. At 11 and 10 active,
18.562 and 18.110 ms. HTTP at 347 completed eval calls had
301042 completion tokens, 7283200 cached of 8108581, zero
preemptions. The early part is biased toward shorter tasks.
Current prefill submits a second full 128-row trace to
process a 1–31 row suffix after saving an aligned snapshot.
Of single-row prefill calls in the longer 790 s window,
355 could omit the second pass without increasing trace size,
at 128/512/1024/2048/4096 respectively 9/57/66/105/118.
11 others would increase the first trace size. Keep their
split. Exclude generated tokens from the checkpoint as usual.
1797655240 T128 extension 52.449/57.307 ms at P4096/28672.
At most 18.6–20.3 s of 790 at those rates (shorter actual
tails read fewer experts). Cost to duplicate each GDP scan
result is 32 × 6 × (32768 + 4224) bytes per chip, ~14 µs
at peak plus extra history reads and synchronization. Goal
25–40 ms per eligible suffix. Estimate .45 h implementation
and CPU checks, .18 h device. No accuracy change allowed.

05:02 UTC. Opt in with --prefix-inline on the conversation
pool only. A 17th private GDP state lane holds one additional
copy of 32 × 6 heads. In the last complete eight-row group
of a whole prompt page, PACK writes the same FP32 tiles to
the carry ring and the terminal CB. Its writer drains the
terminal CB before the final live state, preserving CB
footprint. The direct projection also writes the last three
history rows of that checkpoint. After the trace, CQ0 copies
that lane under the existing prefix owner and eviction rules.
Generated positions, unaligned starts, exact pages and
trace size changes use the old path. No slot 16 in decode.

Host work .08 h. The CPU simulator covers all 4096 counts
and every 1–31 token tail with a lane change. All 314+7
checks pass. Fifty BH synthetic objects across five compile
configurations and control/treatment build cleanly. The
--check-inline session test compares restored and split logits
bitwise and both checkpoint tensors on 4 ranks × 32 layers
for all suffix lengths across all five traces. Require exact
matches and served turn/profile replays before selection.

05:03 UTC. Revisit 12 vs 16 active eval users before fixing
the release concurrency. In 1797648519 steady intervals of the
16-row trace, filling 9, 12, 14, 16 rows took 17.836, 18.806,
19.542, 20.156 ms respectively (mean maximum contexts 56891,
49319, 47416, 45278). In 1797655417 with 12 active, mean
maximum context 86085, measured 19.303 ms. At 21 ms full
the gain bound is 22.6% decode throughput or ~15% less total
wall if decode is 80%. Account for partial occupancy, larger
histories and KV pressure before selecting. Estimate .18 h
model and validation, .06 h full task projections once
replies complete.

#### 05:08 UTC • Conversation length and concurrency

- First SWE100 1797655417 includes a context failure on sphinx-doc__sphinx-9229 after 33 replies. The server received 134734 input tokens on the 131072 profile. Keep this in the denominator. A longer conversation pool could recover at most one point from this case and protect later tasks. Estimate 0.30 h CPU design and tests, 0.20 h hardware. Target the same 16 lanes and unchanged pool charge. Keep the original profile available for comparisons.
- Interim calibration on a live sample (0.04 h). The held-out decode intervals total 273.818 s against 275.083 s modeled. Assigning the dispatch interval up to the following decode to prefill, less a 19 ms decode, gives 92.442 vs 92.665 s with a 37 ms mean absolute timing error. Refit after all replies. The small T128 sample needs a separate anchor.

The 240 Ki-token experimental geometry leaves 16384 positions before the TP scan switch. The B16 stripe grows from 8192 to 15360 keys (8 B each in CB43) and one page table grows from 16 to 30 KiB (CB37). Total extra 70 KiB vs the previous conversation geometry. Prefill TEMP grows at most 14 KiB. B1 uses replicated dual_group to preserve 64-stripe winner order. B16 retains lookup digits and uses regular histogram barriers. Expert scheduling remains both14 via a distinct, guarded --extended-route. The 128 Ki-token route and original memory checks remain in place. The physical KV charge is unchanged at 10,071,572,480 B per chip including output guards. CPU work to first queue 0.06 h, tests 315 + 7. Compare cold and warm with 1797653163.

A separate FP32 stream requested at 05:11 for 245248 + 512 tokens (5 idle-priority threads, 16384-row chunks). Estimate 3.1 h after the 96 GiB headroom gate, from 1M costs with linear and quadratic terms. Preserve all tool masks. The final rows of a truncated 1M repository excerpt are masked tool output, so this shorter context uses its own full question suffix.

#### 05:15 • Pricing the actual SWE workload

Estimate 0.10 h CPU, spent 0.06 h including exploratory fit. serving.fit_pool estimates base step by active count, context slope by physical trace, and a base plus per-32K slope per prompt trace. Intervals covering queued nonterminal prefills include the next asynchronous submission minus its modeled decode. GPQA198 1797648519 supplies narrow counts. T128 rarely occurs alone. A free fit incorrectly estimated −27.55 ms/32K for this trace due to correlation with larger trace costs. Anchor T128 at 52.449 and 57.307 ms from 1797655240 instead. Validate against the last third before refitting on all dispatches. This is a projection of service work. Tool delays, changes to prompts, actual shorter tails and asynchronous queueing still affect realized speed.

- Partial 1797655417 sample, held out 413.15 s decode (+0.846%) and 151.64 s prefill (+0.129%). With 910 final rows and 1978 passes across 1101 prompt fragments, 852 final rows would remove one T128 pass through inline checkpoints. Estimated maximum savings 49.64 s of 439.41 s in prompt passes before extra writes and shorter-tail expert savings. Refit on complete jobs for concurrency estimates. Replay keeps prompt checkpoint locations unchanged and rejects partial calibration files. Tests 317 + 7.

#### 05:17 UTC • End-of-context adapter check

Use a restored long teacher with the same shuffled pages and short real-token companions through 2, 4, 8, 9 and 16 active rows. Rotate slots just before, at and just after page boundaries, including padded rows in B9. Compare all logits bitwise to the solo teacher on every step and verify that exact GDP prefix length was restored each time. Estimate 0.05 h CPU, actual 0.035 h including the CPU model double reaching the last row of its 4608-token test cache, 318 + 7 tests pass. Hardware estimate 0.025 h at 32K and 0.07 h at 240K. Use existing 32K during the separate 240K FP32 stream's host RAM wait.

#### 05:18 UTC • Batched transfer from MoE to GDP

Test B16 --compare-schedules batch_next on row12_tall. Feedback markers in 1797647129 on the 28 eligible edges show 55.185 µs average to W1. Two edges are likely limited by dispatch. Depth 6 predicts 0.237 ms gross exposed W1 saving at C32768 (0.178–0.296 ms over the modeled bank and endpoint rates), before any loss on the expert side. No reduction in whole-step bytes. Move 135389184/201341952 useful B per chip at depth 4/6 from GDP to MoE (149323776/223985664 physical B). Use two immutable fragments per stripe in existing L1 beyond the live 12288-byte router range. All three down-weight readers per bank must finish before that bank's publishers read. No cross-program semaphore wait.

Estimated 1–2 agent h, actual 0.322 agent h plus 0.01 h integration. Preflight 1728 synthetic TP rank pairs, 36 graphs, 409600 W1 packets under address and undefined behavior sanitizers, 27 Blackhole objects with 6 unchanged controls. CPU tests 320 + 7. Budget 0.04 board h per control/depth4/depth6/repeat comparison. Check exact logits, separate marked vs unmarked. A gain must cover both dependent stages and the effect on dispatch.

#### 05:19 UTC • Masked score appends

127+ seconds of 1M attention work justify another long-scan trial. Keep chronological append order, optimize packing two masks and separate positive thresholds from mixed signs. The branch-free inner loop advances the list pointer only when the candidate beats the threshold. No change when near compaction. Model savings 2.1–2.6 s at T1M from 25–26 to 15/20 issued instructions per hit. Delaying the final checkpoint had only 0.02–0.08 µs/query predicted benefit and would double hit traffic, so do not pursue it. See tt/dsa/prefill/MULTICAST.md. Estimated 0.5 agent h plus 0.05 h device, 0.35 agent h spent and .01 integration. Host tests include 262144 pairs under UBSan and 15300 instruction-level cases per version. Compare live expanded replay and pair the unmodified reader on seven T4096 windows with byte equality.

#### 05:22 UTC • T4096 local TP delivery

The sender uses one NoC to write a local helper plus both directions of the fabric ring. In 1797654917 the 128-row publication interval had 75–78 µs packet work, excluding pull waits, credit, heartbeat and fence. Each of the two senders writes 64 × 8192 B locally per panel. At the 43.2 GB/s endpoint rate that is 12.14 µs or 10.87 ms across 32 panels × 28 layers. Model 4–8 ms realizable before masking by routed sums, computation, or fabric. Reassign only these writes to the other NoC. Keep every readiness, credit and heartbeat check and deliver all per-row signals from the original BRISC after its final barrier. Same physical bytes on DRAM and fabric. Estimated .15 h implementation and verification, .04 h device.

Local copy preflight, 05:25 UTC. Implementation and tests .052 h vs .15 estimate. The 192 simulated sender/reader streams exchanged 393216 full rows with 12288 heartbeat grants. All passed ASan/UBSan, including early odd and both header modes. Compiled 24 synthetic Blackhole data mover objects. Static CB peak unchanged at 747648 B profiled, 747520 B otherwise. Hardware pending. Also isolated the hit_path reader in the full selection comparison, keeping the scalar path on the control. SWE100 1797655417 recorded another context failure on sympy__sympy-13091 with 132266 input tokens. No individual retries.

#### 05:27 UTC • T128 overlap and partial expert groups

Tail16-third costs about 1184 µs per layer. Issuing weights on first occurrences, skipping reads for inactive rows and reducing SFPU work may save up to 90.5 µs/layer after bandwidth limits, or 2.53 ms over 28 layers. First trial excludes changing MATH shape. See tt/moe/prompt/pipeline.md. Agent estimate 1–2 h, spent .46 h through handoff plus .02 h integration. Hardware estimate .04 h. 534 planner inputs, 245760 selected rows, activation messages through 536 groups, all 23 opt-in schedule pairs, 300 synthetic BH data mover and 18 compute builds. Existing 537 descriptors and 373 preprocessed bodies unchanged in the agent comparison. Replayed the three queue depths with sanitizers here, all lengths 0–179, 64 routing/arrival schedules. CPU suite 320 + 7. No changes to release selection until measurement.

#### 05:27 UTC • Reuse the index query over two pages

Resident probe, 695.53 cycles/page in 1797638775 vs 256 for the four HiFi4 dot tiles. Reusing 8192 operand bytes per pair represents 64 cycles/page at 64 B/cycle. Estimate 0.61–1.37 s at 1M for 20–45 exposed cycles, zero if SFPU limits. Compare the K-loop alone and with adjacent score tiles including wraps. See MULTICAST.md for the control and tests, 36 synthetic BH objects and 36864 symbolic pairs per mode. Work .12 h vs .24 estimated, integration .005 h and board estimate .03 h.

#### 05:35 UTC • Reuse limits and half-full groups

T4096, 28 captured FP32 routes replayed with cumulative TP dependencies. Permuting the next five groups to find another hit in the current panel cost 1.6 µs/layer in the best radius-96 cap-32 schedule, 44.1 vs 45.8 µs predicted gain. A deadline relative to each panel cost ≥16.9 µs past control. Even 1034 hits/layer with zero deferral gives 121.7 µs/layer, falling to 33.0 if other group optimizations save .75 µs. Keep the existing drain sweep, skip the permutation. Planning .10 h vs .12 estimated.

T128, 69.77 of 76.23 groups/lane eligible for 16-row MATH, 12.19 shape changes. A 16-cycle saving across each of 192 dot tiles gives 158.77 µs of service reduction. Shortened SrcB unpacks cover the same time and the DRAM bound caps available savings at 90.5 µs. Forecast 31–61 µs/layer (.87–1.71 ms) if the exposed wait drops .4–.8 µs/group. Tested the actual LLK operand and destination sequences on host. 52 synthetic data mover and 78 compute objects compiled. Dot patch .20 h of the .65 total expert agent hours vs 1–2 estimated, integration .01, device .05 h estimated. Hold default until exact comparisons.

#### 05:36 UTC • DSA rank window

P811008 sampled forecast .112–.199 µs saved per query by ranking within the last cutoff window. See tt/dsa/prefill/MULTICAST.md. Keep a complete fallback for failed repairs and compare bitwise in seven windows. Additional narrow histograms worth .035–.087 µs/query in an instruction estimate, ~.2–.55 s at 1M before overlaps. Revisit after the first trial. Agent .56 h cumulative through the patch, integration .01 h, board estimate .05 h. 10000 UBSan list cases (1276 failed repairs, 106 stable splits), 16960 fast path cases, 1152 rank descriptors, eight synthetic reader and writer builds.
