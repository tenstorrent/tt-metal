# Cascade vLLM checks

Launch from the tt-metal root. The job runner exports the committed model before opening the mesh.
The scheduler smoke uses a seeded host recurrence with a separate model name. Its tokens do not measure Cascade.

```sh
python_env/bin/python -m models.autoports.nemotron_cascade.serving.check
python models/autoports/nemotron_cascade/job.py --timeout 600 --idle 240 -- bash @/serving/smoke.sh
export CASCADE_API_HOME=$(mktemp -d)
bash models/autoports/nemotron_cascade/serving/api.sh "$CASCADE_API_HOME/collect" --collect-only
python models/autoports/nemotron_cascade/job.py --timeout 2400 --idle 600 -- bash @/serving/validate.sh chat point cache api
python models/autoports/nemotron_cascade/job.py --timeout 43200 --idle 600 -- bash @/serving/serve.sh --prefix
```

The local endpoint is http://127.0.0.1:8394/v1 and the served name is `nemotron-cascade-3`. The
checkpoint supplies the original template, `nano_v3` reasoning parser and the request-level
`enable_thinking` option. The card defaults are preserved, including top_k = -1. The API suite alone
turns thinking off. The job directory contains `sampling_counts.bin`, two little-endian unsigned
64-bit counters (host-sampled and total decode steps). Difference the counters around each run.

The adapter maps scheduler slots to physical recurrent slots. A new prompt at position zero resets
a slot, a continuing prompt must match its current length, and a full remap preserves omitted
requests even in a one-row bucket. The default `--prefix` path uses asynchronous decode, resident
greedy and nucleus sampling during prefill and decode, and matched attention/Mamba cache hits.
It normally requests three decode steps per 1,024-token prefill chunk.
With only one decoder and one partial prefill running it can request
twelve when six steps per remaining whole prompt chunk would suffice
to finish the incumbent. See [the staggered tests](#bounded-bursts-with-a-short-generation-and-long-incoming-prompt).
At most two prefill submissions are in flight. An explicit top-k above
one (except the full vocabulary), logprobs and penalties use the host sampler. The generation
speed probes preserve the server's native temperature and top-p. Only the determinism checks
request greedy output. Run `validate.sh` with the desired checks in order. In addition to the
checks above, `probe` exercises staggered sessions and solo replays,
`packed` compares 16 seeded prompts in forward and reverse waves against solo draws,
`mixed` submits a new
32k prompt during 16 generations, and `sweep` visits the configured lengths and user counts.
`quick-sweep` covers the same lengths up to 131,072 while the full sweep adds the maximum
context cases. A quick sweep alone cannot satisfy the requested full sweep.
The runner prints the output directory for each job. A nonzero status from one check is
retained even when later checks succeed. To check the issued decode rows,
KV lengths, observed arrivals and async markers after a clean run, use
`python -m models.autoports.nemotron_cascade.serving.audit JOB --reconcile`
with the validation output directory as JOB.

## Journal (UTC)

* 2026-12-26 01:40:37 to 01:42:15, setup and API collection. Estimated 0.1 agent-hours, actual
  0.027. Collected 22 tests from tt-inference-server main b823d3c0b83b8836fdeed6e8a475a9fd9bdf9b5f
  in an isolated venv. The default prompt for `Test` had 16 tokens ending in 12, disabling thinking
  appended 13. The original template was unchanged.
* 01:42:15, adapter implementation and scheduler checks, estimate 0.3 agent-hours. Avoiding per-request
  physical state copies saves at most the transfer of 23 × 16 × 64 × 128 × 4 bytes per user per chip
  for fp32 SSM state, or 23.6 microseconds at peak for one read and write. The decision is necessary
  for slot ownership independently of the time saved. No speedup claimed.
* 01:46:26, initial adapter and scheduler smoke complete, actual 0.070 agent-hours. Commit
  05da1b3d4e9, 43.0 s including startup and teardown. Plugin 2162f95499e706c55487e6d76afaea5e5d2263cd
  applied the class override in both processes and opened a 1×4 mesh with FABRIC_1D. The engine
  planned 1,050,624 KV tokens. All 115 generated IDs across ten simultaneous requests matched the
  stand-in recurrence, including a 4,200-token prompt crossing the 4,096 chunk boundary.
  15/15 decode steps sampled on host. The engine clamped the card's max_logprobs of 32 to 20,
  so the launcher explicitly sets 20. This was an HTTP scheduling check using host computation.
* 01:46:29, measurement and corruption probes, estimate 0.15 agent-hours.
* 01:49:09, measurements tested on the stand-in, actual 0.044 h. Commit 6170783f846, runner
  elapsed 34.0 s. Streaming counts, timestamps and host step deltas were captured. A local warmup,
  five timed 128/128 requests and staggered concurrent requests completed. No Cascade speed claim.
* 01:48:47, TP4 fabric tail, estimate 1.0 h. Reading all BF16 faces of 84 tiled contributions
  would send 172,032 bytes per rank. Only 5,376 B (B1) or 86,016 B (B16) are live. Two helpers
  gather half each, then multicast over separate ring links in both directions. Payload per link
  is 2,688 or 43,008 bytes, each travelling three hops in aggregate. The busiest link direction
  carries 5,376 B at B1. Relative to the stock 18–23 µs all-reduce in the hardware notes, the
  hoped-for saving is 8–13 µs per layer if the fused B1 tail finishes within 10 µs. This is a
  bound for planning, pending a QB2 measurement. Compute consumes all four BF16 contributions in
  the same rank order on every device, then adds the residual in FP32 before a single BF16 pack.
* 01:57:00, collective completed, 0.137 h. The probe initially missed a compile header
  (6b0dcfbb26d, 10 s). After that fix the B1 check caught 171 mismatches (ecc2a8f9246, 3 s).
  Emulating Blackhole's round-half-up pack reproduced their count and the largest absolute and
  relative error locations. Explicit SFPU ties-to-even conversion in 90818597ca0 produced zero
  difference to FP32 sums narrowed to BF16 across four ranks, both eager and after 200 alternating
  traced launches (B1 2,688/2,688 and B16 43,008/43,008 per chip). Standalone trace replay cost
  15.95 and 21.45 µs per layer, respectively. These include the probe's DRAM input and output,
  so they cannot establish the gain in the fused layer. The two-link ring's max packet size was 4,352 B.
* 01:57:15, device sampler, estimate 1 h. The card's unset top-k is material. At p=.95 the short
  CPU reference included a nucleus as large as 45,853 tokens. To preserve it, exchange all active
  BF16 logits (65,536 bytes per user per rank, split across two links). The minimum two-link receive
  volume is 196,608 bytes per chip per user. A 64-worker six/five/five-bit radix selection finds the
  cutoff. Compute the nucleus in stable vocabulary ID order for equal logits. Use a seed and absolute
  position for each draw. The expected gain is to avoid 262,144 bytes of logits per user per host
  readback plus host sampling, conditional on device selection being faster. Profile the critical
  path before integrating.
* 02:11:43, sampler completed, 0.241 h including queue. Probe 5a633454a3e exposed a
  second-face offset error in the logits relay. Fixed in b917cb4ec5d. Replay at 073db3b0545
  passed both greedy and temperature 1, p=.95 selection against the FP64 oracle on BF16
  logits. Checks include all four chips, initial and 20th traced draws, large seeds,
  all-equal logits and ties across shards. B1 blocking replay was 90.05 µs greedy and
  652.62 µs nucleus. B16 took 787.53 and 9327.16 µs. The resident adapter in 7d0b0aefffe
  implements the plugin's v1 reload contract including page-only changes and compaction.
  Host-only fake backend checks passed for that contract. End-to-end verification pending.
* 02:12:23, sampler distribution, estimate 0.15 h. For B16 partition the draws by row
  across chips. Compute would be 4× faster absent communication. Target 2.6 ms or about
  6.7 ms saved on a B16 nucleus step. Replicate the 64-byte result from each rank by
  fabric and merge the four disjoint selections before updating IDs and positions.
* 02:13:10–02:17:30, shared TP collective pool for B32, estimate 0.10 h, actual 0.072 h
  including the commit queue. Disjoint helpers for the two alternating sites avoid
  allocating 688,128 B per helper at 32 rows. A shared 344,064 B per helper supports
  decode and prefill at the same L1 reservation. At 99cc6e4345b all four ranks passed
  the exact FP32-to-BF16 sum check, including after 200 alternating launches. Per-layer
  trace replay including test IO took 16.10 / 21.31 / 31.37 µs for B1 / B16 / B32.
* 02:19:28, full server attempt, estimate 0.25 h. At 3abba96fe29 startup allocated
  1,050,624 KV tokens. The trace tracker caught a live program-cache allocation in
  the first prefill replay and stopped startup at 02:21:25. This integrated build
  produced no tokens. Prepare every program, including the optional sampler, before
  any trace capture (06091bead75 and c47194f538d). The tracker stays enabled.
* 02:23:08, sampler distribution completed, 0.179 h elapsed including queue and
  overlapping server work. At 1825ec5a843 the B16 nucleus step fell to 2.431 ms
  (6.896 ms saved), greedy to 0.337 ms, B1 stayed near 0.650 / 0.083 ms. The oracle
  also passed with just two active rows in B16 (0.765 / 0.241 ms), and with none.
* 02:23:34, prefix reuse, estimate 0.25 h. A 128-token replay took about 300 ms
  at 99cc6e4345b. Skipping 4,096 tokens could save 9.6 s in a repeated tool turn.
  Save one aligned Mamba state per prompt, before its last input token. A duplicate
  state write costs at least 12,270,592 bytes per chip / 512 GB/s = 24 µs.
  Reserve 128 such states (1.463 GiB/chip) in addition to the full KV pool.
  The scheduler clips attention hits to surviving snapshots matched by exact token
  bytes. Restore reads replace active state reads inside the existing SSD kernels.
* 02:26:10–02:28:50, first real serving run, 0.157 h elapsed since the initial
  launch at 02:19:28, including queue. Snapshot a5f2b6bce90 ran with the asynchronous
  device sampler and prefix caching disabled. Default thinking returned 4 on 2+2 and
  emitted get_weather(city=Paris) with a native tool_calls finish reason. Five warm
  128/128 trials averaged 84.81 tokens/s and 284.19 ms TTFT with 0/635 host-sampled
  decode steps and no preemptions. The B1 128 decode floor is 3.275 ms. Using 3.228B
  active parameters and 31.578B total gives ceilings 346.99 tokens/s and 28.19 ms,
  ratios 24.44% and 9.92%. This misses FUNCTIONAL on TTFT (281.95 ms).
* API 10/22 on a5f2b6bce90. Non-uniform seed reproducibility failed (correctness,
  four outputs for seed 0). Explicit top_k=1 failed (adapter defect, the TT plugin
  internally maps p to 0 and our sampler rejected it). That stopped the engine.
  The remaining top_p=.01 check and all nine penalties failed by unavailable
  service. No score is inferred from those errors. Canonicalize the internal
  top_k=1 pair to the actual greedy path in 36e17092431. All other requests retain
  the previous sampling-parameter validation.
* 02:29:24, batch-invariance diagnosis, estimate 0.25 h. Compare identical seed,
  position and logit rows in the isolated sampler including sparsely populated
  buckets. Repeat the API suite with only a B16 graph to distinguish batch-size
  effects from differences among live rows in the same graph.
* 02:31:44, dual data-movement cores, estimate 0.2 h. The nucleus path adds 567 µs
  over B1 greedy. Splitting the 2,048 local scores between BRISC and NCRISC
  could save about 284 µs in parallel scans. Combine the exponentiation and first
  histogram, then scan just one 128-token group for the winning vocabulary ID.
  The target is at most 405 µs B1, with no changes to masses or counter RNG.
* 02:35:21, standalone probe at 36e17092431 passed with identical seed 0, logits and
  positions across all rows and across B1 and B16 (16, 9, 2, 1, 0 active). Eager
  and after 20 traced launches, every rank matched both the greedy and stochastic
  reference at temperature 0.9. This narrows the seed failure to interactions with
  model outputs or scheduling.
* 02:35:22–02:41:45, diagnostic at 36e17092431. Wall time since starting cache
  implementation was 0.303 h including queues, overlapping 0.206 h of batch
  diagnosis. B16-only trace and prefix caching. One 4,225-token cold request took
  9,196.34 ms to first token. A new independent request reused 4,224 tokens in
  55.34 ms and produced exactly the same 24 greedy IDs (9.141 s saved).
  Sixteen concurrent replays each reused 4,224 tokens. All sixteen agreed with
  each other but differed from solo at generated index 1 (1,032 vs 1,293).
  This is a correctness failure. All 69 decode steps in the probe ran sampling
  on device. The engine recorded 1 snapshot, 17 restores and 71,808 restored
  tokens. The API diagnostic passed 15 tests including explicit top_k=1, top_p=.01
  and all presence-penalty cases. Non-uniform seed determinism still failed.
  The 240 s client deadline interrupted the remaining 6 penalty tests. This
  diagnostic build preceded the accumulation-order and RMS fixes.
* 02:44:47–02:47:48, local HTTP loopback check, 0.050 h (estimate 0.1).
  All ten staggered requests overlapped, including 10,400-token generations.
  A second run matched the first. The harness compared solo and batched IDs,
  a warm session and an independent cold replay, and caught an injected mismatch.
  All 16 decoders had received tokens when the 32k prompt arrived. These are
  client checks only. No device measurements are inferred.
* 02:47:54, the first two-core sampler attempt 3eceb0fa72f returned an impossible
  0x40583d82 for token 1,048. A scalar in front of the NoC page buffers had shifted
  their offsets by eight bytes. Moved it after the pages and added compile-time
  32-byte alignment assertions in 3d75c9c7bb3. Retest pending.
* 02:48:33, plugin route audit, 0.027 h alongside the previous check (estimate 0.05).
  At plugin 2162f95499e, model_runner.py check_perform_device_sampling selects one
  sampler for each submitted step. Prefill is host-only in decode_only mode. With
  this model a stochastic bounded top-k above 1, active penalties, grammar, logprobs,
  allowed or forbidden tokens, min-p, logit bias and other active logits processors
  force host sampling. Unset top-k, explicit top-k 1 and normal top-p stay on device.
  The same applies with request seeds and default seeded_sampling_policy=auto.
  Penalty history uses -1 padding in input_batch.py and precludes the steady overlap
  path in async_decode.py. Device support would need all three penalties. Rebuild
  a prompt-membership bit and generated count per token and row on request reset
  (8 MiB/chip for 16 full rows), then advance counts once per draw. vLLM 0.32
  applies sign-sensitive repetition over prompt and output before frequency times
  output count and presence times output membership. Preserve FP32 adjusted scores
  through selection. Estimate 0.8 h to implement, 0.3 h to check. The card uses
  none of these penalties, bounding the expected card-speed gain at zero.
* 02:49:12–02:53:38, CPU admission and lifecycle audit, estimate 0.12 h, actual
  0.074 h. `python_env/bin/python -m models.autoports.nemotron_cascade.serving.check_scheduler`
  runs the plugin's TTScheduler with simulated model outputs and the live capacities,
  including async scheduling, the 16-row cap and 1,050,624 tokens of KV. After 16
  users enter decode, user 17 waits until a running slot frees. Equal 1,024-token
  outputs admitted the incoming 32k at step 1,024. One 512-token output admitted
  it at step 512 with 15 users still decoding, at steps 514, 517 and 520 among
  eight 4,096-token chunks. Aborting an in-flight row at step 5 admitted it at 6.
  All scenarios peaked at 16 active, no preemptions. The mixed client runs both
  the equal and staggered finish patterns and records the observed interval to
  the first finish separately from the rest of incoming TTFT.
* Only vLLM owns the adapter. Its serial forward path updates the full physical
  slot permutation at submission, while asynchronous readback operates on an
  independent host copy ordered on CQ0. A client cancellation releases the
  current owner and the plugin drops late output. The adapter invalidates resident
  inputs on prompt execution and active-row release, complementing the plugin's
  mandatory reload. Padding no longer allocates random streams. The adapter
  should not be called directly by multiple independent submission threads.
* 02:54:50–03:03:59, collective timing, estimate 0.15 h, actual 0.153 h including
  queue. Instrumentation 72a522f1adb verified with synthetic wrapped counters,
  profile 61f136bc244. Last-worker tail in cycles on the last-producing chip at B1
  for publish / wait / peer reads / add and store was 502/1,678/3,610/1,613 M,
  532/1,876/3,602/1,601 E and 521/1,949/3,608/1,574 GQA. Eager launch skew
  made the earliest rank wait up to 31,073 cycles. The final rank waited just
  1.24–1.44 µs at 1,350 MHz. Peer reads are the largest tail on the critical
  path at 2.67 µs. Halving their number could save about 62 µs over 52 layers.
* 03:00:06–03:00:11, the aligned dual-DM retest 3d75c9c7bb3 still failed B1
  greedy. Rank 0 reported 1,293 vs expected 1,048, with reference BF16 logits
  7.3125 vs 11.9375. Restored the exact passing 36e17092431 files in c41ab3c0d0c.
  This attempt occupied 0.49 h elapsed including a 0.19 h wait and overlapping
  server work. The alignment change alone was insufficient.
* 03:01:16, estimate 0.35 h plus 0.15 h validation. Try B1 scoring on all four
  vocabulary shards, activated only by the standalone sampler's --shard-vocab.
  Keep Q40 weights, rank and ID ordering, tie counts, Philox draw and the exact
  Oracle tests. At 512 vs 2,048 scores per worker the parallel scan floor from
  the previous 650 µs and 83 µs greedy is roughly 142 µs plus fixed costs. Six
  tiny rank exchanges (1,120 bytes per sender before replication, down from
  65,536) imply a 200–300 µs target, saving 350–450 µs. Test all four owner
  ranks on a uniform distribution with the nucleus boundary inside a tie.
* 03:04:33, estimate 0.10 h, B1 TP helper read optimization 6bebca19eaf.
  Reserve CB34 early. Copy the local rank's two active 32-byte faces while the
  helper is sending, then read each of the three remote 64-byte pairs together
  and scatter faces locally before the unchanged FP32 rank-ordered sum.
* 03:05:53, verified the C++ sharded rank selector over 100,000 randomized
  masses and tie counts against one 128-bit CDF draw using a CPU mock exchange.
  The precise test used `target = (uint128(total) * random) >> 32`, the same
  tie truncation and arithmetic ordering on every rank.
* 03:06:18–03:08:55, scheduling experiment, estimate 0.12 h, actual 0.044 h.
  A 4,096-token chunk occupies around 5.1–6.0 s at the first grouped prefill's
  160–187 ms per 128. With the plugin's default 2:1 prefill/decode interleave,
  a decoder could see roughly 0.08 tokens/s during a 32k prefill. A threshold
  alone was ignored for a single visible prompt by vLLM's scheduler. Set the
  budget to 1,024 tokens and interleave 12 decode steps after each prefill.
  At 54 ms B16 this predicts 5.6–6.2 tokens/s with a longer incoming TTFT.
  The CPU schedule test still verifies the old policy. Under the candidate,
  sixteen 128-token prompts start in two groups of eight. User 17 waits until a
  slot frees. The equal control allows 12 more decode steps as group two exits.
  Staggered and cancelled runs both permit 372 decoder steps while prefill is
  pending, in 31 bursts of 12. All six CPU checks had zero preemptions.
  The no-argument serving launcher now selects asynchronous decode with prefix
  caching and device sampling. Host-only sampling remains a diagnostic option.
* 03:10:34–03:10:52, 6bebca19eaf, B1 collective 14.47 µs including test
  IO vs 16.10 µs, 1.63 µs saved per layer vs 1.2 expected. B16/B32 measured
  25.94/31.80 vs 21.31/31.37 µs. Every output on all ranks matched before
  and after 200 alternating layers. Elapsed 0.105 h including the device queue.
  B1 sharded sampler passed every rank against the FP64 oracle before and
  after 20 trace replays. Uniform-logit tie-boundary checks selected IDs
  776, 57,495, 92,027 and 107,428 across the four owners. Greedy 60.16 µs,
  nucleus 422.79 µs vs 649.81, saving 227.02 µs (less than estimated).
  Repeated seed 0 and temperature 0.9 gave 59.66/427.51 µs. B16 343.91
  and 2,465.88 µs, all active/padded cases passed. Elapsed 0.16 h including
  verification and queue. Select the sharded B1 algorithm by default.
* 03:11:08, estimate 0.07 h. After warming all decode buckets and prompt
  variants, pre-capture the intermediate and final traces for each enabled
  prompt length. This moves lazy capture out of the first live request.
* 03:12:39, d5dc2cb3865 CPU mock verified eager-before-capture ordering and
  length 32/128/1024 intermediate and final traces. Elapsed 0.025 h with queue.
* 03:12:03–03:13:28, generator cross-check preparation, estimate 0.1 h, actual
  0.024 h. The loopback fixture independently reproduced all 26,720 IDs from
  ten staggered requests via cold, 1,024-token prompt chunks and one-token
  decode. To compare against actual hardware, set CASCADE_COMPARE_GENERATOR=1
  for `validate.sh probe`. The script reclaims the server's mesh first. It
  invokes the generator directly, using its logits and host argmax for every
  output in the first live record. An accepted JSONL can also be passed as
  CASCADE_PROBE_BASELINE for comparison against an earlier live run.
* 03:14:11–03:24:24, estimate 0.15 h, elapsed 0.17 h overlapping CPU
  checks. Added worker and rank timing f0c6cd79bfa. Slurm socket timed out on
  the allocation check, so no boards opened for this attempt. The initial
  72748bd7944 server queue entry failed the same way at 03:24:44. Resubmitted
  the same server command at 03:24:47 with the identical preflight checks.
* 03:17:14–03:20:16, CPU sampler audit, estimate 0.10 h, actual 0.051 h.
  On BF16-cast fp32 short, agent and long score rows the C++ Q40 nucleus
  probabilities differed from a float64 exponential on those same logits
  by 0.00001710, 0.00000207 and 0.00000157 mean total variation at T1 and
  p=.95. Worst across all three was 0.00004089. Five short positions changed
  the exact cutoff, no agent or long positions did. Rounding the LUT index
  gave 0.00000882 on short, 256-point linear interpolation gave 0.00000237.
  Leave both out pending any evidence that this small numerical effect merits
  changing draws or adding interpolation work. These comparisons exclude
  errors in the model logits themselves.
* 03:20:50, estimate 0.20 h. The Q40 threshold fits the first maximum ID
  exactly when it is at most 2^40. Verified this equivalence for all 2,895
  scored distributions at T1/.9/.1. At T1 the remaining radix passes and CDF
  draw are unnecessary for 29/128 short, 422/479 agent and 334/358 long rows
  in these fixtures. A peak shortcut could remove about half of B1's 363 µs
  stochastic overhead per qualifying step. A 14.8-logit gap test before any
  mass calculation would cover only 0, 26 and 42 rows respectively.
* 03:23:00, estimate 0.15 h. Sending B16 logits to the sampling rank alone
  reduces the replicated 3 MiB received per chip to 768 KiB, with a 48 KiB
  L1 saving per worker. The full B16 all-padding time was ~180 µs, a target
  of 60–90 µs saved. CPU route enumeration matched rank and worker counts
  at all sixteen batch sizes. Separately, distribute LUT traffic over eight
  banks, targeting up to 14 µs saved on 64 simultaneous 16 KiB reads from
  one bank at a nominal 64 GB/s per bank. Both ideas and the peak shortcut
  are opt-in while testing.
* 03:26:04, E B1 after the helper read change, 72b9be2ee74 critical rank
  publish/wait/peer reads/add and store 523/1,881/1,593/1,580 cycles. Reads
  1.18 µs vs 2.67 µs at 61f136bc244, a 1.49 µs reduction.
* 03:28:33–03:30:35, 72748bd7944 live attempt. Four-chip worker programs
  104–110 failed compilation during decode warmup. Static CB end 1,197,056
  overlapped a sampler inbox at 1,138,496. The runner reset the chips.
  44713fc3bc2 aliases non-overlapping attention input and QKV lifetimes.
  91fe79db28d reserves sampler L1 before any sampled forward, including
  direct trace creation. CPU order mock passed both sampled and logits-only
  paths. Estimate 0.05 h, actual 0.034 h attempt plus 0.016 h reservation fix.
* 03:32:31–03:33:20, 0.014 h CPU scheduler study (estimate 0.05 h).
  With 16 simultaneous 128-output requests, the 1:12 policy used B16 for
  115 steps and B8 for 24 at P128. P4096 used 434 B3, 317 B2 and 96 B1
  steps. At P32768 and P131072 the next user's prefill outlasted all 128
  outputs, giving 2,032 B1 steps. No preemptions. The simulated 1:5 policy
  increased P4096 peak active requests from 4 to 8. These are schedule
  counts only. The live benchmark retains client-side timestamps.
* 03:33:27–03:33:49, b92fb278f3f, 0.006 h device time after a 0.109 h queue.
  Total elapsed since shortcut, owner and LUT work began, 0.216 h. All
  activity, reload, slot, padding, seed, rank and tie checks passed. Exact
  uniform p=1/131072 and one extra Q24 unit selected 0 and 1 respectively.
  Singleton on rank 3 stayed exact for 100 replays, 210.96 µs vs 408.89 µs
  with a larger nucleus, in line with the 182 µs estimate. B1 greedy 51.44 µs
  and repeat 44.10 vs 60.16/59.66. B16 greedy 278.60/278.55 vs 338.89/343.34.
  Stochastic B16 2,577.84/2,447.68 µs vs profiled 2,490.73/2,629.22,
  no consistent gain. All-padding 124.49 µs vs 180.18.
* 03:34:10, estimate 0.16 h. B1 root histogram multicast 114,209/109,169/
  117,112 cycles, 252.2 µs at 1,350 MHz. Four B16 rows per rank make this
  ~950 µs. Route each 8-byte bin only to its actual reducing worker, retaining
  alignment and the integer summation order. Expect 165–220 µs B1. Also
  fold the first histogram into exponentiation to save one pass over scores.
  The fresh loop could save a portion of 24,940/90,650 cycles for B1/B16.
* 03:36:56–03:37:52, estimate 0.06 h, actual 0.016 h. With the faster
  1,024-token prefill, 4a44cfa2e4e measured 13.958 s for 32k and 34.186 ms
  at B16/P4096 before sampling. Allowing 37 ms for a sampled step, interleave
  four after each chunk. Expect 124/(13.958 + 124 × .037) = 6.69 tokens/s
  during the new prompt with ~9.2 s off TTFT vs 1:12. The same scheduler
  tests passed for the original, 1:12 and 1:4 policies and both staggered and
  interrupted schedules inserted exactly 124 decode steps on 1:4. HTTP
  loopback now also checks client-observed peak and average decoding users.
  Delivered tokens per submitted decode step exclude the prefill outputs.
* 03:38:45–03:49:44, 4a44cfa2e4e, estimate 0.20 h, elapsed 0.183 h.
  Server at 16 users and 1,048,576 context with BULK=1, FP32_RESIDUAL=0
  and ordinary BF16 head, default thinking on. Native get_weather(city=Paris),
  2+2 final answer 4 and nonempty reasoning passed. One warmup then five
  distinct prompts gave 173.5267 tokens/s/user and total (5.7628 ms per
  token), TTFT 100.129 ms, host sampling 0/635 steps, no preemptions.
  The convention's ceiling ratios are 50.01% and 28.15%, FUNCTIONAL.
  The explicit 174 tokens/s and 56 ms gates both missed on this run.
  For 4,225 tokens, cold TTFT 1,795.68 ms vs 42.59 ms on a 4,224-token
  prefix hit. All 16 simultaneous warm requests and the single warm
  request matched every one of the 24 cold IDs. 71,808 prompt tokens
  reused, no preemptions, host 0/81. All 22 parameter tests passed in
  497.18 s, including mixed seeds, top_k=1 and nine penalty cases.
  Total host 7,447/15,083 across chat, warmup, speed, cache and API.
  Snapshot directory 20261226-033845-4a44cfa2e4e.
* 03:42–03:48, prefill sampler estimate 0.20 h, 0.10 h through ec73ab913bb.
  In a four-thread CPU replay of 60 post-warmup BF16-cast short goldens,
  the TT plugin's native unbounded top-p draw at T=1 and p=.95 took
  10.318 ms median, including a separate sort probe at 7.885 ms.
  Argmax alone took 0.110 ms. This suggests at least 9 ms off TTFT with
  one B1 device draw, plus the cost of copying and untilizing 8 MiB of
  prompt logits. CASCADE_DEVICE_PREFILL=1 opts into this path on --prefix.
  The existing TP4 sampler accepts any row in the final 32-row tile.
  Prompt draws carry their own params in unused metadata while preserving
  the decode table. Incomplete chunks skip projection without advancing
  RNG. CPU mocks passed mask, host fallback, seed ownership and slot moves.
* 03:49:44–03:50:54, shutdown investigation, estimate 0.05 h, actual
  0.019 h. Although the prior server's shell exited 0, the API log recorded
  a forced kill of EngineCore pid 234745 at 03:49:39 before model close.
  The next job 3687fad2eb7 reported an Ethernet timeout. vLLM's default
  --shutdown-timeout 0 leaves no interval between sending SIGTERM and
  killing the process. Commit 390da5d3e22 sets 60 seconds so worker.shutdown
  can release traces and then close the mesh.
* 03:51:06–03:51:44, CPU timing instrumentation, estimate 0.05 h,
  actual 0.011 h. Each client trial now differences the vLLM Prometheus
  sums and counts for TTFT, queue, prefill and decode. CASCADE_PROFILE_PREFILL=1
  adds a binary counter for adapter calls and submitted nanoseconds. On a
  one-chunk prompt the final draw or logits transfer is synchronous.
  For longer requests earlier chunks may overlap host processing. Loopback
  and the counter-enabled reload fixture passed.
* 03:52:35–03:52:56, 2964e051829, scatter and fused histogram tests.
  Device 0.006 h, 0.313 h elapsed since work began including the server
  queue. The 3 multicast stages on the B1 root went from 340,490 cycles
  combined to 26,069 by sending each bin only to its reducing core.
  With owner-only transfer, banked lookup and singleton shortcut, B1
  stochastic replay was 162.91/164.31 µs before folding in histogram 1,
  then 152.97/151.37 µs after, against 408.89 µs. B16 stochastic took
  1,443.26/1,521.57 then 1,395.77/1,518.21 µs against 2,577.84/2,447.68.
  Singleton B1 took 90.24 then 80.26 µs. Both modes passed activity,
  padding, reload, uniform boundary, tied logits, seed and owner tests
  at all four ranks. Promote all four optimizations together, reducing
  the sampler inbox reservation by 48 KiB per worker and predicting
  182–185 tokens/s if the measured decode time drops by 0.27–0.34 ms.
* 03:54:07–03:56:19, served floors and full-window client, estimate 0.12 h,
  actual 0.037 h. The 1,048,576-token window includes outputs. Record the
  infeasible 1,048,576+128 point explicitly and run distinct 1,048,448+128
  requests at both user counts plus 1,048,575+1 at one user. CPU-only
  check_scheduler.py --sweep observed no preemptions. Sixteen 131,072+128
  requests used 2,048 chunks then 2,032 total decode steps, peak two active.
  Sixteen 1,048,448+128 requests used 16,384 chunks, 2,032 decode steps,
  peak one active. The single 1,048,575+1 request used 1,024 chunks. Live
  measurements pending. Loopback tested boundary reporting on a reduced
  context along with the normal concurrency, cache and corruption checks.
  Read a result with python -m models.autoports.nemotron_cascade.serving.summary
  path/to/sweep.jsonl, adding --bfp8 up down head for the storage formats
  actually enabled. The 4a44cfa2e4e BF16 run reported 3.27477 ms decode
  floor, 56.83% attained. For TTFT, the larger of 1.30426 ms FPU and
  31.53585 ms one weight read plus the decode step gives 34.81062 ms,
  34.77% attained.
* 03:59:01–04:01:13, ec73ab913bb, 0.036 h device, total 0.32 h
  from the start of the prefill sampler including 0.18 h of queueing.
  All 10 greedy lengths passed, including row 0/15/16/31, 1,024, 1,153
  and a restored snapshot from an unprojected intermediate. All six
  128-token stochastic draws matched FP64 on returned logits. Separate
  route logging matched the timed logits across the entire vocabulary.
  The golden averaged 107.09 routed experts per layer, 109.43 slices with
  row splitting, 69.450 ms trace and 5.874 ms copy. The exact five point
  prompts of 4a44cfa2e4e averaged 91.06 routed experts and 97.31 slices,
  66.475 ms trace plus 5.212 ms logits copy. Device draw took 1.144 ms
  including dispatch and ID read. Direct trace through ID read averaged
  68.057 ms. With 10.318 ms CPU sampling, estimated savings 14.386 ms
  already, before f13430c5f65. This is a different model commit from the
  HTTP baseline. The measurements isolate overhead on identical prompts.
* 04:01:24, estimate 0.12 h. At most 0.721 ms of the prefill sampler's
  1.144 ms lies outside its 0.423 ms kernel replay. Try one more capture
  after warmup with CASCADE_TRACE_PROMPT_SAMPLER=1, hoping to remove
  0.3–0.6 ms of dispatch work. This adds no new buffers. CPU warmup
  and reload tests passed. A repeat of the CPU sampler timings with
  serving/host_probe.py gave B1 9.182 ms and B5 31.173 ms median in
  concurrent CPU traffic.
* 04:05:58–04:06:42, seeded cache check, estimate 0.05 h, actual 0.012 h.
  The cache mode adds 64 default-policy tokens after 2,065 inputs with a
  fixed 59-bit seed, repeated in eight staggered sessions. The cold run
  has two 1,024-token intermediate chunks. It must draw exactly the same
  sequence as the warm 2,048-token hit that starts on a 17-token tail.
  CPU loopback passed. Expand standalone coverage across partial 128-token
  tails through row and face boundaries. All profiling queries and client
  input construction stay outside each HTTP latency interval.
* 04:13:13–04:13:24, 0.003 h device on ec73ab913bb with the combined
  sampler flags. All 32 face rows matched greedy and FP64-oracle
  nucleus draws. The resident greedy draw retained its parameters.
  The complete B1/B16 suite passed again at 154.07/152.42 µs and
  1,396.00/1,488.86 µs stochastic. This is the sampler promoted in
  f13430c5f65, including exact prompt-row selection.
* 04:10:30–04:12:25, estimate 0.06 h, actual 0.032 h. Eight fresh
  simultaneous 128-token requests could use a single 1,024-row expert
  pass, with independent Mamba states, one attention page per request
  and row 127 of each page gathered by the head. That would require page
  and state reset handling or eight launches of each mixer per layer.
  At 420 ms for 1,024 tokens, break-even is 52.5 ms per prompt even before
  the extra work. Reassess against the optimized traces before attempting
  a 1.2–2.2 h rewrite restricted to this shape.
* 04:12:25–04:14:22, estimate 0.12 h, actual 0.033 h. Enable
  CASCADE_PROFILE_DECODE=1 for a diagnostic server, then run
  python -m models.autoports.nemotron_cascade.serving.step_timing
  step_timing.bin --requests mixed.jsonl. It records submit times,
  returns from the existing read event path, active rows, bucket and
  reloads. No new TT synchronizations. A positive delay from return to
  next submit is a lower bound on exposed host work. A submit before
  the prior return counts as overlap. Prefill breaks these intervals.
  CPU tests passed for synthetic overlap and a 3 ms host gap, plus
  the adapter's reload, cancellation and mask fixtures. Diagnostic
  recording is off by default.
* 04:14:52–04:15:56, generator handoff guard, estimate 0.025 h,
  elapsed 0.018 h. Before the independent generator comparison the
  validation script now inspects the server log for a forced worker
  kill, then checks board availability and allocation. Replayed the
  guard against both a known forced kill and a normal exit.
* 04:19:54–04:20:05, 031b478b396, extra prompt capture, 0.003 h
  device, 0.31 h elapsed since work began including queue. All rows
  and rank comparisons passed with and without the trace. Median
  time from parameters to ID read 451.72→342.99 µs stochastic and
  579.10→389.69 µs greedy. These include the host launches in
  isolation. A preceding prompt already overlaps most of that work.
  Leave the extra capture off pending direct serving evidence.
* 04:23:34–04:24:04, 76ac20c4e90 diagnostic, estimate 0.10 h, elapsed
  0.14 h from submission at 04:15:48. Startup stopped at
  weight_cache.py:115 with __getitem__ incompatible arguments before
  any requests. Retry with corrected shape handling in c57a960995b.
* 04:22:45, B16 sampler estimate 0.20 h. Each rank draws four rows
  serially. Assign rows 0 and 2 of each rank to BRISC and 1 and 3 to
  NCRISC. The two processors use private scratch and barriers. Each
  runs the exact single-processor algorithm for its assigned rows.
  The 1,396 µs baseline includes 123 µs for an all-padding replay,
  giving an ideal 760 µs if the remaining work halves. Target
  820–1,000 µs. Existing B16 worker CB0 has 512 KiB, large enough
  for a 128 KiB NCRISC scratch area. Only the fabric helpers were
  using CB0. No additional tensor L1 reservation, one extra local
  semaphore per worker.
* 04:26:01, eval occupancy accounting, estimate 0.15 h. Masked prompt
  chunks can return before device completion. With both profile toggles on,
  step_timing.bin now records P before a prompt submission and F after
  adapter return. CASCADE_PROFILE_PREFILL_EVENTS=1 also enqueues a CQ0
  completion marker after calls ending in an intermediate row. A background
  thread records E after the event fires. Never wait on the serving thread.
  Use the union of prefill_intervals over the measured period. This is a
  host-observed occupancy proxy. For a ~400 ms chunk, target <0.4 ms of
  submission overhead and <1 ms timestamp error. Calibrate with check_events.
  A CPU fixture held an unsignaled event open while the caller submitted a
  second prompt and verified overlap after draining. The prefill_counts.bin
  counters use six little-endian unsigned 64-bit integers in this order.
  Final host draws, final device draws, intermediate rows, prompt tokens
  submitted, generated tokens replayed, restored recurrent tokens.
* 04:25:18–04:33:05, canceled only the pending c57a960995b diagnostic
  after BFP8_B head accuracy exceeded the chat p95 bound. No board time.
  Requeued c57a960995b chat, point, cache and mixed with BF16 head,
  FP32 residuals, BF16 experts, bulk and prompt sampler enabled, trace
  allocation tracking and both adapter timing probes. Estimate 0.10 h
  on the boards plus queueing.
* 04:34:46–04:35:10, mixed head traffic accounting, estimate 0.01 h,
  actual 0.007 h. The --mixed-head flag of serving.summary includes
  64 BF16 tile columns and 960 BFP8_B columns per rank, 1,148 bytes
  per tile on average. The CPU fixture checked the B1 128-token step
  floor against 4a44cfa2e4e output. It changes from 3.27477 to 3.12357 ms.
  Selecting --bfp8 head at the same time failed as intended.
* 04:22:45–04:36:20, e9a9bc7931b B16 parallel row sampling, actual
  0.226 h including 0.160 h queued. Full stochastic replay took
  826.56 µs vs 1,396.00 µs serial per rank. Repeated logits took
  835.16 vs 1,488.86 µs. Greedy took 205.19 vs 278.90 µs.
  B1 stochastic was 155.15 and 153.43 µs. All four ranks matched
  the baseline token IDs and metadata in every replay, including the
  0xf0f0, 0x0f0f, 0xaa55 and 0x1991 mixed draw masks. Each of the
  32 possible prompt tile rows passed greedy and nucleus checks.
  Enable this split by default at B16. B1 uses the same shader and
  buffer allocation as before. The standalone sampler permits
  --no-parallel-rows for a paired diagnostic.
* 04:40:49–04:44:05, c57a960995b diagnostic, 0.054 h on device and
  0.183 h including queue. Default thinking, answer and tool checks passed.
  Five uncached 128/128 HTTP requests gave 184.3731 tokens/s and 56.0348 ms
  mean TTFT. The 346.9904 tokens/s and 28.1946 ms convention gives
  COMPLETE. The run spec TTFT gate missed by 0.0348 ms. Adapter 48.6755,
  HTTP 2.5870, engine 1.5011, queue 0.0352 and prefill scheduling 3.2360 ms.
  Trial two included 7.7971 ms of prefill scheduling. It remains included.
  Cold 4,225 TTFT 1,238.07 ms, warm 30.05 ms, exact IDs across 16 warm
  users and a separate 2,065-token seeded prompt with eight staggered hits.
  All 25 hits restored 88,192 tokens. Whole server host 0/3,280 decode
  steps, point 0/635 and both mixed runs 0/1,158 and 0/1,031, respectively.
  No preemptions. Shutdown closed the TT mesh and returned status zero.
* 04:42:51–04:43:59, c57a960995b mixed timings included above. At 16
  clients the new 32,768-token prompt took 31.892 s to first token,
  including 21.687 s waiting for admission. Existing users had at least
  45.40 tokens/s. Fully occupied B16 mean step period 21.367 ms,
  host submit 0.060 ms, exposed gap 0.0031 ms, 1,013/1,015 overlapped.
  With a shorter client freeing the first slot, TTFT was 23.978 s,
  including 10.894 s waiting. Existing users had at least 30.19 tokens/s
  across the request, and 9.55 tokens/s while the new prompt ran after
  that slot opened. The 4:1 policy can likely drop to 3:1, projected
  at 93 / (13.084 − 31 × 0.0214) = 7.49 tokens/s and 0.66 s faster TTFT.
* 04:44:06–04:44:19, e9b367ca60c event calibration, 0.304 h since the
  04:26:01 estimate including queued time. Marker submission median 39.391 µs
  and maximum 65.104 µs. Completion disagreement with blocking sync median
  18.535 µs and maximum 24.888 µs. Unmarked 16 and 128 repeats of a real
  prompt expert took 27.4481 and 218.8938 ms. Marked took 27.4446 and
  218.9484 ms. Every output on all four chips was identical.
* 04:43:15–04:45:30, depth bound, estimate 0.06 h, actual 0.038 h.
  At c57a960995b, 30 pending prompt chunks took 29.5 ms to enqueue and
  waited 9.426 s for the final draw. A later arrival or cancellation
  could queue behind the entire prompt. Now the next prompt chunk can
  submit before the preceding marker is awaited. Limit two in flight.
  The profiler reuses the same marker without altering scheduling.
  CPU mocks passed queue order, cancellation drain, asynchronous
  accounting, no duplicate markers, prompt masks, remap and seeds.
  Enable the device prefill path and 3:1 scheduling for validation.
  vllm_tt_plugin/model_runner.py already runs final prompt draws
  synchronously under --async-scheduling. No separate first-step mode.
* 04:47:11–04:48:20, CPU scheduler and validation counters, estimate
  0.03 h, actual 0.019 h. The 3:1 policy passed equal lengths,
  staggered finishes and cancellation with 93 interleaved decodes while
  15 users continued. No preemptions or dropped requests at P131072
  (peak two active) and P1048448 (peak one) for 16 simultaneous inputs.
  The one-user P1048575+1 path scheduled 1,024 chunks. Added
  validation.jsonl rows before and after each check. A synthetic
  failure preserved exit status 1, host 3/9 and the elapsed interval.

* 04:48:35–04:52:30, paired teacher replay tooling, estimate 0.12 h,
  implementation and CPU checks 0.065 h. Every turn of both 4a44cfa2e4e
  short SWE tasks reconstructed from chat history and the original
  template matched the logged prompt and response lengths, 71 replies
  and 20,174 generated tokens. Those logs omitted sampled IDs. Use
  --recorded-ids on new SWE2 reply logs for exact replay. Estimate
  5–7 min per build for 20,174 host-logit steps and 5.29 GB per output.
  The CPU test compares exact BF16 vectors using double-precision KL,
  detects deliberate token and position corruption and recovers both
  controlled top-1 changes. Added a separate quick sweep for earlier
  evidence before capacity-length trials.

## Paired diagnostic replay

Run this separately from any normal traffic or benchmark. Only
`validate.sh replay` selects the teacher adapter. A request cannot
enable teacher forcing. The server requires a local plan containing the
exact prompt and reply IDs. The client sends only prompt IDs and ordinary
generation controls. Each HTTP call requests one logprob to route logits
through the normal host compatibility path. The adapter verifies the
request, saves each original vector losslessly before substituting the
next teacher ID and checks that the subsequent decode receives that ID
at its absolute position. The HTTP client verifies the full returned
sequence. Tool outputs remain in prompts and receive no scores.

```sh
python -m models.autoports.nemotron_cascade.serving.replay prepare --recorded-ids "$REPLIES" "$PLAN"
CASCADE_REPLAY_PLAN="$PLAN" CASCADE_BFP8_HEAD=0 python models/autoports/nemotron_cascade/job.py --rev "$REV" --timeout 3000 --idle 300 -- bash @/serving/validate.sh replay
CASCADE_REPLAY_PLAN="$PLAN" CASCADE_BFP8_HEAD=mixed python models/autoports/nemotron_cascade/job.py --rev "$REV" --timeout 3000 --idle 300 -- bash @/serving/validate.sh replay
python -m models.autoports.nemotron_cascade.serving.replay compare --equal-columns 2048 "$CONTROL" "$TRIAL" "$OUT"
```

The two job directories provide CONTROL and TRIAL. The output has a
row per reply token containing both top-1 IDs and KL(control ∥ trial).
The CLI reports agreement, mean, p95 and worst KL for each trajectory
and the combined sample. Preserve the accepted output for future pairs.
* 05:00:37, queued d6654d01b53 validation, estimate 0.45 h. Board
  start 05:01:21. Default mixed head, BF16 experts, FP32 residuals and
  bulk prompts. API, probe and independent generator follow the point
  and mixed load. Profilers enabled including CQ0 prompt observations.
* 05:04:48–05:06:50, SWE host and suffix accounting, estimate 0.06 h,
  actual 0.034 h. 4a44cfa2e4e recorded 1,554,849 prompt and 1,480,192
  cached tokens over 71 turns. New suffixes p25/median/p75/max were
  410/633/1,379/5,402. Existing dispatch counts for T1024/128/32 are
  41/273/15. T1024/512/256/128/32 predicts 41/27/35/95/15. At
  210/116/69/45/21 ms per chunk this saves 2.463 s on that workload.
  Warm CPU runs on the same messages spent 3.64–3.90 s in tokenization,
  54–59 ms in template rendering and 43–46 ms clipping prefix hits.
  Request encoding, JSON parsing, tensorization and prefix comparisons
  together were below 175 ms. The server now captures the optional
  512/256 variants with and without final projection after bulk capture.

## Repeated chat tokenization

The default `serve.sh --prefix` uses the registered Cascade tokenizer
with a subclass of the pinned HF renderer. Set `CASCADE_CACHE_CHAT_TOKENS=0`
to disable the in-process chat cache. Diagnostic launches use the
original tokenizer. Each chat is rendered in full. The cache compares
the complete UTF-8 text of an earlier request with the new prefix.
An exact match returns a fresh list without BPE work. An extension
re-encodes the explicit `<think>` delimiter and suffix. Responses, future messages, names and
hashes cannot supply any unmatched token. The API cannot inspect the
cache. Each returned list is independent. The cache holds up to 16
entries of at most 512 KiB of UTF-8 and 131,072 int32 IDs per entry
in each tokenizer instance, at most 16 MiB plus container overhead.
Entries expire five minutes after insertion, with no extension on a
hit. Expired data is purged on the next eligible lookup. Idle instances
can therefore retain it longer. Entries never enter serialized copies.
As with other prefix caching, timing can reflect prior matching work.
Use the ordinary uncached tokenizer where such reuse is undesirable.

* 05:08:10–05:13:34, tokenizer reuse prototype, estimate 0.12 h, actual
  0.090 h. The CPU-only `serving.check_tokenizer` matched the unmodified
  HF tokenizer for all 71 previous SWE turns. 69 exact hits reused
  1,484,977 tokens. Template + tokenizer time fell from 4.554 s to
  0.381 s. Guard tests cover escaped delimiters, whitespace, Unicode,
  thinking off, template and tool changes, no match, truncation,
  special-token options, settings changes, expiry, eviction, concurrent
  users and independent results. HF rejected a duplicated truncation
  kwarg with a TypeError and the wrapper preserved that outcome. The
  registered vLLM tokenizer and renderer passed control requests.
  These are CPU measurements. No live speed gain claimed.
* 05:11:19, d6654d01b53 validation through the API stage. All 22 checks
  passed in 430.89 s. Host 8,888/13,947 API decode steps. Five cold
  128/128 requests averaged 50.57867 ms to first token and 192.89444
  tokens/s, host 0/635. Adapter 44.32001 ms, measured HTTP overhead
  including the engine 6.25865 ms. Cache hits reproduced all greedy and
  seeded IDs, host 0/214. The 4,225-token request gave 839.65 ms cold
  and 26.46 ms warm. Equal and staggered mixed waves had host 0/1,156
  and 0/1,029. Arrival TTFT 27.494 and 18.906 s. Once the first
  staggered client finished, each continuing client sustained 10.70
  tokens/s during the 32,768-token prompt.
* 05:16:37–05:21:10, end of d6654d01b53 validation. Serving probe
  313.837 s, 0/37,491 steps on host. All 26,720 staggered token IDs
  matched solo and the separately loaded generator, including two
  10,400-token generations. The 30k session matched cold after reusing
  29,952 tokens, and matched uninterrupted continuation. Both the
  server and the generator released the mesh cleanly. Total validation
  05:00:37–05:21:10 including queue, estimate 0.45 h, actual 0.343 h.
* 05:26:40, paired SWE2 replay queued. d6654d01b53, same adapter
  and prompts in both, BF16 control and mixed head trial. Exact raw IDs
  from both trajectories, frozen in 83 turns, 2,224,292 input and 19,449
  model tokens. Plan SHA256
  `cad6009ddad4e9672d040a8eff4140b45f1471ec7eaf2f04bbc421054a8d16d6`.
  Estimate 0.27 h for the pair excluding the queue.

### Prompt exchange experiments

* 05:23:34–05:29:35, paired TP receive striping. Estimated 0.42 h
  including validation, implementation 0.100 h. Disabled by default
  until measured. Existing sender accepts 42 BF16 tile columns per
  link. One receiver serves 3 × 42 × 2048 B per 32-token row on each
  link, a 5.97 µs read floor at 1.35 GHz × 32 B/cycle. Four-way
  rotation risks a race with the preceding or following decode program
  in the same pool. The safe two-way split by source rank keeps the
  first pair and last pair of destinations disjoint, requires one
  extra 32-bit global counter at each site, and lowers the heaviest
  receive read to 2 × 42 tiles, or 3.98 µs. Each site waits on the
  counter at the payload destination itself and forwards readiness
  only after all arrivals, preserving output order. Read-side bound
  7.96 µs per layer at 128 and 63.7 µs at 1,024, or 0.414 and
  3.31 ms across 52 blocks. Estimate ~0.20 and ~1.6 ms net after
  overlapping transfers and the additional local handshake. Exercise
  `tt.test_prompt_projection --cases post direct --fp32 --profile
  --benchmark --compare-stripe --length 128` and repeat at 1,024.
* 05:30:29–05:34:03, direct worker-pair delivery. Estimate 0.27 h
  including validation and implementation, implementation 0.060 h.
  `CASCADE_TP_WORKER_PAIRS=1` sends each 4,096-byte fabric packet to
  its two destination columns' even worker. The odd worker fetches
  three 2,048-byte tiles from its immediate neighbor. Extending the
  helper pool's existing L1 shard to the whole grid avoids reserving
  another L1 address range. Four row-specific global counters receive
  packet notifications on the same worker as the payload. Reuse of
  rows 0/1 is safe after all peers send row 3, which requires local
  row 1 consumption. Reuse of rows 2/3 is safe after all peers send
  the next row 0, which requires local row 3 consumption. A CPU
  dependency walk over 32 groups verified all 2,976 reuse edges and
  both payload halves for every rank, link and column. This removes
  the receiver pair's 5.97 µs/row fanout bottleneck at the cost of
  a final send fence, a neighbor read and one additional packet per
  42 columns if a larger packet was available. Estimate 3–5 µs saved
  per 32-token row after overlaps, 0.62–1.04 ms at T128 across 52
  blocks, 5.0–8.3 ms at T1024. Default off. Test as above with
  `--compare-workers`.
* 05:34:29–05:36:31, prompt sender schedule sweep. Estimated 0.12 h
  including validation, implementation 0.034 h. With direct worker
  delivery, `CASCADE_TP_SENDER_SCHEDULE=1` retires one four-packet
  header bank per flush. 21 chunks previously triggered 17 in-loop
  flushes. Five boundary flushes retain the same header reuse fence,
  removing 12 waits of at most about one forward/backward payload each
  without contention, or 2.28 µs of NoC serialization at 32 B/cycle.
  Schedule 2 additionally publishes rows 0/1 separately. The sender
  can start after 86,016 B instead of 344,064 B (5.97 µs earlier at
  the same rate). The later two rows still wait for consumption of
  earlier ones. Estimate 1 µs per row and a further 2–3 µs per
  128-token group if proposal 2 pays. Schedule 0 remains the control.
  Test `--sender-sweep` for all three schedules and the original
  paired helper, at T128 and T1024. Strict comparison for each.

### Prefix eviction and maximum-length concurrency

* 05:39:04–05:45:53. Estimated 0.16 h, measured 0.114 h for CPU
  scheduler simulation, headroom sizing and regression tests. Each
  128-token KV page costs 6 × 2 × 128 × 128 × 2 B across the six
  attention layers on one chip. The per-request limit remains
  1,048,576 tokens. Reserve a full context plus two private blocks
  per user, one to replay the final aligned prompt page and one to
  decode, and the scheduler's sentinel block. The adapter reports
  1,050,752 tokens. The plugin adds 16 output blocks. This gives
  8,225 physical pages, 8,224 usable, up by 6.375 MiB per chip.
  Per-request tables still have 8,192 columns.
* The 8,208-page control on d6654d01b53 admitted nine at a time in
  the CPU simulation of 16 identical 1,048,448 + 128 prompts, with
  one preemption and restore. An extra 16 pages resolved this case
  but left one preemption when a 3,899 + 127 request followed a
  1,048,448 + 128 request. Explicitly counting the null block
  supplied the one remaining page needed in that test. At 8,225,
  16 identical 1,048,448 + 128 requests completed without preemption,
  peak 16, 15 snapshot hits cold and 16 after priming, 1,159 steps
  cold or 1,283 including priming. The primed 1,048,575 + 1 case
  reached eight concurrent requests and took 1,026 steps. Distinct
  1,048,448 + 128 requests run serially, 18,416 steps for 16 users.
* Run `python -m models.autoports.nemotron_cascade.serving.check_scheduler
  --capacity --sweep` and `serving.check_prefix` in the same package.
  TT scheduler and prefix clipping are real, device progress and
  recurrence are simulated on CPU. The nine seeded schedules insert
  a distinct 1,048,448 + 128 request after 16 random lengths, then
  another 16 staggered arrivals. The scheduler reserves room for
  the entire input before admitting the request at the queue head.
  If admission fails, the TT scheduler falls back to decoding.
  Once admitted, a 1,024-token chunk can run between three decode
  steps. The long request waited 2,543–8,155 scheduling steps for
  15 or 16 earlier clients to finish. No later request overtook
  it. All 297 requests completed without preemption. These finite
  scenarios do not exclude preemption on other mixes, especially
  where active decoders grow after admission.
* Prefix keys match complete int32 token histories, bounded by
  vLLM's available attention hit. A failed clip yields zero and a
  cold, scheduled prefill. The full LRU regression filled 128 slots,
  clipped 16 entries, published 32 different snapshots, verified
  eviction of exactly the cold keys tested, then restored the 16
  protected positions after their live rows had been overwritten.

### Default chat tokenizer on the next candidate

* 05:48:32–05:52:31. Estimate 0.10 h, actual 0.066 h.
  The previous CPU prototype saved about 59 ms per recorded SWE turn.
  The new exact-match path copies verified IDs, skips suffix BPE and
  keeps the original expiry. The extension path re-encodes the delimiter
  and suffix. Unsupported calls, changed settings, thinking-off requests
  and alternate templates use the ordinary renderer and tokenizer.
  The new CPU control matched the unmodified renderer and all 2,224,292
  independently captured server prompt IDs from the 83 d6654d01b53 SWE
  turns. Rendering and encoding took 6.163 s with HF vs 0.382 s with
  reuse, about 70 ms saved per turn. Eight repetitions of the longest
  prompt (56,546 tokens) averaged 131.43 vs 3.31 ms. A test that raises
  on BPE verified the exact-match path. Other controls cover adjacent
  or escaped markers, Unicode, oversized entries, independent returned
  lists and expiration even if an exact hit occurred at 299 s. Live
  performance still requires server measurements. For an ordinary
  uncached control use `CASCADE_CACHE_CHAT_TOKENS=0` before the runner.

### Recorded SWE2 teacher results

* 05:26:40–05:55:08 on d6654d01b53. Estimated 0.27 h excluding
  the queue, actual 0.227 h excluding the queue, 0.474 h including
  the 0.248 h wait. The control lived at
  `/tmp/nemotron-cascade-qb2/20261226-054132-d6654d01b53` and
  the mixed trial at `/tmp/nemotron-cascade-qb2/20261226-054804-d6654d01b53`.
  The raw prompts came from both SWE2 tasks in
  `20261226-052110-d6654d01b53/swe2/replies.jsonl` under the same
  root. Both servers returned the exact requested 19,449 IDs. Each
  privately recorded the full BF16 distributions before forcing,
  restored 81 snapshots covering 2,132,096 prompt tokens, and sampled
  19,366/19,366 decode steps on host for this logprobs diagnostic.
  Both workers shut down cleanly. The control used 274.503 s for
  replay and 392.065 s total, the mixed head 272.403 and 385.067 s.

| SWE2 | Top-1 overlap | KL mean | KL p95 | KL maximum |
|---|---:|---:|---:|---:|
| Task 0 | 13,979 / 14,004 | 0.000126521 | 0.000825412 | 0.00784451 |
| Task 1 | 5,441 / 5,445 | 0.000082574 | 0.000159324 | 0.02439377 |
| Both | 19,420 / 19,449 | 0.000114217 | 0.000623181 | 0.02439377 |

* KL uses full-vocabulary double precision with BF16 as the control
  and mixed as the trial. All 83 first tokens agreed. 13 of the 29
  disagreements tied in the control. The largest control logit gap
  was 0.25. The largest KL, task 1 turn 13 offset 113, preserved
  top-1. All 159,326,208 logits in the first 2,048 columns of each
  rank remained bitwise identical.
* 05:55:31–05:56:34. Reproducible column check and margin diagnostics,
  estimate 0.03 h, actual 0.018 h. CPU corruption tests rejected a
  modified retained column and the complete pair reproduced all KL
  statistics. Use `replay compare --equal-columns 2048` for the
  BF16/mixed comparison and `--equal-columns 32768` to assert all
  logits unchanged for mathematically identical serving builds.
* TP variants above queued as one 5cc78879f88 job at 05:55:42.
  All host descriptor and layout checks passed for the sweep,
  including 22 program descriptors across four ranks with the
  reserved fused Mamba metadata.

### Online chat renderer

* 05:57:39–06:07:02. Estimate 0.18 h, actual 0.156 h. The direct
  `cascade` tokenizer tests above exercise apply_chat_template with
  tokenization requested. The online server renders plain text first,
  so 8f65d41d387 did not activate the optimization in a real chat
  request. Its async renderer reached zero hits in 83 turns.
* The new `cascade_chat` mode keeps the upstream parser, template and
  postprocessing. It uses cached IDs only at the later tokenization
  step for ordinary untruncated chat. All requests using offsets,
  special tokens, altered templates or truncation retain HF processing.
  The online history belongs to the renderer's tokenizer, independent
  of which backend worker performed rendering. The separate direct
  mode still uses the original HF renderer. Explicitly requesting
  direct tokenization can populate the workers' own bounded histories.
* On the pinned CPU OnlineRenderer the same 83 SWE2 turns required
  2.987 s on 8f65, 0.667 s with the new adapter. The second identical
  56.5k chat took 110.26 vs 3.54 ms. A direct cache hit suggested a
  100 ms opportunity. All 2,224,292 IDs matched the captured uncached
  server. The integrated async test repeated the exact result in
  0.568 s including request validation and serialization. Run
  `python -m models.autoports.nemotron_cascade.serving.check_tokenizer`
  with a recorded SWE2 reply log to repeat. Controls include salted
  simultaneous clients, raw text with identical markers, template
  overrides, offsets and truncation. These are CPU measurements.
- 06:07–06:12 UTC (0.10 h estimated, 0.08 h actual). Audited attention
  page provenance in the d6654 HTTP teacher replay. The plugin clips
  attention hits to model snapshots. Upstream vLLM hashes generated KV
  as well as prompt KV and serves the oldest duplicate. Identical token
  hashes can thus select attention pages produced by decode during an
  earlier turn together with Mamba state produced in prefill on a later
  turn. The pinned scheduler with 8,208 pages and actual teacher IDs
  reproduced every logged hit length. Of 16,657 reused pages, 2,828
  across 77 of 83 requests held at least one token computed in decode.
  For task 0 turn 8 these were physical pages 12, 13, 36, 65, 76 and 77
  at positions 1408, 1536, 4224, 7808, 9088 and 9216. The new
  `CascadeScheduler` caps hash publication at the original prompt length
  on the local coordinator. No plugin modifications. Eligible saved
  attention hits now agree with prefill provenance while generated KV
  remains private and available throughout decoding. CPU tests passed
  for three synthetic turns and 83 recorded turns, 0 of 16,657 reused
  pages from decode, unchanged 81 hits and 2,132,096 restored tokens.
  Repeat with `serving.check_scheduler --teacher DIR` using a teacher
  run directory. Compare HTTP logits against cold adapter on hardware
  separately to check the numerical effect.

### Maximum served length and host preparation

* 06:12–06:15 UTC, 0.08 h estimated, 0.05 h actual. On 408416b37a5
  the complete CPU scheduler capacity and admission probes still pass.
  vLLM online completion validation, rendering and MessagePack encoding
  preserved all IDs at 131072 + 128, 1048448 + 128 and 1048575 + 1.
  The last two requests used about 5.98 MB of JSON and took 130 and
  83 ms respectively to process on CPU. Summing 1024 iterations of the
  plugin's growing int32 history gather, real snapshot preparation and
  CPU part of page-table padding took 2.045 s cold, 0.351 s warm.
  On the warm run, individual totals were 113, 232 and 6.5 ms.
  No TT submission or transfer in the CPU experiment. Against an
  estimated 825 s prompt, the maximum measured host preparation is
  below 0.25% even before overlap. Keep the exact full-history guard.
* Plan 4.4 h for `serving/validate.sh sweep`, including the 18 distinct
  near-limit prompts. The d6654 joined 7.005 s at P32768 implies about
  0.19 s of non-attention work per 1024 rows after accounting for
  GQA. Six GQA layers growing from 0.993 to 203.497 ms apiece add
  0.61 s on average per 1024 over the entire 1M prompt. Suggestions
  for the runner are `--timeout 23400 --idle 300`. The 1M HTTP read
  timeout is 12 h. The actual server sweep remains pending.

### Concurrent prompt fabric issue

* 06:15–06:20 UTC, estimate 0.35 h including board validation,
  implementation 0.08 h. At d73048ca887, T1024 paired post stages
  6–10 took approximately 15.6 µs per 32-row exchange. Each helper
  writes two copies of 86,016 B over one NoC, 3.98 µs at 32 B/cycle
  and 1350 MHz. The opt-in `CASCADE_TP_DUAL=1` prototype uses both
  data movers, one direction each, to halve the issue floor and
  overlap credit stalls. Mode 2 also reuses NoC command state across
  packets in each row. Keep the default 0 pending tests. Prediction
  1–3 µs per row, or 0.21–0.62 ms over 52 layers at T128 and
  1.7–5.0 ms at T1024. Mock CPU setup validated 480 connections
  across 30 descriptor cases, including expert writers 1 and 3.
  With mock fabric calls the actual C++ sender matched payload
  sizes, destinations, routing commands, source offsets and gate
  counts for 12 variants spanning both directions and local and
  worker-pair delivery. Hardware test `tt.test_prompt_projection
  --benchmark --profile --fp32 --cases post direct --dual-sweep`
  compares all outputs with the default transport and its FP32
  checks, including repeated trace execution.
* 06:21–06:23 UTC, estimate 0.06 h, actual 0.03 h. Integrated measured
  routing into the served point summary. The command
  `python -m models.autoports.nemotron_cascade.serving.summary point.jsonl
  --point-log /path/to/context_sweep/job.log` checks the seed, five
  trial observations, clock, storage, client latency and exact traffic
  reconstructed from the 23 expert unions in each prompt. Use the log
  from `tt.context_sweep --point /same/point.jsonl`. The separate
  measured-routing result is the model's 128/128 TTFT floor. The
  first line retains the all-expert estimate and the inference-server
  tier, which uses the original BF16-equivalent parameter counts.
  Mixed head storage is now the CLI default to match the model.
  For uncompressed controls specify `--bf16-head`. Verified d6654d01b53
  050121 and 053602 logs, mean 91.087 routed experts, compulsory
  22.82673 ms and issued 25.62494 ms, measured-routing TTFT floor
  25.95030 ms, 51.31% share. Seed, traffic, storage and clock mismatches
  were rejected. The twelve dual-sender SFPI compile checks for
  5e9ab388976 also passed offline. The paired receiver trial entered
  the device queue at 06:20:40 UTC.

### Decode sender tests

* 06:24–06:27 UTC, estimated 0.18 h including on-device tests, 0.05 h
  implementation. The serving default remains 0. For
  `CASCADE_DECODE_TP_16=1` both RISCs issue packets, one direction
  each. At B16 each of two helpers currently issues 2 × 43,008 bytes
  over NoC0. The local floor of 1.99 µs falls to 1.00 µs with two
  NoCs at 32 B/cycle. Each RISC also prepares all ten headers while
  the layer computes, removing six header reuse waits. Mode 2 adds
  command state reuse. Mode 3 keeps one sender, prepares six pairs of
  headers and flushes at the bank boundary once. Predicted savings
  0.05–0.13 ms per 52 layers at B16. B1 moves 2,688 bytes per helper
  per direction, so a dual issue saves only 0.062 µs locally plus any
  overlapping setup and credit costs. Control with
  `CASCADE_DECODE_TP_1`. The transport sweep in `tt.test_union_tp
  --transport --batch 16` compares the same 24 alternating MoE layers
  and all output rows on four chips. Rerun at B1. Mock descriptors
  checked 576 connection directions across both sites, ordinary and
  split writers, B1/16/32, and all supported modes. Thirteen Blackhole
  SFPI checks passed offline.

### Retaining the latest conversation snapshots

* 06:29–06:34 UTC, 0.12 h estimated, 0.08 h actual. The d6654 SWE30
  request stream lost a complete 54,016-token prefix while one answer
  generated 21,144 tokens. At least 140 other prompts entered before
  that session continued. The model keeps the same 128 device slots.
  On eviction, byte-order adjacency identifies snapshots strictly
  extended by another saved prompt or by the incoming key. Prefer
  the oldest such ancestor outside the last batch of touches, then
  the oldest eligible key. The scheduler now pins each accepted clip
  to the lifetime of its request's own `ConstantList` by weak identity.
  Replacing a claim on retry releases the old one. Multiple users of
  one prefix retain separate claims. Never overwrite the current
  restore source or an active claim. Skip saving if all slots are
  protected. A future hit still requires the complete corresponding
  attention prefix to be present.
* CPU checks covered a dormant user beside a 32-turn chain, deferred
  claims, duplicate cancellation, retry, full saturation and eviction.
  Repeated all 13 scheduler pressure scenarios plus the 83-turn HTTP
  page check. Every one of the 16,657 reused pages still came entirely
  from prefill. An arrival-order CPU replay on the first available 417
  completed SWE30 requests matched all 14,824,064 actual cached tokens
  under LRU. The new policy with claims held for each logged request
  duration predicted 14,878,080 hits by token, recovering all 54,016
  tokens against the unlimited-snapshot model of 15,508,415 input
  tokens. The claim and simulated prefill bookkeeping took 1.096 s
  total, 5.04 ms p95. This projection assumes no attention eviction,
  immediate publication and no preemption. No live gain claimed.
* 06:35–06:40 UTC, estimated 0.20 h including later hardware,
  0.08 h host preparation. The B16 stochastic sampler took 826.56 µs
  with two rows per RISC. Each row computes 2,048 Q40 weights locally.
  For 128 short CPU golden rows and 342 agentic HTTP logits,
  p95 of the largest fallback count on a worker was below 77 even
  for 1/16 ≤ |x| < 16. Cover through |x| < 64 by partitioning 2,560
  BF16 keys over each eight-worker row, 320 evaluations each and one
  2,560-byte multicast per worker. At 50 cycles per Q40 value and
  10 per lookup the nominal savings before barriers are 62k cycles
  per row, about 0.08 ms per B16 step for 1.4 GHz. Zero has a direct
  lookup. All other keys use the original computation. The option
  `tt.sampler --row-lut` leaves B1, prefill, greedy and serving settings
  unchanged. Probed scratch 130,176 bytes of the existing 128 KiB.
  All 65,536 ordered keys at 17 peaks × 9 scales matched the existing
  Q40 weights exactly in a host check. Nine SFPI builds passed across
  both RISCs and histogram variants. Device comparison pending.

### Overlap the next output projection with TP exchange

* 06:40–06:43 UTC, estimate 0.20 h including measurement, 0.05 h host
  preparation. On d73048ca887, standalone T1024 post for Mamba and GQA
  took 705.86 and 717.26 µs. Direct TP and residual took 537.15 µs.
  The pipelining bound is at most 7/8 of the difference, about
  148–158 µs per layer at T1024 or 4.35 ms over 23 + 6 layers.
  Predict 80–130 µs actual savings per layer. T128 has no overlap
  opportunity. CASCADE_POST_PIPELINE=1 opts into one group of lookahead
  on standalone FP32 output stages from T256. The reader owns the
  activation gather, weights and two residual groups. While BRISC
  exchanges four partials, math projects the next group into the spare
  half of CB6. CB34 holds two rows. Each reduction preserves the four
  chip contributions and residual order, with separate output CB52.
  The standalone partials, scan fusion and expert paths are unchanged.
  CPU verified 576 descriptor variants, 2,533 queue interleavings by
  distinct reachable state at group counts 2/3/4/8/16 and 20 offline
  Blackhole kernel builds. The hardware comparison is
  `tt.test_prompt_projection --fp32 --cases post --pipeline-sweep
  --benchmark --length 1024`, including both reader NoCs and exact
  comparison to the current output on all four ranks.

### Prompt TP results

* 11:59:35–12:00:36 UTC. 5cc78879f88 device 0.017 h after
  6.065 h queued behind the long evals. Every transfer variant and
  repeated trace matched the control on four chips and passed the
  FP32 checks. T128 direct expert TP, Mamba post and GQA post were
  79.368 / 99.798 / 99.912 µs. Moving the packet destinations to even
  workers, with each pair reading one 4 KiB packet, gave 71.199 /
  96.367 / 95.351. A grouped flush gave 71.335 / 96.284 / 96.797.
  Signalling the first two rows individually in addition gave 71.347 /
  95.150 / 94.497. At T1024 the same four cases were 537.173 /
  718.135 / 717.738, 485.533 / 684.043 / 683.391, 484.032 /
  683.380 / 683.774 and 482.340 / 678.513 / 679.483 µs. The last
  configuration projects to 0.323 and 2.40 ms saved per T128 and
  T1024 over all 52 layers. Striping receiver traffic across two
  helper rows improved direct T128 only 1.98 µs, slowed M/GQA by
  0.84/0.66 µs and T1024 M/GQA by 13.23/10.10 µs. Do not enable.
* 12:00–12:01 UTC, estimated 0.08 h with device, actual 0.02 h
  preparation. Carry the same four worker gates into the grouped expert
  TP path, preserving both writer subsets. The opt-in flags remain
  CASCADE_TP_WORKER_PAIRS=1 and CASCADE_TP_SENDER_SCHEDULE=2.
  Expected reduction 8/55 µs per T128/T1024 if the direct TP gain
  carries to the fused path. Recheck with tt.test_group_tp.
* 12:12:54–12:13:18 UTC, 5e9ab388976, device 0.007 h after
  5.87 h queue. Direct, Mamba, GQA T128 control 79.343 / 99.625 /
  100.574 µs, dual 79.839 / 99.948 / 99.314 and stateful dual
  79.280 / 99.951 / 99.994. T1024 control 537.014 / 719.546 /
  717.997, dual 537.875 / 718.200 / 717.863, stateful dual 537.202 /
  718.432 / 717.737. Exact output checks passed. The savings fell well
  below the predicted 1–3 µs per row. Retain a single issuer. The
  06b94e1bf0c grouped-only waiter was canceled before dispatch at
  12:13:28 after a separate test exposed a tensor shadowed by integer
  x in the descriptor. Replacement trial uses c9245ccd693 or later.

### Intermediate decode buckets

* 12:24–12:28 UTC. Estimated 0.14 h including sampler validation,
  actual 0.07 h host. The active-row histograms in d6654d01b53
  step_timing.bin for the recorded adapter step counts, starting with
  each suite's first D/H event in period_ns, are as follows.

| Suite | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pro | 30980 | 19023 | 45148 | 41703 | 116009 | 194047 | 446910 |
| Terminal | 27569 | 32985 | 21225 | 80977 | 10611 | 0 | 173367 |
| Tau | 120847 | 120640 | 931 | 6460 | 6545 | 29735 | 285158 |

Terminal includes two B1 launches during metrics collection at +3.27
and +8.94 ms after period_ns. All rows above one used B16. Thus each
millisecond saved in B2/B4/B6 would save 19/87/310 s of decode
occupancy on Pro, 33/102/11 s on Terminal and 121/7/36 s on Tau.
These projections assume unchanged schedules. The timings include
disconnected client tails. B8 is relevant to higher concurrency.

The plugin takes the smallest declared bucket covering the live
requests. CASCADE_DECODE_BUCKETS=2,4,6,8 extends the current 1/16 and
warms every selected shape before capture. At 52 programs × 100 cores
× 3 processors × ~120 bytes, expect about 2 MB per decode trace
before headers, 16–40 MB additional with host and sampled paths.
CASCADE_TRACE_REGION_SIZE=256000000 sets a larger trial reservation.
CASCADE_TRACE_BYTES=1 prints cumulative allocator usage during warmup.
The default reservation remains 192000000. The CPU reload test exercises
every active count, growing and shrinking with full random permutations,
unchanged per-user streams, delayed position updates and masked rows.

The sampler already sends only to owning ranks above B4. The optional
CASCADE_NARROW_SAMPLER=1 also uses owner delivery for B4, since all
four ranks receive one row then. For B6/B8 it gives the second row on
a rank to NCRISC, expected to remove ~0.2 ms from two serial draws.
This control uses all-rank delivery for B2 to include all four ranks in
the completion protocol. Ten SFPI builds passed. The standalone
`tt.sampler --small-batches` tests fully populated, nearly full,
singleton and empty intermediate buckets with twenty trace repeats.

### Projection and sampler measurements for the next candidate

* 12:35:00–12:35:35, 06b94e1bf0c with early worker pairs, 0.010 h
  device, 0.56 h queued. Standalone FP32 Mamba/GQA post at T1024
  took 677.852/679.118 µs before overlapping projection groups,
  519.293/519.041 µs with the pipeline and NoC0 reads, and
  538.102/536.604 µs with NoC1 reads. NoC0 also reduced T512 from
  345.576/344.811 to 281.777/281.767, T256 from 177.921/179.005
  to 163.157/162.583 µs. This is 4.61 ms saved per T1024 over
  23 Mamba and 6 GQA calls, above the isolated 4.35 ms estimate.
  Every rank and row was identical after repeated traces. Use
  CASCADE_POST_PIPELINE=1, CASCADE_TP_WORKER_PAIRS=1 and
  CASCADE_TP_SENDER_SCHEDULE=2 by default with NoC0 reads.
  Set each to 0 for the prior control. Direct partials also take
  worker pairs but skip the pipeline. The four worker gates live
  at x=0..9, disjoint from x=10 decode receivers and their counters.
  A 576-case CPU descriptor test passed after changing defaults.
* 12:35:35–12:36:30, 06b94e1bf0c, 0.015 h device after 0.56 h
  queue for the combined sampler and decode TP job. All B1/B16
  decode TP variants passed exact FP32 residual comparisons. In
  24 MoE layers at B1, transport 0/1/2/3 took 2.8095/2.8078/
  2.8355/2.8150 ms. Full B16 took 15.8708/15.8688/15.8595/
  15.8795 ms and 5 active users took 9.1799/9.1537/9.2011/9.1628.
  The gain was small and inconsistent. Retain transport 0.
  B16 full stochastic sampler 835.67→777.50 µs with the row table,
  repeated logits 847.65→824.56 µs. Nine active rows 783.57→744.00
  and 805.78→824.56. Every ID and metadata check passed. Repeat
  with intermediate buckets before selecting defaults.

### Served decode and sampler defaults

* 12:48:36–12:49:21 UTC, 0aac1e2fd86, device 0.013 h after
  0.33 h queued. Every selected ID and position matched the CPU
  oracle for all four ranks, both single enqueues and 20 repeated
  trace launches. Include B2/B4/B6/B8 at capacity 16, confirmed against
  the corresponding live rows on B16 by d10672609f5 at 4096 and
  32768. The server reserves 256,000,000 bytes for traces. The old
  two-width configuration is available with CASCADE_DECODE_BUCKETS
  explicitly empty. For the sampler keep CASCADE_NARROW_SAMPLER=1
  and CASCADE_SAMPLER_ROW_LUT=1. Both can be set to 0 for controls.
  The CPU reload test covers both sets of declared shapes. B1 uses
  its existing sharded sampler. At that commit B2 retained all-rank delivery.
  B4 dispatches one row to each rank. B6 and B8 overlap both RISCs
  like B16. All widths from B4 use the shared Q40 lookups.

Full stochastic trace replay µs per launch. The first number uses
different logits and seeds per row. The second repeats identical rows.

| Bucket | Original | Narrow | Narrow + row table |
|---|---:|---:|---:|
| 1 | 155.09 / 154.69 | 155.59 / 156.73 | 154.83 / 156.14 |
| 2 | 410.68 / 407.31 | 409.81 / 406.98 | 425.85 / 408.12 |
| 4 | 440.17 / 405.46 | 425.28 / 392.94 | 388.40 / 371.87 |
| 6 | 712.67 / 737.74 | 445.14 / 432.08 | 407.61 / 402.91 |
| 8 | 762.70 / 753.75 | 472.84 / 447.46 | 454.40 / 421.12 |
| 16 | 835.09 / 844.47 | 833.96 / 847.61 | 777.16 / 794.05 |

The first two rows used identical kernels in every variant. The largest
difference is B8 at 0.308 ms per full step. At five active users, B6
stochastic replay improved from 922.81 / 734.70 to 410.04 / 402.83 µs.
These are sampler-only effects. Recheck integrated under real requests.

### Optional B2 shard trial

* 12:51–12:53 UTC, 0.03 h actual vs 0.04 h estimated. Reload,
  recurrence and prefix tests passed. The new tau_probe import in
  evals.relay broke package-based use. After a4140bf052e, both renderer
  paths matched the original 2,224,292 prompt IDs across 83 short SWE
  requests. Cached online rendering took 0.568 s for the prompts.
  Loopback and replay corruption tests passed.
* 12:53–12:56 UTC, 0.05 h host, estimate 0.15 h with later hardware.
  B2 uses two full-vocabulary exchanges, giving 411 µs stochastic
  replay versus 155 µs for B1. Try two independent B1 reductions on
  the two RISCs of the same 64 workers. Each worker reuses the same
  16 loaded logit tiles. Row 0 uses ring link 0 and row 1 uses link
  1. Their command slots and persistent receiver gates are disjoint.
  Two mailbox phases per row suffice because starting phase k+2
  requires every peer to send phase k+1, after reading k. The expected
  latency is 180–230 µs, a 0.18–0.23 ms gain at B2 or approximately
  4 s Pro, 7 s Terminal and 24 s Tau at the first trial histogram.
  CASCADE_SHARD_PAIR=1 opted in at this stage. The CPU mock checked 96
  rank descriptors, gate addresses, worker lanes, receiver offsets
  and helpers. Five SFPI builds passed. The hardware test is
  `tt.sampler --small-batches`, including independent padding, greedy,
  singleton-nucleus and full nucleus branches on both rows.
* 13:15:44–13:16:26 UTC, estimate 0.04 h, actual 0.012 h plus
  review. `CASCADE_POINT_SEED=1798290881678920142` with
  `validate.sh sweep` on a fresh server reproduces db4ecd5fea7's
  warmup and five measured cold prompt token arrays, preserving native
  sampling and independently measured prefill, decode and transport
  times. Use only one of point, sweep or quick-sweep per server when
  setting the seed. A repeated sweep can prime the prefix cache for
  prompts longer than one block. Unset
  selects a fresh seed per invocation. Loopback compared all six
  array-derived responses at the same seed across quick and full sweeps.
* 13:17:48–13:19:06 UTC, interleave estimate 0.04 h, actual 0.022 h.
  Keep three decodes per 1,024-token prompt chunk. In the equal-length
  db4ecd5fea7 wave only the first two chunk intervals had any active
  decodes, three then two. Two per gap would spread those five steps
  over three intervals. On staggered finishes there were 31 intervals
  of three each. At 19.40 ms/step measured before the first finish,
  shifting 31 steps past prompt completion could save 0.601 s (3.48%
  of total TTFT), dropping active service from 13.13 to about 9.61
  tokens/s. For a long suffix at position 131,072, 713e9e17892 recorded
  a 323.76 ms T1024 prompt and a 34.23 ms B16 decode. These are
  separate measurements, since 16 requests that long cannot share the
  pool. Assuming these durations together, k/(prompt+k×decode) gives
  7.03 and 5.10 tokens/s for k=3 and k=2. Just 8 ms more scheduling per
  chunk puts k=2 below 5. Uneven arrivals can also incur a longer wait
  to release the next active slot with fewer interleaved decode steps.
  In d6654d01b53 timing records there were 2,923, 478 and 196 pairs of
  consecutive prefill submissions with three intervening decodes for
  Pro, Terminal and Tau respectively. Pricing each possible shift at
  one step from the last uninterrupted eight-step interval before a
  prefill (requiring 14 or more intervening steps, median fallback)
  moves 77.68, 9.41 and 3.46 s of work, 0.56%, 0.26% and 0.10% of wall
  time. The shifted work is still needed, so those figures give no
  reason to expect a material whole-eval throughput benefit.

### Integrated server validation db4ecd5fea7

The 13:11:00 UTC job used `validate.sh chat point cache mixed api probe`,
the production prefix-enabled defaults, asynchronous scheduling, prompt
and decode sampling, and optional tracing counters. Logs are under
`/tmp/nemotron-cascade-qb2/20261226-131100-db4ecd5fea7`. Trace occupancy
was 38,404,096 bytes at the end of prefill warmup. Host-logit and device
decode traces used exactly 1,507,328 bytes per bucket each at 1, 2, 4,
6, 8, and 16 rows. Total 56,492,032 bytes used of 256,000,000. Repeat
warmups did not increase usage.

* Default thinking, tool and stop checks passed, 0/112 host. Point
  128/128 with a warmup and five independent cold requests used the
  seed above, 0/635 measured host steps, 0/762 including warmup.
  189.888 tokens/s and 54.401 ms TTFT. At 3.124 ms DRAM and 34.508 ms
  TTFT floors (all experts estimate), shares 59.31% and 63.43%.
  COMPLETE on the separate BF16 convention (54.72% and 51.83%).
  Trial TTFTs were 51.245, 56.474, 61.248, 50.993 and 52.046 ms.
  Adapter mean 43.634 ms, other prefill 4.486, queue 0.050, other
  engine 2.366 and HTTP/client 3.866. CPU reference generation
  ran concurrently. A same-seed independent sweep is appropriate
  to measure the effect of reducing CPU load.
* Prefix reuse restored 88,192 tokens over 25 hits. 4,225-token
  request 632.98 ms cold, 31.20 ms warm and exact output on 16
  concurrent repetitions. A second 2,065-token request emitted the
  same 64-token seeded result on all eight staggered warm clients.
  No preemptions and 0/214 host steps.
* With 16 active users and a seventeenth submitting a cold 32,768-token
  prompt, equal-length and staggered original workloads delivered
  51.91 and 39.65 tokens/s per original user (804.24 and 597.35 in
  total). Worst original user 51.34 and 38.74. Incoming TTFT 24.295
  and 17.292 s includes 19.152 and 10.133 s to the first original
  finish. Measured minimum rate for active users from that finish
  until the incoming draw or their own completion was 12.15 and
  13.13 tokens/s. No preemptions, host 0/1,156 and 0/1,029.
* API 22/22 in 495.81 s (496.679 s with wrapper). Unchanged suite
  b823d3c0b83b8836fdeed6e8a475a9fd9bdf9b5f. Two cases each for n,
  max_tokens and stop. One each for seed, verbatim echo, non-uniform
  seeds and logprobs, three determinism and nine penalty cases.
  8,889/13,949 decode steps sampled on host (63.725%). Only these
  suite requests disabled thinking.
* All 26,720 concurrent greedy IDs matched d6654d01b53. Ten requests
  included two 10,400-token replies and a 30,000-token input. Wall time
  fell from 162.367 to 92.900 s. 97.175 tokens/s per user, 303.281
  total, 0/10,399 host. Timings below show adapter inter-submit periods
  excluding prompt interruptions. Comparing builds captures all
  changes together. Of the 69.47 s reduction, 63.67 s came during
  intervals with two active decoders.

| Active rows | Period samples | d6654 ms | db4 ms | db4 bucket |
|---:|---:|---:|---:|---:|
| 2 | 9,350 | 14.473 | 7.663 | 2 |
| 3 | 83 | 15.438 | 9.375 | 4 |
| 4 | 82 | 16.553 | 10.675 | 4 |
| 5 | 83 | 17.610 | 12.647 | 6 |
| 6 | 80 | 18.334 | 13.466 | 6 |
| 7 | 82 | 18.753 | 14.194 | 8 |
| 8 | 163 | 19.150 | 14.549 | 8 |
| 9 | 82 | 19.851 | 17.665 | 16 |
| 10 | 390 | 19.971 | 17.811 | 16 |

The 238.261 s HTTP probe included all ten solo repetitions and two
192-token session extensions. Every solo ID matched its concurrent
request. Restoring 29,952 cached tokens and forcing an entirely fresh
prefill each produced the same 192 IDs as continuous decode after
128 generated tokens. Host 0/37,491 probe steps. All phases together
restored 150,400 tokens at 36 hits, prefilled 144,578 original tokens
and replayed zero decode tokens. There were 46 host and 186 device
prefill draws, plus 127 intermediate rows. All 8,889 of 54,713 host
decode steps belonged to the parameter suite. Timing records covered
every decode step in every phase. After server teardown an independent
cold, logits-only generator matched all 26,720 HTTP IDs one at a time.
Exit 0 at 13:33:32 UTC, wall 1,352.296 s. Estimate 0.4 h including
generator, actual 0.376 h device shared with the main run ledger.

### Exact first-pass threshold trial

* 13:34–13:39 UTC, estimate 0.18 h including hardware, actual 0.089 h
  host through preflight. `CASCADE_NEAR_PEAK=1` opts in on B4 and
  larger owner ranks. A 64-bin first pass covers the peak BF16 key
  and 62 adjacent lower keys. Any lower scores stay together in bin
  zero. If this bin contains the nucleus boundary, recompute the
  ordinary three radix passes on every key with cached Q40 weights.
  Otherwise, summing upper local bins gives the strictly higher mass,
  and dividing the boundary mass by its Q40 weight gives the exact
  tie count. Both paths use unchanged ID ordering and random draws.
* At card settings 97/128 short, 253/256 long and 252/256 agentic
  uniformly spaced reference rows have their threshold inside these
  63 keys. Of these, 29/238/221 already use the singleton exit. On
  the remaining rows bypassing two reductions and one full local
  count scan could save 70–100 µs per draw based on 2964e051829.
  At 12% active non-singleton coverage on agentic rows that is at
  most ~35–50 µs/step if six independent rows reach the same barrier.
  The probability of a non-singleton and no fallback across the six
  is (252/256)^6 − (221/256)^6 ≈ 50%. Actual gains depend also on
  the new histogram cost. The standalone test now takes
  `--agent-logits /tmp/cascade-reference/agent.pt`, with timings
  for 16 batches per width and exact checks on both sides of the
  boundary for positive and negative logits.
* A CPU simulation executed the compiled source of both versions
  of row_sample over 64 worker coroutines, scattering the actual
  packets and barriers in memory. All 4,096 randomized outputs
  matched, including 716 fallbacks. All 272 agentic and boundary
  rows also matched the FP64 oracle at the last replay position.
  Seven worker SFPI builds passed for 4, 6, 8 and 16 users.

### Distributed exact count trial

* 13:40:21–13:44:04 UTC, estimate 0.16 h including device, actual
  0.062 h through host tests. `CASCADE_COUNT_KEYS=1` opts in at B4+,
  superseding near-peak and row-table modes. Of 131,072 scores per
  row, a 256-row agentic subsample averaged 34.54 outside the 4,096
  BF16 values with magnitude at least 2^-10 and below 64, maximum
  six per worker. Compute exact local counts for these keys. Workers
  send 64 packets of 128 bytes each, 8 KiB or 256 NoC cycles per worker
  before contention. Reduce one group of 64 adjacent keys per worker,
  evaluating at most 64 Q40 weights plus the exact outliers instead
  of 2,048 terms. Multiplication by a count preserves the Q40 sum.
  Walk only the winning group at the root. An out-of-band threshold
  or an extreme score triggers a full three-pass fallback unless
  a single maximum has already met the exact threshold. Re-evaluate
  individual weights only at or above the observed threshold to
  retain ascending-ID truncation and the exact random draw. Expected
  60–100 µs saved per lane, up to twice that for B16 if replicated
  traffic and fallback costs stay low.
* Seven worker and four sender SFPI builds passed. CPU differential
  simulation matched the original in all 4,096 cases (779 fallback,
  2,889 regular and 428 greedy/singleton). All 272 agentic and
  boundary cases matched the FP64 oracle as well.

### Standalone sampler comparisons

* 13:49:49–13:50:17 UTC, ec156f0a4d8. Elapsed 0.008 h device
  after 0.27 h queued. Two sharded draws in parallel took 163.05 µs
  versus 409.86 for full distribution, 162.81 versus 408.27 with the
  same seeds, logits and position on both rows. Greedy 51.69 versus
  85.38 µs. Distinct rows and mixed greedy, singleton and full nucleus
  with padding holes passed, as did position updates and 20 repeated
  launches on each rank. Gain 246.81 µs versus 180–230 predicted.
* 13:51:48–13:52:25 UTC, 3c66bfd92d7. Elapsed 0.010 h device after
  0.19 h queue. Exact selections and position updates everywhere,
  including the two sides of the special 62/63-key threshold.
  Agentic means for B4, B6, B8, B16 went from 268.40, 299.99,
  316.49, 572.30 µs to 232.76, 303.03, 312.99, 545.02. Even one row
  in the wide fallback can erase gains on all the others. Short full
  B4 and B6 rose from 387.16 and 406.88 µs to 449.12 and 477.87,
  repeated all-wide B16 from 792.01 to 982.46. Keep near-peak off.
* 13:50:29–13:54:36 UTC, estimate 0.16 h through validation, actual
  0.069 h host including the near-peak analysis. Try multiple
  sequential draws per lane at `CASCADE_SHARD_ROWS=4,6,8`. Each
  sender counts actual packets across rows, preserving two alternating
  mailbox phases through mixtures of 0, 1, 2 and 6 messages per
  draw. A resident worker issues only its local 512-key shard and
  reuses loaded logits and exponential tables. With 31 µs replay
  overhead and 82/163 µs for singleton/full, two or three sequential
  draws have estimated worst case 295/427 and agentic 170/240 µs at
  B4/B6, respectively. Four draws at B8 may have little benefit.
  Profiled and normal descriptor checks passed in 96 rank scenarios,
  a sender model covered 5,616 payload wakeups plus terminal markers,
  and 14 worker and sender SFPI builds succeeded.
* 13:55 UTC, enable `CASCADE_SHARD_PAIR=1` by default after
  ec156f0a4d8. Set 0 for the prior B2 control. Both lanes perform
  identical max, histogram and tie reductions on all four ranks,
  reaching the same token without a final broadcast. Relative to
  the single-row sampler this uses two more global gates on x0..7,
  y0..7, 128 KiB of worker scratch for each lane and the existing
  16 KiB receiver split into two disjoint regions. No persistent
  tensor changed shape. The CPU check repeated all 96 descriptor
  cases at the new defaults.
* 13:55:03–13:55:38 UTC, 79f73597e89, 0.010 h device after 0.16 h
  queue. Distributed counts passed all ID and metadata comparisons.
  Agentic means 265.86→218.91, 300.40→242.40, 331.99→254.76 and
  571.92→461.10 µs at B4/B6/B8/B16. Repeated natural logits
  370.37→313.41, 403.09→356.48, 420.95→348.37, 793.53→655.19.
  The stress mix includes a tied uniform row and a pair of scores at
  +100. These both force the general radix fallback, taking the four
  times from 387.56/407.25/452.72/775.52 to 595.70/646.89/647.51/
  910.47 µs. Test an exact out-of-band tie shortcut before choosing.
* 13:55:39–13:57:36 UTC, estimate 0.06 h including hardware, actual
  0.033 h through CPU, overlapping B2 defaults. If the maximum lies
  outside both counted bands, count exact ties separately. Each adds
  one unit of Q40, and those ties can satisfy the required mass without
  another full scan. For a tied peak this should avoid ~150–250 µs
  of general fallback at B4+ while preserving the same stable IDs.
  Differential tests passed 4,096/4,096 including 718 fallbacks,
  2,950 counted and 428 greedy/singleton, plus all 272 agentic and
  boundary FP64 comparisons. Eleven SFPI builds passed.

### Post-repair HTTP page audit

* 14:05:13–14:12:44 UTC, estimate 0.05 h CPU, actual checks 0.015 h
  plus waiting for server completion. Replayed the db4ecd5fea7 CPU
  scheduler from each frozen server snapshot with the request IDs and
  usage metadata for all 83 turns. Both teacher runs use plan SHA256
  `cad6009ddad4e9672d040a8eff4140b45f1471ec7eaf2f04bbc421054a8d16d6`.
  Every physical cache hit in the reconstruction had the correct
  token IDs and came from a prefill. Zero of 16,657 retrieved pages
  came from decode, compared with 2,828 on d6654d01b53. These are
  physical IDs reconstructed from the scheduler. The actual HTTP
  response and adapter logs independently verify all hit lengths.
  Task 0 restored 1,505,664 of 1,564,756 input tokens on 48 turns.
  Task 1 restored 626,432 of 659,536 on 33. Both runs reported
  83 saved snapshots, 81 hits and 2,132,096 tokens restored.
  The 92,196 new prompt tokens required 51 intermediate rows and
  83 prompt draws. No generated tokens were replayed. Both runs
  drew all 19,366 decode steps and all first tokens on host for
  teacher forcing. The 13:55:38 mixed server took 255.277 s for the
  replay, 434.078 s overall. The 14:05:05 BF16 control took 256.402
  and 434.062 s. Run `serving.check_scheduler --teacher JOB_FOLDER`
  on either snapshot to repeat the physical page assertions.
* The newer db4ecd5fea7 SWE2 outputs give another 96 recorded turns
  and 25,546 completion IDs. The scheduler reconstructed each logged
  hit using exact histories. All 17,181 reused pages were prefill,
  94 snapshot writes and hits, 2,199,168 restored of 2,285,976. The
  live counters include the 18-token warmup probe, so show 86,826
  prompt tokens processed, 97 device draws, 42 intermediate rows
  and zero decode tokens recomputed.

### Singleton bound

* 14:17:55 UTC, requeued 0ddb50ce072 after a planned session restart
  left the initial 14:14:33 snapshot empty before any device activity.
  No result attributed to that reservation.
* 14:18:42–14:23:01 UTC, estimate 0.17 h through device tests,
  actual 0.072 h through initial host checks. Per-width trial via
  `CASCADE_SINGLETON_BOUND=1,2,4,6,8,16`. For temperature scale
  at least 94,548 and BF16 maximum in [24,128), each score at
  least 16 below the maximum has Q40 weight at most 2^17. The
  fixed-point exponent is at least 16 × 65,536 × 94,548, above
  23 × 2^32. Charge that upper allowance to every score and add
  exact full Q40 weights for all closer keys. A singleton even
  with this excess is a proven singleton under the full sampler.
  Otherwise take the original exact path. Sharded draws send
  actual packet sizes for up to seven exchanges per row.
* At the card settings an offline estimate certified 28 of 29
  short, 228 of 229 long and 214 of 225 agentic singletons in
  128, 256 and 256 rows respectively. A prior block-maximum
  bound alone resolved just 95 of 225 on agentic rows. Expect
  15–30 µs reduction per B1 lane or 60–100 µs at B16 on favorable
  distributions, with an extra reduction on uncertain rows.
  Exhaustive evaluation at all eligible BF16 peaks verified
  15,898,192 lower keys at the minimum and maximum supported
  scales. Differential CPU simulation passed 4,096 randomized
  and 272 agentic and boundary rows, including 214 agentic
  upper-bound exits. All 96 descriptors and 25 SFPI builds passed.

### Near-limit admission and accounting

* 14:25:28–14:27:41 UTC, estimate 0.06 h, actual 0.037 h host.
  The 3:1 CPU scheduler repeated `--capacity --sweep` with all
  staggered, queue-pressure and cancellation cases passing. P131072
  plus 128 outputs at 16 clients reached two active requests and
  2,048 prompt calls. Sixteen distinct P1048448 plus 128 outputs
  reached one active at a time, with 16,384 prompt calls and 2,032
  decode steps. P1048575 plus one output took 1,024 calls. HTTP
  schema, online renderer and serialization checks again preserved
  inputs exactly. The two near-limit bodies were 5,976,479 and
  5,977,197 bytes, 137 and 139 ms preparation on this CPU. Growing
  each of 1,024 histories with int32 gathers, snapshot checks and
  page padding took 0.460 s total on the last warm CPU run.
* At e73883c7051 a T1024 attention mixer grew from 0.948 ms to
  178.146 ms at the final chunk. A linear ramp × 6 layers and
  0.135–0.190 s of other work per chunk suggests 688–745 s for
  one million tokens. At B16 this gives 3.06–3.31 h wall, mean
  first-token wait 1.63–1.76 h. All 18 near-limit prompts plus
  631 s for earlier lengths and 370 s for startup and decode give
  3.72–4.00 h, retaining a 4.4 h reserve and the 23,400 s watchdog.
  These are estimates until the full server sweep.
* `serving.summary` keeps the original per-user and aggregate rates.
  Aggregate counts all post-first intervals over the span from the
  first client's first token through the last finish, including
  queue gaps. The added `active_tps_total` uses the union of client
  decode intervals. `between_decode_s` makes serial admissions
  explicit and `tps_with_prefill` counts all output tokens over the
  entire wall. A single first-token draw has no decode rate. The
  summary checks every sweep request's cold prefix and token counts.
  Loopback repeated the complete raw-HTTP suite and verified the
  interval union on disjoint, overlapping and abutting clients.

### Decode TP readback experiment

* 14:25:12–14:31:45 UTC, 0.11 h host, estimate 0.15 h through
  device. B2, B4, B6 and B8 currently do eight reads per worker
  from two TP helpers. Mode 1 retains the local BF16 contribution
  while peers send, leaving six. Modes 2 and 3 fetch the peer face
  pairs packed and split using loopback DMA or local scalar copies,
  respectively. This removes 210 remote reads per helper. At B16
  only mode 1 applies. It removes 42 KiB of helper traffic per layer
  per link, about 1.0 µs at 32 B/cycle and 1.35 GHz. Earlier B1
  packing saved 2,009 cycles in the peer read span. Expected upper
  saving 50–100 µs per 52-layer decode, contingent on overlap.
* `CASCADE_TP_READBACK_{2,4,6,8,16}` select modes by width. Zero
  preserves existing scheduling. The SFPI compiler accepted 18/18
  variants. Host mocks checked all 336 workers per variant and 72
  descriptors across sites with ordinary and split expert writers.
  `tt.collective --readback-sweep` checks each rank before capture
  and after each set of 100 traced pairs, five sets per point.

### Skip impossible groups in the sampler

* 14:34:40–14:36:24 UTC, estimate 0.13 h through device tests,
  0.029 h host. In a 256-row agentic sample at the card settings,
  grouping 16 consecutive scores decreased the mean worst worker
  singleton check from 512 to 148 keys per shard worker or from
  2,048 to 324 keys per row worker. Non-singleton final selection
  examines an estimated 51 or 82 keys instead of 512 or 2,048.
  This estimate uses the BF16 logits and their top 512 exponentials.
  All agentic estimated boundaries fit, while 12/128 short rows
  exceeded the estimate's range. The device algorithm has no cap.
  At 6–12 cycles per key for two 2,048-key scans, about 18–36 µs
  per lane is exposed before accounting for the overhead of caching
  maxima. Expected saving 2–8 µs B1, 10–24 µs B16 on agentic rows.
* `CASCADE_SAMPLE_GROUPS=1,2,4,6,8,16` records each group's maximum
  with argmax. A group strictly below a scan's lower bound cannot
  contribute to its histogram, ties or retained mass. The original
  order of all viable IDs is preserved. All 36 SFPI builds passed.
  Against the ungrouped CPU simulation, both counted and row-table
  paths matched all 4,096 random rows exactly. The agentic and
  stress fixture matched the independent oracle on all 272 cases.

### Sampler and batching trials

* 14:54:52–14:55:50, 0ddb50ce072, 0.016 h device after a
  0.62 h queue. Chaining the two sharded lanes gave B4/B6/B8
  agentic means 196.90/260.35/327.76 µs versus controls
  273.85/308.98/317.40 and counted 224.43/245.74/256.51.
  Counted B16 was 475.72 vs 575.30. Counts now handled the
  outlying maxima in the stress vectors. B16 full mixed replay
  was 604.77 vs 778.85, repeated 720.40 vs 794.33.
  All exactness checks passed. Consider B4 chained and larger
  widths counted, pending singleton and group probes.
* 14:57:30–14:57:57, estimated 0.025 h, actual 0.008 h.
  Tested extending the singleton proof to a fixed top four on
  CPU logits. At a tail cutoff of 16, the interval around the
  full mass certified 219 vs 214 singletons or small nuclei
  of 256 agentic rows. Sorting four candidates on every worker
  could save at most another five ordinary draws in this sample.
  Lowering the minimum peak from 24 to 16 added nine singleton
  cases at the expense of 417 near-tail checks on the slowest
  row worker vs 38 for peaks above 24. Leave both out.

### Independent prompt packing

* 14:58:16–15:06:10, estimate 0.30 h through standalone device
  validation, 0.132 h host so far. A cold one-page prompt took
  43.63 ms in db4ecd5fea7. A first T1024 chunk took ~150 ms,
  compared with ~349 ms for eight independent prompts. Estimate
  145–180 ms saved on eight clients after allowing separate
  mixers and draws. This affects only multiple admissions within
  a prefill step and cannot reduce one-user latency.
* 38c9dbed21a adds independent row offsets inside both mixers
  and gathers the last FP32 hidden rows directly inside the LM
  head. Each request gets a private metadata tensor and page map.
  Mamba offsets its 81-column projected input by tile index,
  since four blocks need 324 tiles across eight DRAM banks.
  Attention and mixed outputs take complete DRAM stripes.
  All four SFPI compile checks passed.
* `CASCADE_PACK_PROMPTS=1` opts into grouping 2/4/8 adjacent,
  complete 128-token prompts, requiring separate active slots and
  physical pages. Every other shape keeps its existing trace.
  A complete one-page prompt has no strictly earlier full-page
  snapshot, so it updates only its live recurrent slot. CPU
  dispatch checks passed 640 mixed schedules and all exclusions.
  `tt.test_packed` checks seeded IDs, every logit at prefill and
  four permuted followups after poisoning prior states. At eight
  clients it also compares every recurrent and KV cache byte.
* 15:07:25–15:09:10 UTC, estimate 0.05 h, actual 0.029 h.
  In the two db4ecd5fea7 mixed rounds the first 16 requests
  arrived in prefill groups of 1, 8 and 7. Adapter times were
  42.844/343.820/310.070 and 46.440/372.645/307.223 ms. Thus
  the two larger groups can benefit without waiting for a batch.
  `validate.sh packed` adds a separate optional HTTP exercise with
  16 distinct one-page clients, seeds above 2^58 and 32–62 new
  tokens. Compare 752 response IDs concurrently, independently
  and in reverse launch order, with fresh cache namespaces. The
  loopback server passed the complete suite including these cases.
  On shutdown the adapter prints actual packed calls by width.
  The earlier prefix cache, cancellation and reload probes passed.

### Validation clock audit, 65950df9335

* 15:43:28–15:55:01 UTC, estimate 0.10 h host, actual 0.078 h
  active plus 0.113 h while the server completed. Run
  `python -m models.autoports.nemotron_cascade.serving.audit JOB`
  on the profiled validation directory. It pairs request timestamps
  with all asynchronous events, validates their ordering, and checks
  every phase boundary against the two sampling counters. Both the
  13:11:00 db4ecd5fea7 run and 15:40:37 65950df9335 passed.
* Under the same seed 1798290881678920142, 128/128 was 212.911
  tokens/s and 44.4365 ms to first token. No host draw in 635
  measured or 762 total decode steps. The adapter counter accounts
  for 41.0621 ms of TTFT, other prefill 1.0678 ms, queue 0.0110,
  remaining engine 0.9306 and HTTP/client 1.3650. A second partition
  uses direct timestamps from the same monotonic clock. Client start
  to adapter entry was 2.20065 ms, paired adapter events 41.06752
  and return to first client token 1.16831. On db4 these intervals
  were 8.47555, 43.64561 and 2.28000 ms. Host load and model
  implementation both changed.
* Across 630 adjacent decode pairs, 625 new calls overlapped a
  pending response. The only exposed times were between calls one
  and two on each request, mean 0.40335 ms (3.85428 in db4).
  Spread over all pairs these positive gaps average 0.00320 ms.
  Adapter output intervals averaged 4.68181 ms, client intervals
  including the first token 4.69679 ms. Ready-to-client lag across
  635 decode outputs was 0.28448 ms median and 3.65840 maximum.
* API passed all 22 in 365.68 s, 8,890 host steps of 13,955.
  Default thinking/tool checks used 0/112, cache 0/216. The cold
  and restored 4,225-token calls took 608.77 and 21.28 ms, matching
  all IDs and 16 concurrent warm copies. Eight seeded concurrent
  restores also matched. Staggered wall 87.064 s, slowest client
  59.92 tokens/s. All 26,720 generated IDs were identical to db4
  and to ten solo repeats. Both 192-token session continuations
  matched continuous generation, with 29,952 and 0 cached tokens.
  The full probe took 223.792 s, host 0/37,491.
* All phases together had 8,890 host draws of 54,721 decode steps,
  all in API. In 243 prompt calls there were 46 host and 186 device
  draws with 127 intermediate rows. All 127 asynchronous completions
  were paired. The adapter recorded 15 saves, 36 hits, 150,400 tokens
  restored, 144,578 original tokens computed and zero generated
  tokens replayed. Peak trace allocation was 56,492,032 bytes.
* At 15:58:21 all 26,720 IDs also matched an independent cold
  generator after the server released the mesh. Combined job
  exit 0 after 1,065.16 s, 0.296 h device.

### Whole-decode TP and sampling comparison

* 16:20:29–16:20:42 UTC, 82f641adc7e. All 432 rank checks exact.
  Including probe I/O, per-layer median µs at B2/4/6/8 dropped
  from 16.391/16.993/17.698/18.342 to 14.560/14.931/15.348/16.027
  via mode 2. B16 mode 1 gave 20.329 vs 21.158. Project 95, 107,
  122, 120 and 43 µs saved over 52 layers before overlap. Device
  time 0.004 h after 1.80 h queue.
* 16:21:04 UTC, estimate 0.11 h, actual 0.015 h preparation.
  `tt.test_joint_decode` compares control, TP alone and TP plus
  selected sampler flags on common 4,096- and 32,768-token
  contexts. Compare every active logit and all four token outputs,
  including padded B6 and B16. Expected additional sampler gains
  ~50–120 µs at B4 and above on agentic streams.

### Combined serving trial flags

* 16:38:30–16:40:41 UTC, 83d7cc81585, 0.036 h device after
  1.71 h queue. Seven exact runs across all widths included 16
  independent batches of agentic logits, 12 traces each, rotating
  mixed greedy, full nucleus, singleton and inactive rows, and the
  exact BF16 boundary vectors. All ranks matched. The table gives
  agentic means in µs. Controls are noisy, particularly B1 where
  identical control schedules had medians 95.84, 89.86 and 88.23.
  With the singleton bound the corresponding B1 medians fell to
  57.03 and 56.64, and B2 from 92.99 to 59.82. Group rejection at
  B1/B2/B4 helped little on agentic rows but cost roughly 7–25 µs
  on dense stochastic draws. At B6/8/16 it saved 26/29/46 µs.

| Variant | B4 | B6 | B8 | B16 |
|---|---:|---:|---:|---:|
| Control | 277.22 | 331.92 | 318.06 | 582.77 |
| Counted | 218.83 | 241.05 | 252.16 | 464.73 |
| Counted and singleton bound | 176.18 | 201.00 | 218.52 | 383.71 |
| Counted, bound and group maxima | 151.90 | 175.43 | 189.68 | 337.67 |
| Chained and bound through B8 | 142.45 | 185.29 | 231.34 | — |
| Chained, bound and group maxima through B8 | 139.71 | 190.23 | 230.49 | — |

* 16:41:47–16:43:53 UTC, ab1dfa2d42f, 0.035 h device after
  1.58 h queue. Exact all 9,175,040 prefill and four-step logits,
  1,120,059,392 cache bytes and all seeded draws. Median ms with
  independent versus shared P128 projections and experts was
  86.602→63.700 at two clients, 173.761→90.700 at four,
  346.385→135.316 at eight. Eight clients saved 211.069 ms
  versus 145–180 ms predicted. Keep opt-in for full serving tests.
* 16:44:00–16:44:46, estimate 0.035 h, actual 0.013 h host.
  `CASCADE_FAST_SAMPLER=1` selects the singleton bound across
  all widths, chaining at B4, counted thresholds and group maxima
  at B6/B8/B16. `CASCADE_TP_READBACK=1` selects mode 2 through
  B8, mode 1 at B16, unchanged B1 and prompt behavior. Individual
  environment overrides remain available. Both switches default
  off. Mock checks passed 96 sampler and 72 TP descriptors.

### Incomplete groups of one-page clients

* 16:45:18–16:47:33 UTC, estimate 0.13 h through device testing,
  actual 0.038 h host. At measured 2/4/8 costs of 63.7/90.7/135.3
  ms and ~43.3 ms solo, padding a 7-client tail to 8 and avoiding
  splitting 4+2+1 could save 62.4 ms. A group of 6 could save
  19.1 ms, 3 could save 16.3 ms, 5 could cost 1.3 ms.
* `CASCADE_PACK_PADDING=3,5,6,7` enables the trials only alongside
  `CASCADE_PACK_PROMPTS=1`. Missing clients execute fixed zero IDs
  from position zero in the reserved Mamba slot and reserved KV
  pages beyond the active pool. They have no host-visible histories,
  callbacks, sampling draws, active rows or token counts. Shutdown
  reports live and guard counts separately. The 640 dispatch cases
  passed with both policies. Twelve additional mock placements
  checked metadata, guards, ID uploads, addresses and exposed draws.
  `tt.test_packed --padding` checks complete caches after priming
  guard pages, then times serial, padded and unpadded splits.

### FP32 residual handoff

* 16:51:34–16:55:22 UTC, estimate 0.25 h through device tests,
  actual 0.063 h preparation. At 65950df9335 B1 after 4,096 tokens
  the post-read contribution and residual stores took 67.75 µs,
  excluding the subsequent normalization reads. Eliminating the
  last DRAM transfer in 51 programs and all but the scale fetch
  in their successors could save 0.3–1 µs per site or 15–51 µs
  per step. B16 currently writes and reads all 84 FP32 tiles.
* `CASCADE_L1_HANDOFF=1` opts into pinned FP32 skip and RMS inputs
  in two 32 KiB regions of idle prompt inbox storage, alternating by
  layer. The packer writes the local tile and the writer assembles
  the adjacent seven-column stripe, sending live faces only.
  Mode 2 sends whole tiles. Layer observers, prompts, alternate
  layouts without a worker inbox, BF16 residuals and the final
  hidden output retain ordinary DRAM behavior. All 624 mock layer
  layouts and four SFPI compile checks passed. The new
  `tt.test_joint_decode --handoff` mode includes terminal-state
  comparison after 96 successive on-device draws without host
  synchronization between steps.

### Sweep first-token audit

* 17:05:15–17:06:54 UTC, estimate 0.08 h, actual 0.028 h
  preparation. `python -m models.autoports.nemotron_cascade.serving.wave_audit
  --clients JOB/quick-sweep.jsonl` also accepts `sweep.jsonl`.
  Intersect each client's wait for the first token and subsequent
  decode interval with the union of adapter activity across clients.
  Partition each wall interval exactly once among prompts, decodes,
  both and uncovered time. The engine fields independently report
  vLLM cumulative times divided by completed requests. Queue time
  can overlap other users' prefills, so avoid adding it to adapter
  times. The asynchronous prefill completion observer must be enabled
  for observed completion of intermediate calls. These host-visible
  windows can include queued work.
* CPU checks passed against all six point rounds at 65950df9335, a
  two-user overlap fixture and 1,000 random overlapping interval sets
  cross-checked against direct nanosecond counting.

### Quick sweep d8af9ab2355 and long SSE bursts

* 17:04:20–17:17:28 UTC, 788.12 s device for the combined job.
  The 560.142 s sweep had no host sampling in 5,436 decode steps
  including warmup. Mixed had none in 2,185 steps. All 2,807 async
  prompt completions paired and no prompt work was repeated. At the
  128/128 point the adapter took 41.537 ms of 47.985 ms to first
  token. Engine queue was 0.036 ms, other prefill 2.097, other
  engine 1.606 and HTTP client 2.710. The 212.477 tok/s point
  had five positive launch gaps in 630 intervals, 0.00692 ms mean.
  Across clients, mean first-token wall times in ms partition as
  follows. vLLM queue is a separate overlapping statistic.

| 16-user input | Prompt only | Decode only | Both | Uncovered | vLLM queue |
|---:|---:|---:|---:|---:|---:|
| 128 | 479.97 | 32.20 | 0 | 27.28 | 175.92 |
| 4096 | 1668.43 | 955.16 | 2984.98 | 190.65 | 5091.43 |
| 32768 | 6831.17 | 4288.82 | 33977.37 | 1219.52 | 40717.67 |
| 131072 | 165020.58 | 5758.26 | 46791.43 | 2821.28 | 193954.72 |

* 17:15:02–17:19:23 UTC, estimated 0.10 h host, actual 0.073 h.
  B1 P32768 and P131072 had 121 and 112 distinct HTTP timestamps
  for 128 IDs. Between the adapter's final prefill return and the
  first SSE, 52.714/133.178 ms elapsed and 9/21 decodes finished.
  Last SSE followed last decode readiness by only 0.791/1.098 ms.
  First-to-last HTTP intervals 602.7/620.1 ms were shorter than
  vLLM's 654.1/751.8 ms. Do not use HTTP rate as a proxy for
  steady device speed at these lengths.
* CPU replay with the same d8 prompt and completions took
  27.930/85.244 ms in the native DecodeStream first step.
  Upstream completion protocol construction and serialization of
  all prompt IDs in the first SSE added 1.215/4.915 ms. The HTTP
  client split each pending line after every 8 KiB. Repeatedly
  scanning a growing partial line cost 1.91/23.42 ms on loopback.
  At P1048448 a synthetic 5.98 MB first chunk took 1515.37 ms.
  Preserving chunk boundaries with iter_lines(None) gave
  0.23/0.79/5.96 ms respectively, plus unchanged mandatory JSON
  parsing. P128, shorter than 8 KiB, stayed 0.027→0.026 ms.
  Keep native detokenization to retain compatibility. Its estimated
  isolated 489 ms at 1M is <0.1% of observed prefill.
* The client now consumes chunked transfers one chunk at a time,
  retaining 8 KiB reads on other responses. Check the full input
  ID echo on the first SSE choice and reject duplicates. Before
  changing the client, nine host calls to the installed completion
  stream generator passed, including cold and 29,952-token prefix
  hits at P30000, a 4,224-token hit at P4225, a high-seed draw
  and a near-limit one-token result. Intermediate prefill steps do
  not emit choices in this scheduler. All loopback cases passed,
  including both transfer types and deliberately missing, altered
  or repeated prompt IDs. Live checks still required.

### Integrated readback and sampling trial

* 17:17:28–17:20:52 UTC, 2469fe42a4a, device 0.057 h following
  0.907 h waiting, 0.020 h additional host setup and analysis.
  Exact 160,169,984 active logits and 4,992 rank-local draws
  in the combined trial. TP-only matched all 156,762,112 logits
  and 4,888 draws compared. Included fresh 128-token suffixes
  after shared 3,968- or 32,640-token histories, noncontiguous
  slots, permuted pages, 13 steps each. Below are paired median
  savings in µs versus the same inputs under the control, timed
  from dispatch to completion, 12 samples excluding first use.
  At 4,096 with only 5 or 15 active users the gains were 152.94
  and 251.36 µs respectively.

| Width | TP 4096 | TP and sampling 4096 | TP 32768 | TP and sampling 32768 |
|---:|---:|---:|---:|---:|
| 1 | — | 26.13 | — | 36.60 |
| 2 | 70.82 | 107.07 | 95.09 | 122.98 |
| 4 | 87.59 | 202.75 | 90.06 | 206.55 |
| 6 | 28.55 | 154.68 | 52.18 | 157.90 |
| 8 | 60.97 | 191.25 | 44.16 | 155.29 |
| 16 | 46.22 | 265.28 | 33.21 | 279.40 |

* Gains at B6/B8 were below isolated TP projections of 122/120
  µs but positive. B1 after 4,096 had mean −12.85 µs despite
  positive median gains, B1 after 32,768 had mean +32.84 µs.
  Trial selected group maximum rejection at every width.
  The later fast preset restricts it to B6 and above per the
  isolated dense-draw results. Keep this setting for integrated
  verification. At 17:21:36 the handoff waiter was interrupted
  during its exclusive lock wait without opening a device.
  In light of 199 cold JIT builds over 204 s here, the additional
  L1 variants and 96 self-fed draws need a longer watchdog.

### Replay JSONL boundaries

* 18:24:55–18:25:54 UTC, estimated 0.03 h, actual 0.016 h.
  A raw U+2028 occurred inside a GPQA reply. Iterate JSONL by LF
  bytes so Unicode line and paragraph separators and NEL remain
  within their strings. Tested 135 live records, including the raw
  separator. Added U+2028/U+2029/U+0085 coverage to check_replay,
  retaining all eight positions and 1,048,576 exact logits. Rebuilt
  the db4ecd5fea7 SWE2 plan with the previous and new readers,
  identical bytes for 96 calls and 25,546 tokens. The older frozen
  13:55 and 14:05 paired runs on that model used the earlier
  83-call, 19,449-token plan.
* 18:32:03–18:33:17 UTC, estimate 0.04 h, actual 0.021 h.
  Reused the same reader for tokenizer and online renderer checks.
  LF iteration also covers step timing requests. On a test copy of
  all 96 db4ecd5fea7 SWE2 replies carrying additional raw Unicode
  separators, both renderers matched 2,285,976 server input IDs.
  All 15 d8af9ab2355 timing reports were byte-identical after the
  same injected metadata.

### Guarded packing results

* 19:00:41–19:03:31 UTC, 16ceb039dc5, 0.047 h device after
  2.20 h in the shared job queue. With both fast sampler and TP
  readback flags active, all 22,937,600 logits matched serial calls,
  including four permuted followups. Seeded IDs were exact. Five
  full-cache checks covered 5,600,296,960 bytes including active,
  guard and idle slots and pages. The following medians include
  host transfers and sampling for real users only.

| Active clients | Executed rows of 128 | Serial ms | Split ms | Packed ms |
|---:|---:|---:|---:|---:|
| 2 | 2 | 86.315 | — | 63.622 |
| 3 | 4 | 130.068 | 106.645 | 91.071 |
| 4 | 4 | 173.988 | — | 90.567 |
| 5 | 8 | 216.812 | 133.144 | 135.098 |
| 6 | 8 | 266.967 | 153.852 | 136.312 |
| 7 | 8 | 307.382 | 196.391 | 135.347 |
| 8 | 8 | 347.658 | — | 134.915 |

* Choose padding at 3, 6 and 7 users for integration. It saved
  15.57, 17.54 and 61.04 ms, near estimates of 16.3, 19.1 and
  62.4 ms. A five-user tail should split 4+1 (1.95 ms faster).
  This predicts about 313 ms of adapter prefill for the 1+8+7
  pattern previously measured at 665 ms.

### Residual handoff trial 0105a236663

* 19:26:10–19:33:51 UTC. After 2.05 h waiting the device test
  took 461.12 s (0.128 h), including 430 cold compile warnings.
  The earlier 300 s watchdog estimate had been too short. With
  `CASCADE_TP_READBACK=1 CASCADE_FAST_SAMPLER=1` the pinned L1
  residuals matched the DRAM control at all 160,169,984 logits
  and 4,992 rank-local sampled IDs per variant. This included
  active counts 5 and 15 inside the next larger buckets. After
  96 consecutive self-fed draws the final logits, IDs and every
  active position on all four chips matched at 1, 6 and 16 users.

| Batch | 4096 paired gain µs | 32768 paired gain µs | 4096 continuous step µs | 32768 continuous step µs |
|---:|---:|---:|---:|---:|
| 1 | 102.06 | 111.34 | 4678.68→4574.07 | 5038.12→4930.83 |
| 2 | 193.44 | 187.41 | — | — |
| 4 | 232.36 | 222.36 | — | — |
| 6 | 178.83 | 192.53 | 11510.40→11333.19 | 12892.56→12714.65 |
| 8 | 138.57 | 101.86 | — | — |
| 16 | 149.35 | 147.78 | 20717.13→20574.76 | 21749.64→21615.20 |

* The paired columns show median time saved in 12 identical
  teacher-forced steps with active faces (mode 1). At B8 after
  4096 the mean regressed 150.47 µs despite the median gain.
  All other paired means improved. The continuous B1 gains
  104.61/107.29 µs exceeded the 15–51 µs estimate. Whole-tile
  mode saved only 67.06/69.48 µs at B1. Choose mode 1 for the
  integrated trial and keep these controls opt-in here.

### Bounded bursts with a short generation and long incoming prompt

* 19:35:03–19:41:26 UTC, estimate 0.36 h through both server
  tests, 0.106 h preparation. In the d8af9ab2355 mixed run the
  seventeenth client waited 18.597 s for a free slot, 9.083 s
  when one incumbent finished early. All but 3.51/3.56 ms of
  these waits overlapped active decode windows. The next prompt
  started 17.2/18.5 ms after the first finish, including one
  outstanding step. After admission its adapter windows spanned
  4.875/6.641 s with 5/93 interleaved decodes. Even eliminating
  every uncovered interval after admission would move the slower
  staggered first token by only 200 ms of 15.78 s.
* Uniformly reducing the burst length from three to one on a
  16-client wave could improve 4096-token TTFT by 675 ms while
  costing 23.06→20.11 tok/s/user. At 32,768 it could drop
  18.93→7.22 and at 131,072 the slowest client could fall to
  4.97. Keep three under load. If only one client is decoding,
  frequent switches to a long prefill can stretch a brief reply
  without helping the prompt. In this case opt in with
  `CASCADE_SHORT_BURST=1`. Count only admitted, partially filled
  prompts, after clipping cache hits. With exactly one generating
  and one prefilling request, allow twelve steps per insertion if
  the generator's output limit remaining is six or fewer per full
  1024-token chunk remaining. Otherwise retain three. The plugin
  still handles completion, cancellation, preemption and release.
* Replay median decode service by active width, measured prompt
  spans after removing queued overlap, 3.05 ms return to prefill
  and 1.55 ms reload gap. On the 16-client waves the simulator
  predicts 12.64, 88.39 and 413.71 s against measured 12.78,
  88.51 and 415.96 s. The longer bursts leave the first wave
  unchanged, project 18.93→58.70 tok/s/user with +55 ms TTFT
  at 32768, and 18.04→56.19 with −1.06 s TTFT at 131072.
  Verify both users on asymmetric arrivals and replay the mixed
  waves before choosing any setting. The loopback timing harness
  matched 1,369 fixed-seed IDs across the five new cases.

### Decode RMS partials

* 19:44:56 UTC, estimate 0.16 h for a paired physical-step
  comparison. A layer's 12 producers handle 84×12 RMS reads of
  64 bytes per active row, or 86,016 B each for 16 rows. At
  roughly 40 GB/s per source the lower bound for that exchange
  is 2.15 µs. Multicast each stripe once, including the local
  copy, before the existing writer barrier. The aggregate source
  volume falls by 84× while each destination still receives 12
  stripes. Estimate 70–95 µs saved over 52 layers at B16 and
  15–35 µs at B1 where packet issue dominates. The switch
  `CASCADE_RMS_MULTICAST=1` affects decode writers only. Offline
  SFPI compilation passed for Mamba B1, attention B4 and MoE
  B16. Compare on `tt.test_joint_decode --rms` with the L1
  residual handoff, sampler and TP readback options enabled.

### TP residual arithmetic

* 19:47:05 UTC, estimate 0.07 h through isolated tests. Existing
  decode runs four full-tile SFPU additions. There are 32 vector
  groups per tile, 4–16 in active rows at B1–16. At six issued
  cycles per group including dependencies, cutting these four
  calls to two shorter ones could save 0.5–1.0 µs/layer, or
  26–52 µs per step. `CASCADE_TP_SUM=1` limits all adds to active
  faces. Mode 2 also loads rank tiles 0 through 3 into separate
  FP32 destination registers and adds them left-to-right in one
  SFPU call. The final residual add stays last. No prefill
  changes. `tt.collective --sum-sweep` uses random FP32 residuals,
  all six widths and both alternating sites, retains the BF16
  rounding check, and requires equality against sequential FP32
  additions on all four ranks. Offline SFPI compilation passed
  on Mamba B1, attention B16 and compressed expert B6.

### Counted multi-page suffixes

* 19:49:04 UTC, estimate 0.24 h through joined measurements.
  Concurrent final prompts shared only 1.022 s of 16.179 s
  observed prefill windows on GPQA198, 16.407 s of 1713.636 s
  across d6654d01b53 long evals, and 4.320 s of 265.853 s on
  db4ecd5fea7 Tau. Even perfect batching of arbitrary-length final
  clients could not save more than these shared windows. Many
  single-user suffixes take multiple traces, each of which revisits
  much of the expert table.
* Use approximate 23/43/63/90/135 ms costs for T32/128/256/512/1024.
  A 241-token reply extension currently takes a full T128 trace
  and a partial T128, about 86 ms. One T256 could save ~23 ms.
  Replay uncached lengths in the successful reply logs, excluding
  probe calls and subtracting vLLM's cached prefix. Project 80.68 s
  saved on d6654 SWE30, 7.97 s on Terminal, 45.43 s on db4 Tau
  and 3.16 s on 65950 GPQA198 if these costs apply. This estimate
  assumes aligned chunks up to the final suffix and ignores route
  mix, partial occupancy and SDPA time at longer contexts.
* `CASCADE_LONG_TAILS=1` opts into T256 at 161 live tokens, T512 at
  289 and T1024 at 641. Full and partial lengths use the same
  captured trace. Packed independent clients keep separate static
  traces. The mixer receives the live row count, the expert histogram
  skips padded tokens, and the vocabulary projection gathers the
  correct final tile. Only a completed 128-token page can produce
  a snapshot. A host replay of 4,940 lengths and offsets preserved
  all restore and save boundaries and every final tile index.
  With the switch off all schedules matched the prior code. With
  it on 3,204 schedules used fewer traces. Invalid alignment,
  lengths and partial-page snapshot requests were rejected.

### Adaptive interleave result

* 4fd63d77aeb, 20:22:27–20:35:28 UTC. The two validations took
  387.09 and 393.11 s after the first queued for 0.67 h. Total
  active time including implementation and analysis 0.35 h vs
  0.36 h estimated. Both used the same model and settings, with
  fast sampler, TP readback, residual handoff 1, packed prompts
  and padding 3/6/7 enabled. Only CASCADE_SHORT_BURST changed.
  The paired burst suite had identical fixed-seed outputs in all
  1,369 positions. The 16-user rounds used normal sampling. All
  46 prompts in each run matched the first streamed prompt IDs
  exactly. Both runs computed 544,310 prompt tokens, zero replay,
  517 intermediate chunks and 46 device prompt draws, without
  preemption or a host decode draw (0/3379 and 0/3495).
* The adaptive schedule is now the default with the shipped 3:1
  policy. No server flags are required. At the end of a prefill
  chunk with exactly one active decode and one partial prompt,
  compare remaining maximum output tokens with six times the
  remaining full 1024-token chunks, after cache clipping. If
  positive and at most this bound, run up to 12 decode steps
  before the next prefill. Recheck at each insertion. Waiting
  requests do not qualify until admitted. With any other mix
  retain three steps. Slot limits, cancellation, output budgets
  and prefix handling are unchanged. CASCADE_SHORT_BURST=0
  selects the original three throughout.

For each pair, the new request arrived after the incumbent's first
token. Rates use the requested output tokens after the first divided
by the observed first-to-last span. Each cell shows control → adaptive.

| Incumbent input/output | Incoming input/output | Incumbent tok/s | Incoming TTFT ms | Incoming tok/s | Both complete s |
|---|---|---|---|---|---|
| 257/92 | 24901/73 | 22.575 → 59.802 | 3929.22 → 3906.11 | 194.919 → 207.640 | 4.397 → 4.353 |
| 617/157 | 50173/103 | 18.415 → 61.643 | 8460.56 → 8233.02 | 215.083 → 198.968 | 9.072 → 8.882 |
| 348/128 | 5166/48 | 91.121 → 90.467 | 792.76 → 798.98 | 150.199 → 147.955 | 1.496 → 1.509 |

| Simultaneous inputs, 128 out | Tok/s/user | Mean TTFT ms | Wall s |
|---|---|---|---|
| 4 × 32768 | 25.425 → 72.249 | 12514 → 12437 | 21.173 → 20.917 |
| 2 × 131072 | 32.690 → 90.770 | 35716 → 35610 | 48.591 → 48.305 |

The profiler recorded seven and twelve full 12-step insertions
on the two long incoming prompts, zero on the short one, and
30/10 on the simultaneous waves. Decode rows overlapped less
often, so the number of steps rose 1194→1310 even as suite wall
fell 85.079→84.308 s. Every one of the 92 total requests completed.
The usual mixed stress test took 2185 steps in both builds.

| Mixed case | Incumbent tok/s/user | Slowest survivor during admission | Incoming TTFT s | Incoming tok/s |
|---|---|---|---|---|
| 16 equal | 54.548 → 55.740 | 15.690 → 15.914 | 23.055 → 22.653 | 210.751 → 210.578 |
| 16 staggered | 42.409 → 42.156 | 14.271 → 14.207 | 15.926 → 16.133 | 45.627 → 46.888 |

The two mixed runs packed 30/31 active one-page prompts and
2/3 guard rows. The small changes in mixed timings include this
admission jitter. The large incumbent gains on brief replies,
matched IDs, and similar or slightly shorter wave wall times
support enabling the bounded policy. The diagnostic measurements
do not replace final sweeps.

The default and override CPU scheduler checks passed again after
changing the setting. They cover cancellation, prompt-only cache
publication, prefix clipping, saturated and primed capacity, the
largest inputs, long-running decode, and the active 16-user limit.

### Packing decode RMS reductions

* 20:32:18 UTC, estimate 0.20 h through full replay. The compact
  stripe idea from aee2e164c29 can also trim 9–11 copy_tile calls
  from the second decode reduction. Twelve aligned stripes of
  4/8/16 rows × 16 FP32 columns occupy 3072/6144/12288 bytes.
  Pack them directly into the consumer's 1/2/3 tiles during
  multicast. Sum the even SFPU vectors in the same producer
  order and leave inverse RMS and scaling unchanged. At ~0.1 µs
  per avoided FP32 copy and a shorter SFPU loop, aim to save
  35–75 µs over the 52 layers in addition to the multicast gain.
  `CASCADE_RMS_MULTICAST=2` opts in. The CPU layout replay
  matched 14,800 active row sums exactly with NaNs in inactive
  lanes. Offline SFPI compilation passed for B1 Mamba, B16 GQA
  and compressed B6 experts including the grouped TP add.

### Select peer reads for the packed sum

* 5ab874710e9, 20:54:41–20:59:42 UTC, 0.083 h device after
  1.14 h queue, ~0.12 h active including preparation and review
  vs 0.16 h estimated. Exact 160,169,984 active teacher-forced
  logits and 4,992 sampled rank IDs, also exact after 96 extra
  self-fed steps on B1/6/16 at each context. Twelve simultaneous
  multicasts increased latency at every width. With identical
  payloads and arithmetic, any source bandwidth saving was far
  smaller than the cost of concurrent grid broadcasts. Leave off.

| Context | B1 | B2 | B4 | B6 | B8 | B16 |
|---|---|---|---|---|---|---|
| 4096 added µs | 680.77 | 1145.71 | 1103.17 | 817.79 | 930.22 | 547.17 |
| 32768 added µs | 607.44 | 1054.38 | 1197.83 | 839.52 | 938.44 | 552.98 |

These are paired medians. At 32768, continuous steps increased
by 631.95, 815.81 and 552.78 µs at B1, B6 and B16. Even the
high estimate of 75 µs from compact reductions cannot recover
this gap. Run the packing comparison against the original
peer reads alone. `tt.test_joint_decode --packed-rms` now writes
those same reads into compact stripes via `CASCADE_PACK_RMS=1`.
Multicast and stripe packing can still be studied independently.
Offline SFPI compilation passed on all 12 worker binaries. The
packed probe remains within the prior estimate.

### Isolated TP addition result

* 22a367286e7, 21:00:28–21:00:48 UTC, 0.0056 h device after
  1.19 h queue, ~0.044 h active vs 0.07 h estimated. All four
  chips matched the CPU reference exactly, before and after each
  of five 100-pair trace loops using alternating helper sites.
  The BF16 conversion check also passed at B1 and B16.

| Batch | Full add µs | Active faces µs | Grouped ranks µs | Best projected saving over 52 layers µs |
|---|---|---|---|---|
| 1 | 14.753 | 14.603 | 14.508 | 12.74 |
| 2 | 14.996 | 14.813 | 14.789 | 10.76 |
| 4 | 15.456 | 15.182 | 15.200 | 14.25 |
| 6 | 16.101 | 15.729 | 15.771 | 19.34 |
| 8 | 16.756 | 16.419 | 16.433 | 17.52 |
| 16 | 20.771 | 20.591 | 20.621 | 9.36 |

The projection is less than half the estimated gain. The test
includes a separate input and output alongside the TP exchange.
Keep the reduction options off pending complete step measurements.

### Joined multi-page tail results

* 8fc1d5bce63, 21:24:14–21:27:16 UTC. The physical test ran
  182.03 s after 0.40 h in queue. Estimated 0.24 h, actual
  ~0.23 h active including coding, host and device tests and
  analysis. The joined test used the mixed vocabulary and
  compressed last five expert layers, FP32 residuals and the
  width-specific dual projection defaults. Warm both the
  original fixed-size kernels and the counted variants before
  capturing either. Alternate traces on identical tokens, live
  slots and shuffled pages, with both cold starts and restores
  after 128 tokens. Between control and trial, poison
  the slots and pages with unrelated tokens. Sample at the card
  settings, time from metadata and input preparation to the
  sampled ID read, and take each median of three interleaved runs.
* The separate SSD, attention and expert probes are in the
  corresponding kernel reports. The full model matched 20,316,160
  logits over 31 cases, including three decode continuations
  and a restore into another slot at the final completed page.
  Six seeded draws per case agreed. All 4,127,916,032 bytes of
  active, idle and guard state and KV matched in four comparisons.
  Three independent one-page clients packed into four lanes
  also matched their 393,216 individual logits.

| Valid rows | Prior traces ms | Counted ms | Saved ms |
|---|---|---|---|
| 161 | 67.035 | 55.346 | 11.689 |
| 255 | 78.661 | 59.906 | 18.754 |
| 256 | 59.643 | 59.627 | 0.016 |
| 289 | 87.015 | 73.609 | 13.406 |
| 511 | 137.866 | 84.959 | 52.906 |
| 512 | 84.753 | 84.752 | 0.001 |
| 641 | 138.878 | 102.897 | 35.981 |
| 1023 | 222.855 | 122.626 | 100.229 |
| 1024 | 122.344 | 122.354 | −0.010 |

All listed rows start after 128 tokens.
Every tested partial width improved, including all six cold cases.
The 1024-row control without vocabulary projection took 121.302
vs 121.323 ms across eight different inputs, with exact continuation
logits on each. Enable the tested crossovers. Below them, an
additional trace can be as small as T32. Even deleting the second
trace outright in the remaining 537 SWE30 opportunities would save
only ~17.4 s at the earlier 23/43 ms estimates, under 0.13% of its
wall. Do not change those thresholds without measurements.

Using nearest observed savings within the same final 128-token
page instead of the prior timing estimates, the replay projects
82.44 s saved across 1,813 SWE30 replies, 8.03 s across 178
Terminal replies, 43.67 s across 1,216 Tau replies and 2.53 s
across 127 GPQA replies. These projections exclude unmeasured
changes in scheduler overlap and route mix. The test predates
the new expert schedules and does not replace their joined
checks or final HTTP qualification.

### Check complete served windows

* 21:31:02–21:33:25 UTC. Estimate 0.05 h, actual ~0.04 h.
  Run `python -m models.autoports.nemotron_cascade.serving.audit JOB --reconcile`
  after a successful validation. This host-only check leaves serving
  untouched. A sorted arrival cannot precede the corresponding
  sorted readiness timestamp even if client threads run in another
  order. Check this separately for first tokens and decode tokens.
  For each measured wave independently, compare the issued active
  rows with delivered inter-token intervals. Where routing records
  exist, also sum the logical KV lengths of those rows. Each client's
  consecutive positions start at the full prompt length including
  prefix hits. A one-token completion contributes zero decode reads.
* d8af9ab2355 matched 9,525 decoded IDs and 364,832,011 KV tokens
  in the quick sweep, 32,478 IDs and 28,799,394 KV tokens in mixed.
  Both 4fd63d77aeb mixed probes agreed. The 4fd3de21cf2 validation
  passed all timestamp and active-row checks, including 53,802
  decoded IDs across the staggered and resumed probes. It had no
  route file. Negative tests on private copies changed one context
  by one and moved an observed ID before its result was ready.
  Both failed the corresponding assertions.

### Distribute rank readback

* 21:34:35–21:39:45 UTC, estimate 0.15 h through the isolated
  comparison, ~0.086 h preparation. With three remote rank slots on
  one helper, 42 workers read 129,024 bytes there at B16. Using
  one helper per source rank and link reduces that to 43,008
  bytes, at most 1.99 µs saved at 43.2 GB/s per link endpoint.
  Allowing for another arrival signal, project 50–90 µs across
  all 52 layers at B16 and 20–40 µs at B6. B1 has only 8,064
  bytes per helper and keeps its ordinary single-packet exchange.
* `CASCADE_TP_SPLIT_RX=6,8,16` opts those batches into using
  eight x=10 receivers and two x=10 senders in the worker-paired
  pool. Packet data and completion reach the same NoC destination.
  Six receivers acknowledge, three per link. Site selection now
  alternates inbox offsets and counters. The direct fabric multicast
  alternative reaches an assertion in `fabric_edm_packet_transmission.hpp`.
  No new L1 allocation. Nine offline SFPI builds and 16,128 mock
  worker placements passed. `tt.collective --split-rx-sweep`
  compares control, trial and repeat control on both layer sites.

### Counted tails with grouped scheduling

The same cold, cached, packed and continuation probes passed again on
5ada16060fa, 21:31:24–21:34:20 UTC. The parent scheduled this
integration comparison. New measured savings for 161, 289, 641
and 1023 live rows after restoring 128 were 17.703, 14.135, 27.755
and 86.864 ms. The 1024-row headless controls measured 116.919
and 116.905 ms. Repeating the projection on the same historical
suffixes gives 77.04 s saved on SWE30, 7.57 s Terminal, 45.03 s
Tau and 3.15 s GPQA198. The choice of crossover stays unchanged.
Host analysis ~0.01 h within the previous integration estimate.

### Decode packed RMS measurements

* 8ceae291431, 21:44:17–21:50:37 UTC. Device time 380.079 s,
  ~0.18 h total active against 0.20 h estimated plus 0.22 h
  waiting. The comparison kept peer reads, compressed expert
  layers at the end of the stack, and active-row residual handoff.
  Exact comparisons passed over 160,169,984 logits and 4,992 rank
  draws including partially filled B6 and B16. Six additional
  self-fed 96-step loops matched the final logits, positions and
  IDs. Positive numbers below are saved µs over the complete step.

| Context and measurement | B1 | B2 | B4 | B6 | B8 | B16 |
|---|---|---|---|---|---|---|
| 4096 paired median | −2.51 | 35.84 | 20.17 | 24.41 | 11.10 | 11.64 |
| 32768 paired median | 6.83 | 28.66 | 23.99 | 4.21 | 21.55 | 14.40 |
| 4096 continuous | 2.31 | — | — | 17.10 | — | 14.10 |
| 32768 continuous | 2.72 | — | — | 19.39 | — | 17.11 |

At 4096 the 5→6 and 15→16 padded medians saved 36.35 and
24.88 µs, while their paired means saved −70.11 and 21.14 µs.
The packed reduction fell short of the 35–75 µs target in
every continuous test. The largest continuous gain was below
0.2%. Leave `CASCADE_PACK_RMS` off.

### Distributed TP measurements

* 6b609a38941, 22:03:11–22:03:23 UTC, 12.002 s on device
  after 0.38 h waiting, ~0.11 h active vs 0.15 h estimated.
  All 600 FP32 comparisons on the four ranks matched exactly
  over 11,612,160 elements. Each variant changed its input
  between alternating sites four times. It also replayed five
  sets of 100 paired steps on the final input.

| Batch | Initial control µs | Separate receivers µs | Repeated control µs | Projected saving over 52 layers µs |
|---|---|---|---|---|
| 2 | 15.035 | 15.138 | 15.031 | −5.46 |
| 4 | 15.462 | 15.845 | 15.491 | −19.16 |
| 6 | 16.104 | 16.425 | 16.089 | −17.08 |
| 8 | 16.761 | 17.097 | 16.740 | −18.02 |
| 16 | 20.764 | 20.369 | 20.769 | 20.67 |

Use the average of the two control medians. The B16 difference
would save under 0.11% against the previous 19.95 ms step and
the smaller batches regressed. Leave the receive layout unchanged.

### Prompt packet admission and route balance

* 22:42:23 UTC. Estimate 0.24 h for the first sweep including
  comparisons. A chip contributes 128 × 2688 BF16 values, or
  688,128 bytes. Replicate on the two-link ring for 2,064,384
  directed hop bytes per chip per 128 rows. Each of four directed
  link endpoints averages 516,096 bytes. The earlier 71.347 µs
  T128 and 482.340 µs T1024 direct exchanges give 7.23 and
  8.56 GB/s per endpoint including both probe transfers. Existing
  posts measured 87.45 and 519.29 µs. Dual senders alone did
  little in the earlier schedule.
* For each row one forwarding direction carries 11 relayed packets
  and the other carries 10. The busiest endpoint carries 1,024
  packets per T1024 vs an even 1,008. `CASCADE_TP_BALANCE=1`
  changes the forwarding direction by row, 2 by source rank and
  3 by both. The 1.56% reduction alone could save ~1.1 µs per
  T128 and ~7.5 µs per T1024 if link time dominates.
* With `CASCADE_TP_LEAD=k` the sender may start after both
  workers of each first k packets publish. They add 64 to the
  arrival count. All remaining workers together add at most 40.
  The sender waits for the entire group before issuing packet
  k+1. The same fixed pairs release the two earlier receive
  slots. For each pair, a peer that releases row 2 has consumed
  row 0. Receiving that row before the following group allows
  row 0 to be reused. The same holds for rows 3 and 1. Receiving
  the following group's row 0 proves completion of the preceding
  group and its last two rows. Keep the outgoing buffer fence.
  A 4 KiB packet interval averaged over 21 packets per row gives
  about 0.72 µs at T1024. Hiding one extra packet interval per
  row would save another 2.9 µs per group. Aim for combined
  1–4 µs T128 and 8–30 µs T1024. All switches default off.
* Host checks covered 7,020 threshold cases, 21,504 routes and
  14,112 reuse dependencies across ranks, row slots, workers and
  groups. Eighteen Blackhole SFPI builds passed, including the
  grouped expert writer and both lengths.

### Overlap TP result stores, 22:49 UTC

Estimate 0.18 agent-hours for a paired isolated trial. Keep both
changes off by default. The T1024 control spends about 1,200 cycles
in the last pair's reduction and 700–950 more draining the output,
roughly 1.5 µs per group. Starting each following group before this
wait and write gives at most 7 × 52 × 1.5 µs = 0.546 ms per T1024,
target 0.30–0.50 ms. T128 has one group. Publishing the expert's
first tile three tile copies earlier targets 0.01–0.03 ms across
the 23 experts there. `CASCADE_TP_STORE` bit 0 uses the independent
four-tile FP32 queue CB52 to hold a completed group while publishing
the next four BF16 partials from CB6. The writer drains CB52 before
taking the new receive slots, and drains the final group before
returning. Bit 1 allows each expert writer to publish as soon as its
first partial is ready, with a cumulative wait before reading each
further tile. Eighteen offline SFPI checks passed. The paired
`tt.test_prompt_links` compares every rank with the unmodified
schedule including counted expert tails. Five calls per timing
interval, with rotating trial order after warmup.

### Joined 12 timestamp audit

Server job 20261226-223628-c6f141e3fee with tail compression,
22:36 UTC. Estimated and spent 0.06 agent-hours on analysis. All 55,565 phase
events reconciled. There were 150,722 computed, 150,400 cached
and zero recomputed prompt tokens. The 127 intermediate chunks
all produced asynchronous timing events. Chat, point, cache, packed, mixed
and staggered probe had zero host steps out of 112, 762, 216, 864,
2,185 and 37,491 respectively. All 22 API checks passed, with
9,325 of 13,935 steps sampled on host (66.9178%, 407.358 s).
The 204.314 s deterministic probe delivered 53,802 decode IDs,
matching 865,837,312 KV position reads. No preemptions.

* The five 128/128 repetitions averaged 229.644 t/s. TTFT
  43.612 ms (42.904–44.502) splits into 4.376 ms client to adapter,
  37.535 ms in adapter events and 1.702 ms adapter to client.
  Earlier 4fd3de21cf2 took 51.352 ms = 7.245 + 41.880 + 2.227.
  The device timer covered 37.523 ms, other prefill 1.858 ms,
  queue 0.033 ms, other engine 1.514 ms and HTTP client 2.683 ms.
  The decode interval was 4.355 ms at the client versus 4.333 ms
  between ready events. Only the first step of each request showed
  a positive gap, 0.637 ms each or 0.0051 ms per interval overall.
  Median ready to client was 0.896 ms, maximum 5.374 ms.
* Mixed 59.726 t/s per user, 938.722 total, minimum during prefill
  17.376. Incoming TTFT 21.090 s = 16.788 s waiting for a free
  slot plus 4.302 s. Staggered 47.701 t/s per user, 726.333 total,
  minimum 15.606. Incoming TTFT 14.388 s = 8.365 s plus 6.023 s.
  Maximum gaps were 148.25 ms and 190.10 ms respectively.
* c6f141e3fee validation also matched all 26,720 IDs in the
  independent cold generator across ten requests. Clean close,
  elapsed 1,245.249 s.

### Sender issue bound, 22:58 UTC

Estimate 0.21 agent-hours. The direct T1024 exchange averaged
15.07 µs per row. Sending two copies of 86,016 B at the 43.2 GB/s
NoC limit costs 3.98 µs per sender. Measure the other 11.09 µs
by stamping the gate, packet issue, payload retirement and end
of every row. Compare with an intrusive measurement of fabric
credit waits. Collect all eight sender RISCs using the otherwise
unused last 16 worker timer pages per chip. Only the standalone
post timer can enable these counters. Timed launches stay clean.

Each receiving pair gets three packets at its 43.2 GB/s local
endpoint. With the same packet order at every source, up to
2 × 4,096 B (0.190 µs per packet pair) can contend for one
destination. That sums to at most 3.98 µs per row before overlap.
Offset the destination by five packets per source rank, step
across worker rows in strides of five, or do both. Also probe
x10 helper rows near each sender's writers, with each link in
its own row. No changes to arithmetic or packet count. Target
0.5–2 µs T128 and 4–16 µs T1024 per layer if incoming writes
or local deposits stall the links for 3–12% of this upper bound.

Host descriptor checks covered 48,384 source worker assignments
including split writers, helper placement, runtime arguments,
packet permutations and all three timer modes. An offline build
caught a missing guard for the optional lead count. Fixed the
guard and passed 24 SFPI compiles. Controls are
`CASCADE_TP_ORDER=0`, `CASCADE_TP_HELPERS=8,9` and
`CASCADE_TP_CYCLES=0`. Timer values 1 and 2 only affect
standalone post calls explicitly supplied with a timer tensor.

### Publish the following group's first row, 23:02 UTC

Estimate 0.13 agent-hours. `CASCADE_TP_STORE` bit 2 only affects
pipelined multi-group mixer and attention posts. The projected
partials for group g+1 are ready when g drains its third row.
Receipt of that row from every peer proves that every peer
consumed g's first row, including its own packet and the local
sender's packet. The writer can reuse the first row's storage,
deposit g+1 row zero and signal the sender while waiting for g
row three. Require the ordinary full packet gate so the previous
permit counter is always clear. Keep the outgoing fence and
all four receive ACKs. Overlap the current group's final sum
and write (1.5 µs) and a 2048 B × 42 deposit (1.99 µs at
43.2 GB/s), estimated 2–4 µs saved per group or 0.4–0.8 ms
over 7 transitions × 29 posts in T1024. No effect on T128.

Checked pointer wrap for all seven transitions. A causal graph
of 10,880 events per link covered all four ranks, 42 sources per
link and eight groups, including the row-three receive and the
local sender fence through the writer's program order. All 37,632
source and inbox reuse checks passed. Twelve Blackhole SFPI
compiles passed with and without embedded input and store overlap
for T256, 512 and 1024.

### Results with two admission thresholds

* ae67310ba9e, 23:05:28–23:06:21 UTC, 0.015 h device after
  0.276 h queue. Host design, implementation and analysis 0.125 h,
  0.140 h total active versus 0.24 h estimated. Two routing planes
  confirmed. Both lengths passed all FP32 checks, repeated traces,
  exact rank and control comparisons. The reference times below
  average two controls. Seven trace medians per schedule, twelve
  calls per trace. Direct is the BF16 partials to FP32 residual
  program, a proxy for the transfer cost inside an expert. M and
  attention include output projection. Estimated total gain over
  23 direct, 23 M and six attention calls. Only stages 6 through 12
  are valid for pipelined T1024, where reader gather skips writer
  stamps 4 and 5.

| Length | Early packet count | Balance | Direct µs | M µs | Attention µs | Estimated gain ms |
|---:|---:|---:|---:|---:|---:|---:|
|128|0|0|71.309|87.395|87.817|0|
|128|0|1|71.406|87.157|87.050|0.008|
|128|0|3|70.798|87.104|87.303|0.022|
|128|8|1|70.644|86.553|86.669|0.042|
|128|12|1|70.136|87.282|86.790|0.036|
|1024|0|0|481.416|517.240|517.228|0|
|1024|0|1|481.426|513.830|514.195|0.096|
|1024|4|0|466.667|499.975|499.870|0.840|
|1024|8|0|460.549|494.064|494.485|1.149|
|1024|12|0|466.752|495.833|495.799|0.958|
|1024|16|0|477.431|506.753|507.804|0.389|
|1024|8|1|456.779|489.983|489.808|1.358|
|1024|12|1|464.722|494.591|494.185|1.043|

### Multiple packet thresholds, 23:08 UTC

Estimate 0.15 agent-hours. At T1024 issuing the first eight
packets early recovered about 24.6 µs per direct exchange,
0.77 µs per 32-token row. Split the last thirteen packets into
smaller consecutive blocks too. Even half as much remaining idle
time would cost 12.3 µs per exchange, about 0.64 ms per 52
layers. Target 3–10 µs over the best two thresholds, with no
T128 regression. For `CASCADE_TP_CHUNK=k`, 3 ≤ k ≤ 10, allocate a
base 16 or 32 digit in the 32-bit arrival counter per contiguous
block. Earlier blocks have higher significance and a full block
contributes 2k increments. Every digit fits separately and even
seven base-16 digits fit the word. A second counter alternating
between groups permits primed row 0 deposits before all preceding
packets have issued. Row 1 deposits and row 2/3 ACKs still follow
the outgoing fence. Keep the previous release control available.

* C++ checks used the same threshold implementation as the chip.
  958 missing-worker cases and 7,240,000 randomized arrivals
  or threshold checks passed. The largest full count was
  107,374,182. A separate causal graph allowed packets to
  issue immediately upon receipt of just their own two workers,
  independently within each row. It checked 13,696 events per
  link. All 37,632 transfer reuse checks and 9,072 counter
  reuse checks passed. Descriptor probes checked 96,768 worker
  assignments. Twenty-one SFPI compiles passed.

### One result owner per 32-row group, 23:14 UTC

Estimate 0.33 agent-hours for an opt-in isolated probe. The
four-chip all-gather replicates every BF16 partial to three
peers. Every rank then computes the same FP32 sum plus residual.
Instead, give each rank one of the four 32-row results. Gather
the other three BF16 inputs to that rank and run exactly the
same sum in the same order there. Broadcast the resulting FP32
tile to all peers. A chip sends 84 columns × (1 + 1 + 2) BF16
tile hops and 84 × 3 FP32 tile hops per 128 rows, equivalent to
840 BF16 tile hops vs 4 × 84 × 3 = 1,008. Link traffic falls
by one sixth. Relative to 456.779 µs T1024 direct this puts
76.130 µs per layer or 3.96 ms per T1024 in reach if all time
scaled with transfer volume. Extra barriers, forwarding and
FP32 availability can cost most of this. Target at least
15 µs per T1024 post and no loss at T128 before considering
wider integration. Compare unweighted and early packet gates
against the best measured two-threshold control.

* `CASCADE_TP_OWNER=1` waits for all workers before each phase,
  2 starts after the first 16 workers. Default 0. The helper
  reuses its three 86,016-byte outgoing slots for partials and
  starts the complete FP32 tiles in slot 3. The second half
  reuses slot 0 only after all partial sends retire. The same
  344,064-byte helper allocation and two worker counters suffice.
  Every rank retains the same result layout for full, partial
  and packed projections. Nonowners skip the redundant sum and
  consume the owner's FP32 tile before depositing new inputs.
  Rank order, row order, residual precision and MACs are unchanged.
* Mock transport executed both C++ sender variants over eight
  groups on every rank and link. All 18,816 payloads and
  26,880 directed hops matched expected source and target
  coordinates, addresses, destinations and semaphore updates.
  Descriptor tests passed 672 rank and worker assignments.
  A graph of the two phases checked 20,160 buffer and signal
  reuse dependencies. Thirty-six SFPI compiles passed.

### Routing fixture correction, 23:23 UTC

* 578de16505f, 23:22:13–23:22:27 UTC, 0.004 h device.
  T128 direct and M exact. The independent FP32 check on
  attention failed at PCC 0.90877. The routing sweep reused
  `order` for the packet layout. After M that was scalar zero,
  replacing the full token permutation. The next residual had
  just 2,688 elements for a 128 × 2,688 projection. This was
  isolated to the routing fixture and occurred before changing
  any attention schedule. Keep all reference checks and add a
  shape assertion before upload. Running the old and corrected
  indexing statements on the real reference reproduced the
  scalar selection in all eight cases and confirmed all rows
  in the fix. The T1024 profile also now avoids the two unwritten
  gather stamps on the pipelined path. Estimated 0.04 h to
  correct and confirm. Add three placements near the early
  result at helper rows 4 and 9 to the unchanged checks.

### Alternate receivers, 23:26 UTC

Estimate 0.17 agent-hours through isolated validation. In the
578de16505f direct T128 pilot, the send loops used 30.63 µs but
waiting for row 0/1 ACKs cost another 7.10 + 2.88 µs. For
T1024, overlap those two waits in the last seven groups. This
bounds the gain at 70 µs per layer before extra drain time.
Aim for 20–50 µs each. Keep the first group unchanged to handle
inter-program reuse. For `CASCADE_TP_ROTATE=1`, alternate between
the even and odd worker of the same pair as the receiving site
of successive 128-row groups. The matching four global counters
already exist at both sites. Sending a group after consuming
the previous one from all peers proves those peers have released
the site from two groups earlier. Thus after group zero all
four rows can be released upon local publication. Keep the
source completion fence, prohibit priming early and test mixed
program lengths against the original transfer.

* The switch only changes even counts of groups, with a final
  odd worker inbox. For any odd count, including T128, keep the
  single inbox and its ACKs. A model of all 343 consecutive
  triples among T128 and T256/512/1024 with either policy passed
  349,536 reuse checks and 17,052 partner notifications. Descriptor
  checks passed for 96,768 worker assignments. All 21 Blackhole
  SFPI builds including alternate receivers passed.

### Paired transfer results

* 27f1c649759, 23:32:14–23:33:33 UTC. Queued 0.429 h, device
  0.022 h. Deferred store and publication took 0.11 active h
  (0.18 estimated), priming 0.043 active h (0.13 estimated),
  including their shared comparison. Mamba, attention, E1
  BF16 and E51 compressed had exact full outputs on every
  chip, including partial experts. Medians of paired savings
  over nine interleaved samples in µs at T1024, projected
  onto 23, 6, 18 and five layers respectively. T128 estimates
  include neutral controls with identical code and up to
  0.048 ms of apparent gain from timing variation.

| Lead, balance, store | M | Attention | E1 | E51 | T1024 ms | T128 ms |
|---|---:|---:|---:|---:|---:|---:|
|0,0,1|9.97|10.06|1.45|3.14|0.332|0.048|
|0,0,2|0.58|−0.87|1.20|5.03|0.055|0.018|
|0,0,3|10.88|10.03|2.28|8.24|0.393|0.021|
|0,0,4|22.76|22.75|0.08|0.32|0.663|−0.015|
|0,0,5|20.61|21.85|1.25|3.82|0.647|0.009|
|8,1,0|26.36|25.90|25.91|27.52|1.366|0.050|
|8,1,3|27.77|28.44|25.95|30.65|1.430|0.074|
|8,3,3|28.84|27.78|25.99|28.30|1.439|0.091|

### Rank-owned results in grouped experts

* 7d495cba25f, 23:37:36–23:38:11 UTC. Queued 0.332 h, device
  0.010 h. Host and analysis 0.10 h, total active 0.11 h vs
  0.33 estimated. All repeated traces, per-rank equality and
  FP32 checks passed. Timings in µs below. The ranked transport
  gain exceeded the link volume estimate, since it also
  removes three of four residual sums from each rank and
  avoids the waits between row pairs. Values describe the
  standalone kernel, with direct used as a transport proxy.

| Length | Program | Default | Two-threshold | Owner 1 | Owner 2 |
|---:|---|---:|---:|---:|---:|
|128|Direct|70.899|71.018|56.847|53.439|
|128|M|87.475|86.681|83.251|79.435|
|128|Attention|87.951|86.310|82.851|79.643|
|1024|Direct|481.752|456.408|381.986|348.410|
|1024|M|516.729|489.525|419.903|386.903|
|1024|Attention|518.270|489.792|419.725|387.416|

* 23:39 UTC. Extend owner mode to grouped experts. Estimate
  0.14 agent-hours to implement and validate against real E1
  and E51. Extrapolating direct and post timings predicts
  0.64 ms gain T128, 6.84 ms T1024 over the control. Reuse
  the existing four pages of CB6, four peer inputs, four
  residuals and four FP32 outputs. Place broadcasts in the
  last receive slot, so even a subsequent legacy exchange
  cannot overwrite them before hearing from the peer. Preserve
  expert timer arguments and the original writer stage stamps.
  The two owner modes passed 1,344 descriptor checks on split
  and ordinary writers. Sender mocks passed again after moving
  the receive slot. Eighteen SFPI builds included both grouped
  expert lengths with the existing stage timers.

### Owner integration, 23:42 UTC

Estimate 0.18 agent-hours through a joined check. Projected gain
0.64 ms T128 and 6.84 ms T1024. Run `tt.test_prompt_owner`
with the regular 256,000,000-byte trace region. Capture both
transports in one allocation after warming all schedules. Switch
only the prefill traces. Check all sampled IDs, prompt and
three follow-up logits, state after selected lengths, prefix
restoration, and packed clients including guard rows. Compare
each packed call against independent unmodified serial traces
on noncontiguous slots, with four forced continuations.

### Pace the owner transfers, 23:45 UTC

Estimate 0.15 agent-hours. At 7d495cba25f the two-threshold
owner path saved 33.6 µs per T1024 direct kernel over waiting
for every worker. A residual quarter of that benefit is
8.4 µs per layer or 0.44 ms per T1024. Reuse the weighted
packet block permit at both owner gates. For T128, local
BF16 deposition of three partials takes at least 5.97 µs per
sender. Try publishing each as produced to overlap two thirds
of it, and separately packing all four at once. Aim for
0.05–0.12 ms per T128. Test both alternative placements and
the unmodified owner settings. These are experimental switches.
All eight nonzero block sizes passed the C++ threshold checks
(7,240,000 randomized updates and 958 missing-source checks)
and sender mocks (75,264 payloads, 107,520 directed hops).
Fifteen SFPI compiles included grouped and standalone writers.

### Helper placement and credit waits

* 292d50393cf, 23:46:58–23:47:44 UTC. 0.384 h queue,
  0.013 h device. 0.094 h active including the pilot,
  fix and repeat, versus 0.21 h and 0.04 h estimated. Corrected
  indexing and all exact tests passed. For the direct T1024
  default layout the sender used 57.74 µs per group averaged
  over all groups and helper endpoints. Gate waits were 16.79,
  0.03, 4.88 and 5.72 µs, issue 29.62 µs, flush and release
  0.72 µs. The invasive per-send timers observed 1.88 and
  1.87 µs waiting in the two directions but also raised issue
  to 33.81 µs. The measurements support targeting receive
  acknowledgements before local credit checks.
* With all-gather, y4 and y9 direct/M/attention T128 measured
  69.084/88.231/86.630 µs vs 72.262/91.242/88.438 control,
  T1024 479.045/514.085/513.750 vs 484.761/516.911/517.486.
  This projects to 0.153 and 0.219 ms. The T1024 direct
  controls varied by 6.2 µs themselves. Staggering source
  ranks cost 0.171 ms in T1024, a coprime packet stride cost
  0.036 ms and combining both saved 0.021 ms. Keep the original
  destination order. Compare placement separately on the
  stronger owner path.

### Combined admission and alternate receivers

* c13d082c840, 23:53:12–23:54:26 UTC. 0.326 h queue,
  0.021 h device shared by both trials. Including the shared
  comparison, about 0.084 active h for multiple thresholds
  and 0.067 active h for alternating receivers (estimated
  0.15 and 0.17 h). All exact checks passed. With T1024 the
  two-threshold 8,1,3 control recovered 1.335 ms. Incremental
  releases in groups of 3/4/6/7/8 packets recovered
  1.460/1.464/1.443/1.481/1.448 ms. Combining priming with
  early publication and two thresholds recovered 1.427 ms.
  Changing the receiver every group recovered 1.322 ms,
  or 1.428 with six-packet releases. The extra ACK overlap
  did not improve the whole exchange. Retain these only for
  comparison with the result-owner schedule.

### Grouped expert transfer results

* 8b5a3e3bc42, 23:55:49–23:57:08 UTC, 0.247 h queue and
  0.022 h device. 0.065 active h vs 0.14 estimated. The
  joined projection and expert transfer alternatives passed
  full and partial checks with all ranks and repeated traces.
  The helper and sampler bases were unchanged at 1,204,224
  and 1,187,584. Owner 2 won at every length in every sampled
  layer. Savings in µs from paired samples. Scale M and GQA
  by 23 and six, E1 BF16 by 18, E51 compressed by five.
  The projected savings at T128/1024 were 0.64 and 6.84 ms.

| Length | M | GQA | E1 | E51 | Owner 2 total ms | Owner 1 total ms | Early gather total ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
|128|8.35|8.00|12.49|13.80|0.534|0.341|0.020|
|256|29.58|29.29|28.55|30.85|1.524|1.183|0.167|
|512|62.87|62.62|60.70|65.93|3.244|2.399|0.462|
|1024|129.61|129.88|133.14|141.80|6.866|5.048|1.540|

### Joined result-owner check and default

* 296a33e7a88, Dec 26 23:57:09–Dec 27 00:02:23 UTC.
  0.226 h queued, 0.087 h on board, about 0.044 h host
  including the settings check. Estimated 0.18 active h.
  Allocation tracking allowed the 34 control and candidate
  traces together in the 256,000,000 B region.
* All 7,340,032 logits across ordinary lengths
  65/127/128/161/255/256/289/511/512/641/1023/1024/1152/2048
  plus three forced steps per prompt exactly matched all-gather.
  So did all 19,660,800 logits across packed P128 widths
  2/3/4/6/7/8 and four forced steps per user. Full rank
  cache checks on seven cases matched 7,840,415,744 bytes.
  Sampled IDs and prefix restores agreed. Every ordinary
  shape was faster. Medians over five alternating pairs
  include device sampling and host overhead within prefill.

| Tokens | Gather ms | Owner 2 ms | Median paired saving ms |
|---:|---:|---:|---:|
|128|39.176|38.612|0.619|
|256|52.181|50.628|1.568|
|512|73.155|69.935|3.205|
|1024|116.537|109.864|6.674|
|2048|235.205|221.922|13.287|

* Use mode 2 by default on supported FP32 worker-pair schedules.
  Set CASCADE_TP_OWNER=0 to restore all-gather or 1 to wait for
  all local deposits before sending. BF16 result buffers, fused
  scanner experiments, other layouts and explicit all-gather
  probes keep their own schedules. Checked fallback and override
  selection across 864 host configurations.

### Additional owner permit and placement sweep

* 804af7c03c0, Dec 27 00:02:23–00:03:59 UTC. About 0.266 h
  queued, 0.027 h device, 0.05 h active host vs 0.15 active h
  estimated overall. The isolated cases passed exact checks.
  Predicted incremental gains 0.05–0.12 ms at T128 and 0.44 ms
  at T1024. Early rows plus three-packet rolling gates
  were the best variant at both lengths, adding only 0.057
  and 0.051 ms on top of 0.626 and 6.981 ms. Publishing
  early without new gates lost 0.010/0.157 ms, grouping
  four post rows lost 0.050/0.042 ms, and moving the two
  helpers with early release to y4 and y9 gained 0.022
  and lost 0.115 ms. The best incremental gains are smaller
  than the trial-to-trial changes in the owner control. Keep
  the two release thresholds already validated end to end.

### Isolating the LM head from the sampler

* 09a20a5d9bd, Dec 27 03:15:36–03:20:19 UTC. Estimated
  0.32 h, actual 0.079 h, CPU only. Use
  `python -m models.autoports.nemotron_cascade.serving.sampling_fidelity "$WEIGHTS" /tmp/cascade-reference --suites short agent long max --agent-hidden /tmp/cascade-reference/hiddenA.pt`.
  The 128 short rows and 479 scored agent rows use the original
  full-precision final hidden states. For agent these are from
  the stock Hugging Face residuals. Each projection uses identical
  hidden inputs, FP32 accumulation and the exact BFP8_B weight
  proxy. Device-specific matmul and RMS rounding is outside this
  CPU estimate. The full-precision reference projection matches
  all stored top choices before perturbation.
* KL below measures full distributions before truncation, in nats.
  TV is mean total variation of the T1 p=.95 nucleus against
  full precision, including stable token ID ties at the boundary.
  Redraw is the probability of a different ID with a shared uniform
  variate and an ID-ordered cumulative distribution. Changes to the
  cumulative intervals can exceed the probability mass displaced.

| Weights and logit storage | KL | TV | Redraw | Top errors | Top ties |
|---|---:|---:|---:|---:|---:|
| Original, FP32 logits and BF16 normalized inputs | .00000186 | .000308 | .00836 | 0 | 0 |
| Mixed, FP32 logits | .00002640 | .000992 | .01150 | 1 | 0 |
| Original, BF16 logits | .00009289 | .002738 | .01724 | 4 | 5 |
| Mixed, BF16 logits | .00011304 | .002902 | .01813 | 4 | 5 |
| Mixed, BF16 after subtracting 20 | .00003251 | .001246 | .01207 | 3 | 2 |
| Mixed, BF16 after subtracting 24 | .00003572 | .001210 | .01242 | 1 | 0 |

* The Q40 sampler versus exact softmax on the same uncentered
  mixed BF16 logits contributes .0000053 TV. Mean change in
  probability mass for the first 2048 IDs was −0.0000007,
  and EOS change below 0.0000001 in magnitude (signed
  mean). No singleton flips. Full integer weights matched the
  actual sampling header at eight peaks for all BF16 inputs
  between −128 and the peak. Across 128 streams of 65536 draws,
  mean .500035, fraction below .95 .949961, chi-square 249.02
  on 255 degrees of freedom and lag-one correlation −.000376.
  No evidence here of systematic RNG bias or a predicted change
  to any evaluation score.
* On the 32768 and 1048576 fixtures only the FP32 logits
  were needed to isolate packing. With no center, TV .00091
  and .00744. Subtracting 20 gave .00023 and .00129, with
  greedy errors falling from 4 and 8 to 2 and 0.
  A center of 24 gave .00013 and .00225, errors 1 and 0.
  Prefer 20 for the first isolated test. The full BF16 weight
  alternative adds 77,414,400 B per chip or 151.2 µs at peak
  without removing the dominant packing error.
* Dec 27 03:24–03:27 UTC, 0.05 h, host-only maximum-length
  replay audit. At a92c409a7b6, the frozen adapter with
  intercepted transfers and traces matched every token ID,
  metadata row, position, table and logit index, with
  1023 × T1024 + T512 + T128 plus 384 teacher decodes.
  A second pass restored 1048064 then ran T128 and all
  decodes. Both device captures matched exactly. The centered
  logit cosine of the scored rows vs FP32 was .9895 at offset
  0 and below .689 at offsets ±1, ±32, ±128. Sampling did
  not run. BF16 packing alone accounted for .000246 mean KL
  on the gold logits, far below .04410 measured.
* ca4e0c5056d adds opt-in `CASCADE_LOGIT_CENTER=20` or `24`.
  Default 0 keeps the original pack. The SFPU subtracts before
  packing, and host consumers restore the offset in FP32.
  For the shifted selector, every possible Q16 threshold in
  [0,24) passed the singleton bound check. With centering,
  teacher captures store de-centered FP32 at 512 KiB per row.
  The reader checks exactly one of the legacy BF16 or FP32
  files and the exact byte count. Both formats and every finite
  BF16 key passed host round-trip checks. Isolated trials
  estimated 0.45 h, joined verification 0.12 h. Expect 2–15 µs
  additional time per step, with no larger device payload.

### Opt-in full-precision TP partials

Dec 27, 03:59–04:10 UTC. Estimated 0.75–1.00 h, spent 0.18 h
on design, implementation, offline checks and the test fixture.
Integrated device accuracy and timing remain separate measurements.
At a36e63d7167, `CASCADE_TP_FP32=1` keeps rank-local projection
outputs in FP32 through the fused residual add. The default remains
BF16 partials. Normal FP32 residuals, paired prompt workers and
rank-owned grouped reduction are required. Alternate all-gather
experiments and unfused prompt expert reduction are incompatible.

At 32k, layer 0 Mamba and layer 1 expert branch relative errors
were .002315 and .002280. A simple independent-rounding model
with partial norm energy equal to branch norm energy removes
.00166 in quadrature, predicting .00161 and .00156 locally.
At the median branch errors .006509 and .014573 the same model
predicts .00629 and .01448. This estimate ignores covariance,
routing sensitivity and accumulated error. It gives no guarantee
of improvement at one million tokens.

At B1 each link carries a local payload of 5,376 B instead of
2,688 B once in each direction. Allowing three remote readbacks
gives about 0.19 µs extra per layer at 43.2 GB/s. The extra
packet and synchronization may cost 0.8–2 µs per layer or
0.04–0.10 ms per decode step. Grouped T128 changes 147 to 210
4 KiB local packet issues per link, an extra 258,048 B, or
5.97 µs per layer at that rate. Added byte-hops per link total
344,064 B. Estimated additional latency is 0.8–1.3 ms at T128
and 6–9 ms at T1024.

* Worker L1 offsets 65536–98303 and 98304–131071 are reserved
  for projected tiles and incoming reduction tiles. CB62 carries
  one projected tile in decode/T32. Grouped prompts widen CB6.
  CB34 always unpacks directly into FP32 destinations.
* Decode including T32 gives each incoming rank its own x=10
  receiver and uses alternating 172,032-byte sites. Grouped
  senders allocate helper-only CB63, 168 tiles, announcing its
  address on the link semaphore before worker publication.
  The owning rank receives one full tile per peer per worker,
  then broadcasts its FP32 answer. The fixed sum order stays
  rank 0, 1, 2, 3, then skip.
* Offline SFPI compiled 63 objects including paired senders,
  embedded and FP32 residuals, low-part router, grouped and
  one-tile probes. Mock descriptor checks covered 1,344 prompt
  workers plus both sites for widths 1, 2, 4, 6, 8, 16 and 32.
  The C++ grouped sender with a host fabric stub matched 13,440
  payloads and 18,816 directed hops. These checks do not verify
  hardware ordering or model quality.
* `python -m models.autoports.nemotron_cascade.tt.test_tp_partials`
  selects FP32 partials in its own pool and checks fixed-point
  synthetic projections against exact binary32 sums. Both
  residual input formats, alternating signs, every rank and
  every active output are checked before and after traces.
  Each reported interval covers two projections.

### Distinguishing HiFi4 products from TP rounding

The exact-real projection assertion at daed7b7dc59 **failed**.
The first 1-row launch compared 4 × 2688 values and found 3828
differences. Its largest error was 4/1024 at column 18 and its
largest relative error was 2/393 at column 2413. That test remains
unchanged. The mismatch is reproducible before TP or residual
addition.

* In 84597e6084e, `tt.test_tp_terms` independently projected each
  rank, each of its eight nonzero products and the six suffixes
  following removal of its first terms. The skip alone, branch
  without skip, all ranks' replicas and final skip addition
  agreed bit for bit with the corresponding components. The
  original exact-real check again failed with 957 differences
  on one rank. Each isolated term matched mathematical FP32.
  Every suffix matched too. K0 and K1 were the only two active
  terms in a common K16 face.
* The in-tree TT-LLK heavyweight operations README describes
  SrcA weight with four high fraction bits, SrcB input with
  six high fraction bits and 16-wide MVMUL. I modeled an
  extra alignment step within the high × high phase. Gate
  probes on layers 1, 22 and 38 at e54310a25c6 distinguish
  groups of eight terms within a 16-wide face. On those
  three layers, alignment over eight terms gives error
  correlation above .999, compared with .668, .659 and
  .676 when spanning sixteen terms. The eight-tap synthetic
  probe alone cannot distinguish the two group sizes.
  With e the maximum sum of the operands' base-two exponents
  in each group of eight, round each high product nearest
  with ties away from zero at quantum 2^(e−10). The other
  terms here are exact. Inputs have at most seven significant
  bits and the low weights' product is an exact multiple of
  1/1024. The smaller phase quantum fits it. Dense arbitrary
  BF16 and later accumulation steps are outside this model.
* This hypothesis matched the initial count, maxima and their
  locations before examining the 84597e6084e capture. It then
  matched all **677,376** values across the 63 separate hardware
  probes, including the +2/1024 contributions from ranks 0
  and 2 at column 18. Replay on CPU with
  `python tt/tp_alignment.py /tmp/nemotron-cascade-qb2/20261227-044101-84597e6084e/tp_terms.pt`.
  The model is specific to this stimulus and device.
* At d9e7debd631, `tt.test_tp_alignment` replayed the same
  seeded products through the original precision probe's
  widths, signs, residual precisions and before/after trace
  checks. The aligned-product prediction matched 85,542,912
  of 85,542,912 output values. There were 33,697,648
  differences from the mathematical product and sum, with
  maximum absolute error .0078125. This check uses zero
  tolerance. No production kernel or default changed in
  response to the failed idealized projection test.
* Per-projection median microseconds from two-site trace
  intervals were 37.326, 38.058, 39.271, 41.784, 43.493 and
  51.526 for B1/2/4/6/8/16, then 67.306, 96.249, 163.520,
  277.483 and 499.743 for T32/128/256/512/1024. The first
  interval in each pair uses FP32 skip input and the second
  BF16. The `--bf16-control` argument selects the original
  BF16 partial transport and predicts hardware half-away
  packing of each aligned rank projection.
* Dec 27 04:32–04:46 UTC, 0.23 h elapsed including queue
  waits. Estimated 0.30 h for localization and replay,
  including a paired BF16 control. Board probes submitted
  by the run lead took 6.0 s, 9.0 s and 28.0 s respectively.


### Staging the next group's FP32 projections

Dec 27 04:47–04:52 UTC, estimated 0.22 h including validation,
0.08 h spent on implementation and host tests. With 42 columns
per sender, three 4096-byte unicast tiles per worker cost at
least 11.95 µs per group at 43.2 GB/s. The T1024 overlap
bounds savings from that transfer at 83.63 µs per layer.
Expect 20–45 µs, or about 1.0–2.3 ms over the 52 layers.
Keep the option off until validated.

* With `CASCADE_TP_FP32_PRIME=1`, each worker may stage its
  next three unicast tiles after sender retirement of input
  slots 0–2. Slot 3 independently carries outgoing answers.
  A worker withholds permission to send until all three
  remote answers arrived, their stores retired and the local
  sender released slot 3. This keeps the original network
  and receiver reuse order. The first group is unchanged.
* Only applies to FP32 partials with multi-group experts or
  pipelined posts. The latter already compute the next
  projection before summing the current group. A nonpipelined
  post cannot gather its next activation until the writer
  finishes the current group.
* Twelve offline Blackhole SFPI compiles passed at T256,
  T512 and T1024, covering expert writers and narrow and both
  wide post exchanges. Mock checks covered 21,504 descriptor
  placements and 9,408 worker groups using the C++ writer
  with a simulated local sender. Run
  `CASCADE_TP_FP32=1 python -m models.autoports.nemotron_cascade.tt.test_prompt_links --settings prime --lengths 256 512 1024`
  for full, partial and repeated trace comparisons.

### Full-precision transport timing

The BF16 control at 281f2cbc966 matched the aligned projection
and half-away pack exactly on all 85,542,912 values. Its
mathematical-product difference count was 84,771,088 with
maximum absolute error .350586, versus .0078125 for FP32.
Separate hardware runs on identical seeded data give the
per-projection medians below, dividing each paired trace
interval by two. The projection-only estimate in the last
column assumes the same transfer delta in all 52 layers.

| Active rows | BF16 µs | FP32 µs | Added ms per 52 |
|---|---:|---:|---:|
| 1 | 36.504 | 37.326 | 0.043 |
| 2 | 37.376 | 38.058 | 0.035 |
| 4 | 37.447 | 39.271 | 0.095 |
| 6 | 43.890 | 41.784 | −0.109 |
| 8 | 38.892 | 43.493 | 0.239 |
| 16 | 43.020 | 51.526 | 0.442 |
| 32 | 51.710 | 67.306 | 0.811 |
| 128 | 78.005 | 96.249 | 0.949 |
| 256 | 131.970 | 163.520 | 1.641 |
| 512 | 216.891 | 277.483 | 3.151 |
| 1024 | 389.028 | 499.743 | 5.757 |

B6 control samples ranged 39.49–50.36 µs. The negative
difference is within the trial variation. The projected B1
and T128 cost fit the prior estimates of .04–.10 and .8–1.3
ms. T1024 is just below the projected 6–9 ms.

At 898e64a031f, priming succeeded on all partial and full
expert cases, all ranks and repeated alternating traces.
Paired saving medians over seven repetitions, in µs, with a
positive number denoting a gain.

| Length | M0 compensated | A5 | E1 compensated | E22 |
|---|---:|---:|---:|---:|
| 256 | −1.515 | 0.581 | −2.587 | 1.186 |
| 512 | −0.497 | 0.415 | 15.115 | −7.334 |
| 1024 | 11.769 | −0.034 | −11.728 | 1.443 |

No program approached the 20–45 µs target at T1024, and
most differences are small compared with timing variation.
Leave `CASCADE_TP_FP32_PRIME` disabled. The prior split
receiver, readback and dual-sender data put another B1
helper schedule below 0.4 µs per layer, or .021 ms per step.

Control 05:03:00 UTC, 27.01 s on device, priming comparison
05:10:04 UTC, 47.01 s on device. From 04:47 to 05:11 elapsed
0.40 h, about 0.12 h active including device trials versus
0.22 h estimated. Device jobs scheduled by the run lead.


### Split-operand post projection gather

Dec 27 05:13–05:15 UTC, estimated 0.12 h with validation,
0.04 h through host tests. High and low activation planes cost
32 × 16 KiB per post worker and group. One NoC needs at least
12.14 µs at 43.2 GB/s per worker. The 256 HiFi4 matmuls need
another 12.14 µs at 1350 MHz and can overlap between halves.
FP32 TP plus projection already took about 500 µs with ordinary
inputs at T1024. The prior wide M2 post at 86d2dd075e7 took
892.715 µs with the full-grid broadcast and 998.925 µs with
striped multicast. Expect to recover 100–190 µs per T1024
and 10 µs per T128 with a local relay or earlier availability.

* CASCADE_WIDE_RETURN=3 uses nine directed rings of ten
  workers per row. Each source first delivers two 8 KiB
  packets to every active row of its column. A worker waits
  for the upstream neighbor to retire its writes before
  forwarding the next column. The final row includes six
  extra forwarding workers. Source and destination memory
  and the K and high/low order stay unchanged.
* Mode 4 uses two K16 rounds, each covered by a CB2
  reservation on all 84 receivers before the first remote
  write. This allows reception of the next half during
  projection of the previous half. Mode 5 applies that split
  to the mode 1 full-grid multicast for comparison.
* No extra CB, static memory or semaphore. Mode 0–2
  schedules and defaults stay unchanged. Twelve offline
  SFPI builds passed across T128 and T1024. A host harness
  running the new C++ gather for both NoCs checked 35,840
  distinct 8 KiB deliveries, each relay dependency and
  32,256 live destination blocks before publication.


### Wide return comparison and asynchronous reads

1c1c7332195, 20261227-053152. Measured 23.007 s on device,
0.06 h active and roughly 0.27 h queued. Use
`CASCADE_TP_FP32=1 CASCADE_WIDE_MAMBA=0 CASCADE_WIDE_ATTENTION=2 CASCADE_WIDE_RETURN=1`
with `tt.test_prompt_links --settings return3 return4 return5 --layers 0 5 --lengths 128 1024 512 256 --reps 7`.
The fixture tests the projection and skip with a FP32 residual,
including on layer 0. The actual first layer loads embeddings.
Each trial checks every output on all four ranks against mode 1,
including every set of five replays in cyclically rotated order.

| Layer | Rows | Mode 1 µs | Mode 3 µs | Mode 4 µs | Mode 5 µs |
|---|---:|---:|---:|---:|---:|
| 0 | 128 | 188.386 | 128.674 | 127.812 | 227.184 |
| 0 | 256 | 308.280 | 189.600 | 187.961 | 375.647 |
| 0 | 512 | 532.214 | 307.856 | 307.168 | 632.656 |
| 0 | 1024 | 903.303 | 534.044 | 536.290 | 1129.633 |
| 5 | 128 | 185.364 | 123.872 | 123.514 | 224.038 |
| 5 | 256 | 311.479 | 190.460 | 189.255 | 366.724 |
| 5 | 512 | 512.430 | 307.890 | 307.826 | 641.823 |
| 5 | 1024 | 904.241 | 537.162 | 534.933 | 1123.824 |

All comparisons passed. Recommend mode 3. It has one fewer set
of global barriers than mode 4 and those modes differ by at
most 2.25 µs on any median. Some individual trials showed host
noise, e.g. 607.061 µs at mode 3 T128 layer 0. Extrapolating
the medians for 23 Mamba and six attention layers with split
activations saves 1.742/3.456/6.387/10.695 ms at
128/256/512/1024 rows over the wide mode 1 control.

Dec 27 05:33–05:35 UTC. Estimated 0.10 h for a second trial,
0.03 h active through host checks. Projection weight reads
cost at least 5,505,024 B / 512 GB/s = 10.75 µs.
Residual reads require 1,376,256 B per 128 rows or 2.69 µs.
Covering all of them with the local relay could save 32.26 µs
of peak-bandwidth service per T1024. Expect 10–22 µs measured
on this program, or .29–.64 ms for a prompt with 29 such posts.
CASCADE_WIDE_PREFETCH bit 1 gives the otherwise idle writer
the initial weight transfer. Bit 2 overlaps FP32 residual reads
with relay writes before publishing CB35. The embedding path
keeps its existing read barriers. Only pipelined wide posts with
modes 3 and 4 use the probe. Sixteen offline SFPI builds passed.


### FP32 decode packets

Dec 27 05:35–05:39 UTC, 0.18 h estimated with validation.
The cddc2024ed9 development profile reports B1/B16 TP waits
of 225.59/935.90 µs per step at context 4096. The smaller
rows fit a single receiver. Two links × 42 × 128 B gives only
10,752 B per single-user TP contribution. Eliminating the six
helper notifications per layer may save 10–35 µs per step after
the extra reads at the shared receiver. At B16 we transmit
21 chunks in each direction on each link, requiring 17 header
reuse fences in the current sender. Avoiding those fences and
the preparation of 34 headers in the transport loop could save
~1.2–3.8 µs per layer or 60–200 µs per step. At B6, four reuse
fences suggest about 20–50 µs per step over 52 layers.

* Optional CASCADE_TP_FP32_PACKETS=0..5 only affects FP32
  decode. Bit 1 packs four rank slots onto one helper per
  link at B1 and B2, using separate addresses and counters
  on the two alternating sites.
* At B4/B6/B8/B16 values 2 and 4 both precompute distinct
  packet headers for each send. Both reuse the unused end of
  an outgoing link's 172,032-byte slab. Incoming data remains
  on separate helpers. Value 2 issues payload and header
  commands explicitly, 4 uses the combined API. Add one to
  also change B1 and B2.
* Host checks exercised 56,448 worker placements and all
  sender and receiver coordinates with alternating sites and
  writer layouts. Twelve Blackhole SFPI builds passed.
  Run `tt.test_tp_alignment --packets` for aligned synthetic
  comparisons on both sites plus the timing sweep, with
  opposite signed inputs immediately before each timed run
  and a second control trace for each width.

### Transport results on Dec 27

* a47b1cb6139 at 05:44:09 UTC, 25.006 s on device, about
  0.04 h active including the earlier implementation, 0.15 h
  queued. Run `tt.test_prompt_links --settings prefetch1 prefetch2 prefetch3 --layers 0 5 --lengths 1024 512 256 --reps 11`
  with TP_FP32=1, WIDE_MAMBA=0, WIDE_ATTENTION=2 and
  WIDE_RETURN=3 under the CASCADE_ prefix. The paired median
  savings for prefetch1 on M0/A5 were 10.923/11.889 µs at
  256 rows, 10.634/13.901 at 512 and 11.835/13.159 at 1024.
  T1024 raw medians went from 536.673/536.344 µs to
  525.417/523.864. All ranks agreed. Use bit 1 only.
  At 1024 that projects to about 0.35 ms per chunk or 11 ms
  for 32K, assuming all 29 posts are wide. The T128 path
  does no pipelined reads. Bit 2 saved −2.018 to +0.894 µs.
* 87488522d3f at 06:01:10 UTC, 47.014 s on device, about
  0.085 h active and 0.36 h queued. The packet sweep passed
  exact checks on alternating sites. Mean control timings
  were 42.301 and 42.283 µs at B1 and 43.157/43.129 at B2.
  The single receiver averaged 41.830/42.407 µs for B1/B2.
  Paired savings of 0.461/0.679 µs project to 24/35 µs per
  step. At B4/6/8/16 the prepared headers with separate sends
  saved 0.082/−0.031/0.101/−0.137 µs and combined calls
  0.004/−0.017/0.115/−0.068 µs. Prefer bit 1 only.

### Capacity and interleaving review

Dec 27 05:59–06:04 UTC, about 0.08 h of a 0.10 h estimate.
On 5d6dc37f56d at 05:35:56 UTC the board reported
23,481,320,960 B allocated and 10,505,375,744 B contiguous
free per chip. This includes 8,225 pages plus eight guard
pages at 589,824 B per page for six split keys. State
storage for 146 slots takes 1,822,453,760 B including 128
snapshots. Adding 1,358,954,496 B of FP32 folded embeddings,
64,000,000 B for a larger trace region and 102,627,328 B for
extra projection storage would still leave 8,979,793,920 B
before sampling buffers, tables and further experiments.
Doubling the KV space by 8,192 pages would leave 4.15 GB.

To bound live demand, charge each completed request its final
rounded-up token count throughout its HTTP interval including
probes. d6654d01b53 at 06:07:09 Dec 26 reached 7,066 pages
on 2,581 Pro requests and 2,861 on 252 Terminal requests with
six disconnects omitted. Sampled usage reached 85% and 36%.
The db4ecd5fea7 τ³ rerun reached 828 pages in 1,652 requests.
a92c409a7b6 used at most 1,077 pages in 11 GPQA-10 requests,
587 in 120 SWE2 requests and 3,840 in 199 GPQA-198 requests.
The mixed load also fits, even charging the 17th arrival
before admission. Four early Pro misses at 111,872, 104,576,
77,440 and 54,016 tokens followed 182, 179, 158 and 146
intervening starts with the old 128-entry LRU. Bounding the
intervening live pages plus uncached work between those calls
gave 4,934/2,974/4,972/3,112 pages. Retain the pool and prefer
conversation tips for snapshot retention.

With cddc2024ed9 at 25.14 ms per B16 step and a projected
6.187 s per 32K prefill with return3, 31 gaps of two, three
or four steps project to 7.746, 8.525 or 9.304 s after
admission. Estimated incumbent decode rates are 8.0, 10.9 or
13.3 tokens/s. Retain 3:1 with adaptive bursts. On GPQA-198
423,513 of 483,981 steps used seven active users, including
423,129 steady steps at a mean 13.363 ms and context 21,432.
These steady steps showed no exposed positive inter-submit
gaps. The eighth slot does no expert or attention work, and
both widths take three recurrence rounds per mixer.

### Host contribution to single-user 128/128

Dec 27 06:04–06:13 UTC. Estimate 0.12 h for accounting and
0.10 h for host table trials and fixes, about 0.15 h combined
so far. Run `serving.audit` on 20261227-004029-a92c409a7b6.
Mean warm first token 42.482 ms splits into 4.291 ms before
the adapter, 36.311 ms inside the recorded interval and 1.880
ms after. Independent engine counters split this into 2.580 ms
HTTP/client, 0.035 queue, 2.013 prefill outside the adapter,
1.554 other engine and 36.300 adapter. Five distinct 128-token
prompts followed a separate warmup and preceded larger prompts
and mixed traffic. All were misses. Host time outside this
adapter was 3.37 ms on 65950df9335 and 10.76 ms on db4ecd5fea7
under CPU pressure. A local synthetic uvloop HTTP envelope with
50 ms wait and 16 measured requests took 2.003 ms outside the
wait with a fresh requests client. The client is unchanged.

The 00:59:02 UTC a92c409a7b6 raw prompt measurement including
full logits took 42.625 ms with 37.299 ms on the timeline,
including 31.620 ms of expert work. Measuring the five actual
point seeds gave 34.971 ms including 29.301 ms on experts.
The cddc2024ed9 raw time was 56.031 ms with 50.291 ms on the
timeline and 40.168 ms on experts. Scaling those expert times
by 29.301/31.620, subtracting the 1.742 ms wide return estimate
and adding 1.34 ms inside plus 6.17 ms outside the adapter gives
a rough served prediction of 53.1 ms before further changes.
An empty marker median of 0.897 µs × 111 programs gives about
0.10 ms of marker cost. The whole prompt runs as a trace. The
difference between raw and timeline includes device readback,
so cannot be assigned to serial host dispatch.

`OMP_NUM_THREADS=4 python -m models.autoports.nemotron_cascade.serving.check_prefix --benchmark`
compares fresh 16 × 8,192 int32 buffers after 50 ms idle.
With deterministic mode off, torch.empty allocates the same
uninitialized CPU storage as the first step of torch.zeros.
A single-thread NumPy fill on that storage avoids OpenMP
wakeups. Precommit measurements under CPU load, 24 alternating
trials per mode, gave mean/median/max 3.073/1.112/8.362 ms
with torch.zeros and 0.193/0.196/0.386 ms with the new fill.
This estimates changed-table costs only. On a quiet host
expect under 0.2 ms gain. Both eager and inference mode tests
passed for strided int32 and int64 inputs, including empty
views, B1, B16, maximum width and independent ownership.
The shape guards, table clone and ttnn upload are unchanged.
Device hot-path ID, metadata and packed prompt buffers have at
most 8,192 entries. Larger allocations occur at startup and
on host-logit fallbacks.

### Serving worker thread probe

Dec 27 06:13–06:16 UTC. Estimated 0.08 h for a worker-local
trial, 0.05 h through host tests. With OMP_NUM_THREADS=4
explicitly set at launch, the pinned plugin leaves the worker
thread count unchanged after warmup. Even B1 uses advanced
indexing across 8,192 columns on every step. Initial CPU-only
table gathers gave B1 means of 0.96–5.56 ms with four threads
and 0.20–0.23 ms with one under load. Expect to hide most
of that in normal async decode. A newly admitted request can
expose the full cost. A quiet host may see no gain.

`CASCADE_WORKER_THREADS=1` on the prefix-enabled serving
adapter sets one intra-op thread after the final sampled
decode capture and restores the prior count on release.
It leaves the clients, API process, weight builds and all
warmups at their launch settings. No tensor, transfer, device
RNG, sampler or block indexing changes. No persistent buffers
are added. With 16 CPUs visible, the pinned seeded CPU sampler
still has at most four simultaneous groups. At lower CPU
affinity it may have more simultaneous groups than the four
thread control. Every row uses an independent generator.

`serving.check_threads` checks CPU plugin results on identical
synthetic BF16 vocabulary shards (B1, B8), concatenation,
FP32 offset, logprobs, greedy, seeded and unseeded p=.95
sampling and final generator states. All were bit exact.
`serving.check_reload` verified the thread count through both
warmup phases, a repeated last phase, teardown and CPU RNG
state. The live block gather also matched every expected
entry and zeroed suffix. Eight samples per pass, alternating
four/one/one/four threads after two warmups per pass with
5 ms idle at B1 and 15 ms at B8/B16, on a busy CPU host.

| Active rows | 4 threads, first and last mean ms | 1 thread, middle means ms |
|---:|---:|---:|
| 1 | 2.614, 1.599 | 0.269, 0.273 |
| 8 | 0.783, 6.661 | 0.631, 0.463 |
| 16 | 2.565, 18.146 | 0.520, 0.638 |

These are CPU fixture timings. The served comparison is still
required before selecting a default.

### Qualification and shared admission

Dec 27 08:42–08:49 UTC, 0.12 h active for a 0.15 h
estimate, excluding the hardware run. The scheduler and
HTTP checks above still cover the full grid. Distinct
1,048,448-token prompts reserve their complete KV input,
so 16 clients proceed one after another. There are 18
near-limit prompts in the sweep, including the single
1,048,575-token request and a second 1,048,448-token one.
The two cases above total context length are retained with
their explicit capacity errors.

At 900–1,120 seconds per 1M prefill, the last client in
the wave of 16 waits roughly 14,400–17,920 seconds before
its response. The read inactivity limit is 43,200 seconds
for these requests. Non-1M requests use a 3,600-second read
limit. The earlier d8af9ab2355 grid without the longest
prompts ran in 559.16 seconds. Allowing 0.9–1.2 ks for
that grid and 0.4 ks for startup and remaining decode on
the revised build projects about 4.9–6.1 h within the
30,000-second qualification watchdog. One 1M prompt takes
1,024 chunks. The step timestamp, adapter call, elapsed
nanosecond and token counters are 64-bit. The 32-bit step
index and summed active context fit (at most 16 × 1,048,576
cached positions per step). Event observation uses the
existing two-deep bound. Streaming status and metrics are
read only at phase boundaries for each sweep point.

* af84766f04b. The pinned vLLM logger suppresses INFO after
  two consecutive intervals with no prompt or output tokens.
  Long prefills return their first observable token at the
  final chunk. The launcher also observes the count in
  `prefill_timing.bin`, advanced after submission and draining
  the previous marker. It keeps the same hard timeout, idle
  threshold and recovery behavior. `serving.check_watchdog`
  verified 1,024 silent chunks, truncation, no file, repeated
  count, lower count and ordinary output-only jobs.
* 20d36e445d0. `serving.check_reload` verifies both head and
  headless trace selection for independent full pages and
  for the counted partial-page fallback at relay modes 23 and
  31. No partial variant is captured when counted pages are off.
* 869d0dd5bfc. `tt.test_shared_prefill --explore` checks the
  actual adapter over 128-token packed and independent prompts,
  then shared-prefix admission for two users. One branch uses
  the earlier first KV page emitted by a single-page request
  and the later recurrent state from a longer prompt. It
  compares all logits, including two follow-up decode steps,
  against cold requests on private pages. It also compares
  suffixes of 1, 2, 31 and 32 tokens through both the T32 and
  T128 traces. No extra device dispatch in the serving path.

### Inactive IDs during capture

Dec 27 08:50–08:55 UTC. About 0.09 h active, 0.10 h
estimated for diagnosis and the fix. The 08:42:23 UTC
c42cd1f8fa5 server stopped making progress after printing
its packed capture messages. The runner triaged and reset
it. Operation 5678 immediately followed 5623 plus a
54-operation capture. Triage showed all 324 projection
readers inside folded_column at folded_input.hpp line 14.
Each ID determines an index into the 64 precomputed input
shards before consulting the inactive mask. The old sampled
capture cleared only the metadata. Smaller sharded samplers
wrote all 16 ID words from scratch after initializing just
the bucket's entries. This could pass an arbitrary index to
a wider subsequent capture. In a CPU test injecting −1 into
the unused entries after B1, the old method left −1 at the
second folded index of B2 for both 1- and 24-page layouts.

d3880361621 initializes the host token buffer during initial
capture and initializes the rest of the first ID page on
every direct sampler output. At most 15 local zero stores
on one worker, no new NoC writes. The CPU reproducer passed
all six bucket transitions. All six offline Blackhole SFPI
worker builds passed. The sampler CLI with `--small-batches`
now checks every active, padded and unused ID for all four
replicas, with an additional fully inactive B1 case.

### Isolate single-page arithmetic from shared prompts

Dec 27 08:56–09:04 UTC, 0.13 active agent-hours for a
0.27 h estimate, device tests accounted separately. On the
scheduler, an original 128-token request has zero reusable
recurrent tokens, yet vLLM can publish its first complete
attention block. A later 256-token request recomputing the
first block can leave two copies. A third request can then
read the oldest attention block and a recurrent snapshot
from the second request. The attention page and recurrent
state have to agree on all activation and projection modes.

* dad5497894e adds the opt-in `CASCADE_ISOLATED_PAGE=1`.
  The engine skips publication for original prompt lengths
  through 128, even while decoding. Live KV remains allocated
  for that request. Longer prompts continue publishing only
  complete prompt pages. No plugin change. Standalone prompts
  keep the existing T32/T128 choice, page projection settings
  and packed behavior. Packed admission already requires each
  original prompt to contain exactly 128 tokens.
* Prefill uses both original prompt length and absolute start.
  An initial chunk of 128 from a longer request, a suffix
  after restore and a recursive tail after larger kernels all
  use the paired operands of the longer prompt. The existing
  T128 counted kernel handles even a single valid row on
  these aligned continuations. In the worst case one suffix
  of 1–32 rows costs one T128 call in place of one T32,
  with no additional calls. The potentially faster standalone
  policy adds no new dispatch to complete 128-token requests.
  Two additional traces have keys `(128, head, "continuation")`.
  All kernels warm up before capture. Capture itself uses the
  reserved prompt slot and pages. CLI profiling and sampled
  execution use the same prefill call.
* CPU checks with board imports blocked. In
  `serving.check_scheduler` the real pinned allocator,
  scheduler and prefix callback returned physical pages
  [1,3,5,6] and [1,3,5,7] in the duplicate control. With
  isolation, the hash map after the 128-token request was
  empty. Its page was immediately recycled by the 256-token
  prompt. A 417-token request reused 128 tokens, then two
  concurrently admitted prompts reused 384 each. Both used
  [1,2] from 256, page 4 from 417 and private suffix pages
  5 and 6. A one-token request before and after this sequence
  had no hits. The generated-KV regression still passed.
  Warmup variants with and without the full-page relay passed
  `serving.check_reload`. With host stand-ins for trace launch
  and copies, the actual prefill methods passed 724 dispatch,
  valid-count, position and padding cases.
* `tt.test_shared_prefill --isolated` reproduces the legal
  older second page and compares two users after restore with
  cold prefill. It also splits a 417-token prompt after the
  first 128, before any snapshot exists. The original CLI
  keeps the older first-page control. All comparisons check
  every logit including two forced continuations.

### Page publication under memory pressure

Dec 27 09:06–09:12 UTC. Estimate 0.15 h, active 0.10 h.
The new pressure probe uses the pinned scheduler and actual
8,224-page pool without device imports. The TT scheduler
uses 128-token alignment, and the cache block and hash
sizes both equal 128. The only full block insertions for
the configured attention manager go through
`coordinator.cache_blocks`, including the explicit cache
path. During eviction, the allocator removes each block's
old hashes before it returns that page to a new writer.

* Leave only three free pages for two prompts of 128 tokens.
  Both need a second page at their first decode. The runner
  preempts one and resumes it with 129 tokens of replay.
  There are zero published blocks through the whole test.
  Repeat with a prior 256-token prompt and retain its two
  KV pages and Mamba snapshot. The preempted request now
  reuses that full-precision first page and replays just one
  token. Its private short page never enters the hash map.
  This checks page origins. Replaying generated tokens as
  prefill can change logits compared with uninterrupted decode.
* Reclaim all 8,224 pages. Every page has an empty hash and
  the block map is empty. A one-token request generating 262
  tokens uses three pages without publishing any. With 64
  tokens left in a scheduler budget a 128-token input waits.
  A 417-token input split at 128 publishes its first full page,
  keeps its physical origin through the continuation and
  publishes three pages in total.
* The scheduler preserves `num_prompt_tokens=128` over
  preemption while the model sees the first generated token
  at position 128. Each replay branch consumes that token
  exactly once and returns four output IDs. The resumed
  token is prefill work, even when exactly one token was
  scheduled. `tt.test_shared_prefill --isolated` also checks
  that the two rebuild paths give identical logits through
  two forced successors. The separate uninterrupted decode
  comparison prints raw differences, top-1 and KL.

Dec 27 09:10–09:17 UTC. Additional 0.06 h active for an
estimate of 0.10 h, excluding the scheduler review above.
A Python API input stream presents another case. vLLM's
`_update_request_as_session` can append 129 tokens to a
128-token request under the same ID and mutate the original
length to 257. The pinned allocator published the formerly
private first page and the new second page. In this checkout
only the speech-to-text realtime endpoint constructs such
streams. The model serves text. Streaming output on the
OpenAI chat and completion APIs uses ordinary requests.

When page isolation is enabled, the scheduler keeps KV for
a resumable Python input stream private. The recurrent cache
also remembers the original length for each live slot.
An in-place extension keeps the slot active without
publishing a new shared snapshot. This is a publication
guard. General streaming-input support remains outside the server API. The 128+129
input-stream test now leaves the KV map empty and the
recurrent hit length zero. A normal prompt with the same
boundaries still yields a 256-token snapshot. CPU checks
also passed the existing leaf retention, eviction, slot
recycling and saturation cases. All changes are local to
the model and use the existing launch settings.
