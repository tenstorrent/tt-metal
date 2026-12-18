# Splitting Engram reads and sends on a Blackhole Galaxy

[Follow-up bottleneck experiments](STALLS.md)

**233.19 → 186.48 µs per traced device lookup** (1.25×, 20.0% lower latency). Ordinary dispatch measured 305.79 → 254.25 µs. This leaves 6.48 µs to the 180 µs target.

One 8 × 4 Galaxy runs Flash 1017 prefill with 5,120 agentic_cc tokens at position zero. SP32 × TP1 assigns each chip 160 complete tokens. Each chip holds a row shard of each layer's table. One lookup prepares 24 vectors of 256 elements per token for each of layers 1 and 14. A trace records the sequence of device commands for replay. The control is the [two-wave pipeline](PIPELINE.md). The split version keeps those same waves and table placement.

Enable the winner with `EngramLookup(mesh, hasher, tables, 5120, direct=True, parallel=True, pipeline=True, split_sender=True)`. Existing defaults are unchanged. The experiment requires the model's mesh payload of 13 rows per packet.

## Device performance and utilization

The [native profile](results/flow_native.json) uses 12 paired eager and trace invocations after three warm-ups. In each invocation we use the longest local chip span from kernel start through last worker completion, then report the median. We checked 89 active workers on every chip. We never subtract timestamps from different chips. The profiler reports 1,350 MHz. Startup also logged 1,343 MHz, which would increase absolute times by about 0.5% if sustained. Both variants ran in the same process.

The [modeled traffic](results/pipeline_traffic.json) is unchanged. The busiest reply link carries 1,574,720 B at 25,000 B/µs for a 62.99 µs lower bound. Dividing by measured latency gives **27.0% → 33.8%** of link capacity. During trial 6's exchange alone the estimate is 67.6%. Counting 9,461,760 useful DRAM bytes per chip at 512,000 B/µs gives **7.92% → 9.91%**. These are traffic-based estimates without physical bus counters. A link-only bound excludes planning, packing, launch delays and synchronization.

## What limited the pipeline?

A requester hashes the current token and its neighbors into 24 row indices per layer. The owner is the chip storing the selected row. The request list groups indices for the same owner. The sender reads those rows and returns them over the chip-to-chip network. Packing puts the rows into the tiled format required by the following matrix multiplication.

We timed all 256 response senders on each of six control replays. For each replay we chose the longest sender interval. Its mean was 138.35 µs, including 58.06 µs issuing table reads, 12.42 µs waiting for those reads, 21.19 µs issuing packets, 21.73 µs waiting for a free network slot, 0.34 µs flushing headers, 0.77 µs setup and 23.84 µs elsewhere. The read issue interval includes instruction and queue costs. The detailed timers add overhead and this sender need not be on the slowest receiving chip. See [individual observations](results/sender_waits.json).

We moved reads to the sender core's other data movement processor. Four local buffer slots hold one list each, up to 96 rows of 320 bytes plus 128 bytes for count and alignment. The reader reserves two slots together and publishes both after the reads complete. The sender releases a slot only after flushing outgoing data or waiting for local writes. Empty lists follow the same protocol. Both processors visit the same requester order, rotated relative to the source chip without changing routes or sharding. The first 96 tokens can be packed while replies for the remaining 64 are in flight.

## Optimization trials

All times in µs per 5,120-token lookup. Control and candidate are median traced lookup times from 12 samples each after four warm-ups. Stage columns show mean durations on the chip with the longest measured interval for each candidate invocation. ID exchange distributes token numbers. Hash includes request planning. Exchange includes dispatching requests and receiving rows. Packing left is the time still visible after the replies arrive. Stage means omit a roughly 0.04 µs transition and need not sum to the median. The diagnostic clocks affect execution. Use the native measurements above for acceptance.

| Trial | Revision | Control | Candidate | ID exchange | Hash | Exchange | Packing left |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 · Separate reader and sender | 59194b18453 | 233.05 | 224.56 | 2.59 | 42.52 | 131.38 | 48.20 |
| 2 · Traverse rows first | 44e240ffc3e | 233.48 | 232.05 | 6.16 | 43.18 | 125.63 | 56.98 |
| 3 · Load eight words before storing | 62ec37d4d67 | 233.69 | 200.88 | 14.42 | 43.74 | 120.09 | 23.05 |
| 4 · Rotate peer order per source | 904ff1eaf87 | 233.40 | 193.56 | 18.37 | 43.26 | 109.27 | 22.69 |
| 5 · Read two groups per fence | a672011ef51 | 232.25 | 186.99 | 19.80 | 42.61 | 94.29 | 30.40 |
| 6 · Fetch just the required ID pages | 63b284190eb | 233.67 | 184.61 | 17.66 | 43.16 | 93.48 | 30.35 |
| 7 · Shorter signed remainder (discarded) | 96b49e01524 | 232.65 | 187.09 | 20.72 | 41.79 | 93.66 | 30.66 |
| 8 · Distant rows first (from 6, discarded) | e3f576cc740 | 234.06 | 189.89 | 20.75 | 43.72 | 92.52 | 33.13 |
| 9 · Unroll across eight tiles (from 6, discarded) | 2ccf7bd6dca | 233.62 | 188.07 | 21.27 | 42.63 | 94.19 | 30.06 |
| 10 · Share third tile row (from 6) | e6be7ed61df | 233.57 | 184.54 | 21.33 | 42.94 | 94.54 | 25.98 |

Trial 6 retained the earlier packing and ordering changes. Waiting for two lists saved about 15 µs of exchange time in trial 5, exposing another 8 µs of packing. The remaining exchange still dominates. A different chip can determine the maximum after each change, so the ID exchange column can move even when that code is unchanged.

Trial 10 split the third 32-token block of the first wave between both processors. Exposed packing fell from 30.35 to 25.98 µs, but the median moved by just 0.07 µs. The central 80% ranges overlap (183.94–185.48 and 183.66–185.98 µs). We kept trial 6 and avoided the additional partial tile writes. The next experiment should time the new reader waiting for free local buffers and the sender waiting for ready rows separately, alongside the outgoing network wait.

## Time seen by the caller

Median µs per invocation with [both tables fully populated](results/flow_full.json). Each series has 30 samples after four warm-ups. Eager means submitting the prepared program each time. Single waits after every call. Queued divides a batch of 16 calls and one wait by 16. Combined adds the two projection matrix multiplications immediately after lookup. This excludes file access, table setup, token upload, trace capture, intervening decoder layers and full model serving.

| Work | Eager pipeline | Eager split | Replay pipeline | Replay split |
|---|---:|---:|---:|---:|
| Lookup · single | 625.0 | 600.4 | 317.5 | 294.4 |
| With projections · single | 1,928.5 | 1,908.8 | 1,460.7 | 1,429.6 |
| Lookup · queued | 306.1 | 304.1 | 286.8 | 228.6 |
| With projections · queued | 1,406.4 | 1,361.6 | 1,408.0 | 1,354.2 |

With full tables, replay saved 23.1 µs (7.3%) for a single lookup and 58.3 µs (20.3%) per queued lookup. Including the two projections reduced the relative gain to 2.1% for a single call and 3.8% when queued. The projections now account for most of the elapsed time.

## Verification

[Fourteen checks per version](results/flow_gate.json) included initial input, resume at 145,408, continuation at 150,528 with 3,000 valid tokens, repeated tokens and the initial input again. Rows matched the independent reference exactly. Ten digests matched across versions. CPU projection correlation exceeded 0.9999999 and relative L2 stayed below 0.00045 for both layers, within the required 0.999 minimum and 0.02 maximum. The trace checks changed token IDs and restored them at fixed start zero and length 5,120. They checked output digests, embedding IDs, history, cleared tail and status. Dynamic position replay remains untested.

The runtime warns about eager allocations while a trace exists. A [reverse-order check](results/flow_tracker.json) enabled allocation tracking, ran the same replay checks on addressed pages and measured 328.0 → 292.7 µs for single traced lookup and 1465.1 → 1431.7 µs with projections.

## Reproduce

Use revision 72513ae1ec7. Prepare the Flash 1017 fixtures and touched pages following [README](README.md) and [the previous pipeline](PIPELINE.md). Set T to this test directory. Use the test item and shell function from [TRACE](TRACE.md) with the correct checkout and virtual environment. Capture the revision on the first line and require the wrapper and pytest to pass. Run sequentially.

```bash
export ENGRAM51_RUN=1 HF_HUB_OFFLINE=1
unset ENGRAM51_TRACE ENGRAM51_PROBE ENGRAM51_PAGES ENGRAM51_TIMELINE ENGRAM51_SENDERS
export ENGRAM51_METHOD=direct_flow,direct_pipeline
ENGRAM51_PAGES=1 run_engram_trace >gate.log 2>&1
export ENGRAM51_TRACE=1
ENGRAM51_METHOD=direct_pipeline,direct_flow ENGRAM51_PAGES=1 ENGRAM51_TIMELINE=1 TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$PWD/raw" run_engram_trace >native.log 2>&1
run_engram_trace >full.log 2>&1
TT_METAL_TRACE_ALLOC_TRACKING=1 ENGRAM51_METHOD=direct_pipeline,direct_flow ENGRAM51_PAGES=1 run_engram_trace >tracker.log 2>&1
ENGRAM51_PAGES=1 ENGRAM51_PROBE=1 run_engram_trace >probe.log 2>&1
ENGRAM51_PAGES=1 ENGRAM51_PROBE=1 ENGRAM51_SENDERS=1 ENGRAM51_METHOD=direct_pipeline run_engram_trace >sender.log 2>&1
python "$T/evidence.py" gate.log --out flow_gate.json
python "$T/timeline.py" raw/.logs/profile_log_device.csv --methods direct_pipeline,direct_flow --replay --out flow_native.json
python "$T/trace_report.py" full.log tracker.log probe.log >summary.json
python "$T/sender_report.py" sender.log >sender_waits.json
```

Repeat the probe command at the revision in each trial row for the individual results in results/flow1.json through results/flow10.json. The detailed sender probe records only the previous pipeline. The full run populates every row. The other runs allocate both tables at full size and initialize all referenced pages at their original addresses.
