# Two-wave distributed direct Engram lookup

On one 8 × 4 Blackhole Galaxy, Flash 1017, SP32 × TP1, 5,120 tokens at position zero, the median traced device time fell from **498.61 to 233.66 µs** (2.13×). Each chip computes all 24 lookups per token for its 160 tokens at each of layers 1 and 14. Tables remain sharded by row across all chips. The device timing starts at kernel entry and ends when the last worker on that chip finishes. We take each invocation's longest local span, then the median across 12 paired launches after three warm-ups. Clocks across chips are independent. The native profiler includes both processors on the same 89 active workers per chip. Ordinary dispatch was 544.78 → 302.90 µs.

Use `EngramLookup(mesh, hasher, tables, 5120, direct=True, parallel=True, pipeline=True)`. The path is opt-in. Existing defaults remain unchanged. The tested payload holds 13 aligned 320-byte row windows. This shape and payload are checked before launching. The timing excludes table loading, trace capture, ID upload and the rest of the decoder.

## Caller timings

Median µs per 5,120-token invocation. Eager submits a prepared kernel, trace replays captured commands. Single waits after each submission, queued waits once per 16 submissions. Combined runs lookup followed by the two projections back to back. All tables are populated. Each series alternates which mode runs first and uses four warm-ups then 30 samples.

| Work | Eager direct | Eager pipeline | Traced direct | Traced pipeline |
|---|---:|---:|---:|---:|
| Lookup · single | 786.3 | 640.7 | 587.3 | 330.4 |
| Combined · single | 1,935.1 | 1,935.6 | 1,710.3 | 1,461.0 |
| Lookup · queued | 531.8 | 307.8 | 550.4 | 286.9 |
| Combined · queued | 1,664.3 | 1,408.3 | 1,672.2 | 1,407.4 |

## Iteration log

All rows below are instrumented traced medians in µs for 12 samples, with both tables allocated and every referenced page initialized at its original address. Each round also ran the old direct implementation as a control. One change can move the critical chip or expose work previously hidden. Do not add isolated stage gains. The extra probe synchronizations affect device timing, so the native comparison above decides acceptance.

| Trial | Revision | Change vs preceding retained version | Median µs |
|---|---|---|---:|
| Control | c12add02d01 | 48 converter cores, one processor each | 497.25 |
| 1a | c12add02d01 | Four fixed-size lists in one packet per owner, overlap next reads with prior sends | 432.91 |
| 1b | c12add02d01 | Release converters after the first 64 tokens per chip | 377.82 |
| 1c | c12add02d01 | Use 96 instead of 64, retain this split | 361.88 |
| 2 | 32a8cfb2392 | Load constants once per slot, compute only its required n-gram, replace division with owner boundary comparisons | 314.07 |
| 3 | 7031819a453 | Fetch request lists once across waves, small improvement of about 1% | 310.61 |
| 4 | 8557866444f | Use both data movers per converter, one for even tile rows and one for odd | 275.57 |
| 5 | 109a821177b | Requester computes bank-relative address, sender adds cached bank base and issues bounded-size reads | 264.47 |
| 6 | 0b8d8092313 | One hash layer per data mover and a single writer for token history | 246.78 |
| 7 | bc2a256b8d1 | Rotate four pre-routed packet headers and batch local write completions | 233.89 |

The stage probe records the mean critical-chip elapsed interval per phase. Initially ID exchange, hashing, row exchange and packing took 3.6, 105.0, 257.5 and 130.9 µs. In round 7 they took 3.0, 42.7, 149.6 and 38.3 µs. The final interval is packing still visible after the last reply. The first wave allowed 45.4 µs of overlap in round 7. Header reuse reduced exchange time by about 20 µs and exposed about 8 µs of extra packing. The earlier 64-token release left too much late work.

## Protocol and costs

One owner holds a contiguous range of the flattened table. A requester asks the owner for four lists, one per layer and slot parity. For every list the requester counts how many entries belong to the first 96 tokens. The owner returns the prefix first. Its 8 packets of capacity and the remaining 5 packets fit the same 13 pages as the original list. Requesters retain a pointer per output position, so the padded gap between waves is never consumed. Each owner signals both waves even for empty groups. Separate arrival counters prevent a fast second wave from releasing the first early. Converters see two cumulative wakeups per processor before reset. Each processor writes distinct tiles. Both hash processors finish before the sender reads their lists.

The sender keeps two 160-row scratch buffers. A group flushes writes before buffer or header reuse. Acknowledged local writes precede the local completion increment. The two hash processors use separate 32 KiB scratch regions, independent request lists and output plans. Each converter reserves 19,072 B per processor plus alignment slack. With eight destinations on the busiest sender its scratch allocation is 129,664 B. Table residency and DRAM output sizes are unchanged. An extra global semaphore tracks the first wave.

Compared with the prior direct path, fixed requests trade more bytes for fewer packets. Remote requests rise from 34,894 to 87,296 B per chip. One additional 64 B completion per remote owner increases mean return traffic by 1,984 B per chip. The busiest modeled return link carries 1,574,720 B instead of 1,573,440 B. At 25,000 B/µs that gives a 62.99 µs floor, or **26.96%** of device time versus 12.62% previously. Useful DRAM throughput is 9,461,760 B divided by 512,000 B/µs and measured device time, or **7.91%** versus 3.71%. These are modeled payload fractions, excluding headers, retries and control traffic from useful work. No bus counters were sampled. During the round 7 exchange alone the link estimate is about 42%. The remaining 3.71× gap includes all non-network work. Separate sender waits for read completion and fabric slots before further scheduling changes.

## Verification and reproduction

Revision 802d2f09273 is the final implementation. Follow README.md through offline tests and pages.py. Set ENGRAM51_RUN=1. With the item and run_engram_trace shell function from TRACE.md, omit ENGRAM51_TRACE except where set below. Save the commit as the first log line and require both pytest and the safe wrapper to pass with exit status zero.

```bash
unset ENGRAM51_TRACE ENGRAM51_PROBE ENGRAM51_PAGES ENGRAM51_TIMELINE
ENGRAM51_METHOD=direct_pipeline,direct48,range ENGRAM51_PAGES=1 run_engram_trace >gate.log 2>&1
ENGRAM51_METHOD=direct48,direct_pipeline ENGRAM51_PAGES=1 ENGRAM51_TRACE=1 ENGRAM51_TIMELINE=1 TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$PWD/raw" run_engram_trace >native.log 2>&1
ENGRAM51_METHOD=direct_pipeline,direct48 ENGRAM51_TRACE=1 run_engram_trace >full.log 2>&1
python "$T/evidence.py" gate.log --out pipeline_gate.json
python "$T/timeline.py" raw/.logs/profile_log_device.csv --methods direct48,direct_pipeline --replay --out pipeline_native.json
python "$T/trace_report.py" full.log >pipeline_full.json
```

For the historical trials use the listed commits with ENGRAM51_TRACE=1 ENGRAM51_PROBE=1 ENGRAM51_PAGES=1. Use the method names in results/pipeline1.json through pipeline7.json in insertion order, stripping the final _lookup_1. The final code retains only the winner and prior baseline methods. The traffic helper `traffic.pipeline(traffic.matrix(cache, "first"))` reproduces results/pipeline_traffic.json.

Across all 32 chips, gate.log covers the original prompt twice, resume at 145,408, continuation at 150,528 with 3,000 valid tokens, repeated tokens and the original again. Outputs matched the independent row reference exactly, with identical digests across direct, pipeline and optimized range. The CPU projection reference uses rounded operands and FP32 multiplication. Both layers exceeded 0.9999999 correlation and stayed below 0.00045 relative L2 error, within the 0.999 minimum and 0.02 maximum. The full-table replay separately verified changed input IDs and return to the original prompt, both projected output digests, embedding IDs, replicated history and cleared tail. Start zero and valid 5,120 are frozen at capture. Dynamic position replay and full-model throughput remain untested.

The runtime warned about allocating eager projection outputs while a trace is live. The benchmark releases eager outputs before replay. A separate reverse-order process with allocation checking enabled passed with matching output hashes and confirmed the latency direction (585.6 → 329.3 µs per traced lookup, 1,723.4 → 1,458.8 µs combined). That diagnostic uses all addressed pages. Its eager combined medians differ across processes, so do not assume a single-call eager combined improvement.

```bash
TT_METAL_TRACE_ALLOC_TRACKING=1 ENGRAM51_METHOD=direct48,direct_pipeline ENGRAM51_PAGES=1 ENGRAM51_TRACE=1 run_engram_trace >tracker.log 2>&1
```
