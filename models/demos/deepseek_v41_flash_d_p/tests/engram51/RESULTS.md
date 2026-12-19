[Balanced routing and on-chip network experiments](LINKS.md)

[Fast split lookup, both native profile orders and full-table measurements](ISSUE.md)

[Controlled bottleneck experiments](STALLS.md)

[Earlier split reader results and utilization](FLOW.md)

See [trace replay and prioritized speedup experiments](TRACE.md) for the follow-up.

[Earlier pipeline measurements and reproduction instructions](PIPELINE.md)

# Flash 1017 Engram prefill results

One Blackhole Galaxy, 32 chips, 5,120 tokens, SP32 × TP1, 18 December 2026. One lookup prepares layers 1 and 14. Combined adds both 6,144 × 25,600 projections to that lookup with one synchronization. The full prefill step also executes the rest of the model. Its historical 77.7–78.3 ms at 142K prior tokens includes different work.

## Timings

Numbers in parentheses count converters. These are worker cores that pack the returned rows into blocks for the projection. The device column is the median of the slowest chip's kernel span after discarding two warm-ups from twelve samples. Each pair in the wall columns gives run 1 then run 2, in milliseconds per chunk. Each run used three warm-ups and twenty measured samples.

| Implementation | Device lookup (ms) | Wall lookup (ms) | Combined wall (ms) | Useful DRAM | Busiest return link |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original range (24) | 0.984 | 1.201 / 1.189 | 2.321 / 2.317 | 1.88% | 6.47% |
| Optimized range (48) | 0.561 | 0.791 / 0.800 | 1.925 / 1.920 | 3.29% | 11.35% |
| Distributed direct (24) | 0.664 | 0.857 / 0.849 | 1.984 / 1.973 | 2.78% | 9.47% |
| Distributed direct (48) | 0.541 | 0.770 / 0.772 | 1.915 / 1.893 | 3.42% | 11.63% |

The separate untouched P.87 profile at f612e5e6b3d measured 1.008 ms. The original uninstrumented wall test at ad236c5f921 measured 1.190 ms lookup and 2.310 ms combined. The common implementation preserves baseline behavior by default. Run 1 at 2fc4e344e70 used baseline,direct48,range,direct. Run 2 at 14b8994d714 reversed the order in a fresh process. Only model, documentation and result files changed between those revisions. Both runs loaded every table page. The hardware profiler used full allocations with all referenced pages initialized at their original addresses.

## Interpretation

A single core on the original path spent 260 µs reconstructing pointers. Conversion then took another 251 µs. Optimized range assigns each layer and slot pair to a converter and restricts each sender to its own lists. Distributed direct plans the reply order at the requester and avoids sending per-row metadata back. The optimized device medians differ by only 20 µs. Their device distributions overlap.

The original serial forecast for the lookup was 273 µs for range and 146 µs for direct. It priced 264-byte checkpoint rows and omitted key serial work. The kernels store 272 bytes per row, fetch 320-byte windows and convert at the receiver. The calibrated lookup estimates of 1,003 / 575 / 671 / 562 µs in table order were checked against a separate hardware trace. They apply only to this shape.

Each projection takes about 0.552 ms on device versus its ideal 0.344 ms single-read bandwidth limit. Useful throughput reaches about 62.4% of DRAM peak and 33.0% of the 100 selected workers' math peak (27.5% of all 120 workers). All utilization figures divide modeled useful work by peak capacity during measured device time. No hardware bus counters were collected.

## Evidence scope

All four implementations match the independently rounded checkpoint rows exactly for prompt start, resumed input, padded continuation and repeated tokens. All output digests match across the two full runs. Both projections exceed 0.9999999 correlation and stay below 0.045% relative L2 error against the independent CPU calculation on rounded operands. The initial single-precision correlation result was discarded, and the independent FP64 comparison confirmed identical projection digests.

The results cover the isolated Engram operator and its two downstream projections. Full serving integration, concurrent slot capacity, trace replay and whole-model latency remain unmeasured here. The historical runner's 70–80 ms observations cannot be scaled by these operator speedups.

## Reproducibility

See [the runbook](README.md) and [the numerical records](results/). The direct and range switches are opt-in and the original defaults are preserved. The native build required five compatibility patches and warnings-as-errors disabled. Rebuilding the original tree first failed on deprecated forwarding headers and then on the generic program descriptor conversion. The successful build reported deprecated-header and CMake dependency warnings including nanobind. Device logs reported extra physical channels limited to two routing planes, unused dispatch profiler variables and SWIG deprecations. The original repository-wide import check raised violations in two untouched tests, so only that hook was skipped.

The first failed profiler run raised a logging argument collision while the outer wrapper reported success. Subsequent host tracing attempts crashed with SIGSEGV. These runs are excluded. Raw TT-Metal device profiling without host tracing and the separate on-chip probes both passed. The runbook covers the accepted path.

The untouched 1.008 ms median is 2.4% higher than the comparable 0.984 ms shared-harness baseline. The observed ranges overlap and do not isolate a cause. The two clean combined results favor the 48-converter direct version by 0.5% and 1.4% over optimized range. This is a small gain for an additional exchange. For this shape the fastest tested path is `EngramLookup(..., direct=True, parallel=True)`. To keep the existing owner-side plan, use `parallel=True` alone.

For the original kernel cross-check, use the native timing command in the runbook at f612e5e6b3d with only `baseline` selected and a fresh profiler directory. Pass `--methods baseline` to timeline.py. The kernel file matches 0f3f1830a2e byte for byte. To reproduce the full-table clean gate, run in both orders shown above and pass both logs to evidence.py in one invocation.
