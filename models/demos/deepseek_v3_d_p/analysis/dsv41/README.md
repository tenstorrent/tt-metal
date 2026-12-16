# DeepSeek V4.1 Flash prefill on one Blackhole Galaxy

See the [GLM-5.3 probe comparison](probes.md) for 100K and 1M estimates across all layouts.
See [Frozen residuals](calibration.md) for measured DJ gaps and sampling limits.

**Replicated KV reads can reverse the baseline ranking.** The
[implementation sensitivities](scaling.md) put TP1 ahead for 5,120 tokens
if TP2 adds over 87.6 µs per sparse attention call. The figures below use
the ideal baseline.

**Test one-stage TP1 and TP2 together for 5,120-token requests.** At 131,072
prior tokens TP2 leads at 25.57 ms of partial device service. TP1 wins
when effective fabric bandwidth halves. See [ranking sensitivity](uncertainty.md),
[historical fits](residuals.md) and [mixed requests](requests.md). Two SP16 × TP1 stages
split before L10 could sustain a 24.71 ms interval, but need 47.32 ms for
the first request. Only pursue that split for sustained independent work
if the latency budget permits it. An extra 0.86 ms per interval relative
to TP2 erases the advantage. Keep the decision open for packed or larger
chunks, where even the preferred one-stage TP changes.

These are **analytical scenarios**, with no measured speedup or verified
fit. [DJ's graph](graph.md) at `554541d6bae`, [operation inventory](reuse.md),
[reference and historical checks](reference.md) and [layout contracts](layouts.md)
define the workload and exclusions. Run from the repository root with Python 3.10+
and the standard library.

```sh
python -m models.demos.deepseek_v3_d_p.analysis.dsv41.compare --capacity-gib 12 > comparison.jsonl
```

[The script](compare.py) emits 11 cases × 17 placements, including six
rejections. Null TP identifies DJ. The **12 GiB per chip** DRAM allowance
is illustrative. Omit it for no budget check. Each row reports the estimated
peak across chips and chunks and the lowest stage slot ceiling at the given
allowance. Reservations round to engine chunks through the modeled end.
Actual maximum sequence, allocator overhead, trace, live buffers and L1 fit
could reduce capacity. No additional decoder savings are credited.

## Same 5,120 useful tokens after 131,072 prior tokens

Two slots, balanced routing, serial per-call service. Each cell below gives
**first latency / sustained interval** in ms, then **peak GiB per chip**.
SP counts query groups per stage. EP spans each stage independently
(32 or 16 ranks, 12 or 24 full experts per rank). The model cannot rank
other EP widths or establish their routing and buffer feasibility.

| Dense TP | One stage | Cut 8 | Cut 10 | Cut 14 |
|---|---|---|---|---|
| DJ mixed | 30.04 / 30.04 · 7.82 | — | — | — |
| 1 (SP32 or SP16) | 27.13 / 27.13 · 8.40 | 46.51 / 28.52 · 7.65 | 47.32 / 24.71 · 6.69 | 46.25 / 32.29 · 9.14 |
| 2 (SP16 or SP8) | 25.57 / 25.57 · 6.86 | 47.84 / 29.32 · 6.72 | 48.70 / 25.43 · 5.92 | 47.58 / 33.22 · 8.05 |
| 4 (SP8 or SP4) | 29.21 / 29.21 · 6.08 | 56.99 / 34.82 · 6.25 | 57.96 / 30.12 · 5.53 | 56.73 / 39.62 · 7.51 |
| 8 (SP4 or SP2) | 37.92 / 37.92 · 5.69 | 74.59 / 45.39 · 6.02 | 75.77 / 39.15 · 5.35 | 74.33 / 51.93 · 7.24 |

* DJ keeps whole query rows and four-way shared FFN. The explicit SP32 × TP1
  control replicates the shared FFN, removing the feed exchange and reducing
  MoE head service at higher weight cost. TP2 cuts Q-B + O-A + O-B from
  5.73 to 3.37 ms across 20 layers but adds 0.83 ms of latent, reader and
  output communication. By TP8 those three calls cost 5.79 ms and the
  MoE head alone costs 9.18 ms. Inspect named calls with
  `scenario(5120, 131072, tp=2).stages[0].layers` and `work.bounds().ideal_ns`
  for timed operations.
* At TP1 the L10 cut balances stages (22.99 and 22.61 ms). The blocking
  transfer costs 1.71 ms including L8 history and picks. L8 leaves 27.21 ms
  on B, L14 leaves 31.24 ms on A. Early slot metadata on an idle B could
  hide 0.39 ms of old history for L8 or L14 (`early_ms`), with no such
  credit at L10 or under load. The [prefetch sensitivity](reference.md)
  separately tests local overlap. Only the 8,192 single at 917,504 history
  meets both default single-request downloader thresholds in this sweep.
* A dependent request pays A + transfer + B. With at least two independent
  batches resident (two slots single, eight packed), separate stage resources
  and double buffering, the interval becomes max(A,B) + transfer. For N equal
  independent batches add N−1 intervals to first latency. At this prefix
  TP2 delivers about 200,229 useful tokens/s versus 207,226 for L10 TP1 per
  Galaxy in steady state. With one slot L10 falls to 108,195 tokens/s.

## Sensitivity

Milliseconds per batch, using intervals for independent single chunks.
Prefix and chunk are per lane. The two-stage column holds TP1 and cut 10
fixed. Each row compares identical logical work across columns.

| Case | Chunk × lanes | Prefix | DJ | One TP1 | One TP2 | Two L10 |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 5120 × 1 | 0 | 28.21 | 25.30 | 23.75 | 22.88 |
| Deep | 5120 × 1 | 1024000 | 41.57 | 38.66 | 37.10 | 35.93 |
| Hot rank, twice mean assignments | 5120 × 1 | 131072 | 34.22 | 31.31 | 29.75 | 28.76 |
| Fully cached replay | 5120 × 1 | 131072 | 29.79 | 26.88 | 25.33 | 24.49 |
| Engine | 8192 × 1 | 917504 | 49.21 | 43.58 | 43.66 | 42.99 |
| Packed | 2048 × 4 | 131072 | 38.50 | 32.87 | 32.95 | 32.41 |
| Packed deep | 2048 × 4 | 1024000 | 53.74 | 48.12 | 48.19 | 53.74 |
| Two dependent chunks, total | 2560 × 1 | 0 | 43.81 | 42.57 | 37.26 | 70.37 |
| Two dependent chunks, total | 2560 × 1 | 131072 | 47.36 | 46.13 | 40.81 | 75.29 |

Packed deep makes L10 transfer alone 12.69 ms versus 3.55 ms packed shallow.
Cut 8 avoids forwarding L8 history, reaching 48.37 ms deep, still above
one-stage TP1. At 12 GiB the deep packed slot ceilings are 16 for L8 TP1,
28 for L10 TP1, 22 for one-stage TP1 and 33 for one-stage TP2. TP2's
0.08 ms penalty could be worth the additional slots. Packed TP8 on 16
chips is rejected because only four chips belong to each lane.

The split advances prefix by 2,560 and repeats projection reads and
handoffs. One-stage stripes of 80 rows violate the 32-row cache contract,
so those times and rates are arithmetic probes only. Two-stage stripes
of 160 clear alignment. All alternatives need kernel and protocol checks.
Read `unsupported` before using rates. Budget failures and replay have
null useful throughput. Replay skips compressor writes and L20 compute
but rebuilds windows. Count only valid prefill tokens after reserving the
decode tail. Partial tails needing padding, partial cache hits and mixed
lanes require actual schedules and remain outside the comparison.

## How much to trust the ranking

[WD.4](reference.md#historical-check) at `aae21931bb4` covers only historical
packed DJ. Summing matched device row medians for the 15 readers gives
41.84 / 39.45 ms versus 23.46 / 23.46 modeled at the two packed histories.
The combined L2/8/14 unexplained gap grows from 5.31 to 14.30 ms.
Other and retired rows are separate. These sums cannot measure wall time
or calibrate the new layouts. The model adds per-call maxima of ideal FPU,
DRAM and fabric service at 120 workers. SFPU, host Engram waits, protocol
and launch gaps remain incomplete. Achieved FPU, DRAM and CCL utilization
and request-to-handoff wall latency are unknown.

Before choosing, verify weight and cache allocations, per-lane outputs,
cache aliases and acknowledgements with the same checkpoint and precision.
Measure DJ, one-stage TP1 and TP2, and L10 TP1 at 5,120 + 131,072 with one then two
active slots. Capture stage times inside complete warm runs, transfer and
blocked waits, hot expert loads, first handoff and steady retire intervals.
For a packed-heavy deployment repeat at the deep packed shape with eight
slots, one-stage TP1 and cut 8. Set latency, slot and workload targets
before treating small interval differences as decisive.
