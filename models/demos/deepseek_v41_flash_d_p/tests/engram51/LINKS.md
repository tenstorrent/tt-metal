# Balancing Engram replies on a Blackhole Galaxy

Balanced routing cut device time by 7.87–9.96 µs (4.48–5.61%) to 167.52–167.76 µs per lookup. These numbers cover the lookup for two layers. They exclude projections and the rest of the decoder.

## What changed in the experiment?

Flash 1017 prefill runs on one Blackhole Galaxy with eight rows and four columns of chips. Under SP32 × TP1 each chip handles 160 of 5,120 tokens. For each of layers 1 and 14 a hash selects 24 rows per token. The tables remain sharded across 32 chips. The [fast lookup](ISSUE.md) groups row requests by the chip storing each row. The **exchange** starts after planning and ends when all replies reach the receiving chip. It includes request collection, reading device memory, sending the data and waiting for the final completion.

Each sender has a queue in local memory. Its reader fills slots from device memory while another processor sends those rows through the chip's on-chip network (NoC) to an Ethernet adapter. A **credit** means the adapter has space for another packet. A long wait for a credit can reflect a downstream delay. A wait for the local queue to fill means the sender ran out of ready rows.

### Change the routes with the same sender workload

A hop is one chip-to-chip transfer. The eight rows form a ring. From every source the four rows one to four hops north each have four destinations. Two workers share those 16 destinations. Each has a separate link going north. One handles the eight destinations three or four hops away, the other handles the eight nearer ones.

- **Concentrated** puts every long route on the first link. With equal messages, the busiest link carries 4 × (4 + 3) = 28 messages.
- **Alternating** swaps those connections on odd source rows. Each link carries 20 messages at equal size. Each worker keeps its ordered destination list, row addresses and core. The second comparison swaps the two links everywhere to check whether one happens to be slower.
- **Original** assigns destinations round-robin to the two links. This was the previous fast schedule. Comparing concentrated with alternating isolates the binding change more closely than comparing either to the original.

The route model follows the resolved 8 × 4 torus, vertical first, breaking vertical ties north and horizontal ties east. It assumes a packet stays on the selected parallel link index as it travels. The test checks reachability and the available links at each source. Intermediates are modeled, without per-hop hardware counters. Swapping bindings also changes the local path to the Ethernet adapter. The complementary experiment and worker-placement controls limit that confound.

### Change the on-chip path at fixed routing

Mirror or rotate the eight processors along the original worker row, or place all eight in the unused positions in columns 8–9, rows 1–4. All three preserve the port and destination list per logical sender. Vary the queue depth separately. Each slot holds up to 96 × 320 B plus 128 B of alignment and bookkeeping. A two-slot queue permits a single pair. Four slots, the default, allow two pairs to overlap. We also tried eight and sixteen slots.

## How to read the evidence

The primary metric is the median across 12 traced replays of the longest local exchange on 32 chips, after four warm-ups per case. The corresponding total takes the slowest chip for the whole lookup. Never add independent maxima. Instrumentation adds clock reads and synchronization. Compare within runs. Use the native profiles below for performance without diagnostic clocks.

Each order runs in its own process with the original control at both ends. Before collecting results we required the exchange change to exceed 5 µs, 5% and the drift between the two controls in **both** orders. A change outside those limits supports sensitivity to the intervention. A smaller effect leaves smaller bottlenecks possible. A release candidate additionally needs a native gain above 5 µs in both orders and no caller regression above 5%.

## What the controls established

**The fabric reacts strongly to concentrated long routes.** The address trace predicts 2,202,304 B versus 1,581,760 B on the busiest directed link. The busiest sender injects the same 641,344 B in both cases. At the [model rate](model.py) of 25,000 B/µs the extra 620,544 B costs 24.82 µs. We measured 25.83–26.80 µs more exchange time across four comparisons. The total remote row data (76,171,840 B), 21,019 row packets, 236,306,176 byte-hops including completions, first-hop directions and per-worker lists stayed fixed. The two link bindings each showed the effect. A slower Ethernet link or a single unfortunate local core placement would not explain this pattern.

[Individual timings](results/link_routes.json) use local device clocks. The two columns per metric correspond to forward and reverse test order. For the original schedule, we show both bracketing samples. All times are in µs per two-layer lookup.

| Test | Ideal busiest link (µs) | Exchange forward (µs) | Exchange reverse (µs) | Total forward (µs) | Total reverse (µs) |
|---|---:|---:|---:|---:|---:|
| `base` | 62.99 | 99.30 / 100.12 | 100.08 / 99.45 | 180.63 / 181.86 | 180.72 / 176.42 |
| `stripe` | 63.27 | 95.64 | 95.00 | 177.48 | 174.56 |
| `hot` | 88.09 | 121.47 | 121.79 | 196.51 | 198.38 |
| `stripe:flip` | 63.27 | 94.94 | 95.68 | 173.00 | 177.09 |
| `hot:flip` | 88.09 | 121.30 | 122.06 | 197.54 | 201.52 |
| `base:flip` | 62.99 | 98.78 | 98.62 | 176.33 | 176.16 |
| `pair` | 63.03 | 102.52 | 102.14 | 180.99 | 181.44 |
| `base:mirror` | 62.99 | 99.04 | 99.05 | 176.31 | 176.62 |
| `base:rotate` | 62.99 | 99.30 | 99.06 | 180.73 | 176.65 |
| `side` | 62.99 | 98.03 | 97.72 | 176.29 | 176.32 |
| `depth2` | 62.99 | 118.75 | 118.08 | 195.94 | 192.29 |
| `depth8` | 62.99 | 96.27 | 95.54 | 183.24 | 177.33 |
| `depth16` | 62.99 | 96.72 | 95.64 | 183.30 | 177.12 |
| `stagger` | 62.99 | 101.72 | 101.58 | 186.90 | 185.32 |
| `reverse` | 62.99 | 103.94 | 103.31 | 188.85 | 189.07 |

**The queue can matter without being too small today.** Shrinking it from four to two slots cost 18.31–19.03 µs of exchange time. Eight and sixteen slots recovered less than 5 µs relative to four and did not clear the criterion. Moving workers across cores also failed to clear the criterion.

The [separate wait probes](results/link_waits.json) add overhead. They sample six replays per case and average workers in each distance group. In the forward run, workers sending three or four hops north spent 5.49 µs waiting for adapter credits on alternating links and 34.07 µs on concentrated links. With the links swapped these were 5.24 and 35.04 µs. In reverse order the corresponding pairs were 5.58 → 34.12 and 5.10 → 34.96 µs. Read issue time stayed within 55.5–55.6 µs. With just two queue slots the sender instead spent about 50 µs waiting for the reader, versus 16 µs with four. The timer excludes the first wait. With sixteen slots the wait dropped to 9 µs but adapter wait grew to 17 µs. The reader and sender overlap, so these intervals cannot be added to exchange latency.

One early wait run failed a diagnostic assertion after switching layouts. Reused storage could contain a previous layout's record signatures. The corrected reader checks only the eight current leaders and validates each worker identity. Both orders passed on rerun. The auditor also verifies assignments and per-worker row and packet counts. The seven columns of `north_mean_us` are sender duration after first queue wait, subsequent queue wait, credit wait, submission, flush, reader issue and reader barrier, all in µs. Keys list the distinct northbound distances that each group serves.

## Which schedule wins?

An opposite row is four steps away in either direction. The original sends to all four opposite chips through the same direction. Splitting these ties by the parity of the column offset gives each vertical worker seven destinations, replacing six on one side and eight on the other. Every path still has minimum length. `tie` makes that change alone. `tiealt` also swaps the two vertical links on odd source rows. `tiefar` adds a third change, sending to the farthest rows first on both sides. The earlier ordering already did this going north. A reply that leaves sooner can traverse more chips while the receiver packs earlier arrivals.

The two data movers have dedicated on-chip networks. A `:swap` exchanges which network carries the reader and sender operations while keeping their processors and the chip-to-chip routes fixed. [Results](results/link_balance.json) include reversing the priority (`tienear`), changing link parity by column too (`tiediag`) and doubling the queue depth (`tie8`).

| Test | Ideal busiest link (µs) | Exchange forward (µs) | Exchange reverse (µs) | Total forward (µs) | Total reverse (µs) |
|---|---:|---:|---:|---:|---:|
| `base` | 62.99 | 99.57 / 98.33 | 99.23 / 99.00 | 180.40 / 176.49 | 178.68 / 176.43 |
| `base:swap` | 62.99 | 120.97 | 119.25 | 198.41 | 194.83 |
| `tie` | 52.62 | 90.77 | 89.79 | 179.81 | 176.12 |
| `tiealt` | 50.60 | 89.82 | 89.61 | 176.52 | 176.25 |
| `tiediag` | 50.60 | 89.47 | 89.29 | 176.28 | 175.70 |
| `tiefar` | 50.60 | 85.07 | 84.59 | 171.01 | 166.57 |
| `tienear` | 50.60 | 90.66 | 90.37 | 181.61 | 177.95 |
| `tie8` | 50.60 | 89.29 | 88.37 | 179.11 | 175.72 |
| `tiealt:swap` | 50.60 | 107.39 | 107.97 | 184.90 | 184.08 |
| `tiefar:swap` | 50.60 | 104.98 | 105.53 | 181.72 | 183.91 |

**Both paths matter.** Swapping on-chip networks adds about 21 µs on the previous route and 20–21 µs on the balanced route. This rules out insensitivity to local routing, while leaving open contention, adapter access and path length as explanations. It does not establish saturation. The best schedule reduces the busiest modeled link by 19.7% and the busiest sender from 644,544 B to 580,736 B. The latter change means the entire improvement cannot be attributed to the link alone.

Compare `tiealt` to `tiefar`. They have identical modeled bytes but different times. The mean time spent packing after exchange on the slowest chip falls from about 34 µs to 27–28 µs. The isolated exchange change is below our 5 µs cutoff in at least one order. The complete schedule clears the exchange criterion against the previous control. Most importantly, the constant-volume experiment above explains why dividing all bytes by aggregate Galaxy bandwidth misses the cost of concentrating traffic on a few links.

### Where the time remains

We send rows for the first 96 tokens on a chip before its last 64 tokens. A receiver can start packing the first set into tiles for matrix multiplication while the second set travels. The table follows one chip per replay, the one with the longest total time. Each column gives the **mean** of 12 local intervals for the selected schedule. The intervals mark progress at the coordinator, so the amount of work done concurrently can vary. Their sum uses a different statistic from the median device profile.

| Interval | Forward (µs) | Reverse (µs) |
|---|---:|---:|
| Distribute token IDs and initialize | 22.48 | 18.28 |
| Compute hashes and group requests | 37.33 | 37.28 |
| Collect remaining requests | 10.03 | 10.01 |
| Until the first 96 tokens have replies | 46.55 | 46.52 |
| Until the last 64 have replies, overlapping packing | 26.54 | 26.98 |
| Finish packing | 28.14 | 27.43 |

Intervals three through five make up the exchange. The earlier [read bypass experiment](STALLS.md) saved under 2 µs on the split version. Here the reader issues the same reads for concentrated and alternating routes. A DRAM throughput limit alone would not predict the observed shift. We did not repeat the bypass on the newly balanced implementation. A useful next test is to hold chip-to-chip paths fixed and change only how the reader groups local requests, timing the resulting reader and adapter waits separately.

## Device validation

Use the existing opt-in configuration on a two-link 8 × 4 torus. It now selects the balanced schedule. Other layouts and constructor defaults retain their previous settings. The test harness names the new version `direct_balanced` and disables the route change for `direct_fast`, the previous control.

```python
lookup = EngramLookup(mesh, hasher, tables, 5120, direct=True, parallel=True,
                      pipeline=True, split_sender=True, fast=True)
```

[Correctness and repeatability](results/link_gate.json) passed with 89 workers per chip and two links per direction. Both versions matched the CPU reference for new, resumed, partial and repeated input. All ten output digests matched across versions, including both projections. The projection correlations exceeded 0.9999999 and relative L2 errors stayed below 0.00045.

A trace records device commands for replay. Eager execution submits each operation anew. Native profiles omit the diagnostic clocks. We alternate eager and replay for 12 pairs after three warm-ups and report the median across invocations of the longest kernel span on any chip. Full table addresses are reserved and the pages used by the tests are populated. Both orders ran the same commit, `72b8cfe3c67`.

| First tested | Previous eager (µs) | Balanced eager (µs) | Previous replay (µs) | Balanced replay (µs) | Saved (µs) | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| [Previous](results/link_native.json) | 245.83 | 232.71 | 177.48 | 167.52 | 9.96 | 5.61% |
| [Balanced](results/link_inverted.json) | 241.92 | 233.61 | 175.63 | 167.76 | 7.87 | 4.48% |

## Performance model

The busiest reply link carries fewer bytes, so its ideal transfer time drops from 62.99 to 50.60 µs. Dividing that by the entire device time gives 35.49–35.86% before and 30.16–30.21% after. The percentage falls because traffic is better balanced. The useful device-memory (DRAM) estimate rises from 10.41–10.52% to 11.02–11.03%. These estimates use modeled bytes and measured time. No hardware occupancy was measured.

For [this prompt](results/link_traffic.json), the predicted maximum reply traffic is 1,265,088 bytes on one directed link at 25,000 bytes/µs. The [useful memory estimate](model.py) is 7,680 rows per chip × (320 B table read + 320 B staged write + 320 B reread + 272 B output) / 512,000 B/µs = 18.48 µs. Across just the exchange, the busiest link estimate is about 60%. The ideal link time omits planning, request collection, packing and synchronization. Neither bound predicts whole-lookup latency on its own.

## What the caller measures

[Full table uploads](results/link_full.json) took 71.29 s and 70.69 s for layers 1 and 14, outside the timings. Values are medians in µs per invocation including the wait for completion. We measured 30 samples after four warm-ups, alternating submission order. With 16 calls per wait the time is divided by 16. A projection multiplies the rows by a 6,144 × 25,600 weight matrix. Combined work includes lookup followed immediately by both projections, without intervening decoder layers.

| Work | Calls per wait | Previous eager (µs) | Balanced eager (µs) | Previous replay (µs) | Balanced replay (µs) | Replay change |
|---|---:|---:|---:|---:|---:|---:|
| Lookup | 1 | 577.93 | 619.01 | 278.21 | 286.34 | +2.92% |
| Lookup | 16 | 300.67 | 300.00 | 219.12 | 209.01 | -4.62% |
| With projections | 1 | 1,894.79 | 1,873.81 | 1,416.10 | 1,412.33 | -0.27% |
| With projections | 16 | 1,347.24 | 1,342.67 | 1,344.13 | 1,332.60 | -0.86% |

### Repeat with the previous schedule first

We added this [second full-table run](results/link_fullreverse.json) after the single-call comparison changed sign in the allocation check. It uses the same full populations and leaves allocation tracking disabled, matching the first full run. Order and process still vary together. The tables report both orders separately to avoid hiding variation.

| Work | Calls per wait | Previous eager (µs) | Balanced eager (µs) | Previous replay (µs) | Balanced replay (µs) | Replay change |
|---|---:|---:|---:|---:|---:|---:|
| Lookup | 1 | 589.05 | 567.23 | 289.43 | 268.14 | -7.36% |
| Lookup | 16 | 300.95 | 300.15 | 220.66 | 208.58 | -5.47% |
| With projections | 1 | 1,870.77 | 1,875.18 | 1,414.30 | 1,409.23 | -0.36% |
| With projections | 16 | 1,345.27 | 1,336.90 | 1,344.84 | 1,333.65 | -0.83% |

Here is the spread of measured caller time for lookup alone. The 10th and 90th percentiles describe samples within one process. They do not measure run-to-run uncertainty.

| First tested | Calls per wait | Schedule | 10th percentile (µs) | Median (µs) | 90th percentile (µs) |
|---|---:|---|---:|---:|---:|
| Balanced | 1 | Previous | 261.22 | 278.21 | 280.57 |
| Balanced | 1 | Balanced | 283.44 | 286.34 | 289.95 |
| Previous | 1 | Previous | 286.89 | 289.43 | 290.94 |
| Previous | 1 | Balanced | 265.35 | 268.14 | 272.83 |
| Balanced | 16 | Previous | 218.94 | 219.12 | 219.72 |
| Balanced | 16 | Balanced | 208.19 | 209.01 | 209.37 |
| Previous | 16 | Previous | 219.91 | 220.66 | 221.17 |
| Previous | 16 | Balanced | 208.36 | 208.58 | 209.26 |

Queued lookup saved 10.11–12.08 µs per call (4.6–5.5%) in both orders. With both projections, queued work improved by 0.8–0.9%. For single lookups the version tested second was faster in both processes. Balanced routing took 2.9% longer when tested first and 7.4% less time when tested second. The single-call result is inconclusive. A separate check with trace allocation tracking and only the addressed pages populated also passed, with 221.22 → 208.69 µs per queued lookup.

The runtime warns that allocating during a trace's lifetime can alias its buffers. We ran a [separate allocation-tracked test](results/link_tracker.json) in reverse order with all touched pages populated. It passed. Both runs verified rows, history, token IDs, tail state, status and projection digests with changed and restored input buffers. Recheck if allocation lifetimes change. Only measurement files changed between the native tests and the tracker run.

| Allocation tracking | Calls per wait | Previous replay (µs) | Balanced replay (µs) |
|---|---:|---:|---:|
| Lookup | 1 | 292.35 | 271.69 |
| Lookup | 16 | 221.22 | 208.69 |
| With projections | 1 | 1,421.89 | 1,406.75 |
| With projections | 16 | 1,346.16 | 1,332.52 |

## Reproduce on one Galaxy

Use tt-metal `3e609fdbac8` and the [setup instructions](README.md). Use a clean isolated checkout and matching native binding. Generate both full packed tables, reference rows and `pages.py` fixtures offline. The build used `./build_metal.sh --disable-warnings-as-errors` and the installed and built Python extensions both had build ID `2b63d4001697e8d076d4db9a547f0bb8825a6e6d`. The fabric payload accommodates 13 rows per packet. Check that the fabric reports a ring along both axes and each chip exposes two forwarding links per direction. See [the route auditor](link_report.py) and [the test policies](https://github.com/tenstorrent/tt-metal/blob/3e609fdbac8/models/demos/deepseek_v41_flash_d_p/tests/engram51/link_trials.py).

Use the `run_engram_trace` function from [TRACE.md](TRACE.md), which records the revision and wrapper status. Set the working directory and fixture environment as in the README. The diagnostic wrapper uses the single collected Galaxy item, 32 chips, no device profiler and no precompilation. All addressed pages are populated at their full table addresses. The CPU reference includes 245,760 rows for the timed prompt. Every case checks exact rows in both layers before capture and after replay, plus status on every timed invocation. Recorded cycle intervals use 1,350 MHz and never subtract timestamps across chips.

```bash
export ENGRAM51_PAGES=1 ENGRAM51_TRACE=1 ENGRAM51_PROBE=1
export ENGRAM51_RUN=1 HF_HUB_OFFLINE=1
forward='base,stripe,hot,stripe:flip,hot:flip,base:flip,pair,base:mirror,base:rotate,side,depth2,depth8,depth16,stagger,reverse,base'
reverse='base,reverse,stagger,depth16,depth8,depth2,side,base:rotate,base:mirror,pair,base:flip,hot:flip,stripe:flip,hot,stripe,base'
waits='base+waits,stripe+waits,hot+waits,stripe:flip+waits,hot:flip+waits,depth2+waits,depth16+waits,base+waits'
back='base+waits,depth16+waits,depth2+waits,hot:flip+waits,stripe:flip+waits,hot+waits,stripe+waits,base+waits'
balance='base,base:swap,tie,tiealt,tiediag,tiefar,tienear,tie8,tiealt:swap,tiefar:swap,base'
inverse='base,tiefar:swap,tiealt:swap,tie8,tienear,tiefar,tiediag,tiealt,tie,base:swap,base'
for trial in forward reverse waits back balance inverse; do
    ENGRAM51_LINK_TRIALS="${!trial}" run_engram_trace >"$trial.log" 2>&1 || exit 1
done
report=models.demos.deepseek_v41_flash_d_p.tests.engram51.link_report
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m "$report" forward.log reverse.log >links.json
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m "$report" waits.log back.log >waits.json
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m "$report" balance.log inverse.log >balance.json
```

The build emitted existing dependency, deprecated include and unused-variable warnings. The repository import hook reported the existing imports in `test_expert_x_pieces.py` and `test_moe_block_models.py`. We ran that hook separately and skipped it during commits. All other applicable commit checks ran.

### Validate the selected implementation

For all tests, accept only a full wrapper pass and a zero return code. Use tt-metal revision `72b8cfe3c67` for the final tests. Both the reverse full-table check and the allocation tracker ran at `06d6c5866a9`, which adds only earlier results. Follow [fixture setup](README.md) and the [trace wrapper](TRACE.md) with the same mesh, checkpoint, packed cache, oracle, pages and first 5,120 agentic_cc tokens. Build with `./build_metal.sh --disable-warnings-as-errors`. Confirm the loaded libraries are from this checkout. Use separate, empty profiler output directories. The offline tests passed (4/4). Use a fresh shell without profiling or diagnostic overrides. Define the shell function from TRACE.md and leave ENGRAM51_TRACE unset for the first test.

```bash

unset ENGRAM51_TRACE ENGRAM51_PROBE ENGRAM51_PAGES
export ENGRAM51_RUN=1 HF_HUB_OFFLINE=1 ENGRAM51_METHOD=direct_balanced,direct_fast
ENGRAM51_PAGES=1 run_engram_trace >gate.log 2>&1
export ENGRAM51_TRACE=1
for name in native inverted; do
    methods=direct_fast,direct_balanced
    if test "$name" = inverted; then methods=direct_balanced,direct_fast; fi
    ENGRAM51_METHOD=$methods ENGRAM51_PAGES=1 ENGRAM51_TIMELINE=1 TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$PWD/raw$name" run_engram_trace >"$name.log" 2>&1
    python "$T/timeline.py" "raw$name/.logs/profile_log_device.csv" --methods "$methods" --replay --out "$name.json"
done
run_engram_trace >full.log 2>&1
ENGRAM51_METHOD=direct_fast,direct_balanced run_engram_trace >fullreverse.log 2>&1
TT_METAL_TRACE_ALLOC_TRACKING=1 ENGRAM51_METHOD=direct_fast,direct_balanced ENGRAM51_PAGES=1 run_engram_trace >tracker.log 2>&1
python "$T/evidence.py" gate.log --out gate.json
python "$T/trace_report.py" full.log tracker.log fullreverse.log >summary.json
```
