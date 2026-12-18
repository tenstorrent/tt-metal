# Can trace replay close the Engram gap?

Use one 8 × 4 Blackhole Galaxy, Flash 1017 and 5,120 tokens. Each chip owns 160 output tokens and holds one thirty-second of each layer's table. A lookup returns 24 rows per token for each of layers 1 and 14. In **range**, each owner hashes tokens to find the rows it serves. In **direct**, the chip requesting the rows computes the addresses and sends lists to owners. Both use 48 workers per chip to pack rows into the tiles used by matrix multiplication.

## How much is available?

For direct, the hottest modeled return link carries 1,573,440 bytes. Its peak is 25,000 bytes/µs. Dividing yields 62.94 µs. The device profiler measured 541.09 µs for **everything** in the lookup, or 8.60 times this lower bound. Range is 561.19 / 63.70 = 8.81. These ratios include the periods before and after sending replies. No link counters were sampled.

The independent stage experiment in results/probe2.json times five runs on each chip. Select the chip with the longest elapsed time per run. The clocks include instrumentation and waits, so compare within this experiment. For direct, 61 µs moves input IDs, 104 µs computes hashes and plans, 266 µs exchanges requests and rows, and 131 µs packs rows. The link lower bound divided by the exchange interval alone is 23.7%. For range the corresponding times are 58, 104, 272 and 141 µs, or 23.4%. Even a zero-cost exchange leaves about 296 µs for direct at the current stage boundaries.

| What-if for direct | Estimated device time per lookup | Speedup vs 562 µs probe |
|---|---:|---:|
| Halve the exchange interval | 429 µs | 1.31× |
| Hide all packing under today's exchange | 431 µs | 1.30× |
| Both, assuming perfect overlap and no new costs | 298 µs | 1.88× |

The last row uses 61 + 104 + max(266 / 2, 131). Partial tiles, synchronization and pipeline drain make this optimistic. These numbers exclude projections. A 2× faster lookup by itself would save only about 16% of the device time for lookup plus two 552 µs projections, assuming serial execution.

## What changed on replay?

Eager dispatch submits the already prepared operation. Trace replay records one lookup or one lookup and both projections at fixed addresses and runs those commands again. Both use the same reserved 32 MiB trace region per chip. The native profiler shows a real gain even inside the kernel interval.

| Lookup | Eager device µs | Trace device µs | Reduction | Busiest return link, eager → trace | Useful DRAM, eager → trace |
|---|---:|---:|---:|---:|---:|
| Range | 565.16 | 513.42 | 9.2% | 11.27% → 12.41% | 3.27% → 3.60% |
| Direct | 542.24 | 497.22 | 8.3% | 11.61% → 12.66% | 3.41% → 3.72% |

The profiler measures the median of the longest local kernel span across 32 chips for each of 12 pairs after three warm-ups. We alternate the order. Each lookup uses 89 workers per chip. Useful DRAM is 9,461,760 bytes divided by 512,000 bytes/µs and by the measured duration. Return-link estimates use the same traffic as RESULTS.md.

A separate 1,350 MHz clock probe selected the longest local span on each repetition. Mean intervals in µs per lookup across 12 trials are below. The initial wait includes local initialization and ID exchange. Reduced startup skew between chips is plausible. These local clocks cannot measure absolute cross-chip start times. Probe instrumentation adds synchronization and can change timing. Do not subtract these means from profiler medians.

| Lookup | IDs and wait | Hash and plan | Exchange | Pointer step | Pack |
|---|---:|---:|---:|---:|---:|
| Range eager | 69.6 | 103.9 | 274.8 | 0.04 | 141.3 |
| Range trace | 13.4 | 103.5 | 253.5 | 0.04 | 141.3 |
| Direct eager | 65.9 | 104.4 | 267.5 | 0.04 | 131.1 |
| Direct trace | 3.5 | 104.9 | 258.8 | 0.04 | 131.0 |

### Caller latency and sustained throughput

Median wall time in µs per 5,120-token chunk.

| Run | Work | Eager single | Replay single | Eager queued | Replay queued |
|---|---|---:|---:|---:|---:|
| quick | Range · lookup | 804.7 | 606.7 | 546.2 | 564.0 |
| quick | Range · combined | 2,083.6 | 1,746.1 | 1,683.1 | 1,687.8 |
| quick | Direct · lookup | 780.9 | 582.8 | 542.3 | 550.0 |
| quick | Direct · combined | 2,054.8 | 1,730.8 | 1,663.0 | 1,672.8 |
| full | Range · lookup | 809.3 | 606.9 | 545.7 | 563.1 |
| full | Range · combined | 2,072.8 | 1,745.9 | 1,675.2 | 1,688.2 |
| full | Direct · lookup | 775.1 | 581.2 | 532.6 | 548.8 |
| full | Direct · combined | 2,016.4 | 1,713.3 | 1,660.8 | 1,674.0 |

Use replay for an isolated request waiting on the result. Separate replay per call shows no consistent advantage when work is already queued. Benchmark one capture of the full pipeline before adopting this in serving.

Time starts with token IDs on device. Each wall measurement includes one synchronization for one call or 16 consecutive submissions, normalized per call. The queued test repeats the same input. Combined runs one lookup and both projections back to back. Timing excludes setup, compilation, capture, input upload and verification. Each series has four warm-ups and 30 samples per mode with order alternating. Do not infer a host overhead by subtracting statistics from different runs.

Run quick used all addressed pages at original addresses within full device allocations, range first. Run full loaded both complete tables, direct first. The native profiler and stage probe used addressed pages. The trace was captured at fixed start 0 and valid length 5,120. We copied real prompt A, repeated-token prompt B, then A into the same input address. Both modes verified exact reference rows, status, input history, embedding IDs, cleared tail and bit-identical projected outputs. A matches the previously validated projection hashes in clean1.json. B matches eager. See results/trace.json and results/trace_native.json. Capture of varying starts, variable lengths, multiple users and the entire decoder remains untested.

## What to test next

These are proposed experiments. Only the traffic estimates have been replayed offline. See opportunities.py, results/opportunities.json, results/traffic.json and the sender, hub and conversion kernels in tt/engram_device.py.

1. **Feed the busy senders continuously, both paths.** The busiest direct send worker injects 644,032 B against a 340,336 B mean across 224 active remote send workers. Owner load is much closer to uniform, with 7,381–7,884 rows against a mean of 7,680. Measure time waiting for DRAM reads, header reuse and fabric credits per sender. Two payload buffers exist today, but each 13-row batch executes a read barrier and the single packet header requires a flush. Test issuing multiple reads ahead with separate completion groups and headers. Preserve buffer lifetime until reads and sends complete. Keep it only if the slowest chip improves.
2. **Start conversion by slot, then by tile, both paths.** A slot is one of 24 hash tables in one layer. It spans very few owners. A converter currently waits for every sender on the chip. First release it when all owners of its slot finish. Then try blocks of 32 tokens if finer signaling pays. The direct plan already identifies the destination offsets. Range needs matching metadata before conversion. Preserve payload-before-ready ordering, zero-count completion and semaphore reset between replays. Compare the last converter finish time with the extra signaling cost.
3. **Share hash work, especially direct.** Several workers map the same 163 token positions including the preceding three IDs, then compute the same rolling products before applying different table-specific moduli. Compute the token map and rolling values once per chip and layer, distribute them in local memory, and leave the final table-specific remainder and routing on each worker. Measure whether the added synchronization fits within the 104 µs stage.
4. **Coalesce direct requests.** Four groups per owner mean 128 requests per chip including local traffic, about 32 empty. One packet with four counts and packed row lists would use 32 requests and about 32,196 B instead of 36,030 B per chip. The maximum observed packet was 1,152 B. Even 640 row indices plus four counts fit in 2,624 B before padding. Keep a completion for zero rows. Measure dispatch overhead, since the byte savings are modest.
5. **Reuse identical direct requests on each chip.** For the first prompt, grouping equal layer and row addresses across 160 tokens leaves 205,232 of 245,760 rows. Another full chunk at start 145,408 leaves 209,584. This saves at most 16.5% and 14.7% of row requests respectively, before bookkeeping. Keep a separate output pointer for every original position. Restricting reuse to 32 tokens saves only 4.4% on the first prompt.
6. **Try balanced routes only with matching fabric headers.** For equal-length paths around the eight-row ring, splitting ties by column parity reduces modeled peak link payload from 1,573,440 to 1,314,368 B (62.94 to 52.57 µs). Sending some traffic along columns first reduces maximum sender bytes to 403,200 but increases peak link bytes to 1,763,392. These are hypothetical routing policies. Changing the outgoing port alone can violate the actual route. A narrower change is to vary destination order per sender and measure the tail. In five previous probes, median direct exchange intervals were 76–120 µs on mesh row zero and 219–265 µs on mesh row seven. The ascending destination loop is one possible cause.
7. **Overlap history replication with local hashing, direct only.** At start zero each chip already has its 160 IDs as part of a 640-ID input. Only the first three predecessor IDs can be missing. Start local work early and retain the full history update for later chunks. Offsets rotate the server layout, so test resume, partial continuation and explicit tails before generalizing. Range computes across the whole prompt and needs the other IDs.

## Reproduction

Follow README.md through CPU fixture generation and offline tests. Run the following from the same checkout and environment. Keep ENGRAM51_RUN=1 set. Use a separate process for each run.

```bash
export ENGRAM51_TRACE=1
item="$T/test_galaxy.py::test_galaxy[blackhole-device_params0-mesh_device0]"
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m pytest --collect-only -q "$T/test_galaxy.py"
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python -m models.demos.deepseek_v41_flash_d_p.tests.engram51.opportunities
TT_METAL_MOCK_CLUSTER_DESC_PATH=$MOCK python "$T/pages.py"
run_engram_trace() {
    git rev-parse HEAD
    scripts/run_safe_pytest.sh --mesh --run-all --no-precompile "$item" -vv -s --durations=0
    local rc=$?
    echo "wrapper_rc=$rc"
    return "$rc"
}
ENGRAM51_METHOD=range,direct48 ENGRAM51_PAGES=1 ENGRAM51_PROBE=1 run_engram_trace >probe.log 2>&1
ENGRAM51_METHOD=range,direct48 ENGRAM51_PAGES=1 run_engram_trace >quick.log 2>&1
ENGRAM51_METHOD=direct48,range run_engram_trace >full.log 2>&1
python "$T/trace_report.py" probe.log quick.log full.log
```

For native profiling, use a fresh profiler directory and run the following commands. The reducer checks worker counts, non-overlap on each chip, matching event counts and replay sequence numbers.

```bash
ENGRAM51_METHOD=range,direct48 ENGRAM51_PAGES=1 ENGRAM51_TIMELINE=1 TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$PWD/raw" run_engram_trace >native.log 2>&1
python "$T/timeline.py" raw/.logs/profile_log_device.csv --methods range,direct48 --replay --out trace_native.json
```

Revisions 4a1bc71cd07 (probe, quick) and f43916d5513 (native, full) use identical A/B code. The second adds the profiler-only control path. Each device run must pass pytest and the safe wrapper with exit code zero.
