# Reducing the cost of a 5,120-token Engram lookup

> Historical benchmark. The current fast option on a two-link Galaxy torus uses [balanced routing](LINKS.md). The harness preserves this earlier schedule as `direct_fast`.

One Blackhole Galaxy has 32 chips. In SP32 × TP1 each chip owns 160 tokens and produces their complete embeddings. Each token needs eight rows for each of three n-gram lengths per layer. The lookup returns all 245,760 rows for layers 1 and 14 of Flash 1017. Every row is 256 values. The tables stay sharded by row across the Galaxy.

A token ID is the integer identifying an input token. A hash selects a row for a group of neighboring tokens. The owner is the chip storing that row. The [split implementation](FLOW.md) shares token IDs, computes hashes and groups row requests by owner. One processor reads the requested rows from device memory while another sends packets of up to 13 rows. A receiver packs incoming rows into the tiled layout used by matrix multiplication. A **trace** records device commands for replay. The [packet experiment](STALLS.md) measured the penalty for *adding* packets. Here we keep the packet count fixed and reduce the work to submit each one.

**Both native comparisons finished below 180 µs per traced lookup.** The new version saved 10.21–12.02 µs (5.4–6.4%) versus the split version on the same run. These are operator results for this prompt. The full model, service concurrency and other prompts have separate costs.

## How to enable it

```python
lookup = EngramLookup(mesh, hasher, tables, 5120, direct=True, parallel=True,
                      pipeline=True, split_sender=True, fast=True)
```

At the measured revision the harness calls this configuration `direct_fast`. Omit `fast=True` for `direct_flow`, the prior split control. Defaults, table placement, packet format and projection code are unchanged. Both paths use two links per direction and 89 active workers per chip.

## Measured device time

Native profiling used the longest local kernel span across 32 chips in each invocation, then the median of 12 invocations after three warm-ups. Eager means submitting prepared work each time. Replay uses previously captured commands. Each process alternated eager and replay calls. The second process reversed the version order. Both used full allocations with every addressed page populated. No diagnostic clock reads were inserted.

| Run order | Split eager (µs) | Fast eager (µs) | Split replay (µs) | Fast replay (µs) | Replay saving (µs) |
|---|---:|---:|---:|---:|---:|
| [Split first](results/issue_native.json) | 254.92 | 241.91 | 187.12 | 175.09 | 12.02 |
| [Fast first](results/issue_inverted.json) | 257.18 | 244.20 | 189.24 | 179.03 | 10.21 |

Our acceptance rule was a gain above 5 µs in each order, exact rows and no traced caller median more than 5% slower. The first candidate at `84f1bf1a6e4` [passed correctness](results/issue_first_gate.json). Its [split-first](results/issue_first_native.json) result was 187.46 → 176.49 µs and [fast-first](results/issue_first_inverted.json) was 184.62 → 180.51 µs. The reverse gain of 4.11 µs was too small.

The first candidate indexed aligned token slices once and wrote history from that slice. Unaligned inputs still use the general index calculation. It also issued independent row loads before storing the scales used to decode the low-precision values. The final version at `cd98a7c063f` additionally does the following.

- Fetches the token-map entries for up to 160 tokens and three preceding IDs with one wait instead of three. The 163 × 64 B replies fit in the existing 32 KiB scratch region per processor. The previous IDs move through registers as the hash window advances.
- Only signals senders that need that worker's slot for at least one layer. Both layer processors signal the same set. The receiver still waits for all its dependencies, including those for an empty request list.
- Reuses a tile buffer once the on-chip network has read its contents and waits for all write acknowledgments at kernel exit.

The two orders establish the combined effect. They cannot assign a speedup to each of these changes.

## Utilization and the model

The [reply traffic model](results/pipeline_traffic.json) gives 1,574,720 bytes on the busiest directed link at 25,000 bytes/µs, or a lower bound of 62.99 µs. Dividing by measured replay time gives **33.3–33.7% → 35.2–36.0%** link utilization. The [useful DRAM model](model.py) counts 7,680 rows × (320 B table read + 320 B staged write + 320 B reread + 272 B output) = 9,461,760 bytes per chip at 512,000 bytes/µs, giving 18.48 µs and **9.77–9.88% → 10.32–10.55%**. Both are modeled rates averaged across the lookup. Hardware bus occupancy remains unmeasured. The fast path is 2.78–2.84× the ideal reply transfer time. That bound omits planning, requests, packing and synchronization.

## Verification

The [gate](results/issue_gate.json) ran 14 checks per version at position zero, resume at 145,408, padded continuation at 150,528 with 3,000 valid tokens, repeated tokens and a return to the original prompt. Both layers returned exact reference rows. All 10 digests matched between implementations. For the matrix projections the minimum Pearson correlation was 0.99999990 and maximum relative L2 error was 0.000441 (thresholds 0.999 and 0.02). Replay checks switch the input to repeated tokens and back and compare rows, history, token IDs, status and projected outputs. A projection multiplies each layer's retrieved vectors by its weight matrix.

## What the caller sees

[Full tables](results/issue_full.json) were populated from the packed checkpoint in 71.32 s and 70.98 s, excluded from timings. We alternate eager and trace order for 30 samples after four warm-ups. The caller waits for completion every call or after 16 queued calls. All entries below are medians in µs **per invocation** including synchronization amortized across that queue.

| Operation | Calls per wait | Split eager (µs) | Fast eager (µs) | Split replay (µs) | Fast replay (µs) | Replay change |
|---|---:|---:|---:|---:|---:|---:|
| Lookup | 1 | 611.0 | 596.5 | 299.0 | 288.5 | −3.5% |
| Lookup | 16 | 306.7 | 302.4 | 229.1 | 220.8 | −3.6% |
| With projections | 1 | 1,905.1 | 1,869.0 | 1,429.7 | 1,409.3 | −1.4% |
| With projections | 16 | 1,359.1 | 1,327.1 | 1,354.5 | 1,340.6 | −1.0% |

The projection kernels are unchanged. Their cost dilutes the relative lookup benefit. For a single fast lookup trace replay saved 308.1 µs versus eager submission. For queued combined work, eager was 13.5 µs faster than replay in this run. The combined test runs the two matrix multiplications back to back after lookup. A complete decoder would have other layers between them.

The runtime warned that eager allocations during the lifetime of a trace could alias its buffers. We excluded an interrupted tracker invocation that lost its wrapper verdict during teardown. The first recovery wrapper also exited before testing. The subsequent automatic recovery validated all links. A [post-recovery comparison](results/issue_recovered.json) using addressed pages measured 228.70 → 220.44 µs per queued lookup. That run omitted the intended stage probes, so it provides only caller timings.

The [reverse-order allocation tracker run](results/issue_tracker.json) passed without reporting corruption. Using addressed pages, it measured 285.87 → 277.74 µs single and 228.47 → 220.90 µs queued. With projections, the corresponding medians were 1,419.54 → 1,415.87 µs and 1,354.41 → 1,345.29 µs. The full-table, post-recovery and allocation tracker runs each verified 32 output sets across eager execution and replay. The warning still applies if tensor lifetimes change.

## Where the time went

The [stage timing run](results/issue_finalprobe.json) added clock reads to the coordinator and barriers for attribution. Each row gives means on the slowest chip per replay, after four warm-ups and over 12 samples. The exchange includes requests and both waves of replies. Packing overlaps the exchange. The tail starts at final reply receipt and includes the last wakeup.

| Path | ID exchange (µs) | Hash and plan (µs) | Request and reply exchange (µs) | Packing tail (µs) |
|---|---:|---:|---:|---:|
| Split | 20.24 | 42.66 | 94.23 | 30.78 |
| Fast | 20.53 | 37.00 | 94.58 | 27.65 |

Planning and exposed packing improved. The exchange still takes about 95 µs. Of that, 13.14 µs precedes the end of request collection. The 62.99 µs ideal link time is about 77% of the remaining 81.44 µs window. The ratio uses a modeled busiest link and the coordinator's clock, so it cannot identify where a packet waited. To distinguish on-chip queues from inter-chip congestion, the next test should vary routing while holding the rows, packet count, packing and worker placement fixed.

## How we chose the changes

A **probe** adds clock reads and synchronization to the kernel. These results are for screening. Each entry is the median longest local coordinator duration over 12 traced calls after four warm-ups. For each configuration the harness checked both layers against the CPU before capture and after replay. The prompt, row payload and owners stayed fixed. Only the 64-token first wave experiment changed how rows split across packets.

| Experiment | Control (µs) | Candidate (µs) | Observation |
|---|---:|---:|---|
| [Cache sender commands and credits](results/issue_screen1.json) | 188.29 / 186.31 | 187.29 | Also precomputed the translated addresses. Within control drift. |
| [Unroll table read loop](results/issue_screen1.json) | 188.29 / 186.31 | 184.96 | Startup varied. With both retained changes it took 178.63 vs 177.85 µs. |
| [Use contiguous ID slices](results/issue_screen1.json) | 188.29 / 186.31 | 180.35 | Planning fell from 42.92–43.62 to 38.10 µs. |
| [Delay scale stores](results/issue_screen1.json) | 188.29 / 186.31 | 182.50 | Exposed packing fell from 30.81–31.24 to 28.20 µs. |
| [Place header beside payload](results/issue_screen2.json) | 184.81 / 188.05 | 188.13 | No clear benefit for 4 KiB more local memory per sender. |
| [Combine ID and packing changes](results/issue_screen2.json) | 184.81 / 188.05 | 177.85 | A separate loop for valid tokens reached 177.09 µs. Too small a difference to justify two hash loops. |
| [Remove redundant request reads](results/issue_screen3.json) | 180.10 / 180.74 | 181.19 | This and subsequent controls already include both changes. |
| [Signal before saving history](results/issue_screen3.json) | 180.10 / 180.74 | 180.64 | No clear gain. Unrolling packing also failed to help. |
| [Wait only for relevant workers](results/issue_screen4.json) | 180.59 / 178.64 | 177.6 / 177.3 | ID exchange varied by a comparable amount. Retested in the second candidate. |
| [Send 64 tokens first instead of 96](results/issue_screen4.json) | 180.59 / 178.64 | 187.3 | More packing was left after the final packet. |

Stage times in this table are means on each replay's slowest chip. They overlap other work. The two controls bracket the candidates in the same process. [Earlier packet fragmentation results](STALLS.md) still apply to the original control. Making each packet cheaper to submit did not reproduce the large effects of varying packet count. This leaves queue stalls, routing and on-chip contention unresolved.

## Reproduction

For the allocation tracker and phase probe, accept only a full wrapper pass and a zero return code. Use tt-metal revision `cd98a7c063f` for the final tests. Follow [fixture setup](README.md) and the [trace wrapper](TRACE.md) with the same mesh, checkpoint, packed cache, oracle, pages and first 5,120 agentic_cc tokens. Build with `./build_metal.sh --disable-warnings-as-errors`. Confirm the loaded libraries are from this checkout. Use separate, empty profiler output directories. The offline tests passed (3/3). Use a fresh shell without profiling or diagnostic overrides.

```bash
export ENGRAM51_RUN=1 HF_HUB_OFFLINE=1 ENGRAM51_METHOD=direct_fast,direct_flow
ENGRAM51_PAGES=1 run_engram_trace >gate.log 2>&1
export ENGRAM51_TRACE=1
for name in native inverted; do
    methods=direct_flow,direct_fast
    if test "$name" = inverted; then methods=direct_fast,direct_flow; fi
    ENGRAM51_METHOD=$methods ENGRAM51_PAGES=1 ENGRAM51_TIMELINE=1 TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$PWD/raw$name" run_engram_trace >"$name.log" 2>&1
    python "$T/timeline.py" "raw$name/.logs/profile_log_device.csv" --methods "$methods" --replay --out "$name.json"
done
run_engram_trace >full.log 2>&1
TT_METAL_TRACE_ALLOC_TRACKING=1 ENGRAM51_METHOD=direct_flow,direct_fast ENGRAM51_PAGES=1 run_engram_trace >tracker.log 2>&1
ENGRAM51_PAGES=1 ENGRAM51_PROBE=1 run_engram_trace >finalprobe.log 2>&1
python "$T/evidence.py" gate.log --out gate.json
python "$T/trace_report.py" full.log tracker.log finalprobe.log >summary.json
```

To reproduce a screen, use the revision embedded in its JSON file and set `ENGRAM51_METHOD=direct_flow`, `ENGRAM51_PAGES=1`, `ENGRAM51_TRACE=1`, `ENGRAM51_PROBE=1` and `ENGRAM51_TUNE` to the ordered comma-separated mode names in its runs array. Use the same wrapper, then run `stall_report.py` with the log path. The temporary source substitutions were removed after selection.

Only results or documentation changed between the selected implementation and the later runs at `9bd7a989441`. The build resumed after an interrupted process. It emitted forwarding-header, dependency and profiler warnings. Runtime warnings included unused kernel variables and four Ethernet channels with two routing planes on some edges. Both paths used two links. The profiler used 1,350 MHz. Startup also logged 1,343 MHz, which would increase absolute durations by 0.52% if sustained. The import hook found existing imports in `test_expert_x_pieces.py` and `test_moe_block_models.py` outside this change. Only that hook was skipped for commits.
