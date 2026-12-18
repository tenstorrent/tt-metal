# What limits the split Engram lookup?

**Packet handling and packing both matter.** In the [current split lookup](FLOW.md), skipping table reads saved no measurable time on the full path. Skipping the packing loop saved about 18 µs even with row reads and tile writes intact. At fixed payload, splitting the real replies into more packets substantially increased total time. The experiments rule out aggregate DRAM throughput as the dominant limit on this prompt. They do not identify a single saturated unit.

## The decisive real-output test

Every leg returned the exact reference rows for both layers. All variants sent **76,171,840 bytes** of remote row data to the same destinations, with identical row addresses, routes, table reads, final tile layout and completion signals. The packet count excludes request, token and completion messages. Each variant uses the same fragmentation loop. A packet originally containing 13 rows becomes 7+6 or 4+4+4+1. Additional packet headers and submission work are part of the cost being tested.

| Maximum rows per packet | Remote packets | Total forward (µs) | Total reverse (µs) | Reply forward (µs) | Reply reverse (µs) |
|---:|---:|---:|---:|---:|---:|
| 13 | 21,019 | 187.40 | 186.20 | 86.63 | 86.95 |
| 7 | 38,908 | 222.79 | 222.97 | 129.41 | 128.71 |
| 4 | 73,235 | 322.13 | 319.52 | 230.32 | 228.26 |

At seven rows the penalty was 35.4–36.8 µs. At four it was 133.3–134.7 µs. Both comfortably exceed unmodified control drift of 3.6–3.7 µs and the 5% criterion. The 13-row case stayed within that drift of the unmodified lookup. [Individual replays](results/stall_segments.json) include both unmodified controls.

## Decisions by hypothesis

- **DRAM throughput dominates the lookup — rejected for this workload.** Replaying a ready local packet in place of table reads changed the full lookup by less than 2 µs in either order. Reading 64 B instead of 320 B per row saved less than 1 µs in the isolated reader. DRAM access latency and bank contention can still contribute.
- **The reader alone determines reply time — rejected.** With packing disabled, removing payload sends saved 9–10 µs. Removing the reads alone saved about 4.9 µs, below the declared cutoff. The reader and sender overlap. Neither saving can be extrapolated by adding their standalone durations.
- **Instruction issue and the on-chip network (NoC) — supported as costs, exact split unresolved.** The reader spent about 56 µs inside the issue loop, including any queue stalls, and 12 µs waiting at read fences. On-chip loopback saved 27–33 µs on the isolated reader but removed bank access, some addressing work and off-core traffic together. NoC counters confirm transaction counts. They cannot distinguish instruction execution from queue stalls or prove saturation.
- **Ethernet payload bytes alone explain delivery — rejected.** Tiny packets removed 98.2% of remote data yet saved only 8–9 µs on the isolated sender. Fewer packets at the same payload saved substantially more. With both processors active, shortening packets did not clear the threshold in both orders. Network buffers, headers, adapter work and on-chip injection remain candidates. No physical Ethernet or DRAM saturation counters were sampled.
- **Hashing and packing are exposed — supported.** A cheaper hash that changes assignment saved about 10 µs in the hash stage. Removing local row rearrangement saved 17.7–18.2 µs on the full path. These diagnostic changes omit required work. The lookup uses data movement processors for integer arithmetic and byte copies. The matrix engine is outside this test.
- **Waiting for synchronization alone explains the gap — unresolved.** With no payload or table reads, the reply interval still took about 27 µs. That includes request skew, metadata, routing, queue handoffs and completion signals. The timers show both consumers and producers waiting. They do not assign all residual time to barriers.

**Next practical test.** Keep the current 13-row payload limit. Measure whether preparing packet descriptors in advance reduces the cost of issuing each full-sized packet. A second independent target is the exposed packing loop. Larger packets would require changing the production fabric configuration. Most existing packets already approach capacity, so the small-packet experiment does not imply a 37 µs optimization is available.

## How to read the experiments

One Blackhole Galaxy, 8 × 4 chips, Flash 1017 checkpoint, agentic_cc prefill at position zero, 5,120 tokens split into 160 per chip. Each chip hashes 24 row addresses per token for each of layers 1 and 14. Each owner returns the requested rows over the chip-to-chip network. The receiver packs them into tiles for projection. The first 96 tokens are released early so packing can overlap the remaining 64. Projections, token upload, host time and the rest of the decoder are excluded.

The production code is unchanged from 892a61547be. The test patches kernel strings only under ENGRAM51_STALLS. We allocated the original tables, initialized every page addressed by the real prompt at its original address and used the same fabric payload (13 rows per packet). Each condition begins with an eager invocation, then one trace capture and four replay warm-ups followed by 12 synchronized replays. A separate process runs the sequence in reverse. The real lookup and the exchange-only control each run twice per process. The real-output variants check both layers against independently generated CPU rows before capture and after the timed series. Every sample checks all chip status words. Synthetic legs deliberately produce invalid embeddings and serve only to time dependencies.

### What counts as evidence

Each chip records a local duration with its own 1,350 MHz time base. Each sample uses the maximum of those durations across 32 chips. Tables report medians across samples, pooling the two runs of a repeated control within each order. Never subtract timestamps between chips. Different stages can peak on different chips. The stage maxima cannot be added. A shorter measured interval is material if the saving exceeds 5 µs, 5% of its reference and the absolute change between bracketing control medians in **both** run orders. Other outcomes leave small effects unresolved. This engineering threshold provides a repeatability check. It does not supply statistical confidence intervals. Order reversal does not provide independent replication across machines or prompts.

- **Total** covers the coordinator from entry to packing completion, with extra synchronization for timing. The [native measurement](FLOW.md) remains the reference for the unmodified lookup.
- **Hash** starts before releasing workers and ends after their completion and the embedding ID write is issued. The shortcut changes the row distribution. Only this interval is interpreted.
- **Reply** runs from receipt of all requests on a chip through receipt of all replies for that chip. Remote chips can begin at different times. This includes skew, waiting and completion messages. All exchange-only legs consume both packing wakeups but skip conversion, preventing invalid row reads.
- **Counts** come from the on-chip network interface of each sender core during the detailed replay. The reader records issued reads and returned words. The sender records outgoing nonposted write requests and data words. Those counts include protocol traffic within each sampled interval. They cannot establish peak utilization of a DRAM bank or Ethernet port.

### What changed per leg

| Name | Intervention | Use |
|---|---|---|
| real | Original split lookup with coordinator timers | Total control |
| waits | Add timers and network counters to both processors on each sender core | Diagnose stalls and measure probe cost |
| stub | Initialize tiles before release and skip the packing loop, retaining row reads and tile writes | Total cost exposed by rearrangement and local memory instructions |
| sender_pack | Reuse a zero packet from local SRAM instead of reading table rows, keep packing | Total sensitivity to the table read path |
| loop_pack | Read the local zero region once per row through the on-chip network, keep packing | Total sensitivity to accessing remote memory banks |
| both | Real reads and sends without packing | Reply control |
| short | Shorten only remote data packets to 64 B, preserving packet count and routes | Reply sensitivity to bytes moved |
| reader | Retain real reads, omit data packets and local row writes | Read path in isolation |
| narrow | Like reader, read 64 B instead of 320 B per address | Read-byte sensitivity at fixed request count |
| local | Like reader, use 320 B local loopback reads | Remove bank access, routes to memory and some addressing work |
| loop_send | Like both, use local loopback reads | Restore all delivery while retaining read commands |
| empty | Omit row reads and data packets | Residual request, queue, signaling and synchronization cost |
| sender | Like both, omit reads and reuse a local packet | Delivery in isolation |
| tiny_sender | Like sender with only 64 B per remote data packet | Delivery sensitivity to bytes at fixed packet count |
| cheap | Like empty, replace hash multiplication and reduction with a masked token ID | Sensitivity of hash interval to arithmetic and its inputs |

All cases preserve two waves, request list capacity and completion signals. The read and send interventions also remove the associated instruction work. Shortening remote packets reduces data on both the on-chip and inter-chip paths as well as at destination memory. A positive effect alone cannot locate a particular physical bottleneck.

## Intervention results

| Reference → intervention | Interval | Forward (µs) | Reverse (µs) | Material reduction? |
|---|---|---|---|---|
| real → stub | total | 186.24 → 168.09 | 186.48 → 168.79 | Yes |
| real → sender_pack | total | 186.24 → 188.14 | 186.48 → 187.49 | No |
| real → loop_pack | total | 186.24 → 188.04 | 186.48 → 188.55 | No |
| real → both | total | 186.24 → 159.13 | 186.48 → 163.95 | Yes |
| both → sender | reply | 87.14 → 82.23 | 86.62 → 81.77 | No |
| both → reader | reply | 87.14 → 77.13 | 86.62 → 77.28 | Yes |
| both → short | reply | 87.14 → 79.73 | 86.62 → 85.68 | No |
| both → loop_send | reply | 87.14 → 82.48 | 86.62 → 84.09 | No |
| reader → narrow | reply | 77.13 → 76.32 | 77.28 → 76.96 | No |
| reader → local | reply | 77.13 → 44.11 | 77.28 → 49.79 | Yes |
| reader → empty | reply | 77.13 → 26.75 | 77.28 → 26.89 | Yes |
| sender → tiny_sender | reply | 82.23 → 73.57 | 81.77 → 73.85 | Yes |
| sender → empty | reply | 82.23 → 26.75 | 81.77 → 26.89 | Yes |
| empty → cheap | hash | 45.57 → 35.64 | 45.55 → 35.68 | Yes |

Forward control drift was 1.54 µs for total, 1.56 µs for reply, 0.08 µs for hash.
Reverse control drift was 7.25 µs for total, 0.58 µs for reply, 0.03 µs for hash.

## What the detailed timers saw

| Order | Reader total | Free slot wait | Read issue | Read fence | Sender total | Initial data wait | Later data wait | Network slot wait | Submit | Group flush |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | 84.49 | 10.23 | 56.70 | 12.10 | 90.12 | 7.18 | 16.73 | 17.64 | 15.59 | 1.15 |
| reverse | 84.74 | 10.62 | 56.14 | 12.39 | 89.84 | 6.64 | 16.03 | 19.05 | 15.73 | 1.19 |

All columns after order are means in µs. Timers include instrumentation overhead. The longest sender and its reader may be on a different chip from the last receiver.

Forward real and instrumented total medians were 186.24 and 202.39 µs.
Reverse real and instrumented total medians were 186.48 and 198.3 µs.

## Does the number of transactions matter?

A second forward/reverse experiment uses the reply interval with packing disabled. All timings are medians in µs. Each compared pair holds data volume fixed. The read tests modify locality and the network tests change the number of complete messages or where the data goes.

| Test | Fixed payload across mesh | Forward (µs) | Reverse (µs) |
|---|---:|---:|---:|
| Remote replies, 21,019 tiny packets → 5,953 merged packets | 1,345,216 B | 73.84 → 36.45 | 73.64 → 36.68 |
| Real-sized replies, remote transport → local on-chip writes | 76,171,840 B remote payload redirected | 82.03 → 49.00 | 82.01 → 48.95 |
| Contiguous reads, 245,760 individual → 21,699 bulk requests | 78,643,200 B | 63.71 → 40.22 | 63.43 → 39.87 |

The small-packet test combines all remote data packets of a given list and wave into one, with unchanged total data per destination. It reduces the number of headers, route submissions, credit checks and packet transfers together. The redirect test replaces network sends with writes to a disjoint region for each destination on the source chip, retaining remote completion signals. It changes the distribution of memory writes and removes the network adapters along with the links. The read test selects the original page of each group of up to 13 rows and reads a contiguous prefix from it. Both contiguous variants use exactly the same addresses. They show a cost per request under favorable locality. Real random rows generally cannot be combined this way.

The hardware read counters saw 246,784 requests and 1,273,856 returned 64-byte words in each sampled replay. That matches 245,760 reads of 320 B and 1,024 request lists of 2,816 B. Across the mesh the sender recorded 21,019 remote data packets per replay. That is 76,171,840 B before headers. The 64 B short-packet test cuts the data by 98.2% while retaining the packet count.

## Reproduction

Use the [fixture instructions](README.md) and [trace shell function](TRACE.md) with a clean worktree and local virtual environment. Initialize the page fixtures before taking the device lock. Run one test at a time. Retain the revision as the first line and the wrapper exit code as the last line of each log.

```bash
export HF_HUB_OFFLINE=1 ENGRAM51_RUN=1 ENGRAM51_PAGES=1 ENGRAM51_TRACE=1 ENGRAM51_PROBE=1 ENGRAM51_METHOD=direct_flow
unset ENGRAM51_TIMELINE ENGRAM51_SENDERS TT_METAL_DEVICE_PROFILER
ENGRAM51_STALLS=forward run_engram_trace >forward.log 2>&1
ENGRAM51_STALLS=reverse run_engram_trace >reverse.log 2>&1
python "$T/stall_report.py" forward.log reverse.log >stalls.json
```

The [sample file](results/stalls.json) includes all replay durations in µs. The critical stage means select the longest total per replay and list token ID exchange, hash, request, time to first reply wave, time from first to final reply wave and packing tail in order. Detailed wait samples select the sender with the longest local interval after its first queue wait and the reader paired to it. Their spans overlap and cannot be summed. In each process we sample six replays, checking all 256 pairs account for exactly 245,760 rows per replay.

- Reader fields in µs are elapsed, waiting for reusable slots, issuing reads, waiting at read fences.
- Sender fields in µs are elapsed, initial wait for data, remaining data waits, waiting for network slots, submitting packets, final group flushes. The slot and submit intervals include timer overhead. Other routing, loop, control and completion work remains in elapsed.
- Counter fields are reader requests, reader returned words, sender nonposted writes and sender nonposted data words. Mesh totals also include logical row count, number of requester lists and remote data packet count, in the order in [the reducer](stall_report.py).

The follow-up runs use the same command with ENGRAM51_STALLS=follow and ENGRAM51_STALLS=back. Use the reducer on follow.log and back.log to reproduce results/stall_counts.json. The full arrays preserve per-trial medians, maxima across chips per replay and individual wait samples. The forward and reverse runs used aff66de6848 and the follow-up used 05796605aa6. Production code did not change.

## Validation notes

The earlier 4cc23040b1a attempt failed to compile a diagnostic conditional with misleading indentation. It was excluded and braces were added before either order was run. Native Release build with warnings-as-errors disabled completed in 350 seconds. The installed and built bindings shared build ID 09a43c17157684a90193755eddaf37aaac2acb31 and loaded the same worktree's runtime. The build and fixture logs reported deprecated headers, a nanobind version check, a missing compiler ASM file, Tracy conversion and unchecked read warnings, Emscripten pthread memory growth, a uv version difference, disabled Numba TBB support and a model-type warning. Runtime diagnostics included two active routing planes, unused kernel variables and SWIG deprecations. Three offline tests passed. The whole-tree model import hook was excluded and checked separately. It still reports unrelated imports in test_expert_x_pieces.py and test_moe_block_models.py.

The real segment runs at 440f690ecfb used ENGRAM51_STALLS=real,whole,seven,four,real and ENGRAM51_STALLS=real,four,seven,whole,real. Reduce segments.log and inverted.log together. Run `python "$T/stall_counts.py"` against the same prepared fixtures to count row payloads and packets. Some startup logs reported 1,343 MHz against 1,350 MHz nominal. If sustained, that would shift absolute times by about 0.5%. Within each process all variants use the same clock conversion.
