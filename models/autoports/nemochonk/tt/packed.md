# Cold mixed schedules and packing

At 07:14 UTC the estimate for the CPU timing analysis was 0.10 agent h.
At 07:18 UTC the four-prompt prototype estimate was 0.7–1.2 agent h
including device iterations and scheduled checks.

## Measurements

The following timings come from all three B16 T128 repeats and both
single long repeats in 1797576757 at 22288b161d. The clients used a
shared start barrier and every B16 request produced 128 streaming
events. Maximum event gap is measured from one event until the next
within a single response, over all users and repeats.

| Input | TTFT min/median/max, s | Maximum event gap, s | Wall, s | Decode launches | Extra inactive lane slots |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.092 / 1.258 / 1.308 | 1.208 | 5.109 | 127 per repeat | 0 |
| 4096 | 0.762 / 6.511 / 12.348 | 0.794 | 16.134 | 142 | 70 |
| 32768 | 6.550 / 56.322 / 107.107 | 0.949 | 110.181 | 247 | 560 |

For T128, the scheduler delivered groups of 4+12, 1+15 and 1+15.
The two prefill calls spent a mean 1.188 s in the generator, including
waiting for final logits. They spent 66 ms outside before starting
the first decode. Mean full occupancy dispatch spacing was 29.94 ms,
median 30.12 ms, and median event spacing 30.06 ms. The B16 stream
stays full through all 127 decode launches. Scheduling a turn between
the groups would advance as few as one request and insert a costly
tail. A shorter group of 12 or 15 still takes nearly a second.

The stock plugin interleaves at most two prefill steps followed by a
decode turn. For T4096, each subsequent user costs two chunks and
adds one decode turn. For T32768, 16 chunks overlap with eight
decode turns. All 16 users share just seven decode launches at the
longest length. Median B16 dispatch spacing across six intervening
intervals is 30.72 ms. Dispatch spacing under asynchronous TT execution
can include pending work from either phase. For example, the adapter
logs show 85.93 s in decode-to-prefill intervals because decode is
queued behind two outstanding prompt chunks. The 19.52 s spent in
prefill calls understates prompt cost by the same mechanism.

Using 16 times a single serial B1 prefill call plus 127 times median
full-occupancy spacing predicts about 15.53 s at T4096 and 106.8 s at
T32768. The residuals of 0.60 and 3.38 s include scheduling,
fragmentation, queue transitions, different expert sets and host
costs. This is a rough comparison against uninterrupted full B16
decode. No matched device-only trace was available for these exact
routes. An isolated benchmark with its own routes reported 31.45 ms
and 32.80 ms for the corresponding B16 feedback kernels, both longer
than the measured full occupancy dispatch spacing. Retain the two-to-one
policy. Removing interleaving risks leaving the first stream waiting
for the other 15 prefills, over 96 s for long prompts.

## Four-lane implementation

On a server with at least four lanes, automatic packing uses
`--pack-prefill 4` with a 96,000,000-byte trace reserve. The original
B16 server had only 17,588,224 bytes of trace space remaining within
its 64,000,000-byte reserve. Use `--pack-prefill 0` to run a control.
Short requests of 5–128 tokens with zero
starting positions and a final row are eligible. Tiny standalone
prompts, prefix-enabled sessions, partial prefills, continuations,
longer requests and groups of one or two retain the existing path.

Four independent 128-row segments share the original 512-row
embedding, dense and MoE programs. All GDP and DSA programs run as
four independent 128-row segments with disjoint residual rows. Their
logical offsets are zero and their state slots and page tables remain
separate. The four heads read the exact final valid residual row of
their segment. One prompt trace covers the group and the generator
takes the ordinary asynchronous TP4 snapshots on CQ0. Test via
`tt.check_packed` before any serving trial. Validate all logits,
the byte representation of all caches on all ranks, and selected
IDs, normalized inputs, update and residual in the first and last
expert layer. Passing the layer probes alone is insufficient to
enable this path by default.

A single contiguous T2048 prompt takes about 352 ms. Independent
attention, recurrent work and final rows make saving the entire
836 ms difference unlikely. Extrapolating 1797577323 synchronized
parts gives about 274 ms of GDP, 60 ms of DSA and 15 ms of heads
for sixteen individual prompts. A single 2048-row E pass costs
about 225 ms in that run. Grouping four at a time and allowing
for one to three leftover prompts suggests about 0.72–0.92 s
of short prefill work, a wall target of 4.64–4.84 s including
decode. These are estimates.

## First device check and three-user tail

At 07:29 UTC, job 1797578885 on 6f494d7e47 compared all three
replays of the four-lane path with four serial prefill calls. Median
time fell from 299.88 to 188.09 ms at T128. At lengths 127, 5, 33 and
83 it fell from 282.37 to 174.35 ms. The final logits, cache bytes on
every rank, and first and last E probes at full length matched. The
B4 capture occupied 61,038,592 bytes per chip. Initial implementation
and checks took 0.19 agent h including queue time.

At 07:38 UTC the estimate for three active lanes in the same trace was
0.12 agent h. The fourth metadata page declares zero valid tokens.
Its page table points only to reserved page zero. The last-token head
selects an in-bounds dummy row and its output stays on the device.
The test leaves physical slot zero idle with a previously written
state, and checks all cache bytes after both full and ragged inputs.
A three-request group could save 34–48 ms against three 74 ms serial
prompts. Two 74 ms serial prompts cost less than one 174–188 ms trace,
so groups of two keep the serial path. Prefix caching continues to
use the original snapshot-aware serial path.

A schedule simulation using the measured median bucket dispatch
spacing and single-user prompt times reproduced 142/247 launches
and 70/560 extra lane slots for T4096/T32768. Changing the current
two-to-one interleave to four-to-one saves about 0.13/0.98 s but
doubles peak stalls. One-to-one costs about 0.25/0.94 s before
additional transition overhead. Estimated maximum gaps approach
0.4 s at that setting. Queueing and route differences account for
a further 0.36/1.47 s of unexplained time in the baseline estimate.

## HTTP validation

The initial B16 attempt 1797580039 at b0e1f845ce failed before
serving. An eight-group MoE program requested static circular buffers
through address 966272 on a core with a live buffer at 964416.
The 32-group schedule had passed direct validation in 1797579854.
With that schedule and the same 133 KiB dispatch ring, 1797580439
at ea7ea5703b completed the B16 check. Both the packed and serial
paths use the same head, projection scratch and exchange buffers.
The four additional sets of logits, metadata and tables live in DRAM.

The `serving.check_packed` run compared 16 concurrent responses to
16 separate cold calls with the same inputs, once using temperature
1 and min-p 0.005 with distinct explicit seeds and again using greedy
sampling. All 4,096 output IDs matched. The two comparisons and
three B16 timing repeats each received one request then fifteen.
Every 15-request group exercised three sets of four and one set of
three. B1 used the ordinary unbatched prefill throughout. Each B16
repeat issued exactly 127 full decode launches. All samples stayed
on the device. No preemptions or replayed prompts were observed.

At the 128,000,000-byte diagnostic reservation, the final B16 trace
allocation was 68,853,760 bytes per chip. The allocator reported
1,338,292,224 DRAM bytes free there, with a largest free block of
166,640,000 bytes per bank. A 96,000,000-byte reserve provides
27.1 MB of trace headroom. The launcher selects 64,000,000 bytes
for serial service. Manual budgets below 96,000,000 bytes suppress
automatic packing. Explicit settings take precedence.

The tail implementation, launcher and 23 CPU tests used about
0.15 agent h through 07:57 UTC, including the allocation review.

Job 1797580830 at eb1be73f6c enabled the tiled index cache and
checked both group sizes, including the inactive fourth segment.
Each size and length mix passed three exact comparisons against
serial prefill. The B4 trace allocation was 61,366,272 bytes per chip.

| Token lengths | Serial median, ms | Packed median, ms |
| --- | ---: | ---: |
| 128, 128, 128, 128 | 277.23 | 158.63 |
| 127, 5, 33, 83 | 229.38 | 163.60 |
| 128, 128, 128 | 202.07 | 165.03 |
| 17, 61, 113 | 178.97 | 160.20 |

The serial control 1797581041 at 9050beef72 used the same 32-group
MoE schedule, B16 geometry, 128,000,000-byte trace arena, and
three 1+15 prompt splits. Both runs had 378 intervals between
successive full-batch decode launches. The builds differed in
experimental kernels, so the comparison reflects two snapshots.
B1 had no packed groups in either case. Its mean first-token times
were 84.9 ms in the control and 78.7 ms in the packed server.

| B16, 128 in and 128 out | Serial | Four-lane |
| --- | ---: | ---: |
| Mean TTFT, s | 1.078 | 0.752 |
| Mean wall time, s | 4.972 | 4.631 |
| Wall throughput, tokens/s | 411.94 | 442.25 |
| Decode throughput, tokens/s | 416.52 | 447.84 |
| Mean interval between full launches, ms | 29.916 | 29.916 |
| Maximum stream gap, s | 1.102 | 0.767 |
| Mean time in generator prefill calls, s | 1.078 | 0.701 |
| Trace bytes per chip | 49,455,104 | 68,853,760 |
| DRAM free per chip, bytes | 1,340,532,736 | 1,338,292,224 |

The extra trace occupies 19,398,656 bytes per chip. The additional
DRAM workspace at a matched reserve is 2,240,512 bytes per chip.

Across the two HTTP runs the 16 prompts were identical for each
sampling policy. For each policy all 2,048 IDs agreed in all four
streams, covering the serial and concurrent control and both streams
on the packed server.

## Sixteen-lane experiment

At 12:20 UTC estimate 0.25 agent h for an opt-in width-16 path and
paired checks. Across jobs 1797587191, 1797587615, 1797590112,
1797594189 and 1797594523, fourteen B16 T128 arrival waves had ten
1+15 splits, two 2+14, one 3+13 and one 4+12. No delay is needed to
assemble an eligible group on twelve of those waves.

The four width-4 groups for 15 requests in 1797594523 took ~573 ms.
In 1797596132 the T128 M, DSA and head programs totaled ~20.6 ms
including per-layer fences. A single T2048 share of embedding,
dense and experts was ~209 ms. Retaining independent per-user mixers
and heads gives ~497–535 ms allowing for synchronization costs, saving
~38–76 ms per eligible wave. The estimated reduction in mean TTFT
over all 14 waves is ~30–61 ms, after weighting by the users in the
second call. The delay before the first user's next decode can fall
by the whole saving. The ~23.45 ms cost per full decode step remains.
Width eight needs a new 1024-row binding for a smaller potential
saving, ~16 ms on two width-4 groups totaling ~286 ms.

The B16 trace set without packing used 50,896,896 bytes. With width
four it used 70,950,912. Repeating even the shared programs four
times would add ~80 MB for width 16. A slope of ~3.4 MB per extra
lane instead predicts ~61 MB. Reserve 160 MB per chip for the trial,
including both packed traces. Keep the short serial and four-lane
paths available when the scheduler supplies fewer than 14 requests.

Implementation and CPU checks took 0.10 agent h through 12:26 UTC.
Use `tt.check_packed` with `--pack-prefill 16` to compare width 16
against serial and four-lane paths with a single resident model.
Then use `serving.check_packed` with the same switch for HTTP.
Both accept the short reference directory as their positional argument
and `--cache` for the packed weights. The HTTP check verifies each
arrival pattern and requires a large trace for both greedy and seeded
tests. It keeps separate evidence for any fragmented waves. Of 51 CPU
checks, all passed with TT and vLLM imports blocked. Device timing
and exact equivalence remain to be verified.

At 12:40 UTC, job 1797597506 on b0c4755119 used 138,518,528 trace
bytes per chip, leaving 21,520,384 bytes. All checks reported zero
differences, including every logit, state and cache, and the first and
last expert observations for full-length prompts. Times below are
two-trial medians with the same model resident, in ms.

| Requests | Serial | Four lanes | Sixteen lanes |
| --- | ---: | ---: | ---: |
| 16 × 128 | 987.60 | 574.96 | 461.75 |
| 15 × 128 | 925.48 | 572.51 | 459.94 |
| 14 × 128 | 867.15 | 555.45 | 459.14 |
| 14 × 5–127 | 735.88 | 525.85 | 460.57 |

### Eight-lane experiment

At 12:46 UTC estimate 0.09 agent h. In job 1797597506, width 16
removed ~113 ms from four groups of four. Of the 460 ms remaining,
the latest T2048 input, dense and expert kernels cost about 209 ms.
Half the independent per-lane work plus the estimated T1024 programs
gives ~235–250 ms at eight lanes. Two four-lane groups took 286 ms.
Trial at six to eight rows against width four in the same process.
Width eight retains the four-lane fallback and adds a projected
36 MB on top of ~71 MB on B16. Reserve 128 MB, or 160 MB with
4096-row prompts. Width sixteen remains an independent opt-in.
No changes to KV budgets, admission delays or serial prompt buckets.

At 12:47 UTC this took 0.03 agent h through 56 CPU checks.
Use `--pack-prefill 8` with `tt.check_packed`, then
`serving.check_packed`. The HTTP probe keeps the full sixteen-user
memory budget and adds B8 between B1 and B16.

## Default geometry for BF16 service

Estimate 0.06 agent h to gate wider packing and 4096-row traces by
actual KV precision, context, admission and trace budget. The target
budget with both traces is 192 MB per chip. Job 1797598608 left
548,235,264 bytes of DRAM with the largest BF16 pool, 4096-row traces,
no packing and a 144 MB arena. Increasing the arena by 48 MB and
adding ~5 MB of private logits for packing still leaves ~495 MB there.

HTTP 1797598935 exercised B1 and B16 on the 526,336-token pool with
T2048 and a 160 MB arena. Three independent B16 timing waves split
into groups of 1 and 15. All 4096 generated token IDs for concurrent
greedy and seeded requests matched serial controls. Trace usage was
137,994,240 of 160,038,912 bytes, with 1,488,971,776 bytes of DRAM
free per chip. B1 mean TTFT was 64.83 ms. B16 measured 511.06 ms
and 591.1 t/s wall, versus 618.03 ms and 574.2 t/s on the prior
width-four HTTP run 1797598201. These ran on separate revisions.

At 13:08 UTC launcher and probe updates took ~0.06 agent h through
62 CPU checks. To check the combined geometry run
`serving.check_packed` with `--pack-prefill 16 --prefill-4096 --chunk 4096`.
The standard `serving.spec_sweep` selects these settings automatically.
Pass `--pack-prefill 4 --no-prefill-4096 --chunk 2048` for the earlier
four-lane configuration. The 1M profile continues with no packing,
a 64 MB trace arena and 2,048-token scheduler slices.

Width eight passed the offline check in 1797600373. The serial and
width-four controls had zero differing logits, cache or state entries
against width eight on all four groups. The B8 trace used 102,924,288
of 128,057,344 bytes per chip. Medians below include two trials.
This option remains outside automatic launch settings.

| Active requests | Four lanes, ms | Eight lanes, ms |
| --- | ---: | ---: |
| 8 × 128 | 286.33 | 255.85 |
| 7 × 128 | 284.79 | 246.64 |
| 6 × 128 | 267.78 | 246.69 |
| 6 ragged | 259.00 | 248.47 |

The width-eight HTTP check 1797602621 used a B16-capable server
with the T2048 physical maximum, a 2048-token scheduler slice and
128 MB reserved for traces. The packed cold kernel itself covers
8 × 128 = 1024 rows. Captured traces used 107454464 bytes per chip.
Both greedy and seeded requests arrived in groups of one and seven.
All generated IDs matched solo. Mean cold TTFT was 286.8 ms with
eight users and 567.2 ms with sixteen users. This was a T2048 run.
The independent width-sixteen HTTP check 1797600512 used T4096.
Width eight stays opt-in.

## Segmented GDP probe

Estimate 0.25–0.35 agent h, actual 0.09 to CPU tests, pending device
validation. In 1797609147 five T128 × B16 packed generator calls took
440.21, 441.47, 440.17, 440.00 and 463.24 ms. They already share dense
and expert work. Each GDP sublayer still ran sixteen separate times.
In 1797607711 and 1797608622 the T128 synchronized GDP totals were
16.43 and 16.17 ms per user. Subtracting the mean synchronized excess
of 76–96 µs per program gives a rough 209–224 ms on this part of the
packed path. Reading 986 MB of GDP weights per user at 512 GB/s takes
30.8 ms for all users, and useful FPU work takes 13.3 ms. T4096 GDP
costs 128–137 ms. Allowing for smaller streams suggests 68–76 ms
at T2048, a potential 135 ms gain at full occupancy.

`tt.check_packed --pack-prefill 16 --pack-gdp --trials 2` enables one
2048-row GDP program per layer. Compare `--mode 2899390185467` and
`--mode 5658840892669947` on the same packed and serial checks. It
adds one replicated 128-byte table containing (state lane, valid rows)
per user. It retains all physical credit, ring and projection indices,
including the direct W1 path and three-slot scan. At each 128-row
boundary convolution starts with zero history and the scan consumes
the retained zero state. The final recurrent state and last three
valid history rows go to the selected slot. Empty segments consume
the whole fixed schedule without writing state. DSA retains the
independent T128 path, as does GDP on the four-user fallback.

Twelve generator tests passed. They include every length 1..128 with
zero, one and two empty segments, five or six preparer groups and
permuted slots. A temporary CPU mock compiled the scan writer with
both gate formats and checked state/history addresses, panel count,
and CB26 release across 74,304 segments including empty ones. The
device trial must still match serial logits, all cache bytes and
expert probes at shuffled slots, including the new ragged case.

## Mixed short and long requests

Estimate 0.10 agent h, actual 0.08 to 90 CPU test passes. The optional
`--pack-mixed` selects eligible independent cold requests anywhere in
one scheduler step, in their original order. The compact page table is
indexed in the same order as the input and recurrent slot lists. The
serial prompt head has its own output buffer. During a mixed group
the scheduler order still governs the serial calls, sampling, all logits
readbacks and delivery. Drain every independent packed head before
reusing the trace. Prefix sharing stays off. Single-user workloads
cannot trigger this path. A long request, continuation, generated replay,
nonfinal row or input of at most four tokens is never in the short group.

On width sixteen, adding both `--pack-gdp --pack-mixed` lowers the
occupancy threshold from fourteen to nine. Use `--no-pack-gdp` or
`--no-pack-mixed` to retain the previous threshold. Two groups of four
plus one serial T128 cost about 345 ms, compared with the estimated
310 ms segmented cost. At thirteen rows the difference may reach
180 ms. Seven short requests, one long and eight short previously
used four four-lane groups, about 570 ms before the long request.
There is no evidence for a larger arrival window. In 1797609147
all five B16 waves reached width sixteen, with a mean 2.20 ms queue
time over 48 timed requests, 454.48 ms engine and 460.12 ms client
TTFT. First response spread was 0.41–0.66 ms within each timed wave.

CPU scheduling tests cover alternating longer inputs with permuted
slots, inactive suffixes, reuse of a narrower trace, generated replays,
continuations and unchanged serial results. C++ mock runs additionally
checked prepare reads, final history publication and scan CB counts,
including the direct W1 schedule's five preparer groups. The direct probe
`tt.check_packed --pack-prefill 16 --pack-gdp --pack-mixed --trials 2`
adds the 9–13 range and interleaved lengths up to 255, while preserving
the original examples, slot checks and assertions. In an HTTP sweep
the same pair of switches enables the optional paths.

## Narrow segmented GDP validation

At 17:00 UTC the estimate was 0.08 agent hours for the standalone
occupancy experiment. Through CPU checks the work took 0.05 hours.
Job 1797612997 used mode 5658840892669947 with one T2048 segmented GDP
program per layer. Its 16 by 128-token time was 326.00 ms against
562.89 ms for four width-four groups on the same reservation and
989.41 ms for independent prompts. The captured B16 traces used
96,509,952 bytes. The first four complete cases, including padding and
ragged lengths, matched logits, full cache bytes and sampled expert
layer observations. The last ragged case matched logits and state but
hit a test error. The serial expert observer trimmed every request to
the first request's length before comparison. It now takes each
request's own length, and all short-only cases check each expert
observation regardless of the second request's length.

Sharing GDP weights over four 128-row prompts instead of four separate
reads reduces the input bandwidth floor by about 5.8 ms per chip. The
corresponding eight-way saving is 13.5 ms. Using observed short
projection costs and the T2048 rate gives larger estimated wall
reductions of 25–35 ms over four requests and 58–75 ms over eight.
These remain projections until measured. The four-prompt trace uses
the 512-row panel path, while 8 and 16 stream 1024 and 2048 rows.
The width-four fallback inside a wider trace still uses independent GDP
programs for timing and exactness controls.

Run `tt.check_packed --pack-prefill 4 --pack-gdp --mode 5658840892669947
--trials 2` with short goldens and the usual weight cache, then repeat
at 8 and 16. Each width checks permuted active slots, unused slots,
full cache tensors, all logits, the complete lane metadata page on
all ranks and the first and last expert layer outputs, inputs, updates
and selected routes. The CPU test suite passed 105 checks. Isolated C++
checks also exercised 563,472 scan-writer segment schedules including
empty suffixes, all 128 valid lengths and both gate configurations.
The segmented path remains optional.
