# Narrow decode stripes

All experiments use compile-time options off by default. Times use the 1350 MHz clock,
512 GB/s DRAM per chip, 32 bytes per cycle per NoC endpoint and 64 cycles per full
HiFi4 tile product. The decoder probe checks every rank, every live row and trace replay.
A candidate must equal the current outputs bit for bit on the paired input tests.

## Parallel row groups, INK_STRIPE_ROWS

Estimate 0.22 agent h and 0.02 device h, starting 19:32:25 UTC. On 6b2e9b058a the
controlled MLP mix takes 201.1 µs at B16 and 35.2 µs at B1. Sixty-six percent of workers
are idle through that mix. Give 24 workers each rows 0–5, 6–10 and 11–15. Keep all
96-channel reduction trees untouched. Each group has the right source stripes in
CB6 from QKV, indexed by the same 16-row offsets. Replicate controller weights in CB15
during convolution. Inside each 3-worker column, exchange disjoint rows of CB7, then
each group sends complete tiles to 24 local consumers. Reuse the partition on visits
where a single QKV input feeds all 72 workers. At B8 use 3/3/2 rows. B1 through B4 keep
their current assignments.

Controller weights cost 2.304 µs per group, hence an extra 4.608 µs DRAM per controlled
MLP visit before overlap, 0.111 ms per decode. The combined per-chip fetch at B16
with retained stripes adds 16×9216 B for the new residual and 9×9216 B of parameters.
This gives a 7.36 µs DRAM floor. The busiest FPU runs 36 down and 12 up tiles, 2.28 µs.
Each sender goes from 72×6144 B to 24×6144 B plus at most 2×6×384 B of local exchange,
reducing the final distribution injection bound from 10.24 µs to 3.52 µs. The
projection and barrier work still repeats in each group. The ideal time saving for
the variable row work is (201.1 − 35.2)×10/15 = 110.6 µs per controlled visit. Expect
55–85 µs saved after synchronization, repeated controller projections, extra face
writes and memory contention, or 1.32–2.04 ms across 24 controlled visits before the
plain visits. No L1 allocation change.

## Measuring the narrow path

Estimate 0.025 agent h plus one extra profiled invocation per trial. The optional
decoder probe flag `--stripe-profile` records timestamps on all 72 writers of rank zero.
It reruns the unchanged input after each timed check and compares outputs to that check.
Use word indices 672–687 and 688–703 in CB42, outside router and whole-layer marks.
For each phase take the latest timestamp across the participating workers. Keys 1–5
are input fetch, products, distribution, softmax and weighted mixing, and exchange
of the mixed norms. Keys 6–11 are normalization and BF16 decomposition, tile delivery,
down projection, partial delivery, reduction plus up projection and application, and
output norm exchange. Keys 12–15 are final normalization, output sends, release and
last reads. Timing deltas along this path include any skew accumulated by the workers.

f5ecc35682c passed offline PACK, BRISC and NCRISC checks. Elapsed 0.044 h including
time waiting on the commit lock. Only the opt-in replay passes stripe instrumentation
to the writer. The ordinary probe and its exact comparisons are unchanged.

## Single-row gate and packet scheduling

Estimate 0.08 agent h and 0.015 device h. The first exact SFPU gate experiment at
46834662622 saved 78.10 µs per visit at B16 but lost 1.85 µs at B1, medians over five
visits. At B1 the top two tile faces need one of eight 32-lane SFPU iterations each.
INK_CTRL_SHORT skips 84 iterations over six tiles, saving 3.11 µs at 50 instructions
per iteration before control overhead. Apply it only with INK_CTRL_SFPU.

INK_CTRL_PACKET sets the coordinate and transfer length once for each of the four
down workers receiving a paired stripe. At B1 the 48 individual transfers are
still required but 44 command register setups disappear per sender. At B16 three
whole tiles share one setup. Expect a saving of 0.5–1 µs at B1 in this stage,
whose uncorrected B1 time was 0.91 µs at dbc1cd8afc8. INK_CTRL_PULL moves the
partial-tile distribution loop from 8 producers to 24 consumers. At B1 the longest
command sequence falls from 96 writes to 32 reads. At B16 the maximum injected
payload remains 96 KiB per producer, but each consumer can submit requests
independently and each producer issues only semaphore increments. The older
producer-push path cost 3.13 µs in the B1 uncorrected probe and 6.08 µs for
corrected B16 in the wide v23 MLP at 32a3c87bc3. Expect 1–2 µs saved each time.
CB16 stays reserved until every partial read is complete, using the existing
output RMS exchange to establish completion. No additional L1 or DRAM is required.

### First runs

ac317cf13d6 passed all **30** whole-layer comparisons on visits 0/5/18/23/41/47
and B1/2/4/8/16. The paired baseline includes dual softmax, both SFPU options,
retained inputs, shared coefficients, corrected activations, LOW_REL and SITU.
Time spent through the parallel-row commit was 0.06 agent h. Device time 0.0127 h.
Median visit savings at B8/16 were 27.19/45.84 µs. The B16 controlled visits saved
42.46, 53.08 and 49.23 µs. This is below the initial 55–85 µs estimate, made before
the separate SFPU change removed much of the per-row compute. Plain B16 visits
saved 149.03, 26.50 and 33.06 µs. At B1/2/4 the assignment is unchanged and median
variation was −1.06/−3.16/−2.83 µs. Use the option only for B8/16.

6ab2e8aa291, 0.0052 device h, 0.06 agent h including offline evaluation and hooks.
The measured baseline adds pulled activations, fast release and MoE normalization,
and uses the RVV gate. Both extra profiled replays exactly matched normal runs
on visit 18. Latest worker to latest worker, µs, one capture.

| B | Branch | Fetch | Products | First exchange | Mix | Norm exchange | Normalize | Pair send | Down | Return | Reduce/up/gate | Norm exchange | Finish | Send | Release and reads | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | QKV | 7.52 | 1.16 | 1.96 | 2.39 | 1.96 | 1.56 | 3.53 | 8.02 | 6.76 | 5.06 | 1.97 | 1.14 | 0.02 | 2.58 | 45.60 |
| 1 | MLP | 0.62 | 1.42 | 1.83 | 2.59 | 1.97 | 1.52 | 3.29 | 1.92 | 6.74 | 4.97 | 1.97 | 1.10 | 0.02 | 2.68 | 32.62 |
| 16 | QKV | 19.99 | 17.13 | 2.08 | 17.55 | 1.99 | 16.82 | 5.17 | 1.93 | 6.17 | 65.11 | 1.95 | 9.51 | 27.89 | 1.42 | 194.70 |
| 16 | MLP | 1.85 | 21.25 | 1.92 | 19.15 | 1.98 | 16.79 | 5.84 | 1.92 | 5.38 | 64.86 | 1.97 | 9.49 | 31.01 | 1.39 | 184.78 |

The first combined SHORT/PACKET/PULL candidate failed the B1 residual bound with
relative L2 0.67218. The one-slot SFPU branch left half the first row untouched.
The Blackhole `ckernel_sfpu_binary_bcast.h` layout puts four rows and eight columns
in each slot. Two slots cover all 16 columns of those four rows. Change SHORT to
use two iterations per top face through four rows. This saves 72 iterations per
half-branch invocation, or 2.67 µs at the simple instruction estimate. Correctness
and performance still need device verification.

## Hiding controller reads and balancing distribution

Estimate 0.15 agent h and 0.03 device h. The B1 QKV down critical path is 8.02 µs,
well above the 36×64/1350 = 1.71 µs arithmetic floor. B16 QKV and both MLP down
paths are within 0.23 µs of this floor. Issue all 36 QKV controller down tiles
before starting the up tiles on those workers (INK_CTRL_STAGE). This lets the
reads compete with QKV at issue instead of making the final six-tile reads wait
behind the QKV stream. Potential gain about 6.1 µs. The 3.54 MB of controller reads
and 10.32 MB of QKV projection reads already impose a 27.07 µs combined DRAM floor.
A sub-20 µs front would move some critical time into the projection.

INK_STRIPE_SHARE fetches each B1 residual once across QKV branches. For 5–7
inputs this removes 90–126 KiB of reads on bank zero. At 64 GB/s for the bank the
traffic reduction corresponds to 1.44–2.02 µs. Add one local exchange, at most
2304 B per worker plus a two-peer barrier, to the 7.52 µs fetch stage. At the MLP
mix existing retained stripes already give 0.62 µs, so no analogous change there.

INK_STRIPE_TREE sends 24 residual partials per worker, then each producer signals
four leaders who each release five other workers. For each of the three B1 gathers
this reduces 576 atomics to 116. The 64-byte partials need 0.036 µs injection per
sender, while the observed exchange takes ~1.95 µs per gather. Expect to save
0.4–0.8 µs each. Use the same release pattern for down-tile reads.

INK_STRIPE_MIRROR reuses the second 6144 bytes of CB7 for one copy of each matching
Q stripe on the K and V producers. The Q/K/V producer fan-outs 52/9/11 become
26/24/24 including the extra copies. At B16 on the controlled front, the final
distribution took 27.89 µs. The worst injection bound falls from 7.40 µs to
3.70 µs, and each target can receive one 6144-byte burst per source. Expect
6–12 µs saved. No DRAM or L1 allocation change.

8927c98e46f passed the combined native PACK, MATH, reader and writer builds including
the controller pull and profiled paths. No whole-vector spills in PACK. A host
coverage check instantiated the partition for 1/2/4/8/16 rows, a shared input or
three branches, and front or MLP stages. All active rows appeared once per branch.
Each of the 72 mirrored distribution targets receives 24 distinct stripes from
the expected source branch. Approximately 0.12 agent h to design, compile and
check these options, including hook and lock waits.

The probe now accepts repeated `--compare` groups. Each uses the complete original
validation, timed replays and exact comparison to the same baseline, with
optional extra profile runs. This saves a checkpoint load per additional variant.
Offline argument tests cover zero, one and two option groups.

## Overlap reads with products and pull complete B1 stripes

Estimate 0.09 agent h and 0.02 device h. At 6ab2e8aa291, B16 front input fetch
plus products took 37.12 µs. INK_STRIPE_PIPE publishes the first eight rows
(30,720 bytes, exactly five CB6 pages) before issuing the next eight. Keep the
11-page bank, with one final pop and a cumulative wait and address mailbox on
all three compute RISCs. Half the product time is 8.56 µs of possible overlap
at equal cost per row. Expect 5–8 µs after the extra read barrier and any
additional contention. Apply this only to complete 16-row multi-block groups.

Each B1 receiver pulls two 192-byte pieces per stripe. INK_STRIPE_LINEAR changes
CB2 to hold complete 384-byte stripes and updates the CB2-to-CB0 RVV copy.
Transfer bytes and face order at projection are unchanged. This cuts issue
count from 48 to 24 on each receiver. The useful receive bound is 0.21 µs on
the 1.56/1.53 µs QKV/MLP paths. Expect 0.4–0.7 µs per branch, 38–67 µs
per decode step across all 48 visits.

2af2f382c8e passed full offline PACK, reader, writer and MATH builds. PACK had
no whole-vector register spills. Agent time 0.05 h including the build and hooks.
The 6801132df88 whole-graph trial with row groups and several other changes averaged
46.29/34.63 µs per controlled B1 visit, 169.96/85.90 µs per controlled B16 visit
for front/MLP at 32K. This trial omitted both new options.

## 8×32 controller down projection, INK_CTRL_TINY

Estimate 0.12 agent h and 0.02 device h. At B1 through B4 keep the exact same
HiFi4 K order, allocating rows 0–3 to the high part and 4–7 to its correction.
Use 36 BF16 input tiles in CB9 and a single FP32 output tile in CB52. This saves
53 KiB per worker after accounting for CB52. Restore 32×32 operand and pack
geometry before the up projection. No extra DRAM. The down FPU floor falls
from 1.71 to 0.43 µs, subject to operand reconfiguration. Send one 1536-byte
burst to each down worker and pull one 1024-byte tile per producer. This reduces
the producer pair issue count from 48 to 4, consumer partial reads from 32 to 8,
while increasing the B1 partial injection floor from 0.14 to 0.57 µs. Aim to
save 1–3 µs per controlled branch beyond the earlier packet and pull options.

At e384a88e3e5 the native PACK, MATH, UNPACK, reader and writer builds passed.
No whole-vector PACK spills. Host tests of the compact layout passed for B1/2/4.
Agent time 0.063 h including hooks. On QB2, log e384a88e3e-1797624645, all
60 comparisons were exact at visits 18/23/41/0/47, B1 and B16 (0.025 device h).
The next table reports medians over the first three visits in µs. Each row
adds to the previous one. Front and MLP are phase times from a profiled replay.
Saved is the median of full-visit differences in the ordinary timed replays.

| Additional flags | B1 front | MLP | Saved | B16 front | MLP | Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline with dual coeff, low rel, SITU, norm, retained stripes, pull, fast release | 45.65 | 32.69 | 0 | 205.58 | 184.91 | 0 |
| SFPU, stream, short | 43.71 | 31.16 | 5.31 | 165.20 | 143.75 | 76.55 |
| packet, pull partials | 38.90 | 24.79 | 14.23 | 162.25 | 141.09 | 84.88 |
| rows, mirror, pipe | 39.21 | 24.95 | 16.44 | 155.52 | 78.66 | 150.31 |
| tree | 38.78 | 24.11 | 21.33 | 156.17 | 79.05 | 153.69 |
| stage, share, linear | 37.55 | 23.74 | 21.57 | 157.38 | 79.01 | 149.90 |
| tiny | 36.65 | 22.41 | 22.89 | 157.53 | 78.76 | 152.87 |

B1 front pair send and return fell from 3.56/6.78 µs to 1.90/1.90 µs
with packet and pull and 1.46/1.37 µs with tiny. B1 MLP down took 1.43 µs
against 0.43 µs of math. At B16 the MLP up and gates took 12.50 µs vs 64.87
previously. QKV send fell from 27.74 to 25.06 µs. B16 still pays for three
separate fronts. A shape sweep in e384a88e3e-1797624898 without stripe pull,
fast release or linear passed all 30 comparisons for B1/2/4/8/16 at
visits 18/23/41/0/5/47 (0.0146 device h). Median full-visit savings at
18/23/41 were 27.48/32.71/28.77/86.43/154.78 µs respectively.

## Split the first controller reads or prioritize the down projection

Estimate 0.14 agent h and 0.016 device h. The tiny B1 front exposed 11.71 µs
in the down stage, far above the 1.43 µs MLP down. All 3.54 MB of controller
weights take at least 6.91 µs at 512 GB/s. INK_CTRL_BALANCE uses 72 equal
48 KiB reads. The previous maximum was 96 KiB. Each of 24 down owners receives
two 24 KiB chunks from helpers, at least 1.14 µs per receiver at 43.2 GB/s.
Reuse the 48-tile controller bank. INK_CTRL_PRIORITY instead holds helpers
until down reads complete, to delay competing QKV traffic. Both target a
3–6 µs cut in the exposed front stage, possibly lost to QKV. Extra reader
marks in the optional profile measure the tradeoff.

17e95aa29d1 built offline for all five RISCs, with no whole-vector PACK spills.
Agent time 0.11 h including commit waits. Log 17e95aa29d-1797625385, B1 visits
18/23/41/29/30, 0.012 device h. All 10 comparisons and profiled replays exact.
Median latest read completion times from the start of the writer, in µs,
come from the extra reader marks at CB42 words 704–707.

| Read order | Down read | All controller reads | QKV | Down phase | Front | MLP | Visit saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage with all B1 options through tiny | 25.72 | 29.18 | 34.90 | 12.02 | 36.93 | 22.40 | 0 |
| Balance | 22.36 | 25.46 | 34.83 | 11.02 | 36.39 | 22.36 | 2.10 |
| Priority | 5.55 | 23.08 | 34.38 | 1.42 | 30.80 | 22.36 | 7.55 |

The balanced down read ends before forwarding, which is included in the
controller completion column. Priority brings the 1.77 MB down read to 5.55 µs
against 3.46 µs at peak. The delay moves partly to up and gates (3.48→7.17 µs).
With QKV at 34.38 µs there is little scope for additional front savings on
the critical path until QKV reads accelerate. Priority saved −1.35, 6.42, 9.24,
12.33 and 7.55 µs on full visits in the order above.

## Rotate full-tile pulls at B16

Estimate 0.11 agent h and 0.018 device h. At e384a88e3e5 the sends and row
exchange on controlled visits cost 25.02 µs QKV and 23.91 µs MLP after TREE.
Each worker receives 24×6144 bytes (3.41 µs at 43.2 GB/s). With row sharing,
the injection floor reaches 3.52 µs. INK_STRIPE_ROTATE assigns 24 consumers
to each group of 24 producers, including the mirrored Q stripes. A worker
pulls consecutive stripes starting at a distinct index in its group. The
matching order gives one request per producer in each round. The second
completion barrier protects both halves of CB7 until all reads complete.
INK_STRIPE_REVERSE flips the order, and INK_STRIPE_SPLIT_READS uses three
rounds of 2048-byte reads to shorten queue residence. No added DRAM or L1.
Aim to save 6–10 µs per stage after two barriers, i.e. 0.58–0.96 ms per B16
step of savings if removing 6–10 µs from each front and MLP on 48 visits.

## Forward activations by column, then by row

Estimate 0.12 agent h and 0.019 device h. The 3.52 µs bound above counts
injection only. On the row-major 9×8 worker grid, count one 6144-byte packet
along each directed horizontal link from source column to receiver column at
the source row and similarly along each vertical link at the receiver column.
Over all 24×24 transfers per group, the hottest horizontal link carries 105
packets in either direction, 14.93 µs at 43.2 GB/s. Rotation preserves this
load. For shared inputs, each worker x+9y already owns stripe (x+9y) mod 24.
Eight rows give distinct residues modulo 24, all congruent to x modulo 3.
All 24 stripes therefore reach each worker after one vertical broadcast and
two horizontal forwards to neighbors.

INK_STRIPE_COLUMNS makes eight unicast copies per column (maximum 28 packets
per link, 3.98 µs), then eight stripes to each of the next two columns
(maximum 24 packets per link, 3.41 µs), with two global barriers. A multicast
on translated contiguous columns, INK_STRIPE_COLUMN_CAST, can replace the
first bound by eight packets, 1.14 µs. INK_STRIPE_COLUMN_FAN also multicasts
the forwarded stripes when the two adjacent workers have contiguous coordinates.
Check both NoC directions with a host model of the exact 72×24 destinations.
The 24 distinct indices must appear once per consumer. Apply at B16 only to
shared fronts and MLP branches, using CB0 and CB7, unchanged DRAM and L1.
Aim to cut 12–15 µs from the current 24 µs in each of 48 MLP and 20 shared
QKV branches, saving 0.82–1.02 ms per step.

Rotation at 788b61c1b85 passed offline PACK, reader and writer checks, with
no whole-vector PACK spills. Host checks covered all four combinations of
direction and shared or separate inputs. Agent time 0.045 h, device time
0.0168 h. Log 788b61c1b8-1797626210, 18/18 exact at visits 18/23/41/0/5/47.
Forward, reverse and split reads increased median full times on 18/23/41 by
7.82/17.83/44.52 µs and on 0/5/47 by 12.67/7.61/52.15 µs. Controlled distribution
including both barriers took 24.60/27.50 µs front/MLP for forward pulls,
versus 27.59/26.59 µs originally and the 14.93 µs directed link floor. Reject
the direct pull schedules for deployment.

306095c5d15 passed the two-direction host checks plus offline PACK, writer and
reader builds with no whole-vector PACK spills. Agent time 0.052 h, device
time 0.0161 h. Log 306095c5d1-1797626534, 18/18 exact at the same B16 visits.
The unicast column relay won. Median controlled MLP delivery including row
exchange and both barriers fell from 26.55 to 11.98 µs vs 7.39 µs of link
time. The cast and fan variants took 12.81 and 16.90 µs. Unicast MLP times
fell from 79.92 to 65.42 µs on controlled visits and 42.57 to 28.36 µs on
plain visits. Median full-visit savings were 16.29 and 8.44 µs respectively.
The six full-time differences varied from −4.56 to 24.25 µs. The extrapolated
0.98 ms on 68 shared stages requires confirmation with a full decode replay.

## B16 state fetch, row products and separate projection transport

Estimate 0.16 agent h and 0.025 device h. Target the 25.5+17.6 µs median fetch
and product interval at e384a88e3e5 and the 25.0 µs separate QKV delivery.
INK_STRIPE_FETCH_ROWS reads each B16 controlled state once, with Q, K and V
workers taking every third row. Exchange 2688 bytes per row within the three
matching workers before pushing the first eight rows and again before the last
eight. Keep the three sets of branch parameters private. With seven active
states the DRAM floor including parameters falls from 6.21 to 2.18 µs.
The added NoC exchanges each have a 27-packet peak link at 2688 bytes per
packet, 1.68 µs. Target 4–7 µs through less DRAM contention and fewer small
read requests. INK_STRIPE_PRODUCT_ROWS shares each 64-byte query load between
two input rows without changing the accumulator order. At B16 with seven
states this saves 336 vector loads (21,504 bytes per worker), a quarter of
the load traffic for the products. Target 2–4 µs, plus a smaller MLP saving.

INK_STRIPE_QUERY_CAST issues one 6144-byte transfer per translated rectangle
to deliver Q, K and V directly. The measured grid has two rectangles per
projection, with 24 source stripes per rectangle. INK_STRIPE_QUERY_ROWS
first replicates each Q stripe along its column to six workers in CB2. Send
each of the two or three local stripes to the Q targets in that row during
K and V distribution. CB2 is available until CB47 is used for the experts.
A receiver takes 24 packets (3.41 µs at peak), with an extra three vertical
Q packets (0.43 µs) at the busiest receiver for the two-stage variant.
INK_STRIPE_KV_SEND can use direct unicast to the 9 K and 11 V workers, with
a 51-packet (7.25 µs) peak directed link. Target 8–12 µs saved per separate
QKV branch, no additional L1 or DRAM. A host model checked every projected
destination and all stripes on six physical layouts with column and row gaps.

INK_STRIPE_CLOCK with --stripe-profile adds PACK marks at CB42 words 708–721
and 724–737. Report adjacent differences for remaining products, first exchange,
coefficient broadcast, weighted sums, mixed norm exchange, normalization, down
and partial delivery, partial reduction, first and second up halves, gate
application, output norm exchange and final normalization. The ordinary replay
and timed builds have no additional marks.

3ba19a99988 passed the native reader, writer and PACK builds with no
whole-vector PACK spills, including direct and staged query transport.
CPU ownership checks passed for the 8+8 state exchange, one through five
blocks, paired rows and odd tails. Active preparation time about 0.11 h.
Awaiting device measurement with the unchanged strict replay checks.

## Wider vector operations for corrected B16 stripes

Estimate 0.09 agent h and 0.006 device h added to the next B16 comparison.
At e384a88e3e5 the controlled front spent 16.82 µs on the pair of normalized
inputs, 9.53 µs on the final activation and 23.25 µs on reduction, projection
and gates together. INK_STRIPE_WIDE_RNE keeps both 16-channel faces of a row
together in 32-lane RVV registers until the four 16-value stores. For these
three high/low outputs, this reduces the number of vector narrowing operations
per worker from 576 to 288. INK_STRIPE_WIDE_SUM processes two adjacent rows
of the same face at a time. Keep the four-way reduction order for each of
the two terms and handle the last row separately at odd counts. The 512
partial vector loads become 256. The lane work and payload bytes stay fixed,
so savings depend on issue and latency. Target 2–4 µs per controlled front
and 1–2 µs per controlled MLP.

Both naive widening of the scale vector and leaving it live through the
final activation loop produced register spills. Extracting the scalar bits
and rebuilding the scale in that loop removed them. A compiler barrier
defers the split stores until both rounds are complete. PACK builds with and
without the row, query and profile options have no whole-vector spills.
The CPU check compared exact BF16 high and low encodings, including halfway
values, plus physical face and tile offsets for 2/3/4/5/6/8/16 active rows
and odd reduction tails. Agent time 0.078 h through CPU validation. No device
claims for these options yet.

## Reduce the down projection once per face

Starting 21:36 UTC, estimate 0.15 agent h and 0.024 device h for two variants.
On 17e95aa29d1 the 32K B16 decoder spent approximately 8.5 ms per step in the
two residual mixes, gates and QKV projection, versus 1.16 ms of useful DRAM.
On e384a88e3e5 a controlled 16-row front took 4.27 µs returning partials and
23.25 µs reducing, projecting and applying the gates. Each of 24 workers read
32 KiB of FP32 partials and repeated the same 64-channel reduction. Each of the
eight producers served 96 KiB, a floor of 2.28 µs at 43.2 GB/s.

INK_CTRL_FACES assigns each top face to one of four reducers. Each takes its
four high and four low fragments in CB10. Preserve (0+1)+(2+3) for both terms
and decompose the corrected sum with the existing ties-to-even conversion.
Send each high and low face once to every consumer. INK_CTRL_BANDS splits
each face at eight rows across two reducers for eight workers. Both use the
first 8192 bytes of CB10 for the FP32 fragments and the next 4096 bytes for
the two complete BF16 tiles. PACK still owns CB14 even if the next MLP group
uses fewer rows. Only 16-row groups change. No added DRAM or allocation.

The first sends are 4 KiB per producer and at most 8 or 4 KiB received per
reducer. Each reducer sends 24 or 12 KiB and each consumer receives 4 KiB.
These stages give injection or receive floors of 0.19+0.57 or 0.095+0.28 µs
before synchronization and copying into CB14. Total NoC payload per group
falls from 768 to 128 KiB. Aim to save 4–7 µs per controlled front and per
16-row prompt mix. The 2048-row distributed four-chip path has 24 front
and eight MLP 16-row groups per worker over a visit. Across 24 controlled
visits, that predicts 3.1–5.4 ms, larger for replicated prompt mixes.

Also allow the shared row products, 32-lane conversions and paired partial
sums on wide kernels. The untiled MLP correction starts 96 BF16 entries
after the high term. Both fragment layouts passed a CPU check against the
unsplit reductions with all 24 destinations and exactly one write per lane.
The narrow, wide QKV, wide MLP and distributed variants passed all five
offline RISC builds with no whole-vector PACK spills. About 0.09 agent h
through these checks. Device measurements pending.

## Corrected normalization on the SFPU

Start 21:45 UTC. Estimate 0.12 agent h, 0.014 device h. On e384a88e3e5
the controller spent 16.82 µs normalizing two 16×96 inputs, each carrying
a high BF16 term and a BF16 residual. On 32a3c87bc3 the wide MLP took
16.78 µs there. For INK_CTRL_NORM retain the existing RMS reductions and
weighted FP32 mixtures. While storing those mixtures also write the six
upper FP32 half-tiles to the idle up-projection buffer, CB11. Put the two
RMS factors, replicated across columns, in the unused bottom faces of
the third and sixth tiles. An explicit FP32 operand loads three tiles
at a time. The SFPU scales and splits each of their upper halves before
the packer emits the full BF16 tiles to CB13. Lower faces become residuals,
including the two faces used for the scales. All CBs retain the same size.

Staging adds 16 KiB of vector stores or 0.76 µs at 16 bytes per clock.
Six tile loads and packs move 36 KiB. Their combined floor at 32 bytes
per clock is 0.85 µs before overlap. There are 96 SFPU groups of 32 values,
about 1.7 µs for 24 instructions each at 1350 MHz. Allowing for reduction,
unpack and synchronization, target 6–9 µs saved per full controller.
This would save 4.6–6.9 ms over 24 controlled visits of 2048 distributed
prompt rows or 0.14–0.22 ms per B16 decode step with a split MLP.

Blackhole RoundMode::Nearest aliases NearestAway in sfpi_lib.h. Use an
integer bias of 32767 plus the retained low bit on both high and residual
terms. CPU bit checks passed both terms and the physical layout for 6144
destinations including ties. Rebuilding the scale per tile in the wide RVV
path also avoided an LMUL8 spill when both options were compiled together.
The narrow, wide QKV, wide MLP and distributed builds passed all five
offline RISC builds with no whole-vector PACK spills. About 0.06 agent h
through the CPU checks. Strict device comparison remains pending.

## SFPU products for wide 16-row groups

Start 21:50 UTC. Estimate 0.16 agent h and 0.009 device h. The 32a3c87bc3
wide MLP spent 19 µs per controlled mix on the initial squared norms and
query dots at visits 18 and 23. INK_STRIPE_PLANES with INK_WIDE_PIPE
reads each state into six faces of 16 rows × 16 channels. The SFPU reads
six faces plus the query and performs the same six ordered FP32 FMAs per
lane for each product. Four copies of each query segment fill two 4×8
slots. The vector core retains the horizontal reductions with a shared
zero initializer. The last three CB6 pages hold the two mixed inputs and
the channel weights. CB11 alternates between the dot products, optional
normalization and the up projection. Buffer sizes and ownership stay fixed.

On seven states this turns 112 reads of 384 bytes into 672 reads of 64
bytes, with another 48 of 64 bytes for the two queries. At 25 issue cycles
per read, the estimate is 13.3 µs of reader work. Across 96 workers these
state and parameter requests total 4.46 MB or 8.7 µs of DRAM transfer.
The reader can fetch into the second bank while PACK consumes the first.
The 21 FP32 tile reads and seven writes have a combined 2.65 µs floor at
32 bytes per cycle. Six pairs of loads and FMAs plus two stores for each
of 56 SFPU groups take at least 1.08 µs. PACK must also read 14 KiB and
perform 224 horizontal sums. Target 6–10 µs savings per controller after
synchronization, about 4.6–7.7 ms per 2048 distributed prompt rows.

The query layout, all lane products, coefficient indexing, mixed-state
destinations, gamma and bounds passed CPU checks with two through five
current states and both prior modes. Wide QKV, wide MLP and distributed
kernels built on all five RISCs with and without the other SFPU stages
as applicable. MATH disassembly shows ordered SFPMAD pairs and PACK has
no whole-vector spills. About 0.10 agent h so far. Device timing and
strict comparisons pending.

## Final tiled activation on the SFPU

Start 21:55 UTC. Estimate 0.10 agent h and 0.007 device h. At e384a88e3e5
the 16-row controller took 9.53 µs for its final activation, with similar
cost at 32a3c87bc3 for wide QKV. INK_STRIPE_ACT applies to 16 tiled rows
with a low input plane. CB11 is free after the gate application. Fill the
upper faces of the first three tiles with the FP32 state and the lower
faces with shared channel weights. A fourth tile holds the row factors.
The SFPU preserves both FP32 multiplies, including the intermediate rounding,
and writes both ties-to-even BF16 terms to CB7 using an explicit 2048-byte
tile stride. No change to linear MLP output or narrower groups.

The 6528 bytes of state and parameter loads and
14336 bytes of stores have a floor near 1 µs at 16 bytes per clock.
Four tile loads and three packs add 22 KiB or 0.52 µs at 32 bytes per
clock. Estimate 0.9 µs for 48 SFPU groups before RMS reduction and setup.
Target a 3–5 µs gain per full front and 1.7–2.9 ms per 2048 distributed
prompt rows. CPU checks passed both layouts and both source positions.
All five RISCs built for wide, distributed and narrow kernels including
both normalization paths. No PACK whole-vector spills. About 0.05 agent h
through the offline checks. Strict measurements pending.

## Single-row mix and the 24-worker exchanges

Start 21:58 UTC. Estimate 0.09 agent h and 0.014 device h. At 17e95aa29d1
the B1 MLP took 22.36 µs. Its three 64-byte exchanges consumed 5.20 µs,
or 23% of the stage, and its dual softmax and weighted sums took 2.60 µs.
INK_STRIPE_LINE_CAST with INK_STRIPE_TREE sends one multicast per contiguous
physical row segment. Split at any row or column gap and retain single-worker
writes. Each receiver gets 1536 bytes, 0.036 µs at 43.2 GB/s. The 9-column
layout without holes takes 3–4 sends per worker per exchange instead of 24.
Also use the resulting four-leader completion tree when returning multiple
coefficient rows. Target 0.3–0.6 µs per exchange.

INK_STRIPE_TRIPLE shares the scalar factors across three independent vector
FMAs when mixing one controlled row. This changes 42 broadcasts to 14 at
seven states and retains the six sequential norm FMAs. Store product sums
with single-lane stores even when retained-stripe options are off. Target
0.3–0.6 µs for products and mixing together. INK_STRIPE_DOT4 uses paired
product rows and groups four independent horizontal reductions before the
scalar stores. With seven states over 16 rows there are 56 groups, eliminating
336 vector length changes and 168 redundant zero initializations. At one
cycle each the raw issue difference is 0.37 µs. The remaining gain depends
on overlapping the independent reductions. Target 1–2 µs per full mix.

Native PACK has four consecutive reductions at VL=16, followed by a single
switch to VL=1. CPU checks covered multicast ownership with column and row
gaps, all three 9-column and four 11-column groups, and both mixture orders.
Narrow single-row and multirow, wide and distributed variants passed five
RISC builds each without PACK whole-vector spills. About 0.05 agent h
through offline checks. Paired device comparisons pending.

## B16 replay and row-sharing synchronization

The 817b92a24a4 run started at 22:16 UTC after 40 minutes in the shared
queue. Log 817b92a24a-1797632181, 0.0074 device h. At visit 18, B16
INK_STRIPE_PRODUCT_ROWS passed the exact replay and comparison. The visit
went from 1060.39 to 1053.87 µs. PACK product time for the second half
of the front dropped from 8.55 to 6.47 µs. The split MLP went from 8.00
to 6.06 µs. On the baseline, combining down partials alone took 9.75 µs
of the front and 3.67 of the MLP. Applying the activated gates took 7.60
and 2.95 µs. This first visit is only a sample.

Adding INK_STRIPE_FETCH_ROWS failed the assertion comparing the repeated
trace to its first output. 4608 of 36864 entries differed with maximum
absolute error 0.07594 at row 14. The other candidates did not run.
The second set of relay increments on semaphore 2 could release a fast
QKV reader waiting for attention epoch one or two, before new projections
or K and V were visible. Use semaphore 7 for the second half. Its next
send requires products from all 24 workers of the receiving group, hence
completion of every relay on that group. The first half retains semaphore
1, which the front leader releases only after all 72 producers finish.
A host dependency check verified both orderings. The updated B16 decoder
passed three sets of five RISC builds and had no whole-vector PACK spills.
Estimate 0.06 agent h and 0.022 device h for correction and retest. About
0.04 agent h so far. Device retest pending.

Separately, a comparison of 817b92a24a4 and 18ecf1a5448 stripe sources
with the rest of the model fixed at 18ecf1a5448 checked builds without
the new diagnostic flags. All 25 sets of native instruction words matched
across B1 tiny, B16, wide QKV, wide MLP and distributed kernels. This
check used the five offline RISC builds per configuration.

## Diagnostic dense projection precision

Start 22:22 UTC. Estimate 0.18 agent h and 0.045 device h for the joint
prefill and decode path. The lane-separated QKV and top-eight experiments
motivate checking the attention output matrix and both controller matrices.
Use tt.controller.planes.configure(net, checkpoint, n) with 2, 4 or 8
passes on a diagnostic backbone before preparing any traces. A value of 1
leaves the original weights intact. No serving defaults change. In the
isolated decoder probe the option is --dense-planes.

For n=8 each within-cycle sum sees a single nonzero contraction lane. Both
the upper BF16 term and the BF16 residual multiply the same masked weights.
Keep both FP32 accumulators live across all passes. Decoder WO uses 8-tile
bursts on CB1, and wide WO retains the 192-tile matrix through the prompt.
At n=8 reduce wide CB0 to one complete 24×8 tile wave. The four controller
banks stay in branch order with 8 down shard streams and 24 pairs of up
streams per branch. Stream six tiles per pass chunk via CB15. The two up
halves accumulate all passes before the gate activation. Expanded banks
select the ordinary striped front, separate WO projection and TP reduction.
Disable early controller reads on these banks since blocking on CB15
before TP release would stall the consumers waiting on the residual.

Per rank, 24 WO banks of 3.54 MB plus 12 controller banks of 4.72 MB
add 990.9 MB at eight passes. For a 48-visit decode, the extra read payload
is 1.982 GB at B1 with one MLP group and 2.378 GB at B16 with three groups.
At 512 GB/s that adds 3.87 and 4.64 ms to the DRAM floors. These figures
exclude QKV, router and expert expansions. At 2048 prompt rows, the
replicated controller path adds 7 × 128 × 24 × 4.72 MB of reads and
the stationary WO adds 7 × 48 × 3.54 MB. The extra DRAM floor is 200 ms.
The busiest WO worker adds 7 × 64 × 2 × 24 tile products at each of 48
visits. The busiest down and up worker adds 7 × 128 × 48 products at each
of 24 visits. At 64 cycles per product and 1350 MHz these add 49 ms each
to the compute floors. Actual overlap and latency require measurements.

CPU checks with the checkpoint at physical layers 0, 6, 11, 17 and 23
covered each WO rank, all active down and up shards, and 2/4/8 passes.
Each contraction lane appears once, and summing the packed masks exactly
restores the BF16 source. The offline five-RISC builds cover 16-row and
tiny decode, wide QKV and MLP, and the separate wide WO projection. About
0.08 agent h through implementation and offline checks. Hardware pending.

## Wide prompt results and next gate experiment

The 18ecf1a5448 profile began at 22:35 UTC, 0.0373 device h, log
18ecf1a544-1797633305. All 128 wide comparisons and their profiled
replays were exact on all ranks. About 0.025 agent h for the harness,
timing and review in addition to the implementation times above.
The base used INK_WIDE_PIPE, INK_DUAL_COEFF, INK_CTRL_SFPU and
INK_CTRL_STREAM with corrected terms. The fastest combination added
INK_STRIPE_PRODUCT_ROWS, INK_STRIPE_WIDE_RNE, INK_CTRL_FACES,
INK_CTRL_BANDS, INK_CTRL_NORM and INK_STRIPE_ACT. These timings in
µs are for replicated prompt kernels, before distributed execution.

| Rows | Visit | Base QKV | New QKV | Base MLP | New MLP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 18 | 895.02 | 800.59 | 264.79 | 215.62 |
| 128 | 23 | 953.49 | 818.94 | 269.92 | 213.87 |
| 2048 | 0 | 1748.41 | 1610.06 | 1103.64 | 946.25 |
| 2048 | 5 | 5965.30 | 5619.70 | 1042.13 | 946.92 |
| 2048 | 18 | 12184.52 | 10387.84 | 3581.89 | 2779.90 |
| 2048 | 23 | 12466.96 | 10678.65 | 3577.85 | 2757.76 |

The paired normalization stage dropped from 16.79 to 4.89 µs,
partial return and gates from 29.24 to 19.16 µs, and QKV output
normalization from 9.47 to 5.04 µs. These include synchronization.
The 2048-row front gains 1.79 ms even after other work overlaps,
or 18.7 µs per controlled mix with 96 per worker.

INK_CTRL_APPLY starts from INK_CTRL_NORM and INK_CTRL_STREAM.
Estimate 0.11 agent h and 0.015 device h, starting 22:40 UTC.
With 16 corrected rows the six idle pages in CB11 retain both raw
FP32 mixtures after the paired normalization. During the first up
projection, use DST3 for current input tiles and replace the three
forget tiles with the weighted carries. During the second projection
unpack the prior input below each corresponding gain and accumulate
the carry. Save the six face-square subtotals in the same order as
the RVV reduction, under the first output tile. Only the final
horizontal sum runs on RVV. Leave the three FP32 outputs in CB11
for INK_STRIPE_ACT on tiled paths. Untiled paths copy them back.

At 32 bytes per cycle, nine extra FP32 unpacks need at least 0.85 µs.
Allow 1000 cycles for additional SFPU work. Avoid writing 12 KiB of
mixtures a second time, saving another 12 KiB copy on tiled paths.
The 7.60 µs apply stage and redundant copies leave a target gain of
3–5 µs per 16-row mix, or 2.3–3.8 ms over 24 controlled visits on
a distributed 2048-row prompt. Host checks matched all 128 layouts
and reductions from two to five active blocks with each output path.
Five RISC builds for each of wide QKV, wide MLP, distributed, B16
and eight-plane B16 passed with no PACK whole-vector spills. About
0.11 agent h through the offline checks. Hardware pending.

Without dense or gate flags, all thirty offline RISC instruction streams
matched across c46c2a08f0c and 7a51c055251. The gate changes also retained
all 35 compiled instruction streams against 23e05c167b3 without
INK_CTRL_APPLY, including the six-option distributed build.

## WO mask reuse in L1

Start 22:51 UTC. Estimate 0.085 agent h and 0.018 device h for
tt.controller.local_probe. The initial dense experiment loads 192
tiles per worker at n=8, with weights alone imposing 55.30 µs at
512 GB/s across 72 workers. Reuse the row scatter from
tests/local_planes.cpp. Initialize each set of eight mask tiles
once and overwrite its nonzero rows at each contraction tile.
A second set allows publication of one tile group while the FPU
consumes the previous eight. The dense source takes 6.91 µs to
read. Zeroing 32 KiB and moving 24 × 4 KiB on PACK has a lower
bound of 6.07 µs at 16 bytes per cycle. The 192 tile products
per destination require at least 9.10 µs. Target a complete
one-tile projection under 100 µs including input and output.

The diagnostic reads both activations and weights from DRAM on each
worker. Its local versus expanded DRAM floors are 14.40 versus 62.78
µs for one tile with 16 high and 16 low rows, and 36.86 versus 85.25
µs for a wave of four full tiles. The wide test uses 32 rows each
from two high and two low tiles with independent row orders. Each
test compares expanded and local projection terms in K-major order,
including the optional narrow four-way destination split with SFPU
pair sums. Compare both terms to the FP64 dot reference and their
sum to unrounded inputs. This experiment has no serving call site.

Checkpoint checks on visits 0, 5, 18, 23 and 47 covered the masks
and both input layouts on each rank. All forty native builds passed,
including both destination schedules, with no whole-vector PACK
spills. About 0.055 agent h to the offline check. Hardware pending.

## Eight-pass dense visit checks

Log 7a51c05525-1797634561, 22:56 UTC, 0.0112 device h after 19
minutes in queue. About 0.25 agent h for the dense implementation,
combined probe and review. Enable all eight masks on QKV, WO and
the two controller matrices. All four visits passed the existing
wide prefill and narrow decoder checks. At B1 and B16 the first
row matched exactly on every returned tensor.

Each row compares the full TP rank output of wide WO against
the unrounded FP32 context and gate product times the original
checkpoint shard in FP64. Report the maximum relative norm over
ranks. Times in µs include the corrected WO projection with both
input terms over 128 prompt rows. B1 and B16 are complete visit
times with the three expansions.

| Visit | WO baseline µs | WO n=8 µs | Baseline error | n=8 error | B1 µs | B16 µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 90.20 | 232.87 | 3.52e-4 | 3.40e-6 | 596.45 | 1425.96 |
| 23 | 86.07 | 217.69 | 4.67e-4 | 4.62e-6 | 591.74 | 1330.72 |
| 0 | 85.98 | 219.84 | 3.44e-4 | 4.23e-6 | 459.85 | 1225.61 |
| 47 | 88.83 | 219.24 | 5.33e-4 | 5.85e-6 | 465.88 | 1166.83 |

The 132–143 µs WO increase exceeds the 48.4 µs incremental read floor.
At 18/23 the replicated QKV front took 1755/1786 µs with worst relative
norm below 1.4e-5. The corrected MLP input had 4.29e-6/9.56e-6 error.
At B16 the full output errors were 2.11e-4/1.25e-2. The larger error
survived the dense correction. This probe does not isolate the cause or
measure end-to-end logit divergence.

## Controller mask reuse in L1

Start 22:55 UTC. Estimate 0.09 agent h and 0.018 device h. Add the
--controller option to tt.controller.local_probe. Use the reference
block reads, current and prior-pass norms, and the unmodified down
projection for the two linear inputs at each visit. Rotate the four
branches across ranks with three active groups per rank. Compare
each 36-tile down shard and each group of six up columns, before
the shard sums or gate activation. Preserve the orders and checks
of the WO probe, using four destinations only for down.

The single-tile down projection has a 13.65 µs FPU floor and 8.34 µs
PACK floor with mask reuse. For the six up columns these are 4.55
and 3.79 µs. At 24 down workers local/expanded DRAM floors are
7.10/31.30 µs including activations and outputs. For 72 up workers
they are 7.49/31.68 µs. This omits concurrent work by other phases
but includes the probe inputs and outputs in DRAM. Aim to save more
than 20 µs on each projection compared with expanded K-major masks.

At visits 18, 23, 30, 35 and 41 all 36-tile shards and both up
groups matched checkpoint indices and FP64 host products, with and
without lane masks. Checked all five RISC builds per projection,
including both WO schedules. No whole-vector PACK spills. About
0.09 agent h through the offline tests. Hardware pending.

The d10dc5c7c1b run at 23:05 UTC, 0.0024 device h, exited after
the initial ordinary projection. The timing helper requires multiples
of eight operations per trace and rejected twelve. Use sixteen and
select --both to exercise both sets of projections in a single run.
No performance measurement or correctness conclusion from that run.
Estimate 0.01 agent h for this fix and 0.03 device h for the rerun.

## Distributed front and local mask results

Log 7a51c05525-1797635464, 23:11 UTC, 0.0133 device h and about
0.015 agent h for the comparison against 7c272f2dfb-1797632540.
Baseline extras were INK_CTRL_SFPU, INK_CTRL_STREAM, INK_ROW_STREAM,
INK_ROW_PULL, INK_ROW_SPLIT, INK_ROW_BLOCK and INK_ROW_ACK. Add
the same six flags as the replicated prompt sweep at 18ecf1a5448.
All 24 distributed results and profiled replays agreed exactly with
their corresponding replicated outputs. All 24 relative error vectors
also matched the previous log. This last comparison is between jobs,
so it compares the reported metrics only.

| 2048 rows | QKV before µs | QKV after | MLP before | MLP after | Total saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 3886.19 | 3210.65 | 1203.67 | 1017.53 | 861.68 |
| 23 | 4014.47 | 3365.22 | 1195.06 | 1027.17 | 817.14 |
| 5 | 2097.08 | 1956.85 | 496.13 | 473.27 | 163.09 |
| 47 | 2611.84 | 2342.15 | 714.36 | 661.04 | 323.01 |

For 24 controlled visits at 2048 prompt rows that projects to
19.6–20.7 ms of savings. The three earlier estimates totalled
9.4–15.2 ms, excluding product and row-conversion changes. At
512 rows visits 18/23 saved 232/204 µs. At 128 rows the replicated
MLP remained faster by 78–103 µs.

Log 686998fe23-1797635750, 23:15 UTC, 0.0074 device h. About
0.02 agent h including the trace-count repair and result review.
The --both test used visits 0, 5, 18, 23, 47, 30, 35 and 41 for WO
and the five eligible visits for the controller. All 39 comparisons
between expanded and locally generated K-major masks agreed exactly
over 23,986,176 values. All outputs repeated bitwise across the
trace. Every n=8 term error against the BF16 operands multiplied
in FP64 was below 4e-6. The last two columns report median relative
norms versus those operands and versus the original unrounded inputs.

| Projection | Ordinary µs | Expanded µs | Local µs | Term error | Merged error |
| --- | ---: | ---: | ---: | ---: | ---: |
| WO 16 rows | 20.97 | 82.90 | 40.39 | 3.00e-6 | 3.93e-6 |
| WO 16 rows, four sums | 20.97 | 82.62 | 41.54 | 9.33e-7 | 2.68e-6 |
| WO four tiles | 70.28 | 110.68 | 93.43 | 2.43e-6 | 3.76e-6 |
| Down | 13.14 | 43.62 | 41.47 | 2.76e-6 | 3.29e-6 |
| Down, four sums | 13.14 | 43.10 | 41.41 | 5.43e-7 | 1.68e-6 |
| Six up columns | 12.78 | 42.41 | 27.47 | 8.26e-8 | 1.59e-6 |

Local WO surpassed the 100 µs goal and saved 41 µs with four sums.
Down saved only 1.7 µs against a projected 20+. Its local mask and
FPU floors are 8.34/13.65 µs, leaving nearly 28 µs of overhead.
Up saved 14.9 µs. Use local masks to avoid the extra resident banks
and test the four-way reduction in both WO and down.

## Integrate reusable masks into the diagnostic graph

Start 23:16 UTC. Estimate 0.19 agent h and 0.025 device h for narrow,
wide and direct equality checks. INK_LOCAL_WO and INK_LOCAL_CTRL are
opt-in. Both require the original dense weight banks and paired
activations. Keep four FP32 sums per output on WO and down, indexed
by contraction lane modulo four. Merge as (0+1)+(2+3) on SFPU.
The up projection keeps one full sum per column. Suppress tiny down
and the overlapped WO reduction when their local flags are selected.

On narrow WO, CB61 aliases CB0 after QKV and before MLP. Select three
24-page slots and publish the eight active masks in each. The 24 K
tiles complete eight full rotations. Controller masks use CB60 outside
the local QKV, attention and expert lifetimes. Narrow uses three slots
and wide uses two. The 36 down tiles and 12 up tiles both complete full
rotations. Wide WO generates the 192 masks once for the whole launch,
with two outputs and eight FP32 destinations per pass. The standalone
wide WO CB allocation is 928 KiB. With fixed paired attention, FP32
history, dual expert reads and both aliases, the fused decoder allocates
1287 KiB of worker CBs plus 24 KiB small L1, leaving 17 KiB of the 1328
KiB worker setting. This matches the layout without CB61.

The measured narrow component savings against K-major expansion project
to 48 × 41.08 + 24 × 2 × (1.69 + 14.94) µs, about 2.77 ms before
changes to overlap and transfer schedules. The alternative pass-major
banks and the TP path have different reduction orders and schedules.
The exact tests compare the new narrow WO mask geometry with wide WO,
and both corrected MLP terms on the two controller ring sizes, in
addition to checking the complete visit on B1 and B16.

Through 23:24 UTC about 0.13 agent h for integration and offline builds.
The five native builds with INK_LOCAL_QKV, INK_LOCAL_WO, INK_LOCAL_CTRL,
INK_MOE_PLANES, INK_MOE_CACHE, INK_MOE_AHEAD, INK_ROUTE_SUM,
paired FP32 history and corrected attention passed for B1 and B16,
with no whole-vector PACK spills. Summed object text was 144,564 and
152,460 B respectively. The live program size still needs device
verification. Five builds each for wide QKV, MLP, WO, direct WO and
MLP probes passed. No serving default changes.

Against its parent, d37fc57c935 preserved all 45 native code streams
for unchanged configurations, including B1, B16, wide and distributed
programs with the six successful stripe options.

## Narrow profile capacity

The 7a51c05525-1797636510 profile at 23:28 UTC took 0.0173 device h
before automatic recovery. Four B16 options passed visit 18. The fifth
combined all six wide changes and required 130,240 bytes, exceeding
the kernel configuration buffer by 96 bytes. No data for the relay
retest yet. A static descriptor check gave 1311 KiB of active worker
CBs and 24 KiB of small L1 with fixed unpaired resident inputs. The
--stripe-profile-space option moves 16 KiB into the configuration
ring for this probe, leaving 17 KiB of worker headroom. No change
to serving or the default probe. Estimate 0.02 agent h and 0.05
device h for the corrected retest. About 0.015 agent h to the fix.

## Integrated mask results and distributed prefill proposal

The d37fc57c93-1797637139 run began 23:38 UTC, 0.0156 device h. With
FP32 history, full paired attention, eight router planes, local QKV,
WO and controller masks and expert planes/cache/ahead, the fused visit
fit at 1328 KiB. All four visits passed the rank and trace checks at
B1 and B16, and their first rows agreed exactly. The 16-row standalone
WO mask geometry agreed exactly with the first 16 of 128 wide outputs
on every rank. Each of the two corrected MLP terms agreed exactly
across the two ring sizes at visits 18 and 23. About 0.16 agent h for
integration including checks and review.

| Visit | WO µs | Worst WO relative | QKV front µs | MLP µs | B1 visit µs | B16 visit µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 168.49 | 2.64e-6 | 1314.62 | 309.27 | 877.92 | 3435.26 |
| 23 | 170.62 | 3.67e-6 | 1351.93 | 309.97 | 879.17 | 2893.72 |
| 0 | 169.13 | 2.51e-6 | 397.36 | 74.76 | 741.78 | 3580.99 |
| 47 | 245.51 | 4.57e-6 | 814.13 | 127.07 | 752.52 | 2835.36 |

At three of four visits wide WO saved 47–64 µs against 7a51c055251.
Visit 47 was 26 µs slower. The QKV, attention and expert diagnostics
also changed between the runs, so no full visit comparison follows
from these times.

Start 23:40 UTC. Estimate 0.10 agent h and 0.03 device h. The 32K
precision diagnostic at 546afce8913 spent 10.12 s on the front and
2.17 s on MLP mixing. INK_ROW_LOCAL opts into the existing four-way
row partition with the original eight-way masked dot operations.
Keep the consumer order on each projected column. Interleaved pulls
read 2K and 2K+1 where the replicated storage reads K and K+72.
Apply four FP32 partial sums independently to both. Reuse the same
16-page CB60 for controller and QKV masks. The standard worker
allocation with split pulls, profile and 24 KiB of small L1 is
1312 KiB. Half-format QKV keeps its replicated front.

A 128-row MLP mix near 310 µs projects to 4.96 ms over 2048 rows.
At three front groups per MLP group, a quarter of the original work
would save up to 14.9 ms per controlled visit. The 2048-row front
and MLP activations are 56.62 and 18.87 MB respectively per chip.
Sending half on the busiest direction at 50 GB/s takes at least
0.57 and 0.19 ms. Allowing for gathering, synchronization and
non-scaling overhead, target 8–12 ms per controlled 2048-row visit,
or 3.1–4.6 seconds over 24 such visits at 32K.

Host checks covered every 1024-byte half-tile address, planar and
interleaved, and every slot allocation for 1 to 32 tile launches.
The five RISC builds passed for split pulls, planar reads, owner
layout, MLP, replicated QKV and the narrow decoder, without PACK
whole-vector spills. About 0.055 agent h through these checks.

## Grouped controller calls and reusable zeros

Start 23:45 UTC. Estimate 0.09 agent h and 0.03 device h for three
independent options and their combination. With INK_LOCAL_CTRL,
INK_CTRL_BLOCK updates all four partial sums per down activation tile
in two four-column calls instead of eight individual calls. The 288
calls per down shard become 72. Each partial still receives lane d
then lane d+4 for every contraction tile. INK_CTRL_UP_BLOCK runs all
eight products of one up weight tile in a single math instruction
sequence. Keep the activation index stationary for eight successive
unpacks. The 96 math calls become 12, with unchanged output order.

With INK_CTRL_REUSE, only the first use on each worker clears the
controller masks. Both scatter helpers write the same 64 rows of
the eight mask tiles. None of the remaining rows can carry nonzero
values. Both the 16-page prefill ring and the 24-page decode ring
retire fully at projection boundaries. The QKV stage can therefore
use its original first-slot initialization and preserve the same
gaps between products. Standalone probes and narrow calls each start
fresh. At 16 bytes per cycle each skipped 32 KiB clear saves at least
1.52 µs of PACK traffic before overlap.

The standalone down projection ran 27.8 µs above its FPU floor.
Allow 7–14 µs savings for the four-column schedule. Up ran 22.9 µs
above its floor, but its unpack traffic stays fixed. Target 2–5 µs
from grouping the math calls and 2–4 µs from mask reuse. Across
32 full 16-row mixes per 2048-row distributed controlled visit this
projects to 0.35–0.74 ms, or 0.14–0.28 s on a 32K prompt.

The host test confirmed matching scatter bodies, identical K order
and every zero after interleaved controller and QKV products in two-
and three-slot layouts. Distributed front and MLP, replicated front
and MLP, replicated front with INK_CTRL_APPLY and narrow B16 passed
five RISC builds each without whole-vector PACK spills. About 0.05
agent h through the offline tests. Exact device comparisons pending.

The B16 profile with the larger counter area passed all 66 comparisons
and all replays (`5c9f0dcbaf-1797637936`, 0.0449 device h). For visits
18, 23 and 41 the six corrected options cut the median paired visit
time by 36.38 µs. For 0, 5 and 47 the reduction was 1.80 µs. Median
front and MLP on the controlled visits changed from 158.02 and 65.36
to 128.33 and 63.76 µs. First normalization fell from 16.78 to 4.88,
reduction from 9.75 to 4.81 and final normalization from 9.47 to
5.05 µs. Weighted mix rose from 15.65 to 17.58 µs. Adding DOT4
increased the two visit gains to 37.89 and 5.04 µs. FETCH_ROWS with
the revised semaphore relay passed and cut the controlled median by
45.90 µs but added 113.65 µs at visit 18. LINE_CAST added 221.02 µs.
Leave both off.

### Grouped local WO masks

Estimate 0.14 agent h and 0.025 device h. In 2048-row prefill each
active worker has 64 row tiles × 2 activation terms × 24 K tiles × 8
masks × 64 cycles at 1.35 GHz, or 1.165 ms at peak. The 192 activation
pages per wave cost at least 9.1 µs per worker at 43.2 GB/s. The short
128-row runs took 168–245 µs including setup. Target 0.3–0.7 ms per
2048 rows from grouping and hiding loads, 0.23–0.54 s at 32K over
48 visits. Measure against the full 2048-row baseline as well.

INK_WO_MASK_BLOCK replaces 384 scalar launches per destination pair
with 96 four-column launches. INK_WO_MASK_PAIR combines both rows in
48 launches. INK_WO_MASK_WAVE runs 48 math iterations for each row
while unpack keeps the same sequence of activation and mask tiles.
All three request the same four-column narrow helper. INK_WO_MASK_PIPE
separately doubles the prefill activation buffer, retaining eight FP32
output pages and 1304 KiB total including 24 KiB of small allocations.
These controls require INK_LOCAL_WO in wide execution and remain off
by default. A host check verified exact K order on all eight
destinations and buffer wrap at every size. Five RISC checks passed
for each of the three wide modes, decode and standalone WO without
whole-vector PACK spills. Offline work took 0.09 agent h.

## Distributed masks with BF16 and scaled binary16 operands

On `abef090614-1797639017` (0.0199 device h), INK_ROW_LOCAL with
INK_LOCAL_CTRL, INK_LOCAL_QKV and the six corrected options passed
all 24 rank comparisons plus instrumented replays at 128, 512 and
2048 rows. Transfers used INK_ROW_STREAM, INK_ROW_PULL, INK_ROW_SPLIT,
INK_ROW_BLOCK and INK_ROW_ACK. The 2048-row controlled visit gain
averaged 15.13 ms, equivalent to 5.81 s over 24 visits and 16 chunks
at 32K before interactions with the rest of the graph. At 128 rows
the controlled MLP was roughly 79 µs slower with row exchange, so
retain the existing minimum of 512 rows for that case.

| Visit | Replicated front µs | Distributed front µs | Replicated MLP µs | Distributed MLP µs |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 18908 | 6803 | 4320 | 1377 |
| 23 | 19271 | 6997 | 4304 | 1372 |
| 5 | 9479 | 4504 | 943 | 474 |
| 47 | 10744 | 4805 | 1470 | 657 |

The controlled critical workers spent 3047–3245 µs in controller work
and 3147–3180 µs in the projection plus writes. The QKV FPU lower
bound for 48 outputs × 72 K tiles × 8 masks × 2 terms is 2621 µs at
64 clocks per HiFi4 product. Pulls took 203–239 µs. A 512-row owner
prefetch layout passed 15 offline builds and host checks over 64
lengths in 0.055 agent h, including 1320 KiB with profile and small
L1. Its best possible savings on pulls are below 0.1 s over the
controlled visits at 32K, before costs for twice as many launches.
Keep this layout offline.

Allow 0.06 agent h and 0.05 device h to extend INK_ROW_LOCAL to
INK_HALF_QKV and INK_SIX_QKV. The same two 16-bit terms fit the
existing transfer. Preserve raw words across the fabric and apply
the projection's scale correction only after the two FP32 sums.
Time each format against its own replicated path, targeting the same
8–12 ms per 2048 controlled rows as BF16. The guard checks that the
weight format matches the kernel and requires local masks. Split
pull, planar read, single and six-bit leading formats, plain visits
and the original BF16 path passed 25 offline RISC builds without
whole-vector PACK spills. Offline work took 0.04 agent h.

## Parallel down projection with paired lanes

Estimate 0.13 agent h and 0.025 device h. INK_CTRL_SPLIT_DOWN targets
the 16 idle workers during the controlled down projection. Eight
helpers duplicate the inputs of the existing eight workers. Each of
the 16 workers now owns two of the four accumulators. Workers 0–7
receive lanes 0,1,4,5 and workers 8–15 get 2,3,6,7. Within each
destination, K and mask order match the original schedule.

Each pair sum travels to the original fragment owner. With
INK_CTRL_BANDS the 16 partial fragments occupy 8192 bytes in CB10
just before the result tiles. RVV adds the pair sums in their old
order before the original controller reduction. This moves one FP32
addition from SFPU to RVV, so test every row on device. PACK only
updates its own four mask lanes. Later up and QKV projections update
all eight lanes, preserving the same gaps. The new assignment requires
INK_WIDE_PIPE and INK_LOCAL_CTRL with full paired tiles and eight
fragment owners. Decode keeps its original eight-worker schedule.

The peak down math time drops from 13.65 µs to 6.83 µs. Four groups
replicate 8 × 36 tiles each, a further 2.36 MB per chip or 4.61 µs at
512 GB/s before overlap. Each activation sender writes another 24 KiB
or 0.57 µs at 43.2 GB/s. Allow 6–14 µs savings on the exposed
projection and mask work, or 0.074–0.172 s over 32 mixes × 24 visits
× 16 chunks. The host test checked the input assignments, partial
offsets, lane order, FP32 reduction order and mask zeros after
alternating projections. All 35 offline builds passed without
whole-vector PACK spills, including narrow decode and wide output.
About 0.07 agent h through these checks.

The initial grouped comparison at 8e592ac8f5-1797639987 ended in
argument parsing (0.0010 device h). In the local invocation, options
for the base kernel followed --profile instead of --variant. Correct
that ordering and keep the same comparisons.

## Folded local WO and controller down at B1

Estimate 0.15 agent h for the stage and 0.015 device h. The standalone
four-sum projections took about 41.5 µs on WO and 41.4 µs on down.
With one active row, distribute mask lanes over four physical rows
in each of two tiles. Keep both the leading and correction faces.
Two matrix products per K tile then update lanes d and d+4 of each
partial in their original order. The FPU floors at 64 clocks per
product change from 9.10 to 2.28 µs on WO and 13.65 to 3.41 µs on
down. Folded mask reads and writes move 1152 bytes per K tile or
1.28 and 1.92 µs respectively at 16 bytes per cycle. Target 15–22 µs
per projection or 1.44–2.11 ms over 48 WO and 48 down calls at B1.

One candidate uses the QKV split_row helper. The other gathers two
rows at once, selecting zeros with out-of-range indices. Both turn
the complete 72-page WO or 24-page down ring and retire six scratch
pages at once. RVV reads the four rows and merges (0+1)+(2+3) in FP32.
The test rotates every active input pair into rows zero and sixteen
and compares with all 16 original pairs from the four-sum kernel.
Host checks passed every rotation at visits 18, 23, 41, 0 and 47
and both ring layouts. All 20 stage builds passed without whole-vector
PACK spills. About 0.09 agent h through stage setup and offline tests.

## Scaled distributed checks and grouped controller results

Log `f446f78709-1797640649`, 0.0546 device h. The distributed
path matched the same-format replicated program on all 72 cases,
including instrumented replays and all four ranks at 128, 512 and
2048 rows. The table shows 2048-row front time. The error is the
largest rank-relative norm on the first 32 rows against injected
FP32 projections. Remaining rows received distinct perturbations
for the exact checks.

| Visit | BF16 distributed ms | Half distributed ms | Six replicated ms | Six distributed ms | BF16 ppm | Half ppm | Six ppm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 6.815 | 7.334 | 20.461 | 7.330 | 2.185 | 3.105 | 1.562 |
| 23 | 7.005 | 7.489 | 20.722 | 7.467 | 2.481 | 3.607 | 1.901 |
| 5 | 4.465 | 4.939 | 11.408 | 4.913 | 2.005 | 3.200 | 0.742 |
| 47 | 4.839 | 5.308 | 12.279 | 5.319 | 2.164 | 3.542 | 0.844 |

INK_SIX_QKV with INK_HALF_QKV added 0.45–0.52 ms to distributed
BF16. It also lowered error on all four visits. Ordinary half had
similar latency with higher error.

Log `651a644499-1797641763`, 0.0248 device h. On the replicated
local-mask path, all 60 comparisons and 72 instrumented replays
agreed exactly across four ranks. Each number below is the median
paired saving at visits 18, 23 and 41 in µs. Grouped means REUSE,
BLOCK and UP_BLOCK together. Add SPLIT_DOWN for the final column.

| Rows and phase | REUSE | BLOCK | UP_BLOCK | Grouped | Grouped and split |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 front | 33.83 | 13.97 | -8.42 | 31.21 | 94.12 |
| 128 MLP | 10.67 | 1.53 | -0.42 | 15.02 | 29.84 |
| 2048 front | 605.85 | 90.30 | 6.54 | 712.87 | 1496.40 |
| 2048 MLP | 230.35 | 28.79 | -5.24 | 267.66 | 523.49 |

The 2048-row front has 96 serial mixes on each active worker. Its
median saving of 15.59 µs per mix plus 16.36 µs on the MLP projects
to 0.19 s over 32K with four-way row distribution. The last down
product on workers 0–7 went from 36.11 to 17.53 µs vs math floors
13.65 and 6.83. The split also increased input scatter from 5.96 to
10.03 µs on those workers. End-to-end timings included all 16 owners.
The initial stamp 7–8 report used the original eight participants.
Include all sixteen with the paired flags from now on. A synthetic
counter test checked both masks and excluded worker 16. About 0.02
agent h for the two analyses and instrumentation change.

## Folded masks for multiple active rows and scaled WO

Estimate 0.16 agent h and 0.025 device h for the stage. A four-row
input can use all sixteen rows of each face, with four consecutive
partial sums per token. Keep the two products per K tile and the
same 2.28 and 3.41 µs FPU bounds. The mask traffic floors scale
linearly, reaching 5.12 and 7.68 µs at four active rows. Aim for
5–12 µs improvement at four rows and recheck B1 before selecting
anything. Reusing the 24- and 72-page rings avoids additional L1.

The standalone half WO probe uses CB3 for both the ordinary masks
and the folded projection, FP16 math inputs, the signed rank weights
scaled by 2^16 and inputs scaled by 2^11 and 2^18. The high term
rounds directly to six fraction bits. Compare both raw FP32 terms
and the scaled sum. Host checks matched raw words against independent
binary rounding at and on either side of ties, and on the five visits
from the folded WO stage. The rounded-operand FP64 products differed
from the original FP64 product by 0.63–1.09 ppm across those visits.

Every active position was checked on host for widths 1–4, including
all row and lane offsets and every unused row. All 45 offline builds
of the ordinary stage and decoder and 25 additional half WO stage
builds passed without whole-vector PACK spills. About 0.10 agent h
through the offline tests. The decoder activation remains separate
until the direct stage checks pass.

## B1 folded results and isolated decoder proposal

Log `d872ceb22a-1797642669`, 0.0038 device h. Both mask builders
passed the WO checks at visits 18, 23, 41, 0 and 47. The first three
also passed the controller down checks. All 16 input rotations, four
ranks and both raw terms matched the reference exactly, as did trace
replays. The maximum term-relative error against FP64 was 1.834 ppm.

| Median µs | Four sums | Fold with split_row | Fold with gather | Fold math floor |
| --- | ---: | ---: | ---: | ---: |
| WO | 42.36 | 27.99 | 44.41 | 2.28 |
| Down | 40.87 | 24.52 | 48.28 | 3.41 |

Use split_row for both projections and keep gather confined to the
probe. Median differences project to 1.47 ms per B1 step if the gains
are fully exposed in 48 calls to each kernel. These standalone runs
include DRAM input and output. A fused visit already has activations
in L1 and overlaps some of the controller and WO traffic.

INK_CTRL_FOLD and INK_WO_FOLD select the B1 decoder variants. Both
retire the complete CB11 scratch ring before the following layer
phase, without additional buffers. A folded down product changes the
CB60 mask pattern. Its owners clear both up slots, or all three in
decode, before scattering. Both options drop at later light visits
and for batches above one. The --half-wo upload uses the same layer
helper as the full graph, including the negative weights on odd ranks
when INK_TP_SIGNS is present.

Estimate 0.14 agent h and 0.065 device h for two decoder comparisons.
The host schedule test covered every batch and visit, both late
schedules and all seven missing or conflicting half WO options.
Fifteen offline RISC builds passed without whole-vector PACK spills
with ordinary, signed half and signed half plus controller reuse
and early routing. About 0.04 agent h for initial integration.

Log `b4f8450ebc-1797644201`, 0.0111 device h. All 104 width and
implementation combinations matched both terms exactly for all 16
rotations, including the signed half WO bank and trace replays. The
merged signed WO error was 0.669–1.503 ppm versus FP64. These are
median µs on the standalone stage with split_row.

| Projection | Reference | B1 | B2 | B3 | B4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WO | 43.39 | 28.84 | 34.41 | 40.86 | 47.82 |
| Signed half WO | 42.30 | 27.82 | 34.65 | 41.04 | 46.94 |
| Down | 41.50 | 24.10 | 33.50 | 42.92 | 53.37 |

Only B1 enters the decoder experiments. B2 merits a separate study,
while B3 was near neutral and B4 regressed on every projection.
The half WO format check now permits B1 folding. All seven checks
for missing flags and incompatible schedules remain in force.

## Wide signed WO stage

Estimate 0.09 agent h and 0.035 device h. Extend the grouped WO
comparison to the signed half weights and paired activations. Keep
the half layout's single activation wave as required by its existing
guard. For ordinary BF16 retain both wave depths. The 32K stage
profile at d9c4aaffc36 put WO near 2.08 ms per 2048 rows per visit.
The 1.165 ms projection floor leaves at most about 0.70 s over 32K.
Use the earlier 0.23–0.54 s target for either format.

The host comparison checked both 16-bit terms in every 16-row segment
of 128-, 512- and 2048-row inputs, including the signed zero encodings.
The extra 20 offline builds covered the three wide and one narrow
grouped kernels in half mode without whole-vector PACK spills. About
0.055 agent h for the extension and host checks.

## Signed decoder replay and vectorized row experiment

The 93906cfac5-1797645375 decoder probe took 0.0119 device h.
With the 2039f6f991d comparison flags plus --half-wo and INK_TP_SIGNS,
all 30 comparisons passed at visits 0, 5, 18, 23 and 47 for B1 and
B16, with full rank and trace checks. The two B1 folds saved 68.64
and 66.95 µs on controlled visits 18 and 23, and 10.37, 16.19 and
1.50 µs on 0, 5 and 47. The median per type projects to 1.88 ms per
B1 step. Including INK_GROUP_AHEAD saved 71.13 µs on the controlled
median and 14.23 µs on the plain median. Direct B16 comparison with
the unused B1 code present lost 4.18 and 1.15 µs. The schedule drops
both options above one row.

The next stage estimate is 0.09 agent h and 0.025 device h.
INK_MASK_FOLD_BITS precomputes eight BF16 masks once per block of six or
eight K tiles. This avoids copying a different vector predicate
into v0 before every merge. INK_MASK_FOLD_ROWS handles up to four active
rows in one vector, writing the active rows of lane d consecutively
before the next lane. The reduction stride changes but its FP32
ordering stays fixed. At B4 this cuts 32 stores per face to eight
while the WO and down traffic floors remain 5.12 and 7.68 µs.
Target 4–10 µs per B4 call against single-row mask expansion and
0.5–2 µs per B1 call from reusing the mask words. Both modes remain
isolated in the stage probe. All four widths matched in host checks
of lane selection, output addressing and inactive rows, including
random 16-bit payloads in the same bitwise operations. Forty
offline RISC checks passed without whole-vector PACK spills. About
0.05 agent h through the offline checks.

## Fused WO pair reduction in prefill

Estimate 0.07 agent h and 0.025 additional device h for
tt.controller.wo_probe --fused. INK_WO_FUSE uses the eight FP32
destinations for four high and four low partials from one input row.
Interleave each high and low tile pair in the existing 24-way exchange.
On SFPU, preserve both pairwise reductions and the final sum, including
the exact power-of-two factors for signed half WO. Pack one result tile
directly. This frees the eight FP32 pages from CB17 and admits two
full activation waves with 1280 KiB of buffers, or 1304 KiB with the
small allocations. The half schedule's INK_WO_MASK_PIPE guard remains
unchanged. The new path is confined to the WO stage probe.

At 2048 rows the removed intermediate pack writes, PACK reads and
output writes total 64 KiB per wave before packing the fused output.
At 16 bytes per cycle this costs 3.03 µs per wave or 48.5 µs across
16 waves, less the fused output pack. The 192 activation tile transfers
per wave need 9.1 µs at 43.2 GB/s. Target 0.15–0.30 ms against ordinary
single-buffer execution, with the original FPU floor of 1.165 ms.
The host test checked activation words and pair sums bitwise across
eight lengths from 32 to 2048 rows, including partial waves and both
scales. Fifty offline RISC builds passed without whole-vector PACK
spills. About 0.035 agent h through these checks.

## Reuse masks across six up columns

Estimate 0.10 agent h and 0.025 device h. The up projection consumes
two activation tiles and twelve weight tiles. Mask each activation
tile once and reuse all sixteen masked tiles for the six output
columns, preserving contraction order. INK_CTRL_UP_INPUT changes the
masked operand, INK_CTRL_UP_VECTOR writes two rows in each RVV store,
and INK_CTRL_UP_BLOCK issues eight updates per math call. Keep these
choices in tt.controller.up_probe until stage checks pass.

The original PACK work moves 48 KiB for twelve scatters plus 32 or
48 KiB at mask initialization. The proposed schedule moves 36 KiB
at sixteen live rows and 2.25 KiB at one row. At 16 bytes per cycle
the ideal times are 1.71 and 0.11 µs. The FPU still receives 96 tile
products, a 4.55 µs floor at 1350 MHz. Target 5–9 µs at B1 and up
to 4 µs at B16, or 0.24–0.43 ms and 0.19 ms over 48 calls. If used
in a decoder, CB14 could share the full 36-page CB9 allocation after
down projection. The isolated test has separate buffers.

The initial four-row vector loop spilled LMUL8 registers. Two-row
LMUL4 and single-row bit masks passed thirty offline RISC checks
without whole-vector PACK spills. Host tests checked row addressing,
mask words and untouched slots at every width and checked all six
columns and K lanes on random matrices. About 0.07 agent h through
these checks. The probe-local mask modes now use INK_MASK_FOLD_*
to keep them independent of QKV's INK_FOLD_ROWS count.

## Ordinary folded replay and up-projection integration

Log `93906cfac5-1797646570`, 0.0117 device h. All thirty BF16
decoder comparisons matched across ranks and traces at B1 and B16.
At visits 18 and 23, the two B1 folds saved 66.65 and 69.35 µs.
Visits 0, 5 and 47 saved 17.95, 17.01 and 20.14 µs. With GROUP_AHEAD
the same visits saved 69.84, 72.78, 21.95, 28.71 and 23.02 µs.
The complete schedule strips both fold options above one row.

A separate signed scaled QKV run, `e1d2907e9e-1797646173`, stalled
on all 288 active workers while computing the second up half. The
UNPACK RISC was waiting for an available context in masked_up_half.
PACK had filled all three CB60 slots and MATH had reached the mailbox
for the result. The counters on the first eight workers included 72
additional pages from the down fold. The same stall hit every other
worker with zero down pages. Inspection of the compiled MATH kernel
showed two complete half loops, six tiles per half, eight updates
per tile. The origin of the stall is unresolved.

Estimate 0.12 agent h and 0.025 device h for the isolated signed
scaled replay with INK_CTRL_UP_INPUT. It replaces the per-weight
CB60 updates and the two weight address mailboxes. Both sets of
six directly indexed weights remain live in CB15. Initialize the
matmul state before each half, including the half following tanh.
After the down operation retires, CB14 turns the entire 36-page
CB9 allocation once. It holds two raw tiles followed by sixteen
masked inputs. The alias saves 4 KiB. The --half-qkv probe option
uses the same signed projection and binary16 scaling helpers and
applies the graph's width and visit schedule before each comparison.

Host checks passed for the signed scaled QKV words at visits 18 and
23, descriptor indices, every width and all 48 visits including both
precision segments, and invalid option checks. Thirty-five offline
RISC builds passed without whole-vector PACK spills. About 0.09
agent h through stall analysis, implementation and offline checks.

Stage log `1ca3707970-1797647997`, 0.0057 device h. All sixty
comparisons at visits 18, 23 and 41 passed for every rotation and
all four ranks. The reference term error was below 0.090 ppm. The
following medians include DRAM input and output. UP_BLOCK with the
single-row bit masks was best at one and sixteen rows, saving 8.67
and 4.58 µs against the 25.45 µs weight-mask stage.

| Rows | Input masks µs | Vector masks µs | Input + block µs | Vector + block µs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.48 | 17.43 | 16.78 | 16.85 |
| 2 | 16.92 | 16.98 | 16.96 | 16.80 |
| 4 | 16.89 | 17.05 | 16.73 | 17.16 |
| 8 | 18.00 | 19.05 | 17.50 | 18.61 |
| 16 | 21.45 | 22.39 | 20.87 | 22.31 |

## Signed scaled replay with direct controller weights

Log `ba4001e329-1797649144`, 0.0073 device h. The e1d2907e9e options
with INK_CTRL_UP_INPUT and the new --half-qkv upload completed at B1
on visits 18 and 23. All six comparisons matched across ranks and
trace replays. Compared with the FP32 reference, the residual and
output errors were 1.637 and 1.301 ppm at 18, then 0.506 and 2.641
ppm at 23. Keeping the down and WO folds, the complete decoder visit
took the following times in µs.

| Visit | UP_INPUT | + UP_VECTOR | + UP_BLOCK | + both |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 304.44 | 309.51 | 301.84 | 308.88 |
| 23 | 304.71 | 308.18 | 309.80 | 314.55 |

The plain input-mask path was fastest on average. This test exercised
the signed, folded and scaled QKV path. It compared each input mask
variant with the others and with FP32, avoiding the stalled weight-mask
configuration. A separate ordinary B1–16 trial compares both schedules
directly. Estimate another 0.03 agent h and 0.02 device h.

The isolated decoder probe now accepts --scheduled for any weight
format. Apply the graph's width selection and then its visit selection
to the full option set for each comparison. Direct mode stays the
default for existing commands. Host checks covered the e055f7dd3a
command's five visits, four widths and four schedules with and without
selection. Of the 160 checks, the scheduled group retained compact
reading at widths 2 and 4 and discarded it at 8 and 16. Head prefetch
remained selected when requested at all four widths. About 0.025
agent h for the extra option and the two analyses.

## Localizing B1 projection differences

The --qkv-words probe captures an additional measured run, including
the initial linear stripes, both FP32 terms of the QKV projection,
their sum, one copy of each context tile and the rank-local WO output
before reduction. Each writer uses the upper half of an 8 KiB stats
page. Total capture traffic is at most 1,920 bytes per worker, or
138,240 bytes per rank, with two write barriers. This run does not
contribute to the ordinary latency estimate. Every instrumented output
must match its ordinary run. For folded QKV the host replays each
group of four partials in FP32 with the same pairwise signs and scales
before comparing with the streamed kernel. Six synthetic replay tests
covered both sign conventions and BF16 plus both scaled variants.
Estimate 0.15 agent h and 0.03 device h including the first comparison.

## Decoder gate input masks and multirow projection plan

Log `41bb226092-1797650048`, 0.0137 device h. Under the ordinary
paired schedule, all 30 UP_INPUT comparisons matched at visits 18, 23
and 41, including common rows across widths, rank replicas and traces.
The table gives the median whole-visit saving against masking the
weights, in µs. The three-visit timing spread was large at B1, with
11.74–47.16 µs saved by plain UP_INPUT.

| Rows | UP_INPUT | UP_INPUT + UP_BLOCK |
| ---: | ---: | ---: |
| 1 | 27.76 | 25.92 |
| 2 | 20.58 | 14.64 |
| 4 | 13.13 | 8.03 |
| 8 | 13.28 | 28.13 |
| 16 | 18.00 | 13.03 |

A decoder-only INK_MASK_FOLD_ROWS option keeps INK_CTRL_FOLD and
INK_WO_FOLD at two and four rows. Both remain individually selectable.
B1 retains the original expansion. Widths 8 and 16 still use the
ordinary products, and late visits follow their own mask guards. At
B2, standalone folding with individual row stores saved about 9 µs on
WO and 8 µs on down. At B4 the same schedule lost about 4 and 12 µs.
For the vectorized layout, target 10–25 µs per complete controlled
visit from one WO and two down projections at either width. The three
B4 write floors total 20.48 µs. The FPU floor is 9.10 µs. Keep the
first controlled visit, two other controlled visits, two early plain
visits and two late visits in the scaled compact decoder comparison.
Estimate 0.12 agent h and 0.025 device h. Host checks cover 5,760
schedule combinations and all 56 planned decoder launches.

Assembly check for the B2 and B4 path found a predicate spill in both
mask builders. The 24-tile WO and two 36-tile down projections reloaded
the eighth mask 384 times per controlled visit on down owners. A
compiler store barrier keeps only one m8 result live and removes the
vsm.v and vlm.v instructions without a hardware fence. This also
removes two vector configuration changes per face. Estimate up to
1–3 µs from 1,152 avoided issues and the shorter setup per block.
The multirow trial includes this change. Thirty offline builds and
ten more after the barrier passed, plus eight PACK assembly variants.
About 0.10 agent h for integration, inspection and checks.

## Restore matmul replay after SFPU activation

Logs `e1d2907e9e-1797646173` and `fefab0992b-1797650567` stalled in
the second half of the up projection. All 288 workers showed MATH
reading the next tile address while UNPACK still had matrix operations
pending and PACK could no longer reserve eight mask tiles. Log
`b06a1e07e7-1797649171` completed with its first residual mismatch at
visit 18, affecting every channel, when small attention heads and
folded QKV were both enabled.

In the cached fefab MATH binary 2118003375917440814, instruction
0xc8b8 loads the matmul replay at slots 16–31. The forget gate invokes
controller_tanh at 0xc284 and overwrites slots 0–31. The second gate
branches from 0xd810 directly to 0xc9a8, past initialization. In the
b06a binary 1449587590198924548, the compiler inlines the same
activation and overwrites only slots 27–31 of the matmul range.
The choice depends on inlining elsewhere in the kernel.

With INK_CTRL_SFPU, initialize matmul for each gate after any preceding
SFPU work. INK_CTRL_UP_INPUT already initialized each gate. Keep the
single initialization for ordinary serving kernels. The decoder probe's
--controller-replay regression compares cached, uncached, input-mask
and streamed variants on the original signed weight banks. Include
--qkv-words to check every active producer, projection and context
against the primary kernel. The full visit must still match at every
rank and on trace replay. Estimate 0.15 agent h and 0.04 device h
for the correction and its two precision regressions.

Thirty offline RISC builds covered the original options, the no-cache
variant, the scaled bank, grouped gate calls, ordinary and wide
projections. The serving schedules at B1 and B16 were compiled before
and after the change. Of 35,799 instructions in the PACK, MATH and
UNPACK disassemblies, 35,798 matched byte for byte. One B16 UNPACK
integer ADD at 0xb5c commuted its inputs (t0 and s1) with the same
destination. No serving option was changed. The regression host test
checked 36 schedules, 15 invalid option sets and both sign/format
branches. About 0.11 agent h through these checks.

## Reproducing and fixing the cached B1 controller drift

Log `7032d04c2f-1797651471`, 0.0060 device h. The pre-fix word
comparison failed on the first controlled visit, 18. Compared with
the streamed signed BF16 projection, folding QKV with tiny heads
changed 13,652 of 13,824 controller stripe words on every rank.
Thus the first difference preceded QKV. Each rank then changed
2,150 entries of the QKV sum and all 2,304 pre-reduction WO entries.

Log `065a1c2da1-1797653126`, 0.0129 device h. With the matmul replay
restored, visits 18, 21 and 23 all passed. Nine complete comparisons
matched across ranks and trace replays. All 72 word snapshots across
the four variants reported zero differences. The residual and output
relative errors at visit 18 were 1.897 and 1.352 ppm. Each timing
below is for the complete uninstrumented B1 visit in µs.

| Visit | Cached heads | Gate input masks | Uncached heads | Streamed QKV |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 384.24 | 356.84 | 397.20 | 426.94 |
| 21 | 379.62 | 368.48 | 382.27 | 436.47 |
| 23 | 387.20 | 357.35 | 389.72 | 434.95 |

## Wide output benchmark

Log `d27c293580-1797652603`, 0.0122 device h on the graph integration
queue. All 240 WO comparisons passed across visits 18, 23, 0 and
47. Each result matched the narrow reference on the first
16 rows and every final output matched the corresponding wide
baseline. Relative error against FP64 was 2.507–4.568 ppm in BF16
and 0.691–1.791 ppm with signed half weights.

| Rows | BF16 WAVE + FUSE µs | Saved µs | Half WAVE + FUSE µs | Saved µs |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 157.73 | 8.97 | 156.25 | 17.95 |
| 512 | 398.62 | 165.72 | 408.33 | 165.45 |
| 2048 | 1365.35 | 782.58 | 1363.21 | 769.64 |

The columns give median times and median paired differences. At 2048
rows INK_WO_MASK_WAVE with INK_WO_FUSE achieved 85.3% and 85.5% of
the 1.165 ms floor. INK_WO_MASK_BLOCK with the same fusion was within
5 µs. Most of the gain came from double buffering. The single-bank
BF16 WAVE kernel took 2075.74 µs, versus 1371.51 µs with two banks
and no fused reduction. A projection active on all 48 visits would
save about 0.60 s over 32K rows at the measured BF16 WAVE + FUSE rate.

## Compact QKV row masks at two and four active rows

Estimate 0.16 agent h and 0.035 device h including decoder
comparisons. INK_MASK_QKV_ROWS retains the compact two-bank layout
and the order of every matrix operation. Save the first tile's input
fragments in CB0 before overwriting compact CB2 in descending face
order. Load the same 16 columns from each token into a vector and
store all active tokens in one instruction for each lane. Move the
token offset inside the lane offset in the final signed FP32 sum.
The option requires INK_FOLD_COMPACT and is removed wherever the
folded product is absent.

At B4, 288 faces each need eight vector stores instead of 32. The
output is still 294,912 bytes per worker, so the 16-byte-per-cycle
write floor is 13.65 µs. An additional 36,864 bytes of source reads
bring the serial L1 floor to 15.36 µs. The FPU floor is 6.83 µs
for 144 products. Target 12–25 µs per B4 visit and 4–10 µs at B2,
or up to 1.20 and 0.48 ms per 48-visit step. The host test verified
2,211,840 mask values against scalar indexing, the first overlapping
tile, signed and unsigned reductions, 960 schedules and three missing
dependency cases. Keeping the register group live across iterations
removed a redundant whole-register copy at B2. A repeating 0xfe
skip bitmap for lane zero kept seven predicates resident without
spilling the eighth on every face.

Thirty offline RISC builds across both widths verified the selected
expansion with and without the companion projection folds, including
unsigned BF16. None of the PACK disassemblies retained a predicate
spill, full-register spill or full m8 move. About 0.15 agent h through
these checks.

## Overlap compact activation expansion with QKV

Estimate 0.12 agent h and 0.035 device h. In the folded product,
PACK currently publishes all 72 activations before UNPACK begins
the first 24 matrix columns. INK_QKV_PIPE places each eight-stripe
input group at the start of its own 24-tile region in CB2. Each
region expands in descending order as before. Publish 24 tiles of
CB0 at a time, keep CB2 until all 72 products have read both banks
and leave MLP input contiguous. The controller replay's streamed
reference drops the pipeline along with folding.

This layout needs no new storage or transfers. The 144 products take
6.83 µs at peak. The serial B4 minimum of 15.36 µs for expansion plus
6.83 µs for math drops to 17.64 µs if all but the last 48 products
overlap. UNPACK and CB handoffs could expose more time, so target
5–12 µs per visit or 0.24–0.58 ms over a 48-visit step. The schedule
allows contiguous B1 pulls and compact B2 or B4 reads only. The host
test checked 4,792,320 masked words including every alias boundary
and both multirow layouts. There were 2,880 valid schedules and two
missing dependency cases. Thirty final offline RISC builds passed
without whole-vector PACK spills. Both row-mask binaries avoided
predicate spills and full m8 copies. About 0.10 agent h to this point.

## Controller contribution to 128-token prefill

Estimate 0.06 agent h and 0.025 device h. At 128 tokens, a controlled
QKV uses twelve 32-row groups spread over sixteen groups on four chips.
The replicated MLP uses four, one per group on each chip. Both require
two sequential mixes of 16 rows. Eighteen masked controller visits
therefore put 72 mixes on the critical path with a visit 36 cutoff.

At the previously measured 36.11 µs per down projection the ceiling
from moving to the 6.83 µs paired math floor is 2.11 ms. Subtracting
17.53 µs for measured paired projection and 4.07 µs for added scatter
gives a target of 1.04 ms across the prompt. A visit 24 cutoff leaves
one third of this saving. These are bounds for controller work alone.

Extend the distributed probe's existing replicated and grouped checks
by comparing both results to an additional replicated reference without
INK_CTRL_SPLIT_DOWN, INK_CTRL_BLOCK or INK_CTRL_REUSE. Keep the same
signed scaled QKV, input masks and nonrepeating rows. In 64 simulated
runs the extra check caught a forced mismatch shared by both candidate
kernels. Preserve all prior tolerances and instrumented replays.

## Folded projection math dispatch

Estimate 0.08 agent h and 0.015 device h in the same comparison as
the pipeline. INK_FOLD_RUN keeps UNPACK's two tile pairs per weight.
With a single destination, the row MOP can retain its destination
offset across a full weight bank. Issue 48 matrix operations per
math call for QKV, 16 for WO and 12 for controller down. On a
controlled visit the three stages plus a second down projection
use 18 math calls for 336 matrix operations. The 15.93 µs aggregate
math floor is unchanged. At 8–25 saved cycles per removed dispatch
the exposed gain is bounded by 1.88–5.89 µs before PACK overlap.

Host checks covered 3,840 schedules and preserved the order, operand
bank, offset and destination of all 264 matrix operations of one QKV,
WO and down product. Forty-five offline builds passed with and without
the QKV pipeline, without PACK vector spills or row-mask predicate
spills. About 0.07 agent h through the offline checks.

## Face order for compact multirow QKV pulls

Estimate 0.10 agent h and 0.01 additional device h. In the narrow
reader schedule, QKV stripes occupy bytes 0–1535 of CB7 at B4. The
MLP stripe starts at byte 4096. INK_MASK_QKV_FACES copies the QKV
stripe to byte 2048 in tile, face, row order before publishing CB7.
This keeps the transfer count and buffer size unchanged. Each consumer
can read a full face in a single vector, including the first face.
Descending writes cannot overwrite an unread face, so the new path
omits the temporary CB0 copy.

The B4 transpose reads and writes 1536 bytes on each producer, a
0.14 µs local traffic floor at 16 bytes per cycle. Across 288 faces
a consumer avoids 864 separate short loads and the associated address
calculations. All eight predicates fit in registers. The expansion
traffic floor stays 15.36 µs at B4. Target 3–6 µs per visit, up to
0.29 ms over 48 visits. The host test verified 4,423,680 words with
and without the pipeline, including CB7 bounds, all raw faces and both
mask banks. It also checked 3,840 schedules and three missing dependency
cases. Thirty final offline builds passed without whole-vector PACK
spills, predicate spills or full m8 copies. About 0.08 agent h through
these checks.

## Signed controller replay after restoring matmul

Log `065a1c2da1-1797655139`, 0.0117 device h. The signed scaled B1
configuration that previously stalled in the second gate completed all
nine comparisons. The 72 stage snapshots had zero changed words across
all ranks. Each instrumented result and every trace replay matched the
ordinary run. The table reports complete visit times in µs. At visit 18
residual and output errors against FP32 were 1.637 and 1.301 ppm.

| Visit | Cached heads | Gate input masks | Uncached heads | Streamed QKV |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 328.92 | 303.47 | 327.20 | 374.31 |
| 21 | 325.81 | 314.82 | 329.58 | 383.67 |
| 23 | 345.07 | 312.80 | 334.04 | 377.52 |

INK_CTRL_UP_INPUT saved a median 25.45 µs while preserving the same
4.55 µs up-projection math floor per call. This is a paired comparison
of entire visits. It includes the rest of the decoder and does not
isolate the up projection.

With INK_QKV_PIPE, INK_FOLD_RUN and INK_MASK_QKV_FACES all absent,
compare the four changed kernel sources from `c059731fbf0` against
`21703e10819` with the remaining sources held at the latter revision.
All 134,214 instructions from the five offline RISC binaries at each
of the five serving widths were byte-identical. With the signed compact
probe instead, the only differences in 123,154 instructions at B1, B2
and B4 were two independent PACK loads exchanging places at B2 and B4.
The words were 00452683 and 00052303, loading a3 from offset 4 and
t1 from offset 0 of the same address. About 0.06 agent h including
all 80 builds.

## Compact controller and WO text budget

Log `c059731fbf-1797657101`, 0.0113 device h, completed five exact
comparisons at visit 18. The B2 baseline took 485.79 µs. The controller
fold alone saved 18.05 µs and WO alone saved 10.86 µs. Both saved
27.08 µs. At B4, 634.96 µs baseline, they saved 1.84 µs and 0.63 µs
separately. The two B4 folds together required 174,016 bytes of kernel
configuration space, exceeding 171,104 by 2,912 bytes. The runner reset
the devices after this JIT failure. The remaining comparisons including
the QKV options did not execute.

Estimate 0.06 agent h for a compile-time correction. In descriptors
that explicitly request INK_MASK_FOLD_ROWS and compact multirow
stripes, the compiler now knows that both inputs have at most four
active rows. Keep the same matrix operations and omit the unreachable
full-width fallback for those two shapes. Other schedules still test
the row count. No L1 allocation or setup limits change.

Across 24 offline RISC builds the resulting UNPACK, MATH and PACK
instructions together shrank by 5,236 bytes at both widths, or 6,400
with the three QKV options. The first saving would leave 2,324 bytes
against the observed limit if reproduced exactly by the linked device
program. Another 21 builds checked both options combined, each alone
and B1. About 0.06 agent h to that point. Keep INK_MASK_FOLD_ROWS
out of the subsequent pipeline comparison pending a fresh device test.

## 128-token prefill decision

The 16-row measurements in `651a644499-1797641763` imply 36.11 minus
17.53 minus 4.07 or 14.51 µs saved per mix. At four serial mixes per
controlled visit the corresponding 128-token controller estimates are
0.348 ms for six visits with local masks and 1.045 ms for eighteen.
At the paired 6.83 µs math floor and zero extra scatter, the bounds are
0.703 ms and 2.108 ms. These estimates cover down projection only.
The extra 128-token hardware check was skipped to preserve time for
whole-graph validation. Its projected impact was about 0.5% of initial
response time. The enhanced distributed probe remains available. The
cost was about 0.04 agent h for the probe and estimate, zero additional
device time.

## Four-row projection results

Log `21703e1081-1797659636`, 0.0332 device h. The signed compact
decoder passed all 90 paired comparisons across 108 launches on
visits 18, 23, 0, 5, 41 and 47. Traces matched their ordinary outputs,
all four ranks agreed, and shared rows agreed across B1, B2 and B4.
All timings below are median paired savings for complete visits in µs.

| Width | Base median | Masks | Masks + pipe | Masks + run | Masks + pipe + run | All four |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 230.51 | 0.99 | 3.77 | -0.40 | 0.99 | 4.72 |
| 2 | 359.90 | -23.85 | -20.11 | -23.25 | -19.27 | -13.56 |
| 4 | 528.18 | 4.56 | 7.97 | 2.58 | 8.88 | 15.78 |

The four options are INK_MASK_QKV_ROWS, INK_QKV_PIPE, INK_FOLD_RUN
and INK_MASK_QKV_FACES. At B1 the schedule removes the row and face
options, so the repeated combinations give a measure of timing spread.
At B4 the complete option set saved 17.70, 15.60, 15.40, 15.96, 5.98
and 17.57 µs in visit order. Neither B2 nor B4 used the optional down
or output folds on this run. The B4 pipeline gain includes work outside
the 4.55 µs ideal overlap of the 144 products. The face-major layout
and dispatch changes account for much of the remaining gain. With a
24-visit cutoff this projects to 0.665 ms saved per B4 step. Applying
the same three phase means to a 36-visit cutoff gives 0.723 ms. These
are projections from a short-context decoder probe. End-to-end serving
and the six-bank schedule need separate measurements.

## Width-specific decoder selection

Estimate 0.10 agent h, no additional device use. INK_QKV_FOUR selects
the complete four-option combination only for a four-row trace. It
requires INK_BATCH_STRIPES, INK_BATCH_READ, INK_FOLD_BATCH and
INK_FOLD_COMPACT. Leave the switch absent from serving by default.
The regression in `tests/test_mixed_cache.py` checks all 48 visits and
five widths, including ordered direct experts and both cache transitions.
A wider host check compared 1,680 scheduled visits with either the
explicit four options or the previous schedule. All passed, as did
four missing-dependency and four duplicate-option cases.

Offline builds used `49fd36dad82` with the candidate v334 flags and
the new switch. Each number is the sum of native instruction bytes
across the two data-movement and three compute RISCs. The last column
subtracts 2,096 bytes of configuration at the previously measured
171,104-byte limit. Final linking, relocation and live device metadata
can change the available margin.

| Four-row schedule | Baseline bytes | Switch bytes | Estimated margin |
| --- | ---: | ---: | ---: |
| Visit 0, ordered direct with eight KV planes | 163376 | 161820 | 7188 |
| Visit 18, folded experts with six KV planes | 164788 | 163848 | 5160 |
| Visit 41, resident four-plane suffix | 140500 | 139768 | 29240 |
| Visit 5, ordered prefix disabled | — | 162224 | 6784 |

All 35 offline builds passed without whole-register PACK spills.
No additional device replay was run with v334. The directly measured
decoder used the same four options with the earlier four-bank schedule.
About 0.07 agent h for the selector, measurements and host checks.
