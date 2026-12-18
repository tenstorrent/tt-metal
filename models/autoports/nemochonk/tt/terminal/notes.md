# Embedding and output projection

Work began 2026-12-18 01:31:45 UTC. Estimate 1.25 agent hours for the B1 paths and checks,
0.75 for batched, 0.5 for a sharded embedding option. Hardware tests go through the parent.

At the QB2 512 GB/s per-chip peak, a BF16 TP4 vocabulary shard of 65,536 × 3,072 weights
(384 MiB per chip) costs 786.432 µs per step. FP32 output adds 0.512 µs per user.
The FPU floor for 32 workers at 1.35 GHz and 8-row HiFi4 is
2,048 × 96 × 16 / (32 × 1,350) = 72.82 µs per 8-row block. Plan one program.
Start 4 readers per bank streaming triple-buffered columns as the flat core mixes and
RMS-normalizes all rows. Preserve FP32 accumulators and write all 262,144 logits per user
directly to the sampler's 4 KiB pages. Use two 8-row tiles for 16 users so each weight
is read once. The flat format of residuals is contiguous [batch,3,3072].

A replicated embedding is 1.5 GiB per chip. Its ideal DRAM cost is 0.012 µs per user,
negligible beside program launch, random-read latency and local copies.
Column splitting to 384 MiB per chip costs 0.003 µs per user at peak DRAM and requires
delivery of the remaining 4,608 bytes per user. Use the 1D ring, one 1,536-byte packet
in each direction per row, with the send and the reads in one program. Enforce
all-rank arrival before reusing receive slots in consecutive invocations.

## Related sampler check

Parent ran f71700b4f1 on all four ranks using synthetic logits. Greedy B1 and B16
measured 27.943 and 271.756 µs. Card sampling B1 and B16 measured 43.625 and
500.984 µs. Logit read floors are 0.512 and 8.192 µs. Results include token feedback
and position update. These are isolated program timings.

## Host checks 01:38 UTC

Initial code and host checks took 0.11 agent hours. Inverting all four real output
weight shards recovered the BF16 checkpoint bitwise. The readout and scatter address
maps recovered row indices at B1, B2, B4, B8 and B16. A host precision probe at
positions 0, 17, 235, 511 and 0..15 with BF16 boundary residual and BF16 post-norm
activation rounding had maximum KL 1.53e-5 and relative L2 0.0042, matching all top
tokens against saved FP32. This probe used FP32 arithmetic inside the norm and
projection. It isolates boundary rounding and does not measure TT arithmetic.
The standalone test also checks that replay and the first row across buckets are exact.

## Split uploads 01:41 UTC

The f97f64e97a stand-alone probe printed only "upload embedding" for over 120 s. It
had separate host conversion and device upload and a single 1.5 GiB allocation per rank.
The log did not distinguish a transfer stall from a first-op stall. Split the embedding
into 16 row ranges, each 96 MiB replicated or 24 MiB in the TP4 option. Lookup selects
a base address with the high four bits of the token. Added an explicit "embedding uploaded"
message, first and last token from every range, and --tp-embedding. The output weight
is also split by reader ordinal, with the default 4 readers requesting 96 MiB per transfer
per rank. CPU checks recovered every output weight and all 32 boundary IDs exactly.
Actual time 0.16 agent hours so far. The sharded option uses a pre-write arrival barrier,
one multicast in each direction per row into the first wide stream, and a completion
increment on each sender's last packet before duplication to the other two streams.

## QB2 tests 01:47 UTC

The original single-transfer replicated trial exceeded the watchdog. Split TP4
successfully ran the checks and saved 1.125 GiB per chip, so TP4 is now the only path.
The option --tp-embedding from the validation commits is implicit in the current CLI.
Parent-run traces on b010dc9a4b (.work/1797558448-b010dc9a4b/output.log)
had identical eager and replay results and identical first-row logits across buckets.
Every tested embedding, including the first and last token of each of 16 segments,
matched BF16 exactly on all four ranks.

| Rows | Embedding µs | Head µs | Weight bandwidth / peak |
|---:|---:|---:|---:|
| 1 | 5.125 | 906.560 | 86.75% |
| 2 | 5.557 | 909.876 | 86.43% |
| 4 | 6.354 | 912.908 | 86.15% |
| 8 | 8.409 | 954.254 | 82.41% |
| 16 | 11.243 | 1126.099 | 69.84% |

B1 checks at 0, 17, 235 and 511 and B16 at positions 0–15 matched all 20 top
tokens from the FP32 teacher, with 19 distinct positions. Maximum KL was 0.0000820.
B16 KL mean was 0.0000206 and p95 was 0.0000537. Maximum relative logits L2 was
0.006287. The checker now computes cosine and gain statistics in FP64 to remove
FP32 reduction artifacts above 1.0. At B16 up to 340 µs of the head is above
the DRAM weight floor, including serialized readout of 16 users on one core.
Independent readout cores would require scattering and synchronizing the normalized
rows. Across all layers this saves at most the gap once per generated step.

Parent-run acbd541fd7a (.work/1797558375-acbd541fd7/output.log) chained the head,
card sampler and sharded embedding using fixed last-layer residuals. Traces took
956.583 µs at B1 and 1763.382 µs at B16. The checks at step 1 and 194 matched CPU
sampling of the TT logits, advanced positions and the next embedding, on all four
ranks. This covers the three endpoints, excluding transformer layers and HTTP.
Elapsed agent time through all-bucket verification was 0.27 h including queue waits.
The earlier serving.check_server recheck on de780ca994 also verified clean shutdown
with the 45-second timeout.

## K32 streaming recheck 02:21 UTC

The 96-tile K sweep now consumes three 32-tile windows with four windows
of storage per worker. This cuts B16 static weight buffers by 320 KiB
and leaves 360 KiB total static CBs per projection worker. At df0304bd38
(.work/1797560447-df0304bd38/output.log) projection times were 881.147,
894.625, 908.485, 949.256 and 1095.240 µs at B1/2/4/8/16. Weight reads
reached 89.25% peak at B1 and 71.80% at B16. All 34 top tokens matched
FP32 (19 distinct positions), max KL 0.0000820. Replays and first-row
checks were exact. Feedback with card sampling and embedding took
931.096, 989.179, 1074.474, 1249.981 and 1667.856 µs, with position,
token and embedding exact after 194 steps.

## Distributed decode endpoints 02:30 UTC

Estimated 0.20 agent hours for code and 0.10 for verification. The flat
B16 endpoint and normalization buffers use 288 + 96 KiB on the lead core.
Reuse the existing per-row wide residuals and borrow 96 KiB of a 160 KiB
projection workspace. This saves 224 KiB of persistent lead-core L1. A
temporary 96 KiB CB holds the ring-gathered embedding before the lead
core writes all three streams onto the row core. The head reads each
18 KiB residual to local scratch. At 32 bytes/cycle each B16 transfer
has a 6.83 µs lower bound at 1350 MHz, versus the 786.432 µs weight-read
floor. Keep the same program count and arithmetic. Verify the full
vocabulary and all three embedded streams against contiguous decode.

## Output precision experiment, 03:45–03:51 UTC

Estimated 0.20 agent hours, actual 0.10 before queued checks. The 384 MiB
BF16 output matrix per chip has a 786.432 µs floor at 512 GB/s. A
measured 897 µs leaves about 111 µs of non-overlapped work. Changing
weight storage has more potential than reducing that overhead.

The mixed pilot keeps the first 1,280 entries of each 8,192-token bank
in BF16. One reader takes those 40 columns and three take 72 columns
each in BFP8_B. The sizes per K tile are 81,920 and 78,336 bytes.
This saves 151.875 MiB per chip. All-BFP8_B saves 180 MiB. Both keep
the final residual, normalization, FP32 accumulator, output order and
FP32 sampler inputs unchanged. The BF16 default uses equal widths.

The CPU experiment used 482 scored short positions, BF16-rounded layer
70 residuals and readout, and FP32 matrix multiplication. Its BFP8_B
estimate groups 16 adjacent output tokens at fixed hidden channel, as
in the transposed tiles. The following metrics compare to FP32 teacher
logits. This estimate omits device rounding and kernel arithmetic.

| Storage | Floor µs | Mean KL | p95 KL | Max KL | Correct top token |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 786.432 | .00000443 | .0000180 | .000211 | 482/482 |
| Mixed | 475.392 | .00004960 | .0002165 | .000358 | 482/482 |
| BFP8_B | 417.792 | .00007342 | .0002947 | .000811 | 481/482 |

Reproduce the approximation from the checkout with
`python -B -m models.autoports.nemochonk.serving.head_precision "$short"`.
The host layout test inverted every reader and bank of all nine supported
reader and precision combinations with unique entries and verified
BF16 was unchanged. Queue `tt.terminal.check "$short" --part head
--head-precision mixed --batches 1 4 16` and repeat with bfp8. These
use the original isolated head thresholds. Check short and long teacher
KL and the served path before considering any default change.

The mixed pilot at 1797566585-e4e7736064 took 553.320, 588.944 and
785.588 µs at B1, B4 and B16. B1 reached 85.92% of the 512 GB/s
ceiling. All 24 top tokens over 19 distinct positions matched the FP32
reference. Maximum KL was 0.0003017. Replays and first-row equality
were exact. Relative to the earlier B1 BF16 check at df0304bd38 the
projector saved 327.827 µs. The default remains BF16 pending broader
accuracy tests.

All-BFP8_B at 1797567374-59d6729848 took 507.713, 538.885 and
654.510 µs at B1, B4 and B16. B1 reached 82.29% of peak bandwidth.
Maximum KL was 0.0004077 on the same subset. All 24 top tokens matched
and replay was identical. The marginal B1 saving over mixed precision
was 45.607 µs. This isolated subset does not establish the end-to-end
precision choice.

### Parallel sharded readout experiment

Estimate at 12:28 UTC 0.16 agent h. The B16 BFP8_B projection took
654.5 µs in 1797567374. Independent input weights bound it at 417.792 µs.
Serial readout computes 16 independent BF16 mixes and normalizations on
one worker. Its scratch buffer supplies 32 × 96 KiB to the projection
workers, about 73 µs even with a full 32-byte port at 1.35 GHz. B1
measured 507.7 µs, giving a target of 90–160 µs saved on B16.

The experiment assigns each row its own readout core. Each worker
normalizes one row with the unchanged arithmetic, writes one stripe
per active group member and signals the leader after all writes finish.
The 16 stripes each hold 6,144 bytes. The projection workers gather
them into the same tiny-tile layout as before. The leader also
materializes the original diagnostic scratch. This adds 6 KiB of static
CB storage, no new persistent allocation, and no changes to output
precision, reduction order, sampling or prompt execution.

At 12:31 UTC the probe took 0.05 agent h. A CPU-only C++ mock ran
the new prepare and projection read kernels with unique input bytes,
simulated synchronous NoC transfers and all 32 projection readers.
Both the leader scratch and every receiver matched the conventional
transpose for B2, B4, B8 and B16. The mock checks address and layout
arithmetic. Device validation must still check compute and synchronization.
The latest resident B16 baseline at 1797596915 measured 679.41 µs for
the head and 187.97 µs for the sampler.

Run `tt.terminal.check_sharded --parallel-readout --head-precision bfp8
--goldens "$short" --batches 2 4 8 16`. This keeps the existing
contiguous comparison and checks every BF16 readout value and FP32
logit by integer bit pattern against the serial sharded program, on
both embedded tokens and saved layer-70 residuals.

The hardware check at 1797599586 passed, including normalized input
and output comparisons on all four ranks with the BFP8 projection.
Sharded multi-user decode now uses the parallel path. B1, prompt
readout and contiguous diagnostics keep their original kernels.
The probe also retains the serial sharded comparison.

| Bucket | Serial µs | Parallel µs | Saved µs |
| --- | ---: | ---: | ---: |
| B2 | 520.468 | 515.324 | 5.144 |
| B4 | 537.903 | 519.720 | 18.183 |
| B8 | 574.357 | 543.279 | 31.078 |
| B16 | 659.133 | 575.792 | 83.341 |

Estimate 0.03 agent h to assess the remaining head and sampler
overlap and its bound before any further engineering.

At 13:15 UTC the overlap review used 0.02 agent h. Defer fusion.
The B16 greedy pass took 88.96 µs on 1797585951. After the TP merge
and synchronization, local peak work may account for 55–70 µs. The
second scan must wait for the complete vocabulary cutoff before
applying the position-indexed Gumbel draws. An exact implementation
could overlap the first scan by sending successive 128-column
regions to 32 extra workers. They would still need to preserve all
FP32 logits and pass roughly 40 KiB per chip of IDs, scores and bounds
into the sampler. Estimated net gain after draining the last region,
transferring the bounds and conditional penalty handling is 30–50 µs,
or 0.13–0.22% of B16 decode.

### Native 16-row readout

Estimate 0.06 agent h. Compare one 16×32 activation tile with two
8×32 tiles for the sharded B16 head. Both layouts use 96 KiB input,
136 KiB streamed BFP8 weights and 8 KiB output staging. The existing
16 readout helpers still divide the normalized vector into 16 equal
stripes. The 32 projection workers now unpack 6144 BFP8 weight tiles
apiece, down from 12288 unpack calls. K order and HiFi4 arithmetic
stay unchanged. At 32 cycles per 16-row product the FPU floor is
145.64 µs per worker. BFP8 weight traffic is 213909504 bytes per
chip, a 417.792 µs floor. The 575.792 µs B16 measurement is 32.513 µs
above B8 with the same weights. Expect a 10–30 µs saving if duplicate
unpack is a bottleneck. The savings may vanish under DRAM reads.

CPU preparation took 0.04 agent h. All 40 batch and layout
combinations selected the expected grouping. A C++ mock of
`prepare_parallel.cpp` and `scatter.cpp` checked the normalized
scratch, every byte reaching 32 readers and all 65536 FP32 output
addresses per row for both layouts. The host comparison transforms
only the normalized diagnostic, mapping all 49152 elements between
face layouts. Logit checks still compare the original FP32 bits.

Run `tt.audit tt.terminal.check_sharded --parallel-readout
--native-16 --head-precision bfp8 --goldens "$short" --batches 16`.
The check measures both sharded variants against the serial reference
and keeps the contiguous embedding control. The native path remains
disabled in the serving model until device comparison.

Job 1797605638 passed eager and traced B16 sharded comparisons, including
the three independent layer-70 residuals. All four ranks matched bitwise
on BF16 normalization and FP32 logits. The BFP8 head measured 660.354 µs
serial, 584.443 µs in two groups of eight, and 572.280 µs in one group
of sixteen. The DRAM floor is 417.792 µs, leaving 154.488 µs. The
12.163 µs paired saving is 2.1% of head time. The native sixteen-row
layout stays opt-in pending an end-to-end check. Review took 0.01 agent h.
