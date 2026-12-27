# Mamba measurements

All timings use a local frozen snapshot of HEAD, hybrid layers with full
original checkpoint weights, four Blackhole chips, one rank per chip.
Times below refer to the 23-layer mixer's kernels and per-layer traces.
The model report covers end-to-end changes. A standalone speedup still
needs a served-path check. See ../reference/README.md for CPU artifacts.

## Construction

* Decode estimate 1–2.5 agent-hours, actual 0.22 h to the first passing
  isolated layer, then 0.13 h in overlapping tests. Started 01:43:50 UTC
  on 2026-12-26. The design follows the in-tree DeepSeek B1 fused decoder
  block, keeping inputs, projected intermediates and reductions local to
  one TT program. Each rank owns 16 complete 64-channel heads, two
  512-channel RMS groups and independent recurrent states. A 32-channel
  worker owns four 32 by 32 fp32 state tiles. User slots are one-based in
  the allocation. Slot zero holds immutable initial conditions.
* An initial layer-zero test gave PCC 0.456 and relative L2 error 1.635.
  Debug outputs at 26985dd65f7 showed the second 16 channels of each
  stick duplicated the first. Reading aligned 64-byte rows before
  splitting them across tile faces in L1 fixed it at bf1a73015d1.
  Debug outputs were removed at f5043519eb3. The B16 layer-zero test
  passed eight consecutive positions and reset. At f7c125c738a all 23
  B1 layers passed positions 0 through 127, reset, and continuation
  from the fp32 HF recurrent cache after 63 tokens. Each position checks
  the mixer plus projections and the full residual stream separately.
  The 6118 checks gave minimum PCC 0.99976832, gain 0.98549 to 1.00724,
  maximum relative L2 error 0.0219169. Median time before TP reduction
  was 453.333 microseconds per layer, range 450.322 to 456.039.
* SSD prompt scan estimate 1 h, actual 0.17 h (01:57:45 to 02:08:06).
  Each chunk has 32 token rows. Compute the lower-triangular weighted
  C Bᵀ product once per chunk per worker, then combine its action on dt X
  with the decayed output from the carried state. Only that GEMM operand
  is rounded to BF16. The state update uses the full fp32 carried matrix,
  the same cache layout as decode. At b917cb4ec5d all 23 layers passed
  the 128-token test including the final state and convolution histories
  with maximum relative L2 error 0.0117349, minimum PCC 0.99993056.

## Optimization ledger

Each timestamp is the wall-clock register of a writer, active cores 0
through 31 across four ranks. Sums below combine median stage durations
and need not match the median whole-program trace. The host uses a
32-instance trace and takes the median of seven replays. Reproduce with
`python -m models.autoports.nemotron_cascade.tt.test_mamba --benchmark`
or `--batch 16 --stagger --steps 32` via the device-job wrapper. The
prefill counterpart is `tt.test_mamba_prefill --benchmark`. Independent
shared projection changes affect all reported whole-program times.

* Direct pulls, estimate 0.25 h, actual 0.10 h including the parallel
  SSD change and device queue (02:08:20 to 02:15:46). A B1 recurrent
  worker reads 512 bytes of shared B/C, 128 bytes of dt and decay,
  and 1024 bytes for its RMS group. Each of 84 projection workers
  needs only 2048 bytes. The B1 state floor per chip per token is
  524288 bytes read at 512 GB/s or 1.024 microseconds, plus as many
  bytes written. At b917cb4ec5d the three broadcast windows alone
  cost 104081, 97779 and 86983 cycles, including convolution and
  gated readout. Replacing them by local peer reads was expected to
  remove over 200k cycles at B1. At 26ab627b79b B1 dropped from
  303750 to 34990 cycles in the mixer. The traced layer before TP
  fell from 552.217 to 332.550 microseconds. B16 dropped from 620.905
  to 414.132 microseconds, and passed 32 staggered steps. The B1
  output pull itself took 4708 cycles and the three barriers about
  3400 total. Single-use source CBs remain live while peers read.
* At T128 per-rank mixer DRAM transfers include 663552 bytes of
  projected input, 262144 of output and 524288 each for state read
  and write plus constants and convolution history. Totaling those
  main accesses gives 3.856 microseconds at 512 GB/s. Two repeated
  multicasts per chunk suggested a saving of about 4 x 100 us from
  the original f8289c03ce7 631.987 us. Direct pulls at 752e4ea084e
  measured 145.890 us. T256 improved 1245.859 to 270.911 us. Layer
  zero mixer relative errors were unchanged at 0.003653 and 0.003777.
* Striped state update, estimate 0.25 h, implementation 0.04 h
  (02:15:29 to 02:17:49), device validation waited for the shared
  queue until 02:21:44. The unchanged sequential recurrence took
  174430 cycles at B16 after the first state update. Splitting 16
  users over three sets of 32 workers yields 6, 5 and 5 users,
  targeting about 100k cycles saved. The 261d172ecd6 staggered
  32-step test measured 71994 cycles for the same stage. The full
  mixer fell from 221154 to 128022 cycles, including the extra
  synchronization, with traced layer time 370.828 microseconds
  before TP. Unrelated shared projection changes also affected
  the whole-program time.
* Tail prompt support, estimate 0.25 h, implementation 0.04 h
  (02:19:32 to 02:21:23), validated 02:22:59. A prompt remainder
  could require up to 31 full decode launches. One masked 32-row
  block bounds the mixer portion near 40 microseconds at all
  remainders. The final metadata field at offset two denotes the
  number of live rows. Only these rows update the carried state and
  the convolution history. The test at 7581b8c92c3 passed layer zero
  against fp32 at lengths 1, 2, 3, 7, 15, 16, 17, 30, 31, 32, 33, 34,
  47, 49, 63 and 128. Two different paddings gave bit-identical active
  rows and final caches. Prompt SSD reassociates the recurrence, so
  a serial decode and a blocked prefill of the same tokens may
  differ in low bits. Stable partition boundaries matter for reuse.
* Sparse first projection gather, estimate 0.1 h, actual 0.03 h
  including lock wait (02:22:00 to 02:23:56). Fetch the single gate
  tile and at most one X/B/C/dt tile per worker. The upper bound on
  the saving was 79 out of 81 columns times the per-column transfer
  cost from the output gather. Estimated savings were 8k cycles B1
  and 25k B16. B16 first projection plus exchange moved from 111794
  cycles at 261d172ecd6 to 67325 at 6c654d53740. The B1 interval
  measured 76489 cycles at e8d87ddd4dc. Shared weight burst changes
  landed between these tests, so the difference cannot be attributed
  entirely to the gather.
* Snapshot hardware, estimate 0.1 h, actual 0.02 h (02:24:41 to
  02:25:57). Positive metadata index 3 supplies a restore slot at
  positive positions, index 4 duplicates updated state to another
  slot. These indices are one-based. Zero or negative fields disable
  the corresponding action. Saving 533504 bytes per layer per rank
  has a 1.04 microsecond DRAM floor. Restoring replaces a state read.
  At 2ae23e02c5c the cold and resumed paths matched bit for bit after
  a snapshot at 128 tokens and an intervening overwrite of the live
  slot. Tested final lengths 129, 130, 159, 160 and 256. Both cache
  tensors and every output row were checked.
* Narrow SFPU traversals and paired transpose, estimate 0.25 h,
  actual 0.13 h distributed between 02:16 and 02:26. Target savings
  at B1 were 7k cycles from the 4239-cycle convolution, 7670-cycle
  RMS and 3105-cycle operand preparation. At 2ae23e02c5c these
  measured 1622, 2340 and 2347 respectively. B1 mixer 37957 to
  27197 cycles vs e8d87ddd4dc, B16 131325 to 123996 cycles at
  f4182fbdcfd vs 6c654d53740. Output partials from all four ranks
  and final caches were bit-identical to their respective baselines
  after 128 B1 steps and 32 staggered B16 steps. This also checked
  the concurrent shared norm change. Whole layers before TP 121.728
  and 207.386 microseconds. At 1350 MHz the corresponding mixer
  intervals are 20.15 and 91.85 microseconds.

* Fixed row reduction, estimate 0.15 h, actual 0.04 h (02:31:50 to
  02:33:56), verified at 02:45:31 after the shared queue. Before the
  fix the same position 6 differed on rows 4 through 7 and 12 through
  15 in layer zero, 1304 BF16 output values across 4 × 392 × 2688
  values in the staggered test. Maximum difference 3.05176e-5.
  Repeating identical input on all rows showed identical convolution
  histories and recurrent matrices but differing outputs. Blackhole's
  merged four-group butterfly rotates each 4-row group to a different
  result lane, changing FP32 addition order. The fixed tree reduces
  groups independently with 1, 2 and 4 rotations always returning
  lane zero. It applies to both the shared input RMS and the gated
  group RMS. State-matrix rows enumerate channels, independent of
  the user index, so those retain the standard SFPU reduction.
  At 3048187156e all 392 staggered rows matched B1 bit for bit, and
  the B1 128-step partials, state and history were unchanged. B1 and
  B16 traced layer times before TP were 121.458 and 207.174 microseconds.
  Use `--dump /tmp/cascade-reference/solo.pt` on the one-user
  trajectory and `--batch 16 --stagger --steps 32 --solo
  /tmp/cascade-reference/solo.pt` to repeat.

* Decoder pipeline, estimate 0.25 h, 0.05 h to implement from 03:13:30,
  first device check 03:25:34 after the shared queue. For B16 five
  additional users per worker spent 75465 cycles on repeated update
  and vector preparation, leaving a target of 40k cycles if the next
  vectors and previous writeback overlap the current state arithmetic.
  At 35d307170c3 prefetching all six users, double buffering vectors
  and output state, and sending the gate directly to its consumers
  gave 40699 cycles for that interval. Whole mixer cycles went from
  123996 to 79967 at B16 and 27197 to 24127 at B1. The full layer
  before TP measured 156.311 and 70.902 microseconds, also including
  changes to the common projection code. After 128 B1 steps and 392
  active staggered B16 rows, partial outputs and both persistent
  caches were unchanged bit for bit on all four chips.

* SSD interior snapshots and NoC comparison, estimated 0.15 h.
  Actual implementation and check setup 0.06 h, device run 20 s
  after Slurm socket timeouts at 03:11:57 and 03:17:49 UTC and
  the queue. At 39131b09905 a snapshot taken 32 rows into 128
  and 128 rows into 1024 reproduced the saved FP32 state and
  history from stopping there. Reset and restoration also matched
  every live row and the final cache. Set metadata[5] to the local
  row count for a boundary strictly inside a prompt, otherwise
  nonpositive selects the final state. The 32-wide scan fixes
  boundaries independently of physical launch length.
  The faster interconnect measured by the decode weight stream
  suggested a 5–15 µs T128 saving from trying the opposite reader.
  Switching the SSD reader to NoC0 changed T128 135.798 → 124.699 µs
  and T1024 943.188 → 858.086 µs. Both routes matched exactly.
  Output relative L2 errors versus FP32 were 0.003653 and 0.003985.
  The decoder retained its own NoC selection.

* SFPU product fusion and row fanout, estimate 0.2 h, 0.09 h to
  implement and cross-compile, tested at f54f6f82a67. Four recurrent
  tiles took 5342 cycles at B1, with an arithmetic lower bound around
  1408 cycles. Fusing the two independent products followed by their
  rounded sum and output multiplication saved 939 cycles against a
  1500–2500-cycle estimate. B1 before TP changed 69.672 → 68.812 µs.
  B16 recurrence fell from 5268 + 40710 cycles to 4336 + 35876, but
  whole-layer time varied from 134.591 to 136.203 µs. Replacing the
  two B1 gathers, up to 6500 cycles recoverable, with full-grid
  multicast increased B1 to 211.640 µs and explicit unicast to
  73.410 µs. Every trajectory had identical partial outputs, history
  and state. Keep peer gathers.
* Compact SSD probe, estimate 0.15 h, 0.05 h active. Replacing a
  sparse 81-column staging buffer with two live columns allows a
  double-buffered input and three lagged copies while saving 77
  tiles. Pack the causal mask in pairs and reuse the carry exponential
  across two state tiles. Estimated T128 saving 19 µs from mask
  setup, convolution staging and exponentials. At f54f6f82a67 with
  NoC1, full T128 changed 135.675 → 121.488 µs and T1024 changed
  937.893 → 869.143 µs, all outputs and persistent tensors exact.
  The final block through convolution dropped 4314 → 2632 cycles.
* Counted SSD, estimate 0.15 h and 0.05 h to implement, c6156cac860.
  When metadata[6] is 1 for a 128-row prompt, metadata[2] is the
  total count of live rows. Every writer reads the same count for
  the two grid barriers and the reader publishes a matching loop
  bound to compute. The last live block uses the original per-row
  mask. This avoids up to three blocks of work while retaining the
  state and snapshot format. Ignore padded output rows.

* Overlap decode weight reads, estimate 0.15 h and active 0.06 h.
  The 381 → 453 GB/s split-stream result at c147e62b34e implies
  up to 5.81 µs saved on a 13.93 MB Mamba input projection.
  The writer issues the last part of each weight column during
  normalization and uses the existing activation-read barrier before
  publishing it. The compute kernel consumes the same K order.
  At c6156cac860 the complete layer before TP measured as follows.
  Every choice preserved all B1 and staggered B16 outputs on all
  ranks, convolution history, and FP32 state bit for bit.

| Writer K tiles | B1 µs | B16 µs |
|---:|---:|---:|
| 0 | 69.670 | 134.512 |
| 12 | 67.081 | 133.928 |
| 24 | 64.637 | 135.008 |
| 36 | 62.762 | 137.700 |

At 99587541dbe B1 uses 36 writer tiles and larger batches use 12.
The estimated B1 gain is 0.159 ms across 23 layers. At c6156cac860
counted prompt verification also matched a loaded prefix plus T32
calls, for valid lengths 1, 2, 31, 32, 33, 63, 64, 65, 66, 79,
95, 96, 97, 127 and 128. Both final and interior snapshots matched
in addition to all active outputs and the complete live state.

## Four-tile prompt projections

Estimate 0.75 h, started 02:34:40. For T128 read each column of
projection weights once and reuse it across four simultaneous
accumulators, including the matching B32 RMS tree. The 2592-column
Mamba projection has a 27.216 microsecond weight floor per rank at
512 GB/s. The 1280-column attention projection has 13.44 and the
shared output shape has 10.752. Useful FPU tile counts are 27216,
13440 and 10752 respectively per rank. At 64 cycles per tile product,
110 workers and 1350 MHz their FPU floors are 11.73, 5.79 and 4.63
microseconds. Relative to four launches, the compulsory weight
savings are three times the corresponding weight read. The output
program also sums the TP partials and adds the residual in FP32 with
ties rounded to even. It holds one pair of fabric connections for all
four row groups, alternating receive slots 0, 1, 0 and 1. Direct
partial mode also accepts MoE results.

* Initial implementation took 0.19 h. At 66c9153146c, the T128
  standalone projections matched four T32 launches exactly. Mamba input,
  attention input, Mamba post, attention post and direct MoE partial
  reduction took 335.017, 162.754, 258.637, 258.655 and 95.363 µs in
  traced loops. The memory budget for the resident sampler and ring
  helpers motivated double buffering 21 columns instead of storing all
  84. Estimated 0.1 h, actual 0.03 h, 344064 bytes saved per worker.
  At 3aab5a7f670 with both helper and sampler buffers live, the same order
  gave 419.578, 183.173, 257.214, 259.076, 96.433 µs, with all checks
  passing. Embedding input cost 464.885 µs in the first Mamba layer.
* The T128 Mamba input distributes 688128 bytes per worker. At 32
  bytes per cycle, a per-link lower bound is 21504 cycles versus
  433358 cycles measured for the peer gathers at 018aeec8946. Grid
  multicast was estimated to remove up to 0.30 ms here. Estimate
  0.1 h, actual 0.04 h. Measured 273755 cycles and 419.663 → 258.956 µs
  per program, Mamba post 262.827 → 184.820 µs. Attention projection
  regressed from 181.234 to 247.592 µs while attention post improved
  from 258.811 to 184.946 µs. The lower cost of gathering to 40
  attention projection workers motivates measuring alternatives by
  projection shape.
* FP32 residual T128 support, estimate 0.16 h, actual 0.05 h, including
  shared commit wait. Follow x and y dtypes, retain BF16 coefficient
  GEMMs and TP partials. Additional traffic per input or output tensor
  is 688128 bytes per rank, or 1.344 µs at peak. At e4345295df4 all
  grouped projection rows matched T32 exactly. Direct MoE TP reduction
  matched the CPU sum exactly. With NoC0 reads and full multicast, the
  corresponding five program times were 253.329, 241.246, 190.144,
  190.444 and 99.463 µs.
* T1024, estimate 0.3–0.5 h, actual 0.03 h to code, 0.11 h to first
  device check including queue. Reuse each weight column for eight
  successive groups in a single program. The Mamba input weight read
  floor falls by 7 × 27.216 µs compared with eight separate launches.
  Useful matmul work gives a 93.84 µs FPU floor, receiving all eight
  groups at 32 bytes per cycle takes 127.43 µs. At 5252ae1d168,
  `--length 1024 --fp32 --embed --read-noc0 --multicast --benchmark`
  passed every row against T32, TP equality, exact direct reduction
  and trace reproducibility, including a different row ordering in
  every group. Program times in the same order were 1872.078,
  1831.526, 1436.146, 1441.426 and 711.658 µs. Each post kept the
  two fabric connections open for 32 alternating TP exchanges.
* NoC and gather sweep, estimated 0.2 h. Actual 0.10 h to implement,
  0.22 h including queue and checks. The 24.121 µs single-row
  staggered NoC0 unicast probe at 74bf7760273 suggested 96.5 µs
  per 128-token gather instead of 203 µs with grid multicast or
  321 µs with peer reads. At 27264b28d91, every variant matched
  the baseline exactly including the FP32 residual. Times in µs
  below include the matmul and all non-gather work. The writer
  uses the opposite NoC from the reader.

| Operation | Read NoC | Peer reads | Grid | Striped | Staggered unicast |
|---|---:|---:|---:|---:|---:|
| Mamba input | 1 | 415.911 | 261.488 | 169.225 | 145.249 |
| Mamba input | 0 | 245.797 | 252.998 | 165.491 | 180.338 |
| Attention input | 1 | 182.960 | 246.404 | 166.250 | 92.763 |
| Attention input | 0 | 170.440 | 247.499 | 154.854 | 124.169 |
| Mamba output | 1 | 264.929 | 188.805 | 164.313 | 191.864 |
| Mamba output | 0 | 210.743 | 189.947 | 166.992 | 175.728 |
| Attention output | 1 | 255.724 | 187.265 | 167.194 | 189.526 |
| Attention output | 0 | 212.711 | 192.226 | 165.090 | 175.045 |

At 1f5953ecc9b the defaults select NoC0 unicast from 84 input
producers and NoC0 striped multicast from 32 output producers.
The two attention output striped choices differed by 2.1 µs,
within run variation.

* Paired TP experiment, estimated 0.25 h, 0.09 h active. The four
  row exchanges measured about 29k cycles each, and reducing the
  number of synchronization rounds to two targeted 1–2 ms across
  all layers at T128. Keep two fabric senders and give each row
  its own pair of receivers. The x=10 column uses 10 instead of
  four helpers, preserving the maximum 344064 bytes per core.
  At f54f6f82a67, T1024 with embeddings and FP32 residuals gave
  1066.240 and 671.600 µs for Mamba and attention input, 1079.791
  and 1076.189 µs for their outputs and 580.744 µs for direct
  MoE TP reduction. The earlier 5252ae1d168 trial used a different
  activation gather. Its directly comparable MoE reduction took
  711.658 µs. Direct reduction agreed with the FP32 rank sum
  on every row and the projection inputs matched B32 exactly.

* One-hop prompt forwarding, estimated 0.25 h, active 0.05 h including
  design and validation at c6156cac860. Sending 84 activation slices
  to every destination crosses the same links repeatedly. The resulting
  bisection bound suggested forwarding each slice from one worker to
  its next neighbor, ~16–28 µs of link traffic, for an estimated
  40 µs saving per Mamba input and 15 µs per output. Stage slices
  down the ten logical columns, then use nine synchronized hops
  along independent rows. Direction follows the writer NoC. A
  receiver forwards only the adjacent worker's prior contribution.
  Every column still accumulates in its original K order. All variants
  produced identical FP32 residuals and projected tile values including
  the embedded TP sum. The sweep used T128, FP32 input and no embedding.

| Operation | Prior µs | Vertical multicast, NoC0 writer | Direct, NoC0 writer | Vertical multicast, NoC1 writer | Direct, NoC1 writer |
|---|---:|---:|---:|---:|---:|
| Mamba input | 143.977 | 100.976 | 103.012 | 85.840 | 88.947 |
| Attention input | 92.344 | 80.480 | 78.876 | 73.980 | 72.082 |
| Mamba output | 163.860 | 129.906 | 130.166 | 127.099 | 126.207 |
| Attention output | 165.190 | 130.068 | 130.123 | 126.410 | 126.404 |

At e4f23a715d5 the grouped projection defaults use NoC0 weight
reads and NoC1 row forwarding, with vertical multicast for Mamba
input and direct vertical writes for the other projections. Direct
expert TP has no projection weight and retains its NoC0 writer.
The sum of the measured improvements over 23 Mamba and six attention
layers predicts 2.56 ms less at T128, pending a joined measurement.

## Expert matrix archive

Each projection of each expert layer has one local TTNN TensorBin file
per effective data type. Both routed and shared experts are included.
The first load uses the original checkpoint to build sharded weights and
publishes the complete directory by rename. A warm load maps the four
local shards directly and uploads the same packed tiles to the mesh.
Mutable caches, activations, traces and sampler state are never stored.

The default location is `/tmp/cascade-reference/weights`. To relocate it,
set `CASCADE_WEIGHT_CACHE` to a private local directory before starting
the process. Set the variable to `0` to bypass both reads and writes.
A BF16 up or down set occupies 30.86 GB across all 23 layers. Its
BFP8_B counterpart needs 16.40 GB. Both precisions for both matrices
take 94.52 GB. The archive never removes entries. It declines another
write if less than 12 GiB remains on disk.

The directory key includes the snapshot revision, checkpoint index
digest, source shard file identities and modification times, TT stack
source and patched base revisions, serializer and schema digest, TP4
mesh and packing version. File names identify layer, projection and
precision. A stamp binds each serialized tensor to its location, size,
inode and nanosecond timestamps. It detects file replacement or ordinary
modification, including an equal-size mutation in the CPU check. This
assumes a trusted local filesystem. The stamp does not checksum the full
payload. Increment `PACK_VERSION` for any change to the physical expert
representation. Unavailable or stale cache entries fall back to the
checkpoint, with a diagnostic for a rejected entry.

The single-layer experiment at f54f6f82a67 used `tt.test_weight_cache
--precision up down`. It serialized the actual converted sharded tensors
on the host before uploading. The first timed read followed fsync and
a file-local best-effort POSIX cache eviction hint. Warm times are
medians of three following reads. All four chip tensors matched after
the first and fourth read, for every entry.

| Projection | Precision | Assemble + convert + upload s | Write + fsync s | First read + upload s | Warm read + upload s |
|---|---|---:|---:|---:|---:|
| up | BF16 | 1.1870 | 0.5254 | 0.3385 | 0.0784 |
| up | BFP8_B | 1.1897 | 0.3090 | 0.1652 | 0.0421 |
| down | BF16 | 1.2850 | 0.5161 | 0.3464 | 0.0785 |
| down | BFP8_B | 0.7940 | 0.3104 | 0.1646 | 0.0419 |

The measured 16.9 GB/s memory-resident upload rate puts the 47.26 GB
mixed-precision set at a 2.80 s floor. At 23 times the single-layer
measurement, filling the archive once adds about 19 s and repeat
startup avoids about 54 s of expert conversion. This extrapolation
excludes all other model initialization. Estimate 0.25 h, measured
0.08 h active work on the probe and 0.06 h production integration
(8f1c53fc747), apart from the shared device and commit queues.
`tt.test_weight_cache --persistent` checks the full production path
against freshly packed values, then removes the expert coefficients
from the in-memory fixture to require a hit on the second lookup.


The initial production loader at 8f1c53fc747 sliced a TTNN Shape
as if it were a tuple. The first cache hit at b796f1e7f6a raised
a Python TypeError before decoding. The earlier transfer probe had
checked complete shapes and missed this additional guard. The fix
at c57a960995b converts to a tuple before slicing. The old standalone
test request pinned to 4d1820e18d9 was canceled while waiting on the
job lock, before any device access.

At c57a960995b both mixed-precision production-loader tests passed
on all ranks, bit for bit. BFP8_B up with BF16 down took 1.7016 s
on assembly and 0.0877 s on a hit. BF16 up with BFP8_B down took
1.2890 and 0.1638 s. These timings include the remaining layer
tensors. A full BF16 checkpoint initialization with four projection
files present took 96.19 s. The subsequent complete warm load took
9.84 s. The 46 BF16 archives occupied 61.73 GB, with about 620 GiB
free on disk after adding two BFP8_B sample projections. Loader correction
and validation estimate 0.05 h, active 0.02 h, about 0.15 h elapsed
including device contention.

## Combined grouped prompt path

The c57a960995b probe with `tt.test_prompt_projection --paired
--length 128 --fp32 --benchmark --embed` used the one-hop forwarding
schedule. Mamba and attention post times measured 103.617 and
104.545 µs, down from 126.207 and 126.404 µs without pairing.
Direct expert TP took 82.937 µs. Projection inputs matched T32.
All ranks returned identical residuals, direct expert TP matched
the CPU reduction bit for bit. At de283426328, grouped prompts
allocate the paired pool, using both receiver sites on each link.
The small 32-row kernels still exchange one tile row per link.

For the compact prompt scan, 32 half-head workers each reading the
same 8192-byte prefix matrix taxed one source by 262144 bytes per
block. The 32-byte/cycle link floor alone was 8192 cycles. One
broadcast, interleaving B/C reads with RMS work, and replacing a
redundant trailing barrier with the next iteration's barrier targeted
15–25 µs less per T128. Implemented at 4d1820e18d9, estimate 0.15 h,
active 0.04 h. Timings at c57a960995b used a NoC0 reader throughout.

| Prompt rows | Original µs | Compact µs | Compact and broadcast µs |
|---:|---:|---:|---:|
| 32 | 45.819 | 35.405 | 30.384 |
| 128 | 125.579 | 106.478 | 92.008 |
| 1024 | 860.419 | 761.247 | 663.404 |

This saves about 4.53 ms across 23 layers per T1024 block.
`tt.test_mamba_prefill --compare-compact --compare-broadcast
--benchmark` checked that outputs, convolution history and FP32
state matched exactly. T128 used `--prefix --counted` with the 15
valid lengths above. At 0eaf2b46165 both flags became defaults.
A separate decode review at 23d1a05cac9 added a read barrier
before publishing writer-issued projection weights only when
using a write-only activation relay. The original activation
reads already drained those transactions. Estimate 0.02 h,
active 0.01 h including offline compile of the writer.

The 0eaf2b46165 full 52-layer tests ran with T1024 local expert moves set
to three, paired prompt TP, compact SSD with prefix broadcast and
both residual precisions. `tt.test_bulk` compared the terminal logits
for one T1024 with eight T128 calls. It also resumed 1152 tokens from
a snapshot at 896 and checked against a cold pass. Both comparisons
were bit-exact. Times below are medians in milliseconds with the
original weights and first 1024 tokens of the long trajectory. They
include the logits path, with a snapshot write in the T1024 case.
These are model timings. The main report measures served speed.

| Residual | T1024 (5 samples) | Eight T128 (3 samples) |
|---|---:|---:|
| FP32 | 213.61 | 389.42 |
| BF16 | 211.54 | 380.32 |

`tt.test_tail` checked the wide path at live counts 33, 48, 64, 65,
80, 95, 96, 97, 111, 126, 127 and 128 at a cold start and after
a 128-token restored prefix. In all 48 cases the last prompt and
three subsequent teacher-forced decode distributions matched the
32-row path bit for bit. For example, FP32 residuals and a restored
prefix measured 38.08 ms at 33 live tokens vs 50.97 ms for two
32-row blocks. With 128 live tokens the figures were 52.83 ms and
116.07 ms. The 33-token threshold remains enabled. Integration
estimate 0.1 h. Device execution including compilation took 184.03 s
(0.051 h) after 0.17 h of queue wait.

## Overlap exchanged row pairs

A second experiment at d73048ca887 overlapped the two pairs of
post-projection transfers. The 42 columns of four rows require
344064 bytes per sender, exactly the space already reserved. Send
rows 0 and 1 immediately and release row 2 when all 42 local workers
have read row 0. Apply the same rule to rows 1 and 3. Arrival of
row 3 from every peer therefore also guarantees that every peer
has finished with the first pair of receive slots. Reuse these slots
in the next group. Each receive site checks local send completion
as well as remote arrival before announcing a row.

For a second probe, each of four workers serving 84 copies of its
4096-byte inverse RMS tile contributes at least 10752 cycles of traffic
at 32 bytes/cycle. One multicast per tile plus a barrier was expected
to recover about 10 µs of normalization. Instead, T128 input projections
measured 84.73 → 85.91 µs for Mamba, 71.80 → 73.93 µs for attention.
Keep the existing reads. The overlap target of 5–10 µs per T128
post was reached at the low end, about 0.26 ms across 52 layers.

| FP32 residual | T128 prior µs | T128 overlap µs | T1024 prior µs | T1024 overlap µs |
|---|---:|---:|---:|---:|
| Mamba post | 104.498 | 99.433 | 744.277 | 705.861 |
| Attention post | 104.254 | 99.613 | 752.952 | 717.262 |
| Expert TP | 83.616 | 78.642 | 583.002 | 537.155 |

Reproduce with `tt.test_prompt_projection --paired --compare-probe
--benchmark --profile --fp32` and repeat with `--embed --length 1024`.
The BF16 residual case with `--embed` measured 102.752 → 98.042,
103.027 → 98.449 and 79.628 → 74.911 µs for the same T128 posts.
Both probes preserved every output and all rank comparisons. Only
the paired pool enables overlapping rows. Estimate 0.2 h, active
0.08 h plus 80 s device execution with JIT after the shared queue.

## Batched decode relays and in-register recurrence

The previous B16 marker intervals at c6156cac860 included 7404
cycles for history and convolution, 4123 for dt and first vectors
and 13210 for the final normalized output pull. Move 96 local
32-byte history reads per worker onto the reader. Broadcast the
two 1024-byte dt and decay faces once from worker 48. The original
96 independent reads per face used at least 6144 source cycles.
Use a column scatter and nine neighbor hops for the final 32 tiles
instead of 84 reads from every source. Together with the earlier
SFPU change, expected recovery was 9–15k cycles or 0.15–0.25 ms
over the 23 layers. Implemented at 30b9fae7b2e, estimate 0.15 h,
active 0.04 h.

At 8e0f2d06698 a second version keeps four carried state matrices
and dx, B, C and the running output in all eight FP32 destination
tiles. This avoids writing and rereading four FP32 tiles per user
(32 KiB of L1 traffic per half-head). It retains the separate FP32
product and addition rounding points. Estimate 0.25 h, active 0.04 h,
target 1–2k cycles per user. B16 recurrent arithmetic for six users
at a worker improved from 45975 to 35685 cycles. The full layer
without other changes improved only 0.097 µs, since the workers
still wait for outstanding transfers. Measure the combined schedule.

| Batch | Probe | Changes beyond writer K | Writer K | Median µs before TP |
|---:|---:|---|---:|---:|
| 1 | 24 | baseline | 36 | 63.067 |
| 1 | 25 | fused products | 36 | 62.066 |
| 1 | 120 | history, dt | 36 | 63.824 |
| 1 | 280 | full Dst | 36 | 62.977 |
| 16 | 8 | baseline | 12 | 128.019 |
| 16 | 9 | fused products | 12 | 129.452 |
| 16 | 40 | reader history | 12 | 127.024 |
| 16 | 72 | dt broadcast | 12 | 131.534 |
| 16 | 136 | output relay | 12 | 120.813 |
| 16 | 232 | history, dt, relay | 12 | 124.458 |
| 16 | 233 | history, dt, relay, fused products | 12 | 123.211 |
| 16 | 264 | full Dst | 12 | 127.922 |
| 16 | 488 | history, dt, relay, full Dst | 12 | 120.241 |
| 16 | 496 | history, dt, relay, full Dst | 24 | 118.575 |

All 14 configurations at 8e0f2d06698 reproduced every rank's active
output, final convolution history and final FP32 state bit for bit.
B1 used 128 steps and B16 used 392 active staggered rows over 32
steps, also checked against solo outputs. Both retain the per-position
FP32 reference assertions and cold reset check. Execution including
JIT was 135.04 s (0.038 h) after 0.47 h in the job queue. Select
25 at B1 and 496 at B16, with expected gains of 0.023 and 0.217 ms
over 23 layers. Intermediate physical batches keep the original
12-tile writer burst. The B16 relay needs the existing decode ring.

## SSD prefill scheduling experiments

The scheduling trials below use the same BF16 projections and
FP32 recurrent state as the original prefill. Measurements and
default choices follow each set of trials.

* Combine scan, down projection, TP sum and residual at 14b124ac75c.
  For T128, 5.51 MB of down weights plus 1.38 MB of FP32 residuals
  have a 13.45 µs DRAM floor that can overlap the scan. Keeping the
  intermediate 128 × 1024 BF16 result in L1 saves an extra 524288
  bytes of read and write traffic per rank. Target 10–20 µs per
  layer, 0.23–0.46 ms over 23 layers. Peak scratch 718 KiB per core.
  The same loop handles T256, T512 and T1024 by projecting one
  completed 128-token group at a time. Estimate 0.30 h, active 0.10 h.
* At c57a960995b the final T1024 scan block spent about 4.1k cycles
  preparing convolutions, 3.6k on B/C and timestep gather, 7.7k
  through readout and 10.6k finishing state and normalization. Assign
  workers 49–80 to group normalization at a9f8f48cfd2. The old
  recurrence workers can now overlap the carry update with the same
  reduction of 16 tiles. Expected saving 4k cycles per block, about
  2.1 ms at T1024 across all layers. Estimate 0.20 h, active 0.06 h.
* At fce4374637a test using these normalization workers to compute
  X convolution for the next block before normalizing the current
  block, plus a separate probe of four carry products with four old
  FP32 states in all eight destination tiles. The carry probe saves
  three matrix engine reconfigurations but requires full Dst sync.
  The first block still pays for convolution. Expected savings 3k
  cycles per subsequent block and 0.5–1k for batched carry. Combined
  estimate 0.20 h, active 0.05 h including static checks.
* Overlap the 18 KiB X/B/C fetch with expansion of the broadcast
  timestep and prefix into row and column vectors. 18 KiB requires
  at least 576 NoC endpoint cycles. Also convert the old state to
  the readout format while awaiting those vectors. Expected saving
  1–2k cycles per block. Add a metadata wait on state workers for
  lookahead, since they no longer perform X convolution locally.
  Estimate 0.08 h, active 0.03 h.

Use `tt.test_scan_post --benchmark` with and without `--split-norm`
for the joined programs. Test the standalone scan with
`tt.test_mamba_prefill --benchmark --compare-split --compare-pipeline
--prefix --counted --length 128` and repeat without `--counted`
at T1024. These retain the FP32 comparisons and check every active
output, history and carried state value against the prior schedule.

At 728074a8fa1 the first combined program finished all tests in
73.01 s (0.020 h), following 6.08 h queued behind other jobs.
The 6f91b0d91b2 trial took 214.05 s (0.059 h), following 0.53 h
queued. It exercised the scheduling probes individually and combined.
All schedules matched the existing standalone scan's active outputs,
state and history bit for bit, including the 15 live-length cases
at T128 and the T1024 interior snapshot and restore. Times are
seven-sample trace medians in µs, 32 calls per trace.

| Standalone layer 0 | T128 | T1024 |
|---|---:|---:|
| Existing scan | 93.314 | 665.650 |
| Separate normalization workers | 79.931 | 559.313 |
| Separate + full Dst carry | 79.968 | 558.189 |
| Separate + lookahead | 78.190 | 564.780 |
| Separate + lookahead + full Dst | 78.417 | 565.001 |
| Separate + pipelined gather | 75.783 | 528.371 |
| Separate + lookahead + pipelined gather | 74.185 | 533.289 |
| Separate + lookahead + pipelined gather + full Dst | 74.357 | 533.894 |

The T1024 last-block gather fell from 3618 to 2268 cycles, near
the expected 1–2k recovery. With normalization concurrent the state
writer reached its second barrier 1109 cycles after readout. The
separate normalization workers needed 4808 cycles after fetching
their operands. Full Dst saved about 200 cycles of carry, which
did not help overall. The extra remote fetch for convolution
lookahead increased steady-state gather by about 335 cycles per
block and made longer prompts slower. Prefer lookahead at T128
alone. At 23 layers this selection saves 0.440 ms/T128 and
3.157 ms/T1024 before any host or server overhead.

For the combined scan and projection test, every rank matched
the independent programs including the residual and TP sum.
Each T1024 run checked every 128-aligned interior checkpoint
and each T128 run covered restored requests with 1, 33, 65,
95, 97, 127 and 128 live rows. Each column is a trace median
in µs over seven samples of 12 calls.

| Layer, residual, rows | Independent 728074 | Joined 728074 | Independent 6f91b | Joined with separate norm 6f91b |
|---|---:|---:|---:|---:|
| 2 FP32 T128 | 192.148 | 191.643 | 192.634 | 182.329 |
| 2 FP32 T256 | 361.163 | 360.047 | 361.580 | 341.274 |
| 2 FP32 T512 | 700.461 | 692.549 | 702.916 | 661.636 |
| 2 FP32 T1024 | 1379.676 | 1357.412 | 1380.359 | 1304.705 |
| 0 FP32 T128 | 192.560 | 193.843 | 192.111 | 183.970 |
| 0 FP32 T1024 | 1368.832 | 1350.932 | 1370.875 | 1299.688 |
| 2 BF16 T128 | 191.425 | 187.859 | 191.576 | 179.990 |
| 2 BF16 T256 | 360.812 | 354.318 | 359.538 | 338.958 |

Leave fusion into the post-projection program disabled. The
0.505 µs gain at T128 fell short of the 10–20 µs forecast.
Even the 75.654 µs T1024 gain from joining and separating the
normalization workers is smaller than the standalone scan saving.
A separate post-projection program also permits independent
overlap of TP transfers with the following projection group.

The separate layer 2 trial at 92b0ad03c1b confirmed the choices with
both the FP32 assertions and exact equality against the old schedule.

| Tokens | Old µs | Selected µs |
|---:|---:|---:|
| 31 | 30.254 | 26.451 |
| 32 | 30.278 | 26.594 |
| 128 | 92.231 | 74.232 |
| 256 | 173.926 | 139.866 |
| 512 | 339.604 | 268.916 |
| 1024 | 669.566 | 527.977 |

Enable the separate normalization workers and the pipelined gather on
compact prefix-broadcast scans, adding convolution lookahead only at
physical T128. Set `CASCADE_FAST_SCAN=0` before constructing traces
to reproduce the prior schedule. Full Dst carry stays disabled. The following
experiments revisit grouped squares and convolution lookahead.

## Intermediate decode batches

The projections read 19.44 MB per step and state and history add
0.534 MB per active user. The corresponding 512 GB/s read floors
are 40.0, 42.1 and 46.3 µs at B2, B4 and B8, before TP. The 92b0ad03c1b
sweep targeted 3–6 µs by rebalancing K, moving history expansion
to the reader and choosing among the previous recurrence variants.
Rows below are pre-TP medians in µs. The first row uses original
full-row math, all others use the active-row SFPU path.

| Mask | B2 | B4 | B8 |
|---:|---:|---:|---:|
| 8 original | 71.716 | 77.113 | 93.558 |
| 8 | 72.242 | 78.818 | 92.588 |
| 25 | 67.795 | 72.003 | 90.219 |
| 57 | 67.255 | 71.583 | 88.623 |
| 304 | 69.505 | 74.494 | 91.006 |
| 312 | 68.178 | 72.584 | 88.629 |
| 368 | 69.505 | 74.568 | 90.906 |
| 376 | 68.061 | 72.194 | 87.866 |

Choose 57 for B2/B4 and 376 for B8. All masks matched the B1 solo
dump on every active row of 32 staggered steps. Each also preserved
both full caches compared with its original batch schedule. Reproduce
with `tt.test_mamba --bucket-sweep --steps 32 --solo <B1 dump>` and
`tt.test_mamba_prefill --layer 2 --length 31 32 128 256 512 1024
--compare-recommended --benchmark`. Combined estimate 0.14 h, active
0.06 h plus 196.05 s on the device including JIT and 0.17 h queued.

### Grouping SSD square additions

The split schedule spent 4.8k cycles on grouped RMS. Feeding each of five
successive SFPU calls three columns at once retains the FP32 order and
uses four Dst registers. Removing ten invocations should save 1–1.5k
cycles per 32 rows, up to 0.8 ms over all 23 mixers at T1024. At
`acad736487e`, `tt.test_mamba_prefill --layer 2 --length 31 32 128
256 512 1024 --benchmark --compare-recommended --compare-fold` measured
4,808 → 3,953 cycles and 529.038 → 511.698 µs at T1024. This projects
to a 0.399 ms saving. T31, 32, 128, 256 and 512 took 26.135, 26.134,
72.104, 135.362 and 260.121 µs vs 26.638, 26.687, 74.877, 141.116 and
269.898. Layer 0 prefix runs agreed with the improvement at T128
(75.533 → 74.324) and T1024 (528.899 → 508.137). Every active output
and both caches matched the original unsplit schedule exactly, including
15 counted tails compared with separate T32 calls and interior snapshots
restored from independent slots. Enabled with standalone split and
pipelined gather. Setting `CASCADE_FAST_SCAN=0` restores the original
schedule. Estimate 0.15 h, active 0.06 h plus 122.02 s on device and
0.06 h queued.

### Overlap the normalization write with the next scan

The prior schedule held the following block behind a grid barrier
until every normalization worker finished its 3,953 cycles of RMS
and ~440 cycles of publication. A state update takes about 6,700
cycles, overlapping the normalization workers' reads. Once those
reads have drained, the first barrier is safe. Defer waiting for
RMS and writing completed rows to DRAM until just after this next
barrier. Drain synchronously on the final block, including a counted
tail. No change to the lifetime of the recurrent state.

At `22c75a2db4f`, compare `tt.test_mamba_prefill --compare-fold
--compare-defer --benchmark`. Layer 2 T128 preparation dropped from
9,781 to 6,002 cycles, exceeding the 1.5–2k cycle estimate. T1024
only dropped 9,746 to 9,058 since state workers also ran convolution.

| Layer 2 tokens | Immediate µs | Deferred µs |
|---:|---:|---:|
| 31 | 25.937 | 25.941 |
| 32 | 25.993 | 25.884 |
| 128 | 71.391 | 63.137 |
| 256 | 134.731 | 130.951 |
| 512 | 258.787 | 251.463 |
| 1024 | 506.499 | 491.153 |

Layer 0 medians were 71.656 → 63.840 µs at T128 and 506.846 →
491.090 µs at T1024. All schedules passed the original FP32
assertions and matched every live output, history and state value,
including counted and prefix checks. Estimate 0.10 h, active 0.05 h
plus 112.02 s on device after 0.46 h queued.

### Deliver B and C during the previous state update

A state worker took 2.3–2.7k cycles to pull 18 KiB after the first
barrier. Convolution workers have slack during state updates. Try
sending each B or C tile to 16 consumers, requiring at least 1,024
endpoint cycles for 32 KiB. Alternate CB15 destinations so a new
push cannot modify the previous block's live B and C. This adds
96 KiB of scratch to the standalone scan. Expect to save 1–1.5k
cycles per block. Also remeasure X convolution lookahead when the
normalization write is deferred. The 3k cycle gap in preparation
between T128 and T1024 suggests a further 2–3k cycle opportunity.

| Tokens | Delayed write | Add lookahead | Add 16 unicasts | Use full multicast instead |
|---:|---:|---:|---:|---:|
| 128 | 63.266 | 63.266 | 60.461 | 186.136 |
| 256 | 131.791 | 114.946 | 107.163 | 353.165 |
| 512 | 251.039 | 218.460 | 201.023 | 689.381 |
| 1024 | 490.844 | 426.660 | 388.971 | 1362.902 |

Medians in µs at `bb115340ec4`. T128 already had lookahead enabled,
using layer 0 with `--compare-defer --compare-push 1 2 --push-defer
--prefix --counted`. T256+ used layer 2 with `--compare-defer
--compare-push 0 1 2 --push-defer --push-lookahead`. Layer 0 T1024
with `--prefix` measured 491.052, 426.435, 389.711 and 1360.897 µs.
The layer 2 final-block gather fell from 2,617 to 982 cycles after
lookahead. The first barrier took 5,990 cycles with direct writes,
32,818 with full-grid multicast. Reject multicast. All active rows,
state, history, counted tails and snapshots were exact. Combined
estimate 0.13 h, active 0.06 h plus 126.02 s on device and 0.17 h
queued.

### Pair the carry products

The state marker covered about 7.3k cycles with four switches between
matrix multiply and FP32 copy. Two products and two old states fit
in four FP32 destination tiles. Process two pairs to save two
reconfigurations while retaining overlap with packing, targeting
0.5–1k cycles and 0.25–0.5 ms/T1024 over all layers. At
`80ca778c29f`, the layer 2 final T1024 state marker fell from
7,388 to 6,800 cycles. The readout marker rose slightly from 7,790
to 7,850 cycles. The net 7.083 µs per layer predicts 0.163 ms per
T1024 block.

| Tokens | Original scan µs | Deferred, lookahead, unicast µs | Add pairs µs |
|---:|---:|---:|---:|
| 31 | 30.694 | 25.154 | 25.074 |
| 32 | 30.575 | 24.727 | 24.582 |
| 128 | 92.489 | 60.371 | 59.480 |
| 256 | 171.831 | 106.936 | 105.249 |
| 512 | 335.435 | 201.027 | 197.929 |
| 1024 | 662.120 | 389.162 | 382.079 |

Layer 0 with prefix reuse confirmed T128 at 60.312 → 59.606 µs
and T1024 at 389.447 → 381.977 µs. Reproduce with
`tt.test_mamba_prefill --compare-push 1 --push-defer --push-lookahead
--compare-pair-carry --benchmark --layer 2 --length 31 32 128 256
512 1024`. Repeat with `--layer 0 --length 1024 --prefix` and
`--layer 0 --length 128 --prefix --counted`. Every candidate
passed the FP32 and exact schedule assertions, including all 15
counted tails, final state, history and interior snapshots. Estimate
0.12 h, active 0.05 h plus 97.02 s on device and 0.14 h queued.

Select split normalization, grouped sum of squares, pipelined gather,
deferred publication, convolution lookahead, direct B/C unicast
and paired updates for every physical length of the standalone
compact scan. The previous unsplit behavior remains reachable with
`CASCADE_FAST_SCAN=0` before creating traces. The optional joined
post-projection experiment retains its original buffers and schedule.

### Pack the input projection's inverse RMS

Each of four scale producers previously served 84 full 4 KiB reads,
a 10,752-cycle endpoint floor at 32 bytes per cycle. Only column
zero of each FP32 tile enters the normalization. Pack these 32
scalars into 128 contiguous bytes, preserving all bits. The new
endpoint floor is 336 cycles per producer before message overhead.
At d73048ca887, 23,806 cycles from inverse to normalized inputs
at T128 included an overlapping DRAM read. The target was 4–8k
cycles per group, plus 1–2k from scheduling three terms per SFPU
call. Retain the fixed summation order and separate FP32 rounding
of multiplication and addition. A second transfer trial also packs
the 12 partial sums entering the inverse. Schedule bits in
`CASCADE_PROMPT_NORM` are 1 for the inverse transfer, 2 for the
partial sums and 4 for grouped accumulation.

| Schedule | T128 M | T128 GQA | T1024 M | T1024 GQA | T128 M embedding | T128 GQA BF16 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 85.373 | 72.214 | 565.384 | 528.100 | 121.032 | 67.877 |
| 1 | 84.968 | 69.331 | 545.371 | 506.762 | | |
| 3 | 85.856 | 71.873 | | | | |
| 4 | 85.877 | 70.341 | | | | |
| 5 | 85.142 | 67.384 | 534.905 | 494.461 | 116.781 | 63.507 |
| 7 | 85.227 | 70.092 | 551.322 | 513.471 | 118.929 | 65.835 |

Times are µs at 8f3b252b6ac. The first four columns use FP32
residuals. The last M group at T1024 dropped 11,439 → 7,623 cycles
on inverse transfer and normalization with mask 5. The preceding two
stages dropped 16,738 → 14,787 cycles. Mask 7 added about 3k cycles
to unpack 12 partials. Select 5. The T128 M case still waited for
weights and saw little change. The T1024 projection saving predicts
0.903 ms across 23 Mamba and 6 attention layers. Reproduce with
`tt.test_prompt_projection --cases project --benchmark --profile
--fp32 --norm-sweep 1 3 4 5 7`, repeating with `--length 1024
--norm-sweep 1 5 7` and separately with `--embed --norm-sweep 5 7`
without `--fp32`. Each variant produced exactly the same projection
as the baseline and the B32 oracle at every checked position and
rank. Estimate 0.15 h, active 0.06 h plus 97.02 s device and 1.90 h
queued.

### Overlap tests after the grouped RMS update

Reproduce the previous input RMS comparisons from a newer build
with `CASCADE_PROMPT_NORM=0 CASCADE_PROMPT_DUAL=0 CASCADE_PROMPT_PHASE=0`
before applying the requested sweep. Each test below starts as an
opt-in schedule and keeps the old arithmetic and precision.

* 32447b0de75, B1 decode. From the 25 baseline, overlap the four
  FP32 carry pages with the group gather (bit 512), compare explicit
  packet and saved-address pulls for both 32-byte faces (1024 and
  2048), and group the internal squares (4096). The previous 2,951
  cycles between first state and end-of-state and 1,957 plus 3,416
  on the gathers leave room for 1–2k, 1k and 0.5k cycles respectively.
  Target 0.043–0.060 ms over 23 layers at 1.35 GHz.
  Estimate 0.15 h, active 0.05 h.
* cdffeca1d6f, input projection. For each 128-token group a worker
  needs 688,128 activation bytes, 21,504 cycles at 32 bytes/cycle,
  and 336 tile multiplies, also at least 21,504 cycles. Compare
  skipping the first two reservation barriers (bit 1), splitting each
  8 KiB relay over both NoCs (bit 2), and retaining NoC0 for weights
  on the first slab (bit 4). From the measured 52.8k cycles per
  gather, aim to recover 10–15k, or 1.7–2.6 ms over 29 layers per
  1024 tokens. Estimate 0.20 h, active 0.08 h.
* 3f7a638700b, input projection weight schedule. At T128 the Mamba
  scaling marker lasted 25,032 cycles vs 7,623 in steady state.
  Compare advancing gamma (bit 1), delaying weight traffic until
  gamma arrives everywhere (bit 2), and four 21-tile weight bursts
  (bit 4). The measured excess bounds first-group savings from this
  source at 12.90 µs per layer. Estimate 0.12 h, active 0.04 h.
* 1c9aca58ce2, B16 decode. In earlier profiling the state section
  spanned 33–46k cycles with up to 16.5k waiting at the next
  barrier. Let the next user fill the second half of CB11 during
  DRAM writes (bit 8192), read two users into already allocated
  state space before waiting (16384), or expand lag sticks locally
  (32768). Target 6–10k cycles, 0.10–0.17 ms over all layers.
  Estimate 0.17 h, active 0.05 h.
* fc9def41875, shared SSD decay terms. The 32 readout workers
  previously computed the same four decay-weighted B tiles twice
  for every head. Move that work to cores 81–96 (mode 1) and
  optionally also share the causal C times B transpose term
  (mode 2). Each helper sends 16 KiB, plus 4 KiB in mode 2.
  The first grid barrier protects old carries and the second one
  publishes the scaled B. A dedicated semaphore publishes the
  optional causal term before the readout. Of the measured 7,850
  cycles per readout and 6,800 per carry update, target 2–4k per
  32 tokens or 1.09–2.18 ms per 1024 tokens across the model.
  Estimate 0.23 h, active 0.05 h plus offline compilation of all
  three variants. No extra L1 operand storage.

#### First measurements at 32447b0de75

The combined job ran for 142.03 s after 0.95 h queued. Every
candidate matched all four ranks for 128 B1 output rows, final
history and state, and across all compared projection rows. Each
B1 launch also ran independent prefill-to-63 resumption checks.
Times below are trace medians in µs.

| B1 mask | Before TP | Group gather cycles | Last gather cycles |
|---:|---:|---:|---:|
| 25 | 62.469 | 1,953 | 3,421 |
| 537 | 64.639 | 3,597 | 3,436 |
| 1049 | 61.544 | 1,454 | 2,626 |
| 2073 | 62.491 | 1,768 | 3,264 |
| 4121 | 62.513 | 1,883 | 3,421 |
| 5145 | 61.746 | 1,500 | 2,624 |
| 4633 | 64.843 | 3,711 | 3,436 |
| 5657 | 63.728 | 3,211 | 2,639 |
| 6681 | 64.273 | 3,504 | 3,282 |

Deferring the final state write exposed contention on the group
gather. Grouped BF16 square inputs did not help B1. Select explicit
one-packet pulls alone for integration (1024 added to the B1
schedule). The measured saving predicts 0.0213 ms per step.
Reproduce with `tt.test_mamba --steps 128 --probe 25 --dump SOLO`,
then `--steps 128 --against SOLO --overlap-sweep --benchmark`.
Leave `CASCADE_MAMBA_PACKET=0` for the sweep.

| DUAL | T128 M | T128 GQA | T1024 M | T1024 GQA | Embedded T128 M |
|---:|---:|---:|---:|---:|---:|
| 0 | 85.773 | 67.787 | 533.104 | 492.958 | 116.369 |
| 1 | 82.668 | 64.884 | 507.668 | 471.270 | |
| 3 | 78.805 | 65.467 | 460.571 | 420.970 | 107.406 |
| 7 | 77.860 | 59.260 | 461.426 | 414.386 | 109.458 |

Select DUAL=7 for integration. The last T1024 gather dropped
52,058 → 40,414 cycles for M, 50,947 → 36,804 for GQA. Group one
retains a single-NoC first slab to overlap weight reads. This
predicts 0.233 ms at T128, 2.12 ms at T1024 using FP32 residuals
without first-layer embedding. Reproduce with
`CASCADE_PROMPT_DUAL=0 CASCADE_PROMPT_NORM=5 CASCADE_PROMPT_PHASE=0`
and `tt.test_prompt_projection --cases project --fp32 --length
128 --benchmark --profile --dual-relay 1 3 7`, then `--length 1024`.
The additional embedding trial used `--length 128 --embed
--dual-relay 3 7`.

#### State transfers, weight schedule and shared decay at fc9def41875

The combined job ran for 290.06 s after 2.135 h queued. Medians
are µs. All eight B16 schedules matched all 392 active user rows
across the four rank outputs during 32 staggered steps, including
the solo control, final history and complete state. Reproduce with
`tt.test_mamba --steps 32 --probe 25 --dump SOLO`, then
`--batch 16 --stagger --steps 32 --probe 496 --solo SOLO --dump BATCH`,
then `--batch 16 --stagger --steps 32 --solo SOLO --against BATCH
--carry-sweep --benchmark`.

| B16 mask | Before TP | 12..16 state cycles | 16..17 barrier cycles |
|---:|---:|---:|---:|
| 496 | 118.560 | 33,012 | 18,558 |
| 8688 | 118.786 | 33,438 | 18,056 |
| 16880 | 120.174 | 30,587 | 17,120 |
| 25072 | 120.816 | 31,049 | 18,344 |
| 33264 | 117.319 | 36,772 | 16,180 |
| 41456 | 117.974 | 33,723 | 18,570 |
| 49648 | 117.099 | 36,572 | 15,865 |
| 57840 | 118.162 | 31,624 | 17,832 |

Keep B16 mask 496. The largest pre-TP saving predicts 0.034 ms
per step and came with more spread in state completion times.

| PHASE | T128 M | T128 GQA | T1024 M | T1024 GQA |
|---:|---:|---:|---:|---:|
| 0 | 78.496 | 60.221 | 460.857 | 415.741 |
| 1 | 71.702 | 59.591 | 454.826 | 414.112 |
| 3 | 72.346 | 59.018 | 458.674 | 417.394 |
| 4 | 71.454 | 59.228 | | |
| 5 | 72.233 | 59.509 | 454.177 | 414.370 |
| 7 | 72.620 | 59.715 | 455.999 | 414.921 |

All projections matched the previous stage and B32 results
exactly. Schedule 1 posts gamma before the first input group.
The first T128 Mamba scaling marker fell from 18,657 to 7,964
cycles. Choose 1 for all grouped prompt layers. Projected savings
0.160 ms at T128 and 0.148 ms at T1024. Reproduce with
`CASCADE_PROMPT_DUAL=7 CASCADE_PROMPT_PHASE=0` and
`tt.test_prompt_projection --cases project --fp32 --length 128
--benchmark --profile --phase-sweep 1 3 4 5 7`, then `--length 1024
--phase-sweep 1 3 5 7`.

| SSD tokens, layer 2 | Fast control | Share scaled B | Also share W |
|---:|---:|---:|---:|
| 31 | 24.912 | 25.430 | 24.815 |
| 32 | 24.681 | 24.957 | 24.360 |
| 128 | 59.779 | 59.744 | 58.731 |
| 256 | 105.721 | 105.344 | 103.146 |
| 512 | 197.956 | 197.283 | 193.915 |
| 1024 | 383.345 | 381.003 | 373.298 |

Mode 2 reduced the final T1024 update marker from 6,829 to
5,101 cycles and readout from 7,887 to 7,091. Overlap with the
normalization and the following block's convolution reduced the
gain to 10.047 µs per layer, 0.231 ms for 23 layers. Layer 0
with prefix reuse confirmed T128 59.817 → 58.347 and T1024
384.260 → 373.851. All modes passed FP32 and exact checks for
active outputs, complete state and history, saved prefix,
interior snapshot and 15 counted T128 lengths. Select mode 2
on the fast standalone path. Use `CASCADE_SCAN_DECAY=0` for the
previous fast schedule. `CASCADE_FAST_SCAN=0` still selects the
unsplit path. Reproduce with `tt.test_mamba_prefill --layer 2
--length 31 32 128 256 512 1024 --compare-decay 0 1 2 --benchmark`
and repeat with `--layer 0 --length 1024 --prefix` and
`--layer 0 --length 128 --prefix --counted`.

#### Next activation relay probe

The dual transfer still spent 40,414 cycles in the T1024 Mamba
gather. In 7e2a8ac21ca, try sending full tiles both ways (add 8
to DUAL). Four hops clockwise and five opposite cover all nine
peers, saving four sets of barrier and semaphore waits per wave.
Also try three 28-column waves in place of four 21-column waves,
trading 112 KiB additional live CB2 storage for nine fewer hops
and two fewer barriers, with ~1.8k cycles extra compute tail.
Verify grouping by testing 14-column waves as a control.
Aim to save 4–5k cycles per group or 0.69–0.86 ms/T1024.
A host coverage check enumerated every source on all live
rows and both CB halves for all three spans and eight groups.
Estimate 0.15 h, active 0.05 h.

#### Width-dependent relay schedule

7e2a8ac21ca ran 146.04 s following 0.69 h queued. The new
rounds passed the projection-only oracle, exact full tensor checks
on all four ranks, timing launches and trace replay. Helper and
sampler allocations remained resident.

| DUAL, SPAN | T128 M | T128 GQA | T1024 M | T1024 GQA |
|---|---:|---:|---:|---:|
| 7, 21 | 71.728 | 59.081 | 454.455 | 415.280 |
| 11, 21 | 74.927 | 63.016 | 431.660 | 408.478 |
| 15, 21 | 68.716 | 58.764 | 425.486 | 406.021 |
| 7, 14 | 83.696 | 69.797 | 548.442 | 501.264 |
| 15, 14 | 78.464 | 65.488 | 494.883 | 461.460 |
| 7, 28 | 66.626 | 55.569 | 418.552 | 373.418 |
| 15, 28 | 64.998 | 56.205 | 404.624 | 385.628 |

Medians in µs. Choose SPAN=28. Mamba with 81 projection
columns uses DUAL=15 for five hops in one direction and four
in the other. Attention with 40 columns keeps DUAL=7 for two
simultaneous half-slice relays. The last T1024 gather dropped
40,053 → 30,100 cycles for Mamba and 36,822 → 27,795 for GQA.
Last-slab computation increased by about 1,870 cycles. Predicted
savings 0.176 ms/T128 and 1.397 ms/T1024 across the model
before accounting for embedding. At DUAL=15, changing the
span 21 → 28 improved Mamba embedding from 106.597 → 104.419
µs at T128 and 587.323 → 551.598 µs at T1024.

Reproduce with `CASCADE_PROMPT_SPAN=21 CASCADE_PROMPT_DUAL=7
CASCADE_PROMPT_PHASE=1 CASCADE_PROMPT_FACES=0` and
`tt.test_prompt_projection --cases project --fp32 --benchmark
--profile --length 128 --dual-relay 11 15 --span-sweep 14 28`.
Also run `CASCADE_PROMPT_DUAL=15` with `--span-sweep 14 28`,
then `--span-sweep 28 --embed`. Repeat all with `--length 1024`.
`CASCADE_PROMPT_DUAL=0` selects the previous single-NoC relay.

#### Packed row sum trial

At the selected setting the second norm marker takes about 7k
cycles. The four inverse workers gather 12 FP32 tiles of 4 KiB
each, using only 128 B of each. Pack those vectors into disjoint
four-row stripes in a single tile and add them in fixed sequence
across even and odd columns. Expect to recover about 2.5k cycles
or 0.43 ms/T1024. The shorter queue frees 44 KiB per core.
Use `CASCADE_PROMPT_FACES=1` on RMS mode 5 only. Estimate 0.15 h,
active 0.04 h.

The packed inverse trial aee2e164c29 took 88.02 s after
0.45 h queued. Under the selected SPAN=28, DUAL=15 for M and
7 for GQA, the trace medians in µs were

| Projection | Original | Packed |
|---|---:|---:|
| T128 M | 65.361 | 65.151 |
| T128 GQA | 55.535 | 52.812 |
| T1024 M | 402.354 | 384.451 |
| T1024 GQA | 372.761 | 351.088 |
| T128 M embedding | 104.923 | 101.299 |

The final T1024 M inverse marker fell from 6,947 to 2,921
cycles, and local partial production increased 7,886 → 8,194.
Estimated net model gain 0.542 ms/T1024. At T128 the Mamba
projection still waited on weights during the first gather.
The exact checks covered both DUAL=7 and 15, both lengths and
the embedding path. Reproduce with `CASCADE_PROMPT_SPAN=28
CASCADE_PROMPT_DUAL=15 CASCADE_PROMPT_FACES=0` and
`tt.test_prompt_projection --fp32 --cases project --length 128
--benchmark --profile --face-sweep 1`. Repeat for T1024 and
DUAL=7. Also repeat DUAL=15 T128 with `--embed` in place of
`--fp32` for BF16. Keep the schedule opt-in for joined tests.

#### Long tail state and snapshot equivalence

At n=1023, replacing 512+256+128+128 scans with a single counted
T1024 can remove about 41 µs per layer or 0.94 ms across all
Mamba layers, plus projection and expert overhead. Trade 2 KiB
of local storage and a metadata read on otherwise idle workers
against those saved launches. Estimate 0.15 h, active 0.04 h.
The prefill control flag `CASCADE_LONG_TAILS=1` extends the existing
T128 count protocol to physical T256, T512 and T1024. Carry
updates stop after the live length and the final block's prefix
holds constant through padded rows. Copy its output into any
skipped whole tile. Only active outputs are logically consumed.

53141b4aaa8 ran 74.01 s after 0.72 h queued. For each of the
unsplit and fast split schedules, 15 T128, 9 T256, 13 T512 and
20 T1024 lengths exactly matched all active outputs and both
caches from T32 launches. The tests also checked the zero slot,
final and interior saved prefixes, resumption from another slot,
all skipped output tiles and agreement with FP32. Full-physical
fast medians were 58.232, 103.007, 192.608 and 373.616 µs.
At T1024 vs 512+256+128+128 this forecasts 38.463 µs per layer
or 0.885 ms before full-model measurement. Reproduce with
`CASCADE_LONG_TAILS=1` and `tt.test_mamba_prefill --layer 0
--length 128 256 512 1024 --counted --prefix --compare-decay
2 --benchmark`.

#### B1 vector pulls, B16 striping and prompt overlap

The combined job at 11b2e7e2a35 took 341.06 s after 0.15 h in
the queue. The B1 trials compared all 128 rows to an exact
output and cache baseline and checked FP32 and resumption from
63 CPU-prefilled tokens. Each B16 trial matched 392 active rows
against the solo run across all ranks, plus full final caches
against the staggered baseline. Every prefill variant matched
the unsplit oracle and passed FP32 checks. The earlier packed
inverse and long-tail schedules are now enabled by default.
Use `CASCADE_PROMPT_FACES=0` for unpacked control measurements.

870e478a941 tests 544-byte pulls spanning two active 32-byte
faces. Prior B1 group and final gathers took 1,454 and 2,626
cycles, with 32-byte/cycle endpoint floors of 272 and 1,428
cycles respectively. Target 1–2k cycles across both. Estimate
0.13 h, active 0.03 h. Reproduce with `tt.test_mamba --steps 128
--dump SOLO`, then `--steps 128 --against SOLO --face-gather-sweep
--benchmark`. These are median µs before TP reduction.

| 544-byte gather enabled | B/C separate reads | B/C two packets | B/C single span |
|---|---:|---:|---:|
| Neither | 58.358 | 58.229 | 58.075 |
| Group | 58.153 | 58.027 | 57.866 |
| Final | 58.568 | 58.327 | 58.207 |
| Both | 58.292 | 58.261 | 58.046 |

Even the best pre-TP improvement predicts only 0.0113 ms per
step. Retain the current schedule pending stronger evidence.

11b2e7e2a35 moves the six-user stripe among the 96 B16 workers.
An earlier trace showed 18.5k waiting cycles. Target 5–10k
by relieving the primary workers. Estimate 0.10 h, active
0.03 h. The unchanged assignment took 118.469 µs. Rotating
by one and two stripes took 122.811 and 120.640. Alternating
by lanes, pairs and groups of eight took 122.532, 122.886
and 122.515. All lost time. Reproduce with the same SOLO as
above and `tt.test_mamba --batch 16 --steps 32 --stagger
--solo SOLO --dump MULTI`. Replace `--dump MULTI` with
`--against MULTI --partition-sweep --benchmark`.
These benchmarks read nonzero live slots. Marker 10 follows
the dt broadcast and 16 precedes the readout barrier.

| Baseline workers | 10..16 median cycles | 10..16 max | 16..17 median barrier |
|---|---:|---:|---:|
| 0–31 | 39,684 | 53,018 | 16,033 |
| 32–63 | 37,763 | 54,191 | 17,574 |
| 64–95 | 40,186 | 57,895 | 14,862 |

The first state update took 5,730–5,734 median cycles across
all three groups. Later updates and writes needed up to 49,580
cycles combined on a five-user worker. 32d310b52c2 tests
rotating the first bank in each four-tile state read or write,
then transferring one or two completed states at a time on
the reader after it fetches the down projection. Per-rank
writes are 8 MiB, 16.38 µs minimum. Overlapping them with
arithmetic and balancing traffic could remove 5–10k cycles
of waiting, 0.085–0.170 ms per step. Estimate 0.16 h,
active 0.05 h. Reuse the two exact baselines above with
`--bank-sweep` instead of `--partition-sweep`.

The prompt sweep at 11b2e7e2a35 tests sending the next
decay terms while carry math finishes, moving the SiLU
gate to the convolution worker or both. From 5.6k cycles
setup and 7.1k cycles readout, target 1.5–3k overlap.
Estimate 0.20 h, active 0.05 h. Record layer 2 median µs
with `tt.test_mamba_prefill --layer 2 --length 31 32 128
256 512 1024 --compare-overlap 0 1 2 3 --benchmark`. Also
check saved states and counted tails with `--layer 0
--length 128 1024 --prefix --counted`.

| Tokens | Control | Early decay | Early SiLU | Both |
|---|---:|---:|---:|---:|
| 31 | 24.734 | 24.717 | 25.127 | 25.376 |
| 32 | 24.347 | 24.294 | 24.867 | 24.905 |
| 128 | 58.289 | 58.218 | 60.306 | 60.045 |
| 256 | 103.077 | 102.729 | 106.846 | 106.366 |
| 512 | 192.915 | 192.998 | 200.328 | 199.877 |
| 1024 | 373.191 | 373.465 | 387.642 | 386.542 |

At 256, moving SiLU reduced readout from 7,091 to 5,682
cycles but raised setup from 5,680 to 6,431 and final
synchronization from 1,144 to 2,375. Early decay left
setup at 5,612 cycles. Keep the baseline. In c5686da7d82
release B/C, dt and optionally X producers at the first
barrier after remote delivery. Test these switches alone
and with early decay. Target 1–2k cycles of the 5.6k setup
per block, 17–35 ms per 32,768-token prompt. Estimate 0.14 h,
active 0.04 h.

c5686da7d82 passed exact and FP32 checks with
`tt.test_mamba_prefill --layer 2 --length 128 1024 --benchmark
--compare-release 0 1 2 3 4 5 6 7`. Layer 0 passed
`--length 128 1024 --prefix --counted --benchmark
--compare-release 0 3 5 7`. Device elapsed 189.04 s after
0.26 h queued. Median µs follow. Bit 1 frees B/C and dt,
bit 2 frees X, bit 4 advances decay.

| Tokens | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 |58.272|58.892|59.877|59.235|58.496|58.629|59.388|59.416|
| 1024 |372.782|373.513|383.442|382.880|373.953|373.243|382.330|384.316|

Reject the release changes alone. At T1024 the B/C producers
still needed up to 4,900 cycles before barrier entry, versus
2,571 on the state workers. During the next readout stage B/C
workers spent 20 cycles, versus 8,121 on state workers. Test
sending B/C for the following 32-token block as soon as that
8k-cycle interval opens. The prior carry must finish before
any reuse of either half of CB15. Optionally alternate the dt
destinations in an extra 8 KiB. Tentative ceiling 2.3k cycles
per block or 39 ms at 32,768. Estimate 0.15 h, active 0.04 h.
Compare cases 8 and 9 for B/C together and C alone. Cases
10 and 11 also send the next dt in advance.

At 18839678421, test avoiding six intermediate Dst operations
per SFPU vector. Blackhole assembly showed 19 → 13 instructions
for a later state tile, preserving a multiply for each product
by explicitly writing each addition as a multiply by one and
an add. The regular C++ expression contracted a product into
the addition. The revised version could eliminate 4,608 cycles
at 6 users per worker or 0.079 ms across 23 layers at B16.
Also try the same operation to combine two half-Dst passes
at B1. Estimate 0.15 h, active 0.05 h. Require identical
FP32 caches, convolution history and all four rank outputs.

#### State traffic and SFPU register products

18839678421 measured after 0.44 h queued and 156.03 s of
device work. Recreate SOLO and MULTI under this revision as
above. Use `--bank-sweep` on MULTI, then `--register-sweep`
on MULTI and on SOLO with `--benchmark`. All passed the exact
checks and FP32 comparisons, including each staggered B16
row against the solo trajectory.

| B16 state writeback | Fixed bank order | Rotate read | Rotate write | Rotate both |
|---|---:|---:|---:|---:|
| Writer |118.502|118.364|117.686|117.577|
| Reader, one state |142.177|141.952|141.513|141.540|
| Reader, two states |140.368|140.237|140.388|140.785|

Moving state writes to the reader lost time despite achieving
early overlap. At fixed order, workers 0–31 delivered the
first readout in median 5,879 cycles after their local gather
versus 9,602 on the writer. The third readout interval grew
from 5,571 to 41,075. At that point both halves of CB11 held
state writes awaiting retirement.

| Pre-TP layer µs | Baseline | Products in registers |
|---|---:|---:|
| B1 half Dst |58.420|57.760|
| B1 full Dst |58.987|58.118|
| B16 writer |118.614|116.565|
| B16 reader |141.827|140.035|
| B16 reader, both banks rotated |141.614|139.936|

This removes 1,035 cycles from the first B16 arithmetic
interval (5,726 → 4,691) and 781 from B1 (4,373 → 3,592).
The end-to-end pre-TP gain predicts 0.047 ms across B16
and 0.015 ms across B1. Retain the controls until joined
tests. The B16 primary workers still waited a median 16,861
cycles at the readout barrier. Try 24 instead of 8 CB11
tiles so each of the 5–6 users can write to a distinct
buffer. No new allocation in the default path. Test all
writes on either RISC or share by user or worker, while
timing state and down-weight arrivals. Target 4–8k cycles
of the remaining wait, 0.068–0.136 ms per B16 step.
Estimate 0.18 h, active 0.05 h.

#### Pipelining consecutive scan blocks

84651e16921 ran in 242.04 s after 0.42 h queued. Measure
`tt.test_mamba_prefill --layer 2 --length 31 128 1024
--compare-release 0 8 9 10 11 --benchmark`, then layer 0
with `--length 128 256 512 1024 --prefix --counted`.
All variants passed all FP32 and exact comparisons, including
the saved history and recurrent state. Trace medians in µs.

| Layer | Tokens | Control | B/C | C | B/C and dt | C and dt |
|---|---:|---:|---:|---:|---:|---:|
|2|31|24.804|24.788|24.955|24.867|24.801|
|2|128|58.342|58.056|57.395|57.028|57.224|
|2|1024|372.815|360.255|362.944|360.086|361.054|
|0|128|58.420|57.172|57.623|57.050|57.314|
|0|256|103.381|100.534|101.124|100.133|100.603|
|0|512|193.157|187.408|188.408|186.613|187.428|
|0|1024|373.261|361.233|362.915|360.217|361.137|

Case 10, B/C and dt together, projects a 9.60 ms gain over the
23 recurrent layers and 32 chunks in a 32,768-token prompt.
Layer 0 T1024 final setup took 5,719 → 5,009 cycles. Compare
also sending the next X during the current readout, alternating
two destinations for readout and scaled B. This makes the
first barrier redundant after the initial block. The previous
readout barrier then publishes all four inputs for the scan,
protects the completed readout and witnesses the last use of
the prior X, B and C in CB15. Cases 12 and 13 delay or overlap
dt vector preparation relative to completing the prior carry.
Target 1–3k cycles of the remaining 5k per block or 17–52 ms
at 32,768. Estimate 0.17 h, active 0.05 h.

#### B16 state write ownership

2a689be3480 ran for 82.01 s after 0.29 h queued. All 392
staggered active rows matched SOLO on every rank. All variants
also matched the full MULTI outputs and both caches exactly
and passed the FP32 checks. Recreate SOLO and MULTI as above,
then `tt.test_mamba --batch 16 --steps 32 --stagger --solo SOLO
--against MULTI --benchmark --window-sweep`. Trace medians
before TP reduction in µs, with live nonzero input states.

| Output depth | Write assignment | B16 |
|---|---|---:|
|8|Control|118.559|
|8|Register products|116.491|
|8|Register products and both rotations|115.348|
|24|All writer|115.426|
|24|All reader|126.660|
|24|First two writer|109.749|
|24|First four writer|111.062|
|24|First 64 workers on writer|108.100|
|24|First 32 workers on writer|103.825|
|24|Even workers on writer|126.085|

The 24-tile variants all use register products and both bank
rotations. With 32 workers on writer, the down weights arrived
in median cycles +6,476, −8,019 and −26,612 relative to the
convolution barrier in worker groups 0–31, 32–63 and 64–95.
Thus the last two groups already had the reader available for
writes in time for their first readout. Median readout-barrier
wait on the primary group fell to 2,502 cycles. The end-of-reader
stamp can race the diagnostic flush in this probe. Discard it.
The gain predicts 0.339 ms per B16 step over all 23 layers.

At 900 KiB of static CBs with FP32 input and TP, the larger
queue approaches the observed 1,203,968-byte resident pool
before allowing sampler space. Test sharing CB10 and CB11.
Both have 24 FP32 tiles. Each worker unpacks four tiles before
packing the corresponding output and never reuses a page.
Test nearby ownership boundaries 16, 24, 40 and 48 against
32. The 2,502-cycle primary wait bounds the additional gain
from relieving that wait at 0.043 ms. Estimate 0.20 h, active
0.07 h plus device time.

#### Scan barrier results

ecfb169a396 ran for 199.03 s after 0.21 h queued. Repeat the
84651e16921 commands with `--compare-release 0 10 12 13`.
Every schedule passed FP32 and exact checks for all physical
lengths, including counted tails, inactive output padding,
cache snapshots and restored prefixes. Median µs.

| Layer | Tokens | Control | Next B/C/dt | Single barrier | Also overlap dt vector construction |
|---|---:|---:|---:|---:|---:|
|2|31|24.832|24.815|24.612|24.889|
|2|128|58.378|57.156|52.965|52.880|
|2|1024|373.043|360.197|343.772|343.408|
|0|128|58.328|56.919|52.921|52.827|
|0|256|103.295|100.216|94.400|94.310|
|0|512|193.391|186.789|177.478|177.484|
|0|1024|373.211|359.332|343.548|343.444|

At layer 0 T1024 the setup marker fell from 5,700 to 2,546
cycles, and the following readout from 7,110 to 5,258. Those
two savings overlap in the full block. The steady-state
time improvement at 32 blocks per call gives 21.83 ms across
a 32,768-token prompt. Extra overlap of vector construction
changed time by 0.104 µs at this length.

Normalization workers still pull 16 full tiles per block.
The source and destination link floor is 1,024 cycles at
32 bytes/cycle. The final gather and wait took about 4k
cycles. Test delivering 4, 8, 12 or all 16 tiles from the
readout worker before the barrier, with an extra 64 KiB
for alternating destinations. Target 1–2k cycles per block,
17–35 ms at 32,768. Estimate 0.15 h, active 0.04 h.

Select `CASCADE_SCAN_RELEASE=8` by default for physical lengths
from 128 with the shared pair-carry pipeline, retaining 0 as
the original control. Mode 8 keeps the direct dependency between
the prior carry and the next dt construction. The additional
overlap changed the layer 0 T1024 median by less than 0.04%.
Counted tails still iterate only the required number of blocks.
The one-block T32 path keeps its original schedule.

For B16 timing, keep reader arrival stamps 26–30. Drop the
reader-end diagnostic 31 whose flush timing was ambiguous.
No consumer depends on timer data. The worker array of 32 words
fits the shared 128-byte timing CB.

#### End-to-end state schedule comparison

1028544ad45 ran for 488.08 s after 0.17 h in the device queue.
First repeat the window sweep against the exact pre-alias
captures. Sharing CB10 and CB11 preserved every output, live
state and history. The B16 baseline took 118.363 µs per
isolated layer before TP and the 32-worker cutoff took 103.733.
Then run `tt.test_mamba_joint --batch 1 16 2 4 6 8` on the full
model with mixed head, tail expert format, FP32 residuals,
targeted expert gates and the device sampler.

The chosen combination matched all 160,169,984 checked
logits, 4,992 rank-local sampled IDs and the expert traffic
counts for all 23 MoE layers at batch widths above one.
The test compares 13 steps for each context and batch,
including B16 with 15 active at 4096 and B6 with five.
With all rows active it runs another 96 consecutive steps
without a host upload and verifies exact final logits,
sampled IDs, expert counts and positions. All variants
passed. Across all non-control schedules the 13-step
comparisons covered 560,594,944 logits and 17,472 IDs.

The 96-step means in µs show register products for B1–8.
B16 also rotates state pages and uses 40 writer workers.

| B | Control 4096 | Chosen 4096 | Control 32768 | Chosen 32768 |
|---:|---:|---:|---:|---:|
|1|4269.87|4259.63|4597.15|4585.75|
|2|6058.97|6048.12|6850.53|6837.21|
|4|8421.10|8412.85|9045.66|9040.01|
|6|10415.77|10403.62|11237.55|11222.53|
|8|12521.37|12493.65|12904.03|12875.83|
|16|18622.21|18178.77|19781.32|19334.55|

| B16 writers | 4096 µs | 32768 µs |
|---|---:|---:|
|Original and register products|18581.38|19740.74|
|16|18558.70|19722.76|
|24|18340.45|19497.57|
|32|18232.27|19339.13|
|40|18178.77|19334.55|
|48|18221.17|19375.89|

The 40-worker cutoff won on both persistent traces. On
the shorter 13-step, host-observed test the 32-worker
cutoff had a 449.58 µs paired median improvement at 32768
versus 433.67 µs with 40 workers. Choose the persistent
result for its closer match to the serving schedule.

Defaults are `CASCADE_MAMBA_REGISTER=1` on all decode widths
and `CASCADE_MAMBA_OWNER=40` at B16. Set both to 0 to restore
the original schedule. The state window reuses CB10 storage,
reducing the static footprint by 32 KiB relative to the original
eight-tile CB11. The reader and writer both retain their views
of the immutable published state tiles until kernel completion.

#### Clock-page check and optional direct readout delivery

At d0dcd297223 the ten B16 window cases all passed exact output,
state and history checks with the 128-byte timing page. Repeat
the window sweep above. The original isolated layer took 118.803 µs,
the 32-writer diagnostic 103.599 µs. This check used no resident
sampler. The separate 1028544ad45 full-model test exercised the
sampler and TP allocations without writer timestamps. Estimate
0.03 h for the recheck, active 0.01 h.

The same job measured `tt.test_mamba_prefill --layer 2 --length
128 1024 --compare-release 12 14 15 16 17 --benchmark` and layer
0 with `--prefix --counted`. It ran for 218.04 s total after 0.14 h
queued. Every variant passed FP32 and exact checks, including
the tested counted tails and prefix snapshots. Table entries
are median µs by number of readout tiles sent before the barrier.

| Layer | Tokens | None | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
|2|128|52.856|52.221|52.765|56.320|60.816|
|2|1024|344.383|323.962|312.741|341.401|377.107|
|0|128|52.891|52.250|52.655|56.209|60.781|
|0|1024|343.683|323.313|313.087|341.508|376.996|

At T1024 for layer 0 the latest X worker reached the
penultimate readout barrier at 12,564 cycles with pulls and
11,400 with eight producer sends. Latest state-worker arrival
rose from 9,198 to 10,973 cycles. Sending more then delayed
the state worker. The isolated eight-send gain projects to
22.52 ms at 32,768. This is `CASCADE_SCAN_RELEASE=11` (probe
case 15). It remains opt-in. The merged qualification uses
release 8. Retesting a later candidate would require checking
T256/T512, packed and regular prompts, dynamic counts, long
cached replay and served measurements. Allow 0.15 h of active
work plus device time for those comparisons before evaluation.

## Maximum-context precision trials

The local sensitivity sweep in [the reference notes](../reference/README.md)
showed independent rounding effects at every BF16 boundary of the
Mamba block. As an accuracy experiment, `CASCADE_WIDE_MAMBA=all`
selects every Mamba layer. A comma-separated list of indices selects
only those blocks. Selection depends on model configuration, never
the prompt. `CASCADE_TP_FP32=1` retains the same precision for each
output projection shard. Both switches apply at load. The recurrent
state remains in its original FP32 layout. Three history rows use
FP32 instead of BF16 in the selected layers. Rebuild every prompt
trace and cache on changing either precision.

Per rank, splitting the normalized activation and the mixed operand
doubles the projection arithmetic while preserving the weight reads
of 13,934,592 and 5,505,024 bytes. At T128 the useful 11.73 and
4.63 µs FPU floors correspond to at least 23.46 and 9.26 µs
of issued work for this experiment. The model-wide useful-work
floor still counts each original operation once. The wider scanner
reads 1,327,104 bytes of projected inputs per T128 rank and writes
524,288 bytes of split products, adding 1.81 µs of DRAM traffic.
The 32-row dual scan has 13 tile products per state worker.
Compensating both inputs to each product raises the compute floor
on 32 state workers to 52 × 64 / 1350 = 2.47 µs per 32-row block
before SFPU and communication. At B1 the three-row history read
grows by 9,216 bytes per rank, a 0.018 µs increment. The two
projection stages use the same input and output fusion boundaries
as the release candidate. Decode keeps all terms in one program.

* cbbb7171941 retains the FP32 normalized input as two BF16
  projection operands, then performs convolution, state update,
  readout and group norm with FP32 intermediates and a split
  output operand. The writer sends each 32-column gate, data or
  timestep product only to workers which need it. It uses the
  prologue storage again after every projected column has retired.
  Compensating both projection inputs targets a tenfold decrease
  in isolated branch error when combined with FP32 TP.
* 351c4dc022a extends both operand splits and FP32 storage to all
  prompt lengths, including T32 tails and independently addressed
  pages of a packed prompt. Every 32-row state update forms high
  and low components for both matrix operands, accumulating all
  four product terms. Whole chunks and partial tails preserve both
  the three history rows and every FP32 state element on cache save
  and restore. The projection, SSD and TP post programs have their
  own tests. Before device checks all three RISC variants of compute
  and both data movement variants compiled using this stack's SFPI.
  Decode and prompt implementation, estimated 0.65 h, took 0.24 h
  from 04:06 through 04:21 UTC on December 27 including overlap with
  the CPU decompositions and offline compilation.
* 86d2dd075e7 adds optional schedule trials. Full input prefetch
  with a second 12-tile reader at B1 can hide the remaining five
  primary 12-tile bursts behind the wide norm gather, bounded by
  19.44 µs of weight time. A register carry eliminates a 16 KiB
  scratch write and reread for each of 32 half-heads per user.
  The FPU broadcast can discard low bits, so this alternate keeps
  the reader terms in full Dst and uses SFPU row products with a
  distinct output tile. The two-NoC input relay uses 14-column
  waves and the same L1 footprint as 28 ordinary columns.
  The earlier 84-column pull sweep suggests 350–480 µs of T128
  savings on the expanded input if relay scaling holds. On output
  the full 256-tile operand fits at once, allowing striped or
  direct multicast, each bounded by the time in 512 KiB of
  input pulls per projection worker. The scan trials dedicate
  16 decay helpers and 32 norm workers to overlap the FP32
  recurrent carry with the following chunk's convolution. They
  preserve both a 32-row ordered scan and the four product terms.
  Estimate 0.15 h. Implementation and offline validation took
  0.10 h, 04:24 through 04:30 UTC, with the schedule test loading
  all output and cache elements for exact comparisons.

#### Probe measurements before schedule changes

The four-chip FP32 TP probe at cbbb7171941 completed
in 14.01 s. The same 32 input steps at B1 and B16 matched exactly,
including equality across all sixteen user rows and TP recipients.
Inputs were short per-layer FP32 teacher states. The reference
checks the residual and its change as separate outputs. B1 and B16
branch relative L2 error was 0.0002644 in layer 0, 0.0004360 in
layer 2 and 0.0000655 in layer 4. Residual errors were 0.0002329,
0.0001192 and 0.0000613. Real device error is substantially higher
than ideal split CPU operand rounding. Other effects include FPU
arithmetic, SFPU functions and reduction order.

The 351c4dc022a prompt probe finished in 81.02 s. It used
embedding rows in layer 0 and the same setup with replicated
FP32 hidden states in layer 2. Lengths above 128 use rotations
of the 128 teacher rows with a fresh full FP32 reference.
It checked live outputs and the first B1 step on both full and
counted tails, immutable slot zero, exact duplicate snapshots,
and bitwise equivalence of every resumed live row and terminal
cache following the internal 128-token snapshot. All passed,
including 117/128 and 401/512 valid rows. The table gives relative
L2 errors against the same CPU computation at each stage.

| Layer | Rows | Input projection | Mamba output | History | State | Residual | Branch | B1 step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0|32|0.0002007|0.0002770|0.0002023|0.0001096|0.0002580|0.0002930|0.0002679|
|0|117|0.0002037|0.0003209|0.0001944|0.0001123|0.0002354|0.0002816|0.0001968|
|0|128|0.0002037|0.0003200|0.0001957|0.0001162|0.0002329|0.0002796|0.0001855|
|0|256|0.0002037|0.0003388|0.0002081|0.0001103|0.0002262|0.0002738|0.0001957|
|0|401|0.0002037|0.0003504|0.0002073|0.0000903|0.0002240|0.0002723|0.0002208|
|0|1024|0.0002037|0.0003755|0.0001996|0.0001110|0.0002233|0.0002729|0.0001579|
|2|32|0.0002364|0.0003636|0.0002489|0.0003266|0.0001407|0.0005146|0.0002330|
|2|117|0.0002414|0.0004149|0.0002847|0.0002766|0.0002006|0.0005684|0.0002545|
|2|128|0.0002414|0.0004161|0.0002589|0.0003510|0.0002045|0.0005664|0.0004173|
|2|256|0.0002414|0.0004335|0.0002816|0.0003130|0.0002070|0.0005750|0.0003261|
|2|401|0.0002414|0.0004373|0.0002446|0.0002782|0.0002097|0.0005731|0.0003733|
|2|1024|0.0002414|0.0004475|0.0002427|0.0003173|0.0002095|0.0005695|0.0003156|

Median µs measured by traces. At T32 each trace instance uses
two posts with alternating sites, so the post time below is
half the measured pair. At grouped lengths each trace instance
runs one post including the TP sum. The slow grouped post with
plain pulls warrants the independent transfer tests below.

| Layer | Rows | Input | SSD | Post | Sum |
|---|---:|---:|---:|---:|---:|
|0|32|247.976|48.233|84.150|380.359|
|0|128|528.970|154.240|234.317|917.527|
|0|256|926.457|295.890|1191.346|2413.693|
|0|1024|3553.695|1134.246|4838.398|9526.339|
|2|32|196.027|48.053|85.266|329.346|
|2|128|478.730|156.074|230.494|865.298|
|2|256|904.415|309.672|1203.347|2417.434|
|2|1024|3527.824|1132.796|5103.343|9763.963|

#### Wide schedule controls

`tt.test_wide_schedule` at 86d2dd075e7 passed all bitwise comparisons
in 70.02 s on December 27. Decode compares eight distinct rotations of
input rows and slots. Every rotation compares all replicas and both
final cache tensors. The timing trace reuses the final two steps with
alternating communication slots. Prompt uses the exact same projected
inputs, cache and outputs for each stage separately. Times are median
trace µs per step or prompt. The first number in each row is the
wide precision control and each subsequent number enables one of the
schedules in the indicated order. These figures exclude host setup.

| Stage | Environment variable suffix | Values | Control µs | Trial A | Trial B | Trial C |
|---|---|---|---:|---:|---:|---:|
|B1 layer|WIDE_STATE|0,1,2,3|124.741|89.921|77.663|77.033|
|B16 layer|WIDE_STATE|0,1,2,3|232.612|220.309|211.561|208.081|
|128 input|WIDE_RELAY|0,3,11|482.878|104.118|98.899| |
|128 scan|WIDE_SCAN|0,1,2|155.099|98.645|99.902| |
|128 post|WIDE_RETURN|0,1,2|237.091|175.089|172.186| |
|1024 input|WIDE_RELAY|0,3,11|3525.956|647.120|630.457| |
|1024 scan|WIDE_SCAN|0,1,2|1137.337|650.515|572.306| |
|1024 post|WIDE_RETURN|0,1,2|5087.035|892.715|998.925| |

With a common setting across lengths, the projected sum for layer 2
is 373.890 µs at T128 and 2095.478 µs at T1024. These projections use
state 3, relay 11, scan 2, return 1 with a `CASCADE_` prefix on each
name. Compared to 23 layers at about 65 µs B1 and 250 µs T128 before
widening, this projects about 0.28 ms more per B1 step and 2.85 ms
more per T128 prompt. These estimates omit host overhead and changes
outside Mamba. The settings require full integrated validation.

#### Alignment of high and low operands

The CPU sweep in [face_alignment.py](../reference/face_alignment.py)
suggested a roughly twofold drop in projection error using a common
step size for each group of 16 input channels. A later control
on actual routing rows in e54310a25c6 inferred alignment in groups
of eight. This changes the expected absolute error of those
historical projections. The router experiment supersedes their
K16 assumption. The device comparisons below include both possible
activation grids.

`CASCADE_FACE_SPLIT_BITS` activates a shared exponent for both
normalized projection inputs and the mixed output of each selected
wide Mamba layer. Zero keeps the original BF16 high term and BF16
remainder. Values 1 through 6 retain that many fraction bits
relative to the largest input exponent in each independent group.
The residual retains BF16 precision. `CASCADE_FACE_SPLIT_K` selects
16 or 8 adjacent channels within each user row. No scale is read
from a later prompt row. The measured projection work, weight reads
and TP traffic are unchanged. In the K16 case the extra SFPU work
includes seven horizontal shifts and four maximum operations per
pair of vectors. K8 separates two groups with masks at the same
time, seven shifts per group. At T128 there are 64 vector pairs
per projection column and 64 per final normalization worker. At
30 instructions per pair this projects about 1.4 µs extra in each
stage at 1.35 GHz if none of that work overlaps other computation.

* a2ffd30a2af implements K16. Estimated 0.15 h including CPU
  simulation and kernel validation, actual 0.14 h from 04:37
  through 04:45 UTC, December 27. The run took 114.02 s on device.
  It included T32 and T128 direct teacher inputs, an identity
  projection and the first 16 decode steps with identical rows
  across all users. All checks passed. K16 b=3 gave the smallest
  branch error on every tested layer for both B1 and T128.
* 7faa5f8f6d3 adds K8. Estimated 0.05 h, actual 0.03 h from
  04:50 through 04:52 UTC with all nine offline compute variants
  compiled before device tests. Both experiments used wide state 3,
  relay 11, scan 2 and return 1 together with FP32 TP and all wide
  Mamba layers.
* a4a54f0df77 adds the SSD operand mask `CASCADE_SCAN_FACE`.
  Bit 0 selects C and the lower triangular decay matrix. Bit 1
  re-splits the two transposed dt X terms along time for the carry
  product. Padded rows have dt zero before this split. Bit 2
  also splits B and the preceding state for transposed right
  operands. The number of products remains 52 per worker per
  32-row chunk. Reusing the available two planes of decay scratch
  for the transposition adds no L1 allocation. Five tiles per chunk,
  16 vector pairs per tile and 30 additional operations per pair
  suggest up to about 7.1 µs extra on the T128 critical worker
  for bit 0. Estimated 0.08 h, actual 0.04 h including offline
  tests, 05:02 to 05:04 UTC.

Identity, projection, scan and branch below are relative L2 errors
at T128, summing squared error over the entire tensor
before the norm ratio. Identity uses only one nonzero weight per
output. The first comparison is against FP32 and the second against
the selected CPU split applied to the same FP32 norm. Decode B1
and B16 match bit for bit and have one shared error column. Time
is the sum of individual stage medians, measured in µs.

| K | b | Layer | Identity FP32 | Identity split | Input | Scan | Branch | B1 and B16 branch | T128 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|—|0|0|0.0000025|0.0000007|0.0002037|0.0003200|0.0002796|0.0002709|360.905|
|—|0|2|0.0000024|0.0000008|0.0002414|0.0004161|0.0005664|0.0004320|360.288|
|—|0|32|0.0000025|0.0000006|0.0002345|0.0010842|0.0008620|0.0004628|360.871|
|16|2|0|0.0002000|0.0000065|0.0001071|0.0003276|0.0002025|0.0001447|365.490|
|16|2|2|0.0002054|0.0000041|0.0001432|0.0003781|0.0004359|0.0002393|362.142|
|16|2|32|0.0002160|0.0000043|0.0001740|0.0010454|0.0008074|0.0003135|360.750|
|16|3|0|0.0001082|0.0000031|0.0000772|0.0002805|0.0001764|0.0000996|366.164|
|16|3|2|0.0001147|0.0000022|0.0001066|0.0003457|0.0004035|0.0001624|361.507|
|16|3|32|0.0001241|0.0000036|0.0001244|0.0010126|0.0007707|0.0002673|361.466|
|16|4|0|0.0000597|0.0000019|0.0000882|0.0002716|0.0001794|0.0001032|362.250|
|16|4|2|0.0000610|0.0000027|0.0001224|0.0003561|0.0004201|0.0002163|362.061|
|16|4|32|0.0000662|0.0000050|0.0001304|0.0010625|0.0008037|0.0002734|409.960|
|8|2|0|0.0001566|0.0000064|0.0000874|0.0003022|0.0001855|0.0001200|365.419|
|8|2|2|0.0001570|0.0000038|0.0001151|0.0003590|0.0004151|0.0002057|363.105|
|8|2|32|0.0001633|0.0000034|0.0001357|0.0009818|0.0007616|0.0002289|363.044|
|8|3|0|0.0000831|0.0000031|0.0000703|0.0002734|0.0001721|0.0000920|369.669|
|8|3|2|0.0000871|0.0000023|0.0000965|0.0003377|0.0003959|0.0001546|361.783|
|8|3|32|0.0000923|0.0000036|0.0001084|0.0009859|0.0007493|0.0002307|361.255|
|8|4|0|0.0000454|0.0000018|0.0000877|0.0002686|0.0001784|0.0001036|362.275|
|8|4|2|0.0000456|0.0000026|0.0001217|0.0003543|0.0004202|0.0002199|361.204|
|8|4|32|0.0000491|0.0000049|0.0001286|0.0010526|0.0007964|0.0002565|364.060|

K8 completed in 86.02 s. Tests on 7faa5f8f6d3 showed bitwise
equality between the two decode batch sizes and all four replicas
in every case. K8 with b=3 produced the lowest T128 projection
error in all three layers, including a reduction from 0.0002414
to 0.0000965 in layer 2. All three T128 branches also improved.
Its 361.783 µs total for layer 2 costs 1.495 µs more than the
original high plus low split. The T128 branch still diverged much
more than the shorter decode sample in layer 32. That suggested
testing the internal matmuls independently of the input projection.

#### SSD on CPU-generated projections

The 74.03 s `tt.test_scan_face` experiment at a4a54f0df77 fixes the
input to the CPU FP32 projection, so this isolates the SSD recurrence,
normalization and readout. The final comparison applies the original
CPU FP32 output weights to these readouts before comparing to the
FP32 branch. Mode -1 uses the ordinary SSD interface with those
projected inputs cast once to BF16. All other modes use the FP32
interface, wide scan 2, K8 b=3 for the final normalized activation,
and either zero, one, two or all three extra internal splits selected
by the mask above. The history columns refer to just the trailing
three convolution inputs. All snapshots matched the live cache
exactly. Outputs after 84 traced launches matched the original
result. Relative L2 errors and isolated trace medians follow.

| Layer | Rows | Mask | Readout | History | State | FP32 post | µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
|0|128|0|0.0002534|0.0000000|0.0001007|0.0001532|111.462|
|0|128|1|0.0001545|0.0000000|0.0001007|0.0000958|97.424|
|0|128|3|0.0001482|0.0000000|0.0000618|0.0000927|100.740|
|0|128|7|0.0001075|0.0000000|0.0000618|0.0000648|113.354|
|0|128|-1|0.0036530|0.0016562|0.0011492|0.0021095|54.907|
|0|1024|0|0.0003048|0.0000000|0.0001121|0.0001649|595.250|
|0|1024|1|0.0001947|0.0000000|0.0001121|0.0001056|653.119|
|0|1024|3|0.0001869|0.0000000|0.0000513|0.0001019|634.060|
|0|1024|7|0.0001164|0.0000000|0.0000513|0.0000635|727.726|
|0|1024|-1|0.0039745|0.0016435|0.0012135|0.0020953|346.518|
|2|128|0|0.0003185|0.0000000|0.0002766|0.0003660|89.682|
|2|128|1|0.0001998|0.0000000|0.0002766|0.0002267|97.309|
|2|128|3|0.0001811|0.0000000|0.0001470|0.0002055|100.708|
|2|128|7|0.0001203|0.0000000|0.0001470|0.0001337|113.293|
|2|128|-1|0.0037898|0.0016535|0.0026148|0.0039443|55.596|
|2|1024|0|0.0003490|0.0000000|0.0002264|0.0003786|611.316|
|2|1024|1|0.0002235|0.0000000|0.0002264|0.0002401|597.466|
|2|1024|3|0.0002018|0.0000000|0.0001206|0.0002178|632.007|
|2|1024|7|0.0001272|0.0000000|0.0001206|0.0001344|731.025|
|2|1024|-1|0.0039665|0.0016401|0.0026629|0.0040060|416.552|
|32|128|0|0.0009544|0.0000000|0.0001134|0.0007200|107.760|
|32|128|1|0.0007853|0.0000000|0.0001134|0.0005629|97.133|
|32|128|3|0.0008309|0.0000000|0.0000663|0.0005478|100.499|
|32|128|7|0.0003196|0.0000000|0.0000663|0.0002230|112.826|
|32|128|-1|0.0117349|0.0016845|0.0015655|0.0078819|55.623|
|32|1024|0|0.0010754|0.0000000|0.0000877|0.0008142|601.949|
|32|1024|1|0.0008281|0.0000000|0.0000877|0.0006470|597.965|
|32|1024|3|0.0008216|0.0000000|0.0000503|0.0006065|666.371|
|32|1024|7|0.0003050|0.0000000|0.0000503|0.0002258|734.456|
|32|1024|-1|0.0096950|0.0016677|0.0019204|0.0072493|346.784|

Mask 7 yields layer 32 T1024 FP32 post error 0.0002258 compared
with 0.0008142 for mask 0 and 0.0072493 for the ordinary interface.
A complete T128 sweep across all 23 Mamba layers would add about
0.54 ms if every layer incurred the same cost as layer 2, and
the T1024 cost would increase by about 3 ms at the median across
probed layers. Each SSD probe was an isolated test. Accuracy and
speed under the model settings as a whole determine qualification.

#### SSD paired grids and instruction scheduling

Two residual inputs to an SSD product use separate row grids only
when both rows contract along K, as in C × Bᵀ and C × stateᵀ. At
b=4 the rounded high terms on each side are exact multiples of the
grid step. Each rounded component can increase its exponent by at
most one. Their product then needs at most 4 + 4 + 2 aligned fraction
bits relative to the largest individual operand exponents. This
motivated an independent `CASCADE_SCAN_PAIRED_BITS` trial at 4 and
5, keeping b=3 unchanged for all other splits. The 5-bit case can
exceed the inferred high-phase budget. Decode uses SFPU products and
reductions throughout the recurrence, so it has no analogous HH
product correction inside the mixer. Decode still benefits from the
two activation grids at the input and output projections.

The SFPI assembly for K8 contains a no-op after every horizontal
rotate even when two independent masked groups are reduced in parallel.
`CASCADE_SCAN_FAST` bit 0 interleaves those independent rotations
using explicit Blackhole instructions, eliminating 14 no-ops per
pair while preserving the grid and rounding order. For active C,
state, triangular weight and carry splits, ten tiles × 16 pairs ×
14 avoided instruction slots × four blocks at T128 give 6.64 µs
of potential savings at 1.35 GHz on each critical worker. Bit 1
handles two split input tiles at a time to halve the number of
destination handoffs on the four-tile operands. Bit 2 retains the
same matmul configuration across the two carry destinations. Both
target the gap between the isolated projection floor and the original
113 µs T128 scan. No traffic or arithmetic is removed from the
precision computation. Estimate 0.14 h for implementation and offline
testing. Actual time 0.08 h, 05:21–05:26 UTC.

06dda5a8eee ran for 120.03 s. Against schedule 0 at each paired
precision, schedules 1, 3 and 7 passed bitwise comparisons of
all high and low readout planes, recurrent cache tensors and
history. Median µs across all nine layer and precision combinations
were 113.083, 109.076, 110.493 and 108.985 at T128, and 733.176,
702.281, 710.745 and 700.859 at T1024. The interleaved shift alone
delivered nearly the full gain. The table uses direct CPU input
projections as above. State errors did not change with the paired
precision as it affects only the readout.

| Rows | Bits | FP32 post L0 | FP32 post L2 | FP32 post L32 | Schedule 0 µs | Schedule 1 µs | Schedule 3 µs | Schedule 7 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|128|3|0.0000648|0.0001337|0.0002230|113.008|109.076|110.493|109.057|
|128|4|0.0000609|0.0001214|0.0001918|113.083|108.910|110.636|108.960|
|128|5|0.0000642|0.0001204|0.0001807|113.412|109.377|110.353|108.985|
|1024|3|0.0000635|0.0001344|0.0002258|733.176|700.812|710.381|701.660|
|1024|4|0.0000579|0.0001188|0.0001732|731.643|701.570|713.879|700.859|
|1024|5|0.0000622|0.0001215|0.0001790|734.271|706.711|710.305|699.199|

Four fraction bits improved every layer at T1024. Five improved
two layers at T128 relative to four but regressed on all three at
T1024. Any precision change requires a full trajectory validation.

#### B16 in-place compensated state and row movement

The joined B16 measurement at a 4,096-token decode history
charged 2510.97 µs to the wide Mamba mixer and 391.41 µs to
its DRAM floor. That leaves 92.15 µs per layer. The initial
compensated schedule waits for write completion on each user
and gathers 16 channels from 16 users as two 64-byte reads
per user. Earlier BF16 trials showed that waiting once on a
window of carry pages instead of once per user saved 14.63 µs.
A target of 25–40 µs including the gather changes would save
0.58–0.92 ms over 23 layers.

`CASCADE_WIDE_WINDOW` only affects B16 compensated decode.
Bit 0 aliases each of 24 input state pages after its final read.
The first 40 workers write from BRISC, the others from NCRISC,
with one final drain barrier. Both sides retain all state pages
in L1 for the life of the program. Bit 1 pushes disjoint 128-byte
readout rows to the first worker per channel. The 32 normalization
workers then pull one continuous 2048-byte region per channel.
This reduces the 16,384 norm reads to 512, replacing them with
704 short writes. Bit 2 sends each of the two normalized BF16
planes by grid multicast. Bit 3 sends the dt vector by multicast
and merges adjacent projection and convolution data into single
packets. Bit 4 lets the reader assemble the history tiles during
the two normalized-operand exchanges. CPU estimate 0.08 h,
implementation and offline validation 0.045 h, 05:33–05:36 UTC.

At 274856acfe3 all 13 trial setups completed in 61.02 s.
Every FP32 output and cache element agreed with the control on
eight successive steps with rotated slot IDs. The third and fifth
zero-based steps included holes. The timings are half the traced
two-site pair with all active users. The final column extrapolates
one-layer savings to all 23 Mamba layers.

| Window mask | µs per layer | Saved µs per layer | Projected model savings, ms |
|---:|---:|---:|---:|
|0|201.023|0.000|0.0000|
|1|195.393|5.629|0.1295|
|2|183.885|17.138|0.3942|
|4|256.464|-55.442|-1.2752|
|6|235.798|-34.775|-0.7998|
|3|188.375|12.647|0.2909|
|7|231.625|-30.603|-0.7039|
|11|178.571|22.452|0.5164|
|15|231.117|-30.094|-0.6922|
|19|180.484|20.538|0.4724|
|23|229.464|-28.441|-0.6541|
|27|175.708|25.315|0.5822|
|31|227.905|-26.882|-0.6183|

Window 27 eliminated enough overhead to meet the lower bound of
the target. Multicasting the large split operands at bit 2 cost
roughly 50 µs even with all other options enabled. Small dt
multicasts and assembling rows at their primary owner are preferable.

#### Paired normalization gather

A preceding B16 writer trace charged 767.98 µs to the normalized
activation and its two transfers, or 33.39 µs per layer. B1 cost
27.75 µs. Two sequential vertical exchanges used 2 × 84 × 2048 B
per B16 consumer in the relay phase. Only half of each tile is
live. A common transfer can omit the unused rows, needs one
barrier sequence and uses the same 84-tile store. The projected
saving is 12 µs at B16. At B1, four 32-byte packets from the same
core can share the packet setup. A 4 µs saving would recover
0.09 ms over the model.

The new optional gather choices apply to B1 or B16 in wide
Mamba mode. Mode 1 reads both planes directly from each source.
Modes 2 and 3 expose complete groups of 12 or 28 normalized
tiles before the remaining transfers complete. Mode 4 pushes
both planes out to each of 81 receivers. Modes 5 and 6 use
a single horizontal or vertical relay at B16. Each hop covers
both planes, with the 1024-byte active prefix from each tile.
All paths retire any outstanding writer-side weight reads before
publishing those operands. The CB60 descriptor in wide Mamba
now selects the same height as CB2, including its alias of CB21.
The full-tile reference is compared against half-height mode 7
before gathering alternatives. Estimated 0.08 h. Actual 0.04 h
including compilation, 05:46–05:48 UTC.

ce7c05e7c2c ran eight consecutive steps through layer 2 with
permuted slots, including holes in two B16 metadata rows at
different steps. Every live output on every rank and the raw
history and state agreed bit for bit with the full-height
reference. Timings are medians per layer from two successive
steps in a trace. B16 uses `CASCADE_WIDE_WINDOW=27`, both widths
use `CASCADE_WIDE_STATE=3`. Gather −1 uses full-height projections,
0 is half-height without changing the gather, and 1 to 6 add
the respective schedule to the half-height path. Device run
65.01 s.

| Batch | Gather | µs | Gain vs full µs | Gain vs half µs | Estimated gain vs full over 23 layers ms |
|---:|---:|---:|---:|---:|---:|
|1|-1|77.721|0.000|0.000|0.0000|
|1|0|76.326|1.394|0.000|0.0321|
|1|1|74.676|3.044|1.650|0.0700|
|1|2|74.572|3.149|1.755|0.0724|
|1|3|83.171|-5.451|-6.845|-0.1254|
|1|4|74.960|2.760|1.366|0.0635|
|16|-1|175.877|0.000|0.000|0.0000|
|16|0|171.113|4.764|0.000|0.1096|
|16|1|216.417|-40.539|-45.304|-0.9324|
|16|2|180.548|-4.671|-9.435|-0.1074|
|16|3|199.651|-23.774|-28.538|-0.5468|
|16|4|173.560|2.317|-2.447|0.0533|
|16|5|175.275|0.602|-4.162|0.0138|
|16|6|173.712|2.166|-2.599|0.0498|

`CASCADE_WIDE_GATHER_1=2` gave 1.755 µs beyond the half-height
change. None of the new exchange schedules at B16 improved on
the half-height control. These are isolated comparisons without
the embedding, prefix or handoff paths of a full model test.

#### Applying the grid to the state update

The preceding masks grouped dt X along time, but the scaled B
term used ordinary BF16 plus remainder. Reconstructing the carry
from accurate projections still left relative error 0.0000503 to
0.0001206 at T1024. `CASCADE_SCAN_STATE_BITS` applies a shared
K8 exponent to both operands of the state update. The dt X rows
use the existing horizontal split after transposition with the
selected fraction bits. The scaled B tiles need the corresponding
peak for every successive eight time rows, computed in registers
with a transpose of the four row groups followed by a vertical
maximum. This leaves the existing matrix layout unchanged. Each
padded row has its time increment set to zero. The new experiment
also zeros that row's B coefficient before measuring the peaks,
so unrelated padding cannot affect the state through its exponent.

The target is relative error below 0.00002 on the updated state
when projections are computed exactly. At six fraction bits the
first rounding loses at most half a step of 1/64 of the largest
input exponent before storing that loss in the BF16 second term.
The sweep also covers four and five fraction bits, since increasing
the first term can expose more HiFi4 alignment error. Four tiles of
B time grouping add four groups of about 36 transpose and maximum
instructions each per tile, followed by 32 vector offsets, additions
and splits. At roughly 500 extra instructions per tile and four
tiles per block the extra work is about 6 µs at T128 before overlap
or synchronization. The earlier bound for the trial was 5–15 µs.
Estimated effort 0.15 h, actual implementation 0.05 h including
fifteen offline checks, 05:49–05:53 UTC.

1f6b57a43d9, 116.03 s. All 96 combinations used the original CPU
input projections, four-bit paired operands in the readout and
mask 7. Both schedules gave identical live readouts, raw histories
and terminal states. Alternative padding in the 117-of-128 and
17-of-32 cases also preserved the live rows and both the primary
and duplicated caches. Times below are for schedule 1. Errors
are relative L2. The post column recomputes the output projection
in FP32 from the device readout.

| Rows | Carry bits | State L0 | State L2 | State L32 | Post L0 | Post L2 | Post L32 | Median µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|128|0|0.0000618|0.0001470|0.0000663|0.0000609|0.0001214|0.0001918|109.410|
|128|4|0.0000121|0.0000378|0.0000454|0.0000598|0.0001192|0.0001609|112.145|
|128|5|0.0000065|0.0000579|0.0000206|0.0000594|0.0001187|0.0001551|112.376|
|128|6|0.0001028|0.0002336|0.0000496|0.0000651|0.0001297|0.0001844|112.213|
|1024|0|0.0000513|0.0001206|0.0000503|0.0000579|0.0001188|0.0001732|702.039|
|1024|4|0.0000126|0.0000350|0.0000263|0.0000553|0.0001145|0.0001662|731.056|
|1024|5|0.0000070|0.0000279|0.0000142|0.0000553|0.0001143|0.0001597|731.166|
|1024|6|0.0000839|0.0002136|0.0000498|0.0000614|0.0001330|0.0001903|731.325|
|117|0|0.0000581|0.0000920|0.0000661|0.0000607|0.0001211|0.0001942|109.769|
|117|4|0.0000140|0.0000325|0.0000453|0.0000595|0.0001188|0.0001613|112.418|
|117|5|0.0000065|0.0000415|0.0000208|0.0000591|0.0001182|0.0001565|112.470|
|117|6|0.0000746|0.0001614|0.0000517|0.0000646|0.0001296|0.0001856|112.601|
|17|0|0.0000432|0.0001569|0.0000782|0.0000590|0.0001140|0.0001912|45.728|
|17|4|0.0000136|0.0000298|0.0000529|0.0000590|0.0001140|0.0001912|45.714|
|17|5|0.0000136|0.0000266|0.0000186|0.0000590|0.0001140|0.0001912|45.791|
|17|6|0.0000631|0.0002004|0.0000655|0.0000590|0.0001140|0.0001912|45.881|

Five bits reduced all three T1024 carry errors, without reaching
the 0.00002 target in layer 2. This adds about 29 µs per layer
at T1024 and 3 µs at T128. The rank update is computed only for
the new state after the whole block. Its time grouping cannot
change a live readout in response to tokens that come after it.
The triangular within-block readout retains the earlier causal
operands.

#### Carry rounding and readout controls

The `reference.scan_control` CPU test isolates three sources of
SSD rounding error. The teacher is unchanged. Each probe starts
from the corresponding FP32 hidden rows used in `tt.test_scan_face`.

* Blackhole's softplus implementation checks `INP_FLOAT32` when
  selecting its polynomial even with FP32 destination accumulation.
  The existing lower-degree polynomial and 32-row grouping together
  explain up to 0.0000253 branch error in these probes. The extra
  degree-8 evaluation is at most 32 vectors × about 40 additional
  issue slots per physical block, under 4 µs at T128 before overlap
  at 1.35 GHz. `CASCADE_MAMBA_SOFTPLUS=1` selects the FP32 path
  for both prefill and decode in wide Mamba only.
* A five-bit fraction grid on each factor can still exceed the
  ten aligned product bits if a rounded operand reaches the next
  power of two. `CASCADE_SCAN_CLIP=1` limits the high magnitude
  to 63/32 times the input group's leading power of two. The
  second term includes the entire remaining error. Only five-bit
  grids are affected. On T128 L2, the two BF16 terms alone predict
  0.0000174 carry error, compared with the device's 0.0000579.
  Limiting the high term should leave the former unchanged and
  reduce the latter if exponent growth accounts for this difference.
  A pair of explicit limits costs ten SFPU instructions per pair
  of row vectors in the interleaved path. The estimated additional
  cost over all active grids is 2–5 µs per T128 layer.
* `CASCADE_SCAN_DT_ROW=1` moves the timestep factor from X rows
  to columns of the causal matrix W. Both weightings use the same
  order along the time axis and the same causal mask. A timestep
  row fits in the first tile of the existing prefix CB alongside
  its matching column. This adds one broadcast and a split X
  operand per block, estimated 2 µs per T128 layer. The original
  compensated dt × X transpose is retained for the state update.
  The probe checks its byte equality against the baseline.
  Applying a grid across future time rows of X for readout would
  violate causality. Moving the factor into W avoids that issue.

Run with the original checkpoint and the saved short teacher.

```sh
nice -n 18 python -m models.autoports.nemotron_cascade.reference.scan_control "$W" "$D/short.pt"
```

The table gives isolated CPU errors. The first two columns
after length change only softplus and the recurrence chunk size.
The next three are carry errors with independent BF16 storage
of the two terms but no matrix-unit alignment. The final two
are post-branch errors due solely to the within-block W times X
matrix product at T128, including the assumed K8 alignment
and lower-precision product shifts. Those are estimates, to be
checked against device measurements.

| Layer | Rows | Softplus branch | Softplus carry | Carry 4 | Carry 5 | Limited 5 | dt on X | dt on W |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|128|0.00000835|0.00000067|0.00001245|0.00000560|0.00000560|0.00003159|0.00002851|
|0|1024|0.00000893|0.00000071|0.00001345|0.00000700|0.00000700|—|—|
|2|128|0.00001837|0.00000316|0.00003717|0.00001740|0.00001740|0.00007794|0.00005993|
|2|1024|0.00001827|0.00000503|0.00003527|0.00002031|0.00002032|—|—|
|32|128|0.00002532|0.00000994|0.00004122|0.00002236|0.00002236|0.00009810|0.00004879|
|32|1024|0.00002337|0.00000687|0.00002125|0.00002199|0.00002199|—|—|

CPU exploration on one low-priority thread took 11.86 and 17.81 s
for softplus and prefix controls, 14.52 and 12.70 s for symmetric
and asymmetric grids, and 17.85 s for the readout sweep. The
reproducible combined Python check ran in 29.83 s. Its six readout
errors matched the exploratory CPU calculation. All elapsed times
overlap the device queue. Combined implementation and CPU analysis
at e2e2fc27d4e used 0.08 h, 06:24–06:29 UTC, estimated 0.10 h.
The readout probe at 4e38efda017 used 0.06 h, 06:30–06:33 UTC,
estimated 0.06 h. The standalone check and documentation took
0.04 h, estimated 0.05 h. All 21 offline cross-compilations passed.

Device e2e2fc27d4e ran in 109.02 s with higher-precision softplus
and limited five-bit high terms. The corresponding 4e38efda017
run added row weighting and took 152.03 s including the additional
cache control. All runs used mask 7. Both schedules matched bit for
bit in both 96-case sweeps. Alternative padding did not change live
outputs, history or duplicated states. With row weighting active,
the second test also reran the original weighting and verified the
same history and state bits in each case.

The following measurements use schedule 1. P is the shared grid
width for paired operands in the readout, S is the width for the
new carry. S = 0 uses the earlier split without a column grid on B.
The column headed dt identifies the operand including the timestep
in the causal matrix multiply. Errors are relative L2 with exact
projected rows and the original FP32 output projection. Time is
the median across the three layers.

| Tokens | P | S | dt | State L0 | State L2 | State L32 | Post L0 | Post L2 | Post L32 | µs |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
|128|4|0|X|0.0000618|0.0001471|0.0000766|0.0000601|0.0001200|0.0002044|109.406|
|128|4|0|W|0.0000618|0.0001471|0.0000766|0.0000588|0.0001067|0.0001943|111.682|
|128|4|5|X|0.0000057|0.0000175|0.0000210|0.0000587|0.0001169|0.0001579|114.442|
|128|4|5|W|0.0000057|0.0000175|0.0000210|0.0000573|0.0001035|0.0001338|116.768|
|128|5|5|X|0.0000057|0.0000175|0.0000210|0.0000575|0.0001112|0.0001430|119.829|
|128|5|5|W|0.0000057|0.0000175|0.0000210|0.0000556|0.0001001|0.0001128|122.121|
|1024|4|0|X|0.0000513|0.0001202|0.0000607|0.0000571|0.0001173|0.0001765|702.759|
|1024|4|0|W|0.0000513|0.0001202|0.0000607|0.0000555|0.0001049|0.0001578|727.911|
|1024|4|5|X|0.0000068|0.0000204|0.0000208|0.0000544|0.0001124|0.0001606|755.751|
|1024|4|5|W|0.0000068|0.0000204|0.0000208|0.0000526|0.0000993|0.0001307|775.886|
|1024|5|5|X|0.0000068|0.0000204|0.0000208|0.0000528|0.0001073|0.0001426|798.840|
|1024|5|5|W|0.0000068|0.0000204|0.0000208|0.0000508|0.0000937|0.0001072|817.971|
|117|4|0|X|0.0000581|0.0000920|0.0000766|0.0000599|0.0001199|0.0002075|109.588|
|117|4|0|W|0.0000581|0.0000920|0.0000766|0.0000586|0.0001071|0.0001972|111.915|
|117|4|5|X|0.0000051|0.0000160|0.0000210|0.0000585|0.0001166|0.0001600|114.829|
|117|4|5|W|0.0000051|0.0000160|0.0000210|0.0000570|0.0001039|0.0001346|117.212|
|117|5|5|X|0.0000051|0.0000160|0.0000210|0.0000573|0.0001107|0.0001453|120.045|
|117|5|5|W|0.0000051|0.0000160|0.0000210|0.0000554|0.0001004|0.0001135|122.577|
|17|4|0|X|0.0000433|0.0001569|0.0000944|0.0000589|0.0001135|0.0002037|45.684|
|17|4|0|W|0.0000433|0.0001569|0.0000944|0.0000593|0.0000971|0.0001611|46.106|
|17|4|5|X|0.0000085|0.0000153|0.0000232|0.0000589|0.0001135|0.0002037|45.733|
|17|4|5|W|0.0000085|0.0000153|0.0000232|0.0000593|0.0000971|0.0001611|46.014|
|17|5|5|X|0.0000085|0.0000153|0.0000232|0.0000585|0.0001065|0.0001986|47.067|
|17|5|5|W|0.0000085|0.0000153|0.0000232|0.0000582|0.0000978|0.0001470|47.699|

The 128-row layer 2 carry error fell from 0.0000579 to
0.0000175. This closely matches the CPU estimate 0.0000174 for
storage error alone. The longer layer 2 case reached 0.0000204,
and the layer 32 128-token and 1,024-token errors are still above
the exploratory target of 0.00002. Moving dt into W and using
five-bit paired operands gave the best post errors at both T128
and T1024. Compared with the earlier four-bit paired readout and
five-bit carry in 1f6b57a43d9, at T1024 the branch errors fell
by 8%, 18% and 33% in layers 0, 2 and 32. The isolated cost
increase of about 87 µs per layer would add about 2.0 ms over
23 Mamba layers. That estimate excludes the separate effect of
the higher precision softplus on decode.

#### Matched long-prefix controls

`tt.test_max_scan` at baf5b0229e3 reads four successive 1,024-token
blocks starting at absolute position 1,032,192. Each of layers
0, 2 and 4 receives original FP32 input rows and begins with
the device's transferred history and state. The FP32 teacher
uses the very same initial state. This separates arithmetic on
these four new blocks from previously accumulated errors. A
separate inherited term measures the difference of that teacher
branch against the all-FP32 trajectory. At L0 the test records
the converted FP32 embedding rows in the upload stream and checks
the actual on-device lookup through its effect on the recurrent
state, history and readout. The control without folded inputs
checks projected rows directly. Both paths measure total branch
error and the local output projection error against a CPU
projection of the actual device readout.

This covers one contiguous long-context segment in each of the
earliest three Mamba blocks. It cannot predict expert routing or
end-to-end KL from local relative L2 error. The one-thread CPU
control using previous 8df9c01ca0f captures took 22.24 s for the
three layers, excluding imports. At that precision using the
recorded history in place of complete FP32 history changed the
three new branch outputs by 0.0006293, 0.0008097 and 0.0007802
relative to the exact branch. The TT test requires a newer capture
with a full FP32 history. Implementation estimate 0.12 h, actual
0.06 h including the control and hooks, 06:02–06:06 UTC.

At 2eae6342a94 this matched replay ran in 126.02 s. Its history
from 5d6dc37f56d was saved at the first observed boundary,
before the capture later aborted. These measurements use the
three-bit K8 activation split, P4 and S5 with mask 7 and schedule
1. The elapsed time includes separate sweeps of five P and S
combinations and all embedding and weight controls. This run
precedes the softplus, high term limits and dt weighting trials.
`planes` uses a second BF16 weight plane for each dense operation
and `standard` uses the original matrix. For folded runs, the
project column is measured on the actual uploaded host rows.
The mixed tensor and later columns use the device lookup.
All numbers are relative L2. State change uses the change over
the four-block interval as denominator. Local post compares the
observed branch with the CPU projection of the observed mixed
tensor, isolating the projection and TP summation.

| Layer | Weights | Fold | Project | Mixed | History | State | State change | FP32 post | Local post | Branch | Residual |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|standard|0|0.0000623|0.0001348|0.0000685|0.0000175|0.0000756|0.0000726|0.0000470|0.0000863|0.0000714|
|0|standard|1|0.0000000|0.0001065|0.0000000|0.0000068|0.0000294|0.0000575|0.0000470|0.0000742|0.0000613|
|0|planes|0|0.0000124|0.0001075|0.0000101|0.0000084|0.0000365|0.0000580|0.0000067|0.0000584|0.0000483|
|0|planes|1|0.0000000|0.0001065|0.0000000|0.0000068|0.0000294|0.0000575|0.0000067|0.0000578|0.0000478|
|2|standard|0|0.0000952|0.0001470|0.0001100|0.0000769|0.0001053|0.0001390|0.0000815|0.0001612|0.0000978|
|2|planes|0|0.0000168|0.0001021|0.0000195|0.0000328|0.0000449|0.0000927|0.0000099|0.0000932|0.0000565|
|4|standard|0|0.0000894|0.0000994|0.0001292|0.0000651|0.0001494|0.0001456|0.0000991|0.0001781|0.0001397|
|4|planes|0|0.0000196|0.0000774|0.0000227|0.0000232|0.0000533|0.0001107|0.0000181|0.0001123|0.0000880|

On the same two-plane weights, terminal state error across
the grid choices was as follows. Layer 0 uses the folded input.

| P | S | L0 | L2 | L4 |
|---:|---:|---:|---:|---:|
|3|0|0.0000399|0.0001868|0.0000611|
|4|0|0.0000399|0.0001868|0.0000611|
|4|4|0.0000104|0.0000292|0.0000209|
|4|5|0.0000068|0.0000328|0.0000232|
|4|6|0.0000973|0.0002931|0.0001935|

The second weight plane reduced local post error by factors of
about 7, 8 and 5 in layers 0, 2 and 4. The complete branch changed
less because the mixer contributes additional error. Folding
matched the CPU input projection in all reported digits and
eliminated history error. In this fixture the gain over a split
matrix at the input is smaller than the gain from the second
plane at the output.

#### B16 writer pipeline and FP32 recurrence

The earlier 4,096-token writer data attributed 2.511 ms over
23 layers to the wide mixer, including 0.391 ms for the minimum
state and weight reads. Window 27 had already recovered about
0.58 ms at full height. Three further options target the gap.

1. Issue each subsequent user's input transfers before waiting for
   this user's SFPU output. Each of six users on the busiest stripe
   needs sixteen 64-byte reads and two 32-element transposes, with
   a fence before computation. Hiding five of these groups behind
   the previous user targets 5–10 µs per layer. CB18 reuses the
   inactive FP32 normalization buffer. Three groups of 14 pages
   each fit its 42 pages and remove the prior 40 KiB allocation.
   The projected input barrier retires CB60 before this reuse.
   The readout barrier retires CB18 before the norm uses CB21.
2. Merge two adjacent B16 reads per tile in the final exchange.
   This removes 64 NoC requests per receiver while preserving the
   payload. An expected 1–3 µs saving covers request setup only.
3. Transpose two groups of four SFPU registers to repeat row zero
   of the two input matrices without a lossy broadcast. Use eight
   FP32 Dst tiles for four states, an accumulator, the scaled
   channel input and both broadcasts. Each product and sum is
   rounded in the original order. Removing repeated spills of
   the scaled state, the rank update and the readout term targets
   a further 5–9 µs per layer on six updates × four tiles.
   This is bit 2 of the option mask.

Total predicted saving 0.25–0.50 ms across 23 layers. Estimate
0.14 h for implementation and offline checks, actual 0.07 h,
December 27 07:32–07:37 UTC. All 18 offline compiles passed.
The probe `tt.test_wide_schedule --batch 16 --decode-only
--pipes 0 1 2 3 4 5 6 7` compares each candidate against
the unmodified window 27 across eight steps with rotating
slot IDs and inactive users in two steps.

Device 2882b1d29ae completed the eight-arm test in 40.01 s
on December 27, 08:00 UTC. Each row is one layer's median
time from a two-step trace, divided by two. The last column
multiplies the measured difference by 23 and excludes other
layers, server scheduling and transfer overhead.

| Mask | µs | Saving in µs | Projected ms per step |
|---:|---:|---:|---:|
|0|172.946|0.000|0.0000|
|1|160.272|12.674|0.2915|
|2|170.967|1.978|0.0455|
|3|158.986|13.960|0.3211|
|4|168.653|4.293|0.0987|
|5|155.970|16.976|0.3904|
|6|165.596|7.349|0.1690|
|7|154.838|18.108|0.4165|

Every comparison matched all eight outputs and both terminal
cache tensors exactly. Mask 7 combines all three changes and
reduced the isolated B16 time by 10.47%. The switch
`CASCADE_WIDE_PIPE` applies only to B16 with window 27 and
wide state mode 3. The elapsed device time was 0.011 h and
time waiting for the board from 07:45 UTC was about 0.25 h.

#### Causal readout precision

The paired dense weights use a five-bit high component on a
K8 grid. The three-bit input to the output projection was still
chosen by the general activation switch. I estimated the effect
of this split separately by measuring each product of the SSD
on FP32 activations. The calculations use
`reference.scan_readout`, the weight snapshot and the
`short.pt` per-layer fixture. An initial OpenMP implementation
screened candidates with two threads. The checked-in PyTorch
version uses the same high-phase model and explicitly rounds
every product, including the third-plane terms. Lower-phase
shifts remain inferred. This model leaves nonlinearities in FP32.
It models each local operand conversion and dot-product error
relative to a 32-row scan, then adds that error to the original
reference input of the gated RMSNorm. Its output metric is
branch-relative L2 after the original FP32 output projection,
before adding the residual. No change is made to the golden.

In the 128-token CPU decomposition, changing only the final
activation packing to the three-bit high plus BF16 residual
produced errors of 0.00004762, 0.00007738 and 0.00008450 in
layers 0, 2 and 32. The on-block W × X multiply alone contributed
0.00002851, 0.00005993 and 0.00004878. On the same inputs,
the complete scan arithmetic before packing produced 0.00002939,
0.00006228 and 0.00007675. These errors interact through
normalization. They should not be added. An exact separate
diagonal in W × X reduced the last three errors to 0.00002567,
0.00005283 and 0.00007259. A third term on both carry inputs
gave 0.00002926, 0.00006204 and 0.00006841. Neither isolated
change had the potential of the final activation split.

The candidate in 22cb79d1d35 sets
`CASCADE_SCAN_OUTPUT_BITS=5` for a five-bit K8 grid paired
with the second weight plane. This changes neither the number
of FPU products nor the DRAM traffic. It leaves the grid on
the causal matrix W at three bits. The accumulator limits the
five-bit high term at each shared exponent and preserves the
residual. The checked readout variants in a6bdf7a225e use
`CASCADE_SCAN_READOUT` with independent mask bits.

* Bit 0 quantizes each X value into two terms, the high rounded
  at a step of 2^(max(−3, floor(log₂ |X|)) − 5) with a signed
  magnitude limit of 63 steps. For zero the step is 1/256.
  Only the current X value contributes to the scale. Small
  SiLU results thereby use a common grid without inspecting
  any later row. The low term is the BF16 residual.
* Bit 1 retains a third BF16 term of W. The two new matrix
  products multiply this small residual by both X terms. The
  third plane needs one 2 KiB tile in CB55. This adds two
  HiFi4 tiles to a 32-row block at the readout worker and
  no DRAM traffic. I estimated at most 5% more scan time
  including the SFPU split and CB synchronization.
* Neither bit is used for the state update. The same two
  input planes to the state transpose are formed after the
  W × X multiply retires. A different prompt history or
  different padding must not change the result on live tokens.

CPU search and implementation estimate 0.23 h, actual 0.22 h
from 07:48–08:01 UTC including tests and the standalone probe.
All 12 offline compilations for the output grid and 32 for
the readout masks succeeded. The reference estimates for the
four layers are below.

| Layer | Original output | Five-bit output | Plus X | Plus W | Plus both |
|---:|---:|---:|---:|---:|---:|
|0|0.00005580|0.00003256|0.00002451|0.00002987|0.00002100|
|2|0.00010028|0.00006653|0.00004970|0.00006027|0.00003968|
|4|0.00003622|0.00001224|0.00001048|0.00001151|0.00000960|
|32|0.00011461|0.00008089|0.00007995|0.00007108|0.00006964|

#### Six-bit inputs to paired dense projections

I screened input and output projections on layers 0, 2, 4,
7, 14, 32 and 44. The CPU sweep used every eighth row of the
128-row teacher and eight 16-column groups spread evenly over
each projection. It modeled all K8 groups and all four FPU
phases. The table shows median relative L2 error in parts per
million. There are no changes to the original CPU reference.

| High weight grid | Activation grid | Up | Down |
|---|---|---:|---:|
| Original single BF16 | 3 | 106.9 | 132.9 |
| Paired BF16, 4 | 5 | 15.6 | 25.0 |
| Paired BF16, 4 | 6 | 32.7 | 38.5 |
| Paired BF16, 4 | 6 clipped | 28.7 | 35.8 |
| Paired BF16, 4 clipped | 5 | 15.3 | 24.7 |
| Paired BF16, 4 clipped | 6 | 13.6 | 22.3 |
| Paired BF16, 4 clipped | 6 clipped | 8.4 | 12.7 |
| Paired BFP8_B, 5 | 5 clipped | 31.4 | 53.4 |

The high product has ten aligned fraction bits. Rounding an
operand up through the next power of two can raise the shared
exponent and lose one bit of the other products. Limit the high
operand integer magnitudes to 31 for weights and 127 for inputs,
then store each remainder in the low BF16 plane. Only clipping
both sides realized the full gain. The BFP8_B case quantized
each weight plane along its physical output dimension in groups
of 16 and formed the residual from the first quantized plane.
It reduced storage and roughly doubled the local error.

A second CPU control used all output columns and the first
32 teacher rows. It applied the signed FPU model to the input
and output projections and to the intervening gated scan.
Layer 0 kept the original folded input. The within-block W × X
multiply used readout mask 0. The regular P5/S5 grids were kept.
Joint errors fell less than the isolated projection errors.

| Layer | Regular paired, ppm | Both high terms limited, ppm |
|---:|---:|---:|
| 0 | 32.17 | 29.38 |
| 2 | 66.88 | 61.20 |
| 4 | 9.51 | 9.21 |

At 8e63e0fbf96 `CASCADE_PLANE_CLIP=1` selects four clipped
weight bits and six clipped input bits only on paired dense
operations. The same setting applies to the input normalization
and to the Mamba and attention readouts ahead of an actual
two-plane post. Packed pages follow the corresponding single
page's selected weights. T32 and decode use the original dense
weights. This switch changes no matrix dimensions or traffic.
I estimated about 1 µs per T128 input or output split, less
than 0.15 ms overall, and at most 1.5 ms extra at T1024.

All 58 paired matrices reconstructed their original weights
bit for bit on CPU, 22.63 s excluding imports. Thirteen offline
kernel compilations succeeded. Implementation estimate 0.12 h,
actual 0.08 h December 27, 08:04–08:09 UTC. The CPU screen and
joint model took 45.04 s, 33.01 s and 100.44 s in three runs
using at most two low-priority threads.

#### Further readout controls

The following two-thread CPU estimates start at readout mask 3
and six-bit clipped normalized output from the SSD. They keep
the original projection matrices and compute the post-projection
in FP32. C × Bᵀ builds the causal matrix and C × Sᵀ contributes
the incoming state. These two terms use the same split of C.
The estimated errors below are relative L2 in parts per million.

| Layer | Two planes | Both products with three planes on each side | Extra C plane and six-bit B and S | Extra C and extra carry input plane |
|---:|---:|---:|---:|---:|
|0|17.44|16.06|16.55|16.28|
|2|34.47|29.85|30.86|30.3|
|4|9.06|8.48|8.59|8.57|
|7|34.95|28.62|29.96|29.51|
|14|45.9|29.69|33.08|32.7|
|32|66.09|40.76|43.64|36.51|
|44|39.61|28.48|30.21|30.01|

The asymmetric option clips C at four high fraction bits,
and stores both its residual and the remainder of the rounded
residual. B and the incoming state S use a six-bit clipped high
term and a single BF16 low term. In the last column the same
pattern is applied to (dt X)ᵀ and the decayed B inside the
state update. This estimates recoverable precision and omits
alignment losses on products of the second and third terms.
The fourth column alone preserves the stored state. It needs
four extra BF16 tiles per worker and eight additional FPU tiles
on the critical path per block plus four SFPU splits. Estimated
overhead 7–12% of scan time, 0.2–0.3 ms over 23 layers at T128.
Controls took 66.22 and 49.53 seconds. Estimated CPU analysis
0.06 h, actual 0.04 h from 08:09 to 08:11 UTC.

#### On-device evaluation of the causal grids

I repeated the 4,096-row capture starting at 1,032,192 with
the same history and state as the matched controls above.
Both P and S use five high fraction bits. All runs keep the
row timestep, precise softplus, high-component bounds and two
dense weight planes. The first trial 22cb79d1d35 took 43.01 s.
It used five high bits at the SSD output and mask 0. The
following matched controls at a6bdf7a225e include that arm
along with the original three-bit output split and all mask
values. Post columns use the same local definitions as in
the preceding matched controls. The last column measures
the reduction of branch error versus three-bit output.
All five variants matched history and state bit for bit.
Layer 0 is folded in this table.

| Layer | Fold | Bits | Mask | Mixed | History | State | State change | FP32 post | Local post | Branch | Residual | Reduction % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|1|3|0|0.0000970|0.0000000|0.0000063|0.0000272|0.0000523|0.0000067|0.0000527|0.0000436|0.0|
|0|1|5|0|0.0000580|0.0000000|0.0000063|0.0000272|0.0000322|0.0000025|0.0000323|0.0000267|38.7|
|0|1|5|1|0.0000464|0.0000000|0.0000063|0.0000272|0.0000251|0.0000025|0.0000253|0.0000209|52.0|
|0|1|5|2|0.0000528|0.0000000|0.0000063|0.0000272|0.0000293|0.0000025|0.0000295|0.0000243|44.0|
|0|1|5|3|0.0000397|0.0000000|0.0000063|0.0000272|0.0000215|0.0000025|0.0000216|0.0000179|59.0|
|2|0|3|0|0.0000876|0.0000195|0.0000187|0.0000256|0.0000777|0.0000099|0.0000784|0.0000476|0.0|
|2|0|5|0|0.0000502|0.0000195|0.0000187|0.0000256|0.0000482|0.0000036|0.0000484|0.0000294|38.3|
|2|0|5|1|0.0000424|0.0000195|0.0000187|0.0000256|0.0000406|0.0000036|0.0000408|0.0000247|48.0|
|2|0|5|2|0.0000471|0.0000195|0.0000187|0.0000256|0.0000452|0.0000036|0.0000454|0.0000275|42.1|
|2|0|5|3|0.0000386|0.0000195|0.0000187|0.0000256|0.0000369|0.0000036|0.0000372|0.0000226|52.6|
|4|0|3|0|0.0000675|0.0000227|0.0000131|0.0000301|0.0000997|0.0000181|0.0001013|0.0000795|0.0|
|4|0|5|0|0.0000339|0.0000227|0.0000131|0.0000301|0.0000497|0.0000061|0.0000500|0.0000392|50.6|
|4|0|5|1|0.0000331|0.0000227|0.0000131|0.0000301|0.0000468|0.0000061|0.0000471|0.0000369|53.5|
|4|0|5|2|0.0000336|0.0000227|0.0000131|0.0000301|0.0000485|0.0000061|0.0000489|0.0000383|51.7|
|4|0|5|3|0.0000327|0.0000227|0.0000131|0.0000301|0.0000456|0.0000061|0.0000459|0.0000360|54.7|

Without the folded lookup, L0 branch error fell from 0.0000533
to 0.0000229. None of these local changes estimates a KL score
directly. For a check against the short CPU model, the second
part of the same job supplied FP32 input projections and used
five output fraction bits. Each length also ran schedule 0 with
the original timestep weighting as a state control. Both
schedules returned identical readouts and caches with the same
settings. Altering padded tokens preserved every live output
and both saved tensors at 17 and 117 rows. The entire device
job took 181.03 s. The following times use schedule 1.

| Layer | Live rows | Mask | Schedule | Mixed | History | State | FP32 post | µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|17|0|1|0.0000436|0.0000000|0.0000085|0.0000297|47.365|
|0|117|0|1|0.0000509|0.0000000|0.0000051|0.0000317|122.622|
|0|128|0|1|0.0000523|0.0000000|0.0000057|0.0000326|122.404|
|0|1024|0|1|0.0000533|0.0000000|0.0000068|0.0000302|818.245|
|2|17|0|1|0.0000522|0.0000000|0.0000153|0.0000567|47.485|
|2|117|0|1|0.0000578|0.0000000|0.0000160|0.0000662|121.791|
|2|128|0|1|0.0000579|0.0000000|0.0000175|0.0000662|122.091|
|2|1024|0|1|0.0000570|0.0000000|0.0000204|0.0000619|817.735|
|0|17|3|1|0.0000314|0.0000000|0.0000085|0.0000215|47.913|
|0|117|3|1|0.0000347|0.0000000|0.0000051|0.0000212|125.526|
|0|128|3|1|0.0000346|0.0000000|0.0000057|0.0000211|125.209|
|0|1024|3|1|0.0000371|0.0000000|0.0000068|0.0000204|846.397|
|2|17|3|1|0.0000337|0.0000000|0.0000153|0.0000359|48.048|
|2|117|3|1|0.0000357|0.0000000|0.0000160|0.0000400|125.671|
|2|128|3|1|0.0000355|0.0000000|0.0000175|0.0000396|125.402|
|2|1024|3|1|0.0000364|0.0000000|0.0000204|0.0000385|846.743|

At 128 rows, the mean over L0 and L2 increased from 122.25 to
125.31 µs. At 1,024 rows it increased from 817.99 to 846.57 µs.
These differences project to 0.070 and 0.657 ms respectively for
the 23 recurrent layers. All measured scan overheads stayed within
the initial 5% estimate. At T128 the five-bit mask 3 FP32 post
errors of 0.0000211 and 0.0000396 match the modeled 0.0000210
and 0.0000397 within two parts per million.

The CPU descriptor review of 8e63e0fbf96 covered 1,038 cases.
It evaluated the page and width selectors and projection flag
logic on the paired or original matrix shapes. With
`CASCADE_PLANE_CLIP=1`, output override 0 and page selection
0, 2, 4, 5, 12, 19, 26, 33 and 42, nine dense layers selected
the six-bit split on input, mixer output and post weights on
solo T128 and packed two- and eight-page traces. Ordinary
T256, T512 and T1024 used 29 paired layers. Folding omitted
only input projection zero. Unpaired layers retained three
activation bits. Query and key settings remained 4 and 5
respectively. Estimate 0.03 h, actual 0.02 h at 08:20 UTC.

At 08:53 UTC I also checked the c42cd1f8fa5 hang. Every
chip had 81 NCRISCs in `folded_input.hpp:14`, 81 BRISCs
waiting for CB8 at `mamba_wide_writer.hpp:11` and 19 at
the barrier. This is before the writer pipeline, consistent
with the uninitialized-ID failure in the main report. No
change to the pipeline would unblock that transfer. Estimate
0.02 h, actual 0.01 h for call-stack attribution.

The first dense clipping probe at 8e63e0fbf96 stopped after
42.01 seconds. The wrapper passed the HF snapshot in place of
the residual capture to `test_attention_precision`, so layer 5
could not load `residual-4.pt`. It also lacked the S5 option
in the completed Mamba control arm. This trial provided no
comparison. The corrected probe sets S5 explicitly and reads
the 1M residual capture from 8df9c01ca0f.

#### Six-bit activation grid on clipped dense pairs

The corrected 8e63e0fbf96 replay at 09:43:35 UTC used
`CASCADE_SCAN_STATE_BITS=5`, `CASCADE_SCAN_OUTPUT_BITS=5`,
`CASCADE_SCAN_READOUT=3`, `CASCADE_PLANE_BITS=5` and
`CASCADE_PROMPT_PLANES=all`. Grid 1 clips at 31 signed steps
for a BF16 weight group and 127 steps for an activation group,
so the high product never crosses the intended exponent. Grid
0 is the original paired path. Mamba checks compare to FP32
using the same short hidden inputs. Decode is a single B1
continuation with the ordinary single matrix. The 117-row case
uses a padded T128 prefill. All TP replicas agreed exactly on
live output rows. Reusing the 128-row snapshot on the long
case reproduced both the suffix readout and terminal history
and state bit for bit.

| Layer | Rows | Grid | Project | Scan | History | Carry | Branch | Decode | Input µs | Scan µs | Post µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|2|117|0|0.0000169|0.0000388|0.0000227|0.0000217|0.0000444|0.0000779|—|—|—|
|2|117|1|0.0000088|0.0000317|0.0000147|0.0000187|0.0000365|0.0000784|—|—|—|
|2|128|0|0.0000169|0.0000387|0.0000185|0.0000227|0.0000441|0.0000925|156.919|124.673|139.600|
|2|128|1|0.0000088|0.0000314|0.0000103|0.0000195|0.0000361|0.0000932|158.628|125.038|140.287|
|2|1024|0|0.0000169|0.0000394|0.0000188|0.0000248|0.0000428|0.0001124|864.593|847.902|556.631|
|2|1024|1|0.0000088|0.0000321|0.0000093|0.0000223|0.0000352|0.0001111|872.072|847.725|556.983|
|4|117|0|0.0000184|0.0000099|0.0000219|0.0000209|0.0000103|0.0000799|—|—|—|
|4|117|1|0.0000097|0.0000091|0.0000131|0.0000197|0.0000094|0.0000800|—|—|—|
|4|128|0|0.0000184|0.0000100|0.0000242|0.0000241|0.0000105|0.0000958|158.368|125.352|139.800|
|4|128|1|0.0000097|0.0000092|0.0000129|0.0000200|0.0000095|0.0000953|158.069|125.071|140.334|
|4|1024|0|0.0000184|0.0000148|0.0000197|0.0000187|0.0000148|0.0000895|869.423|846.800|555.902|
|4|1024|1|0.0000097|0.0000079|0.0000106|0.0000173|0.0000078|0.0000887|870.637|846.794|556.824|

On attention layer 5 the inputs are the final 1,024 captured
TT residuals from 8df9c01ca0f. This is a fresh causal segment
with an empty KV cache. The shorter arm uses the identical
initial 128 rows. All compared activations and caches agreed
bit for bit across prompt widths with a fixed grid. The
local FP32 projection uses the same input residual. K here
includes its BF16 residual component and V is single BF16.

| Rows | Grid | Q | K | V | Mixed | Output | µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0 | .00001875 | .00000919 | .00159575 | .00087645 | .00089610 | 310.18 |
| 128 | 1 | .00001216 | .00000551 | .00159547 | .00087357 | .00088930 | 311.80 |
| 1024 | 0 | .00001919 | .00000948 | .00162004 | .00057980 | .00060814 | 2369.63 |
| 1024 | 1 | .00001253 | .00000555 | .00161972 | .00057211 | .00058440 | 2393.70 |

The most sensitive Mamba branch here was layer 2. Relative
error on T1024 dropped from 42.8 to 35.2 ppm. Layer 4 dropped
from 14.8 to 7.8 ppm. For attention the Q and K improvements
outweigh the small timing difference locally, although this
control cannot predict accuracy over a million tokens. Estimate
0.04 h on device for both probes, actual 0.042 h including
the failed wrapper and 108.02 s for the completed comparison.

#### Resident paired weights in fused decode

The grouped prefill path already stores the paired BF16 weight
matrices. Decode can use these same buffers without allocating
another matrix, changing activation width or adding an operation.
The cost is a second weight stream and two additional tile
products per activation pair. At one user the per-rank DRAM
increments for one layer are 27.216 µs for Mamba input,
10.752 µs for Mamba output and 10.752 µs for GQA output.
The folded first input is a table lookup. Using two Mamba
inputs plus nine outputs adds 37,800 BF16 tiles per rank,
77,414,400 bytes and 151.2 µs at 512 GB/s. I estimated
0.22–0.29 ms additional step time at B1. A complete second
stream for all the dense matrices including attention inputs
would instead cost roughly 1 ms in reads alone.

I estimated the contribution of each projection on the last
12 rows of the full 1M teacher. The Mamba controls start
with the recorded 5d6dc37f56d boundary state and convolution
history at 1,032,192. The CPU model propagates both in FP32
on the exact input residual up to row 1,048,563. Each arm
starts with that same history and uses the same FP32 scan.
The projection model uses K8 product alignment, three input
bits on single weights and six with the clipped weight pair.
Results are relative L2 in parts per million against the FP32
branch. A faster CPU dot-product implementation matches the
high-phase arithmetic and estimates the remaining phases.
These numbers isolate local projection error. They do not
predict accumulated routing or end-to-end KL.

| Layer | Original | Paired output | Paired input | Both | Change in state, original | Change in state, both |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 64.12 | 8.00 | folded | 8.00 | 0 | 0 |
| 2 | 140.72 | 91.36 | 102.12 | 11.44 | 152.45 | 9.73 |
| 4 | 145.39 | 92.92 | 119.14 | 21.32 | 160.63 | 12.84 |
| 44 | 166.40 | 132.66 | 99.05 | 13.60 | 486.44 | 18.35 |

On L5 the corresponding comparison used the complete FP32
K and V before those 12 rows, exact input residuals and
FP32 masked attention. Branch error was 371.38 ppm originally,
68.11 ppm with the output pair, 367.01 ppm with only the input
pair and 30.74 ppm with both. The output alone captures most
of the benefit and adds 10.752 µs at the read floor.

The uniform layer selection in fd43eef50f5 avoids any change
in arithmetic when requests move between batches. Mamba input
layers are selected by `CASCADE_DECODE_UP` and Mamba or GQA
outputs by `CASCADE_DECODE_DOWN`. Both are comma-separated
lists of zero-based layer numbers. Paired weights must be
loaded with clipping. The reader still issues 12-tile groups
and the math loop consumes four physical weight tiles at a
time. With interleaved pairs this covers two logical K tiles.
The auxiliary reader keeps its original 12-tile tail and
indexes the final tiles of the selected matrix. All 192 tested
FIFO combinations respected page boundaries and the reader
split. Offline tests passed on 45 Mamba and 10 GQA binaries.
Implementation estimate 0.30 h, actual 0.14 h 09:05–09:13 UTC.
The two 1M suffix models took 136.15 and 27.46 s on two
low-priority threads.

A sensitivity check on all six GQA blocks fixed each block's
input residual and earlier K,V from the 8df9c01ca0f capture.
On each layer the last 12 Q,K,V rows and the masked attention
were recomputed. Both arms use the single original matrix for
the QKV projection. The comparator uses unrounded FP32
projections. All metrics are local relative L2 in ppm.
This replay took 116.43 s on two low-priority threads.

| Layer | Original branch | Paired output branch | Original residual | Paired output residual |
|---:|---:|---:|---:|---:|
|5|376.08|71.46|185.26|35.2|
|12|343.55|54.91|239.48|38.27|
|19|317.94|92.51|144.26|41.97|
|26|360.61|162.22|180.96|81.4|
|33|244.42|164.44|48.6|32.7|
|42|79.69|30.45|95.96|36.67|

I also tested a possible source of accumulated error, the
32-row SSD blocks versus 128-row reference blocks. Using
exact input residuals for all 1,048,576 positions at layers
2 and 4, I recomputed timesteps, cumulative sums and decay
exponentials in FP32. I accumulated log products in float64,
comparing every common suffix ending at the last prompt row.
For layer 2 the maximum absolute retention difference was
0.675 ppm. At layer 4 it was 3.49 ppm except for head 55,
where it reached 99.984 ppm. Multiplying that head's entire
state at row 1,032,192 by 0.9999 changed the next 2,048
rows by just 1.343 ppm in the FP32 branch and 1.053 ppm after
residual addition. I used the carry captured by the suf34max
diagnostic and the exact input activations. This measures
sensitivity to rounded decay factors, excluding FPU alignment,
on-chip exp approximation and accumulation of rank updates.
It does not warrant a new carry representation. Estimate
0.05 h, actual 0.04 h at 09:28–09:30 UTC, including
32.18 s and 22.81 s of CPU runs.

#### Paired dense decode on QB2

At fd43eef50f5, test_decode_pairs used the first eight
teacher-forced short positions of the same layer input and
matched that slot to the B1 replay at every other batch
width. Other slots began at different offsets. At steps
3 and 5 some slots were inactive. All ranks agreed on
the output activations. The B1 outputs and terminal states,
including history and the K and V caches in attention, held
bit for bit at B2, B4, B6, B8 and B16. Pairing only the
output matrix preserved the captured state with each input
matrix choice. The following errors are relative L2 in ppm
against FP32, identical at all six widths. Mask 1 pairs
the input, mask 2 the output and mask 3 both. Layer 0 uses
folded inputs and layer 5 uses paired K and V buffers with
the ordinary QKV projection. Times are µs per step from
a trace repeating the final two positions 12 times, median
of seven replays. Timing omits the other model layers.

| Layer | Mask | Residual ppm | Branch ppm | B1 | B2 | B4 | B6 | B8 | B16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|0|63.2|68.7|43.938|50.012|66.880|79.615|98.276|121.216|
|0|2|7.9|8.5|51.996|60.469|78.011|90.940|109.677|130.454|
|2|0|30.5|142.6|75.177|89.562|104.556|116.600|134.460|154.708|
|2|1|21.4|99.9|104.829|129.595|144.827|157.801|176.666|199.332|
|2|2|22.6|105.8|84.953|94.064|109.430|121.009|140.718|168.784|
|2|3|2.9|13.5|114.953|141.250|156.300|169.297|188.190|207.970|
|4|0|32.0|33.8|74.782|89.629|104.451|116.332|134.612|154.389|
|4|1|32.0|33.8|104.477|129.859|144.804|157.600|176.912|199.619|
|4|2|12.6|13.3|84.710|93.944|109.472|121.228|140.411|168.846|
|4|3|7.5|8.0|114.743|141.407|156.243|169.197|188.067|208.835|
|5|0|15.8|302.5|87.596|102.945|99.823|101.948|103.793|123.040|
|5|2|13.3|254.4|100.626|112.080|110.150|111.711|112.567|128.572|

The final column below estimates the additional time for the
nine-layer selection above by applying the A5 delta to all
six attention layers. It excludes any optional input pair
on attention. The read floor is incremental bandwidth demand.
Observed time can grow by less than the read increment when
reads overlap another stage or fill unused bandwidth. These
local trace deltas do not include any host scheduling effects.

| Users | M0, M2, M4 added µs | A5 added µs | 3 Mamba and 6 attention added µs |
|---:|---:|---:|---:|
|1|87.795|13.030|165.975|
|2|113.923|9.135|168.736|
|4|114.668|10.327|176.630|
|6|116.887|9.763|175.462|
|8|118.585|8.774|171.232|
|16|116.945|5.532|150.134|

Estimated 0.05–0.10 h on the boards. Measured 172.04 s
(0.048 h). The retained settings depend on whole-model
checks, recorded in the main report.
