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
