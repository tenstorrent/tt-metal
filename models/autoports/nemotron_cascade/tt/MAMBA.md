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
