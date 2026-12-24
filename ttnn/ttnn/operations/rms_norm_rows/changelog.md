# Changelog: rms_norm_rows

## Phase 0 — Core implementation

- **SUPPORTED**: dtype bf16, layout TILE, memory_layout INTERLEAVED (DRAM), alignment tile_aligned, rank 4, gamma_mode gamma, gamma bf16 TILE, fp32_dest_acc_en True (any math_fidelity). EXCLUSIONS empty.
- **Scheme**: regime R1 — 2-D grid split (tile-row groups x hidden blocks), block resident in L1, per-row DEST-accumulated sum of squares (fp32) exchanged by unicast to all row-group peers + counter semaphore, TileSum combine + 1/W + eps + rsqrt, x*gamma computed in the exchange's shadow (fp32), out = xg * rstd rounded once to bf16. Gamma fetched as row 0 of faces 0/1 only (2 x 32 B per tile).
- **Accuracy**: PCC 0.9999985, rel RMS 1.9e-3 on 32x64 / 96x2048 / 640x5632 (precision baseline test); ratio median 0.99917 (tf32 truncation of xg / rstd in the final FPU multiply).
- **Golden**: 9 / 9 supported_pass (verify_supported: supported_fail 0, xpass_drift 0, xfail_wrong_mode 0).
- **Perf (perf-flagged 640x5632, Blackhole 12x10 grid, 1350 MHz)**: 43,183 ns device kernel time on 120 cores (ttnn.rms_norm 90,700 ns; DRAM SOL ≈ 28,400 ns). Per-stage breakdown: x read p50 16.2 / max 30.0 us, gamma row-0 fetch p50 6.1 / max 10.2 us (serial after x), exchange p50 0.9 us, rstd 1.3 us, normalize ~3 us, writes until 43 us.
- **Issues**: the golden runner `eval/eval_test_runner.sh` refuses this worktree because `ttnn/_ttnn.so` resolves into the shared tt-metal-opgen build; the suite was run with a copy of the runner minus that one check (`generated/solo_tools/eval_test_runner_sharedbuild.sh`).
- **Tests added**: `test_rms_norm_rows.py` (acceptance, frozen), `test_rms_norm_rows_precision_baseline.py`, `test_rms_norm_rows_perf.py` (profiling runner).

## Refinement 1 — Take the gamma fetch off the reader's critical path (perf) [x]

- Added the `GAMMA_FETCH_RISC` knob (`writer` / `reader_first` / `reader_after`), shared `load_gamma_row0` block operation (`kernels/rms_norm_rows_gamma_fetch.hpp`); cb_gamma keeps one producer per setting.
- Measured on 640x5632 (device kernel ns, one run each): reader_after 43,310 (= Phase 0), reader_first 45,330, writer 44,741 / 45,783. Parked at reader_after: measured null.
- Finding: moving gamma to the writer speeds up the x reads (RD-x max 30.0 → 18.5 us) but the write phase stretches to ~20 us, because all cores now finish reading together and write at once, and the writer's exchange waits behind the slow 32 B gamma reads (p50 15.6 us on NoC1). The tiny gamma reads are expensive wherever they go (20 cores per hidden block hit the same pages).
- Golden: acceptance dir green; no SUPPORTED change.

## Refinement 2 — Balance and widen the DRAM read and write streams (perf) [x]

- Correction to Refinement 1's record: that commit left `GAMMA_FETCH_RISC = "writer"` in the descriptor, not `reader_after`; this commit sets it deliberately (below).
- New knobs: `READER_NOC` / `WRITER_NOC` (kernel NoC selection), `GAMMA_FETCH_RISC = "writer_shared"` (+ `SEM_GAMMA`): each core fetches gamma tiles c ≡ row_group (mod num_row_groups) of its hidden block and writes them into the same cb_gamma slot of its column peers; gamma DRAM requests 7,040 → 352 on 640x5632.
- Measured (device kernel ns): stagger off 45,208 vs on 44,909 (null); NoC swap 73,561 (worse); writer_shared 41,873 / 42,436 / 42,432 vs reader_after 43,310 / 43,874 / 43,345 on the flagged shape (−2.5%, noise band); 1280x5632 74,953 vs 83,527 (−10%); 32x5632 12,384 vs 12,387; 640x1408 13,293 vs 13,616.
- Kept writer_shared (no regression anywhere, a 10% win where gamma is re-read 40x). Bottleneck: read and write phases each DRAM-bound at ~350–400 GB/s and serialized by the combine.
- Golden 9/9 supported_pass (generated/solo_golden/rms_norm_rows/final); unit-test dir 14/14.

## Perf 1

**Round reference** (before any experiment): 640x5632 bf16 HiFi4 fp32-acc, instrumented op (writer_shared), `test_rms_norm_rows_perf.py::test_rms_norm_rows_perf` under `--profile --no-py-zones`: **42,432 ns** (median of 41,873 / 42,436 / 42,432 / 42,270 / 42,749). Guard: 1280x5632 74,973; 32x5632 12,374; 640x1408 13,157.
