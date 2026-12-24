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

**Breakdown** (640x5632, one fresh run per ablation, temporary `RMS_ABLATE` switches since removed): full 42,270; no compute 38,242; no x reads 33,412; no output writes 27,521; no exchange payload 39,830; reads+writes stubbed 10,531; sync-only floor (reads, writes, exchange, compute stubbed) 6,784; reads alone 22,853; writes alone 29,511.

| Part | Alone − floor (ns) | Part SOL (ns) | Gap | Headroom (ns) |
|------|-------------------|---------------|-----|---------------|
| x reads (NoC0) | 16,069 | 14,100 (7.2 MB / 512 GB/s) | 1.14 | ~2,000 |
| output writes (NoC1) | 22,727 | 14,100 | 1.61 | ~8,600 |
| exchange payload | ~2,400 (removal delta) | ~0 | — | ~2,400 |
| overlap loss | full − writes alone ≈ 12,900 (reads and writes serialized by the combine) | | | |

Ranked: overlap loss, then writes headroom, then exchange. Writes-alone per-core `WR-out`: min 1.9 / p50 13.4 / max 22.7 us, rising toward high logical x/y (NoC1 write paths to DRAM congest).

**Portfolio** (3 ideas, one perf-part-optimizer each, `perf_experiments/<slug>/`):

| Idea | Verdict | Focus ns (baseline → best) | Guards | Domain |
|------|---------|----------------------------|--------|--------|
| exchange_on_reader_noc0: send partials from the reader on NoC0 after its reads | NULL | 41,989 → 41,458 (−1.3%, noise) | flat | everywhere; exchange zone max 9.7 → 4.0 us but not on the critical path |
| split_output_writes: writer stores `wr_tiles` of each row on NoC1, the idle reader the rest on NoC0, per-core share by grid position | **WIN** | 41,887 → 35,834 (−14%) | 1280x5632 −4.4%, 640x1408 −9.3%, 32x5632 flat | everywhere (share 0..1 all correct) |
| multi_round_overlap: R3, one combine round per tile-row so writes of k overlap reads of k+1 | NULL / REGRESSION | 41,916 → 41,777 (flat); writer-side exchange 52,807 | 640x1408 +9%, 1280x5632 +3% | mid-read core-to-core exchange takes 3–12 us under DRAM saturation and eats the overlap |

**Graduated**: split output stream, as the op's single path for every shape (no predicate; `wr_tiles == block_cols` degenerates to the old writer-only store). Reader stores the tail `block_cols − wr_tiles` tiles of each output row on NoC0 after the combine, in lockstep with the writer through two local semaphores (`SEM_OUT_READY`, `SEM_OUT_DONE`); cb_out keeps one consumer (writer pops after the reader's half is flushed). Writer share `frac = clamp(1.045 − 0.0446·x − 0.0116·y)` (`WRITE_SPLIT_COEFFS`, a least-squares fit of the per-core table measured on Blackhole 12x10). Integration change vs the experiment: the reader computes the row address from cb_out's ring slot instead of a mailbox semaphore. New zones `RD-out`, `WR-out-peer-wait`.

**Whole op**: 640x5632 42,432 → **36,104** ns (37,134 / 36,104 / 35,441; 36,035 after cleanup), −14.9%. Guard: 1280x5632 74,973 → 73,132; 32x5632 12,374 → 12,086; 640x1408 13,157 → 12,038. No regression. Golden 9/9, unit-test dir 14/14.

### Helper bypasses — none

## Perf 2

**Round reference** (before any experiment): 640x5632, instrumented op after Perf 1: **36,035 ns** (median of 37,134 / 36,104 / 35,441 / 36,035 / 35,981).

**Breakdown** (one fresh run per ablation, temporary `RMS_ABLATE` switches): full 35,981; no compute 35,906; no x reads 27,719; no output writes 26,904; no exchange payload 38,790; reads alone 22,399; writes alone 24,458; sync-only floor 6,926.

| Part | Alone − floor (ns) | Part SOL (ns) | Gap | Headroom (ns) |
|------|-------------------|---------------|-----|---------------|
| x reads | 15,473 | 14,100 | 1.10 | ~1,400 |
| output writes (split NoC0/NoC1) | 17,532 | 14,100 | 1.24 | ~3,400 |
| compute | removal −75 | — | — | off the critical path |
| exchange payload | removal +2,800 | — | — | not on the critical path |
| overlap loss | full − writes alone = 11,523 | | | |

Per-stage (full run): RD-x p50 12.9 / max 24.9 us (read tail; early cores' NoC0 output writes compete with late cores' reads); WR-exchange max 11.2 us; per-core tail after the reads ≈ 10 us (exchange + rstd 1.3 + normalize 2.2 + row writes). Ranked: read tail / overlap loss, then the per-core tail, then writes.

**Portfolio** (2 ideas, one perf-part-optimizer each):

| Idea | Verdict | Focus ns (baseline → variant, same session) | Guards | Domain / mechanism |
|------|---------|---------------------------------------------|--------|--------------------|
| split_input_reads: writer reads a per-core share of x on NoC1 into cb_x slots, reader keeps the CB credit | REGRESSION | 35,896 → 40,316 (fitted map, +12%); 50/50 41,460; 25% 36,614 (flat) | 50/50: +8.6% / +13% / +16.6%; 25%: −4.7% / +4.3% / +7.6% | reads-alone −13% (19,541, within 9% of the read SOL), but every core then finishes reading together and all 120 output streams start at once; the read-tail imbalance was what overlapped early writes with late reads |
| tail_compression: sub-row output chunks (10 tiles) + trid-chunked x reads so square runs under the reads | NULL (+1.3..+2.6%) | 35,393 → 36,313 (chunked writes); 35,850 (+trid reads) | variant only (baseline guard sweep lost to a lock timeout) | per-core tail after the reads 9.4 → 7.5 us, but the slowest reads end ~1.5 us later: the same DRAM work moves around at ~410 GB/s |

**Graduated**: nothing; op unchanged this round. Final measurement of the op: 36,227 / 35,798 / 35,367 ns (median 35,798) on 640x5632.

**Stop reason**: both remaining levers on the critical path are null at the DRAM: the op moves 14.4 MB in ~35.8 us (≈ 400 GB/s, 1.27x the 28.2 us DRAM SOL); reads alone run within 1.10x of their part SOL and writes within 1.24x, and every idea that reshapes when reads and writes happen (multi-round, split reads, chunked tail) has measured flat or worse. Next candidates not tried: a DRAM-idle start (the shared gamma fetch and first-batch latency, ~3.5 us before x data reaches compute) and fitting the write split jointly with the read imbalance.

### Helper bypasses — none
