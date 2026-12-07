# Changelog: g6_squeeze

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime R-copy-bank: one device program, bank-major coalesced DRAM→L1→DRAM page copy (reader NCRISC/NoC0, writer BRISC/NoC1, no compute kernel) over the full grid; implementer perf pass transposed the bank-major q-ranges over cores (c1 93.6 → 68.7 µs).
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE, ROW_MAJOR] (= TARGET); EXCLUSIONS=[]
- **Accuracy achieved**: bit-exact — PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0 (measured on 4 shapes via test_g6_squeeze_precision_baseline.py); special values (NaN payloads, ±inf, −0.0, denormals) preserved.
- **Golden suite at Phase 0**: 21 / 21 SUPPORTED cells passing (`verifier_report.json`: supported_pass 21, all loud categories 0); 5 regression refusal tests fail only under the eval L1-capture harness (pass under run_safe_pytest).
- **Issues encountered**: verifier fixed a BB-07 violation (descriptor rebuilt every call: 217 µs of 368 µs host time) with a per-signature descriptor cache → 128 µs/call; L1 ledger audited and updated; harness artifacts (L1 capture on refusals, precompile + monkeypatch leak) documented.
- **Tests added**: test_g6_squeeze.py, test_g6_squeeze_perf.py (implementer), test_g6_squeeze_precision_baseline.py, test_g6_squeeze_program_cache.py (verifier)

## Refinement 1 — Speed up the perf-flagged TILE profile (c1)
- Date: 2026-12-05
- What was done: New schedule knob `BANK_RUN_BYTES` (host constant, CT arg `run_pages = max(1, BANK_RUN_BYTES // A)` to both kernels, in the descriptor cache key together with every other program-shaping knob). The page order q is now superblocks of `run_pages·NB` page ids, each walked bank-major (`0` = one superblock = the Phase-0 pure bank-major order). A block became a q-window of ≤ `block_pages` pages moved as one NoC transfer per bank-local run, with one read barrier / write flush per block (`for_each_block` + `for_each_run` in `g6_squeeze_schedule.hpp`). Default 2048 B: every core sweeps all 8 DRAM banks in 2 KiB coalesced runs instead of streaming 1–2 banks. `MIN_BLOCKS_PER_CORE` 1 → 2 (Overlap lamp: both `cb_stage` slots live). Reused: the existing reader/writer/CB/descriptor and the bank-major mapping math; Added: the superblock wrapper and the run iterator.
- Perf (device kernel ns, BH p150, 110 cores, same-session A/B): c1 68.2 → ~59–62 µs; c22 290 → 238 µs; c5 76 → 66; c20 278 → 233; c28 3.42 → 2.41 ms; c29 1.68 → 1.22 ms; c27 1.66 → 1.22 ms; c14 780 → 613; c12 368 → 311; c10 94 → 81; c7 23.4 → 21.1; c18 1.44 → 1.33; c6 2.94 → 2.87; c17 ≈8.8 (unchanged). c1 ablation: read-only 33 µs, write-only 42 µs → write half binds, ≈420 GB/s combined DRAM traffic. Nulls: block × depth sweep on the old order, posted writes (reverted).
- Accuracy achieved: bit-exact (torch.equal on int16 view) on every swept shape and config; PCC=1.0, relative RMS=0.
- Golden test progress: 21/21 passing (test_golden.py).
- Issues encountered: the Tracy `--profile` wrapper intermittently exits 70 (or drops CSV rows) on multi-op runs; plain re-runs pass — measurement artifact only.
- Tests added: test_g6_squeeze_perf_sweep.py (env-driven knob sweep, skipped unless `G6_SWEEP` is set; asserts bit-exactness per config).

## Refinement 2 — Speed up the perf-flagged ROW_MAJOR profile (c6)
- Date: 2026-12-05
- What was done: Added the planner's Grid-synchronization lamp as a host knob `MIN_BYTES_PER_CORE` in `g6_squeeze_program_descriptor.py` (`_work_grid`: split over the first `ceil(P·A / MIN_BYTES_PER_CORE)` cores row-wise, else the whole grid), included in the descriptor cache key. It is parked at `0`, which keeps the whole grid and produces exactly the same program as before, because every cap measured slower. Reused: `split_work_to_cores` (it now takes a CoreRangeSet), core order, kernels and CB, all unchanged. Added: one knob and one helper.
- Perf (device kernel ns, BH p150): c6 ≈2.85 µs at default (Phase 0 was 3.4 µs; that gain came from Refinement 1). Core-count sweep on c6: 110 cores 2.80 µs, 66 cores 3.74, 33 cores 3.40, 17 cores 3.65, 9 cores 3.93. Sweep on c18: 80 cores 1.31 µs, 40 cores 1.34–1.67, 20 cores 1.50–1.74, 10 cores 1.78, 5 cores 2.05. `MIN_BLOCKS_PER_CORE` × `BANK_RUN_BYTES` on c6: flat, with 512 B / 1 KiB runs worse. Swapping the reader and writer NoCs: c6 4.1 µs, c1 82 µs (removed). Ablation on c6: no-NoC floor 0.34 µs, reads only 1.85 µs, writes only 2.2 µs, full 2.85 µs, so the bottleneck is the DRAM rate (≈424 GB/s combined, with the write half binding), not launch.
- Accuracy achieved: bit-exact (torch.equal on the int16 view) on c6, c18 and c1 for every swept config; PCC=1.0, relative RMS=0.
- Golden test progress: 21/21 (the default program is identical to Refinement 1's; the unit suite was re-run and passes).
- Issues encountered: None.
- Tests added: none (the existing `test_g6_squeeze_perf_sweep.py` drives the new knob through `G6_SWEEP=MIN_BYTES_PER_CORE=...`).

## Refinement 3 — Speed up the large members of the flagged ROW_MAJOR class (c28)
- Date: 2026-12-05
- What was done: Changed no code; the verifier note asks for this when Refinement 1 has already brought c28 within 1.35× of its bound. Measured c28 on the current tree: 2.41 ms. That is down from 3 517 µs and is 1.15× of the 2.10 ms nominal bound, the gain coming from Refinement 1's 2 KiB all-bank runs plus 2 blocks per core. Ran the refinement's suggested block × depth co-tune on the Refinement-1 page order through `test_g6_squeeze_perf_sweep.py`. Settings (STAGE_DEPTH, STAGE_BUDGET_BYTES): (2, 1 MiB), (3, 1 MiB), (4, 1 MiB), (8, 1 MiB), (4, 256 KiB), (2, 256 KiB), (2, 1.25 MiB), and (2, 1 MiB) with MIN_BLOCKS_PER_CORE=1. Results were 2.388–2.425 ms, all within noise (measured null), so the defaults stay. Bottleneck: the DRAM rate (≈447 GB/s combined), with the write half binding, as the c1 and c6 ablations found. Next lever would be the write path (trid double-issue on writes, write order across banks).
- Accuracy achieved: bit-exact (torch.equal on the int16 view) for every swept config on c28; PCC=1.0, relative RMS=0.
- Golden test progress: 21/21 (the program is unchanged since Refinement 2).
- Issues encountered: None.
- Tests added: none (the sweep uses the existing test_g6_squeeze_perf_sweep.py).

## Perf 1
- Date: 2026-12-05. Board: Blackhole p150b, 1350 MHz, 110 worker cores (11x10 grid override). Goal (lead): beat stock `ttnn.squeeze` on every contract case, comparing device kernel time per call, then programs per call, then host time per call.
- Focus: LOOSE_CASES[0] = c1, (1,1,2048,3072) bfloat16 TILE DRAM interleaved, dim 0 (6144 tiles), exactly as flagged; all its knobs are in SUPPORTED.

### Measured breakdown (before, commit 398e84c3fe4, my own runs; they agree with the operator's)
- c1: 1 program, **58.5 µs** device (median of launches 2..12, 110 cores), bench host 143–209 µs per call. c6: 1 program, 3.0 µs device, host 133–140 µs. Stock: **0 programs** (a view), bench host 9.2–9.8 µs.
- The ranked bottleneck is the program itself: a DRAM copy (write half bound, ≈420 GB/s, Refinements 1–3) plus program dispatch, which stock does not pay at all. The spec allows a no-program call under the storage condition, and validate() already refuses everything outside it. The no-program bound moves 0 bytes, so no kernel stage has headroom worth ranking. **On the view path the host time is the whole breakdown.** Tight-loop host costs (`perf_experiments/host_view_path/micro_probe.py`, `view_floor_probe.py`):
  stock whole call 4.4 µs; `experimental_tensor_view` alone 3.06 µs (`Tensor.reshape`, for reference only, 3.2 µs, so any tensor-returning pybind call costs ~3 µs); the old validate() 4.7 µs, of which `tuple(x.shape)` was 2.1 µs (iterating a ttnn.Shape); each other accessor 0.08–0.27 µs (`Shape.to_rank` 0.18, `padded_shape.to_rank` 0.27).
- No kernel remains, so there is no `DeviceZoneScopedN` zone to keep. The zones were deleted along with the copy kernels.

### Portfolio
- A. Operator candidate 1: the no-program view (validate, then `ttnn._ttnn.tensor.experimental_tensor_view`).
- B. Operator candidate 2: a host path below stock's. Never iterate a ttnn.Shape; build the output shapes with `Shape.to_rank` (dropping a leading 1); padded shape = the input's padded shape without dim d (TILE) or the logical one (ROW_MAJOR); compare the memory config once against `DRAM_MEMORY_CONFIG` (field check only on a mismatch); inline the registry gate (same `SUPPORTED`/`EXCLUSIONS` semantics); bind globals as locals.
- C. A fused C++ validate+view binding: one pybind crossing, with the checks in C++.
- No `perf-part-optimizer` was spawned: no kernel stage is left, and every idea was a handful of host probes, so they were measured inline.

### Verdicts
- **A: WIN, graduated (commit "Perf 1: no-program view path").** All 7 bench cases: programs per call 1 → 0, device 1.3–2414 µs → 0 (a device tie with stock), BENCH_OK bit-exact. Tight-loop host 11.1–11.7 µs per call with the old validate.
- **B: partial WIN, graduated (commit "Perf 1: host path").** validate() 4.7 → 1.2–1.37 µs. Whole call, tight loop over 5 cases: op 5.2–5.5 µs vs stock 4.4–4.5 µs. In the bench's own loop (3 warm-ups, 11 calls, one sync; `benchloop_probe.py`): bare op 6.8–7.3 µs vs stock 6.0–6.2 µs. **It does not beat stock on host.** The floor is the ~3.06 µs binding plus ~1.2 µs of accessors for the refusals that must stay. With no refusals at all the call would be ~3.4 µs.
- **C: BLOCKED.** The binding's source is not in this tree (it lives only in the operator-built `_ttnn.so`; `_ttnn.so.pre_binding` is the original), so a fused binding needs a C++ change and a `_ttnn.so` rebuild. This is the only lever left that can put the op's host time below stock's.

### Graduated: domain and carve-outs
- One path for every supported cell (both layouts, ranks 3–5, every dim the storage condition allows). No carve-out, no dual path, no fallback program. **Deleted:** `g6_squeeze_program_descriptor.py`, `kernels/g6_squeeze_reader.cpp`, `kernels/g6_squeeze_writer.cpp`, `kernels/g6_squeeze_schedule.hpp`, and the two unit tests that exercised them (`test_g6_squeeze_perf_sweep.py`, `test_g6_squeeze_program_cache.py`). The latter is replaced by `test_g6_squeeze_no_program.py`: the output holds the input's buffer address, the input stays valid, values are bit-exact.
- Every validate() refusal stays, as the operator required. The page-budget refusal (aligned page > 512 KiB) now guards no L1 use, so it is vestigial and can be dropped in a later round.
- `PLAN = "view"` (BB-08). L1 use: 0 B on every core (BB-05). BB-16 (trace replay): the call allocates nothing and builds nothing.
- Aliasing is the same as stock: the output shares the input's buffer, and `ttnn.deallocate(output)` frees the input too (`double_dealloc_probe.py`, same for stock).

### Whole op, 7 bench cases (`perf_experiments/host_view_path/logs/summary.txt`; host µs per call from the bench's 11-call loop)
| case | before: programs / device µs / host µs (operator) | after: programs / device µs | after host plain / --profile --no-py-zones | stock host plain / profile |
|---|---|---|---|---|
| c1 (1,1,2048,3072) TILE | 1 / 58.5 (mine) / 242 | 0 / 0 | 17.0 / 14.4 | 9.2–9.8 / 8.4 |
| c6 (1,1,66,128,32) RM | 1 / 3.0 (mine) / 239 | 0 / 0 | 15.5 / 14.3 | 9.3 / 8.0 |
| c17 (1,1,131072) RM d1 | 1 / 8.74 / 166 | 0 / 0 | 16.5 / 15.2 | 10.0 / 8.0 |
| c18 (1,1,32,2560) TILE | 1 / 1.33 / 254 | 0 / 0 | 15.7 / 14.4 | 9.1 / 8.1 |
| c19 (1,32,2560) TILE | 1 / 1.33 / 230 | 0 / 0 | 15.6 / 14.7 | 9.0 / 7.8 |
| c22 (1,1,8448,3072) TILE | 1 / 239.2 / 265 | 0 / 0 | 16.4 / 15.9 | 9.6 / 9.1 |
| c28 (1,1,1026,2048,128) RM | 1 / 2405.8 / 2438 | 0 / 0 | 15.7 / 15.6 | 9.0 / 9.0 |
- The bench's `g6` callable is the golden suite's tagging wrapper (`eval/golden_tests/g6_squeeze/axes.py::observed`: classify_call, observe, metrics op_window), and stock runs bare. The wrapper alone costs ~5.7 µs per call (`benchloop_probe.py`: observed(op) 12.3–13.1 µs vs bare op 6.8–7.3 µs vs stock 6.0–6.2 µs). Most of the ~6–7 µs gap in this table is therefore the harness. The op's own gap to stock is ~0.8 µs (~15%), above noise.
- Result per the lead's order: device per call is a tie (0 = 0); programs per call are a tie (0 = 0); **host per call is still above stock on all 30 cases**, by ~0.8 µs bare (5.2–5.5 vs 4.4–4.5 µs) and by ~6–7 µs as the bench measures it. Before this pass the op lost on all three keys.

### Guard set / golden
- Golden `eval/golden_tests/g6_squeeze/`: **35/35 pass** (21 golden cells plus the regression file; the 3 special-value cells now pass instead of skipping) in a plain run (`--no-precompile`). That is the graded flow of `eval_test_runner.sh`, which warms up in a separate process and grades in a fresh one. Unit tests 28/28.
- **Harness finding:** `run_safe_pytest.sh`'s *inline* precompile mode (`UP_FRONT_INLINE=1`, the default for a directory or file) fails 4–25 cells nondeterministically with garbage values (-1.247e22). **Stock `ttnn.squeeze` fails identically** (op temporarily switched to call it: 5 failed, twice). Every test passes alone and with precompile off. Cause: the collect pass and the real pass share one session, which breaks any op whose output aliases its input; it is not a defect of the op. Run this op's suite with `--no-precompile` (it compiles no kernels, so precompile gains nothing), or fix the plugin.

### Operator candidates
- operator candidate 1: graduated - one path everywhere, the copy program deleted - c1 1 program / 58.5 µs device / 143–242 µs host → 0 programs / 0 µs device / 17.0 µs bench host (5.2–5.7 µs tight loop); same on all 7 bench cases (table above).
- operator candidate 2: graduated (partial) - validate 4.7 → 1.3 µs, whole call in a tight loop 11.1–11.7 → 5.2–5.5 µs, but still above stock's 4.4–4.5 µs: the binding floor (3.06 µs) plus the kept refusals (~1.2 µs) exceed stock's whole call. Beating stock needs candidate C (a fused C++ binding, which needs a `_ttnn.so` rebuild) or dropping refusals.

### Helper bypasses — none
(No kernel remains. The op uses no kernel_lib helper and no raw LLK.)

## Refinement 4 — g6_squeeze answers every ttnn.squeeze call itself
- Date: 2026-12-07
- What was done:
  - Characterized stock `ttnn.squeeze` black-box (public API only): signature `squeeze(input_tensor, dim: int | Sequence[int] | None = None)`, no output/memory_config kwargs (they are TypeErrors, as is a float dim); `dim=None` squeezes every size-1 dim; listed dims of size != 1 are ignored; out-of-range or repeated dims -> RuntimeError (rank 0 takes dims as rank 1); view when the page layout is unchanged (RM: last dim kept; TILE: last two dims kept; zero volume), else one program; page-rebuilding path rejects uint8 (RuntimeError); host input -> host output; sharded page-rebuilding output is re-distributed evenly over the input grid.
  - Op file: new signature `g6_squeeze(input_tensor, dim=None)`; stock's dim parsing/refusals; SUPPORTED dtype widened to bfloat16, float32, bfloat8_b, bfloat4_b, int32, uint32, uint16, uint8; DRAM/L1 interleaved and sharded, ranks 0-8+, zero volume, host tensors. All Phase 0 refusals that stock does not have are gone (dim of size != 1, rank != 3..5, L1, non-DRAM, host, page-budget).
  - Plans: "view" (unchanged Perf 1 path, generalized: hot path for the production calls kept, Shape never iterated there), "gather" (new: one generic_op program, `kernels/g6_squeeze_gather_reader.cpp` + `kernels/g6_squeeze_unit_writer.cpp`, plus `kernels/g6_squeeze_bfp_pack.cpp` for bfp column gathers), "host" (to_torch/from_torch for a host input only, as stock returns a host tensor).
  - Gather modes: RM element gather (input last dim 1), TILE row move (H = 1 squeezed: one face-row read per source tile face), TILE column gather (W = 1 squeezed: one read per contiguous face run; bfp elements decoded to bfloat16 and re-packed by the packer via `compute_kernel_lib::copy`, bit-equal to stock). Work split over the full grid (`split_work_to_cores`), output units double-buffered.
  - Sharded page-rebuilding outputs use stock's rule (inferred from 20 probes): HEIGHT -> ceil(H/cores) x W, WIDTH -> H x ceil(W/cores), BLOCK -> per grid axis with the grid shrunk to the shards used; tile-rounded; a full-height shard is labelled WIDTH_SHARDED.
- Accuracy achieved: bit-exact vs stock on every compared cell (torch.equal on the bit view; bfp column gather equal to stock's packer re-quantization). PCC=1.0, relative RMS=0.
- Golden test progress: test_golden all view cells pass (slice of 8 run; path unchanged). test_regression: 11/14 with precompile off; the 3 failures are `test_refusals[dim_of_size_32]`, `[rank_2]`, `[l1_interleaved]` — they assert refusals that stock does not make and this refinement removes by definition (stock answers all three). The golden suite is read-only: **a human needs to drop those three refusal cells** (keep dim 4 / 5 / -5, which still raise RuntimeError). Note: under inline precompile the regression file shows garbage-value failures for the aliasing view outputs; that is the harness issue recorded in Perf 1 (stock fails identically) — run with `--no-precompile`.
- ttnn's own unit tests with the op switched in (`tests/ttnn/unit_tests/base_functionality/test_squeeze.py -p g6_squeeze_shim_plugin`): 80/80 pass, 0 refusals.
- A/B device kernel time vs stock, median of 11 launches per side, same session (`test_g6_squeeze_ab_stock.py` + `ab_stock_parse.py`), ns stock -> op: tile_rows 2048x1x1024 455 934 -> 379 587 (0.83); tile_rows 32x1x64 18 684 -> 6 900; tile_rows 256x1x4096 fp32 396 514 -> 215 675; tile_col 1x4096x1 6 118 -> 2 933; tile_col 1x64x1 2 972 -> 1 436; tile_col 2x64x1 5 101 -> 2 071; tile_col 64x2048x1 115 608 -> 54 080; tile_col (1,2,1,3,1,1) none 1 996 -> 1 479 (0.74); bf8b 2x64x1 11 609 (4 stock ops) -> 3 636; bf8b 8x4096x1 59 272 -> 28 691; rm 1x32768x1 15 156 520 -> 58 081; rm 64x1 30 900 -> 1 684; rm (1,1,1,1,4096,1) none 1 895 710 -> 8 000; rm 512x64x1 fp32 91 797 -> 56 794. No case ties or loses. Closest: tile_rows 2048x1x1024 (0.83) — bound by DRAM row activations (one 32-64 B row per mostly-padding source tile, H_in = 1), which stock pays too. View calls: 0 programs on both sides.
- Issues encountered:
  - First TILE column gather (one 2 B read per element) lost to stock (1x4096x1 10.7 vs 6.1 us, 64x2048x1 377 vs 116 us); reworked to one read per contiguous face run -> wins everywhere.
  - Stock's host result of a page-rebuilding TILE squeeze is malformed (its `to_torch` raises: host data not re-tiled); the op's host result is correct, so the test checks host values against torch.
  - Remaining gap (not a documented form): TILE tensors with a non-32x32 tile (e.g. `tile=ttnn.Tile((16,32))`) on a page-rebuilding call raise RuntimeError in the op; stock raises on (4,1,64) d1 but answers (1,64,1) d2 (with a 32x32-tile output). View calls with custom tiles are answered. Next lever: parameterize the gather kernels on tile/face dims.
- Tests added: `test_g6_squeeze_ttnn_calls.py` (275 op-vs-stock cells: ttnn test_squeeze.py forms, ttnn_unit_test_refusals.md forms, program/edge forms, every dtype, L1, host, 33 sharded forms, keyword forms); `test_g6_squeeze_ab_stock.py` + `ab_stock_parse.py` (A/B device time); `g6_squeeze_shim_plugin.py` (ttnn.squeeze -> op shim with refusal count). `test_g6_squeeze.py::test_g6_squeeze_refusals` updated to stock's refusal set.
