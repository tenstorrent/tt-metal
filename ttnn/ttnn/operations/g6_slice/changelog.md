# Changelog: g6_slice

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). One `generic_op` program per call: reader (NCRISC/NoC0) → `cb_slice_pages` → writer (BRISC/NoC1), no compute kernel; three host-selected regimes (`page_copy`, `row_runs`, `col_realign`); contiguous output-page ranges over the full grid; begins as runtime args so one compiled program serves every begin.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], memory_config=[dram_interleaved], alignment=[tile_aligned, w_non_aligned, h_non_aligned], rank=[2, 3, 4], begins_source=[host_list], step_mode=[unit_step]; EXCLUSIONS=[]
- **Accuracy achieved**: PCC=1.0, max_abs_err=0, rms_err=0, max ULP=0, got/true ratio ≡ 1 (bit copy) — measured on 5 shapes covering all three regimes via `test_g6_slice_precision_baseline.py`
- **Golden suite at Phase 0**: 881 supported_pass / 449 xfail_expected / 0 supported_fail / 0 xpass_drift / 0 xfail_wrong_mode, 1349 collected (per `verifier_report.json`; run with `EVAL_CAPTURE_L1=0`, see `verification_report.md` Harness findings)
- **Perf at Phase 0** (Blackhole, 110 cores, 1350 MHz, same session): flagged case 703 2669.6 µs (1.078 × the 2475.8 µs roofline; 1.20 × faster than stock `ttnn.slice` in a same-session pair); 587 (single row) 6.9 µs, ~3 × slower than stock
- **Issues encountered** (verifier fixes):
  - Tile-derived quantities were derived twice (plan and descriptor, with a second `tile = 32` literal); now one source in `_plan()`.
  - `cb_slice_pages` allocated a second slot that is never live when each core holds a single block; depth is now `min(CB_DEPTH, num_blocks_max)`.
  - The kernels' run-list build (~710 cycles each) ran outside every profiler zone (BB-21); added `G6_SETUP`.
  - A host `input_tensor` failed deep in planning; now a structural `ValueError`.
  - The default golden runner (`EVAL_CAPTURE_L1=1`) disables the program cache, so the `Qwen703_trace` loose case fails for any implementation and leaves the device in trace capture for the rest of the run — reported as a harness issue, not an op defect.
- **Tests added**: `test_g6_slice_precision_baseline.py`; in `test_g6_slice.py`: `col_realign` with several blocks per core, single-block CB depth, host-tensor refusal (acceptance tests `test_g6_slice.py`, `test_g6_slice_debug.py`, `test_g6_slice_perf_knobs.py` from the implementer)

## Refinement 1 — ROW_MAJOR layout (`stick_copy`)
- Date: 2026-11-28
- What was done: `ttnn.ROW_MAJOR_LAYOUT` added to `SUPPORTED["layout"]` through the `stick_copy` regime, native in the existing reader and writer (no tilize/untilize, no second program). Reused: the same `out_page` axis (pages = sticks), the `OutPageWalk` (wt = 1, ht = sticks per image), the full-grid `split_work_to_cores(row_wise=True)` contiguous split, `cb_slice_pages`, the one-handshake-per-block reader/writer and the `block_pages` / `cb_depth` knobs. Added: CT flag `STICKS` (compiled out of every TILE program; TILE CT/RT layout only grew by trailing args), per stick one read of exactly the selected `M[-1]·es` bytes at byte `b[-1]·es` of its input stick, landing in a 64-B-multiple slot at the source offset mod the NoC read alignment (`stick_read_land`), a RISC slide-down (`shift_bytes_down`) only when the byte begin is not 16-B aligned, one write per output stick. Everything is in bytes with `es = x.element_size()`, so Refinement 4's int32/uint32 are a declaration. New knob `STICK_BLOCK_BYTES_CAP` (sticks per block = cap // slot, single source); default 16 KB, measured best or tied in one session over 4 KB…64 KB and the L1 bound. TileGeometry / col-realign static_asserts no longer fire for non-tile page sizes in compiled-out branches.
- Perf (BH, 110 cores, same session, device kernel ns): c714 (1×4096×2560 out, 5120-B sticks) 101.4 µs vs stock `ttnn.slice` 105.6 µs; 64-B sticks (64×4096 sticks) 558 µs vs stock 642 µs (request-rate bound); c713 (48 sticks) 3.3 µs ≈ stock 3.2 µs.
- Accuracy achieved: bit-exact on every shape (helpers.TOLERANCES bf16 = exact).
- Golden test progress: all 190 bf16 ROW_MAJOR dram_interleaved cells pass (+ 703/587/795 TILE representatives: 193 passed, 1 xfailed = the RM `l1_interleaved` cell, Refinement 2); loose cases 13 passed / 7 xfailed; unit suite 54 + 12 pass.
- Issues encountered: a `--precompile` golden run over `-k "... or Qwen587"` hung in the precompile *collect* pass on loose case `Qwen587_nan_inf` (every worker core in reset, no kernel running); the same loose cases run green without precompile — a harness collect-pass interaction, not the op.
- Tests added: `test_g6_slice_layout_matrix.py` (TILE and RM × 8 matrix shapes, 10 stick-path cases incl. realigned byte begins, short/long sticks, rank 2/4, multi-block cores, full-grid spread); `test_g6_slice_stick_perf.py` (profile probe: block-cap arms + stock).

## Refinement 1b — ROW_MAJOR layout (`stick_copy`) (debug: fix gate violations)
- Date: 2026-11-28
- What was done: Diagnosed the gate failure ("golden responsible cells 0/1071"). It was not caused by the op. The Refinement 1 golden run aborted in the runner's precompile collect pass: `test_op_loose[Qwen703_trace]` began a trace capture under NO_DISPATCH, the pytest process segfaulted, and the board was left unreadable (`Read 0xffffffff over PCIe ID 1: the board should be reset`). Every one of the 1349 tests ERRORed (PASSED=0). The harness fix is commit 07a02a69698 (`tests/plugins/up_front_collect.py` refuses trace/graph capture inside the collect window). No op, kernel or SUPPORTED change was needed.
- Accuracy achieved: bit-exact (unchanged from Refinement 1).
- Golden test progress (re-run with `--precompile`, `EVAL_CAPTURE_L1=0`): `Qwen703_trace` / `Qwen703_repeat` / `Qwen587_nan_inf` + ROW_MAJOR dram_interleaved Qwen71x cells: 10/10 passed. All loose cases + `test_regression.py`: 32 passed, 7 xfailed (device_tensor / L1 placements = Refinement 2), 0 failed, no hang.
- Issues encountered: None beyond the harness collect-pass trace hang above.
- Tests added: None.
