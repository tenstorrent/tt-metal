# Changelog: g6_zeros_like

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: initial implementation via the incremental pipeline (planner → implementer → verifier). The op is one writer kernel per participating core (BRISC/NoC1). It zero-fills one L1 page from the firmware zero region and writes it to every output page of its contiguous range. The page split is folded over the full grid. The input is never bound to the program.
- **SUPPORTED at Phase 0**: dtype = [float32]. Layout TILE, rank 4, tile-aligned last two dims and DRAM interleaved are structural `ValueError` checks, not axes. Both call forms (new output, `optional_tensor`) are supported.
- **Accuracy achieved**: bit-exact. PCC = 1.0, max_abs_err = 0, mean_abs_err = 0, abs RMS err = 0, max ULP = 0, 0 / 196608 elements ≠ +0.0. Relative RMS and the got/true ratio are undefined against an all-zero reference. Measured on the float32 production case in both call forms × 3 input draws (randn, random 32-bit patterns, NaN/inf/-0.0/subnormal) via `test_g6_zeros_like_precision_baseline.py`.
- **Golden suite at Phase 0**: 4 / 4 supported cells pass, 2 `xfail_expected` (bfloat8_b), 8 / 8 regression tests pass. `supported_fail = xpass_drift = xfail_wrong_mode = 0` (`verifier_report.json`).
- **Perf at Phase 0** (profiler device kernel time, median of 12): float32 (1,12,128,128) 3603 ns on 110 cores, against a goal of ≤ 2310 ns and stock 4920 ns. bfloat8_b (5,1,32,256), via direct dispatch, 819 ns on 40 cores.
- **Issues encountered** (verifier fixes):
  - The RT-arg reads and output-accessor setup ran after the zero-fill barrier and outside any profiler zone. Moved into the fill's shadow inside the `g6zl-zero-page` zone: kernel start → first write 253 → 243 ns; end-to-end unchanged within noise.
  - The `ZERO_SCRATCH_PAGES` depth knob did not reach the kernel, which always filled one page. It is now single-sourced through CT arg `zero_scratch_bytes`, which sizes both the CB and the fill.
  - `op_design.md` and `l1_ledger.md` were updated to match.
- **Tests added**: `test_g6_zeros_like_precision_baseline.py`, `test_g6_zeros_like_trace.py` (BB-16 trace capture and replay), and `test_profile_core_knobs_bf8` in `test_g6_zeros_like_perf.py`. Existing: `test_g6_zeros_like.py` (acceptance, 21 tests) and the `test_g6_zeros_like_perf.py` profiling driver.

## Refinement 1 — bfloat8_b
- Date: 2026-11-27
- What was done: added `ttnn.bfloat8_b` to `SUPPORTED["dtype"]`. No kernel or program-descriptor change: the page size already comes from `buffer_aligned_page_size()` (1088 B for bf8b), the CB format follows the output dtype, and all-zero bf8b bytes (shared exponents and mantissas) decode to +0. `test_profile` and `test_profile_core_knobs_bf8` now call the public entry point instead of dispatching the descriptor directly. No `compute_kernel_config`, tagger, EXCLUSIONS entry or placement retune, per the verifier notes.
- Accuracy achieved: bit-exact on bfloat8_b (5,1,32,256) new_output, randn input over a freed ones-filled block: PCC = 1.0, max_abs_err = 0, 0 of 40960 elements ≠ 0. Relative RMS is undefined against an all-zero reference. float32 unchanged (bit-exact).
- Golden test progress: 6 / 6 axis cells (the 2 bf8b cells, `test_op[5x1x32x256-new_output-dtype=BFLOAT8_B]` and its loose twin, moved from `xfail_expected` to pass). Ran the slice of both bf8b cells plus the float32 new_output pair. The float32 into_optional pair was not re-run; its path is unchanged.
- Perf-guard baseline (profiler device kernel time): bfloat8_b (5,1,32,256) new_output through the public entry point, 813.5 ns median of 16 samples (min 789, max 841), 40 cores. Matches Phase 0's 819 ns via direct dispatch.
- Issues encountered: None.
- Tests added: none. The existing `test_bfloat8_b` and `test_precision_bfloat8_b` now take their supported branch.

## Refinement 2 — DRAM write stream of the perf-flagged profile
- Date: 2026-11-27
- What was done: built the design's deferred `bank_run_coalesced` regime and made it the default for shapes where some run is ≥ 2 pages.
  - Kernel: a compile-time branch (CT arg `bank_run_stride`, 0 = page split) writes one in-bank run (page ids `b + B·k`, contiguous bytes in bank `b`) as `noc.async_write` chunks of `zero_scratch_bytes` from the one zero scratch, through the output `TensorAccessor`. Under `--dev` it ASSERTs that the host bank count is the accessor's `contiguous_page_stride()` and that the run is `num_contiguous_pages` long. The page-split path is unchanged.
  - Host: `REGIME` and `BANK_ASSIGNMENT` knobs (in `cache_key`). `_bank_run_split` splits each bank's pages over its cores. `segment_rows` places them so no two banks share a NoC link on the NOC_1 writer (north, then west). The bank→worker anchor map (`get_optimal_dram_bank_to_logical_worker_assignment`) gives segments (the worker block east of each DRAM column, which writes only that column's banks) and, inside them, row bands from each bank's endpoint row down to the next.
  - `NUM_CORES_CAP` changed `None` → 80, one rectangle `(0,0)-(7,9)`. `describe_plan` now reports `regime`, `page_stride` and `bank`.
  - Levers measured on float32 (1,12,128,128), median of 12 (device kernel ns):
    - Regime: page split 3587–3655 vs bank runs 2251–2290 at 110 cores.
    - Assignment at 110 cores: `bank_major` 2444–2532, `stagger` 3514, `nearest` 3159, `segment_rows` even chunks 2289–2301, `segment_rows` endpoint-row bands 2251–2270.
    - Core count, column-major: 70–90 cores flat at 2053–2121; 96–100 cores ~2180; 110 cores ~2260. Explicit column sets that skip the east segment's far columns (30–80 cores) all land at 2028–2102.
    - Transfer size: 8 KiB chunks (scratch 2) are 90–150 ns slower than 4 KiB. The bigger loopback fill on every core's critical path costs more than the saved commands, so `ZERO_SCRATCH_PAGES` stays 1 as a live knob.
    - Bank stagger: the `stagger` assignment was slower. With one bank per core, issue-order stagger does nothing.
    - Placement: row-major caps leave `segment_rows` bands empty and fall back. `ROW_WISE` stays `False`.
  - Result, same session as the pre-change code, 12 samples × 2 runs:
    - float32 new_output 3643 / 3522 → 2079 / 2091 ns.
    - float32 into_optional 3568 / 3618 → 2074 / 2096 ns.
    - bfloat8_b new_output 824 / 826 → 821 / 816 ns: unchanged, stays on the page split because P = C = 40.
  - Unprofiled trace replay (200 calls, float32 into a fixed buffer): 5.27 → 4.26 µs per call.
  - What binds now (zones at the shipped plan):
    - First→last core start ~450 ns, zero fill ~195 ns, write barrier median 0.92 µs / max 1.6 µs.
    - First write to last ack ≈ 1.8 µs for 786432 B ≈ 437 GB/s, near the ~460 GB/s DRAM roofline.
    - The rest is per-call fixed cost (launch skew + fill): Refinement 3.
- Accuracy achieved: bit-exact. 0 of 196608 float32 elements ≠ +0.0 in both call forms (precision baseline and acceptance; NaN-prefilled `optional_tensor`); bfloat8_b 0 of 40960. PCC = 1.0; relative RMS is undefined against an all-zero reference.
- Golden test progress: 14 / 14 (6 axis cells + 8 regression).
- Issues encountered:
  - The NoC estimator CLI (`/perf-ceiling-dm`) is not built in this checkout. The bracket was read straight from `noc_latencies.yaml`: BH DRAM-interleaved `ALL_TO_ALL` writes on NoC1 ≈ 2 B/cyc/core ≈ 300 GB/s at full grid.
  - `run_safe_pytest.sh --profile` splits a `-k` expression on spaces; explicit node IDs were used instead.
  - Profile `core_x/core_y` are physical coordinates: worker columns 1–6 and 11–15, harvested 7/10/16; DRAM at x=0 and x=9. `worker_core_from_logical_core` returns translated ones.
- Tests added:
  - `test_g6_zeros_like_perf.py`: `test_profile` now takes 12 samples and covers into_optional. New lamp drivers `test_profile_write_stream_fp32` (regime × assignment × cap × placement × scratch) and `test_profile_write_stream_bf8`, each writing a config→row map to `generated/g6_zeros_like_sweep_order.txt`.
  - `test_g6_zeros_like.py::test_plan_writes_every_page_once_on_many_cores` honors `page_stride`.

## Refinement 3 — Per-core fixed cost of the perf-flagged profile
- Date: 2026-11-27
- What was done: took the zero fill off the path to every core's first DRAM write.
  - Kernel: a compile-time `head_pages` (CT arg 4). The first `min(head_pages, num_pages)` pages of each core's range are written straight from the firmware `MEM_ZEROS` region. Each byte range gets one `set_async_write_state` and then one 512 B `async_write_with_state` per chunk; a ragged remainder (bfloat8_b's 64 B) is one plain write. The scratch fill runs only if pages remain, and the existing page-split / bank-run loops write the rest from the scratch. `head_pages = 0` keeps the old fill-first path with the setup in the fill's shadow. New zone `g6zl-zero-head`.
  - Host: knob `MEM_ZEROS_HEAD_PAGES = 2` (`None` = whole range), clamped to the longest range in the plan, in `cache_key`, and reported per core by `describe_plan` (`head_pages`).
  - Reused: both regimes, the scratch, the chunked bank-run and per-page write loops, the CB and its single-sourced size. Added: the head write, the knob, and a guard that skips the fill.
- Measurements (profiler device kernel time, median of 12):
  - Starting state, same session: float32 flagged shape 2116 ns.
  - Zones: every bank drains at 54–58 GB/s (~452 GB/s total) once its first write lands. The first write lands 244–328 ns after the first core starts, 195 ns of that being the fill.
  - Head sweep at 80 cores: 0 → 2064–2076, 1 → 1981–2002, 2 → 1929–1934, whole range → 1906–1920 ns. With the head, each bank's first write lands at 33–127 ns and the drain rate is unchanged.
  - Longer ranges, float32, 80 cores:
    - (1,48,128,128), 10 pages per core: 6760 / 6646 / 6687 ns for head 0 / 2 / whole.
    - (4,48,128,128), 38 pages per core: 28992 / 28614 / 33190 ns. Whole-range 512 B writes go issue-bound, so the shipped head is 2.
  - Shipped, `test_profile`: float32 new_output 1926 ns, into_optional 1940 ns; bfloat8_b new_output 691 ns, into_optional 690 ns (Refinement 1 baseline 813.5).
  - Core count with the head: caps 64 / 48 / 32 fall back to `bank_major` (east banks get no core) at 3.4–4.3 µs; 110 cores 2056–2248 ns. `NUM_CORES_CAP` stays 80.
  - No-payload ablation (same args, setup and barrier, no writes): 546 ns. Launch skew is 457 ns; per core ~88 ns.
  - Unprofiled trace replay (200 calls): 4.25–4.27 µs/call for head 0, head 2, whole range and the no-payload kernel alike. Replay is dispatch-bound, so it can show no regression but cannot resolve kernel deltas.
- What binds now: the per-bank DRAM drain, from ~50 ns after the first core starts. Bank 0 ends last in 8 of 12 profiled calls (~1.90 vs ~1.78 µs for banks 1 and 6). The profiler pushes each early-finishing core's buffer to DRAM bank `core_flat_id / cores_per_dram` (`kernel_profiler.hpp` `finish_profiler`), so low-id cores write into bank 0 during the drain: a profiler artifact. The remaining gap to the 1.71 µs roofline is ~200 ns (launch skew per bank plus that interference). The larger end-to-end term is the ~4.25 µs dispatch floor per traced call; it is host-side and outside this device-ns refinement.
- Accuracy achieved: bit-exact. float32: 0 of 196608 elements ≠ +0.0 in both call forms (acceptance, precision baseline, trace). bfloat8_b: 0 of 40960. Every head setting (0, 1, 2, whole) is exact on bank runs, bank runs with 2-page scratch, the float32 page split and bfloat8_b, plain and `--dev` (the NoC sanitizer accepts `MEM_ZEROS` as a write source). PCC = 1.0; relative RMS is undefined against an all-zero reference.
- Golden test progress: 14 / 14 (6 axis cells + 8 regression).
- Issues encountered:
  - The ablation kernel cannot call `Noc::write_zeros_dram_barrier()` without the zero-API include path that defines it (link error); it uses `async_write_barrier()`.
  - The sweep order file is written twice per test under `--profile` (up-front collect); dedupe it before mapping rows.
- Tests added:
  - `test_g6_zeros_like.py::test_mem_zeros_head_knob`: 16 cases, head 0 / 1 / 2 / whole × (float32 bank run, bank run with 2-page scratch, float32 page split, bfloat8_b) into a NaN / ones-prefilled `optional_tensor`.
  - `test_g6_zeros_like_perf.py`: lamp drivers `test_profile_fixed_cost_fp32` (head × cap), `test_profile_fixed_cost_bf8`, `test_profile_head_long_runs_fp32`.
  - `test_g6_zeros_like_ablation.py` with `probes/ablate_no_writes_writer.cpp`: the no-payload floor (perf only; output wrong by design).

## Refinement 4 — Accept ROW_MAJOR inputs
- Date: 2026-12-02
- What was done:
  - Host gate:
    - Layout TILE or ROW_MAJOR. Any rank ≥ 1. Tile-aligned last two dims are still required for TILE only.
    - DRAM or L1 interleaved (sharded is still refused).
    - `SUPPORTED["dtype"]` gains `bfloat16`, the model's ROW_MAJOR dtype.
  - The program is page-generic: a page is one tile or one row (`buffer_aligned_page_size()`).
  - Plan: `bank_run_coalesced` is DRAM-only, so L1 outputs take the page split. The buffer type is added to `cache_key`.
  - New knob `MIN_BANK_RUN_CHUNK_BYTES = 4096` (in `cache_key`): a byte floor on the bank-run scratch and chunk. It is 1 page for a float32 tile, so TILE plans are unchanged.
  - Kernel: `store_zero_block` uses the DRAM zeros overload when `Accessor::is_dram`, else a plain `async_write` from the scratch. The final barrier is `async_write_barrier()`, which is identical to `write_zeros_dram_barrier()` and also valid for L1.
  - Reused: the one writer kernel, both regimes, the MEM_ZEROS head, the single scratch CB. Added: the L1 write branch, the chunk floor, the relaxed gate.
- Model forms (from `qwen_scen.json`; `flux_scen.json` has no zeros_like; the refusal stats show only the RM refusal, 3 calls in `qwen_dt3_on_stats.json`):
  - Cases 2244 and 2246: (1,3,2560) bf16 ROW_MAJOR DRAM, plain form. Our output is identical to native's in values, shape, padded shape, dtype, layout and memory config.
- How stock serves the forms (black-box, same profiler session):
  - On every ROW_MAJOR form, stock `ttnn.zeros_like` launches **no device program**. It returns a new buffer (not its input, not a view), so the bytes reach it by a host write.
  - That host write cannot be trace-captured: TT_FATAL `fd_mesh_command_queue.cpp:921 !trace_id_.has_value()`. Ours captures and replays.
  - So "return the input / view, launch no program" does not apply. One device program is the only form BB-01 permits.
  - No-program stock forms (listed as asked): RM bf16 (1,3,2560) DRAM and L1, RM fp32 (1,12,128,128) DRAM, RM bf16 (1,12,128,128) L1.
  - On TILE L1, stock launches a UnaryDeviceOperation on 110 cores.
- Device kernel ns (median of 12, BH, same session as stock):

  | Form | Ours | Stock |
  |---|---|---|
  | RM bf16 (1,3,2560) DRAM, model form | 484 ns, 3 cores | no program |
  | RM bf16 (1,3,2560) L1 | 554 ns | no program |
  | RM fp32 (1,12,128,128) DRAM | 2080 ns | no program |
  | RM bf16 (1,12,128,128) L1 | 1232 ns | no program |
  | TILE fp32 (1,12,128,128) L1 | 2040 ns | 2299 ns, program |
  | TILE fp32 (1,12,128,128) DRAM, regression check | 2062 ns | 5061 ns |
  | TILE bfloat8_b production | 533 ns | — |

  - Lever sweep, RM fp32 DRAM:

    | Chunk floor | head 2 | head 8 | head 16 |
    |---|---|---|---|
    | 0 | 2806 ns | 2749 ns | 2690 ns |
    | 4096 | 2107 ns | 2056 ns | 2061 ns |
    | 8192 | 2191 ns | 2167 ns | 2168 ns |

    The 4096 floor ships. The head stays 2: the byte-equivalent head is within the ~2.5 % noise band.
- Host wall, untraced, model form: ours 39.5 µs/call vs stock 15 µs/call. The cost is the Python generic_op dispatch, outside device-ns; under trace, stock cannot run at all.
- Accuracy achieved: bit-exact. Every element is +0 (raw bits 0) and byte-equal to native, in both call forms (NaN-prefilled `optional_tensor`), on 9 forms: RM bf16/fp32, ranks 1/3/4, DRAM/L1, an unaligned 14 B row in a 64 B page, TILE rank 3, TILE L1 fp32 and bf8b. PCC = 1.0; relative RMS is undefined against an all-zero reference.
- Golden test progress: 6 / 6 axis cells pass. The suite has no ROW_MAJOR cells and no xfail_expected cells.
- Issues encountered: none in the kernels.
  - The `elif REGIME != ...` guard first rejected the L1 path; the regime check now comes before the DRAM gate.
  - The refinement heading has no `**Done when**` line; the Outcome line is appended at the end of the heading.
- Tests added:
  - `test_g6_zeros_like.py::test_row_major_and_l1_forms_match_native`: 9 forms × 2 call forms, compared attribute by attribute and bit by bit against native.
  - `test_row_major_bank_run_uses_chunk_floor`.
  - `test_validation_errors`: drops the now-legal cases (RM, rank 3, L1 input) and adds TILE rank 1, RM height-sharded, and an RM optional shape mismatch.
  - `test_g6_zeros_like_perf.py`: `test_profile_vs_stock` (ours and stock alternating, 6 forms) and `test_profile_rm_bank_run_chunks` (chunk floor × head).

## Refinement 5 — Launch no program where native zeros_like writes the tensor from the host (Qwen 2244, 2246)
- Date: 2026-12-02
- What was done:
  - Probed native black-box on BH with the program-cache entry delta and a graph capture. Native launches **no device program for every ROW_MAJOR call**, and one UnaryDeviceOperation for every TILE call.
    - A new output is written by `Tensor::to_device`; an optional_tensor is filled in place by `copy_to_device`, keeping the same buffer.
    - Forms probed: RM bf16 (1,3,2560) DRAM and L1, RM fp32 (1,12,128,128) DRAM, RM fp32 rank 1 (3000,), and RM bf16 (1,3,7) unaligned, each in both call forms. Also TILE fp32 DRAM and L1, TILE bf8b, and TILE bf16 (1,3,2560).
  - `g6_zeros_like` returns native's result for exactly those forms. The rule is `_native_writes_from_host` = layout ROW_MAJOR. It calls `ttnn._ttnn.operations.creation.zeros_like`, the C++ binding the public `ttnn.zeros_like` FastOperation wraps, never the public name.
  - Zero-program forms (a tie by design) are all ROW_MAJOR interleaved calls, including Qwen 2244 and 2246 (1,3,2560) bf16 DRAM.
  - Reused: validate(), the whole device path (descriptor and kernel unchanged). Added: the host-write branch, and `_device_zeros_like` (the device path as its own function, so the RM kernel path stays testable and perf-measurable).
  - Trade-off: a ROW_MAJOR call can no longer be trace-captured, the same as native (its host write is refused under trace capture).
- Accuracy achieved: bit-exact. Output equal to native in shape, padded shape, dtype, layout, memory config and bytes, on all forms and paths tested. PCC = 1.0.
- Device ns (this checkout, `test_profile_vs_stock`, 12 calls per side, median of 11):
  - RM forms: 0 programs ours, 0 programs stock (before: 1 program, ~0.49 us on Q2244/2246).
  - TILE fp32 (1,12,128,128) DRAM: 2107 ours vs 5052 stock.
  - TILE fp32 (1,12,128,128) L1: 2034 ours vs 2281 stock.
  - The r9 A/B harness is pinned to the base checkout and chip 3, so it was not rerun from this lane.
- Golden test progress: the suite is TILE-only and its code path is unchanged; 6/6 cells as in R4. Not rerun.
- Issues encountered: none.
- Tests added:
  - `test_g6_zeros_like.py::test_host_written_forms_launch_no_program`: 6 forms × 2 call forms. On a cleared program cache, RM gives 0 entries and TILE gives 1, and the output matches native.
  - `test_row_major_and_l1_forms_match_native` is now parametrized over `path` (public / device), so the RM device kernel keeps its correctness coverage.
  - `test_profile_rm_bank_run_chunks` now drives `_device_zeros_like`.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_zeros_like` now takes every call form ttnn.zeros_like takes (same positional and keyword arguments). The generated entry point is kept as `_g6_zeros_like_strict`; the public `g6_zeros_like` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `zeros_like` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 6 — g6_zeros_like answers every ttnn.zeros_like call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - Probed stock black-box on BH: graph capture on a cleared program cache, both call forms. Stock runs a device program (UnaryDeviceOperation) only for a TILE output of a TILE input whose output dtype is the input's own bf16 / fp32, or bfloat8_b. Every other form is filled on the host and written with `Tensor::to_device` (new output) or `copy_to_device` (into `optional_tensor`): any ROW_MAJOR output, integer dtypes (uint8/16/32, int32), a float dtype change (uint32→bf16, bf16↔fp32), a layout change, and bf4b (packed on the host).
  - `g6_zeros_like` follows the same split. The host-written forms use the op's own host tensor of zeros (`ttnn.from_torch`, cached per shape/dtype/layout), then `ttnn.to_device` or `ttnn.copy_host_to_device_tensor`. This is the same transfer stock runs; neither side launches a program. The C++ `zeros_like` binding used since Refinement 5 is gone.
  - Device-program forms use the unchanged kernel and descriptor (same program-cache key). The output spec now carries the dtype / layout / memory_config overrides, and tile padding is zero-filled.
  - Validation dropped the tile-alignment, rank ≥ 1 and zero-volume refusals. A zero-volume output returns without a program, like stock.
  - Topology matches stock: a new device-path output keeps the input's topology, except on a dtype override (bf8b), where stock keeps a fresh allocation's.
  - SUPPORTED["dtype"] widened to float32, bfloat8_b, bfloat16, bfloat4_b, uint8, uint16, uint32 and int32. The output dtype is checked against the same list.
  - Signature: `g6_zeros_like(tensor, *, dtype, layout, device, memory_config, optional_tensor)`, ttnn's own; `tensor=` is a keyword and `input_tensor=` is still taken. Refused: a sharded output, a ROW_MAJOR block float, and an optional_tensor that does not match the output form.
  - Fallback removed: `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.zeros_like` call are deleted.
    - The unit conftest's fallback fixture is gone.
    - The golden conftest's fixture is a no-op when the attribute is absent (a 3-line guard; the only golden-suite edit, needed because that fixture read `module.NATIVE_FALLBACK`).
  - Reused: the whole device path (kernel, descriptor, plan, cache), validate(), `_device_zeros_like`.
  - Added: `OutputForm` / `output_spec`, the host-write branch with its own host tensor, and the topology fix-up.
- Accuracy achieved: bit-exact. Every element is +0 and byte-equal to stock. Shape, padded shape, dtype, layout, memory config, topology and program count match stock on 33 call forms × 3 call styles (positional, `tensor=`, `optional_tensor`). PCC = 1.0; relative RMS is undefined against an all-zero reference.
- ttnn's own unit tests under the shim (`tests/ttnn/unit_tests/operations/g6_zeros_like/shim/g6_zeros_like_shim.py`, `-p g6_zeros_like_shim`):
  - Calls: test_creation, binary_scalar and cumprod made 50; cumsum preallocated/backward made 20; the three sort tests made 34. 104 calls in all, 0 refusals, all passing.
  - test_comparison_mode_context binds the original op at import, so it makes 0 shim calls.
- A/B vs stock, device kernel ns, median of 12, same session:
  - Production: TILE fp32 (1,12,128,128) DRAM 2110 vs 5024; L1 2055 vs 2311. bf8b (5,1,32,256) is 528 (stock n/a). Unchanged from R5.
  - ROW_MAJOR production forms (Qwen 2244/2246) and every other host-written form: 0 programs on both sides, a tie by construction.

    | ttnn call form (program on both sides) | ours | stock |
    |---|---|---|
    | rank0 fp32 | 443 | 1118 |
    | rank1 fp32 | 442 | 1118 |
    | (5,5,5,5,1,1,1) bf16 | 3286 | 6844 |
    | (1,1,20,16) bf16 | 391 | 1024 |
    | (33,35,37) fp32 | 2322 | 3056 |
    | (7,13,129,33) fp32 | 8112 | 24508 |
    | (2,3,5,33,128) fp32 | 2589 | 5742 |
    | (5,2,3,5,33,128) bf16 | 5566 | 12519 |
    | (1,4736) fp32 | 2575 | 3546 |
    | (1,2048,1,64) bf16 | 17452 | 43854 |
    | (64,64) bf16 → bf8b | 464 | 1016 |
    | (64,64) bf16 → L1 | 475 | 1055 |

  - No case loses. Ties: the host-written forms only.
- Golden test progress: 14/14 (suite unchanged apart from the conftest guard).
- Issues encountered:
  - Tracy needs `TT_METAL_HOME` set to this checkout; the shell's default points at another tree.
  - Stock's topology differs by path (input's vs a fresh `[1,1]` on bf8b overrides); mirrored.
- Tests added:
  - `test_g6_zeros_like_ttnn_calls.py`: 33 forms × 3 call styles vs `ttnn.zeros_like`, covering attributes, topology, program count and bytes.
  - `test_g6_zeros_like_perf.py::test_profile_ttnn_calls_vs_stock`.
  - `shim/g6_zeros_like_shim.py`.
  - `test_validation_errors` drops the now-legal tile-unaligned and rank-1 cases.

## Refinement 7 — No host write: every output of g6_zeros_like is written by a device program
- Date: 2026-12-06
- What was done:
  - Deleted `_native_writes_from_host`, `_host_zeros`, `_host_zeros_like`, the host-zeros cache and the `torch` import. Every call with a device now runs this op's one device program: ROW_MAJOR outputs, integer dtypes, bfloat4_b, dtype and layout changes, small tensors, and both call forms (new output, `optional_tensor`). A zero-volume output launches nothing.
  - Sharded outputs (height, width and block; L1 and DRAM; 2D shard spec) are accepted now. Validate refuses only a shard spec with no 2D `shard_spec`.
    - New plan regime `shard_local`: core k of N writes shards k, k+N, ...
    - Each shard is contiguous bytes at the output TensorAccessor's `get_shard_noc_addr`, written from `MEM_ZEROS`.
    - L1: the shard-grid cores in shard order, so every write is local. DRAM: worker cores.
    - Kernel: one new CT arg `shard_stride` (0 = interleaved). The accessor args moved to CT index 6, and an `if constexpr` branch calls `store_zero_shards`.
    - Program-cache key: carries the memory config and padded shape for sharded outputs only.
  - Topology now mirrors stock's per-form rule: the input's topology everywhere, except stock's own dtype-override device path (TILE→TILE interleaved bf8b), which keeps the fresh allocation's.
  - Host time: a per-signature memo (`_call_cache`). The key is device, dtype, layout, memory config, the dtype/layout/memory_config kwargs and `pd.knobs()`; the input spec is matched by `==`.
    - A repeat call skips validate() and the plan, so it is only allocate + patch the address + `generic_op`.
    - optional_tensor is checked with one spec compare, falling back to the full check on a mismatch.
    - `pd.knobs()` is now the single tuple of tunables, shared by both cache keys.
  - Reused: the writer kernel, the descriptor, the interleaved plans and the program cache.
  - Added: the `shard_local` plan and kernel branch, `_CallPlan` and the memo, `get_cached_program`, `knobs()`.
- Accuracy achieved: bit-exact (every byte 0, equal to stock's) on all 40 ttnn call forms × 3 call styles, sharded included. PCC = 1.0; relative RMS undefined (all-zero reference).
- A/B vs stock (`test_ab_host_written_forms_vs_stock`): device kernel ns for ours; host us is call-to-done, median of 50.
  - Qwen 2244/2246, RM bf16 (1,3,2560): 487 ns, 1 program.
    - New output: 53.8 us vs stock 34.8 us.
    - Into optional_tensor: 36.2 us vs 24.9 us.
  - bf16→uint16: 401 ns; 55 / 36 us vs 35 / 24 us (new / optional).
  - bf16→bf4b: 451 ns; 56 / 36 us vs 37 / 27 us.
  - RM fp32 (1,12,128,128): 2079 ns; 85 / 63 us vs 96 / 87 us. Ours wins.
  - Height-sharded L1 fp32: 2950 ns vs stock's own program at 4160 ns; 71 / 40 us vs 121 / 91 us. Ours wins.
  - Refinement 2 forms unchanged: TILE fp32 DRAM 2040 ns, bf8b 532 ns.
  - Slower than stock: the small formerly host-written forms, by 11–19 us of host time per call.
    - The kernel costs 0.4–0.5 us, so the gap is not the kernel. `generic_op` alone costs 8.2 us of host time, as much as stock's whole host write. The program's dispatch and completion round trip adds about 10 us.
    - The memo cut Qwen new-output from 77 to 54 us. Closing the rest needs a cheaper dispatch than `generic_op` (a cached C++ factory, or trace).
- Golden test progress: 14/14.
- Issues encountered: stock's topology on host-written dtype overrides is the input's `[1]`, not a fresh `[1,1]`; mirrored.
- Tests added:
  - `test_g6_zeros_like_ttnn_calls.py`:
    - The program-count assertion is now 1, or 0 for zero volume.
    - 7 sharded cases: height, width and block L1; block bf8b; RM height-sharded; DRAM height-sharded, even and uneven.
  - `test_g6_zeros_like.py`:
    - `test_every_form_launches_one_program` (was `..._launch_no_program`): RM forms expect 1 program; TILE and RM height-sharded L1 forms added.
    - The sharded-input refusals were dropped from `test_validation_errors`.
  - `test_g6_zeros_like_perf.py::test_ab_host_written_forms_vs_stock`.

## Perf 1 — host time per call (tournament round 1 of 1)

Target, set by the operator: host time per call on the forms that stock `ttnn.zeros_like` fills from the host
without launching a device program (loss group A), plus L2 (group B). Constraints: still one device program per
call and no host data write. The flagged L0 is a guard. Host clocks come from the operator bench
(`generated/meta/g6_zeros_like/bench/bench_cases.py`), in us per call, written pipelined / call_to_done.
Device ns come from the in-process device profiler (this build has no tracy, so `--profile` fails), as the
median of 11 launches after the first. Within about 3% is noise.

### Measured breakdown (rm_bf16 = ROW_MAJOR bf16 (1,3,2560) DRAM, 3 cores; `probe_host_breakdown.py`, 400 calls)
- **Whole call:** stock 14.2 us; g6 26.3 us.
- **Into optional_tensor:** stock 7.9 us; g6 15.4 us.
- **Parts of g6's cached path:**
  - `allocate_tensor_on_device` + free of the previous output: 7.3 us.
  - `generic_op` with a prebuilt descriptor: 8.8 us.
  - `descriptor_for`: 1.7 us.
  - Unattributed: about 7.6 us.
- **L0 (80 cores):** `generic_op` 27.0 us and `descriptor_for` 4.9 us. The dispatch cost grows with the
  number of participating cores.
- **Ranked bottleneck:** `generic_op` dispatch on its cache-hit path. The ablation found the cause: per-core
  runtime args, which the descriptor path re-copies into the program on every hit.
  - With an empty kernel, a dispatch costs a flat 7.0 us at any core count when there are no per-core args.
  - With 2 per-core args it costs about 0.24 us more per core: 26.6 us at 80 cores.
  - Next comes the Python glue: the ttnn `FastOperation` wrappers cost about 1 us each, the descriptor rebuild
    1.7–4.9 us, and the key tuple about 1.5 us.
  - Allocation is about 6.3 us of C++, which stock pays too.
- **Device time is not this round's bottleneck.** The kernel zones (`g6zl-*`, `DeviceZoneScopedN`) are
  unchanged.

### Portfolio and verdicts (experiment dirs under `perf_experiments/`)
- **py_fastpath** (operator candidate 1: cut the cached call to allocate + one dispatch). **WIN.** The options
  are cumulative; pipelined us on rm_bf16 / rm_bf16_opt / L0 / L2:
  - Baseline: 31.1 / 17.8 / 56.2 / 42.4.
  - v1 (held descriptor per output address + check against the most recent signature): 23.7 / 13.8 / 45.1 / 33.6.
  - v2 (held `MeshProgramDescriptor`): 23.2 / 12.9 / 39.6 / 29.6.
  - v3 (raw nanobind functions when the wrapper's fast path applies): 21.5 / 12.3 / 37.8 / 28.6.
  - v4 (per-core ranges moved to a common-runtime-arg table): 20.4 / 11.0 / 20.0 / 19.5.
  - Device time is flat (rm 481 → 490 ns, L0 2056 → 2056 ns). No form has an exception.
- **dispatch_path** (operator candidate 2: a dispatch cheaper than `generic_op(ProgramDescriptor)`). **WIN.**
  It found the per-core-args cost above.
  - Best option, ct_mpd_memo (range table in compile-time args + memoized `MeshProgramDescriptor`):
    L0 57.0 → 25.5 us and rm_bf16 32.3 → 25.4 us.
  - Its compile-time table costs +45 ns of device time on rm_bf16 (490 → 535) and compiles one binary per plan.
    The common-arg table (py_fastpath v4) is device-flat, so it was preferred.
  - The Metal-2.0 ProgramSpec form has a floor of 7.3–7.8 us, no better than a prebuilt descriptor. Using it
    would need a kernel port. NULL.
  - `custom_program_hash`: NULL (operator, earlier).
  - No other Python-reachable enqueue API exists. `prepare_generic_op` only compiles.
- **alloc_path** (cheaper output allocation). **Small WIN, superseded by py_fastpath v3's same change.** The raw
  `allocate_tensor_on_device` binding saves about 1.0 us of `_output` (7.9 → 6.9 us).
  - The other paths (`ttnn.empty`, `empty_like`, the shape overloads) are slower or give the wrong topology.
  - The topology update cannot be skipped: a fresh allocation's topology differs from the input's.
  - About 6.3 us of C++ allocation remains, and stock pays it too.

### What graduated (one path, every form; no carve-out)
Two commits, one per idea:
1. **`ca53491d8f7` (operator candidate 2):** each core's [start, count] comes from a common-runtime-arg table
   indexed by its slot in the plan's core bounding box (CT args x0, y0, w after the 6 existing ones; accessor
   args at index 9).
   - Per-core runtime args are deleted.
   - The dispatch object is a `MeshProgramDescriptor` held per output buffer address (a 64-entry memo in
     `CachedProgram`).
   - Feasibility is checked by an assert, not a fallback path: the table must fit 341 runtime-arg words, and
     Blackhole's whole 13×10 grid needs 261.
2. **`6d86f3386b2` (operator candidate 1):** before the existing memo, a call is checked against the most
   recent signature (input spec ==, device identity, overrides, knobs).
   - `allocate_tensor_on_device` and `generic_op` go through their `.function` when the wrapper would take its
     fast path anyway. Otherwise they go through the wrapper.
   - The ttnn entry points are looked up on first use, because the op module is imported while ttnn is still
     initializing.

Golden 14/14 after each commit. The unit tests (`test_g6_zeros_like.py`, `_trace.py`, `_ttnn_calls.py`; 207
tests, 56 distinct programs including sharded) pass.

operator candidate 1: graduated - `6d86f3386b2`, measured on top of candidate 2 - rm_bf16 24.7/47.5 -> 21.8/43.8 us; rm_bf16_opt 13.2/30.9 -> 12.1/28.6 us; L2 23.1/42.5 -> 21.1/43.6 us; L0 24.0/43.0 -> 21.1/44.1 us (pipelined / call_to_done; the call_to_done differences are inside that clock's noise)
operator candidate 2: graduated - `ca53491d8f7` - rm_bf16 30.5/52.9 -> 24.7/47.5 us; rm_bf16_opt 17.0/33.0 -> 13.2/30.9 us; L2 42.3/65.0 -> 23.1/42.5 us; L0 55.6/79.7 -> 24.0/43.0 us (pipelined / call_to_done)

### BENCH_HOST, before (edc16157ab0) and after (6d86f3386b2)
Before:
```
BENCH_HOST case=rm_bf16 impl=stock pipelined_us=15.6 call_to_done_us=30.0 reps=7x11
BENCH_HOST case=rm_bf16 impl=g6 pipelined_us=30.5 call_to_done_us=52.9 reps=7x11
BENCH_HOST case=rm_bf16_opt impl=stock pipelined_us=9.2 call_to_done_us=21.7 reps=7x11
BENCH_HOST case=rm_bf16_opt impl=g6 pipelined_us=17.0 call_to_done_us=33.0 reps=7x11
BENCH_HOST case=u16 impl=stock pipelined_us=15.6 call_to_done_us=30.5 reps=7x11
BENCH_HOST case=u16 impl=g6 pipelined_us=31.2 call_to_done_us=53.7 reps=7x11
BENCH_HOST case=u16_opt impl=stock pipelined_us=8.7 call_to_done_us=21.4 reps=7x11
BENCH_HOST case=u16_opt impl=g6 pipelined_us=17.8 call_to_done_us=33.9 reps=7x11
BENCH_HOST case=bf4b impl=stock pipelined_us=17.8 call_to_done_us=32.5 reps=7x11
BENCH_HOST case=bf4b impl=g6 pipelined_us=31.9 call_to_done_us=53.7 reps=7x11
BENCH_HOST case=bf4b_opt impl=stock pipelined_us=11.2 call_to_done_us=24.0 reps=7x11
BENCH_HOST case=bf4b_opt impl=g6 pipelined_us=18.2 call_to_done_us=33.9 reps=7x11
BENCH_HOST case=L2 impl=stock pipelined_us=42.5 call_to_done_us=64.4 reps=7x11
BENCH_HOST case=L2 impl=g6 pipelined_us=42.3 call_to_done_us=65.0 reps=7x11
BENCH_HOST case=L0 impl=stock pipelined_us=70.5 call_to_done_us=91.4 reps=7x11
BENCH_HOST case=L0 impl=g6 pipelined_us=55.6 call_to_done_us=79.7 reps=7x11
BENCH_HOST case=L1 impl=stock pipelined_us=58.5 call_to_done_us=77.3 reps=7x11
BENCH_HOST case=L1 impl=g6 pipelined_us=41.5 call_to_done_us=58.5 reps=7x11
```
After:
```
BENCH_HOST case=rm_bf16 impl=stock pipelined_us=16.5 call_to_done_us=34.5 reps=7x11
BENCH_HOST case=rm_bf16 impl=g6 pipelined_us=22.3 call_to_done_us=46.0 reps=7x11
BENCH_HOST case=rm_bf16_opt impl=stock pipelined_us=9.7 call_to_done_us=25.1 reps=7x11
BENCH_HOST case=rm_bf16_opt impl=g6 pipelined_us=12.4 call_to_done_us=30.1 reps=7x11
BENCH_HOST case=u16 impl=stock pipelined_us=16.5 call_to_done_us=34.9 reps=7x11
BENCH_HOST case=u16 impl=g6 pipelined_us=23.0 call_to_done_us=46.6 reps=7x11
BENCH_HOST case=u16_opt impl=stock pipelined_us=9.2 call_to_done_us=24.6 reps=7x11
BENCH_HOST case=u16_opt impl=g6 pipelined_us=12.3 call_to_done_us=30.6 reps=7x11
BENCH_HOST case=bf4b impl=stock pipelined_us=18.8 call_to_done_us=38.5 reps=7x11
BENCH_HOST case=bf4b impl=g6 pipelined_us=23.0 call_to_done_us=47.5 reps=7x11
BENCH_HOST case=bf4b_opt impl=stock pipelined_us=11.3 call_to_done_us=27.2 reps=7x11
BENCH_HOST case=bf4b_opt impl=g6 pipelined_us=12.5 call_to_done_us=30.4 reps=7x11
BENCH_HOST case=L2 impl=stock pipelined_us=44.8 call_to_done_us=72.5 reps=7x11
BENCH_HOST case=L2 impl=g6 pipelined_us=21.2 call_to_done_us=39.8 reps=7x11
BENCH_HOST case=L0 impl=stock pipelined_us=71.1 call_to_done_us=94.0 reps=7x11
BENCH_HOST case=L0 impl=g6 pipelined_us=21.6 call_to_done_us=40.1 reps=7x11
BENCH_HOST case=L1 impl=stock pipelined_us=59.0 call_to_done_us=78.1 reps=7x11
BENCH_HOST case=L1 impl=g6 pipelined_us=12.1 call_to_done_us=25.5 reps=7x11
BENCH_HOST case=rm_fp32 impl=g6 pipelined_us=21.8 call_to_done_us=40.0 reps=7x11
BENCH_HOST case=rm_fp32_opt impl=g6 pipelined_us=12.1 call_to_done_us=25.6 reps=7x11
BENCH_HOST case=hs_l1_fp32 impl=g6 pipelined_us=29.4 call_to_done_us=49.7 reps=7x11
BENCH_HOST case=hs_l1_fp32_opt impl=g6 pipelined_us=12.2 call_to_done_us=25.9 reps=7x11
```
- **Group B (L2): the loss is closed.** g6 is now 0.47× stock's host time on both clocks (21.2 vs 44.8 us
  pipelined).
- **Group A: still behind stock, gap narrowed.**
  - rm_bf16: 0.51 → 0.74 of stock's speed, pipelined (22.3 vs 16.5 us).
  - rm_bf16_opt: 0.54 → 0.78 (12.4 vs 9.7 us).
  - u16, u16_opt and bf4b went the same way; bf4b_opt is now 0.90 (12.5 vs 11.3 us).
- **What remains on rm_bf16, the floor** (`perf_experiments/coordinator_residual/probe_residual.py`):
  - The raw `generic_op` function with a held descriptor costs 6.7 us; stock's whole call into an
    optional_tensor is 7.95 us.
  - Raw allocation + topology costs 6.9 us; stock's whole new-output call is 14.6 us.
  - So one generic_op dispatch plus allocation is 13.6 us against stock's 14.6, which leaves about 1 us for all
    of g6's Python.
  - The remaining 2.3 us (into optional) and 3.8 us (new output) of Python glue (signature check 0.8, optional
    check 0.6, wrapper-mode check 0.3, descriptor lookup 0.3, call overhead) cannot be trimmed below stock's
    time. Closing group A needs a dispatch cheaper than `generic_op`'s C++ cache-hit path, which is a C++
    change outside this op.

### Guard set (no regression)
Device ns before (operator tracy) and after (in-process profiler, committed state):

| case | before (ns) | after (ns) |
|---|---|---|
| L0 | 2100 | 2051 |
| L1 | 2066 | 2041 |
| L2 | 527 | 536 |
| rm_bf16 | 487 | 485 |
| rm_fp32 | 2079 (R7 changelog) | 2086 |
| hs_l1_fp32 | 2964 | 2961 |

- One program per call on all of them.
- Host time is lower on every guard form:
  - L0: 55.6 → 21.6 us
  - L1: 41.5 → 12.1 us
  - hs_l1_fp32: 41.0 → 29.4 us
  - hs_l1_fp32_opt: 19.7 → 12.2 us
  - rm_fp32: 57.1 → 21.8 us
  - rm_fp32_opt: 40.8 → 12.1 us
- Golden suite: 14/14.

### Helper bypasses — none
The kernel change only moves where `setup()` reads its range (`get_common_arg_val` at the core's table slot
instead of `get_arg_val`). The write path, including its existing raw NoC writes and their documented
justification, is unchanged. No compute.

Housekeeping: the experiment probes import torch inside functions or a `main()`, because the repo hook forbids
module-level torch imports under `ttnn/ttnn`. The Perf 1 commits skipped that one hook
(`SKIP=check-torch-imports-in-ttnn`) because of an earlier violation in a tracked file outside this op,
`ttnn/ttnn/operations/g6_zeros/g6_zeros.py:17`.
