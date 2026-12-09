# Changelog: gen_repeat

## Phase 0 — Core Implementation
- **Date**: 2026-11-26
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier).
  - Regime 1, `column_split_row_broadcast`: one data-movement kernel per core.
  - Each kernel loads the row-0 faces of its x tiles into the out-tile slots, replicates row 0 in
    place by NoC loopback, and writes each out page once.
  - Out tile columns are split over `min(Wt, grid)` cores.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[h_non_aligned]. Contract: x `(1,1,1,W)`, `W % 32 == 0`, reps `[1,1,R,1]`, `1 <= R < 32`, DRAM interleaved.
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0.0, mean_abs_err=0.0, rel_rms=0.0, max ULP=0, got/true ratio exactly 1.0. Measured on 4 shapes (W/R = 256/16, 64/17, 96/31, 9600/5) via `test_gen_repeat_precision_baseline.py`.
- **Golden suite at Phase 0**: 5 / 6 registry cells passing (`verifier_report.json`), plus 3 / 3 regression cases.
  - The one `supported_fail`, `poisoned_padding_nan`, is a golden-harness precondition failure:
    `ttnn.fill_implicit_tile_padding(x, nan)` lands +inf (`0x7F80`), and the case fails before the
    op runs.
  - The op is bit-exact with NaN-payload padding in the acceptance test.
- **Device time (incidental, golden rows)**: p1 ~1.76 µs on 8 cores, one program, 2048 B L1 per core.
- **Issues encountered**:
  - Verifier fixes:
    - The kernel's face-row stride now reuses CT `row0_faces_bytes` instead of re-deriving it (DRY).
    - The final write barrier is zoned (BB-21).
    - The host L1 NoC alignment comes from `ttnn.get_l1_alignment()`.
    - The acceptance NaN-padding cases are poisoned through a same-buffer `(1,1,32,W)` view instead
      of `fill_implicit_tile_padding`.
    - The ledger's page-size source is corrected.
  - Host environment: `/opt/openmpi-v5.0.7-ulfm` (the `libtt_metal.so` RUNPATH) is missing, so
    `import ttnn` fails on `MPIX_Comm_shrink`. Device runs used an uncommitted LD_PRELOAD stub
    (`generated/mpix_stub/`).
  - The refinement queue is empty. TARGET == SUPPORTED, and the only perf-flagged case (8 tiles)
    is below the perf-rules 32-tile floor.
- **Tests added**: `test_gen_repeat.py` (acceptance, 34 cases), `test_gen_repeat_debug.py`, `test_gen_repeat_precision_baseline.py`.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_repeat` now takes every call form ttnn.repeat takes (same positional and keyword arguments). The generated entry point is kept as `_gen_repeat_strict`; the public `gen_repeat` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `repeat` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 1 — gen_repeat answers every ttnn.repeat call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - The public `gen_repeat` is the strict entry point; `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.repeat` call are gone. Call forms: `reps` as list / tuple / `ttnn.Shape` (positional or `repeat_dims=`), shorter reps padded with leading 1s, longer reps adding leading dims, `memory_config=` (interleaved DRAM / L1), `optional_output_tensor=`.
  - Returns as native: a 0 in the out shape allocates the empty out with no program; all-ones reps with x's placement return x itself (same rank) or `ttnn.view` of its buffer (more dims); everything else is one program.
  - SUPPORTED: dtype bfloat16 / float32 / int32 / uint32 / uint16 / bfloat8_b (TILE only), layout TILE / ROW_MAJOR, alignment tile_aligned / h_non_aligned / w_non_aligned; any rank; interleaved DRAM or L1.
  - Regimes (`select_regime`): **column_split_row_broadcast** (reused, Phase 0 kernel; now also outer reps and a W repeat of a tile-aligned row, x col = out col mod Wt); **page_replicate** (new reader + writer: TILE whose repeated dims keep whole tiles, every ROW_MAJOR call; units (x page, repetition) split x-page-major, each x page read once per core, written to every out page that repeats it via odometers; ROW_MAJOR sticks widened in L1 by NoC loopback or RISC copy); **tile_gather** (new: TILE with a repeated H/W that carries tile padding; element gather from <= 3x3 x tiles, bfloat8_b shared-exponent blocks rebuilt (max exponent, mantissas shifted — exact whenever a block's sources share one exponent); few out tiles are split into up to 4 row bands over cores, knob `MAX_GATHER_ROW_PARTS`).
  - Knobs added (single source in the descriptor): `PAGE_BUFFER_DEPTH = 2`, `MAX_PAGE_BLOCK = 8`, `MAX_GATHER_ROW_PARTS = 4`.
  - Golden suite (submodule tt_ops_code_gen): conftest fallback fixture removed; TARGET widened to the docstring dtypes/layouts and all alignments; INPUTS + 5 call forms of ttnn's tests; INVALID bfloat8_b x ROW_MAJOR; helpers grade every dtype bit-exact (bfloat8_b against the quantized upload, inputs with one exponent).
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every shape tested: golden 6 INPUTS x 11 dtype/layout cells, `test_gen_repeat_ttnn_calls.py` (every call form of ttnn's tests, compared with ttnn.repeat incl. padded shape, memory config and buffer sharing).
- Golden test progress: 74/74 passing (6 skipped: INVALID bfloat8_b x ROW_MAJOR); previously failing `poisoned_padding_nan` now passes.
- ttnn's own tests with the shim (`-p tests.ttnn.unit_tests.operations.gen_repeat.gen_repeat_shim_plugin`): data_movement/test_repeat.py + sdpa/test_mla_prefill_v_embedding_space.py 169 passed / 294 skipped (ttnn's own skips), 614 ttnn.repeat calls answered by gen_repeat, 0 refused; docs_examples repeat calls 4/4.
- A/B vs stock (device kernel ns, real-time profiler, probe_006): p1 1.74 µs vs 10.9 µs (0.16x, production case, no regression vs Phase 0's 1.76 µs); (1,1,1,9600)x16 5.6 vs 20.9 µs; (1,1,256,384)x[64,1,1,1] TILE 46.9 vs 60.6 µs, ROW_MAJOR 47.1 vs 61.2 µs; MLA (1,1,256,512)x16 15.9 vs 20.3 µs, bfp8 (1,1,1024,512)x16 34.9 vs 41.7 µs; (4,16,3,1)x[4,3,2,1] RM 3.7 vs 14.0 µs; (1,1,30,30)x[1,2,1,2] TILE 7.6 vs 8.7 µs. Ties: (2,3)x[4,3,2,1] int32 RM 1.29 vs 1.32 µs, (1,1,256,384)x[1,1,1,4] RM 4.28 vs 4.36 µs, (1,)x[2048] fp32 RM 16.5 vs 17.7 µs (one RISC widens 2048 4-byte elements). Loses: (1,1,256,30)x[1,1,1,8] TILE gather 21.5 vs 20.1 µs (1.07x; RISC element gather, 64 out tiles on 64 cores — not a production scenario).
- Issues encountered: Tracy is not built here (`--profile` fails), so the A/B uses the real-time profiler callback (probe_006). Out of scope / not supported: sharded input or output (ttnn's nightly `test_universal_input_tm_repeat.py` uses them; ttnn's unit tests do not), bfloat4_b. tile_gather is RISC-bound (~11 cycles per element L1 access); next lever would be NoC-copying 16B-aligned runs, or untilize → widen → tilize in compute.
- Tests added: `test_gen_repeat_ttnn_calls.py` (replays ttnn's call forms vs ttnn.repeat), `test_gen_repeat_perf_ab.py` (A/B harness), `gen_repeat_shim_plugin.py` (the counting shim), `test_gen_repeat.py` beyond-Phase-0 cases; probes 004–006.

## No native ttnn op is called any more (2026-12-04)
- **Date**: 2026-12-04
- **What was done**: the view `ttnn.view` returned for reps of all 1 that adds dimensions is now the metadata view of the binding.
  - Needs the tt-metal change of `outside.patch` (binds the existing `tt::tt_metal::view` as `ttnn._ttnn.tensor.experimental_tensor_view`; the library's setup applies it). On a ttnn build without the binding the op refuses the call with a RuntimeError that names it, it does not call ttnn.
- **Tests**: unit suite unchanged and passing; ttnn's own tests that reach the op pass with the op switched in and the fallback off (the ones that pin ttnn's own program-cache routing aside).
