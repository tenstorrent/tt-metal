# Verification Report: aten_cat

Blackhole p150b (11×10 compute grid). Final golden run: `/tmp/aten_cat_verify/golden1/` (CLI output copied to
`verifier_report.json` in this directory).

## Code Review

The implementation matches `op_design.md` (regime `tile_runs`, data-movement only, one `generic_op` per call). The
review found **one drift** (SUPPORTED under-claimed what the kernels do), **one coverage gap**, and **two stale
artifacts**. All were fixed in place:

| # | Finding | Fix |
|---|---------|-----|
| 1 | **SUPPORTED under-claimed by seven axis values.** Phase 0 already built the h / w host run mapping, the N-input common-RT table (one input = a copy), `mask_padding_block` (zeroed padding across dim) and dtype-generic byte sizes. Only validate() kept those cells out. A scoping probe widened validate() in-process and ran every tile-aligned-dim golden cell × 3 dtypes plus three regression items × 3 dtypes through `run_aten_cat`: **54/54 bit-exact, padding zero**. That includes special values, stale output DRAM and per-input padding fills. | Promoted `dtype` += float32, int32; `cat_dim` += h, w; `n_inputs` += many, one; `alignment` += non_aligned. No kernel change. The golden run shows 23 supported_pass and 0 in every loud category. `dim_alignment` stays `[tile_aligned]`: regime `assemble` is not built. |
| 2 | **No test put a masked tile in a core's 2nd+ block.** That is the CB write pointer past its first ring lap, where the mask's offsets are write-pointer-relative (`Noc::async_write_zeros` on a `CircularBuffer` is based at `get_write_ptr()`, `noc.h:797`). Every masked case gave each core one block. | Added `multi_block_mask_w` (2048 tiles, 15 valid rows each) and `multi_block_mask_outer` (1200 tiles, rows 15 + cols 18) to `test_aten_cat_debug.py`. Both are bit-exact with zero padding under `--dev` (NoC sanitizer on). |
| 3 | The `test_aten_cat_debug.py` docstring claimed its cells were "beyond SUPPORTED". | Docstring rewritten: these are kernel-level geometry tests, and their cells are now in SUPPORTED. |
| 4 | `l1_ledger.md`: the `cb_staging_tiles` row did not say the CB is not allocated yet. The `cb_output_tiles` row had no reason why capacity exceeds the live set on small-assignment cores. | Both rows annotated (see L1 Ledger Audit). `op_design.md` → Regimes got a status note mapping the design's R-numbers to this queue. |

Reviewed and found correct (no change):

- **Prompt Rules (MUST).** Every MUST is met by the current paths:
  - One program per call: a single `ttnn.generic_op`. No other ttnn op is called from Python.
  - Bit-exact: there is no compute kernel, so nothing passes the unpacker / packer. Checked bitwise by the golden `check_exact`, including NaN payloads, -0.0 and subnormals.
  - Output tile padding is zeros: `mask_padding_block` is compiled in exactly when `alignment == non_aligned`.
  - Always a new buffer, empty inputs skipped.
  - Program-cache hit reads the new tensors: `test_program_cache_hit_reads_new_tensors` and golden `test_single_input` setup.
  - No along-dim sizes in CT args: CT args are `[cb, BLOCK_TILES, tile_bytes, elem_bytes, mask_padding, TensorAccessorArgs]` only.
  - "Keep `dim_alignment non_aligned` its own program variant" re-arms with Refinement 1 and is carried there as a Done-when.
- **Registry conformance.**
  - `INPUT_TAGGERS` is verbatim from the prompt, every tagger takes `(inputs, axes)`, declared in order (`cat_dim` before the two alignment taggers that read it).
  - SUPPORTED has an entry for every TARGET axis. EXCLUSIONS is empty.
  - validate() order: contract ValueErrors in the design order, then SUPPORTED (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`), then the shared-accessor buffer-type cap (`UnsupportedAxisValue`). The entry point calls validate() first.
  - The op file declares **no** `INVALID`.
- **Design conformance.**
  - Algorithm and topology match: reader NCRISC/NoC0 → `cb_output_tiles` → writer BRISC/NoC1, no compute kernel.
  - Work split: the folded `out_page` axis in contiguous ±1-tile ranges over the **full** grid, row-wise (`grid_to_cores(..., True)` and `num_cores_to_corerangeset(..., True)` agree).
  - **Both** dataflow halves are batched: the reader does one `cb_reserve_back` / one read barrier per block; the writer does one `cb_wait_front` / one `noc_async_writes_flushed` per block and one barrier per kernel. CB depth is 2 blocks, so reads of block i+1 overlap writes of block i.
- **Blocking-model fidelity.**
  - `BLOCK_TILES`, `CB_DEPTH_BLOCKS` and `MIN_TILES_PER_CORE` are each defined once in `aten_cat_program_descriptor.py`. `BLOCK_TILES` reaches the reader and writer as the same CT arg.
  - The CB capacity is `CB_DEPTH_BLOCKS × BLOCK_TILES × tile_bytes`: no op dimension, no duplicate literal.
  - Expression check: reader, writer and mask are block-scoped (per-tile loops sit inside one reserve / barrier / push). No per-unit handshake on either side.
  - The ragged last block pushes / pops the nominal `block_tiles` (ring-wrap invariant).
- **Helper usage.**
  - No kernel-lib helper gathers interleaved pages into a CB or stores CB pages to interleaved pages (`ttnn/cpp/ttnn/kernel_lib/` checked), so the raw page APIs are the block bodies, as the design records.
  - The mask uses `Noc::async_write_zeros` and `dataflow_kernel_lib::fill_l1_range`.
  - TensorAccessor (not `InterleavedAddrGen`), `void kernel_main()`, `api/dataflow/...` includes.
  - CB push count = wait count (nominal `block_tiles` on both sides).
- **Not changed (noted).** `kernels/aten_cat_compute.cpp` is a documented, never-dispatched placeholder. The implementer kept it for the deliverable list; it is harmless.

## Registry Conformance

- `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `validate()` are present and correctly wired. No `INVALID` in the op file.
- **Auto-fix applied:** SUPPORTED promoted as in Code Review #1. The evidence is the scoping probe (54/54), confirmed by the golden run: Phase 0 had 4 supported_pass / 38 xfail; after the fix there are 23 supported_pass / 19 xfail, with xpass_drift = supported_fail = xfail_wrong_mode = 0. All 19 remaining xfails are `dim_alignment = non_aligned` (11 along h, 8 along w).
- **INVALID audit** (`eval/golden_tests/aten_cat/feature_spec.py`): `INVALID = []`. This is correct:
  - No structurally impossible cell exists in TARGET.
  - The canonical bf8b + ROW_MAJOR entry does not apply: TARGET has neither bfloat8_b nor ROW_MAJOR.
  - The one impossible tag combination (outer × dim non_aligned) never arises from a real shape.
  - Not a norm-like op, so no weight canonicalization applies.

## L1 Ledger Audit

- **Ledger currency.** The one allocated CB (`cb_output_tiles`, index 0, `CB_DEPTH_BLOCKS · BLOCK_TILES · tile_bytes`) matches the descriptor. The `cb_staging_tiles` row is a planned CB for `assemble`; it is now marked "planned, not allocated".
- **Capacity vs live set.**
  - *Over:* on a core whose assignment is < 2 × `BLOCK_TILES` (every core of a ≤ 880-tile cat on 110 cores) part of the capacity is idle. This is justified and now stated in the row: the CB size must be shape-independent so one program serves every size along dim (program-cache contract). Fixed in place (annotation).
  - *Under:* the axis accounting is correct. The CB spans `out_page` (block × depth) and streams over group / cat / inner. The in-tile axes span the page.
- **Page format vs DEST.** Not applicable. There is no compute kernel; pages are the tensor dtype, a dataflow-only payload.
- **Disjoint lifetimes.** Only one allocated CB. The planned staging CB is justified as concurrent with the output slots.
- **Bounds / closed form.**
  - Total = `CB_DEPTH_BLOCKS · BLOCK_TILES · tile_bytes`: 32 KiB bf16, 64 KiB fp32/int32. `assemble` adds `STAGING_SOURCES_PER_TILE · BLOCK_TILES · tile_bytes`.
  - Every term scales with `BLOCK_TILES` and `tile_bytes` only. No op dimension appears anywhere.
- **Data-movement budget.**
  - Present and consistent with the code: each kept input crosses DRAM once per occurrence, each output tile once, no cross-core traffic.
  - The cheapest-traffic split (contiguous output-page ranges) is the implemented one.
  - `assemble_sliding` is a deferred regime row with a positive reason (5 tiles total over three regression items, 0 on perf shapes).
- **Block-size defaults.** Interleaved: the full grid first (`MIN_TILES_PER_CORE = 1`). Then `BLOCK_TILES = 8` rather than the whole assignment. The implementer's knob sweep justified this by measurement: B ∈ {4, 8, 16} and (4, depth 3) all fell within ±4 %, with no setting winning on every shape.
- **Per-core footprint.** `2 · 8 · tile_bytes` = 32 / 64 KiB, more than 10× headroom.

No ledger finding needs a refinement.

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_cat/test_aten_cat_precision_baseline.py`: 12 items (4 shapes × 3 dtypes), finite random data. `comp_pcc` / `comp_allclose` from `models.common.utility_functions`. Relative RMS = RMS error / reference std. ULP = bit-pattern distance.

| Shape (output) | Path | dtype | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio (median, p5..p95) |
|---|---|---|---|---|---|---|---|---|
| (1,2,32,32) | outer, mask off | bf16 / f32 / i32 | 1.0 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |
| (1,16,128,128) rotary_q | w, mask off | bf16 / f32 / i32 | 1.0 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |
| (1,16,15,128) | w, mask on (15 valid rows) | bf16 / f32 / i32 | 1.0 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |
| (1,8,1152,128) kv_append_chunk | h, mask off | bf16 / f32 / i32 | 1.0 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |

**Assessment:** bit-exact. No scale signature: the ratio is exactly 1.0 everywhere, and there is no rounding spread. The special-value bit checks (NaN payloads, ±inf, -0.0, subnormals, int32 extremes) are carried by the golden `check_exact` (`test_special_values[bfloat16-outer]`, plus every golden cell's 1/16 specials), all passing.

**Recommended tolerances:** exact. `helpers.check_exact` is a bitwise gate (a bfloat16 NaN matches any NaN), with no PCC / RMS tolerance.

## Perf Baseline (device kernel duration, public entry point, 5 calls each, 110 cores unless noted)

| Shape | Tiles | aten_cat (µs) | clone same run (µs) | Floor 446–512 GB/s (µs) | Prompt gate |
|---|---|---|---|---|---|
| rotary_q (1,16,128,64)×2, −1 | 256 | 2.93–3.13 | 3.58 | 2.05–2.35 | ≤ 3.05: met on median, **no margin** (1 of 5 samples above) |
| rotary_k (1,8,128,64)×2, −1 | 128 | 1.78–1.86 | 2.13 | 1.02–1.18 | report only (stock 2.28) |
| kv_append_chunk, −2 | 1152 | 11.44–11.82 | 12.82 | 9.22–10.58 | ≤ 13.15 met; stretch 12.2 met |
| kv_first_update (one input) | 128 | 1.87–1.98 | 2.15 | 1.02–1.18 | report only |
| unet_skip | 1920 | 19.04–20.20 | 20.33 | 15.4–17.6 | — (≈ 400 GB/s) |
| fp8_expert_stack | 256 | 2.92–3.17 | 3.40 | 2.05–2.35 | — |
| bool_mask_stack (32 cores) | 32 | 1.28–1.31 | 1.15 | — | ≤ 32 tiles: not measured for perf |

The 128–256-tile cats run 1–3 tiles per core: one block per core, read-all → barrier → write-all. They sit 1.3–1.8× above the floor. This is fixed-cost and latency bound, not bandwidth bound, so there is headroom (Refinement 4). The 1–2 k-tile cats run at ≈ 400–410 GB/s, within 1.08–1.28× of the floor.

## Verifier CLI Summary

- supported_pass: 23
- xfail_expected: 19 (all `dim_alignment = non_aligned`; Refinements 1 and 2)
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1, `test_regression.py::test_invalid_call_raises_value_error`. This is a **harness artifact**, see below.

**Harness artifact:** `eval_test_runner.sh` sets `EVAL_CAPTURE_L1=1`. `eval/l1_profiling.py:capture_for_item` then raises `L1ProfilingError: peak_total=0` for any passing test that allocates no L1. This contract test only builds DRAM tensors and expects every call to raise `ValueError` before any dispatch, so no op can produce a positive L1 peak there. The runner therefore reports `FAILED=1`. The verifier CLI files it under `no_axes_found`, which is not a loud category. The test **passes** under `scripts/run_safe_pytest.sh --dev` (all ten malformed calls raise `ValueError`). This needs a harness exemption (e.g. skip the positive-peak assertion for tests that never enter `op_window()`); `eval/` is read-only to this pipeline. Until it is fixed, "golden green" for this op means: every failure other than this one item.

## Recommendations

- **Queue shape.** After the drift fix the only `TARGET − SUPPORTED` gap is `dim_alignment = non_aligned` (regime `assemble`). It is filed as two generality refinements (h, then w) and followed by perf refinements on the 2:1 cadence. That gives 2 generality refinements rather than 3–5, because the generality gap is genuinely one regime.
- **Perf-1 anchor.** No `LOOSE_CASES` entry carries an `attention:` perf flag. The perf region is free-selected as the prompt's highest-value unmet target: the decode KV append (`kv_append_decode` bf16, 56 calls per decode step, gate ≤ 2.5 µs). Refinement 1 lands its full contract (bf16, TILE, h, two, dim non_aligned, across tile_aligned; no compute config exists).
- **Guard the aligned paths.** `assemble` must stay its own program variant, selected on host from the tags. The prompt rule "whole-tile cats MUST NOT slow down for it" re-arms with Refinement 1. Re-measure rotary_q and kv_append_chunk after it lands.
- **Cross-dtype `assemble`.** SUPPORTED already holds float32 / int32, so by the rectangle rule `assemble` must be built for `elem_bytes ∈ {2, 4}` from the start. The design already makes these CT (face_row_bytes 32 / 64 B).
  - h shifts move whole face rows (always 16 B-congruent).
  - w shifts need the RISC element-copy fallback whenever the byte shift is not ≡ 0 mod 16. That is every odd bf16 shift and most 4-byte shifts (e.g. int64 `input_ids`: 14 × 4 = 56 B).
- **DRAM-bound shapes (no refinement yet).** unet_skip / kv_append_chunk run at ≈ 400–410 GB/s. The implementer saw per-core durations spanning 5.2–19.4 µs on unet_skip under an equal tile split, so the slowest cores hold the wall. Bank stagger / core placement (catalog `bank_stagger`, `noc_placement`) are the candidate levers. This is folded into Refinement 4 as a secondary target rather than its own phase, because the headroom is ≤ 1.28× of the floor and the prompt's gates there are already met.
- **No memory-pressure concerns.** Footprint is shape-independent (32–128 KiB including `assemble`).
