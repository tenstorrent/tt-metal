# Verification Report: aten_batch_norm

Phase 0 (regime `eval_outer_stream`): eval, bfloat16 x and parameters, weight and bias, channels outer (rank >= 4),
tile-aligned and non-aligned planes. Verified on Blackhole p150b (chip 5), 2026-12-05.

## Code Review

The Phase 0 build is clean: the design is realized as specified, every block knob is a module constant read at call
time and flows into the kernels as one CT argument, and every CB size and loop trip count is derived from it. Review
items, every one fixed in place or with a stated disposition:

| # | Finding | Disposition |
|---|---------|-------------|
| 1 | Writer restated the save scratch page count as the literal `2` twice (`cb_reserve_back(cb_save_tiles, 2)`, `async_write_zeros(..., 2 * save_page_bytes)`), next to the host's `SAVE_SCRATCH_PAGES = 2` | **Fixed**: `bn::SAVE_SCRATCH_PAGES` in `channel_window.hpp` (the header that already mirrors the CB slots and `NUM_MASK_CLASSES`), used by the writer; host constants annotated as the mirrors. Mechanism constants (number of padding classes, number of save outputs), not block knobs. |
| 2 | No precision baseline test | **Added** `tests/ttnn/unit_tests/operations/aten_batch_norm/test_aten_batch_norm_precision_baseline.py` (5 shapes, results below). |
| 3 | Kernel files named `aten_batch_norm_{reader,compute,writer}.cpp` instead of the design's `reader_bn.cpp` / `compute_bn_eval_outer.cpp` / `writer_bn.cpp` | Advisory only (naming); no change. Later regimes should add their compute variants next to these. |
| 4 | Compute walks each block in (channel, class) runs with one `eltwise_chain` (init + reconfig) per run. At 56×56, 14×14 and 7×7 planes every tile is its own run (2×2, 1×1 tiles per plane: each tile a different class or channel), so the chain setup and the mask-tile copy are paid per tile. Within the design's bound ("at most once per (channel, class) run"; once per block is the lamp L4 target) but measured on the critical path (ablation below) | Not a contract violation; it is the first perf refinement (**Refinement 3**, lamp L4). Needs a compute restructure (custom block op with hoisted inits, or one fused SFPU pass), beyond a verification fix. |
| 5 | `cb_save_mean_values`, `cb_save_invstd_values`, `cb_save_tiles` (40 KB) are allocated on every core though only save-owner cores use them | No change: owner cores still need them, so the program's CB region top (what limits other L1 allocations) would not move; total footprint is 238 KB of 1.5 MB. Recorded in the ledger already. |

Everything else checked and found correct:

- **Prompt rules (`eval/prompts/aten_batch_norm.txt`, `## Rules`)**: one `generic_op` program per call (validate →
  allocate 3 outputs → one dispatch; no other ttnn op, no host readback; eps passed as fp32 bits only); out's,
  save_mean's and save_invstd's padding zeroed by select / writer fill (NaN padding never multiplied); running stats
  never written in eval, x / weight / bias never written (`test_inputs_untouched[eval]`); saves float32 (C,); per-core
  L1 bounded for any shape (no shape symbol in any capacity); one compile-time variant; program cache hit with another
  eps (`test_program_cache`); three new output buffers, `memory_config` placement honoured (probed with L1 outputs).
  No MUST / MUST NOT violation. Soft guidance: the prompt suggests splitting in whole channel planes "where it helps";
  the design measured the tile-granular split as strictly better balanced (rejected regime `eval_outer_plane_split`)
  — followed in spirit.
- **CB push / wait agreement** (all 9 CBs): x pushed B per block / popped per tile (total = core_tiles); out pushed per
  tile / waited and popped per block; `cb_param_rows` nominal `P·T` both sides per (save) window; table and save-value
  CBs nominal `T` (filled pages computed, the rest published uncomputed, ring-wrap rule kept); masks 3 once; save
  scratch writer-private. Window rule evaluated by the same `channel_window.hpp` functions in all three kernels; the
  compute run loop breaks at every tile where a window can open, so the reader's per-tile window scan and compute's
  per-run check agree. Lazy push rule verified (rows of a window pushed after its block's x tiles).
- **Correctness hygiene**: `TensorAccessor` everywhere, `void kernel_main()`, `api/dataflow/dataflow_api.h` includes,
  64-B-aligned partial x reads (face boundaries) and 64-B parameter slots (Blackhole DRAM read alignment), mask is a
  select (`Mask` LLK: `v == 0 → 0`).
- **Helper usage**: all compute is `eltwise_chain` (table, save values, affine); the only raw API is
  `read_tile_value` (no helper moves an L1 scalar into MATH; design's rejected-helper table holds). Dataflow uses
  `fill_l1_range` and `Noc::async_write_zeros`; no multicast / semaphore code to migrate to the `Mcast` helper.
- **Broadcast**: scalars by value (SFPU `MulUnary` / `AddUnary` runtime params), no CB filled with repeated data.
- **Extra probes** (`scripts/tt-probe.sh --dev`, all PASS against the acceptance test's full contract check): C = 1
  (single tile, multi-plane, N = 64), x and outputs in L1, outputs only in L1, C = 3000 on 1 core (streaming
  windows past `window_channels_max`), C = 3000 on 3 cores with `TABLE_TILES_MAX = 2`, `BLOCK_TILES_MAX = 7`, rank 5
  (2, 64, 16, 56, 56), H-only / W-only ragged, 17×17, W = 1, depth 3 with B = 8, B = 32, `READ_VALID_ROWS=False` at 7×7.

### Design conformance

| Dimension | Verdict |
|-----------|---------|
| Algorithm | as designed: per-core fp32 scale/shift table from row-0 parameter chunks (`rsqrt(rv + eps)·w`, `b − rm·scale`), affine `x·scale + shift` in fp32 DEST, mask select, rounded once at pack; saves `float32(rm)`, `rsqrt(rv + eps)` |
| Pipeline topology | as designed: reader NCRISC/NoC0 (params, masks, x), compute (table, saves, affine), writer BRISC/NoC1 (saves, out) |
| Work distribution | fills the machine: `num_cores = min(110, ceil(total_tiles / 16))` row-major, contiguous tile-granular runs ±1 tile (all 110 cores on every ResNet b16 shape); reader one barrier + one push per block, writer one barrier + one pop per block; x and out CBs 2 blocks deep |
| Inter-core communication | none (as designed; parameter multicast is the deferred row `eval_outer_param_mcast`) |
| Blocking-model fidelity | knobs `BLOCK_TILES_MAX`, `MIN_BLOCKS_PER_CORE`, `X_CB_DEPTH`, `OUT_CB_DEPTH`, `MIN_TILES_PER_CORE`, `MAX_CORES`, `TABLE_TILES_MAX`, `READ_VALID_ROWS` are module constants read at call time (acceptance `test_regime_pinned` monkeypatches them); `block_tiles` and `table_tiles` defined once on the host and passed as CT args to all three kernels; no CB scales with a tensor dimension. Expression: reader and writer handshake per block; compute handshakes per tile on x/out (the design's streaming policy) with block-level synchronization against reader and writer — the only expression gap is the per-run chain setup (item 4 above, Refinement 3). |

## Registry Conformance

- `INPUT_TAGGERS` (`tag_channel_dim`, `tag_alignment`, both `(inputs, axes)`, verbatim from the prompt), `SUPPORTED`
  (every axis the kernel gates on: mode, dtype, param_dtype, layout, affine, channel_dim, alignment), `EXCLUSIONS = []`,
  `validate()` (ValueError contract checks → tag → SUPPORTED → `UnsupportedAxisValue` → EXCLUSIONS → `ExcludedCell`)
  present and wired; the entry point calls `validate()` first. The op file declares no `INVALID`.
- No XPASS evidence, so no SUPPORTED auto-fix.
- **INVALID audit** (`eval/golden_tests/aten_batch_norm/feature_spec.py`):
  - `{"dtype": float32, "param_dtype": bfloat16}` couples two tensors (x and the parameters), but it is a documented
    contract rule (torch refuses the call; `validate()` raises ValueError, test_invalid_call covers it), i.e. the call
    is outside the universe, not a kernel gap. Acceptable.
  - The six `"none"`-sentinel entries are the absent-parameter canonicalization, coupled both ways (any parameter ⇒ a
    real param_dtype; `train_no_stats` + affine `none` ⇒ only `"none"`): the sanctioned canonicalization exception.
  - bf8b + ROW_MAJOR: not applicable (TARGET has neither bfloat8_b nor ROW_MAJOR).
  - No `INVALID_FOR_ARCH`. No entry encodes a "not supported yet" kernel gap.

## L1 Ledger Audit

- **Currency**: the ledger's 9 rows match the 9 declared CBs (indices 0-8; `cb_pad_masks` only for non_aligned
  inputs); every size expression matches the descriptor (`X_CB_DEPTH·B`, `OUT_CB_DEPTH·B`, `P·T`, `T` ×4,
  `NUM_MASK_CLASSES`, `SAVE_SCRATCH_PAGES`; page sizes from the dtypes).
- **Capacity vs live set**: no over-capacity without a reason. `cb_param_rows` (`P·T`) and the four `T`-page fp32 CBs
  usually hold one filled page per parameter (a ResNet window covers ≤ 11 parameter pages = 22 slots of 32 per bf16
  staging page), but their capacity spans the `C-window` axis through the window knob `T`, which the full-table path
  fills (up to `window_channels_max` = 2048 bf16 channels); compute packs only the filled pages. No under-capacity:
  x/out span `t` through `B`, the tables span `C-window` through `T`, nothing spans an axis it does not scale with.
- **Page format vs DEST** (`fp32_dest_acc_en = True`): 16-bit pages only at the input / output ABI (x, out,
  parameters) and for the 0/1 mask (exact, only compared to zero); fp32 pages for the scale/shift table (multiplies
  every tile of its channel) and the saves (float32 output ABI). No over (no fp32 page behind a 16-bit DEST), no under
  (no 16-bit page carrying an fp32 accumulation).
- **Disjoint lifetimes**: every pair justified in the ledger (rows vs tables: same chain; save values vs tables:
  concurrently live on owner cores, different consumer; save scratch vs out tiles: single-producer rule). None blank.
- **Bounds / closed form**: every capacity symbol (`B`, depths, `T`, `P`, tile bytes) bounded with its predicate;
  `C`, `N`, `plane_tiles` appear in no capacity. Closed-form total present.
- **Data-movement budget**: present and consistent with the code (x read once — whole tiles inside, valid face rows
  for edge tiles; out written once, whole tiles; parameters row-0 chunks once per core per window; saves once; no
  cross-core traffic). The cheaper-traffic split (parameter multicast) is a deferred regime row with a positive reason
  (≤ 0.5 % of the call's DRAM bytes, plus a grid rendezvous before the first table build).
- **Block-size defaults**: the grid default holds (work spread over the whole grid). The block is **not** the coarsest
  that fits (B = 16 vs a 148-298-tile run, which would fit at depth 2 up to ~160 tiles): the design departs on the
  overlap lamp with the catalog's `double_buffer` / `trid_double_issue` measurements as the reason, not an on-op sweep.
  The on-op `BLOCK_TILES_MAX × depth` sweep is owed and is folded into **Refinement 3** (which touches the same
  buffers). Probes at B = 32 with `MIN_BLOCKS_PER_CORE = 1` and at B = 8 with depth 3 are correct.
- **Per-core footprint**: `X_CB_DEPTH·B·x_tile + OUT_CB_DEPTH·B·out_tile + P·T·param_tile + 2·T·4096 [+ 3·2048] +
  2·T·4096 + 2·4096` = 243 712 B (238 KB) at Phase 0 defaults, non_aligned. Terms scaling with `B` and depth: x/out
  (128 KB); with `T`: rows, tables, save values (96 KB); constant: masks, scratch (14 KB).
- **Folded findings**: on-op block/depth sweep → Refinement 3. Save CBs on non-owner cores → no action (item 5).

## Precision Baseline

`test_aten_batch_norm_precision_baseline.py`; inputs per feature_spec ("Inputs", seed 0, NaN in x's / weight's /
bias's padding, 2^20 in the running stats'). out against torch float64 **unrounded** (the error includes the final
bf16 rounding); ULP p99 against the bf16-rounded reference; ratio r = got / true over |true| ≥ 0.05·std.

| Shape | Output | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | ULP p99 | ratio p5 / median / p95 |
|-------|--------|-----|-------------|--------------|------------------|---------|-------------------------|
| (2, 64, 56, 56) | out | 0.999999 | 0.0156 | 1.23e-3 | 0.00165 | 0 | 0.99737 / 0.99998 / 1.00262 |
| (2, 64, 128, 128) aligned | out | 0.999999 | 0.0156 | 1.37e-3 | 0.00166 | 0 | 0.99737 / 0.99999 / 1.00260 |
| (16, 256, 56, 56) | out | 0.999999 | 0.0186 | 1.26e-3 | 0.00166 | 0 | 0.99737 / 1.00000 / 1.00262 |
| (16, 2048, 7, 7) | out | 0.999999 | 0.0156 | 1.28e-3 | 0.00166 | 0 | 0.99737 / 1.00000 / 1.00263 |
| (8, 112, 14, 14) small_var, eps 1e-3 | out | 0.999999 | 0.0155 | 1.07e-3 | 0.00165 | 0 | 0.99744 / 1.00000 / 1.00260 |
| all five | save_mean | 1.000000 | 0 | 0 | 0 | 0 | exact |
| all five | save_invstd | 1.000000 | ≤ 1.4e-7 (2.0e-6 at small_var, values ≈ 26) | ≤ 5.8e-7 | 0.00000 | 1 | 1.00000 |

**Assessment**: out is the correctly rounded bf16 result for ≥ 99 % of elements (ULP p99 = 0); the residual error is
the final bf16 rounding alone (max abs = 1 bf16 ULP at |out| ≈ 2-4). The ratio clusters symmetrically around 1.000 with
a ±0.26 % spread (bf16 half-ULP), so there is no scale/structural error. save_mean is exact, save_invstd within 1 fp32
ULP (exact `Rsqrt`).

**Recommended tolerances**: defaults hold — bf16 with fp32 DEST PCC ≥ 0.995, relative RMS ≤ 0.04
(`eval/metrics.py` DEFAULT_TOLERANCES); measured margin ≈ 25× on RMS.

## Verifier CLI Summary

Golden run: `eval/eval_test_runner.sh eval/golden_tests/aten_batch_norm/ /tmp/bn_verify/golden_final`, then
`python3 -m eval.verify_supported ... --output .../verifier_report.json` (copy committed next to this report).

- supported_pass: 12
- xfail_expected: 22 (every one mapped to a refinement below)
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1 — `test_regression.py::test_invalid_call_raises_value_error`. **Harness issue, not the op**: under
  `eval_test_runner.sh` the per-test L1 capture (`eval/l1_profiling.py`, `EVAL_CAPTURE_L1=1`) raises
  `L1ProfilingError: peak_total=0` because this test, by design, makes only invalid calls (every one raises
  ValueError before any program or L1 buffer exists; its inputs live in DRAM). The test itself passes: the golden
  suite under `scripts/run_safe_pytest.sh --dev` is **13 passed, 22 xfailed**. Every op with such a contract test
  (aten_cat, aten_compare, aten_gather, aten_pool, …) hits the same capture rule; the fix belongs in the harness
  (skip the positive-peak assertion when the graded op never dispatched).

Acceptance (`tests/ttnn/unit_tests/operations/aten_batch_norm/`, `--dev`): 19 passed, 22 xfailed.

`xfail_expected` → refinement map (golden): R1 — resnet50_layer3_bn1_f32, resnet50_layer2_bn1_mixed,
inception_affine_none, weight_only, bias_only, mobilenetv3_eps; R2 — train_resnet50_layer1, train_f32_28,
cyclegan_instance_norm, instance_norm_affine, train_bn3d_eps, train_mixed, test_dead_channels[train],
test_shifted_channels[train], test_inputs_untouched[train]; R4 — bnneck_bn1d, pointnet_bn1d, mlp_train_batch4,
seq_train_bn1d, mlp_train_aligned, test_dead_channels[train_no_stats_bn1d],
test_shifted_channels[train_no_stats_bn1d]. (6 + 9 + 7 = 22.)

`TARGET − SUPPORTED` → refinement: dtype float32 → R1; param_dtype float32 → R1; affine weight / bias / none → R1;
mode train / train_no_stats → R2; param_dtype `"none"` → R2 (needs affine `none` from R1 and `train_no_stats`);
channel_dim last / second_last → R4. layout and alignment are complete. No documented omissions.

## Device performance (Phase 0, reproduced)

Device kernel duration, p150b, one fresh-cache run (`test_aten_batch_norm_perf.py` under `--profile`), us:

| x shape | tiles | aten_batch_norm | ttnn.clone(x) | whole-tile floor | valid-row floor | prompt target |
|---------|-------|-----------------|---------------|------------------|-----------------|---------------|
| (16, 256, 56, 56) | 16384 | 181.6 | 167.5 | 131-150 | — | ≤ 196 ✓ |
| (16, 1024, 14, 14) | 16384 | 147.7 | 163.8 | 131-150 | 80-92 | ≤ 196 ✓ |
| (16, 2048, 7, 7) | 32768 | 278.8 | 330.1 | 262-301 | 145-167 | ≤ 391 ✓ |
| (16, 64, 112, 112) | 16384 | 170.9 | 166.5 | 131-150 | — | ≤ 196 ✓ |
| (1, 64, 112, 112) | 1024 | 21.8 (64 cores) | 12.2 | 8.2-9.4 | — | — |
| (1, 2048, 7, 7) | 2048 | 22.2 | 22.6 | 16.4-18.8 | — | — |

Matches the implementer's numbers within 1-3 %. The implementer's compute-skip ablation (changelog) puts compute on
the critical path on all four b16 shapes (158.9 / 108.6 / 212.5 / 149.4 us without compute), which is Refinement 3's
region. Batch 1 at 112×112 runs at 1.8× the clone (per-core prologue on 16-tile runs): Refinement 6.

## Recommendations

- **Queue order** follows the op prompt's own refinement order (R1 inference inputs → R2 training → R3 BatchNorm1d
  layouts; feature_spec labels every case with it), with the perf slots on the 2:1 cadence. Reasons it also holds on
  the merits, against the generic hardest-first ranking: the training refinement's numerical gates are float32 / mixed
  (5 of its 6 golden cases and test_shifted_channels[train]); training's hard part (variance under cancellation,
  float32 `x − mean`) can only be validated once float32 exists, so R1 first gives the structural refinement its full
  test surface instead of three bf16 items; param_dtype `"none"` needs affine `none` (R1) and `train_no_stats` (R2);
  R1's work (dtype-driven CB formats, optional-parameter staging and table chain) is reused, not reworked, by R2's new
  regime kernels. The rowcol refinement comes after training because of the SUPPORTED rectangle (it must then carry
  both modes).
- **No perf case is `attention:`-flagged** in LOOSE_CASES; the prompt's `## Performance` section names the four
  ResNet-50 b16 eval shapes as the perf path, and they are already inside SUPPORTED, so no generality unlock is owed
  to perf 1.
- Keep eval-outer bf16 as the protected path: every later refinement must re-measure the four b16 shapes (prompt rule
  "adding or speeding up one MUST NOT slow down the others").
- Harness: the L1-capture rule in `eval/l1_profiling.py` should not fail tests that never dispatch (see above).
- Rowcol (R4) shapes are small (BNNeck (16, 2048) = 64 tiles, PointNet (8, 64, 1000) f32 = 512 tiles); no perf phase
  is filed for them until a measured gap appears.
