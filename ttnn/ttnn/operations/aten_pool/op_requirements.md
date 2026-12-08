# Operation Requirements: aten_pool

## Definition
- **Formula** (per plane `p` = x's leading dims flattened; `nd` = 2 pools (H, W), 3 pools (D, H, W)):
  - `max`: `out[p, i, j] = fold⊕ over taps (a, b) in row-major order of x[p, i·sH − pT + a·dH, j·sW − pL + b·dW]`.
    - `⊕` is torch's running max: a candidate replaces the state iff `cand > cur` or `cand` is NaN.
    - Taps outside the input are absent (−inf).
    - The index is the flat position in the input plane/volume (int32): the first maximum in row-major window order,
      or the last NaN. An all −inf window, or one with no input element, gives torch's start index.
  - `avg`: `out = (Σ real taps) / D(i, j)`, with three divisor rules:
    - `count_include_pad`: the window clipped to `[−p, n + p)`, never the ceil overhang.
    - otherwise: the real elements.
    - `divisor_override` replaces both.
  - `adaptive_avg` / `adaptive_max`: the bins `[⌊i·n/o⌋, ⌈(i+1)·n/o⌉)` per pooled dim, averaged or max-folded as above.
  - Output size per pooled dim: `o = ⌊(n + 2p − d(k − 1) − 1 + (ceil ? s − 1 : 0)) / s⌋ + 1`, minus 1 if
    `ceil ∧ (o − 1)·s ≥ n + p`.
- **PyTorch Reference**:
  ```python
  def torch_aten_pool(x, mode, nd, kernel_size=None, stride=None, padding=0, dilation=1, ceil_mode=False,
                      count_include_pad=True, divisor_override=None, output_size=None, return_indices=False):
      A = torch.ops.aten
      if mode == "max":
          f = A.max_pool2d_with_indices if nd == 2 else A.max_pool3d_with_indices
          v, i = f(x, kernel_size, stride, padding, dilation, ceil_mode)
          return (v, i.to(torch.int32)) if return_indices else v
      if mode == "avg":
          f = A.avg_pool2d if nd == 2 else A.avg_pool3d
          return f(x, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
      if mode == "adaptive_avg":
          return (A._adaptive_avg_pool2d if nd == 2 else A._adaptive_avg_pool3d)(x, output_size)
      v, i = (A.adaptive_max_pool2d if nd == 2 else A.adaptive_max_pool3d)(x, output_size)
      return (v, i.to(torch.int32)) if return_indices else v
  ```
  The graded reference is `eval/golden_tests/aten_pool/helpers.py::pytorch_aten_pool`. For bfloat16 `avg_pool3d` it is
  torch's float32 result rounded once to bfloat16.
- **Import Path**: `from ttnn.operations.aten_pool import aten_pool`
- **Function Signature**:
  ```python
  aten_pool(x: ttnn.Tensor, *, mode: str, kernel_size=None, stride=None, padding=None, dilation=None,
            ceil_mode: bool = False, count_include_pad: bool = True, divisor_override=None, output_size=None,
            return_indices: bool = False, memory_config: ttnn.MemoryConfig = None)
      -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]   # (values, int32 indices) when return_indices
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **One dispatch, no wrappers (prompt Rules)**: every refinement stays one `ttnn.generic_op` per call with the op's own kernels. The prompt forbids calling any other ttnn op from the entry point, so there is **no** tensor-manipulation-wrapper partial-tick fallback for this op. A partial tick leaves the missing cells failing or excluded instead.
> **Variant discipline (prompt Rules)**: each mode × dtype × indices × nd path is its own compile-time variant. Adding one MUST NOT slow down the others, so every refinement re-measures VGG `(1,64,128,128)` k2 (and the stem once Refinement 1 lands) and keeps them within noise.

### [x] Phase 0 — Core Implementation

- **SUPPORTED mode**: [max]
- **SUPPORTED return_indices**: [False]
- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: nd = 2d, window = inside, alignment = tile_aligned
- **Regime / variant**: `separable_gather`, variant `MAX_BF16`.
  - P1 transpose + `pack_untilize_dest`.
  - P2 strided-tilize tap gather + `BinaryMax` fold.
  - P2b transpose.
  - P3 gather + fold.
  - Reader batched under transaction ids.
- **Cores**: full grid by Work Distribution steps A/B/C (`split_work_to_cores(row_wise=True)`). VGG: 64 whole planes on
  64 cores. 1024²: 96 band × chunk blocks. Every knob is live (`test_aten_pool_knobs.py`).
- **Compute config**: `fp32_dest_acc_en = False` (16-bit DEST), fixed by the variant. The op has no
  `compute_kernel_config` parameter (fixed signature).
- **Golden baseline**: 3 / 3 supported cells pass, 48 `xfail_expected`, 0 loud (`verifier_report.json`). The contract
  test passes under `run_safe_pytest.sh` and fails only under the eval runner's L1 capture, which is a harness issue
  (verification_report.md, Escalations 2).
- **Precision**: bit-exact (PCC 1.0, max abs 0, ULP 0) on 4 shapes.

### [x] Refinement 1 — Edges: non-aligned planes, padded and dilated windows

**Goal**: add `"non_aligned"` to `SUPPORTED["alignment"]` and `"padded"`, `"dilated"` to `SUPPORTED["window"]`. That
is mode max, values only, bfloat16: the whole rectangle at this point. Realize it in-kernel as `op_design.md` plans it
(TARGET axes table; Dataflow Strategy P1/P2b/P3 rows):
- **Rows and columns past the plane.** In the last input tile, rows/columns past `W` / `H` become the identity (−inf)
  by selection in P1 and P2b. x's +inf tile padding then never enters a window.
- **Identity tile-rows.** `pre_tile_rows` / `post_tile_rows` are already sized by `axis_footprint` but pushed
  unwritten at Phase 0. Fill them with −inf.
- **Padding, ceil_mode overhang and dilation taps** read those rows through the existing tap offsets.
- **Output padding.** P3 zeroes every output's tile padding by selection: rows ≥ `OH % 32` and columns ≥ `OW % 32` of
  the edge tiles.
- **Masks.** The mask tiles live in `cb_edge_masks` (ledger row "R2"). The writer generates them once per program, in
  the first read's stall window.

Cells flipped: golden `vgg16_pool1` and `resnet50_stem`. Every other non-aligned / padded / dilated golden cell and
every `test_padding` item carries indices; they flip with Refinement 2.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Anchor.** This refinement lands the full contract of perf Refinement 3's target: the ResNet-50 stem
  `(1,64,112,112)` k3 s2 p1, bfloat16, values only (padded × non_aligned).
  - Build it to the performance-conformance bar, not as a correct-only stub. The stem keeps the whole-plane split (the
    plan is 64 blocks of (2, 2) output tiles, a 4 × 4 footprint, one pre tile-row per axis, 62 pages) and the
    batched trid reader.
  - Record its device-ns as Refinement 3's baseline.
- **Class.** Knob-turn: masks plus geometry, no new topology.
- **Gating.** Gate the edge work at compile time. An aligned, unpadded geometry must compile the Phase 0 kernel
  unchanged.
- **Prompt Rules (MUST) re-arm here.**
  - Taps outside the input are −inf *by selection* (`Where`): never the stored tile padding, never a multiplied mask
    (inf·0 = NaN).
  - Zeros in every output's tile padding.
  - torch's output size, ceil_mode's drop rule included (`output_shape` is already the prompt's code).
- **Acceptance twins.** The golden numerics items for these edges all carry indices. This refinement's acceptance
  test must pin **values-only** twins, with x's tile padding poisoned with +inf as `helpers.create_ttnn_input_tensor`
  does:
  - `test_padding[next_to_tile_padding, padded_taps_on_tile_padding, ceil_drops_last_window, all_neg_inf_windows, no_input_element]`
  - `test_ties[across_tiles_padded]`
- **Skill scope.** `/memory-layouts` supplies only the non-aligned mask / zero-pad rule. TILE stays the only layout.
  Padded and dilated taps are op_design.md's identity tile-rows (no skill covers them).
- **Large windows.** Non-aligned planes widen the windows reachable inside SUPPORTED (k up to the plane, OH = 1). A
  single output tile whose footprint exceeds L1 must keep raising `NotImplementedError` from `solve_blocks`, never
  OOM (verification_report.md, Escalations 1).

**Done when**:
- Golden `vgg16_pool1` and `resnet50_stem` are `supported_pass`.
- The 3 Phase 0 cells and the contract test still pass.
- The values-only edge twins pass.
- `xpass_drift` = `xfail_wrong_mode` = 0.
- VGG's device-ns is unchanged within noise.

**Outcome**: landed. SUPPORTED adds `window: padded, dilated` and `alignment: non_aligned`; golden `vgg16_pool1` and
`resnet50_stem` pass bit-exact, the Phase 0 cells and the contract test still pass, the values-only edge twins pass
(`test_aten_pool_edges.py`, 25 cases, x's tile padding poisoned with +inf), and every indices-carrying edge item stays
strict-xfail. Device-ns (Blackhole p150b, median of 3): VGG `(1,64,128,128)` k2 10.40 µs (Phase 0: 10.23; the aligned
path compiles the same code, `ttnn.clone` moved ±5% between sessions, so noise); **stem `(1,64,112,112)` k3 s2 p1
11.97 µs on 64 cores (whole planes, 62 pages): Refinement 3's baseline** (`ttnn.clone` of x 10.99 µs; target ≤ 21 µs).
The edge selections cost ≈ 0.27 µs of it (11.70 µs with them compiled out); the rest is the serial one-block-per-core
schedule Phase 0 measured on VGG. `vgg16_pool1` 26.86 µs (`ttnn.clone` 33.70 µs). Deviation: the masks are positional
SFPU selections in DEST, not writer-generated `cb_edge_masks` tiles (see changelog).

### [x] Refinement 2 — Indices and the 32-bit datapath: return_indices, float32, int32

**Goal**: add `True` to `SUPPORTED["return_indices"]` and `ttnn.float32`, `ttnn.int32` to `SUPPORTED["dtype"]`, for
mode max over every window / alignment value supported after Refinement 1. These are op_design.md's variants
`MAX_BF16_IDX`, `MAX_F32[_IDX]` and `MAX_I32[_IDX]`:
- **DEST.** 32-bit.
- **Fold.** torch-rule compare-select on raw bits, one routine with three key modes (bfloat16 widened, float32,
  int32):
  - The candidate replaces the state iff `v' > v` or `v'` is NaN.
  - Order on a two's-complement key with ±0 as one key.
  - int32 uses a signed integer compare.
  - SFPU load/store run in INT32 mode.
- **Index.** The int32 index is carried with every compare: the `BASE_W` constant tile plus a per-tile scalar.
- **START fix-up.** All −inf windows and windows with no input element get torch's start index.
- **Index CBs.** `cb_wpool_idx_tiles`, `cb_wpool_idx_rm`, `cb_out_idx_tiles` and `cb_index_base` (ledger "CBs added
  by later refinements").
- **Transposes.** P1/P2b transpose 32-bit tiles through unpack-to-dest + `transpose_dest`.
- **Output.** int32 indices in TILE layout with zero padding.

Cells flipped (22):
- golden `segnet_indices`, `k4s4_128`, `inception_stem_pool`, `golden_k3x2`, `googlenet_pool_ceil`, `golden_dilated`,
  `resnet50_stem` (float32, indices), `label_pool` (int32, indices)
- `test_ties[aligned_2x2, aligned_3x3, across_tiles_padded, float32, int32, signed_zero]`
- `test_nan_inf[max_indices, max_values, max_dilated]`
- `test_padding[next_to_tile_padding, padded_taps_on_tile_padding, ceil_drops_last_window, all_neg_inf_windows, no_input_element]`

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Why bundled.** The index and the float32/int32 values share one datapath, so splitting them would build it twice.
  The shared pieces are 32-bit DEST, the compare-select routine, and the 32-bit P1/P2b transpose (index tiles are
  32-bit patterns, and a srcA transpose keeps 19 bits). This is a knob-turn class change: variants on the same block
  schedule.
- **Why second.**
  - It is the hardest remaining generality work, since the fold and every pass change.
  - It is a true dependency of Refinement 5: `AVG_*` keeps float32 partial sums in `cb_wpool_*` and needs this 32-bit
    P2b transpose.
  - It is also what torch-tt needs most: torch dispatches every max pool as `max_pool2d_with_indices`.
- **Skill vs. this op.**
  - The signature is fixed by the prompt: no `compute_kernel_config` parameter. The variant fixes `fp32_dest_acc_en`
    on the host.
  - Apply the skill's dtype-driven CB-format derivation and `UnpackToDestFp32` tagging, not its config exposure.
  - Its "zero kernel changes" pass condition does not hold. The compare-select is new SFPU code: no helper carries an
    index or orders NaN / −0 as torch does (op_design.md "Helpers considered and rejected").
- **Clear first.** Confirm on device that the float32 / int32 unpack-to-dest tilize gather lands in the same tilize
  row order as bfloat16 before building the fold on it (op_design.md Key Risks).
- **Prompt Rules (MUST).**
  - Every bit of the selected float32 element: −0.0 kept, NaN of either sign wins.
  - The first of tied maxima in row-major window order.
  - The last NaN's index.
  - An all −inf window's first real tap, and torch's index for a window with no input element.
  - int32 compared as integers, never through float32.
  - Zeros in the indices' tile padding.
- **Constant tiles.** The writer generates them in the first read's stall window (op_design.md Stall-shadow check).
- **No regression.** `MAX_BF16` values-only must stay byte-identical.

**Done when**:
- The 22 cells above are `supported_pass`, and every previously passing cell still passes.
- The loud categories are 0.
- Values-only bfloat16 device-ns (VGG, stem) is unchanged within noise.

**Outcome**: landed. SUPPORTED adds `return_indices: True` and `dtype: float32, int32`.
- **Golden**: all 22 named cells pass bit-exact (targeted slice: 28 passed, 12 xfailed, 0 XPASS), and the prior unit
  tests are unchanged (162 + 1 strict xfail).
- **bf16 values-only device-ns unchanged**: VGG 10.38 µs, stem 12.04 µs (Refinement 1: 10.40 / 11.97).
- **New-variant baselines for Refinements 3 and 9**: stem bf16 + indices 31.0 µs, float32 29.5 µs, float32 + indices
  39.7 µs, `label_pool` int32 + indices 6.7 µs.
- **Bottleneck**: the index path is compute-bound (ablation: no_compute 10.5 µs vs no_dm 22.8 µs).
- **Deviations** (changelog): Int32 labels for every 32-bit CB; no `cb_index_base` (positions from the SFPU lane id);
  P3 re-arms the Tilize-mode packer after each bf16 ↔ Int32 switch.

### [x] Refinement 3 — Speed up the ResNet-50 stem max pool

**Type**: perf

**Goal**: speed up ResNet-50's stem `(1, 64, 112, 112)` bfloat16, k3 s2 p1, values only (golden `resnet50_stem`).
- **Shape choice.** No `LOOSE_CASES` entry carries an `attention:` flag, so this is free-selected as the prompt's first
  gated perf shape: target ≤ 21 µs, DRAM floor 5.12–5.88 µs, `ttnn.clone` of x 11.45 µs.
- **Expected profile.** Phase 0's ablation on the sibling VGG shape shows a serial one-block-per-core schedule: reads
  ≈ 4.2 µs at the DRAM rate, then ≈ 2.8 µs of compute, then the last write ≈ 0.5 µs, on a ≈ 2 µs dispatch/init floor.
  The headroom is overlap and bytes, not bandwidth.
- **Relevant levers** (`ttnn/ttnn/operations/examples/master.md`):
  - Overlap compute with the reads, with P1/P2 starting as read batches land: `double_buffer`, `trid_double_issue`.
  - Skip the 23% of the stem's bytes that are tile padding (lamp L7): `read_coalescing`, gen_avg_pool2d's trimmed
    reads.
  - Grid occupancy (lamp L2): 64 planes on 64 of 110 cores vs. bands across the grid (`width_split`).
  - Fewer pass inits and DEST batching (lamps L4/L5): `compute_block_size`, `compute_fusion`.
  - DRAM bank spread: `bank_stagger`.

No SUPPORTED change.

**Verifier notes**: L1-ledger findings folded in here (this refinement owns the reader depth and the split):
- `cb_in_tiles`'s second read-batch slot is never filled on cores that own one block, which is every Phase 0 and perf
  shape. Either use it or drop it. One way to use it is a two-batch footprint, chosen bank-aware, so P1 overlaps the
  second batch; keep VGG's measured whole-footprint optimum.
- The whole-plane split leaves 46 of 110 cores idle on 64-plane shapes. That departure from the full-grid block-size
  default is justified so far by reasoning (+56% halo, ≈ 14 ns per added core), not by measurement. Measure the finer
  split on the stem and keep whichever wins.

Reader and writer are one pipeline: apply a dataflow lever to both halves.

**Done when**:
- Measured device-ns on the stem improves, with the golden suite green.
- No regression across the config-spanning guard set: one representative per distinct kernel path × output placement
  (DRAM, L1). The paths:
  - `MAX_BF16` aligned: VGG
  - `MAX_BF16` edges: the stem
  - `MAX_BF16_IDX`: the stem with indices
  - `MAX_F32_IDX`: the stem in float32
  - `MAX_I32_IDX`: `label_pool`

**Outcome**: landed. Stem 11.90 → **10.52 µs**, −11.6% (same-session A/B, median of 3, Blackhole p150b).
- **Lever: streaming.**
  - Read batches of whole input tile rows (`READ_BATCH_TILES = 8`: two 2-row batches), one batch on the wire
    (`READ_BATCHES_ON_WIRE = 1`), so the first lands half-way through the read.
  - P1 and P2 run per batch as it lands. P1 writes column blocks of the wide `cb_cols_rm` at explicit addresses, with
    progress pushes. P2b and P3 run once per block with per-row waits.
  - It also uses `cb_in_tiles`'s second slot, per the verifier note.
- **Guard set, no regression.**
  - VGG 10.32 → 9.17.
  - Stem + indices 30.78 → 30.18; float32 29.27 → 25.81; float32 + indices 39.85 → 36.77.
  - `label_pool` 6.77 → 6.77.
  - Output in L1: stem −10.5%, VGG −9.5%.
  - Other Phase 0 bench shapes within +0.8%. Inception max −13%.
- **Measured nulls, kept as live knobs.**
  - Trimmed padding-face reads (`TRIM_PADDED_READS`, parked off): every plane starts at DRAM bank 0, and banks 0–2
    still carry two full tiles per plane.
  - The finer split (verifier note): 16.2–20.3 µs against 10.46 for whole planes, so whole planes stay.
- **What binds now.** The compute chain after the first batch lands: P2 (two `BinaryMax` SFPU calls per W-pooled tile,
  about 65% of its math), P2b's untilize pack (1.25 µs), P3, and the last write (0.3 µs).
- **Next lever, not attempted.** A fused kW-tap fold in one SFPU pass, worth about 0.5 µs. It needs hand-programmed
  SFPLOADMACRO sequences: a plain-SFPI max3 is no faster than two macro-scheduled `BinaryMax` calls (3 cycles/row
  each).

### [x] Refinement 4 — 3-D pools (depth_fold)

**Goal**: add `"3d"` to `SUPPORTED["nd"]` for every mode / dtype / indices / window / alignment value supported at this
point: max; values and indices; bfloat16, float32, int32; inside, padded, dilated; both alignments. This is
op_design.md's regime `depth_fold`:
- **Unit.** One output plane `(n, c, od)` per unit.
- **Passes.** P1/P2/P2b run once per input depth plane of its window. P3 folds the `kD × kH` tap entries over the
  per-depth `cb_wpool_rm` sections (ledger row "R7 depth sections").
- **Order.** torch's: W, then H, then D. Ties go to the earliest plane; the last NaN wins in `(d, h, w)` order.
- **D geometry.** D has its own padding, ceil_mode and dilation.
- **Index.** Flat in `D·H·W`.
- **2-D unchanged.** `kD = 1` compiles the 2-D program unchanged.

Cells flipped: golden `c3d_pool`, `test_ties[planes_3d]` and `test_nan_inf[max_3d]`. `avg3d_padded` lands with
Refinement 5 and `adaptive_max3d` with Refinement 7.

**Verifier notes**:
- **Why before avg and adaptive.** It is a scheme addition: a new fold level and a new L1 plan. Building it first
  (hardest first) lets avg and the adaptive modes extend the depth fold once instead of retrofitting it into each
  variant.
- **L1 plan.** The depth sections leave alias group A: `cb_cols_rm` of plane `e+1` is written while section `e` must
  persist. Work Distribution step B's fit predicate and `l1_ledger.md` must count the `kD` sections.
- **Later knob.** The design's deferred output-depth ring, which reuses sections across `od`, is a later perf
  knob-turn, not part of this refinement.
- **Spread.** Spread the output planes `(n, c, od)` across the grid like 2-D planes (performance conformance).

**Done when**:
- The three cells pass, and every previously passing cell still passes.
- The loud categories are 0.
- 2-D device-ns (VGG, stem) is unchanged within noise.

**Outcome**: landed. SUPPORTED adds `nd: 3d`.
- **Tests.**
  - Golden `c3d_pool`, `test_ties[planes_3d]` and `test_nan_inf[max_3d]` pass bit-exact; golden support is 31 / 52,
    and the 2-D slice and the 233 + 1 strict-xfail unit regression net still pass.
  - `test_aten_pool_3d.py` (71 cases): every variant × depth geometry (padding, ceil overhang, dilation, kD = 1, no
    depth tap inside x) bit-exact.
- **Build.** A 3-D block is one output plane (n, c, od) spread over the grid. Its sections are its depth taps inside x,
  reusing the multi-plane block (alias group A kept: P2b follows every section's P2, see `l1_ledger.md`). P3 folds the
  `(e, a)` taps in (d, h, w) order, with the index flat in D·H·W.
- **2-D device-ns unchanged.** VGG 9.26 → 9.24 µs, stem 10.48 → 10.47 µs (same session).
- **3-D baselines.**
  - C3D values: 17.55 µs (`ttnn.clone` 22.56 µs). It is read-bound, with about 6 µs of the last block's compute and
    the write exposed.
  - C3D indices: 33.75 µs, compute-bound like the 2-D `MAX_*_IDX` paths.
  - The reader ring knobs do not move C3D (17.2–19.4 µs), so the defaults stay.
- **Next levers** (deferred): the output-depth ring for overlapping depth windows, and multi-plane 3-D blocks for
  per-block init amortization.

### [x] Refinement 5 — Average pooling (mode avg)

**Goal**: add `"avg"` to `SUPPORTED["mode"]` for bfloat16 and float32 (int32 averages are INVALID), 2-D and 3-D,
inside and padded windows, both alignments. These are op_design.md's variants `AVG_BF16` / `AVG_F32`:
- **Sum.** Window sums on the SFPU (`AddBinary`) in 32-bit DEST, with float32 partial sums in `cb_wpool_*`.
- **Absent taps.** Padding and overhang taps are absent: 0 by selection.
- **Reciprocal.** Multiply by the per-output reciprocal from `cb_recip`. The writer generates it once per program
  (gen_avg_pool2d `recip_bits`); it is separable, `Dh(i)·Dw(j)[·Dd]`.
- **Divisors.**
  - `count_include_pad` counts the padding inside `[−p, n + p)`, never the ceil_mode overhang.
  - `count_include_pad=False` counts the real elements.
  - `divisor_override` replaces both, negative included.
- **Rounding.** bfloat16 results are rounded once, to nearest even (`Typecast<Float32, Float16_b>` before the pack).

Cells flipped (11):
- golden `inception_branch_pool`, `densenet_transition`, `resnetd_avg_down`, `golden_avg_divisor`, `avg3d_padded`
- `test_padding[avg_padded_taps_on_tile_padding, avg_overhang_on_tile_padding, divisor_count_include_pad, divisor_real_elements, divisor_override_negative]`
- `test_nan_inf[avg]`

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Class and dependencies.** Knob-turn: a variant on the same schedule. True dependencies:
  - Refinement 2: the 32-bit P2b transpose for the float32 partials.
  - Refinement 4: the depth fold that `avg3d_padded` extends.
- **Prompt Rules (MUST).**
  - Sums in float32 on the vector unit. No float32 value or partial sum through the FPU's 19-bit source registers, so
    no `add_tiles` fold. No bfloat16 or tf32 accumulator.
  - Ties to even. A 2 × 2 average of bfloat16 values lands on a midpoint about 15% of the time, and the golden check
    is exact there.
  - Divisors exactly torch's.
- **Skill vs. this op.** Use the skill for the intermediate-CB formats (Float32 `cb_wpool_*`, Float32 `cb_recip`). The
  op exposes no `compute_kernel_config`; the variant fixes `fp32_dest_acc_en = True`.
- **Build performantly.** Perf Refinement 6 optimizes this path on Inception's branch pool.

**Done when**:
- The 11 cells pass, and every previously passing cell still passes.
- The loud categories are 0.
- The max variants' device-ns is unchanged within noise.

**Outcome**: landed. SUPPORTED adds `mode: avg`: bfloat16 and float32, 2-D and 3-D, inside and padded, both alignments,
`count_include_pad` and `divisor_override`.
- **Golden**: all 11 cells pass (targeted slice 16 / 16 with max representatives and the contract test). Golden
  support is 42 / 52. The unit regression net is unchanged: 304 passed + 1 strict xfail.
- **Precision**: every power-of-two-divisor output is torch's value exactly (ties to even). The float32 error is
  ≤ 0.43× the golden bound.
- **Max device-ns unchanged** (same-session A/B): VGG 9.23 → 9.18 µs, stem 10.43 → 10.40 µs, the `*_IDX` / int32 /
  C3D guards within 0.5%.
- **Refinement 6's baseline**: Inception branch pool AVG_BF16 19.6 µs (target ≤ 28), AVG_F32 27.2 µs. The ablation
  shows compute and data movement roughly balanced, compute heavier: compute + sync 15.1 µs, DM + sync 12.0 µs.
- **Deviations** (changelog): no `cb_recip`, since the separable per-tile-row factors are fused into the last tap's add
  (P2: `1/Dw`, P3: `1/(Dh·Dd)` or the override's). Raw SFPI instead of `AddBinary` / `MulBinary` / `Typecast`, because
  the Int32-labelled raw-bit DEST and a reciprocal tile cannot be unpacked beside the gathers.

### [x] Refinement 6 — Speed up Inception-v3's branch average pool

**Type**: perf

**Goal**: speed up Inception-v3's `F.avg_pool2d(x, 3, 1, 1)` on `(1, 192, 35, 35)` bfloat16, count_include_pad
(golden `inception_branch_pool`).
- **Shape choice.** Free-selected as the prompt's gated avg perf shape: target ≤ 28 µs, floor 6.14–7.05 µs,
  `ttnn.clone` 8.66 µs.
- **Expected profile.** Different from the stem's. 192 planes of 2 × 2 tiles sit on 110 cores, so most cores run two
  tiny blocks back to back, each paying the four pass inits and drains. Stride 1 gives 3 gathers per output in each
  pass.
- **Relevant levers** (`ttnn/ttnn/operations/examples/master.md`):
  - `compute_block_size` (lamp L3): `BLOCK_PLANES` > 1 amortizes the pass inits on tiny planes. The knob is already
    live.
  - `double_buffer` / `trid_double_issue` (lamp L1): prefetch block b+1 during P2–P3 of block b.
  - `read_coalescing`: trimmed reads of the padding, since only 35 of 64 rows/columns are valid.
  - `compute_fusion`: DEST batching.

No SUPPORTED change.

**Done when**:
- Measured device-ns on the branch pool improves, with the golden suite green, including the exact ties-to-even
  average cells.
- No regression across the guard set: one representative per kernel path × output placement (DRAM, L1). The paths:
  `MAX_BF16` aligned and edges, `MAX_*_IDX`, `AVG_BF16`, `AVG_F32`, and 3-D.

**Outcome**: landed. Branch pool AVG_BF16 19.74 → 13.88 µs (−29.7%, same-session A/B against Refinement 5's op; L1
output 13.79 µs; target ≤ 28 µs). AVG_F32 27.12 → 20.40 µs. Golden slice 20 / 20 (every avg cell, the exact
ties-to-even cell bit-exact); the max guards within noise (−1.2 … +1.3%); DenseNet −6%, ResNet-D −10%, `avg3d_padded`
−12.5%.
- **Levers kept**, each a live single-source knob:
  - batched tap gather, one SFPU pass per chunk (`AVG_TAPS_PER_PASS` = 4): −1.0 µs;
  - SFPU row scope on the tensor's last output tile: −1.9 µs;
  - interleaved unit order (`INTERLEAVE_UNITS`; every core's first read batch had hit DRAM banks 0–3): −1.7 µs (f32
    −3.9 µs);
  - row-pair SFPU interleave: −0.5 µs;
  - identity tile-rows packed once per core (`IDENTITY_ROWS_ONCE`, the RM buffers un-aliased on qualifying plans): −0.6
    µs.
- **Measured nulls**, left at their defaults: `BLOCK_PLANES` 2 / 3, more reads on the wire, a deeper ring, row
  streaming, trimmed reads.
- **What binds now**, a two-plane core:
  - The first read wave lands at ≈ 3.4 µs, bound by the bank that serves each plane's full first tile.
  - Each plane then costs ≈ 4.9 µs of compute, P3 half of it: the per-tap 32-bit unpack-to-dest handshake plus ≈ 13
    SFPU instructions per output row pair.
  - AVG_F32 is data-movement-bound.
- **Next, not tried here:** fusing P2b into P2, which saves a 32-bit pack + unpack per W-pooled tile and a pass init per
  plane. It needs a transpose of P2's tilize-row-order DEST tile, a restructure beyond this refinement's knob-turns.

### [x] Refinement 7 — Adaptive pools and ragged windows

**Goal**: add `"adaptive_avg"` and `"adaptive_max"` to `SUPPORTED["mode"]` and `"ragged"` to `SUPPORTED["window"]`.
This covers bfloat16 and float32 (int32 adaptive pools are INVALID), 2-D and 3-D, values, and indices for
`adaptive_max`.
- **Uniform bins** (`o` divides `n`, the global pool included) are `separable_gather` with `k = s = n/o`.
- **Non-uniform bins** `[⌊i·n/o⌋, ⌈(i+1)·n/o⌉)` go through op_design.md's `ragged_restride` regime: an L1-local
  re-stride of the RM rows to uniform pitch `k_max`, with identity rows past each bin's end. `_verify_adaptive_axis`
  routes clipped-uniform axes back into `separable_gather`.
- **adaptive_avg** divides by the bin's size.
- **adaptive_max** follows torch's max rule and index.

Cells flipped (10):
- golden `resnet50_global` (bfloat16 and float32), `golden_adaptive_avg`, `golden_adaptive_max`, `spp_level4`,
  `adaptive_max3d`
- `test_ties[adaptive_shared_rows]`
- `test_nan_inf[adaptive_max, adaptive_avg]`
- `test_padding[adaptive_bins_at_the_edge]`

**Verifier notes**:
- **Why it stands alone.** `ragged_restride` adds a DM↔compute handshake per re-strided buffer per block inside the
  core. That is a scheme addition.
- **True dependencies.**
  - Refinement 5: `adaptive_avg` uses `AVG_*`'s sum and reciprocal.
  - Refinement 4: `adaptive_max3d` is ragged in depth too, so the depth tap count varies per output depth.
- **Ties.** Ragged bins overlap and share rows (`test_ties[adaptive_shared_rows]`). Each bin's index is its own first
  maximum.
- **Global pool.** It may run through `separable_gather` here (planned: 2048 one-tile blocks, about 19 per core). Its
  dedicated `global_window` regime is perf Refinement 8's lever; do not build it here.

**Done when**:
- The 10 cells pass, and every previously passing cell still passes. The whole golden suite is then green: all 51
  cells plus the contract test.
- The loud categories are 0.
- Earlier variants' device-ns is unchanged within noise.

### [x] Refinement 8 — Speed up ResNet-50's global average pool

**Type**: perf

**Goal**: speed up `(1, 2048, 7, 7)` bfloat16 `adaptive_avg` to `(1, 1)` (golden `resnet50_global`).
- **Targets.** Prompt target ≤ 16 µs. Valid-read floor 9.2–10.6 µs; whole-tile floor 16.4–18.8 µs; `ttnn.clone`
  21.8 µs.
- **Starting point.** After Refinement 7 it runs through `separable_gather` as 2048 one-tile blocks, with four pass
  inits each and about 19 blocks per core.
- **The lever** is op_design.md's deferred `global_window` regime:
  - Many planes per block.
  - One batched, trimmed read of each tile's 7 valid face rows.
  - An SFPU sum scoped to the valid faces.
  - Output tiles written from a zeroed L1 tile with the one value in place. The 4 MiB of writes dominate, so batch them
    too.
- **Scope.** A ⭐⭐⭐ restructure: this one lever is the whole phase.
- **Catalog entries** (`master.md`): `read_coalescing`, `sfpu_tile_scope`, `compute_block_size`, `double_buffer` /
  `trid_double_issue`. Apply the dataflow levers to the writer as well as the reader.

No SUPPORTED change.

**Done when**:
- Measured device-ns on the global pool improves, toward ≤ 16 µs.
- The golden suite stays green, including `resnet50_global` in float32 if the regime takes float32.
- No regression across the guard set: one representative per kernel path × output placement, as in Refinement 6, plus
  `separable_gather`'s adaptive cells.

**Outcome**: built the `global_window` regime (2-D averages over whole planes of at most 16 × 16; max, indices, 3-D and
larger planes stay on `separable_gather`). `resnet50_global` went from 39.4 to **14.2 µs** in bf16 (target ≤ 16 µs) and
from 52.4 to **26.7 µs** in f32, measured on p150b as the median of 3 trials; the guard set and the adaptive cells are
within noise. Ablation (bf16 / f32): sync floor 1.35 / 1.4 µs, writes stubbed 5.0 / 5.9 µs, compute ≈ 1 µs and off the
critical path. The bottleneck now is the 4 / 8 MiB of whole-tile output writes (the output's tile padding must be zero),
which run at ≈ 320–330 GB/s. Write levers, measured: zero bodies first (flat alone) plus a share of the bodies on NoC0
via the reader (−1.6 µs bf16 at 1 in 8, −4.9 µs f32 at 1 in 3); all bodies on NoC0 was 26 / 51 µs. Bank affinity was
built and is parked off because it regressed (26.9 / 35.9 µs). Next I would try a per-bank-balanced affinity (equal
cores per bank, with the write order staggered across banks), or `DM_DYNAMIC_NOC` so both RISCs write on NoC1 with
twice the issue slots. I did not, because each is a DRAM-path experiment with no ceiling model on this chip: the NoC
estimator CLI is not built here, and the DRAM tech report covers Wormhole only.

### [x] Refinement 9 — Speed up the max pool with indices

**Type**: perf

**Goal**: speed up the stem `(1, 64, 112, 112)` bfloat16, k3 s2 p1, **with indices** (`MAX_BF16_IDX`).
- **Why this variant.** torch-tt dispatches every max pool as `max_pool2d_with_indices`, so this is the variant its
  models actually run. The prompt's "report also" figures: floor 7.17–8.23 µs with the int32 indices, stock 55.9 µs.
- **Cost structure.** It differs from the values-only path:
  - 32-bit DEST halves the slots.
  - Every P2/P3 tap carries an index tile.
  - P2b transposes two tiles per position through `transpose_dest`.
- **Relevant levers** (`master.md`): `compute_block_size` (inits and reconfigs per pass), `compute_fusion` (DEST
  batching), and the dataflow levers Refinement 3 kept.

No SUPPORTED change.

**Done when**:
- Measured device-ns on the stem with indices improves, with the golden suite green.
- No regression across the guard set: one representative per kernel path × output placement.

**Outcome**: stem `(1,64,112,112)` bf16 k3 s2 p1 with indices **29.99 → 20.64 µs (−31%)**, same-session A/B against
Refinement 8's op, best of 2 (p150b; stock 55.9 µs). Golden 52 / 52; the guard set has no regression: the other index
paths gained (f32 −18%, C3D −15%, int32 −7%), and the values-only / avg paths sit within −2.8 … +1.9%.
- **Kept levers** (live single-source knobs):
  - a fused P2 fold, one SFPU pass per W-pooled tile with the state in registers (−0.4 µs);
  - `PACKED_INDEX`: the flat index rides in the low half of the bf16 value word, which halves P2b and P3's gathers and
    frees 72 KiB per core (−2.5 µs);
  - P2's W start index, so the START fix-up runs only on rows whose H tap 0 is padding;
  - SFPU row scope and rolled row-pair loops (−0.8 µs);
  - `ROTATE_OUT_TILES`: a per-plane output tile order, so the 64 cores' concurrent writes hit 8 DRAM banks, not 2
    (24.0 → 21.1 µs).
- **Measured nulls**, left at their defaults: output CB depth 4 / 8, read batches of 4 / 16 tiles, two batches on the
  wire, load hoisting.
- **What binds now: compute.** Ablation: full 20.8, no_dm 17.9, no_compute 9.7, sync floor 2.9 µs. Per pass on the math
  thread: P2 8.8 µs (7 of it the torch-rule fold, 13 SFPU instructions per tap), P3 4.9 µs (3.2 of it the fold), P2b
  1.9 µs. The first read batch costs about 2 µs, the last write about 1 µs.
- **Next, not attempted:**
  - Key-encoded words reduced by SFPSWAP in P3: about −2 µs in P3, but +8 SFPU instructions per row in P2, which folds
    twice as many tiles, so the estimate nets about −0.4 µs.
  - Fusing P2b into P2 (about −1.9 µs): it needs a lane permutation of the tilize-row-order DEST tile, which the SFPU
    has no cheap way to do.
  - SFPLOADMACRO-scheduled folds.
- **Finding (pre-existing, not a golden cell):** bf16 x reaches DEST through srcA, which drops NaN, so a bf16 max never
  returns NaN. `test_aten_pool_packed_index.py::test_bf16_nan` pins it as a strict xfail.
