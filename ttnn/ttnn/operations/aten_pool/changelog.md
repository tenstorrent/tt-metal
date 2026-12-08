# Changelog: aten_pool

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime
  `separable_gather`, variant `MAX_BF16`:
  - P1 transpose + untilize-pack.
  - P2 strided-tilize W-tap gather + `BinaryMax` fold.
  - P2b transpose.
  - P3 H-tap gather + fold.
  - Reader batched under transaction ids.
  - Work Distribution steps A/B/C over the full grid.
- **SUPPORTED at Phase 0**: mode=[max], return_indices=[False], dtype=[bfloat16], layout=[TILE], nd=[2d],
  window=[inside], alignment=[tile_aligned]
- **Accuracy achieved**: PCC=1.000000, max_abs_err=0, rms_err=0 (relative), max ULP=0, got/true ratio ≡ 1.0. Measured
  on 4 shapes via test_aten_pool_precision_baseline.py: (1,1,64,64) k2, (2,16,96,96) k3, (1,2,64,64) k33 s1,
  (1,1,1024,1024) k2. Bit-exact, as a max must be.
- **Golden suite at Phase 0**: 3 / 3 supported cells pass, 48 xfail_expected, 0 loud (`verifier_report.json`).
  - With the contract test, `run_safe_pytest.sh` gives 4 passed / 48 xfailed.
  - Under `eval_test_runner.sh` the contract test fails in the harness's L1 profiler (`peak_total=0`: its calls raise
    `ValueError` before any dispatch). That is a harness issue, verification_report.md Escalations 2.
- **Issues encountered** (verifier):
  - No kernel or registry defects.
  - `l1_ledger.md` `cb_in_tiles` axis accounting was stale after the batched reader; fixed.
  - x-in-L1 coverage was missing; added.
  - One limitation escalated: a single output tile whose window footprint exceeds L1 (e.g. k = s = 32 on 1024²) raises
    `NotImplementedError` inside SUPPORTED. It is pinned as a strict xfail.
- **Tests added**:
  - Implementer: test_aten_pool.py (acceptance, 25), test_aten_pool_knobs.py (19), and the perf benches
    test_aten_pool_perf.py, test_aten_pool_ablation.py, test_aten_pool_knob_sweep.py.
  - Verifier: test_aten_pool_precision_baseline.py (4) and test_aten_pool_extended.py (3 + 1 strict xfail).
- **Refinement queue**: op_requirements.md, Refinements 1–9. It holds 5 generality refinements (edges; indices +
  32-bit dtypes; 3-D; avg; adaptive + ragged) and 4 measured perf refinements (stem; Inception branch avg; global
  pool; stem with indices).

### Implementation notes (implementer)

**Status:** acceptance `test_aten_pool.py` 25/25 (`--dev` and production); golden suite 4 passed, 48 xfailed
(the Phase 0 expectation: the three P0 cells + `test_invalid_call_raises_value_error`); knob test
`test_aten_pool_knobs.py` 19/19.

#### What was built (op_design.md, regime `separable_gather`)
- `aten_pool.py`: the four registry declarations. `INPUT_TAGGERS` and `_out_size` / `output_shape` are the prompt's
  code verbatim; `SUPPORTED` has one entry per TARGET axis (`mode`, `return_indices`, `dtype`, `layout`, `nd`,
  `window`, `alignment`), each at its Phase 0 value; `EXCLUSIONS = []`. `validate()` runs the ValueError contract
  first (never NotImplementedError), then the SUPPORTED / EXCLUSIONS gate.
- `aten_pool_program_descriptor.py`: Work Distribution steps A (whole planes), B (L1 budget 1 MiB + gather pitch caps
  + per-transaction-id read cap: cut bands, then chunks), C (planes < half the grid: finest split with at most one
  block per core, bands first). `split_work_to_cores(row_wise=True)`. Alias group A (`cb_cols_rm`, `cb_wpool_rm`) is
  one `CBDescriptor` with two format descriptors; each member pushes / pops `alias_pages` per block (ring closure).
- Kernels: reader (`load_footprint_block`), compute P1 `transpose_rows_block` (transpose_tile + pack_untilize_dest),
  P2 `pool_w_block` (strided tilize-unpack tap gather, `BinaryMax` fold in DEST, Tilize-mode pack), P2b
  `transpose_wpool_block`, P3 `pool_h_block`; writer (`store_block`). `aten_pool_common.hpp` holds the one CT-arg
  layout and the one block decode all three kernels use.
- Every design knob is live and single-source: `BLOCK_PLANES`, the solved `block_out_h_tiles` / `block_out_w_tiles`,
  CB depths. `test_aten_pool_knobs.py` turns each away from its default (plane groups 2/3/4 with ragged tails,
  depths 1..4, budget-forced ragged bands / chunks, k=33 s=1 overlapping bands, cores owning several blocks).

#### Advisory deviations from the design
- P1 / P2b pack `block_ct_dim` tiles per DEST acquire (the largest divisor of the RM row width ≤ DEST capacity)
  instead of 1.
- The fold's candidate tap alternates between DEST slots D1 and D2, so a tap's FPU datacopy never writes the slot
  the previous SFPU fold may still be reading (no SFPU→FPU stall exists between them).
- The Blackhole DEST remap that `pack_untilize_dest_init` enables (P1, P2b) is switched off at the start of P2 / P3,
  so the gather passes run the stock tilize datacopy + SFPU + Tilize pack in their usual DEST state.
- Reader (lamps L1 + L6, measured below): input tile columns are read in batches of `in_cols_per_batch` columns,
  issued in row-major page order, each batch under one transaction id, `IN_BATCHES_IN_FLIGHT` batches on the wire
  (sliding window, `examples/trid_double_issue`). `cb_in_tiles` = `IN_BATCHES_IN_FLIGHT · in_cols_per_batch`
  columns (design: 2 columns). `READ_BATCH_TILES = 1` is the design's one-column-per-barrier reader.

#### Performance (Blackhole p150b, 11×10 grid; DEVICE KERNEL DURATION, one fresh-cache run each)

Ablation at the Phase 0 reader (one column per barrier), µs:

| shape | full | no_compute | no_dm | sync_only | bound |
|---|---|---|---|---|---|
| VGG (1,64,128,128) k2 | 15.23 | 13.03 | 4.74 | 1.95 | dataflow |
| (1,1,1024,1024) k2 | 10.12 | 8.52 | 4.08 | 1.93 | dataflow |
| (1,1,64,8192) k2 | 8.56 | 6.27 | 3.26 | 1.88 | dataflow |
| (2,16,96,96) k3 | 4.53 | 2.49 | 3.44 | 1.69 | compute / fixed cost |

Cause (lamp L6): a column-at-a-time read strides the page id by `tensor_in_w_tiles`; VGG's 4 → 2 of 8 DRAM banks
per column, and every plane starts at page 16·c ≡ 0 (mod 8), so all 64 cores hit the same two banks in lockstep.

After batching (defaults `READ_BATCH_TILES = 16`, `IN_BATCHES_IN_FLIGHT = 2`), µs:

| shape | aten_pool | cores | ttnn.clone of x (110 cores) | floor (prompt) |
|---|---|---|---|---|
| VGG (1,64,128,128) k2 | **10.23** (was 15.23) | 64 | 11.67 | 5.12–5.88 |
| (2,16,96,96) k3 | 4.88 (was 4.53) | 32 | 3.18 | — |
| (32,64,128) (2,4) | 4.52 | 32 | 3.07 | — |
| (1,1,1024,1024) k2 | 9.31 (was 10.12) | 96 | 11.22 | — |
| (1,1,64,8192) k2 | 5.85 (was 8.56) | 64 | 6.30 | — |
| (1,2,4096,64) (4,2) | 6.32 (was 7.21) | 64 | 5.98 | — |

VGG ablation after batching: full 10.41, no_compute 7.39, no_write 9.87, reads only 6.15 (≈ 500 GB/s aggregate:
the reads are at the DRAM rate), compute only 4.74, sync floor 1.96. The writer costs ≈ 0.5 µs (the last tile's
write); the rest is the block's serial structure (all reads → P2/P2b/P3 → writes on a one-block core).

Sweep (`test_aten_pool_knob_sweep.py`, READ_BATCH_TILES × IN_BATCHES_IN_FLIGHT): whole-footprint batches win VGG
(10.4 vs 11.7 at 2-column batches, 14.0 at 1-column), and extra depth does not move it; smaller batches are
0.3–0.9 µs better on (2,16,96,96) and 1024² (whose per-core plane bases already stagger the banks, so P1 overlap
pays). Defaults keep the VGG optimum. The k3 shape is 0.35 µs slower than at the Phase 0 reader (its 3×3
footprint becomes one batch, so P1 no longer overlaps the reads) — a recorded trade, not reverted.

#### Findings for later refinements
- What still binds VGG: the one-block-per-core schedule is serial (reads ≈ 4.2 µs at the DRAM rate, then compute
  payload ≈ 2.8 µs, then the last write ≈ 0.5 µs, on a ≈ 2 µs dispatch + init floor). Shortening it needs compute
  that overlaps the reads (e.g. P2 per output tile column as its input columns land), or cheaper passes (lamp L5
  DEST batching, fewer pass inits per block).
- A bank-aware batch choice (whole footprint only when per-core plane bases collide mod the bank count) would take
  the 0.3–0.9 µs left on 1024² / k3 without losing VGG.
- Limitation: Work Distribution cuts output tiles, not sub-tile output rows, so a single output tile's footprint
  must fit L1 (e.g. kernel = stride = 64 on a 2048² plane does not); `solve_blocks` raises NotImplementedError then.

## Refinement 1 — Edges: non-aligned planes, padded and dilated windows
- **Date**: 2026-12-04
- **What was done**: SUPPORTED adds `window: padded, dilated` and `alignment: non_aligned` (2-D max, values only,
  bfloat16). Knob-turn as planned: masks plus geometry on the unchanged `separable_gather` schedule, no new topology,
  no new CB.
  - Reused: the whole block schedule, the batched trid reader and the writer (unchanged), `axis_footprint` /
    `axis_block` (pre / post identity tile-rows were already sized at Phase 0 and pushed unwritten), the tap offsets
    (padding, ceil_mode overhang and dilation taps already land on the right RM rows), the program descriptor's
    single CT-arg list.
  - Added: six shared CT args (`W%32`, `H%32`, `fill_identity_w/h`, `OH%32`, `OW%32`), each 0 on a tile-aligned plane
    with inside windows, so that geometry compiles the Phase 0 code path (`if constexpr`). In the compute kernel:
    - P1: in the tensor's last input tile column, the transposed tile's rows ≥ `W%32` (x's tile padding) become −inf.
    - P2b: in the last input tile row, rows ≥ `H%32` become −inf. x's +inf tile padding never enters a window.
    - Identity tile-rows: when a valid window reaches outside the input (`reads_identity_rows`: padding, or a last
      window past the input), every non-data tile-row of `cb_cols_rm` / `cb_wpool_rm` (pre, ragged filler, post) is
      packed from one −inf DEST block per region (`push_identity_rows`; `pack_untilize_dest` resets its DEST counters
      per call, so one fill serves every column block and tile-row).
    - P3: rows ≥ `OH%32` and columns ≥ `OW%32` of the edge output tiles become 0 (the output's tile padding).
  - Every selection is a predicated SFPU store of the constant (never a multiplied mask, so inf·0 = NaN cannot arise).
- **Deviation from op_design.md (R2 plan: `Where` + writer-generated `cb_edge_masks` tiles)**: the selections are
  positional SFPU code (raw SFPI, two routines in `aten_pool_compute.cpp`) using the per-lane position `vConstTileId`
  (row in the 4-row band = id >> 4, column = (id & 0xE) + parity: the lane layout tt-llk's `ckernel_sfpu_sinkhorn` /
  `block_max8` use), in face order for P1/P2b and in tilize row order (tile row q = DEST rows 2q, 2q+1) for P3.
  Reason: P3's unpacker is in strided-tilize mode at the `cb_wpool_rm` gather pitch, so a 32×32 mask tile cannot be
  unpacked beside the taps without reprogramming the tilize unpacker per edge tile; and a positional select needs no
  constant tile, no CB, no unpack per edge tile and no writer-side tile fill (a −inf mask tile is mostly non-zero
  words, which the writer would have to store from the RISC). `l1_ledger.md` records `cb_edge_masks` as not allocated.
- **Accuracy achieved**: bit-exact (torch.equal; output tile padding all zeros) on every case: golden `vgg16_pool1`
  `(1,64,224,224)` k2 and `resnet50_stem` `(1,64,112,112)` k3 s2 p1, and the 25 cases of `test_aten_pool_edges.py`
  (PCC = 1.0, relative RMS = 0).
- **Golden test progress**: 5 / 5 supported cells pass (3 Phase 0 + `vgg16_pool1` + `resnet50_stem`), plus the
  contract test; the indices-carrying edge items (`test_padding[...]`, `test_ties[across_tiles_padded]`) stay
  strict-xfail until Refinement 2; no XPASS drift (targeted `-k` slice; the harness runs the full suite).
- **Performance** (Blackhole p150b, DEVICE KERNEL DURATION, median of 3):
  - VGG `(1,64,128,128)` k2: 10.40 µs (Phase 0: 10.23 µs). Unchanged within noise: the aligned path compiles the
    same code, and the `ttnn.clone` reference moved ±5% between the two sessions.
  - **Stem `(1,64,112,112)` k3 s2 p1: 11.97 µs** (samples 11.97 / 12.13 / 11.90) on 64 cores, whole planes,
    62 pages: Refinement 3's baseline. `ttnn.clone` of x: 10.99 µs; prompt target ≤ 21 µs; DRAM floor 5.12–5.88 µs.
    With the edge selections compiled out (wrong output, timing only) it runs in 11.70 µs, so the edge work costs
    ≈ 0.27 µs (2%); the rest is the serial one-block-per-core schedule (reads, then P1–P3, then the last write) that
    Phase 0 measured on VGG. That is Refinement 3's lever, not the masks.
  - `vgg16_pool1` `(1,64,224,224)` k2: 26.86 µs (`ttnn.clone` 33.70 µs).
- **Issues encountered**: none in the kernels (first run bit-exact; clean under `--dev` watcher). One profiler run
  exited 1 without a CSV and did not reproduce in three reruns or under the watcher (transient). Notes for the bench:
  this checkout's `run_safe_pytest.sh` has no `--no-py-zones`, and `--profile` splits a spaced `-k` expression, so use
  node ids. Large windows on non-aligned planes (k up to the plane, OH = 1) still raise `NotImplementedError` from
  `solve_blocks` when one output tile's footprint exceeds L1 (pinned by a test), never OOM.
- **Tests added**: `test_aten_pool_edges.py` (25): the values-only twins of `test_padding[next_to_tile_padding,
  padded_taps_on_tile_padding, ceil_drops_last_window, all_neg_inf_windows, no_input_element]` and
  `test_ties[across_tiles_padded]`; the two golden cells; partial-lane thresholds (W%32 = 5, H%32 = 13, OH%32 = 31,
  OW%32 = 29); dilation with and without padding; padding 33 (two pre tile-rows); one plane split across the grid and
  a 1000² plane L1 cuts into bands; unbatched input; output in L1; the too-large window; and knob turns with edges
  (`BLOCK_PLANES` 2 / 3 with ragged plane groups, `L1_CB_BUDGET`-forced ragged cuts with padding, ceil_mode and
  dilation). `test_aten_pool_perf.py` gains the stem and `vgg16_pool1`.

## Refinement 2 — Indices and the 32-bit datapath: return_indices, float32, int32
- **Date**: 2026-12-04
- **What was done**: SUPPORTED adds `return_indices: True` and `dtype: float32, int32` (2-D max, every window /
  alignment value of Refinement 1). Knob-turn as planned: compile-time variants `MAX_BF16_IDX`, `MAX_F32[_IDX]`,
  `MAX_I32[_IDX]` on the unchanged `separable_gather` block schedule (same work split, same reader).
  - Reused: the block schedule and all four passes (P1/P2b `transpose_tile`, which already takes the 32-bit
    unpack-to-dest + `transpose_dest` path for a 32-bit CB; P2/P3's strided tilize gather, which unpacks a 32-bit CB
    straight to DEST), the edge selections and identity tile-rows, `axis_footprint` / `solve_blocks`, the single
    CT-arg list.
  - Added:
    - **Variants** (`aten_pool_program_descriptor.Variant`, CT args 38–45): 32-bit DEST whenever values are 32-bit or
      indices are carried. Every 32-bit CB is **Int32-labelled**, so the unpacker and packer move its bits raw
      (float32, int32 and index bit patterns alike) and value and index taps share one configuration. MAX_BF16 keeps
      16-bit DEST and compiles the Refinement 1 code path (`if constexpr`).
    - **Torch-rule compare-select fold** (raw SFPI, one routine, INT32 loads / stores). The key modes:
      - float32, and bfloat16 widened: `SFPGT` (sign-magnitude order on raw bits, pinned on device by
        `test_aten_pool_sfpu_semantics_debug.py`). A NaN candidate always wins and enters the state as 0x7FFFFFFE,
        which no non-NaN beats. `+0` does not beat a `−0` state. Subnormals are compared as they are.
      - int32: `SFPGT` of a sign-magnitude key (`a ^ 0x7FFFFFFF` if negative). The sfpi `vInt >` is an `SFPIADD`
        subtract that overflows on |a − b| ≥ 2^31, which the probe showed on device.
      - The fold's constants sit in the SFPU's programmable constant registers (−3 of 16 SFPU instructions per row,
        −6 to −10% device time on the 32-bit variants).
    - **Index**: P2 forms each tap's candidate index from the lane position (`(32 HT + c)·W + (32 JT + r)·sW − pL +
      b·dW`; integer multiplies by compile-time constants are shift-adds); P2b transposes the index tiles with the
      values into `cb_wpool_idx_rm`; P3 gathers index taps with the value taps' row offsets. **START fix-up** (P3,
      last): an output whose value is the identity (−inf; INT_MIN for int32) gets torch's start index `ih0·W + iw0`
      (window start moved past the padding by whole dilation steps), which also covers windows with no input element.
      Output tile padding (values and indices) is zeroed by selection.
    - CBs `cb_wpool_idx_tiles` (5), `cb_wpool_idx_rm` (6), `cb_out_idx_tiles` (7); alias group A with mixed page sizes
      (`alias_pages_wpool`). The writer writes each output tile's index tile beside its values; the entry point
      returns `(values, indices)` from one `generic_op`.
- **Deviations from op_design.md**:
  - No `cb_index_base` (writer-generated BASE_W / START tiles). The SFPU computes the positions from `vConstTileId`,
    as Refinement 1 did for the masks: a constant tile cannot be unpacked beside the strided-tilize gathers.
  - Int32 labels instead of Float32 labels for every 32-bit CB: the same bits move, with no float format in the path.
  - MAX_BF16_IDX keeps `cb_cols_rm` bfloat16 (P2 gathers it through srcA into 32-bit DEST), half the L1 and gather
    bytes of a widened copy.
- **Issues encountered**:
  - `state_configure` (called by `tilize_init` / `transpose_init`) is a no-op in production builds, so the pass inits
    never reprogram data formats. MAX_BF16_IDX (bfloat16 x / `cb_cols_rm` / values out, Int32 elsewhere) switches the
    srcA and pack formats explicitly at each pass boundary (`switch_formats`, compiled out elsewhere).
  - Blackhole `pack_reconfig_data_format` re-derives the packer strides for `PackMode::Default`, whose face (z) stride
    is half the Tilize-mode one. After P3's per-tile bfloat16 → Int32 switch, faces 2–3 of every index tile were read
    from tile rows 8–15: wrong indices for output rows 16–31 of every tile, with exact values. Pinned by the
    deterministic index maps in `test_aten_pool_indices_debug.py`; fixed by re-arming
    `llk_pack_init<PackMode::Tilize>` after the switch. (A detour first suspected the bfloat16 srcA gather; routing it
    through an Int32 `cb_cols_rm` changed nothing, which isolated the pack.)
- **Accuracy achieved**: bit-exact on every case (values equal torch's, float32 bit for bit with −0.0, NaN where
  torch's is NaN; indices equal torch's; zeros in both outputs' tile padding): PCC = 1.0, relative RMS = 0. Shapes: the
  8 golden cells, the 14 regression items, the 70 cases of `test_aten_pool_indices.py` (including 1024² and 1000²
  planes, 512 planes, NaN / signed-zero / int32-label inputs), and 1024², 64×8192, 4096×64 planes in every variant.
- **Golden test progress**: all 22 cells this refinement names pass: `segnet_indices`, `k4s4_128`,
  `inception_stem_pool`, `golden_k3x2`, `googlenet_pool_ceil`, `golden_dilated`, `resnet50_stem` (float32, indices),
  `label_pool` (int32, indices); `test_ties[aligned_2x2, aligned_3x3, across_tiles_padded, float32, int32,
  signed_zero]`; `test_nan_inf[max_indices, max_values, max_dilated]`; `test_padding[next_to_tile_padding,
  padded_taps_on_tile_padding, ceil_drops_last_window, all_neg_inf_windows, no_input_element]`.
  - Targeted slice (all 13 2-D max golden cells + `test_regression.py`): 28 passed, 12 xfailed (avg / adaptive /
    3-D), 0 failed, no XPASS.
  - Golden suite overall: 28 / 52 items supported and passing (13 / 25 cells + 14 numerics items + the contract test).
  - Unit directory: 162 / 162 prior tests + 1 strict xfail unchanged.
- **Performance** (Blackhole p150b, DEVICE KERNEL DURATION, one fresh-cache run each):
  - bfloat16 values-only is unchanged within noise: VGG `(1,64,128,128)` k2 10.38 / 10.45 µs (Refinement 1: 10.40);
    the stem `(1,64,112,112)` k3 s2 p1 12.04 / 11.84 µs (Refinement 1: 11.90–12.13).
  - New variants, the guard set of Refinements 3 and 9 (`test_aten_pool_perf.py::test_perf_aten_pool_variants`):

    | Shape / variant | µs |
    |---|---|
    | stem bf16 + indices | 31.0 (stock reference 55.9) |
    | stem float32 | 29.5 |
    | stem float32 + indices | 39.7 |
    | `label_pool` int32 + indices (8 cores) | 6.7 |
    | VGG bf16 + indices | 23.5 |

  - Ablation, stem (`test_aten_pool_ablation.py::test_ablation_variants`), µs:

    | Variant | full | no_compute | no_dm | sync_only |
    |---|---|---|---|---|
    | bf16 + indices | 30.7 | 10.5 | 22.8 | 2.8 |
    | float32 | 29.4 | 14.0 | 18.2 | 2.1 |

    The indices path is compute-bound (≈ 20 µs of payload). Levers for Refinement 9:
    - ~13 SFPU instructions per row per fold step, plus the index add and store.
    - P3 gathers two taps per step through unpack-to-dest, each serialized behind the SFPU.
    - The START fix-up per output tile.
    - P2b transposes twice the tiles.
    - MAX_BF16_IDX's two pack reconfigs + Tilize re-init per output tile.

    Possible cuts:
    - Keys at the source (int32: one key transform per input tile instead of two per tap).
    - Skip the fix-up on interior tiles when the input can hold no identity value.
    - DEST batching.
    - Pack all value tiles, then all index tiles.
- **Tests added**:
  - `test_aten_pool_indices.py` (70): every new variant × 6 window geometries, many blocks per core (512 planes),
    plane groups with indices, L1-budget-forced cuts with indices, float32 NaN / −inf / signed zero, int32 labels,
    output in L1, unbatched input, large planes, the too-large window (`NotImplementedError`) in every variant.
  - Debug, kept: `test_aten_pool_sfpu_semantics_debug.py` (+ `debug_kernels/`; SFPGT / SFPIADD / equality semantics
    on raw 32-bit patterns) and `test_aten_pool_indices_debug.py` (deterministic index maps).
  - Perf benches: `test_perf_aten_pool_variants`, `test_ablation_variants`.

## Refinement 3 — Speed up the ResNet-50 stem max pool
- **Date**: 2026-12-04
- **What was done**: perf refinement, no SUPPORTED change. The stem `(1,64,112,112)` bfloat16 k3 s2 p1 goes from
  11.90 to 10.52 µs (−11.6%, same-session A/B, median of 3).
  - **Lever: overlap compute with the reads (streaming, lamps L1/L6).**
    - Reused:
      - the four passes and their folds, edges, the 32-bit datapath and indices;
      - the whole-plane split and the wide `cb_cols_rm` layout (rows = input columns, `block_in_h_tiles` wide), with
        alias group A;
      - the trid reader.
    - Added, reader: it reads whole input tile **rows** in batches of `in_rows_per_batch`, a divisor of
      `block_in_h_tiles` taken from `READ_BATCH_TILES`, which is now 8. On the stem and VGG that is two 2-row batches.
      Batches are row-major and land in a ring of `IN_BATCHES_IN_FLIGHT` slots. A new knob, `READ_BATCHES_ON_WIRE`
      (default 1), caps the batches issued but not landed.
    - Added, compute: when a batch is less than the plane's footprint, P1 and P2 run per batch as it lands (a "step").
      - P1 writes the batch's column block of every `cb_cols_rm` tile-row at an explicit address,
        `pack_untilize_dest_at`: raw `llk_pack_untilize_impl` with the same address and stride arguments
        `llk_pack_untilize` derives. `pack_untilize_dest` can only write at the CB write pointer, which earlier steps'
        pushes have moved.
      - P1's pushes become a progress count (`in_rows_per_batch` pages per tile-row), so P2 waits only for the
        tile-rows each output tile column reads.
      - Identity tile-rows are written whole at a plane's first batch. P1 uses about 4 tiles per DEST acquire
        (`P1_TILES_PER_ACQUIRE`).
      - P2 runs (batch, jt, row)-major.
      - P2b and P3 run once per block, each waiting per row on its input. P2b follows the block's last P2, so alias
        group A stays legal.
    - Single source: one batch per plane compiles the whole-block schedule.
  - **Lever: trimmed reads (lamp L7), parked.** `TRIM_PADDED_READS` reads only the valid faces of x's last tile row /
    column. It is correct and tested, but parked off as a measured null.
  - **Lever: grid occupancy (lamp L2), measured and rejected.** See the measurements below.
- **Accuracy achieved**: bit-exact everywhere (PCC = 1.0, relative RMS = 0).
  - Golden slice: all 2-D max cells (`resnet50_stem` bfloat16 and float32 + indices, `vgg16_pool1`, `label_pool`, …)
    plus the 2-D max `test_regression` items.
  - `test_aten_pool_streaming.py`: 91 cases. Every variant at 1, 2 and 4 rows per step, edges, plane groups, budget
    cuts, trimmed reads, and ring depth / batches on the wire.
- **Golden test progress**: targeted slice 28 passed, 12 xfailed (avg / adaptive / 3-D items), 0 failed, no XPASS,
  unchanged from Refinement 2. Unit directory: 206 correctness tests + 1 strict xfail pass.
- **Performance** (Blackhole p150b, DEVICE KERNEL DURATION). Same-session A/B against the pre-refinement op (this run's
  commit a549f0ef2e2), median of 3, µs:

  | Shape / path | Before | After | Change |
  |---|---|---|---|
  | **stem** bf16 (guard: `MAX_BF16` edges) | 11.90 | **10.52** | −11.6% |
  | VGG `(1,64,128,128)` k2 (guard: `MAX_BF16` aligned) | 10.32 | 9.17 | −11.1% |
  | stem bf16 + indices (guard: `MAX_BF16_IDX`) | 30.78 | 30.18 | −1.9% |
  | stem float32 | 29.27 | 25.81 | −11.8% |
  | stem float32 + indices (guard: `MAX_F32_IDX`) | 39.85 | 36.77 | −7.7% |
  | `label_pool` int32 + indices (guard: `MAX_I32_IDX`) | 6.77 | 6.77 | 0% |
  | VGG bf16 + indices | 23.54 | 22.37 | −5.0% |
  | `vgg16_pool1` `(1,64,224,224)` | 26.86 | 25.78 | −4.0% |
  | stem, output in L1 | 11.72 | 10.49 | −10.5% |
  | VGG, output in L1 | 10.12 | 9.15 | −9.5% |
  | Inception `(1,192,35,35)` k3 s1 p1 max | 14.97 | 12.96 | −13.4% |
  | k3s3_96, unbatched, 1024², 64×8192, 4096×64 | — | — | +0.3 to +0.8% (noise) |

  - **Stem ablation after**, µs: full 10.46, no_compute 7.04, no_write 10.16, reads only 6.14, no_dm 7.58, sync floor
    2.45 (before: 11.88 / 7.48 / 11.44 / 6.08 / 6.85 / 2.12).
  - **Timeline after**: batch 0 lands at ≈ 3.3 µs. Step 0 (P1 + P2 of rows 0–1) ends at ≈ 5.0 µs, as batch 1 lands. The
    remaining tail is P1 s1 pack → P2 s1 → P2b (pack-bound, 1.25 µs) → P3 (≈ 1.6 µs) → last write (≈ 0.3 µs).
  - **Occupancy (verifier note, measured)**: the stem at forced extents (`test_sweep_split`), median of 3:

    | Split | Blocks / cores | µs |
    |---|---|---|
    | whole planes | 64 / 64 | 10.46 |
    | bands | 128 / 110 | 16.34 |
    | chunks | 128 / 110 | 16.23 |
    | 1×1 tiles | 256 / 110 | 20.25 |

    Halo re-reads (+25–56%), twice the per-block fixed cost, and cores with two blocks outweigh the 46 extra cores.
    Whole planes stay.
  - **`cb_in_tiles`'s second slot (verifier note)**: now used on the perf shapes, by the second 2-row batch of the stem
    and VGG, and by the next block's prefetch on multi-block cores.
- **Issues encountered** (each measured, then replaced):
  1. **One-tile-wide row sections.** Streaming whole P1–P3 per input tile row on one-tile-wide `cb_cols_rm` sections made
     every untilize pack narrow: P1's pack went 1.78 → 3.04 µs, about 84 ns of drain per call plus 68 ns per tile.
     Each extra step also re-paid four pass boundaries (≈ +0.7 µs). It was slower than the baseline at every step size.
     It also caught a P3-readiness hang across plane boundaries, fixed and pinned by `test_streaming_plane_groups`.
  2. **Column streaming** (P1 per column batch, P2 per output tile column) kept the wide packs. But column batches
     concentrate on 4 of 8 DRAM banks: the reads took 7.7 vs 5.7 µs.
  3. **Two batches on the wire.** With rows plus two batches on the wire, the first batch still landed at about 85% of
     the read, because every core's requests share the banks. One batch on the wire fixed it (≈ half-way).
  4. **One-step shapes +2–5%.** First P1 version: a whole DEST-full per acquire delayed the packer's start, which cost
     one-step shapes 2–5%. About 4 tiles per acquire, matching the old per-column granularity, removed it.
  5. **`test_aten_pool_knobs.py::test_forced_cuts`** pins solved plans under artificial L1 budgets sized for the old
     column `cb_in_tiles`. All five budgets were re-derived (70→90, 20→24, 24→20, 18→16, 10→18 pages) to reproduce the
     same asserted plans with row batches. The asserted plans and the test's intent are unchanged.
- **Findings / next levers**:
  - The stem is now compute-chain-bound after the first batch lands. The math thread runs about 5.1 µs of payload:
    P2's two `BinaryMax` calls per W-pooled tile are about 65% of its math, and P3 is similar.
  - A fused kW-tap fold (one SFPU pass per tile) would take about 0.5 µs off the critical path. It needs
    hand-programmed SFPLOADMACRO sequences: `BinaryMax` already runs at 3 cycles/row through its macros, and a plain
    SFPI max3 is no faster. That is the next lever, not attempted here.
  - P2b is pack-bound (untilize, 1.25 µs) and P3 waits on it. The writer is off the critical path except the last
    tile's write (`no_write` −0.3 µs); the output's tile padding must be written as zeros, so writes cannot be trimmed.
- **Tests added**:
  - `test_aten_pool_streaming.py` (91): streaming correctness.
  - Benches: `test_aten_pool_knob_sweep.py::{test_sweep_stream, test_repeat_trim, test_sweep_split}`,
    `test_aten_pool_ablation.py::{test_ablation_variants[stem_bf16-*], test_zones_stream}`. `ATEN_POOL_ZONES` (a
    perf-only define) adds per-pass / per-step zones.

## Refinement 4 — 3-D pools (depth_fold)
- Date: 2026-12-04
- What was done: `SUPPORTED["nd"]` adds `"3d"` for every value supported so far: max, values and indices, bfloat16 /
  float32 / int32, inside / padded / dilated windows, both alignments. This is regime `depth_fold`, built as a scheme
  addition on the existing multi-plane block.
  - **Reused**:
    - `block_planes` sections in every block-sized CB (`cb_cols_rm`, `cb_wpool_tiles`, `cb_wpool_rm`, the index twins).
      A 3-D block's sections are its depth taps.
    - The reader / P1 / P2 / P2b per-plane path, streaming included, unchanged.
    - The ragged-plane-group handling: absent sections are pushed unwritten, and the rings close per block.
    - P3's gather / fold taps.
  - **Added, host** (`aten_pool_program_descriptor.py`):
    - `DepthFold` (D, OD, kD, sD, pD, dD). H and W read `kernel[-2:]`.
    - `_plan(..., depth)`: `sections = kD`, and one unit per output plane `(n, c, od)` × band × chunk, spread over the
      grid by `split_work_to_cores` like 2-D planes. Step B's fit predicate counts the `kD` sections through every
      block-sized CB.
    - CT args 49–55. 2-D passes the identity fold, so `depth_fold = 0` compiles it out.
  - **Added, kernels**:
    - `decode_block` 3-D branch. Output plane `(nc, od)`; its depth taps inside x form a contiguous run `e_lo..e_hi`,
      compacted to sections `0..n-1` (`dD` input planes apart). `Block` gains `out_plane0`, `n_out_planes` and `d0`.
    - Reader: section `p`'s plane is `plane0 + p·dD`. Writer: loops the block's output planes.
    - P3: `gather_fold_sections[_indexed]` folds the H taps of every section in `(e, a)` order. That is W, then H, then
      D: torch's `(d, h, w)` order, so ties keep the earliest plane and the last NaN wins.
    - Index flat in D·H·W: P2's tap offset adds `(d0 + p·dD)·H·W`, and the START fix-up adds the window's depth start
      (moved past the depth padding) times H·W.
    - An output plane with no depth tap inside x (depth dilation stepping over D) is the identity, indexed by START.
  - **Deviation from the ledger plan** (`l1_ledger.md`, depth-sections row): the sections stay in alias group A.
    - The schedule is the 2-D multi-plane block's: P1/P2 for every section, then P2b, then P3. So `cb_cols_rm`'s
      lifetime still ends before P2b's, and each pass inits once per block, not once per section.
    - The cost: `kD·max(cols, wpool)` sections in the group instead of `cols + kD·wpool` (equal on C3D).
- Accuracy achieved: bit-exact. PCC = 1.0 and relative RMS = 0 on every 3-D case: `test_aten_pool_3d.py` (71 cases,
  every variant), golden `c3d_pool` `(1,64,8,56,56)` k2 bf16 + indices, `test_ties[planes_3d]` `(1,2,4,32,32)`, and
  `test_nan_inf[max_3d]` `(1,2,4,20,20)` float32.
- Golden test progress:
  - 31 / 52 golden items supported: 28 before, plus the 3 named 3-D items. The other 21 are strict-xfail (avg /
    adaptive modes).
  - Targeted slice (3-D cells + 2-D representatives `vgg_pool_128`, `resnet50_stem` bf16 and f32 + indices,
    `golden_dilated`, `label_pool`): 8 passed, 2 xfailed (`avg3d_padded`, `adaptive_max3d`: mode not yet supported),
    0 XPASS.
  - Unit regression net (`test_aten_pool{,_edges,_indices,_streaming,_knobs,_extended}.py`): 233 passed, 1 strict
    xfail (unchanged).
- Performance (Blackhole p150b, DEVICE KERNEL DURATION, one fresh run each):
  - **2-D unchanged.** Same-session before / after: VGG `(1,64,128,128)` k2 9.26 → 9.24 µs; stem 10.48 → 10.47 µs.
  - **3-D, new path.** C3D `(1,64,8,56,56)` k2: values 17.55 µs (`ttnn.clone` of x 22.56 µs), indices 33.75 µs.
    `(1,32,8,56,56)` k3 s2 p1, values: 18.42 µs.
  - **C3D ablation, values** (µs): full 18.2, no_compute 14.2, no_write 16.7, reads only 12.3, no_dm 9.4, sync floor
    3.6. It is read-bound (4 MiB at the op's ≈ 340 GB/s read rate), with about 6 µs of the compute chain and the
    write exposed: the last block's P1–P3, and cores with 3 blocks against an average of 2.33.
  - **C3D ablation, indices** (µs): full 33.3, compute + sync 25.6, reads only 12.8. It is compute-bound, the same
    profile as the 2-D `MAX_BF16_IDX` path (Refinement 9's target).
  - **Reader ring sweep on C3D** (`test_sweep_ring_3d`): `IN_BATCHES_IN_FLIGHT` 2–6 and `READ_BATCHES_ON_WIRE` 1–3
    give 17.2–19.4 µs for values and 32.8–35.4 µs for indices. More batches on the wire is slower, so the defaults
    (2, 1) stay.
- Issues encountered: none. The first device run of each case passed. `scripts/run_safe_pytest.sh` in this checkout
  takes no `--no-py-zones`, and splits a `-k` expression with spaces (so pass node ids instead).
- Findings / next levers (not attempted; out of this refinement's scope):
  - The output-depth ring, which reuses sections across `od`, would remove the `kD/sD` re-reads of overlapping depth
    windows. It is the design's deferred knob-turn; C3D has no re-reads.
  - Several output planes per 3-D block (`BLOCK_PLANES` is 2-D only) would amortize the four pass inits. But on C3D's
    256 one-tile planes over 110 cores it worsens the 3-vs-2.33 block imbalance.
  - The indices path is compute-bound like the 2-D `MAX_*_IDX` paths (Refinement 9).
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_pool/test_aten_pool_3d.py` (71). It covers:
    - every variant × {k2 aligned, k3 s2 p1, depth-only k3 s1 p1, kD = 1, ceil overhang in depth, dilation in every
      dim};
    - no depth tap inside x;
    - numerics twins: ties, NaN, −inf, −0, int32 labels;
    - C3D-sized calls; many blocks per core; unbatched (C, D, H, W); budget-forced cuts; streaming; output in L1;
    - the host plan's section count.
  - Benches: `test_aten_pool_perf.py::test_perf_aten_pool_3d`, `test_aten_pool_ablation.py::test_ablation_3d`, and
    `test_aten_pool_knob_sweep.py::test_sweep_ring_3d`.

## Refinement 5 — Average pooling (mode avg)
- Date: 2026-12-04
- What was done: `SUPPORTED["mode"]` adds `"avg"`: 2-D and 3-D, bfloat16 and float32 (int32 averages stay a
  `ValueError`, torch's INVALID), inside and padded windows, both alignments, `count_include_pad` and
  `divisor_override` (negative included). These are variants `AVG_BF16` / `AVG_F32` on the unchanged
  `separable_gather` / `depth_fold` schedule (knob-turn, as planned).
  - **Reused**:
    - every pass (P1 / P2 / P2b / P3), the streaming reader, the work split and block solve;
    - Refinement 2's 32-bit datapath: 32-bit DEST, Int32-labelled raw-bit CBs, the mixed-format pass switches
      (`AVG_BF16` has `MAX_BF16_IDX`'s value formats without the index CBs);
    - the edge selections and identity tile-rows, with identity `+0.0` instead of −inf;
    - Refinement 4's depth sections (the depth taps inside x are summed in P3).
  - **Added**:
    - Host: `Variant.avg` (32-bit DEST for both dtypes), `recip_bits(d)` (float32's correctly rounded `1/d`, integer
      long division, for `divisor_override` of any int), CT args 56–58 (`avg`, `count_include_pad`, the override's
      reciprocal bits; all 0 for max, so a max geometry compiles one program whatever avg's arguments are).
    - `aten_pool_common.hpp`: the device `recip_bits` (constexpr and runtime) and `AvgAxis<n, o, k, s, p>`, torch's
      per-window element count with its full-window range.
    - Compute, raw SFPI: `avg_add` (float32 add of a tap on raw bits) and `avg_finish`. `avg_finish` is the last
      tap's add fused with the per-tile-row factor and AVG_BF16's integer RNE. P2 scales the W sums by `1/Dw(j)`.
      P3 scales the H (and depth) sums by `1/(Dh(i)·Dd(od))`, or by the override's reciprocal.
    - The finish is threaded through the shared `gather_fold` / `gather_fold_tap` / `gather_fold_sections`
      (`NoFinish` for max, which leaves the max fold unchanged).
  - **Deviations from op_design.md** (recorded there and in `l1_ledger.md`):
    - No `cb_recip`: the separable factor comes from each tile row's output index. It is a compile-time constant for
      full windows; tiles holding an edge window take a per-row-pair path whose `recip_bits` the RISC computes.
    - Raw SFPI instead of `AddBinary` / `MulBinary` / `Typecast`. The helpers load DEST in the default SFPU mode,
      which follows the Int32 source format; a reciprocal tile would need an unpack beside the strided-tilize
      gathers. The fusion also gives one SFPU pass per last tap instead of three.
- Accuracy achieved: torch's values on the golden shapes (one probe each, x's tile padding poisoned with +inf):

  | Shape | dtype | PCC | rel. RMS | equal to torch | max error / bound |
  |---|---|---|---|---|---|
  | `inception_branch_pool` `(1,192,35,35)` k3 s1 p1 | bf16 | 0.9999986 | 1.66e-3 | 99.76% | — |
  | `inception_branch_pool` | f32 | 1.0000000 | 8.3e-8 | 28.6% | 0.43 |
  | `densenet_transition` `(1,128,56,56)` k2 | bf16 | 0.9999986 | 1.68e-3 | 100% | — |
  | `resnetd_avg_down` `(2,64,15,15)` k2 ceil, !cip | bf16 | 0.9999986 | 1.69e-3 | 100% | — |
  | `golden_avg_divisor` `(1,3,9,9)`, override 2 | bf16 | 0.9999985 | 1.73e-3 | 100% | — |
  | `avg3d_padded` `(2,16,6,30,30)` k3 s2 p1 | f32 | 1.0000000 | 8.4e-8 | 23.3% | 0.28 |
  | `avg3d_padded` | bf16 | 0.9999986 | 1.67e-3 | 99.88% | — |

  - The rel. RMS of bfloat16 is its own rounding against the float64 average.
  - Every output under the golden exact rule (power-of-two divisors) is torch's value, rounded once to nearest even:
    densenet 100,346, resnetd 8,192, golden_avg_divisor 243.
  - The float32 error stays within 0.43× the golden bound `2·sqrt(n)·2^-23·M`.
- Golden test progress: all 11 cells this refinement names pass.
  - The cells: golden `inception_branch_pool`, `densenet_transition`, `resnetd_avg_down`, `golden_avg_divisor`,
    `avg3d_padded`; `test_padding[avg_padded_taps_on_tile_padding, avg_overhang_on_tile_padding,
    divisor_count_include_pad, divisor_real_elements, divisor_override_negative]`; `test_nan_inf[avg]`.
  - Targeted slice (the 11, plus `vgg_pool_128`, `resnet50_stem` bf16 and f32 + indices, `c3d_pool` and the contract
    test): 16 / 16 passed.
  - Golden support is 42 / 52 items. The remaining 10 are the adaptive modes (Refinement 7), strict-xfail.
  - Unit regression net (`test_aten_pool{,_edges,_knobs,_extended,_indices,_streaming,_3d}.py`): 304 passed, 1 strict
    xfail (unchanged).
- Performance (Blackhole p150b, DEVICE KERNEL DURATION, one fresh-cache run each):
  - **Max variants unchanged.** Same-session A/B against Refinement 4's op (this run's commit 8a9d082cc1a), µs:

    | Shape / path | R4 | R5 |
    |---|---|---|
    | VGG `(1,64,128,128)` k2 | 9.23 | 9.18 |
    | stem | 10.43 | 10.40 |
    | stem bf16 + indices | 30.43 | 30.25 |
    | stem f32 + indices | 37.19 | 37.17 |
    | `label_pool` | 6.92 | 6.90 |
    | C3D | 17.95 | 18.03 |

  - **Avg baselines** (Refinement 6's starting point), µs; `ttnn.clone` of x in brackets:

    | Shape | µs |
    |---|---|
    | Inception branch pool bf16 (target ≤ 28) | **19.6** (8.5) |
    | Inception branch pool f32 | 27.2 (15.9) |
    | DenseNet transition bf16 | 8.9 (7.0) |
    | ResNet-D avg_down bf16 (edge windows) | 7.7 (1.8) |
    | `avg3d_padded` f32 | 9.7 (4.6) |

  - **Ablation, Inception branch pool**, µs:

    | Variant | full | no_compute | no_write | reads only | no_dm | sync floor |
    |---|---|---|---|---|---|---|
    | AVG_BF16 | 19.8 | 12.0 | 19.2 | 6.9 | 15.1 | 3.3 |
    | AVG_F32 | 26.8 | 24.4 | 26.1 | 12.6 | 16.8 | 2.9 |
    | max bf16, same geometry | 13.7 | 12.1 | 13.2 | 6.8 | 9.1 | 3.0 |

    - AVG_BF16 is compute-heavier than balanced: compute + sync 15.1 against DM + sync 12.0. The float32 partials and
      sums add about 6 µs of compute over the max's 32-bit-free path: 32-bit DEST (half the tiles per acquire in
      P1 / P2b), P2b untilizing 32-bit tiles, and one SFPU load / add / store pass per tap.
    - AVG_F32 also moves twice the bytes: its write alone costs about 12 µs when nothing overlaps it.
    - Levers for Refinement 6: `BLOCK_PLANES` > 1 (192 planes of 2 × 2 tiles on 110 cores), gathering all the taps
      before one SFPU pass, and prefetching the next block.
- Issues encountered:
  - The first build of the per-row edge-factor path hit an internal compiler error in the SFPI compiler's
    `rvtt_live` pass: a `v_if` lane select under a runtime scalar `if` in a loop. It was replaced by a branch-free
    integer select (`fa ^ ((fa ^ fb) & upper)`). It only showed where the path is live (`count_include_pad = False`
    with padding, a clipped ceil overhang); elsewhere the compiler drops it.
  - Nothing else: every case passed on its first device run once it compiled.
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_pool/test_aten_pool_avg.py` (84):
    - both variants × 15 divisor geometries (count_include_pad or not, ceil overhang, override ±, kH = 1 / kW = 1,
      non-square, k7, k33);
    - the golden cells and dtype twins;
    - numerics twins: NaN / inf, divisors on ones, ties-to-even, signed zero;
    - 3-D × 7 geometries;
    - knob turns: many blocks per core, plane groups, budget-forced cuts (edge windows in ragged blocks), streaming,
      a 1000² plane, unbatched, the output in L1;
    - the host `recip_bits`.
  - Benches: `test_aten_pool_perf.py::test_perf_aten_pool_avg` and `test_aten_pool_ablation.py::test_ablation_avg`.

## Refinement 6 — Speed up Inception-v3's branch average pool
- Date: 2026-12-04
- What was done: perf refinement, no SUPPORTED change. Inception-v3's branch pool `(1,192,35,35)` bfloat16 k3 s1 p1
  `count_include_pad` (golden `inception_branch_pool`) goes from 19.74 to 13.88 µs (−29.7%, same-session A/B against
  Refinement 5's op). Its float32 twin goes from 27.12 to 20.40 µs (−24.8%).
  - **Starting profile** (zones, a core with two of the 192 planes): the first read batch landed at ≈ 5.1 µs. Each plane
    then cost ≈ 7 µs of compute: P3 3.6 µs (≈ 900 ns per output tile), P2 1.8, P2b 1.3–1.6, P1 0.4–1.0.
  - **Batched tap gather (avg).**
    - Cause: a 32-bit tap unpacks straight to DEST, and the datacopy that hands its slot to the unpacker waits for the
      SFPU to go idle (`math_unpack_to_dest_math_ready`). So the per-tap fold serialized every unpack behind the previous
      tap's SFPU pass.
    - Change: `gather_sum` gathers a fold's taps into DEST slots `AVG_TAPS_PER_PASS` (CT arg 59, default 4 = the 32-bit
      DEST's slots) at a time, then sums each chunk in one SFPU pass. The adds keep tap order, so results are bit for bit
      the per-tap fold's; 2 is the per-tap schedule.
    - −1.0 µs. Replaces `avg_add` and the single-candidate finish.
  - **SFPU row scope (avg, lamp L8).** Stub experiments split P3 per plane: 3 gathers 1.4 µs, the SFPU sum + scale + RNE
    pass 1.7 µs, finalize 0.2 µs.
    - Change: the passes now run only on the sfpi rows holding outputs in the tensor's last output tile along the pooled
      axis (`aten_pool_sfpu_rows`). On Inception that is 3 of 32 rows in half the tiles; P3 already zeroes the rest by
      selection.
    - −1.9 µs.
  - **Interleaved unit order (`INTERLEAVE_UNITS`).**
    - Cause: `split_work_to_cores`' contiguous ranges gave core i planes 2i and 2i + 1. Every core's first read batch
      (pages 8i .. 8i + 3) therefore landed on DRAM banks 0–3 of 8.
    - Change: core k of N now owns units k, k + N, … (the same counts), through a new runtime unit stride in all three
      kernels. The first wave spans every bank.
    - The first batch now lands at ≈ 3.3 µs: −1.7 µs bf16, −3.9 µs f32. No guard is slower (DenseNet −0.15 µs).
  - **Row-pair SFPU interleave (avg).** Each sfpi row of a sum / finish is one serial dependency chain (the disassembly
    shows 7–12 dependent instructions per row). Two rows' instructions are now interleaved so each fills the other's
    stalls. −0.5 µs, bit-identical.
  - **Identity tile-rows once (`IDENTITY_ROWS_ONCE`, CT arg 60).**
    - When it applies: windows read identity rows, a core owns several blocks, every block's footprint is the same
      (`AxisFootprint.uniform`), and the two RM buffers fit `L1_CB_BUDGET` apart.
    - Change: `solve_blocks` un-aliases `cb_cols_rm` / `cb_wpool_rm`. P1 / P2b pack a section's identity tile-rows only
      in the core's first block that has the section valid; later blocks push those pages unwritten.
    - −0.6 µs bf16 (Inception, 68 → 84 KiB of L1). f32 is DM-bound: unchanged.
  - **Measured and left at their defaults (live knobs):**
    - `BLOCK_PLANES` 2 / 3, with block steps or per-plane steps: 15.2–18.2 µs against 14.4.
    - `READ_BATCHES_ON_WIRE` 2: +0.5–1.4 µs.
    - `IN_BATCHES_IN_FLIGHT` 4: within noise.
    - One input tile row per batch (row streaming): +1 µs.
    - `TRIM_PADDED_READS`: +0.4 µs. Each plane's full first tile keeps its bank the busiest, so cutting bytes on the
      other banks does not shorten the read.
  - **Reused:** every pass, the block schedule, the streaming reader, the CB plan (`_plan` is still the single source; it
    gains an `identity_rows_once` layout), and the edge selections that zero the rows the scope skips.
  - **Added:**
    - `gather_tap_to` (a runtime slot), `gather_sum`, `avg_sum_row_pair` / `avg_sum` / `avg_finish<…, n_rows>`.
    - CT args 59–60 and the runtime unit stride.
    - Host knobs `AVG_TAPS_PER_PASS`, `INTERLEAVE_UNITS`, `IDENTITY_ROWS_ONCE`, each single-source in the program
      descriptor.
- Accuracy achieved: unchanged from Refinement 5, since every change keeps the add order. Probes with x's tile padding
  poisoned to +inf:
  - `inception_branch_pool` bf16: PCC = 0.9999986, relative RMS = 1.66e-3 (bfloat16's own rounding), 99.76% equal to
    torch.
  - float32: PCC = 1.0000000, relative RMS = 8.4e-8.
  - `densenet_transition`: 100% equal to torch (the exact ties-to-even cell).
- Golden test progress:
  - Targeted slice: 20 / 20 passed. It covers every avg cell (`inception_branch_pool`, `densenet_transition`,
    `resnetd_avg_down`, `golden_avg_divisor`, `avg3d_padded`) and `test_nan_inf[avg]`.
  - Also `test_padding[avg_*, divisor_*, next_to_tile_padding]` and `test_ties[aligned_3x3]`.
  - Max representatives: `vgg_pool_128`, `resnet50_stem` bf16 and f32 + indices, `label_pool`, `c3d_pool`,
    `googlenet_pool_ceil`, plus the contract test.
  - Golden support is unchanged at 42 / 52; the 10 adaptive items stay strict-xfail (Refinement 7).
  - Unit net: 392 passed + 1 strict xfail, plus the 16 new cases.
- Performance (Blackhole p150b, DEVICE KERNEL DURATION). Guard set `test_aten_pool_perf.py::test_perf_guard`, one
  representative per kernel path × output placement. Same session, Refinement 5's op files (commit 5204a2d748b) against
  this one (mean of two runs), µs:

  | Guard (path) | R5 | R6 | Change |
  |---|---|---|---|
  | **Inception avg bf16** (`AVG_BF16`, DRAM) | 19.74 | **13.88** | −29.7% |
  | Inception avg bf16, output in L1 | 19.74 | 13.79 | −30.1% |
  | Inception avg f32 (`AVG_F32`) | 27.12 | 20.40 | −24.8% |
  | DenseNet transition avg bf16 | 8.72 | 8.20 | −6.0% |
  | ResNet-D avg_down bf16 (edge windows, ceil overhang) | 7.71 | 6.91 | −10.3% |
  | `avg3d_padded` f32 (3-D avg) | 9.56 | 8.37 | −12.5% |
  | Inception max bf16 (same geometry) | 13.39 | 11.33 | −15.3% |
  | 256-plane padded max + indices (identity once) | 25.43 | 24.09 | −5.3% |
  | VGG k2 (`MAX_BF16` aligned), DRAM / L1 | 9.20 / 9.21 | 9.23 / 9.20 | +0.3% / −0.1% |
  | stem (`MAX_BF16` edges), DRAM / L1 | 10.43 / 10.48 | 10.48 / 10.45 | +0.4% / −0.2% |
  | stem bf16 + indices (`MAX_BF16_IDX`) | 29.77 | 30.04 | +0.9% (noise) |
  | stem f32 + indices (`MAX_F32_IDX`) | 36.93 | 37.02 | +0.2% |
  | `label_pool` (`MAX_I32_IDX`) | 6.92 | 6.89 | −0.5% |
  | C3D values / indices (3-D max) | 18.12 / 32.93 | 17.90 / 33.36 | −1.2% / +1.3% (noise) |

  - Inception bf16 now (zones, a two-plane core): the first read lands at ≈ 3.4 µs. Each plane then costs ≈ 4.9 µs: P1
    0.3–0.7, P2 1.0, P2b 1.1, P3 2.4. The last write adds ≈ 0.5 µs.
  - Ablation, µs:

    | Variant | full | no_compute | no_write | reads only | no_dm | sync floor |
    |---|---|---|---|---|---|---|
    | AVG_BF16 | 14.9 | 10.1 | 14.4 | 5.6 | 11.8 | 3.4 |
    | AVG_F32 | 21.0 | 18.0 | 20.4 | 10.0 | 13.9 | 2.9 |

  - The writer is off the critical path except the last tile's write (no_write −0.5 µs), so it got no batching twin. AVG_F32
    is now data-movement-bound: 6 MiB moved, against 16.4 µs for `ttnn.clone`.
- Issues encountered:
  - The SFPU row scope first tripped an SFPI compiler internal error (`rvtt_synth_renumber`,
    `gimple-rvtt-synth.cc:485`) in the per-row edge-factor path (`test_numerics[signed_zero]`, `(1,2,40,40)` f32
    `count_include_pad = False`). That path now keeps all 16 row pairs; it runs only on tiles holding an edge window.
  - One ResNet-D reading of 4.91 µs did not reproduce (7.2–7.3 µs in four later runs).
  - Some `--profile` runs dropped the host-side CSV columns or the tracy capture; re-run.
- Findings / next levers (not attempted):
  - P3 is half of a plane's compute. Its floor is the per-tap 32-bit unpack-to-dest handshake (≈ 75 ns per extra tap,
    ≈ 200 ns per tile with one tap), plus ≈ 13 SFPU instructions per output row pair.
  - Fusing P2b into P2 would save a 32-bit pack + unpack per W-pooled tile and one pass init per block. It needs a
    transpose of P2's DEST tile, which is in tilize row order, not face order.
  - The first read wave is bound by the bank serving each plane's first, full tile.
  - The packer's own fp32 → bf16 rounding, if it is RNE, would drop 5 SFPU instructions per row.
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_pool/test_aten_pool_identity_once.py` (16) pins the plan choice and the
    outputs. It covers:
    - avg bf16 / f32, real-element divisors, the ceil overhang as the only identity source;
    - max values, bf16 / f32 max + indices, 3-D avg and 3-D max + indices (first blocks holding fewer depth sections);
    - plane groups with a ragged last group, streaming steps;
    - the knob off, a non-uniform plan, and an un-aliased plan past the L1 budget.
  - Benches: `test_aten_pool_perf.py::test_perf_guard` (the guard set);
    `test_aten_pool_knob_sweep.py::{test_sweep_avg, test_sweep_trim, test_sweep_order, test_sweep_ring_avg}`;
    `test_aten_pool_ablation.py::test_zones_avg`.

## Refinement 7 — Adaptive pools and ragged windows
- Date: 2026-12-04
- What was done: `"adaptive_avg"` and `"adaptive_max"` added to `SUPPORTED["mode"]` and `"ragged"` to
  `SUPPORTED["window"]`, for bfloat16 and float32, 2-D and 3-D, values, and indices for `adaptive_max`. int32 adaptive
  pools stay a ValueError (INVALID).
  - **Axis classification (host, `adaptive_axis`).** Each pooled axis gets a gather geometry:
    - `o | n`: `k = s = n/o`.
    - The global pool `o = 1`: `k = n, s = 1`. Here `s` only places the output tile's unused rows next to the footprint;
      `s = n` would add `n` identity tile-rows per section.
    - Bins equal to `(k = end_0, s = start_1, p = 0)` windows clipped to `[0, n)` (`_verify_adaptive_axis`, derived
      here from first principles): that uniform pool. Examples: 13→4 is k 4 s 3, 33→4 is k 9 s 8, 8→7 is k 2 s 1,
      11→5 is k 3 s 2, and every axis of `adaptive_max3d`.
    - Anything else is ragged (`k = k_max`, `s = 1`).
    - Clipped-uniform axes run `separable_gather` / `depth_fold` unchanged. `spp_level4`, `adaptive_max3d`,
      `adaptive_bins_at_the_edge` and the W axes of both golden 2-D adaptive cells never reach the new regime.
  - **Regime `ragged_restride` (ragged H / W).**
    - The writer (BRISC, idle until P3's first tile) re-strides the ragged axis's RM buffer L1 → L1. W goes from P1's
      `cb_cols_rm` to the new `cb_cols_rs`; H goes from P2b's `cb_wpool_rm` (+ `cb_wpool_idx_rm`) to the new
      `cb_wpool_rs` (+ `cb_wpool_idx_rs`).
    - This is one DM↔compute handshake per re-strided buffer per block. The order is: W copy, H copy, then drain. That
      matches the compute's P1 → P2 → P2b → P3, so there is no wait cycle.
    - The copy is **tap-major**: an output tile with `m` outputs owns `32·k_max` rows, and tap `b` of output `q` sits at
      row `b·m + q`.
      - Each tap is one pitch-1 gather (`tilize_init` pitch `s = 1`, taps `m` rows apart).
      - The tensor's last, partial tile needs only `(k_max − 1)·m + 32` rows. The design's bin-major copy at pitch
        `k_max` needs `32·k_max` rows for any `m`, because the unused rows' gathers must stay inside the buffer. For a
        5-output 224²→5×5 axis that is 9 tile-rows instead of 46.
    - Taps past a short bin's end copy an identity row. The source buffer gets one post identity tile-row (forced
      `fill_identity`), which P1 / P2b already pack. Index rows under them stay unwritten, since an identity value is
      never selected.
    - Copies use the stateful self-aimed read (`noc_async_read_set_state` + `noc_async_read_with_state`), one per RM
      row.
    - Ragged W: P1 still streams per read batch. P2 runs once per block after P1's last step, because the copy needs
      every P1 row (interleaving P2 with P1 steps would deadlock on the copy).
      - The first cut disabled streaming entirely. That doubled `cb_in_tiles` to two whole footprints, and 224²→5×5
        f32 + indices missed L1. Streaming P1 only fixed it: 940 → 604 KiB, and 708 KiB with indices.
  - **Ragged depth (3-D).** `decode_block` takes a block's sections from its output depth's bin
    (`[⌊od·D/OD⌋, ⌈(od+1)·D/OD⌉)`), so the depth fold just folds a varying section count. No re-stride is needed.
  - **adaptive_avg** is `AVG_*` with the real-element divisor (`count_include_pad = False`; the clipped windows are the
    bins). On a ragged axis, `AvgAxis<…, ragged>` gives each row the bin size, every tile takes the per-row factor path,
    and `recip_bits` runs on the RISC.
  - **adaptive_max** is `MAX_*`:
    - **No START fix-up.** Every bin starts inside x, so a fold state no tap replaced already holds the bin start. That
      is torch's index for all −inf bins, checked on CPU for `adaptive_max_pool2d` and `adaptive_max_pool3d`. The
      uniform-window formula of the fix-up would also be wrong on a ragged axis.
    - **Ragged W with indices.** The fold carries the tap number (`p2_lane_index_base` = the scalar). After the last
      tap, `ragged_w_index` adds `h·W + start(j)` (+ the depth term), with the per-row-pair bin starts computed on the
      RISC and lane-selected (`avg_finish`'s branch-free pattern).
    - Ragged H carries P2's indices through the copied index rows.
  - **Reused:** the whole block schedule, the four passes, every fold / sum / finish, the edge selections, the identity
    tile-row packing, `_plan` as the single CB-size source, Work Distribution steps A–C, and `IDENTITY_ROWS_ONCE`
    (ragged plans count as identity-reading).
  - **Added:**
    - Host: `AxisGeom` / `adaptive_bins` / `adaptive_axis` / `axis_geometries` / `ragged_footprint` / `footprint` /
      `axis_reads_identity`, the plan's `geom_h` / `geom_w`, and CBs 8–10.
    - CT args 61–69: `ragged_h/w/d`, `adaptive`, the three CB ids, and the re-strided section tile-rows.
    - `axis_block_ragged`, `tile_outputs`, `adaptive_start` / `adaptive_end`, and `AvgAxis<…, ragged>`.
    - The writer's `restride_block` / `restride_section`, the compute's gather-source constants (`cb_w_gather`,
      `cb_h_gather`, …), `ragged_w_index`, and `Pass::P1`.
  - `_plan` still accepts plain `(n, o, k, s, p, d)` tuples (the knob-sweep bench calls it), and `_fits`' read-batch cap
    is now `in_rows_per_batch · (block_in_w_tiles + 1) ≤ 255`. That is equivalent to the old cap for every
    non-adaptive plan.
- Accuracy achieved (probe, x's tile padding poisoned with +inf; reference torch in float64):
  - `resnet50_global` bf16: PCC = 0.9999986, relative RMS = 1.68e-3 (bfloat16's own rounding), 99.95% equal to torch.
  - `resnet50_global` f32: PCC = 1.0000000, relative RMS = 1.2e-7.
  - `golden_adaptive_avg`: PCC = 0.9999986, relative RMS = 1.70e-3, 100% equal to torch.
  - `adaptive_bins_at_the_edge`: PCC = 0.9999987, relative RMS = 1.63e-3.
  - Ragged 13→5 f32: relative RMS = 8.4e-8.
  - Max modes are exact (values and indices: ties, NaN, all −inf bins, signed zeros).
- Golden test progress:
  - Targeted slice: 17 / 17 passed. It covers all 10 Refinement 7 items:
    - `resnet50_global` bf16 / f32, `golden_adaptive_avg`, `golden_adaptive_max`, `spp_level4`, `adaptive_max3d`;
    - `test_ties[adaptive_shared_rows]`, `test_nan_inf[adaptive_max, adaptive_avg]`,
      `test_padding[adaptive_bins_at_the_edge]`.
  - The slice also covers `vgg_pool_128`, `resnet50_stem` bf16 / f32 + indices, `inception_branch_pool`, `c3d_pool`,
    `label_pool` and the contract test.
  - With the 42 previously passing items, 52 / 52 are expected on the harness's full run. No xfail-strict item remains
    on SUPPORTED's rectangle.
  - Unit regression net (the files covering the edited shared code): 226 passed (`test_aten_pool.py`, `_knobs`,
    `_identity_once`, `_3d`, `_indices`, `_edges`) plus `test_aten_pool_knob_sweep.py::test_sweep_split` (4, the `_plan`
    tuple caller).
- Performance (p150b, DEVICE KERNEL DURATION, one run each):
  - **Guard set unchanged** (`test_perf_guard`, against Refinement 6): every new piece is compile-time gated, and the
    runtime tap steps constant-fold on non-ragged plans.

    | Guard | R6 (µs) | R7 (µs) |
    |---|---|---|
    | VGG, DRAM / L1 | 9.23 / 9.20 | 9.26 / 9.15 |
    | stem, DRAM / L1 | 10.48 / 10.45 | 10.42 / 10.47 |
    | stem bf16 + indices | 30.04 | 30.18 |
    | stem f32 + indices | 37.02 | 36.61 |
    | `label_pool` | 6.89 | 6.93 |
    | 256-plane + indices | 24.09 | 24.10 |
    | Inception max | 11.33 | 11.28 |
    | Inception avg bf16 / L1 / f32 | 13.88 / 13.79 / 20.40 | 13.96 / 13.68 / 20.73 |
    | DenseNet | 8.20 | 8.10 |
    | ResNet-D | 6.91 | 6.94 |
    | C3D / C3D + indices | 17.90 / 33.36 | 18.07 / 33.01 |
    | `avg3d` f32 | 8.37 | 8.32 |

    The largest move is Inception avg f32 at +1.6%, inside the noise band.
  - **New cells** (`test_perf_adaptive`, added to the bench):

    | Cell | µs |
    |---|---|
    | `resnet50_global` bf16 / f32 | **39.4** / **52.4** |
    | `golden_adaptive_avg` | 4.2 |
    | `golden_adaptive_max` | 6.1 |
    | `spp_level4` on 256 planes (clipped-uniform) | 6.1 |
    | The same planes ragged 13→5 | 9.5 |
    | `adaptive_max3d` | 13.0 |

    - The global pool runs `separable_gather` as 2048 one-tile blocks, ≈ 19 per core. That is Refinement 8's starting
      point; its `global_window` regime was not built here, per the verifier notes.
    - The ragged re-stride costs ≈ 3.4 µs on 256 small planes (9.5 against 6.1), so it is affordable but not free.
- Issues encountered:
  - The first `test_adaptive_budget_cuts` budgets (fixed page counts) were below a one-tile block in the 32-bit
    variants, which raised NotImplementedError. The test now sets the budget to the one-tile plan's own L1.
  - This checkout's `run_safe_pytest.sh` has no `--no-py-zones` flag. It leaked to pytest and the run produced no CSV.
    Profile with `--profile` alone.
  - **Finding (not new, the scheme's limit):**
    - The smallest block is one output tile, and with `o < 32` its footprint is the whole plane. So adaptive pools of
      large planes do not fit L1 and raise NotImplementedError from `solve_blocks`, as huge-window max / avg pools
      already do (`test_aten_pool_extended.py` pins that xfail):
      - 300² → 7×7 in 32-bit variants;
      - 500², 1000², 2048², 64×4000 in every variant.
    - What fits: 224² → 5×5 in every variant, 300² → 7×7 and 1024² → 100×100 in bfloat16.
    - No golden or TARGET case is affected. The fix is the design's deferred `window_split_combine` (or sub-tile output
      blocks).
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_pool/test_aten_pool_adaptive.py` (190).
    - 20 axis kinds × 6 variants (avg bf16 / f32, max bf16 / f32 ± indices). The kinds are uniform, global,
      clipped-uniform, ragged H / W / both, two-tile ragged axes, output above input, identity bins, wide bins, a
      one-row input, ragged H with W streaming, ragged W with P1 streaming, unbatched, and 3-D ragged depth / D·H·W.
    - Numerics: ties on shared and ragged rows, NaN / ±inf, all −inf bins, signed zeros, divisors on ones,
      exact ties-to-even.
    - The golden cells, `adaptive_axis` choices, and plane groups (`BLOCK_PLANES` 2 / 3, ragged last group).
    - L1-budget one-tile band / chunk cuts on ragged axes, 256 planes (identity rows once), and the output in L1.
  - Bench: `test_aten_pool_perf.py::test_perf_adaptive`.

## Refinement 8 — Speed up ResNet-50's global average pool
- Date: 2026-12-04
- What was done: perf refinement, no SUPPORTED change. Built op_design.md's deferred regime `global_window`.
  `resnet50_global` `(1, 2048, 7, 7)` adaptive_avg to `(1, 1)` goes from 39.4 to **14.2 µs** in bf16 (−64%; target
  ≤ 16 µs) and from 52.4 to **26.7 µs** in f32 (−49%). Measured on p150b, DEVICE KERNEL DURATION, median of 3.
  - **Regime gate** (`global_window_axes`, host): every pooled window is the whole dim (adaptive `o = 1`, or `k = n`,
    `p = 0`, `d = 1`), an average without indices, 2-D, and `H, W ≤ 16`, so a plane is one tile face. Max, indices, 3-D
    and larger planes keep their regimes.
  - **Units and blocks.** Units are planes, spread by `INTERLEAVE_UNITS`. A block is one packed tile of
    `planes_per_tile` plane slots: `slot_rows` (4, 8 or 16 face rows, the smallest ≥ H, at least `GW_MIN_SLOT_ROWS`) gives
    16, 8 or 4 planes per block (8 on 7 × 7).
  - **Reader** (`load_plane_slots`):
    - It zeroes its ring once.
    - Per plane it issues one NoC read of the H valid face rows (224 B of the 2 KiB tile on 7 × 7) into the plane's slot.
    - A slot's rows past H stay 0, so the compute needs no row mask.
    - The blocks ride the separable reader's transaction-id ring (`GW_IN_TILES_IN_FLIGHT` 4, `GW_READ_TILES_ON_WIRE` 2).
  - **Compute** (`average_plane_slots`): one `eltwise_chain` per block, `CopyTile` → custom DEST-only `UnaryOp` →
    `PackTile`. The chain owns the CB lifecycle, DEST and inits. The raw-SFPI element:
    - Pass 1: per slot and parity, sums the data bands into band 0 and ANDs away the columns past W (a selection: x's
      +inf padding).
    - Pass 2: per 4 slots, SFPTRANSP of the 8 band-0 registers puts slot `4g + r` in lane row `r`. The 8 are summed, then
      three rotate-and-add steps (1, 2, 4 lanes) reduce the row.
    - Pass 3: × `recip_bits(H W)` (or the override's), RNE for bf16, as a pass of its own (SFPTRANSP needs all 8 LREGs).
    - Slot s's value lands at face 0 row s, column 0 of the values tile.
    - Signed zero: with no masked lane (W = 16, H % 4 = 0) +0 is added first, so an all −0 plane gives torch's +0.
  - **Writer** (`store_plane_outputs`). The golden check requires the output's tile padding to be zeros, so every output
    tile is written whole:
    - `GW_ZERO_FIRST` (on): each tile's zero body (bytes 64 .. end) is written up front from one zeroed staging tile,
      before any value exists.
    - Then, per value, a 32-bit RISC store (with a fence) puts it at (0, 0) of a zeroed 64-B head slot, and the head is
      written. The two writes of a page touch disjoint bytes.
    - `GW_READER_BODY_STRIDE` ({2 KiB: 8, 4 KiB: 3}): the reader writes 1 in 8 (bf16) / 1 in 3 (f32) of its core's bodies
      on NoC0 from its own zero tile (`cb_gw_zero_body`). The writer's NoC1 carries the rest.
    - With `GW_ZERO_FIRST` off, the writer stages one whole zeroed tile per plane (ring of `GW_OUT_SLOTS`).
  - **Measured lever by lever** (median of 3, bf16 / f32 µs):

    | Configuration | bf16 | f32 |
    |---|---|---|
    | First build (whole-tile writes, staging zeroed up front) | 15.8 | 31.5 |
    | Zero bodies first, all on NoC1 | 16.2 → 15.3 (64-B head ring) | 31.4 |
    | Reader share of the bodies: 1 in 2 | 18.4 | 32.8 |
    | 1 in 3 | 15.8 | **26.2** |
    | 1 in 6 | 14.5 | 29.3 |
    | 1 in 8 | **14.3** | 29.6 |
    | 1 in 12 | 14.8 | 30.4 |
    | Every body on NoC0 | 26.4 | 51.2 |
    | `GW_BANK_AFFINE` | 26.9 | 35.9 |
    | `GW_BANK_AFFINE` with zero-first | 18.0 | 25.6 |
    | `GW_BANK_AFFINE` with a reader share | 24–29 | 39–48 |
    | `GW_MIN_SLOT_ROWS` 16 (4 planes per block) | 14.0 | 25.6 |
    | `GW_READ_TILES_ON_WIRE` 1 / 4, `INTERLEAVE_UNITS` off | within noise | within noise |

    - `GW_BANK_AFFINE` assigns each core the planes of the DRAM bank nearest it downstream on NoC1. It is built, live,
      and parked off.
    - `GW_MIN_SLOT_ROWS` 16 is within noise; the default stays the coarsest block (4).
  - **Ablation** (`test_aten_pool_ablation.py::test_ablation_global`, µs, bf16 / f32):

    | Variant | bf16 | f32 |
    |---|---|---|
    | full | 14.5 | 26.7 |
    | no_compute | 13.4 | 25.6 |
    | no_write | 5.0 | 5.9 |
    | reads only | 4.6 | 5.4 |
    | no_dm | 1.7 | 2.1 |
    | sync floor | 1.35 | 1.4 |

    The op is write-bound: 4 / 8 MiB of whole tiles at ≈ 320–330 GB/s. The compute is ≈ 1 µs and off the critical path.
  - **Reused:** the CT-arg layout and block knobs scheme, the reader's transaction-id ring, `INTERLEAVE_UNITS`,
    `recip_bits` / `override_recip_bits`, the RNE constants (`init_round_constants`) and rule, the face-order lane map of
    the edge selections, and the `eltwise_chain` helper (CopyTile / PackTile).
  - **Added:**
    - Host: `GlobalWindowPlan`, `global_window_axes` / `global_window_plan`, `bank_affine_assignment`,
      `gw_reader_body_stride`.
    - Host knobs: `GLOBAL_WINDOW`, `GW_MIN_SLOT_ROWS`, `GW_IN_TILES_IN_FLIGHT`, `GW_READ_TILES_ON_WIRE`, `GW_OUT_SLOTS`,
      `GW_ZERO_FIRST`, `GW_READER_BODY_STRIDE`, `GW_BANK_AFFINE`.
    - CBs 11–14, CT args 70–81.
    - The work-assignment list (one source for the per-core `(unit_start, count, stride)` runtime args, for every regime).
    - The reader now always declares the output's TensorAccessorArgs and takes `out_addr` (runtime arg 4).
    - Kernels: `load_plane_slots`, `store_plane_outputs`, `global_avg_sum` and `AveragePlaneSlots`, each compiled in
      only when `global_window` (its divisors default to 1 elsewhere).
- Accuracy achieved: `resnet50_global` passes the golden check (averages within the float32 bound, bfloat16 rounded
  once, zero output padding, +inf input padding):
  - bf16 and f32 at `(1, 2048, 7, 7)`.
  - Every slot height (1×1 .. 16×16, W 1 .. 16).
  - avg with `k = n`, including `divisor_override` 7 and −3.
  - float32 NaN / ±inf, signed zeros (with and without masked lanes), exact small-integer sums.
- Golden test progress:
  - Targeted slice: 21 / 21 passed. It covers `resnet50_global` bf16 / f32, `vgg_pool_128`, `resnet50_stem` bf16 / f32
    + indices, `inception_branch_pool`, `densenet_transition`, `golden_adaptive_avg` / `_max`, `spp_level4`, `c3d_pool`,
    `label_pool`, `test_nan_inf[*]`, `test_padding[adaptive_bins_at_the_edge, divisor_override_negative]` and the contract
    test.
  - Expect 52 / 52 on the harness's full run (unchanged from Refinement 7).
  - Unit regression net: 427 passed + 1 strict xfail (`test_aten_pool.py`, `_adaptive`, `_avg`, `_edges`, `_knobs`,
    `_extended`, `_global_window`), and `_identity_once` 16 / 16.
- Performance, guard set against Refinement 7 (µs, one run each; all within noise):

  | Guard | R7 | R8 |
  |---|---|---|
  | VGG, DRAM / L1 | 9.26 / 9.15 | 9.29 / 9.15 |
  | stem, DRAM / L1 | 10.42 / 10.47 | 10.46 / 10.38 |
  | stem bf16 + indices / f32 + indices | 30.18 / 36.61 | 29.96 / 37.35 |
  | `label_pool` | 6.93 | 6.90 |
  | 256-plane + indices | 24.10 | 24.03 |
  | Inception max | 11.28 | 11.25 |
  | Inception avg bf16 / L1 / f32 | 13.96 / 13.68 / 20.73 | 13.87 / 13.85 / 20.75 |
  | DenseNet / ResNet-D | 8.10 / 6.94 | 8.13 / 6.96 |
  | C3D / C3D + indices | 18.07 / 33.01 | 17.23 / 33.54 |
  | `avg3d` f32 | 8.32 | 8.30 |
  | Adaptive cells (avg, max, spp, ragged 256, max3d) | 4.2 / 6.1 / 6.1 / 9.5 / 13.0 | 4.33 / 6.13 / 6.16 / 9.52 / 12.98 |

- Issues encountered:
  - The first SFPU sum held the factor live across SFPTRANSP ("too few lregs"). The factor and the rounding moved to a
    pass of their own.
  - `sfpi::vConst0` does not exist in this SFPI. Used `vFloat(0.0f)`.
  - The global-window writer / reader functions are instantiated in every program (non-template `kernel_main`). Their
    `% 0` tripped `-Werror=div-by-zero` in separable programs (340 regression failures before the fix). The divisors now
    default to non-zero when the regime is off.
  - bfloat16 NaN packs as ±inf on this chip (the golden `test_nan_inf` is float32 for that reason; the separable path
    does the same). The new test file tests NaN in float32 only.
  - The NoC estimator CLI is not built in this checkout, and the DRAM tech report covers Wormhole only. The write ceiling
    is therefore empirical: `ttnn.clone` moves this 8 MiB in 21.8 µs.
- Findings / next levers (not attempted):
  - The writes bind. Bank affinity as built (unequal cores per bank: 10–18) regresses. A balanced version with
    bank-staggered write order is the next experiment.
  - So is `DM_DYNAMIC_NOC`, so both RISCs write on NoC1 instead of handing NoC0 a share.
  - Max / 3-D / larger global pools could join the regime: the max fold of the lanes is the same SFPTRANSP and rotation
    with a max, and 3-D adds D slots per output.
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_pool/test_aten_pool_global_window.py` (81): the golden cell, slot heights and
    column masks, plane counts (one plane, a partial block, ~75 planes per core with staging-ring laps), avg `k = n` and
    divisor overrides, numerics, every knob at a non-default setting (bank affinity with idle cores included), the output
    in L1, and the regime choice.
  - Benches: `test_aten_pool_ablation.py::test_ablation_global`, `test_aten_pool_knob_sweep.py::test_sweep_global`.

## Refinement 9 — Speed up the max pool with indices
- **Date**: 2026-12-04
- **What was done**: perf refinement, no SUPPORTED change. The stem `(1,64,112,112)` bfloat16 k3 s2 p1 with indices
  (`MAX_BF16_IDX`) goes from 29.99 to **20.64 µs** (−31%, same-session A/B against Refinement 8's op, best of 2;
  stock 55.9 µs).
  - **Classified first.** Ablation before: full 29.7, no_dm 23.8, no_compute 10.8, sync floor 3.2 µs, so it was
    compute-bound. Per pass (no-DM zones): P2 10.9 µs, of which the SFPU fold was 9.0 (1.9 with it stubbed); P3 7.4 µs
    (fold 3.1, START fix-up 1.5, index gathers 0.5); P2b 3.5 µs; pack format switches 0.
  - **Lever 1, fused P2 fold** (`aten_pool_sfpu::fold_w_pass`, every index variant):
    - The taps of a W-pooled tile are gathered into DEST first, then folded by one SFPU pass with the state (value,
      index) in registers. Before, there were three passes, each loading and storing the state.
    - The candidate index is added under the predicate, with no register for it.
    - int32 takes three taps per pass: its two order keys per step leave no register for a fourth.
    - P2 10.86 → 10.44 µs. The compiled tap is 13 SFPU instructions, the floor of the torch rule's NaN check,
      compare, ±0 check and predicated moves.
  - **Lever 2, packed index** (`PACKED_INDEX`, CT arg 82, `packed_index_applies`):
    - MAX_BF16_IDX on uniform axes, with `kW ≤ 4` and `(D·H + 32)·W + kW·dW < 2^16`.
    - P2 stores one Int32 word per element: the bf16 value (whose low half is 0), OR-ed with the flat index. The
      canonical NaN state becomes 0x7FFF0000.
    - P2b transposes one tile per position, not two.
    - P3 (`fold_h_packed_pass`) gathers one word per tap, compares the value halves only (ties keep the first tap) and
      splits value / index in its last pass.
    - `cb_wpool_idx_tiles` / `cb_wpool_idx_rm` are not allocated: stem 188 → 116 KiB per core.
    - About −2.5 µs (packed off 27.3 vs on 24.8 µs, same session).
  - **Lever 3, START fix-up gating** (every non-adaptive index variant):
    - P2 gives a lane whose W tap 0 is left padding the window's W start index, moved past the padding by whole
      dilation steps, so an all −inf / no-element row already holds torch's W index.
    - `start_fixup` then runs only the row pairs whose H tap 0 is padding (`q_end`), or every row when a 3-D block
      folded no tap.
    - P3's fix-up went from 1.5 µs to about 0.1 µs.
  - **Lever 4, SFPU row scope + rolled loops**:
    - P2 / P3 folds skip the sfpi rows past OW / OH in the tensor's last output tile.
    - They loop over row pairs with `dst_reg += 2` instead of 32-row unrolls. The unrolls had pushed 3-D / adaptive
      programs past the 70 KiB kernel-config buffer; the rolled loops are also faster (25.0 → 24.2 µs).
  - **Lever 5, rotated output order** (`ROTATE_OUT_TILES`, CT arg 83 = the DRAM bank count, output in DRAM only):
    - P3 and the writer visit each output plane's block tiles from tile `plane·plane_pages / banks` on, cyclically
      (`out_rotation`, one formula for both kernels).
    - Unrotated, every core wrote tile q of its 4-page plane (page 4p + q) at the same moment, which is 2 of 8 banks.
    - 24.0 → 21.1 µs.
    - Over the guard set it is neutral (a one-tile plane has rotation 0).
  - Reused: the separable_gather schedule, `gather_tap_to`, the torch-rule semantics, `finalize_output`'s zero padding,
    `aten_pool_sfpu_rows`. Removed: the per-tap P2 passes (`init_w_state`, `fold_w_indexed`).
- **Accuracy achieved**: bit-exact (PCC = 1.0, relative RMS = 0). Values equal torch's and indices are torch's on every
  case: the golden suite, 688 unit tests, and the new `test_aten_pool_packed_index.py` (bf16 ±0 ties, tied maxima, all
  −inf windows, padding / dilation / ceil / 3-D, the 16-bit bound on both sides, each lever off).
- **Golden test progress**: 52 / 52 (a 39-item slice of the indexed cells and every ties / NaN / padding item, plus the
  other 13 items). Unit directory: 688 + 27 new passed, 2 strict xfails (Refinement 2's sub-tile item, and the bf16 NaN
  finding below).
- **Performance** (Blackhole p150b, DEVICE KERNEL DURATION). Guard set, same-session A/B against Refinement 8's op
  files, best of 2, µs:

  | Path | R8 | R9 | Change |
  |---|---|---|---|
  | **stem bf16 + indices** (`MAX_BF16_IDX`) | 29.99 | **20.64** | −31.2% |
  | stem f32 + indices (`MAX_F32_IDX`) | 36.73 | 30.13 | −18.0% |
  | `(1,256,40,40)` k3 s2 p1 + indices (many blocks) | 23.94 | 17.07 | −28.7% |
  | C3D + indices | 32.43 | 27.70 | −14.6% |
  | `label_pool` int32 + indices | 6.87 | 6.41 | −6.7% |
  | VGG / stem values, DRAM and L1 output | 9.26 / 9.18 / 10.46 / 10.55 | 9.16 / 9.10 / 10.46 / 10.44 | −1.1 … 0% |
  | Inception max / avg / avg L1 / avg f32 | 11.32 / 13.84 / 13.83 / 20.36 | 11.33 / 13.45 / 13.86 / 19.84 | −2.8 … +0.2% |
  | DenseNet / ResNet-D avg | 8.11 / 6.90 | 8.21 / 6.87 | +1.3 / −0.4% |
  | C3D values / avg3d f32 | 16.92 / 8.27 | 17.25 / 8.40 | +1.9 / +1.7% (C3D: 17.6 / 17.4 / 17.5 vs 17.6 / 17.4 / 17.7 with the rotation off / on) |

  - **Ablation after** (stem + indices), µs: full 20.8, no_dm 17.9, no_compute 9.7, no_write 20.1, sync floor 2.9.
  - **Zones after** (math thread, no DM), µs: P1 1.1, P2 8.8 (SFPU 7.0), P2b 1.9, P3 4.9 (fold 3.2).
  - **Measured nulls**, defaults kept:
    - `OUT_TILES_IN_FLIGHT` 2 / 4 / 8: 25.1 / 25.1 / 24.9.
    - `READ_BATCH_TILES` 4 / 8 / 16: 21.2 / 20.9 / 21.9.
    - `READ_BATCHES_ON_WIRE` 2: 22.2.
    - Hoisting a row's candidate loads: P2 8.84 → 8.77.
- **What binds now**: compute.
  - P2's torch-rule fold: 13 SFPU instructions per tap, about 35 per sfpi row.
  - P3's fold.
  - P2b's 32-bit transposes.
  - The first read batch (about 2 µs) and the last output pair's write (about 1 µs) are exposed.
- **Next levers, not attempted**:
  - Key-encoded P2 words with a single SFPSWAP max per P3 tap: P3's fold would go from 3.2 to about 1 µs, but P2 needs
    +8 instructions per row (−0 canonical, sign-oriented index halves) on twice the tiles, about −0.4 µs net by
    estimate.
  - Fusing P2b into P2 (−1.9 µs minus the transpose): it needs a tilize-order → face-order lane permutation in DEST.
  - SFPLOADMACRO-scheduled folds.
  - Not done here: the first is a wash on paper, and the other two are restructures beyond this refinement.
- **Issues encountered**:
  - int32's fused pass first ran out of SFPU registers (`int_key` inside a predicate condition nests predication; four
    candidates with two keys each). Fixed with keys computed before the `v_if` and three taps per int32 pass.
  - Fully unrolled passes pushed some 3-D / adaptive programs past the kernel-config buffer. Fixed with the rolled
    loops above.
  - **Finding, pre-existing (Refinements 1–2), not a golden cell (the golden NaN items are float32)**:
    - bf16 x reaches DEST through srcA, which drops NaN, so a bf16 max (values or indices, either datapath) never
      returns NaN.
    - Refinement 8's op gives 0 NaN outputs where torch gives 1603 on the same input.
    - Pinned as a strict xfail: `test_aten_pool_packed_index.py::test_bf16_nan`. A fix would move bf16 x through an
      unpack-to-dest path.
- **Tests added**:
  - `test_aten_pool_packed_index.py` (27 + 1 strict xfail).
  - The perf bench `test_aten_pool_r9_bench.py`: the stem + indices under every ablation and zone variant, knob sweeps,
    and the guard set with `ROTATE_OUT_TILES` off / on.

## Perf 1
- **Date**: 2026-12-05
- **What was done**: perf tournament round 1 (perf-coordinator), no SUPPORTED change.
  - Measured breakdown, 4 ideas floated to `perf-part-optimizer` agents in 2 waves.
  - **4 graduated, 0 null.**
  - Focus `inception_stem_pool` bf16 + indices: **38.50 → 26.93 µs (−30.1%)**, same session, instrumented baseline.
  - The other 6 index cells: −5% to −36%. Every other cell flat, golden 52 / 52.
  - Measured on Blackhole p150b (110-core grid), DEVICE KERNEL DURATION, `--profile`. This checkout's
    `run_safe_pytest.sh` has no `--no-py-zones`.
  - Only cells larger than 32 tiles were measured: 19 of the 25 golden cells (`label_pool` is exactly 32).
- **Focus selection**: no LOOSE_CASE carries an `attention:` flag, so the shapes were free-selected by measured
  headroom. The max-with-indices cells held about half of the suite's device time: inception_stem_pool 39.5,
  resnet50_stem f32 + indices 31.4, c3d_pool 28.9, segnet 20.8, googlenet 14.0, k4s4 12.0, adaptive_max3d 10.7 µs.
  The focus is the slowest golden cell, `inception_stem_pool` `(1,64,147,147)` k3 s2, bf16, return_indices, which
  runs MAX_BF16_IDX packed (64 planes of 5×5 tiles on 64 cores, 5 streaming steps).

### Measured breakdown (Step 1)
- **Permanent instrumentation**: `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp`, `MaybeDeviceZoneScope`.
  - compute: `P1`, `P1_wait_in` (the unpack thread's wait for the step's first batch, split from P1's work), `P2`,
    `P2b`, `P3`, `GW_compute`;
  - reader: `reader`, `reader_drain`, `GW_reader`;
  - writer: `writer`, `writer_wait_first`, `writer_barrier`, `GW_writer`.
  - Graduations added `reader_out` (one block's NoC0 values drain).
  - Marker counts stay ≤ 38 per RISC on the focus.
  - Under the profiler the zones cost 0.1–0.9 µs on multi-block cells. Same-session arms `base` (HEAD kernels) vs
    `base_z` (HEAD + zones): resnetd 6.89 / 7.68, spp 6.08 / 6.67, inception avg 13.72 / 14.37 µs. Every before / after
    below is therefore against `base_z`.
- **Baseline, all 19 cells (µs, one fresh-cache run, instrumented)**:

  | Cell | µs |
  |---|---|
  | vgg_pool_128 | 9.55 |
  | k3s3_96 | 5.14 |
  | unbatched_k2x4 | 4.82 |
  | segnet_indices | 20.79 |
  | k4s4_128 | 12.04 |
  | vgg16_pool1 | 25.62 |
  | **inception_stem_pool** | **39.48** |
  | resnet50_stem | 10.61 |
  | googlenet_pool_ceil | 14.03 |
  | inception_branch_pool | 14.32 |
  | densenet_transition | 8.67 |
  | resnetd_avg_down | 7.67 |
  | resnet50_global | 14.26 |
  | spp_level4 | 6.69 |
  | resnet50_stem f32 + indices | 31.37 |
  | resnet50_global f32 | 27.54 |
  | c3d_pool | 28.85 |
  | avg3d_padded | 8.61 |
  | adaptive_max3d | 10.66 |

- **Ablation (µs; payloads stubbed, sync kept)**:

  | Cell | full | no_write | no_compute | reads_only | no_dm | sync_only |
  |---|---|---|---|---|---|---|
  | inception_stem_pool idx | 38.58 | 31.95 | 19.56 | 9.44 | 30.57 | 6.00 |
  | resnet50_stem f32 idx | 30.97 | 29.77 | 16.06 | 11.95 | 23.90 | 3.46 |
  | c3d_pool idx | 28.45 | 27.61 | 16.30 | 13.37 | 20.24 | 5.14 |
  | vgg16_pool1 | 25.57 | 23.93 | 20.65 | 17.16 | 18.98 | 6.34 |

  Peeled cumulatively, the focus has:
  - compute payload no_dm − sync = 24.6 µs;
  - writes no_compute − reads_only = 10.1 µs;
  - reads 3.4 µs.

  The writes are overlap-hidden only in part: full − no_write = 6.6 µs is exposed.
- **Zones, focus, math thread (TRISC_1, µs)**: P1 3.1, **P2 15.3**, P2b 3.2, **P3 9.4** payload. On the cores held back
  by writes, P3 grows to 16.0, and `writer_barrier` reaches 0.9 µs.
  - All 3.5 MB of outputs (9 bf16 value tiles + 9 int32 index tiles per plane) leave during P3, the last pass, on NoC1
    alone: about 340 GB/s, the empirical write ceiling (Refinement 8).
  - c3d_pool: max / p50 kernel span 27.3 / 19.2 µs (256 one-tile units on 110 cores, 2–3 blocks per core).
- **Ranked by measured headroom**:
  1. P2's torch-rule SFPU fold (15.3 µs; about 80% SFPU per Refinement 9).
  2. P3's fold (9.4 µs).
  3. The write tail (6.6 µs exposed).
  4. P2b (3.2 µs).
  5. The sync floor (6.0 µs).

  Roofline-gated out: the global pools. `resnet50_global` f32 writes 8 MiB of whole tiles at the ~330 GB/s ceiling
  (Refinement 8), and its compute is about 1 µs.
- **Occupancy probe** (forced extents, µs):

  | Cell | Whole plane | Forced cuts |
  |---|---|---|
  | segnet | 20.34 | `bw = 1` **16.28** |
  | vgg_pool_128 | 9.47 | `bh = 1` 13.65 |
  | vgg16_pool1 | 25.93 | `bh = 2` 29.96, `bh = 1` 27.33 |
  | inception_stem_pool idx | 38.72 | `bh = 2` 61.87, `bh = 1` 38.09 |
  | stem | 10.81 | `bh = 1` 16.86 |

  This seeded idea 4.

### Portfolio and verdicts (Steps 2–4)
Experiment dirs are under `perf_experiments/`. Each holds a README, frozen baselines, the candidates, and its benches
and correctness gates.

1. **`packed_key_fold`**, MAX_BF16_IDX P2 + P3 fold. **WIN: the dead-branch strict `>` graduated, not the packed key.**
   - A device probe (`test_datapath_probe.py`, 3844 / 3844 DEST words) settled the datapath: bf16 x reaches DEST
     through srcA, which delivers NaN as ±inf and −0 / subnormals as +0. The torch rule's NaN and ±0 branches are dead
     on that path.
   - Focus menu (µs, medians; all bit-exact):

     | Option | µs |
     |---|---|
     | base | 37.64–38.36 |
     | **m0, strict `>` (SFPGT + 2 predicated moves + SFPENCC, 5 instructions per tap)** | **31.36 / 31.65** |
     | m4, m0's P2 + a P3 key folded by SFPSWAP | 31.71 |
     | m3 | 32.00 |
     | m1, full packed key with SFPSWAP max | 32.20 / 32.60 |
     | m2, full packed key with SFPGT + move | 33.67 |

     The key loses because building it costs 3 SFPU instructions per P2 tap (SFPCAST, SFPIADD, SFPCAST). P2 math went
     15.3 → 9.8 µs.
   - Domain (m0, µs):

     | Cell | Before | After | Change |
     |---|---|---|---|
     | segnet | 20.41 / 20.72 | 17.25 / 17.29 | −16% |
     | googlenet | 14.38 / 14.21 | 11.87 / 12.03 | −16% |
     | k4s4 | 12.04 | 8.82 | −27% |
     | c3d | 28.14 / 28.34 | 23.33 / 23.62 | −17% |
     | stem bf16 + indices | 21.31 / 20.97 | 17.62 / 17.28 | −17% |

     It applies to all of MAX_BF16_IDX, packed or not. The F32 / I32 variants receive raw values and keep the full
     rule (a different datapath, not a carve-out).
2. **`write_tail`**, the output drain. **WIN: `rec` graduated.**
   - Focus menu (µs, all bit-exact):

     | Option | µs |
     |---|---|
     | base | 38.00 |
     | values written by the reader on NoC0 (index programs) | 34.87 |
     | gcd rotation alone | 36.19 |
     | **both (`rec`)** | **33.09** |
     | index tiles on the reader (2/3 of the bytes on NoC0) | 41.04: regression |
     | one flush per values + index pair | 38.55: null |
     | the reader share on values-only programs | regression (below) |

     Values-only regression: vgg16_pool1 26.26 → 31.28, inception avg 14.65 → 16.35, vgg_pool_128 9.44 → 10.48,
     stem 10.68 → 11.66 µs.
   - With `rec`, P3 runs at its payload (9.2–10.4 µs) and the kernel ends about 1.1 µs above no_write.
   - Domain sweep flat elsewhere:

     | Cell | Before | After |
     |---|---|---|
     | stem f32 + indices | 30.89 | 30.21 |
     | c3d | 28.33 | 28.29 |
     | vgg16_pool1 | 26.09 | 25.78 |
     | segnet | 20.58 | 20.57 |
     | googlenet | 14.10 | 13.93 |
     | inception avg | 14.38 | 14.59 |
     | vgg_pool_128 | 9.51 | 9.47 |
     | stem | 10.68 | 10.77 |
     | stem, L1 output | 32.35 | 32.22 |

   - Lever (b), P2b / P3 per output tile row to start the writes earlier, was not built. After `rec` it could recover
     at most about 1.1 µs, against about 0.7 µs per extra pass step plus un-aliasing `cb_wpool_rm`.
3. **`f32_fold`**, MAX_F32[_IDX] / MAX_I32_IDX fold. **WIN: the raw-SFPU fold graduated.**
   - Focus `resnet50_stem` f32 + indices menu (µs, all bit-exact unless marked):

     | Option | µs |
     |---|---|
     | base (median of 5) | 30.09 |
     | calibration: strict SFPGT only | 25.94 (**inexact**: the floor for any predicate trick) |
     | NaN key in SFPI | 30.19 (flat) |
     | **raw NaN key + SFPLZ + P3 row scope (median of 7)** | **28.79 (−4.3%)** |

     The `+ replay / int32 key / batched values` variants run the same float32-indexed code on the focus (28.79).
     Math zones: P2 9.84 → 9.03, P3 5.87 → 5.21 µs.
   - Domain (µs):

     | Cell | Before | After | Change |
     |---|---|---|---|
     | adaptive_max3d | 10.60 | 8.11 | −23.5% (mostly the indexed P3 row scope: 4 of 32 rows) |
     | stem f32 values only | 25.72 | 23.87 | −7.2% |
     | stem int32 + indices | 30.10 | 28.22 | −6.2% |

     `label_pool` was checked for correctness only.
   - Not built:
     - SFPLOADMACRO: at most about −0.8 µs per pass; the macro layout is undocumented in-tree.
     - P3 batched gather with indices: 6 tiles do not fit 4 DEST slots.
     - NaN keys made in P1: a wash on k3 s2.
4. **`balanced_split`**, Work Distribution step C. **WIN: option C (the finest free cut once the grid is full)
   graduated.**
   - Focus segnet: 17.14 / 17.15 / 17.24 → **13.44 / 13.37 / 13.46 µs (−21.6%)**, three sessions. Blocks go
     (1,2) → (1,1), 128 → 256 units.
   - Menu:

     | Option | Result |
     |---|---|
     | A, a fitted cost model over every cut | +6.7% on 96 planes of 4×4 (below the grid) |
     | B, model on free cuts once units ≥ cores | about 30 fitted constants, 6.8% rms over 152 plans |
     | **C, the same guard with no model** | **same picks as B** except k=s=3 2×2 planes (B bands −9%, C 1×1 −5.9%) |

     C graduates as the single rule with no fitted constants.
   - Domain (B = C picks, µs deltas):

     | Shapes | Change |
     |---|---|
     | bf16 110 / 165 / 220 planes, max / idx / avg | −1% to −27% |
     | f32, 165 planes | −12% to −28% |
     | held-out and fresh shapes (2×4, 4×4, 224² planes, k3s3, 3-D, 330 planes) | −9% to −36% |
     | 192 planes of 2×3 | flat |

     None slower.

### Graduation (Step 5)
Commits:

| Commit | Change |
|---|---|
| `3b4e8c9d2df` | zones |
| `58d9ed5e47b` | bf16 fold |
| `079859365e9` | output drains + rotation |
| `f1c01af9cb0` | 32-bit fold |
| `e854b670d82` | balanced split |

- **bf16 index fold**, one unqualified path for all of MAX_BF16_IDX (`srca_values`).
  - The NaN branch, the ±0 check and P2's tap-0 NaN canonicalization are deleted on that path.
  - The strict xfail `test_aten_pool_packed_index.py::test_bf16_nan` stands: srcA still drops NaN.
  - If bf16 x ever moves to an unpack-to-dest path, the branches must come back. The signed-zero tests catch the −0
    half.
- **Output drain + rotation.**
  - The gcd rotation replaces Refinement 9's formula everywhere; the old formula is deleted.
  - The values-on-reader drain is the path for every program with indices: 2-D / 3-D, ragged, adaptive, packed or not,
    DRAM or L1 output.
  - **Carve-out, earned by a measured regression:** values-only programs keep every write on the writer (numbers in
    idea 2).
  - Index-on-reader and pair-flush were not graduated.
- **32-bit fold**, the path for MAX_F32, MAX_F32_IDX and MAX_I32_IDX. The old 13-instruction SFPI rule is replaced.
  - **Carve-out, inexpressible:** `3·dW ≥ 2048` keeps SFPI rows of the same NaN-key rule (12 instructions per tap),
    because the raw rows add the index offset as SFPIADD's 12-bit immediate. Tested at dilation 700.
  - Fragility, recorded for future compilers: the raw loops take inputs through `l_reg[]` writes and rely on no SFPI
    value staying live across them. They are correct in the disassembly and in every test.
- **Balanced split**, `BALANCED_SPLIT` (host knob, default on).
  - It applies to every separable / depth_fold plan whose step-B units fill the grid and that has a free cut, in every
    variant (int32 included: untested is not excluded).
  - **Carve-outs, earned by measurements:**
    - halo or padded axes: +10% to +100%;
    - plans below the grid: 4×4 × 96 planes +6.7%, others −7% to +2%, no predicate separates them.
  - Only golden `segnet_indices` changes plan.
  - `test_aten_pool_knobs.py::test_forced_cuts` turns the knob off to keep pinning step B's cuts.
  - `test_aten_pool_balanced_split.py` pins the rule and checks cut plans against torch.

### Whole op, same session (`test_aten_pool_perf1.py::test_perf1_whole`)
Arms: `base` is HEAD's kernels with the old split, `base_z` is the same plus the zones, `new` is the op. µs:

| Cell | base | base_z | new | new vs base_z |
|---|---|---|---|---|
| vgg_pool_128 | 9.23 | 9.38 | 9.37 | −0.1% |
| k3s3_96 | 4.87 | 5.14 | 5.20 | +1.1% |
| unbatched_k2x4 | 4.67 | 4.86 | 4.86 | +0.1% |
| **segnet_indices** | 20.50 | 20.49 | **13.14** | **−35.9%** |
| **k4s4_128** | 11.70 | 12.06 | **8.94** | **−25.9%** |
| vgg16_pool1 | 25.18 | 25.84 | 25.49 | −1.4% |
| **inception_stem_pool (focus)** | 37.82 | 38.50 | **26.93** | **−30.1%** |
| resnet50_stem | 10.61 | 10.88 | 10.77 | −1.0% |
| **googlenet_pool_ceil** | 13.75 | 14.04 | **11.69** | **−16.8%** |
| inception_branch_pool | 13.72 | 14.37 | 14.41 | +0.3% |
| densenet_transition | 8.27 | 8.85 | 8.75 | −1.1% |
| resnetd_avg_down | 6.89 | 7.68 | 7.72 | +0.4% |
| resnet50_global | 14.14 | 14.24 | 14.69 | +3.1%, re-measured 14.05 vs 14.17: noise |
| spp_level4 | 6.08 | 6.67 | 6.62 | −0.7% |
| **resnet50_stem f32 + indices** | 31.25 | 30.87 | **29.29** | **−5.1%** |
| resnet50_global f32 | 26.24 | 26.95 | 27.53 | +2.2%, re-measured below: noise |
| **c3d_pool** | 27.27 | 28.27 | **23.63** | **−16.4%** |
| avg3d_padded | 8.38 | 8.64 | 8.50 | −1.6% |
| **adaptive_max3d** | 10.37 | 10.77 | **8.04** | **−25.4%** |

- The global pools run no graduated code (global_window is untouched; out_rot_banks is 0 there). Four alternating
  sessions of the f32 global: new 26.79 / 26.25 / 26.08 / 26.99 against base_z 26.91 / 26.69 / 25.80 / 26.41 µs.
- After the graduations, the focus ablation (µs): full 26.48, no_write 23.94, no_compute 16.50, reads_only 9.39,
  no_dm 22.40, sync_only 5.86. The math-thread zones are P1 2.7, P2 9.8, P2b 3.25 and P3 6.8 (p50) / 9.8 (max).

### Guard set (one representative per kernel path × placement; layout is TILE only)
- **DRAM output:** all 19 cells above, every variant:
  - MAX_BF16 aligned / edges;
  - MAX_BF16_IDX packed 2-D / 3-D;
  - MAX_F32_IDX 2-D / 3-D ragged;
  - AVG_BF16 / AVG_F32 2-D / 3-D;
  - global_window bf16 / f32.
- **L1 output** (`test_perf1_l1_out`, base_z → new, µs):

  | Cell | base_z | new | Change |
  |---|---|---|---|
  | segnet | 20.41 | 13.35 | −34.6% |
  | inception_stem_pool idx | 32.90 | 24.36 | −25.9% |
  | stem | 10.79 | 10.70 | −0.9% |
  | inception avg | 14.54 | 14.23 | −2.1% |
  | stem f32 + indices | 30.26 | 28.41 | −6.1% |

- **No regression outside the noise band.**
- **Golden:** 52 / 52 (`eval/golden_tests/aten_pool/`).
- **Unit net:** 696 passed + 2 pre-existing strict xfails (the sub-tile item and bf16 NaN). The files: `test_aten_pool`,
  `_3d`, `_adaptive`, `_avg`, `_edges`, `_extended`, `_global_window`, `_identity_once`, `_indices`, `_indices_debug`,
  `_packed_index`, `_precision_baseline`, `_sfpu_semantics_debug`, `_streaming`.
- **New tests:** `test_aten_pool_knobs.py` + `test_aten_pool_balanced_split.py`, 38 passed.

### Findings
- **Pre-existing, not a golden cell:** bf16 subnormal inputs reach DEST as +0 through srcA, so a bf16 max over them
  returns 0 with a different index. It is the same srcA flush as the bf16 NaN strict xfail. The fix would move bf16 x
  to an unpack-to-dest path, which would also bring back the bf16 fold's NaN / ±0 branches.
- **What binds the focus now:**
  - P2 (gathers and packs, plus 5 SFPU instructions per tap);
  - P3 and the last writes (2.5 µs exposed);
  - P2b's transposes (3.25 µs);
  - the 5.9 µs sync floor.
- **Next levers** (not floated this round, both T3):
  - fusing P2b into P2;
  - streaming P2b / P3 per output tile row.
- **Precision:** no option traded precision. Every candidate and every graduated path is bit-exact under the fixed
  contract: dtype, fp32_dest_acc_en / DEST mode and math settings untouched.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::BinaryMax` (eltwise/binary/sfpu/minmax.hpp); no kernel_lib element carries an index | capability | no binary SFPU element folds a candidate into a running max *together with a companion index* (a second DEST tile or the low half of the word) under the compare's predicate. BinaryMax's SFPSWAP max also ranks −0 below +0. The bf16 strict-`>` fold therefore stays raw SFPI (SFPGT + predicated moves). | n/a (inexpressible) | 26.93 (focus, whole op) | `aten_pool_compute.cpp:524` `fold_step`, `:429` `fold_row`, `:756` `fold_h_packed_pass` |
| SFPI itself, under the same missing index-carrying max element (family: eltwise binary SFPU minmax) | capability | SFPI cannot emit SFPLZ's sign-masked CC form (`SFPLZ_MOD1_NOSGN_CC_NE0`, the 2-instruction ±0 tie), and it compiles `vSMag != 0` to a full 32-bit SFPSETCC, which is wrong on −0. The per-row loop also needs the replay buffer (`lltt::record`), so the RISC's issue rate does not bound it; no helper exposes that. | 30.19 (same rule in SFPI, focus f32 + indices) | 28.79 | `aten_pool_compute.cpp:391` `raw_p2`, `:413` SFPLZ, `:675` `fold_w_pass`, `:846` `fold_h_indexed` |
