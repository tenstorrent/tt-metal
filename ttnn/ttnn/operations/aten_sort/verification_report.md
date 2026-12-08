# Verification Report: aten_sort

Phase 0 verification on Blackhole p150b (11×10 compute grid). Every test run went through `scripts/run_safe_pytest.sh --dev` or `eval/eval_test_runner.sh`; device probes went through `scripts/tt-probe.sh`.

## Code Review

### Fixed in place

| # | Finding | Fix |
|---|---------|-----|
| 1 | **SUPPORTED under-claimed two values the kernels already implement.** The `DESCENDING` compile-time flag was plumbed end to end: sentinel key, tie bit, network directions, `nan_patch` edge. A partial last tile already got per-element sentinels, and those restore to (0, 0), which zeroes the padding columns. `validate()` still refused `order=descending` and `alignment=non_aligned`, so the golden harness could never XPASS them. | Promoted both values after the evidence under Registry Conformance (all R1 and non-topk R3 golden items, plus a 50-case stress probe). |
| 2 | **DRY: the slab quantum `SLAB_TILES = 2` was written four times** (host plus reader, compute and writer). Every CB capacity (`SLAB_TILES · depth`) must be an exact multiple of the kernels' push/pop quantum (ring-wrap invariant), so the copies could drift. | The host is the single source and passes it as a compile-time arg to all three kernels. Compute `static_assert`s it against its DEST slab layout (`DST_POS0`, `DST_SLAB_TILES`): it is a mechanism cap fixed by the topk LLK (`dst_indices_offset`), not a tunable knob. |
| 3 | **DRY: `MAX_SHORT_LINE_TILES = 64`** was a second literal for the work-area bound, independent of `WORK_L1_BUDGET_BYTES`. Lowering the budget would have produced a work area over budget, because `block_tile_rows` was clamped up to 1. | Removed. `block_tile_rows_for` now asserts that one tile row's work area fits the budget, so the line bound derives from the budget knob. The clamp-to-1 that hid an overflow is gone. |
| 4 | L1 ledger out of date with the code: `n < 2^30` (the code enforces `n < 2^29` because of tie bit 30); stale `cb_pos_tiles` sharing text. | Fixed in `l1_ledger.md`, and `SLAB_TILES` and the budget-derived bound were recorded in its symbol table. |
| 5 | Perf bench env var typo `AATEN_SORT_SKIP_CHECK`. | Renamed to `ATEN_SORT_SKIP_CHECK`. |
| 6 | No test coverage for the promoted values. | Added `test_aten_sort_order_alignment.py`: 22 items covering both orders × 9 shapes across both regimes (sentinel tiles, partial tile rows, rank 1, one-element lines, ragged multi-block cores, the 64-tile line), descending special values (NaN first, payloads kept, ±0 one tie class), and descending stable ties. Each item uses the golden poison and dirties the outputs' DRAM first. |

Precision baseline: `test_aten_sort_precision_baseline.py` (below). After every fix, the unit directory passes **73 / 73** (`--dev`).

### Design conformance (op_design.md)

- **Algorithm**: matches. It is a stable bitonic network on canonical `(key, position)` pairs, one line per DEST column after an in-DEST 32-bit transpose. The implementer's documented deviations all sit inside block operations, and the topology, split and algorithm are unchanged:
  - normal-float key encoding instead of the design's `RAW_VALUES` LLK flag (measured: the network's DEFAULT value mode flushes subnormal words);
  - one resident position base tile;
  - an immediate-addressed cross-slab compare-exchange using the LLK's own stable comparator;
  - an edge-scan `nan_patch`.

  I re-derived the encoding's order (sign-magnitude keys with the halving's dropped bit as the most significant position-word tie-break, xored with sign and order) for positives, negatives, ±0, NaN and sentinels in both directions. The bit-exact random-word tests confirm it.
- **Data pipeline**: matches. The reader on NCRISC streams slabs (sentinel tiles are pushed unread); compute runs `keys_block → network_block → emit_block` (or `sort_slab_block`); the writer on BRISC does `nan_patch`, padding-row zeroing and writes.
- **Work distribution / filling the machine**: tile rows go across the full grid (`split_work_to_cores(..., row_wise=True)`), and `block_tile_rows` is the coarsest block that fits the core's assignment. The grid fills whenever `tensor_tile_rows ≥ 110`. Shapes with few tile rows run on few cores; for example the golden `sort_one_row` (1, 2048) uses one core for ~1.17 ms. That is the design's **deferred** `line_split_short` regime: it has the same DRAM traffic plus cross-core traffic, and buys only occupancy. It is not a contract violation. See Recommendations.
- **Inter-core communication**: none in Phase 0 (by design).
- **Blocking-model fidelity**:
  - Parameters: `block_tile_rows` (from `WORK_L1_BUDGET_BYTES`), `IN_DEPTH_SLABS`, `OUT_DEPTH_SLABS` and `NAN_FETCH_SLOTS` are host constants. Each is defined once, and every CB size, trip count and CT arg derives from it (after fixes 2 and 3).
  - The work area scales with `block_tile_rows × line_tiles_padded`. `line_tiles_padded` is bounded by the predicate `row_length == short` (≤ 64), so this is the sanctioned predicate-bounded residency, not an op-sized CB.
  - `WORK_BLOCKS` (the design's overlap lamp) is implicitly 1 and not a parameter. Turning it is not a parameter edit: the two alias ids of each work group run an **in-place** update whose pointers wrap at one block. A second block slot changes the alias pairing and the keys-stage reservation. It is recorded as a structural alternative for a measured perf phase, not a collapsed knob. No flagged perf shape is multi-block per core.
- **Expression**: compute is block-expressed. `keys_block` reserves and pushes the whole block once; each network pass waits and reserves once and pushes and pops once; `emit_block` waits once and pops once. Per-slab `tile_regs_*` windows are the DEST mechanism cap (one slab per residency), not a per-unit retire boundary.

  Reader and writer handshake once per slab (2 tiles per barrier), but their CBs (`cb_x_tiles`, `cb_*_out`) are streaming FIFOs whose planned extent is one slab, and the op is compute-bound (≥ 3.4K math cycles per slab-op against a 2-tile transfer). This is not an expression failure.
- **Axis accounting** (ledger): consistent. The work area spans `tile_row`, `line_tile` and `line_lane` with capacity scaling in both block extents; the streaming CBs stream `tile_row` and `line_tile` with a fixed slab window.

### Prompt rules (eval/prompts/aten_sort.txt `## Rules`)

Every MUST that applies to the current SUPPORTED holds:
- one `generic_op` dispatch, no other ttnn op from Python;
- torch's order, stable, NaN above all, ±0 equal;
- values bit for bit (random 32-bit words, NaN payloads, subnormals, −0.0);
- padding never sorted in, and both outputs' padding written as zeros (rows and, now, columns);
- per-core L1 bounded (resident work area ≤ 512 KiB, and long lines are refused rather than OOM);
- compile-time variants per mode / order, with a program-cache hit on the second identical call (tested);
- new output buffers placed by `memory_config`.

Advisory, unfollowed by design: "size the grid to the work" (dispatch grows with core count). The design records it as the grid-synchronization lamp; it is part of Refinement 3.

### Helper usage

- `generate_index_tile` (kernel_lib) is used for the position base tile.
- No kernel_lib helper sorts, merges, transposes 32-bit DEST tiles, or applies a paired-tile (2-in / 2-out) SFPU transform. The design's rejected-helper table is accurate (`eltwise_chain` owns the DEST window per call), so raw `copy_tile` / `pack_tile` / `tile_regs_*` / `topk.h` / `transpose_dest` is the correct layer.
- No multicast or semaphores exist yet. The long-line refinements must use the `ttnn.Mcast` / `McastArgs` helper (noted in Refinement 2).
- Correctness checks: CB push counts equal wait counts on every CB (x: `LINE_TILES_PADDED/2` slabs per tile row on both sides; outputs: `OUT_SLABS_PER_LINE` per tile row on both sides; `cb_pos_base` 1 / 1). TensorAccessor everywhere; `void kernel_main()`; `api/dataflow/dataflow_api.h` includes.

## Registry Conformance

- `INPUT_TAGGERS` (verbatim from the task, `(inputs, axes)` signatures), `SUPPORTED` (all 7 axes: dtype, layout, mode, order, dim_kind, alignment, row_length), `EXCLUSIONS = []` and `validate()` are all present and wired correctly. `validate()` raises the contract `ValueError`s in the task's order, then `UnsupportedAxisValue` per axis, then `ExcludedCell`. The entry point calls `validate()` first. The op file declares **no** `INVALID`.
- **Drift fix (verifier).** `SUPPORTED["order"] += ["descending"]` and `SUPPORTED["alignment"] += ["non_aligned"]`. Evidence, before promotion (SUPPORTED widened in-process only):
  - golden `sort_desc_1024`, `sort_1000`, `sort_desc_77`, `sort_rank1`;
  - `test_special_values[float32-sort-descending]`, `test_ties[float32-sort-descending]`;
  - `test_padding_never_sorted_in[cols_ascending, cols_descending, one_element_lines]`;
  - a 50-case stress probe: both orders × 14 shapes (slab / resident / ragged multi-block / rank 1 / (1, 1) / (17600, 1000)), random 32-bit words, NaN runs of 0–250 elements crossing tile segments.

  All passed. After promotion the golden suite is clean (below). No kernel change was needed. These values were the task's R1 and the sort half of R3.
- INVALID audit (`eval/golden_tests/aten_sort/feature_spec.py`): `INVALID = []`, which is well-formed.
  - TARGET has no ROW_MAJOR layout and no bfloat8_b, so the canonical bf8b+ROW_MAJOR entry does not apply.
  - The op is not norm-like (no weight axes).
  - The one tag combination no call can produce (outer + non_aligned) is never emitted by the taggers, so it needs no entry.
  - No cross-tensor couplings.

## L1 Ledger Audit

- **Ledger currency**: every declared CB has a row and every row a CB: `cb_x_tiles` 4 × 4096, `cb_pos_base` 1 × 4096, the work-area alias groups `{2,3}` and `{4,5}` at `block_tile_rows · line_tiles_padded` × 4096 each, `cb_values_out` / `cb_indices_out` 4 × 4096, and `cb_nan_fetch` 17 × 64. Size expressions match `aten_sort_program_descriptor.py`. Fixed: the `n` bound (`2^29`), the stale `cb_pos_tiles` sharing text, and the new `SLAB_TILES` / budget-bound symbol rows.
- **Capacity vs live set**:
  - Over: none unexplained. `cb_nan_fetch`'s +1 slot is stated (64-B base alignment). The output CBs are a real double buffer (writer patching one slab while compute packs the next).
  - Under: none. The work area spans `tile_row` and `line_tile` and its capacity scales with both.
- **Page format vs DEST width**: `fp32_dest_acc_en = True` and every page is 32-bit (`Int32`: raw keys, positions, values, indices). There is no 16-bit page to truncate an accumulation and no wide page under 16-bit DEST. `cb_nan_fetch` is dataflow-only.
- **Disjoint lifetimes**:
  - `cb_x_tiles` vs the work area and the output CBs: overlapping by pipelining across blocks; justified in the ledger.
  - The work-area ids: aliased on purpose (two credit counters over one region as the pass barrier; each pass updates in place).
  - Nothing left unjustified.
- **Bounds and closed form**: every symbol in a capacity expression is bounded with its predicate (`line_tiles_padded ≤ 64` from `row_length == short`, now enforced by the budget assertion; `block_tile_rows ≤ 512 KiB / (2 · line_tiles_padded · 4096)`; `n < 2^29`). The total is closed-form.
- **Per-core footprint**: resident_sort ≤ 565 KiB, composed of:
  - inputs `(2·IN_DEPTH_SLABS + 1)·4096` = 20 KiB;
  - work area `2·block_tile_rows·line_tiles_padded·4096` ≤ 512 KiB, the only term that scales (with `block_tile_rows` and the line extent);
  - outputs `4·OUT_DEPTH_SLABS·4096` = 32 KiB;
  - NaN scratch ~1 KiB.

  slab_sort is 53 KiB.
- **Data-movement budget**: present and consistent with the code.
  - x crosses DRAM once (real tiles only), plus one 64-B face row per output NaN.
  - Values and indices cross once each; positions are generated, not read; there is zero cross-core traffic.
  - The cheapest-traffic split (tile rows across cores) is the one implemented. `line_split_short` is a deferred regime row with a positive reason: it saves no DRAM byte and adds cross-core traffic.
- **Block-size defaults**: the interleaved default holds. The work is spread across the full grid first, then the coarsest block that fits the core's assignment is taken.
- Ledger findings filed as refinements: none (all were fixed in place).

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_sort/test_aten_sort_precision_baseline.py`: random logits `3·N(0,1)`, values compared with `torch.sort(stable=True)`. PCC uses `comp_pcc`, abs deltas `comp_allclose`, ULP `comp_ulp`. Relative RMS is the RMS error over the reference's std (as `check_output`). The ratio columns are got/true over finite non-zero reference elements.

| Shape (regime) | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true median (p5, p95) | Index / bit mismatches |
|---|---|---|---|---|---|---|---|
| (64, 64) — slab_sort | 1.0 | 0 | 0 | 0 | 0 | 1 (1, 1) | 0 / 0 |
| (64, 256) — resident, 8 tiles | 1.0 | 0 | 0 | 0 | 0 | 1 (1, 1) | 0 / 0 |
| (3, 2, 32, 512) — resident, 16 tiles | 1.0 | 0 | 0 | 0 | 0 | 1 (1, 1) | 0 / 0 |
| (64, 2048) — resident, 64 tiles (19 passes) | 1.0 | 0 | 0 | 0 | 0 | 1 (1, 1) | 0 / 0 |
| (3, 1000) descending — non_aligned, 32 tiles | 1.0 | 0 | 0 | 0 | 0 | 1 (1, 1) | 0 / 0 |

**Assessment**: bit-exact on every shape. An ordering op moves words and never computes a value. Special words are covered elsewhere: NaN payloads, ±0, subnormals and random 32-bit patterns in the acceptance, debug, order/alignment and golden numerics tests. With every ratio exactly 1.0 there is no scale-bug signature, and no `numerical-precision` cell exists.

**Recommended tolerances**: exact. `helpers.check_sort` compares indices and value bits; there is no `TOLERANCES` entry, and none is needed.

### Performance (reference, not re-measured)

From the implementer's `changelog.md` (DEVICE KERNEL DURATION, one call, p150b): 64×64 16.8 µs (2 cores), 4096×64 29.8 µs (110), 1024×128 39.5 µs (32), 64×256 83.2 µs, 3×2×32×512 200.7 µs, 1×2048 1173 µs (1 core), 64×2048 1173 µs (2 cores), 4096×2048 2399 µs (110).

The verifier's changes compile to identical kernels (`SLAB_TILES` is the same `constexpr` value; the host clamp change is a no-op for every shape a valid call can reach). A profiled re-measure was not run because this session is restricted to `--dev` runs, and watcher-instrumented timings are not comparable. The descending variant is a separate compile-time program and leaves the ascending kernels untouched.

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/aten_sort/ generated/aten_sort_verify/golden_final` + `python3 -m eval.verify_supported` (copy: `verifier_report.json` in this directory):

- supported_pass: 15
  - golden `sort_2048`, `sort_partial_rows`, `sort_one_row`, `sort_desc_1024`, `sort_1000`, `sort_desc_77`, `sort_rank1`;
  - special values asc / desc;
  - ties asc / desc;
  - padding `rows_only`, `cols_ascending`, `cols_descending`, `one_element_lines`.
- xfail_expected: 35 (every one maps to a refinement in `op_requirements.md`; mapping below)
- invalid_skipped: 0 (INVALID is empty)
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1 — `test_regression.py::test_invalid_call_raises_value_error`. It is **not an op defect**. Under `eval_test_runner.sh` the harness wraps every test in an L1 graph capture and fails any test whose capture peak is 0 (`eval/l1_profiling.py`, `capture_for_item`: `L1ProfilingError: ... peak_total=0`). This test never dispatches, because every call must raise `ValueError` in `validate()`, so the peak is always 0. It passes under `scripts/run_safe_pytest.sh` (verified). Harness fix needed (exempt non-dispatching contract tests from the positive-peak requirement); see Recommendations.

Baseline before the drift fix: 6 supported_pass, 44 xfail_expected, the same harness item, and 0 in every loud category.

**TARGET − SUPPORTED → queue** (all 35 xfails covered):
- `mode: topk` → Refinement 1 (11 items: 7 golden, 4 numerics)
- `row_length: long` → Refinement 2 (sort: `hf_topp`, special long, ties long) and Refinement 4 (topk: `hf_topk`)
- `dim_kind: second_last, outer` → Refinement 5 (`head_topk_tokens`, `outer_topk_2`, ties dim0)
- `dtype: bfloat16, int32` → Refinement 7, which also covers the bf16 / int32 cells on the long and dim paths: `attn_topk_32`, `mask_sort`, `expert_argsort`, `int_topk_10`, `sort_bf16`, `llama_topk_50`, `expert_argsort_long`, `gpt2_sort_desc`, `sort_down_50`, `channel_sort`, special bf16, ties int32, 4 × int32 extremes, padding `down_columns`.

`order` and `alignment` are complete; `layout` has only TILE in TARGET. No documented omission.

## Recommendations

- **Refinement order and classification** (`op_requirements.md`):
  - Refinement 1 (topk) alone lands the full contract of the first perf-flagged shape (`moe_routing_1024`), because descending is already supported.
  - The remaining generality refinements run hardest-first: long sort (scheme-change), long topk (scheme-change; depends on R1 and R2), dims (new walks plus independent-axis splits), and dtypes (keys and CB formats only, last). That deviates from the task's R4-before-R5 order. The long-line perf targets are float32, so nothing they need waits on dtypes.
  - Perf phases follow the 2:1 cadence in the order the flagged cases appear: `moe_routing_1024` (R3), `hf_topk` (R6), `hf_topp` (R8).
  - Long lines are split into sort (R2) and topk (R4) because each is a separate scheme-change and long topk with `k > 64` is the first `k` of the long sort. An interim `EXCLUSIONS {row_length: long, mode: topk}` keeps the rectangle honest between them.
- **Integer / bfloat16 keys vs the network's float mode** (cross-cutting, Refinement 7): the network flushes subnormal value words. Raw int32 keys (every |w| < 2^23 is a subnormal pattern) and widened bf16 subnormals must go through the existing halving encoding, and int32 must not inherit the float "±0 tie class" (−1 ↦ `0x80000000`).
- **Occupancy on few-tile-row sorts** (no refinement; the perf phases must target the flagged shapes): `sort_one_row` (1, 2048) runs on 1 core and `sort_2048` (64, 2048) on 2, at ~1.17 ms each. Once R2 / R3 build the cross-core exchange and `line_split_short`, measure extending the line-split predicate to short sorts with `tensor_tile_rows < grid`. The design defers it with "sort joins the predicate only if R2's measurement shows the merge exchange beating one core per tile row".
- **Overlap lamp (`WORK_BLOCKS = 2`)**: a structural change to the in-place aliased ping-pong, not a parameter. Measure it only if a flagged shape becomes multi-block per core.
- **Harness**: `eval/l1_profiling.py` should not require a positive L1 peak from tests that never dispatch (the golden suite's contract test). Until it is fixed, every graded run shows this op's contract test as `failed` / `no_axes_found`.
- **Watch L1 on future regimes**: the resident work area is the only scaling term (≤ 512 KiB). Collectors and landing areas added in R2 / R4 must be bounded per core (the design bounds them by `2·n/P` elements under regular sampling and `cores_per_line × 64` runs).
