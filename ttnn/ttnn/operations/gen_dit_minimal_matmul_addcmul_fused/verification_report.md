# Verification Report: gen_dit_minimal_matmul_addcmul_fused

Verifier pass on the Phase 0 implementation (commit `12ad188438f`), Blackhole p300c, 11 × 10 grid, 2026-12-03.

## Code Review

Reviewed: the op file, the program descriptor (split ranking, L1 solve S1–S5, CB build), the compute kernel, the
reader's epilogue-row paths (`out_rows.hpp`, residual prefetch / stream, bias / gate rows, R1e tail), the writer
interface, `l1_ledger.md`, against `op_design.md`, and the op prompt's `## Rules`.

**No code changes were needed.** Every check below passed as found:

- **Helper usage.** The epilogue is one `eltwise_chain` per block: `BinaryFpu<Add, Row>` bias (or `CopyTile`) into D0,
  `UnaryBcast<Row>` / streamed `CopyTile` gate into D1, streamed residual into D2, `Addcmul<DF, D2, D0, D1, D0>`, and
  `PackTile` with `PerOuter` reserve / push. Fronted operands use `(None, None)` lifecycles, as the chain's caller
  contract requires. The K-walk is `matmul_block<…, Interm, TileRowMajor, …>` or the measured raw
  `kw::matmul_accumulate_interm` (a documented seed bypass). Multicast uses `McastArgs` / `ttnn.Mcast`. Every tensor goes
  through `TensorAccessor`; kernels use `kernel_main()` and `api/…` include paths.
- **Blocking-model fidelity / DRY.** Every block knob is a field of `Blocking` / `GridChoice` and is carried into
  CT / RT args. Every CB page count is computed from those fields in one place (`act_kblock_tiles`,
  `weight_kblock_tiles`, `block_tiles`, `rows_resident · block_n`, `DEPTH_OUT · write_batch · sb_h · block_n`). No CB
  scales with a whole-op dimension, except the predicate-guarded resident slabs (R1e / R1g, `block_k = K` only when the
  slab fits, with the streaming R1a walk as fallback), which is the sanctioned residency fast path. The only repeated
  literal is `dest_limit = 4 / 8`, and it is defined once in `_geometry()`.
- **Expression.** The reader pushes the residual / full gate one tile row (`block_n` pages) per handshake. The writer
  drains per row-group batch. Compute waits on the streamed residual per tile, but under fp32 DEST the chain clamps to
  1 lane (3 live slots), so a per-block wait would buy nothing. This is not a half-turned knob.
- **Work distribution.** All 110 cores are used on every LOOSE_CASE (R1a 10 × 11 / 11 × 10, R1b-bank on 110). Both
  dataflow halves are batched (K-delivery barriers, row-group write batches, and a tail-write split between NoC0 and
  NoC1).
- **Prompt rules (MUST).** The op picks the split / blocking itself (`config` never read). The grid and banks come from
  the device. Every operand is read through accessors. The epilogue is fused before the pack, in the fixed order. The
  scalar is an RT arg, always applied. Per-core L1 is bounded (S4 raises only below the minimum block). There is no
  cross-core K split, so output is bit-identical. One `generic_op` dispatch per call. No violations.
- **Prompt rules (prefer).** "Multiply a float32 gate at float32 precision" is not yet applicable (gate_dtype float32
  is not in SUPPORTED); it is written into Refinement 1.

**Measured deviations from `op_design.md`.** Each is recorded in the changelog by the implementer and checked here as
justified:
- `PRICE_TRAILING_EPILOGUE = False` (the design prices the trailing epilogue on every call). Measured: always-on
  pricing drove tall splits to 4-row M-blocks that re-deliver B (Wan 480p 2597 → 1934 µs with it off).
- `BLOCK_K_FLOOR = 4` (design 8). Measured: Qwen wo 655 → 523 µs.
- An fp32 residual goes through srcA (tf32) rather than `UnpackToDestFp32`. It stays within the `(float32, True)`
  limits; the precision baseline below measures it as a −5e-4 ratio bias. Folded into Refinement 1.

## Registry Conformance

- `INPUT_TAGGERS` (`gate`, `alignment`, `a_batch`), all with the `(inputs, axes)` signature. `SUPPORTED` covers every
  TARGET axis. `EXCLUSIONS = []`. `validate()` checks SUPPORTED per axis, then EXCLUSIONS, raising
  `UnsupportedAxisValue` / `ExcludedCell`. The entry point runs the contract `ValueError`s (op_design.md step 1), then
  `validate()`, before any device work. The op file does **not** declare `INVALID`.
- No drift fixes were needed (0 xpass_drift).
- **INVALID audit** (`feature_spec.py`): `[{"gate": "per_batch"}]`. It is single-tensor (the gate), a structural
  refusal (stock TT_FATALs on it), and not a "not yet" entry. The bf8b + ROW_MAJOR canonical entry is not needed
  because TARGET `layout` is `[TILE]` only (stock refuses ROW_MAJOR). The op is not norm-like, so it has no weight
  canonicalization cells. Well-formed.

## L1 Ledger Audit

- **Currency.** The ten CB rows match the descriptor's allocations: indices, page formats, capacity expressions, the
  conditional allocation (bias row iff bias; gate row vs gate tiles by kind; staging iff split lines; R1e tail), and
  `cb_partials` always allocated. The `Implementation reconciliation` section already records the measured
  `BLOCK_K_FLOOR` / pricing changes.
- **Capacity vs live set.** `cb_residual_tiles` / `cb_gate_tiles` exceed the 2-row live set by the S5 prefetch depth,
  which is stated and spends only leftover L1. `cb_partials` is exactly one block (mechanism cap). No over-sized or
  collapsed buffers.
- **Page format vs DEST.** `cb_partials` is Float32 iff `fp32_dest_acc_en`, else Float16_b. It matches in both
  directions.
- **Disjoint lifetimes.** Every "Shares with / why not" cell has a concrete reason (concurrent in the epilogue window,
  different formats, or exclusive by gate kind).
- **Bounds.** Every capacity symbol is bounded in the symbol table. `tensor_k_tiles` appears only under the
  predicate-guarded R1e / R1g slab. `tensor_m_tiles` / `tensor_n_tiles` appear in no capacity.
- **Data-movement budget.** It is present and consistent with the implemented splits. R, a full G and the output cross
  DRAM once under every split. The row operands' `grid_m'` re-reads are a `deferred` regime row with a positive reason
  (≤ 4 % of any LOOSE case's bytes, off the walk's critical path, and R1e covers the shapes where B is multicast once).
  The cheapest-traffic split (R1a / R1b / R1e) is the implemented one.
- **Block-size defaults.** Interleaved: the full grid is used, then the coarsest block that fits (one whole-region
  block on Qwen wo and FLUX to_out, with K split by S2). The departure (`BLOCK_K_FLOOR` 8 → 4) is justified by
  measurement.
- **Per-core footprint** (ledger closed form):
  `F = depth_act·bm·bk·a + depth_w·bk·bn·b + bm·bn·p + DEPTH_OUT·wb·sb_h·bn·o + bn·(bias + g_bcast) + rows·bn·(r + g_full) [+ S·bk·(bm·a + bn·b)]`.
  `block_k` scales the operand rings and staging, `bm·bn` scales `cb_partials`, `bn` scales the output ring and the rows,
  and `residual_rows` scales only the R / G stream.
- **Findings: none.** Nothing to fix in place or fold into a refinement.

## Precision Baseline

`tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_precision_baseline.py`
(8 cases, all pass). The reference is fp32 over the device-stored operands. The ULP figure is the bf16 ULP of the
reference. The ratio is got / true over elements with |ref| > 1e-3 · max.

| Case | Shape (A @ B, gate) | Config | PCC | Max Abs Err | Mean Abs Err | Rel RMS | ULP p50 / p99 | Ratio med [p5, p95] |
|------|---------------------|--------|-----|-------------|--------------|---------|---------------|---------------------|
| small_bcast | 256×512 @ 512×384, bcast | bf16, HiFi4, fp32 DEST | 0.9999986 | 0.0164 | 0.00149 | 0.00169 | 0.3 / 2.7 | 0.99989 [0.9968, 1.0030] |
| medium_full_bias | 1024×512 @ 512×256, full, bias | bf16, HiFi4 | 0.9999986 | 0.0616 | 0.00295 | 0.00171 | 0.3 / 3.4 | 0.99982 [0.9966, 1.0030] |
| folded_m50_full | 2×50×128 @ 128×96, full | bf16, HiFi4 | 0.9999986 | 0.0345 | 0.00221 | 0.00173 | 0.3 / 3.0 | 0.99980 [0.9966, 1.0030] |
| deep_k_bcast_bias | 64×4096 @ 4096×512, bcast, bias | bf16, HiFi4 (multi-K-block) | 0.9999986 | 0.0228 | 0.00180 | 0.00169 | 0.3 / 2.8 | 0.99988 [0.9967, 1.0030] |
| large_klein_hifi2 | 2048×3072 @ 3072×1536, bcast | bf16, HiFi2 (R1a, 110 cores) | 0.9999949 | 0.0575 | 0.00396 | 0.00363 | 0.6 / 28.2 | 0.99863 [0.9839, 1.0129] |
| dest16_deep_k | 256×2048 @ 2048×512, bcast, bias | bf16, HiFi4, 16-bit DEST | 0.9999814 | 0.104 | 0.00634 | 0.00647 | 0.9 / 59.1 | 1.00108 [0.9714, 1.0319] |
| fp32_full | 256×1024 @ 1024×384, full, bias | fp32, HiFi4, fp32 DEST | 0.9999998 | 0.00711 | 0.00070 | 0.00080 | 0.1 / 5.2 | 0.99948 [0.9967, 1.0021] |
| bfp8_weights | 512×1024 @ 1024×512, bcast | bf16 A, bfp8 B / R | 0.9999986 | 0.0311 | 0.00172 | 0.00169 | 0.3 / 3.1 | 0.99987 [0.9967, 1.0030] |

**Assessment.** Every case is well inside its `helpers.tolerance_for` row, for example bf16 / fp32 DEST at HiFi4
(0.99998, 0.005) against a measured 0.9999986 / 0.0017. The ratio spreads are broad and centred on 1.0, so there is
no scale / structural bug.
- **ULP max:** very large only where the reference is near zero (cancellation in `R + Z·G`). Expected; the p99 values
  are the meaningful ones.
- **fp32 case:** the median sits 5e-4 low, which matches truncating the fp32 partials / residual to tf32 through srcA.
  The lever (`UnpackToDestFp32`) is in Refinement 1.

**Recommended tolerances**: the defaults hold (`helpers.TOLERANCES` / `HIFI2_TOLERANCES` / `LOFI_TOLERANCES`).

## Verifier CLI Summary

The golden suite ran in four chunks (each under the 10-minute tool cap) with `eval/eval_test_runner.sh`:
- cartesian `test_op`, split broadcast / full gate;
- `test_op_loose` + `test_op_feature`;
- `test_regression.py` + `test_translated.py`.

The results were merged into `generated/verifier/merged/`, and `python3 -m eval.verify_supported` was run on the merged
results. A compact copy (summary, every non-pass category in full, xfail counts per axis group) is in this directory as `verifier_report.json`; the full 1.5 MB report is over the repo's 500 KB file limit.

- supported_pass: **617** (512 cartesian + 72 loose / feature + 33 translated tests)
- xfail_expected: **1549**
  - 1536 cartesian cells with gate_dtype ∈ {bfloat8_b, bfloat4_b, float32}
  - 4 translated fp32-gate tests
  - 9 sharded residual / gate feature cells

  These are exactly `TARGET − SUPPORTED`: Refinements 1 and 2.
- invalid_skipped: 0 (no INPUTS shape tags `per_batch`)
- supported_fail: **0**
- xpass_drift: **0**
- xfail_wrong_mode: **0**
- invalid_unexpected: **1**. `test_translated.py::test_fused_ternary_per_batch_gate_refused` deliberately calls the
  INVALID per-batch gate and expects a `ValueError`, and the op raises one before any device work.
  - The CLI files every *run* INVALID-tagged test here.
  - The test also FAILED under the graded runner. The cause is the harness's L1 profiler
    (`eval/l1_profiling.py`, `EVAL_CAPTURE_L1=1`), which raises `L1ProfilingError: peak_total=0` because a refusal
    allocates no L1. Re-run with `EVAL_CAPTURE_L1=0`, it passes.
  - This is an eval-harness interaction with negative tests, not an op defect. The op must not allocate before
    refusing.
- no_axes_found: 12 (`test_regression.py`, all passed; they carry no registry axes)
- Acceptance: `tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/` **78 / 78** passed under `--dev`
  (70 existing + 8 precision baseline).

**TARGET − SUPPORTED coverage**: `gate_dtype` {bfloat8_b, bfloat4_b, float32} → Refinement 1; `addcmul_memory`
{sharded} → Refinement 2. No other gaps and no omissions.

## Device-time baseline (perf-flagged LOOSE_CASES + neighbours)

`--profile` with no `--dev`, because watcher polling would distort device time. Values are DEVICE KERNEL DURATION on
110 cores.

| Case | Phase 0 (µs) | Roofline (µs) | Stock (µs) | Plan |
|------|--------------|---------------|------------|------|
| **Qwen wo 4096³ LoFi (PERF FOCUS)** | **523.6** | 322.8 (1.62×) | 719.8 | R1a 10×11, 13×12 block, 22 K-blocks of 6, residual_rows 5 / 13 |
| **FLUX.2-dev to_out 2048×6144×3072 (PERF FOCUS 2)** | **377.8** | 363.1 (1.04×) | 570.8 | R1a 11×10 rect_t, 6×10 block, 20 K-blocks of 10, residual_rows 6 / 6 |
| FLUX.2-dev prompt 256×6144×3072 | 101.4 | 96.0 | 192.3 | R1b-bank on 110 |
| klein to_out 2048×3072×1536 | 137.2 | 90.8 | 130.0 | R1a 11×10 rect_t |
| klein prompt 256×3072×1536 | 47.5 | 27.5 | 63.6 | R1b-bank on 110 |

## Recommendations

- **Queue.** R1 gate dtypes, R2 sharded residual / gate, R3 perf (Qwen wo), then all perf: R4 (FLUX to_out), R5 (Qwen
  wo round 2). The perf-1 contract (Qwen wo's full config) is already supported at Phase 0, so R1 / R2 unlock nothing
  for it.
- **klein to_out** is at 1.05× stock (137 vs 130 µs), the one LOOSE case not beating stock. It is not perf-flagged, so
  it gets no perf slot of its own. Keep it in the guard set: the implementer attributes it to operand DM on fixed R1a
  lines (`a_line > b_line` keeps it off the split lines).
- **Harness.** `test_fused_ternary_per_batch_gate_refused` fails under graded L1 capture through no fault of the op.
  The eval harness should exempt tests that end in an expected refusal, or treat `peak_total = 0` inside
  `pytest.raises` as no-op. Reported here, not changed (eval files are read-only for agents).
- **Golden run length.** The full golden directory takes about 12 min with precompile, which is over the 10-minute
  foreground tool cap. Chunk it as above (pass `-k broadcast` / `-k "not broadcast"` to the runner; `-k` does not
  accept `=`).
- **Seed changelog.** Entries below this run's Phase 0 describe the seed ops and still carry their own "Phase 0" /
  "Refinement N" titles. Do not read their refinement numbers as this op's queue.
