# Verification Report: aten_cumsum

Phase 0 = regime `stream_rows`: op `sum`, float32 x → float32 result, scan along the last dim, tile-aligned x, TILE,
interleaved DRAM/L1. One `ttnn.generic_op` dispatch per call (reader + compute + writer). Verified on Blackhole p150b
(11×10 compute grid), 2026-12-04.

## Code Review

### Fixed in this pass

| # | Finding | Fix |
|---|---------|-----|
| 1 | **Core-order invariant not asserted.** `start_row_tile` is a prefix sum over `ttnn.grid_to_cores(..., row_wise=True)`, which must be `split_work_to_cores`' own order (group 1 first). The design (Key Risks, "Core order vs split order") requires asserting that the CoreRangeSets match; the implementation asserted only the core *count*. | `aten_cumsum_program_descriptor.py`: assert every ordered core of group 1 / group 2 is `contains`-ed by `core_group_1` / `core_group_2`. Checked on host for 1, 2, 64, 111, 250 rows of tiles. |
| 2 | **Latent init-ownership hazard had no guard.** The compute kernel emits `copy_init` and then `transpose_dest_init<true,true>` once per kernel; the transpose init overwrites the math MOP `copy_init` programmed. That is correct only because a 32-bit unpack-to-dest `copy_tile` runs no math MOP. A bfloat16 x (srcA copy, Refinement 4) would silently run the wrong MOP. The `if x.dtype == float32` branch around the `UnpackToDestFp32` tag also made the tag look optional. | Host `assert x.dtype == ttnn.float32` next to the unpack-to-dest tagging, with the reason in the message and a comment. The tag is now unconditional. This makes the hazard fail loudly instead of silently when Refinement 4 widens SUPPORTED. The kernel-lib side (the chain's hoist gate files a custom `UnaryOp` under the SFPU cohort, so a custom element that touches the math MOP is invisible to it) is recorded below under Recommendations. |
| 3 | **DRY: the DEST window restated a kernel-lib constant.** `DEST_WINDOW_TILES = 4` was a literal copy of `DEST_AUTO_LIMIT` for fp32 half-sync. The two flags that determine it (`fp32_dest_acc_en=True`, `dst_full_sync_en=False`) were separate literals inside `ComputeConfigDescriptor(...)`. Flipping one flag would not have moved the floor of the overlap cap. | `FP32_DEST_ACC_EN` / `DST_FULL_SYNC_EN` are now module constants. The compute config reads them, and `DEST_WINDOW_TILES` is derived from them by `get_dest_limit()`'s formula (`dest_helpers.hpp`). `l1_ledger.md`'s symbol table is updated to match. |
| 4 | Macro hygiene: `ACS_ALL_LANES_ON` was never `#undef`'d (its two siblings were). | `#undef` added in `aten_cumsum_compute.cpp`. |
| 5 | No precision baseline test. | Added `tests/ttnn/unit_tests/operations/aten_cumsum/test_aten_cumsum_precision_baseline.py` (results below). |

After the fixes: acceptance 25/25 and the whole test directory 33/33 (dev mode). Golden: unchanged (5 pass / 37 xfail /
0 loud), with device-ns within noise of the pre-fix run.

### Checked, no change needed

- **Helper usage.** `scan_block` is `eltwise_chain(CopyTile, TransposeScanTranspose, PackTile)` with caller-managed
  block lifecycle. The input uses `WaitPolicy/PopPolicy::None` + `InputTileMapping::Block`, and the output uses
  `ReservePolicy/PushPolicy::None`. Per block there is one wait/pop and one reserve/push of the nominal `block_tiles`.
  The chain clamps its DEST window to `DEST_AUTO_LIMIT`. Init is owned by the caller (`InitReconfigOwner::Caller`) and
  emitted once per kernel.
  - The custom DEST element fuses transpose → scan → transpose. The raw TTI SFPU scan is justified: `cumsum_tile`
    carries one plain float32 running sum, which the Rules forbid, and its `first=true` clears LREG4–7, so a
    compensated carry cannot survive it.
  - I confirmed in `chain.inl` that DEST-only elements execute element-major with lanes in ascending order. That is
    what the in-register carry needs: tile k+1 is scanned after tile k inside a DEST window.
- **Dataflow.**
  - Both kernels use `TensorAccessor` + `noc_async_{read,write}_page` and `void kernel_main()`, and include
    `api/dataflow/dataflow_api.h`.
  - Reader: one reserve, one batch of reads, **one** barrier and one push per block.
  - Writer: one wait, one batch of writes, one `noc_async_writes_flushed` and one pop per block, plus a final barrier.
  - Push / wait / pop counts match across all three kernels (nominal `block_tiles`; ragged blocks narrow only the
    transfers and the compute).
- **Broadcast**: none in this op.

### Prompt rules (`eval/prompts/aten_cumsum.txt` § Rules)

All rules are MUST rules; there is no soft guidance.

Applicable at Phase 0, all satisfied:
- **One program per call, no other ttnn op.** Only `allocate_tensor_on_device` and one `generic_op`.
- **Float32 accumulation on the vector unit, nothing float32 through srcA/srcB.**
  - `cb_input_tiles` is tagged `UnpackToDestFp32`.
  - Transposes use the 32-bit `transpose_dest<true,true>`.
  - Every add is an SFPMAD in DEST.
- **Compensated carry with the finite guard.** `tile_end_two_sum`: two-sum into `(hi, lo)`, and `lo = 0` where `s` is
  not finite. `test_nan_inf` and the acceptance nan/inf case pass.
- **L1 bounded for any shape.** ≤ 256 KiB; no op dimension appears in any capacity.
- **Each variant compile-time.** There is one variant.
- **Program cache hit on a repeat call.** Covered by the acceptance test.
- **Output** has x's shape, a new buffer, TILE layout and the `memory_config` placement.

Not yet applicable; each re-arms with the refinement that adds the axis:
- Zero output padding / keep x's padding out → Refinement 1.
- bf16 RNE rounding once → Refinement 4.
- Exact 32-bit integers → Refinement 5.
- Convert to the result dtype first → Refinements 4 and 5.

No violations.

### Design conformance (`op_design.md`)

- **Algorithm**: as designed. Per tile: unpack-to-dest → 32-bit transpose → compensated row scan with the state in
  LREG4–7 → transpose back → pack. The scan follows the design's per-tile contract steps 0–3; the finite guard uses
  `SFPEXEXP` + `SFPIADD` CC.
- **Pipeline / RISC ownership**: reader on NCRISC/NoC0 and writer on BRISC/NoC1, as designed.
- **Parallelization.** `row_tiles` (independent) is spread over the full grid with
  `split_work_to_cores(row_wise=True)`; `w_tiles` (dependent) stays on one core, as designed.
  - Consequence: one-row-of-tiles shapes run on 1 of 110 cores. This includes **both perf-flagged top-p shapes**:
    (32, 32768) takes 478.5 µs against a prompt gate of ≤ 24.4 µs.
  - This is not a contract violation. Phase 0 is multi-core on the axis the design spreads. The design defers the
    dependent split (`row_split_exchange`) with a positive reason (it buys occupancy, not bytes) and keeps it reachable:
    the kernels already take a per-core W range in RT args.
  - It is filed as the first perf refinement (Refinement 3).
- **Inter-core communication**: none in Phase 0, as designed.
- **Blocking-model fidelity.**
  - `BLOCK_TILES_MAX` and `CB_DEPTH` are single-source host constants. `block_row_tiles` and `block_w_tiles` are
    derived once and passed as CT args to all three kernels.
  - CB pages are `CB_DEPTH × block_tiles`. No CB scales with `Wt` or the row count.
  - The overlap cap (a core's assignment spans ≥ `CB_DEPTH` blocks) is a measured departure (Mamba2 15.2 → 12.5 µs)
    and is recorded in the ledger.
  - **Expression**: reader, compute and writer each handshake once per block. Per-tile loops exist only inside a block
    operation (the NoC issue loop, the chain's DEST windows).
  - **Axis accounting**: both CBs span both block axes and scale with them.

## Registry Conformance

- `INPUT_TAGGERS` (`dim_kind`, `alignment`, both `(inputs, axes)`) is copied verbatim from the prompt.
- `SUPPORTED` declares every gated axis: `op, dtype, out_dtype, layout, dim_kind, alignment`.
- `EXCLUSIONS = []`.
- `validate()` checks, in order:
  1. The contract, raising `ValueError` named `aten_cumsum: …` and never `NotImplementedError`.
  2. SUPPORTED per axis (`UnsupportedAxisValue`).
  3. EXCLUSIONS (`ExcludedCell`).
- The entry point calls `validate()` first.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fix was needed: no `xpass_drift`.
- **INVALID audit** (`eval/golden_tests/aten_cumsum/feature_spec.py`): `INVALID = []`, which is correct.
  - Every TARGET cell is a scan torch defines.
  - A bool *result* is outside the universe: it is not in TARGET's `out_dtype`, and `validate()` raises `ValueError`
    for it.
  - The three sanity rules hold trivially.
  - The canonical bf8b + ROW_MAJOR entry does not apply: TARGET has neither `bfloat8_b` nor `ROW_MAJOR_LAYOUT`.
  - There are no weight tensors, so no canonicalization cells.

## L1 Ledger Audit (`l1_ledger.md`)

- **Currency.** Two rows (`cb_input_tiles`, `cb_output_tiles`) for the two declared CBs. Each size expression
  (`CB_DEPTH × block_row_tiles × block_w_tiles` pages × page size) matches the code. Fix 3 above updated the
  `DEST_WINDOW_TILES` symbol row.
- **Capacity vs live set.** Capacity equals the live set (`CB_DEPTH` blocks: double buffering, stated).
  - Over: none.
  - Under: none. Both CBs *span* `row_tiles → block_row_tiles` and `w_tiles → block_w_tiles`, and their capacity
    scales with both.
- **Page format vs DEST width.** Float32 pages with `fp32_dest_acc_en=True` on both CBs; they are the input and output
  ABI. No widened or truncating page.
- **Disjoint lifetime**: none. Both CBs live for the whole kernel concurrently (pipelining), and the justification is
  recorded.
- **Bounds / closed form.** `L1 = 2 × CB_DEPTH × block_tiles × tile_bytes ≤ 2 × 2 × 16 × 4096 B = 256 KiB`.
  - Both terms scale with `BLOCK_TILES_MAX` (through `block_tiles`) and `CB_DEPTH`.
  - No op dimension appears in any capacity.
  - The golden run recorded `device_l1_peak_bytes`:
    - 262144 on (32, 32768), (64, 2048) and (32, 4096);
    - 65536 on Mamba2 (overlap cap: block of 4).
- **Traffic budget.** x crosses DRAM once and the output once; there is no cross-core traffic. This is consistent with
  the code.
- **Cheapest-traffic split.**
  - `row_tiles` (built) ties on DRAM with `w_tiles` + exchange. The exchange adds a gather and a multicast; it is
    deferred with a positive reason and is now Refinement 3.
  - `row0_compact` reads 1/32 of the bytes for H == 1 shapes. It is deferred because its predicate selects only
    `non_aligned` shapes (unreachable at Phase 0), and is now Refinement 6.
- **Block-size defaults.** The interleaved default holds for step 1 (full-grid split of the independent axis).
  - Step 2 ("coarsest block that fits") is capped at 16 tiles rather than filling L1.
  - The cap is justified by measurement: `BLOCK_TILES_MAX = 4` measured 483 µs vs 478 µs on (32, 32768). The per-block
    overhead is negligible next to the 0.47 µs/tile math-thread cost, so a coarser block buys nothing.
  - The overlap cap is the other measured departure (above).
- **Filing.** No ledger finding needs a refinement. Later regimes' CBs (`cb_carry_state` for R2, the exchange CBs for
  R3) are pre-recorded in the ledger's deferred section. R2 and R3 must move them into the built table when they land.

## Precision Baseline

`test_aten_cumsum_precision_baseline.py`, against torch's CPU cumsum (float64 accumulation, rounded once). Columns:

- **Units**: the worst `|out − ref64| / (sqrt(n)·2^-23·M)`. This is the golden per-element rule without its factor 2,
  so the bound is 2 units. The prompt's emulated per-tile-prefix + compensated-carry kernel reaches 0.84; torch itself
  reaches 0.35.
- **ULP**: measured against torch's float32 result over prefixes untouched by float32 subnormals. The SFPU flushes
  subnormals, which the contract allows; flush-affected prefixes are counted separately and checked against the golden
  bound including the flushed mass.
- **Ratio**: `out / torch` over finite, normal reference elements.

| Shape (dim, inputs) | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | ULP p99 | Units (bound 2) | Ratio median [p5, p95] |
|---|---|---|---|---|---|---|---|---|
| (32, 32) (−1, randn) | 0.999999999 | 3.8e-06 | 6.0e-07 | 8.1e-08 | 512 | 28 | 0.544 | 1.0 [0.99999981, 1.00000022] |
| (64, 2048) (1, square) | 1.000000000 | 1.95e-03 | 1.0e-04 | 5.9e-08 | 3 | 1 | 0.549 | 1.0 [0.99999992, 1.00000007] |
| (1, 32, 64, 256) (−1, decay) | 1.000000000 | 6.1e-05 | 6.3e-06 | 1.0e-07 | 5 | 2 | 0.575 | 1.0 [0.99999990, 1.00000010] |
| (32, 32768) (−1, top-p probs) | 1.000000000 | 6.0e-08 | 2.8e-10 | 1.2e-08 | 4 | 1 | 0.388 | 1.0 [1.0, 1.0] |

On (32, 32768), 32768 prefixes are flush-affected (rows at temperature 0.3 hold ~1e-40 probabilities). All of them are
within the golden bound with the flushed mass included.

**Assessment.**
- The results are torch's within a few ULP on growing sums. The 512 max-ULP on randn (32, 32) is on near-zero partial
  sums of cancelling inputs: ULP is relative to a tiny result, while the bound-relative error there is 0.544 units.
- The worst element over all shapes is 0.39–0.58 units: under the emulated compensated kernel's 0.84 and far inside the
  bound of 2.
- The got/true ratio is centred on 1.0 with a ±2e-7 spread, so there is no scale or structural bug.
- The golden run agrees: PCC ≥ 0.99999999996, relative RMS ≤ 8.5e-7 on all 5 supported cells, including
  test_cancellation's 2^61 alternating sums and test_nan_inf's specials.

**Recommended tolerances.** Defaults hold. `DEFAULT_TOLERANCES[(float32, True)] = (PCC ≥ 0.999, rel RMS ≤ 0.01)` is
met with ≥ 5 orders of margin on RMS. The op's real gate is `helpers.check_cumsum`'s per-element rule (2 units, exact
region, specials, zero padding); keep it as the acceptance gate for every refinement.

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/aten_cumsum/` + `python3 -m eval.verify_supported` (final run, after the
fixes; the report is committed as `verifier_report.json` in this directory):

- supported_pass: 5
- xfail_expected: 37
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0

**xfail_expected → refinement coverage**: all 37 xfail cells are unlocked by named refinements in `op_requirements.md`.

| Refinement | Cells |
|---|---|
| R1 | 5 |
| R2 | 9 |
| R4 | 4 |
| R5 | 11 |
| R7 | 8 |

Every `(axis, value)` in `TARGET − SUPPORTED` is in a refinement:

| Axis value(s) | Refinement |
|---|---|
| `alignment=non_aligned` | R1 |
| `dim_kind ∈ {second_last, outer}` | R2 |
| `dtype=bfloat16`, `out_dtype=bfloat16` | R4 |
| `dtype ∈ {int32, bool}`, `out_dtype=int32` | R5 |
| `op=prod` | R7 |

`layout` has no gap (TARGET is TILE only).

### Device-kernel baseline (golden run, `device_kernel_ns`)

| Cell (float32, dim last) | Tiles | Cores | Device time | Reference |
|---|---|---|---|---|
| (32, 32768) top-p batch 32 — **perf-flagged** | 1024 (1 row of tiles) | 1 | 478.5 µs | prompt gate ≤ 24.4 µs; whole-tile DRAM floor 16.4–18.8 µs; ttnn.clone 22.3 µs |
| (1, 32, 64, 256) Mamba2 A_cumsum | 512 (64 rows × 8) | 64 | 12.7–13.1 µs | floor 8.2–9.4 µs; ttnn.clone 12.5 µs |
| (64, 2048) | 128 (2 rows × 64) | 2 | 32.7 µs | — |
| (32, 4096) test_cancellation | 128 (1 row) | 1 | 62.3 µs | — |
| (32, 128) test_nan_inf | 4 | 1 | 3.7 µs | golden only (≤ 32 tiles) |
| (1, 151936) top-p Qwen3 — **perf-flagged** | 4748 (1 row) | — | not supported until R1 | prompt gate ≤ 113 µs; row-0 floor 39.2–45.0 µs. Under `stream_rows` it would run on one core at ≈ 0.47 µs/tile ≈ 2.2 ms (estimate). |

The implementer's ablations on (32, 32768) show the one-row shapes are **compute-bound on the math thread**: all
compute stubbed 76 µs, scan stubbed 321 µs, transposes stubbed 289 µs, full 497 µs, at ≈ 0.47 µs/tile. The gap is
occupancy: 109 idle cores.

## Recommendations

- **Queue order.**
  1. R1 `non_aligned` unlocks the second perf-flagged case's full contract, so it precedes the first perf slot.
  2. R2 `second_last` / `outer`: the structural regimes, so the dtype and op refinements extend all three regimes once.
  3. R3 perf: `row_split_exchange` on both top-p shapes.
  4. R4 bf16.
  5. R5 int/bool.
  6. R6 perf: `row0_compact` on (1, 151936).
  7. R7 prod.
  8. R8 perf: knob co-tune / gap closure.
- **Variant isolation is a standing constraint.** The prompt says a path added later MUST NOT slow down passing paths.
  Every generality refinement must re-measure (32, 32768) and Mamba2 (and, after R3, the row-split regime) before and
  after.
- **Kernel-lib hazard (outside this op; documented, not fixed).** `chain.inl`'s hoist gate classifies every custom
  `UnaryOp` as SFPU cohort. A custom DEST element whose init programs the math MOP (a `transpose_dest` wrapper, as
  here) therefore escapes the math-MOP uniformity check. This op is correct only because its fp32 copy runs no math
  MOP; the host guard (fix 2) protects it. The implementer's breadcrumb suggests a `programs_math_mop` trait on custom
  `UnaryOp`s.
- **Precision.** No lever is needed; the float32 path is within 0.6 units everywhere measured.
- **L1 headroom.** ≤ 256 KiB per core is used and ~1.1 MiB is deliberately free for R3's resident chunk
  (≤ `RESIDENT_CHUNK_TILES_MAX = 128` tiles = 512 KiB). There is no OOM risk at any shape: no capacity depends on a
  tensor dimension.
- **Per-tile compute cost.** The two 32-bit transposes take ~43% of the 0.47 µs/tile. This matters only while a core
  holds many tiles of a row. After R3 the perf shapes hold 9–43 tiles per core and are DRAM-bound, so this is not
  filed. If R3's measurement shows the math thread still on the critical path, the design's "Two 32-bit transposes"
  lamp is a scan redesign, not a knob.
