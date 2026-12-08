# Verification Report: aten_binary

Phase 0 was verified on a Blackhole P150b with a 110-core grid. The inputs were:
- the implementation as committed at `89f0ab518d7`;
- `op_design.md`, `l1_ledger.md`;
- `eval/golden_tests/aten_binary/`;
- `eval/prompts/aten_binary.txt`.

The CLI artifact is `verifier_report.json`, committed next to this file (the run directory was `/tmp/aten_binary_verify/golden2`).

## Code Review

### What was fixed

1. **`SUPPORTED` under-claimed `alignment=non_aligned` (drift; fixed in the op file).**
   - The Phase 0 geometry is per-image `ceil(H/32)·ceil(W/32)`, and elementwise lanes never mix, so the padding lanes of a partial tile only feed padding lanes. The design says so itself (R3: "Lift the refusal and run the goldens").
   - Evidence, gathered with `create_program_descriptor` + `generic_op` and validate bypassed (`probes/probe_001.py`): bit-exact against torch for fp32 add/sub/mul on `(1,15,1024)`, `(1,7,33)`, `(1,36)`, `(100,)`, `(2,15,40)`, `(3,5,70,33)`.
   - There was no kernel change. Coverage now lives in `test_aten_binary_extended.py` (rank 1, both dims unaligned, several images, and a multi-block core assignment `(1,1,1000,1030)`, plus IEEE specials at `(1,36)`).
   - Golden effect: 3 cells plus `test_regression.py::test_float32_inf_nan` now pass.

2. **`SUPPORTED` under-claimed `op=div` (drift; fixed in the op file).**
   - The compute kernel already maps op_code 3 to `DivBinary` (fp32 DEST, Newton-refined quotient). Only validate() refused it.
   - Evidence (`probes/probe_003.py`): golden `DIV_TOLERANCES` met (ULP p99 = 1) on `(1,15,1024)`, `(1,7,33)` and `(1,128,3072)`. x/0 = ±inf, 0/0 = nan, inf/x and x/inf all match torch.
   - Coverage is in `test_aten_binary_extended.py` and the precision baseline.
   - Golden effect: the `(1,15,1024)` div cell and the LOOSE_CASE `(1,7,33)` div now pass.

3. **The CB ring was sized for two blocks when every core runs one (L1 ledger audit "capacity vs live set"; fixed).**
   - `cb_pages` was `BUFFER_DEPTH·block_tiles` unconditionally. On every target shape (decode, `(2,4,64,96)`, prefill) each core runs exactly one block, so half of every ring was dead L1.
   - The new rule is `cb_depth = min(BUFFER_DEPTH, ceil(tiles_per_core_group_1 / block_tiles))`, derived once on the host from the two knobs.
   - Ring closure still holds:
     - `cb_depth = 1` only when every core has a single block, so nothing crosses `fifo_limit` mid-stream;
     - `cb_depth = 2` keeps every capacity even, so it is a multiple of the compute quantum `q`.
   - Prefill fp32 footprint drops from 96 KB to 48 KB per core. Device time is unchanged (14.3–14.8 µs, matching the implementer's 14.0 µs within run-to-run spread).

4. **The DEST quantum was restated as a host literal with no tie to its source (DRY; fixed).**
   - `COMPUTE_SYNC_QUANTUM = 2` mirrors the helper's internal `chain_max_block_v`.
   - It is now compute CT arg 5, and the kernel `static_assert`s it against `chain_max_block_v<EltwiseChain<CopyTile<a>, CopyTile<b, D1>, OpElem, PackTile<out>>>`.
   - The guard was checked live: forcing the host value to 4 fails compilation with "host COMPUTE_SYNC_QUANTUM disagrees…" (`probes/probe_002.py`).
   - This matters for Refinement 1: the alpha chain has three DEST slots (`q = 1`), and a stale host value would otherwise hang instead of failing to build.

5. **Ledger currency.**
   - `cb_b_stage` (index 3) is marked deferred (R2) and not declared by the Phase 0 code.
   - The capacity, live-set, symbol-table and footprint rows were updated for `cb_depth`.

### Reviewed with no change needed

- **Kernel API usage**:
  - `void kernel_main()`, `api/dataflow/dataflow_api.h`, `TensorAccessor` (no `InterleavedAddrGen`);
  - `compute_kernel_hw_startup` called before the chain;
  - CB push/pop totals match per block in reader↔compute and compute↔writer.
- **Helper usage**: compute is one `binary_sfpu` chain over `tiles(core_flat_tiles).block_size(block_tiles)` with PerBlockSize lifecycles. No raw compute API is used, and there is nothing to fuse.
- **Design conformance**:
  - Algorithm: SFPU DEST-DEST in fp32 DEST, with `UnpackToDestFp32` on the inputs.
  - Pipeline: reader / compute / writer on NCRISC/NoC0, TRISC, BRISC/NoC1.
  - Distribution: `split_work_to_cores(full grid, row_wise=True)`, one contiguous flat range per core. 110 cores were active at 384 tiles.
  - Inter-core communication: none, which is correct.
- **Blocking-model fidelity**:
  - `BLOCK_TILES_CAP`, `BUFFER_DEPTH` and `MAX_B_LEAD_GROUPS` are each defined once on the host.
  - `block_tiles` is one CT arg shared by all three kernels. CB pages, loop trip counts and the grid are all derived from these knobs, and no CB scales with a whole-op dimension.
  - The reader takes one reserve per input CB per block, issues all a and b reads back to back, waits on one barrier, and pushes once.
  - The writer takes one wait per block, issues all writes, flushes once and pops once, with a single final barrier. This deviates from the design's per-block barrier, but it is valid and cheaper (the flush is what CB recycling needs).
  - Compute synchronizes per 2-tile DEST group. That is the helper's quantum and matches the design's stated intent.
  - Nothing is collapsed or half-turned.
- **Prompt `## Rules`**:
  - No ttnn op is called from Python: one `generic_op`, plus `allocate_tensor_on_device`, which only allocates.
  - Not yet applicable: no broadcast expansion (broadcast is refused) and no bf16 truncation (bf16 is refused).
  - Output shape, dtype, TILE layout and memory_config are correct.
  - `ValueError` is raised for every listed contract violation (6 acceptance cases).
- **One native dispatch per invocation**: confirmed. There is exactly one `ttnn.generic_op` per call.

### Known issue (no gating test; not fixed in this pass)

**Signed zero of a zero mul/div result (fp32 DEST).**
- The SFPU returns `+0` where IEEE and torch return `-0`. Measured bitwise (`probes/probe_004.py`):
  - `-0·5` and `0·(-5)` → `+0` (torch: `-0`);
  - `-0/5` and `0/(-5)` → `+0` (torch: `-0`).
- add and sub are bitwise exact, including signed zeros.
- Root cause:
  - mul: the fp32-DEST branch of `calculate_sfpu_binary_mul` is a bare `in0 * in1`. That is an SFPMAD with a `+0` addend, and `-0 + (+0) = +0`.
  - div: a zero dividend takes `calculate_sfpu_binary_div`'s exceptional-input branch, `nan_divisor - in0 * scale` with `nan_divisor = +0`, and `+0 − (±0) = +0`.
- The golden ULP metric and `torch.equal` both treat ±0 as equal, so no test can see it. It changes `1/x` downstream (`-inf` vs `+inf`).
- Concrete lever: an op-local sign fix-up after the op element, `result == 0 → setsgn(result, sgn(a) ^ sgn(b))`. That is a custom SFPU chain element, a few SFPU instructions per tile. A shared-LLK edit was out of scope for a verification pass. The lever is flagged in Refinement 1's notes because R1 reopens the mul/div chain variants.

## Registry Conformance

- **Op file**: `INPUT_TAGGERS` (broadcast, alignment), `SUPPORTED`, `EXCLUSIONS = []` and `validate()` are all present.
  - Both taggers take `(inputs, axes)`.
  - validate() runs contract `ValueError`s first, then SUPPORTED (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`), then the mechanism refusals: sharded placement, a non-32×32 tile, more than `MAX_B_LEAD_GROUPS` lead groups, and `alpha != 1`.
  - The entry point calls validate() first. The op file declares no `INVALID`.
- **Auto-fixes to SUPPORTED**: `alignment += non_aligned` and `op += div`, each backed by the probe evidence above and covered by tests.
- **INVALID audit** (`feature_spec.py`): `[{op: div, dtype: int32}]`.
  - It couples one kwarg with a's dtype, and b's dtype must equal a's, so no cross-tensor coupling is involved.
  - It is structurally impossible rather than "not yet": torch's int32 true division returns float, which would break the `out.dtype == a.dtype` universe.
  - The bf8b + ROW_MAJOR canonical entry does not apply, because TARGET has neither value. No norm-style weight canonicalization applies either.
  - Well-formed.

### TARGET − SUPPORTED accounting

| Axis | Missing value | Disposition |
|------|---------------|-------------|
| dtype | bfloat16 | Refinement 1 |
| dtype | int32 | Refinement 1 (int32 div: INVALID) |
| broadcast | row | Refinement 2 |
| broadcast | col | Refinement 2 |
| broadcast | scalar | Refinement 2 (Python number and one-element tensor) |
| op | div | **done** (verifier drift fix) |
| alignment | non_aligned | **done** (verifier drift fix) |
| layout | — | complete (TARGET is TILE only) |
| (not an axis) `alpha != 1` | — | Refinement 1 (tensor b); Refinement 2 (Python-number b) |
| (not in TARGET) sharded `memory_config` | — | Documented omission: TARGET has no `memory_layout` axis and the prompt specifies DRAM interleaved. The design notes local sharding would be a knob-turn (`cb_descriptor_from_sharded_tensor`) if TARGET ever adds it. |

All 23 `xfail_expected` cells map to Refinement 1 (8: 7 golden + 1 loose) or Refinement 2 (15: 11 golden + 4 loose). Nothing in that bucket is a queue gap.

## L1 Ledger Audit

- **Ledger currency**: the rows match the declared CBs (0, 1, 2) and their size expressions match the code (`cb_depth·block_tiles·P`). Row 3 (`cb_b_stage`) is now marked deferred.
- **Capacity vs live set**:
  - *Over*: all three streaming CBs had a depth-2 capacity against a one-block live set on single-block cores. **Fixed in place** with the `cb_depth` clamp.
  - *Under*: none. The `flat_tile` axis is spanned to `cb_depth·block_tiles` and the capacity scales with it.
- **Page format vs DEST width**: `fp32_dest_acc_en = True`.
  - Every CB is an input or output ABI page in the tensor's own dtype. No intermediate CB exists: copy, op, Typecast and pack share one DEST window.
  - No Float32 page sits behind a 16-bit DEST.
  - The future bf16 pages are ABI pages, and the output page sits after an RNE typecast that zeroes the low bits. The ledger already justifies both.
- **Disjoint lifetime**: none. All CBs are live together for the whole kernel (streaming), and the ledger says why aliasing or in-place reuse would serialize the pipeline.
- **Bounds and closed form**:
  - `block_tiles ≤ 8`, `cb_depth ≤ 2`, `P ≤ 4096`, `B_STAGE_TILES = 1`, and no op dimension appears in any capacity.
  - Total: `cb_depth·block_tiles·P·(2 + has_b_cb) + is_expanded·P` ≤ 196 KB.
- **Block-size defaults**:
  - Interleaved: the split's work units are spread over the full grid, then the block is the coarsest that fits (`min(8, per-core tiles)`).
  - The only departure on record was measured by the implementer: cap 2 on prefill was 15.6 µs vs 14.0 µs, so the cap stays 8.
- **Data-movement budget**:
  - It is present and consistent with the implemented split: a, b and out each cross DRAM once, with 0 cross-core bytes.
  - The cheapest-traffic split (`flat_tile` ranges) is implemented.
  - `mcast_b` and `b_row_cache` are recorded as deferred with positive reasons: the broadcast targets are latency-bound at ≤ 4 tiles per core, and the DRAM-bound target has no broadcast operand.
- **Per-core footprint**: `cb_depth·block_tiles·P·3` in Phase 0. Every term scales with `block_tiles` (block knob) and `cb_depth` (depth knob).

## Precision Baseline

Source: `tests/ttnn/unit_tests/operations/aten_binary/test_aten_binary_precision_baseline.py`, float32, broadcast none. Golden `make_inputs` (seed 1234); for div the divisors are kept at |b| ≥ 0.25.

| Shape | Op | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | ULP p99 / max | got/true ratio median [p5, p95] |
|-------|----|-----|-------------|--------------|------------------|---------------|---------------------------------|
| (1,1,32,32) | add / sub / mul | 1.0 | 0 | 0 | 0 | 0 / 0 | 1.0 [1.0, 1.0] |
| (1,1,32,32) | div | 1.0 | 4.8e-7 | 5.7e-9 | 2.0e-8 | 1 / 1 | 1.0 [1.0, 1.0] |
| (1,15,1024) (non_aligned) | add / sub / mul | 1.0 | 0 | 0 | 0 | 0 / 0 | 1.0 [1.0, 1.0] |
| (1,15,1024) (non_aligned) | div | 1.0 | 9.5e-7 | 5.7e-9 | 2.0e-8 | 1 / 1 | 1.0 [1.0, 1.0] |
| (2,4,64,96) | add / sub / mul | 1.0 | 0 | 0 | 0 | 0 / 0 | 1.0 [1.0, 1.0] |
| (2,4,64,96) | div | 1.0 | 9.5e-7 | 5.7e-9 | 2.1e-8 | 1 / 1 | 1.0 [1.0, 1.0] |
| (1,128,3072) | add / sub / mul | 1.0 | 0 | 0 | 0 | 0 / 0 | 1.0 [1.0, 1.0] |
| (1,128,3072) | div | 1.0 | 9.5e-7 | 5.9e-9 | 2.1e-8 | 1 / 1 | 1.0 [1.0, 1.0] |

**Assessment**:
- add, sub and mul are bit-exact against torch: correctly-rounded IEEE fp32 through `UnpackToDestFp32` and SFPU fp32. The one exception is the signed-zero issue above, which no metric sees.
- div is within one ULP everywhere.
- The ratio distribution is pinned at exactly 1.0, so there is no scale or structural signature.

**Recommended tolerances**: the defaults hold. The op meets the golden `helpers.TOLERANCES[float32]` (ULP p99 ≤ 1) with zero ULP for add/sub/mul, and meets `DIV_TOLERANCES[float32]` with max ULP 1.

## Verifier CLI Summary

Golden suite run `eval/eval_test_runner.sh eval/golden_tests/aten_binary/` followed by `python3 -m eval.verify_supported`:

- supported_pass: 6. The golden `(1,15,1024)` fp32 add/sub/mul/div cells, LOOSE_CASE `(1,7,33)` div, and `test_float32_inf_nan`. Before the verifier's fixes this was 0.
- xfail_expected: 23. All of them map to Refinements 1 and 2.
- invalid_skipped: 2 (int32 div).
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 2. `test_regression.py::test_bfloat16_round_half_to_even` and `::test_int32_wraparound`.
  - These numerics tests are not registry-driven and carry no xfail decoration. The op correctly raises the typed refusal `UnsupportedAxisValue` (a `NotImplementedError`) for bf16 and int32.
  - `verify_supported` buckets them as wrong-mode only because their status is `failed` rather than `xfail`.
  - They cannot be cleaned without implementing the dtypes; editing the read-only golden tests is not an option. They are the explicit Done-when gate of Refinement 1.
  - Before this pass there were 3: the third, `test_float32_inf_nan`, passes now that `non_aligned` is supported.

Unit tests: `tests/ttnn/unit_tests/operations/aten_binary/` passes 68 of 68 under `--dev`:
- the acceptance file `test_aten_binary.py` (29);
- `test_aten_binary_extended.py` (23, new);
- `test_aten_binary_precision_baseline.py` (16, new).

## Performance Baseline (device kernel ns, Tracy op CSV, fp32 add, 3 calls each)

| Shape | Tiles | Cores | Device kernel ns | DRAM bytes | Achieved |
|-------|-------|-------|------------------|------------|----------|
| (2,4,64,96) | 48 | 48 | 2 550–2 630 | 0.59 MB | latency-bound |
| (1,128,3072) | 384 | 110 | 14 300–14 860 | 4.72 MB | ≈ 325 GB/s |
| (1,128,3072), compute skipped | 384 | 110 | 13 270–13 900 | 4.72 MB | DM floor |
| (1,1,1024,1056) | 1056 | 110 | 30 650–31 420 | 12.98 MB | ≈ 420 GB/s |
| (1,1,2048,4096) | 8192 | 110 | 225 200–227 200 | 100.7 MB | ≈ 446 GB/s (compute skipped: same) |

Classification:
- Large shapes are DRAM-bound: compute is fully hidden, at about 446 GB/s against the 512 GB/s nominal peak.
- The prefill shape has one block per core, so read, compute and write serialize. About 1.3 µs of SFPU time is exposed on the critical path, and the DM floor itself is about 350 GB/s.
- That is the headroom Refinement 3 targets on the bf16 path.
- Golden 1-tile-per-core `(1,15,1024)` on 32 cores: add 2.4 µs, div 3.2 µs. The extra time for div is SFPU work on the critical path, which is relevant to Refinement 4.

## Recommendations

- **Queue rationale**: two generality refinements, then three perf refinements.
  - After the drift fixes, `TARGET − SUPPORTED` is just {bf16, int32} × {row, col, scalar}, plus alpha.
  - The dtype + alpha work is all compute-chain variants and host scalar plumbing, a single pass. The broadcast work is all b-operand delivery: reader regimes, `cb_b_stage`, and scalar fill.
  - Splitting either bundle would make a refinement that is too small (int32 alone is three op elements), or would split the `"scalar"` axis value across refinements, which it cannot be.
  - The order follows the prompt's R1→R2 sequence and satisfies the anchor rule: Refinement 1 lands the perf-1 contract (bf16 prefill).
  - Alpha is folded into Refinement 1 because the alpha=2 bf16 LOOSE_CASE becomes a supported cell the moment bf16 lands.
- **Perf targets**:
  - The prefill shape (DRAM-bound, from the prompt) and the 64-tile decode broadcast (the only decode shape above the 32-tile measurement floor; `(1,1,1024)` and `(1,1,1024)·(1,1,1)` are exactly 32 tiles and so are excluded by `perf_rules.txt`).
  - The COL-expanded `x·rstd` pattern.
  - No LOOSE_CASE is perf-flagged.
- **Cross-cutting**:
  - Never expose `compute_kernel_config`, because the signature is fixed. `fp32_dest_acc_en` must stay on.
  - The packer's default fp32→bf16 narrowing is not RNE (measured), so the explicit `Typecast` is mandatory and the design's "drop the Typecast" lamp is closed unless a packer RNE mode is found and proven with the ties test.
- **L1 / memory pressure**: none. The worst case is 196 KB per core at the cap.
- **Numerics without a gating lever**: the signed-zero mul/div deviation (Known issue above). It is advisory, with a concrete fix path.
