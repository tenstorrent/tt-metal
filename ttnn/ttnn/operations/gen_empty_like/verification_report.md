# Verification Report: gen_empty_like

The op is a host-side allocation: `validate(x)` followed by
`ttnn.allocate_tensor_on_device(x.spec, x.device())`. It has zero device programs, kernels and
CBs, and reads no data (op_design.md, regime R-alloc). The review therefore covers registry
conformance, the spec's MUST rules, and host-visible cost, which is this op's whole cost.

## Code Review

### Prompt rules (`eval/prompts/gen_empty_like.txt` `## Rules`)
| Rule | Status |
|---|---|
| MUST NOT launch a device program | ✓ No `ProgramDescriptor`, `generic_op` or kernel dir. Acceptance and golden `no_program` cells assert 0 program-cache entries added. |
| Result MUST carry x's shape/dtype/layout/memory config incl. shard spec, no rebuilt spec | ✓ Allocated from `x.spec`. The golden `placement` cell checks c4 field by field. |
| Result MUST be newly allocated, x unchanged | ✓ One fresh allocation per call, no cache of tensors. Golden `new_storage` ×4 and `live_outputs=3` pass, x bit-identical. |
| MUST allocate with `ttnn.allocate_tensor_on_device` from x's spec; no other creating/copying ttnn call | ✓ That is the only ttnn call that creates a tensor. |
| SUPPORTED == TARGET; only the four taggers; no size/rank/alignment axis; no EXCLUSIONS | ✓ |
| BB-01..BB-09 (model-wide) | ✓ or vacuous: zero programs, so the rules about kernels, NoC, image size, program cache and plans have nothing to apply to. BB-05: the only L1 used is y's own shard (c4), equal to x's. BB-22: tests stay on the four contracted cases. |

No MUST/MUST NOT violations were found. There are no soft (prefer/avoid) rules.

### Fixes made
1. **`validate()` host cost (perf lamp in op_design.md).** The original `validate()` cost about 6.3 µs per call, the same as the allocation itself on DRAM cases. That made the op **2.1× slower than stock `ttnn.empty_like`** on c1–c3, against a contract goal of faster than the incumbent and within 1.35× of the bound. Profiling showed two main costs: `tuple(int(d) for d in x.shape)` at about 2.8 µs (a scenario field no tagger reads) and the memory-string build at about 1.1 µs.
   - **Fix:** the verdict is now cached per cell, keyed on `(dtype, layout, buffer_type, memory_layout)`. These are exactly what the taggers read, and the spec forbids a shape axis.
   - The cache stores the refusal, so a supported cell costs one dict lookup.
   - On a miss, `_check_cell` runs the full scenario → `INPUT_TAGGERS` → `SUPPORTED` → `EXCLUSIONS` path, so the taggers remain the single source of truth.
   - Every call still validates (device check, rank check, cell lookup). A cached refusal is re-raised as a fresh exception of the same type.
   - `validate()` returns `x.spec`, so the entry point does not fetch it twice. `validate()` is still the entry point's first call.
   - **Assumption:** `SUPPORTED` and `EXCLUSIONS` are not mutated at runtime. Nothing in eval/ does so.
   - New test `test_gen_empty_like_refusal_is_stable` checks that a float32 input is refused on both the miss and hit paths.
   - Result: DRAM went from 12.4 µs to 7.35 µs per call (op/stock 2.13 → 1.27). c4 went from 50.7 µs to 43.9 µs (op/stock 1.15 → 0.98).
2. Nothing else needed fixing. There are no kernels, so the helper, CB-sync, TensorAccessor, include-path and broadcast checks do not apply.

### Deferred
- About 1.8 µs per call of remaining validate/pybind overhead over the bare allocation (op/bound 1.32 on DRAM, 1.06 on c4). It is filed as Refinement 1 (perf, measured in host-ns).

## Registry Conformance
- `INPUT_TAGGERS` (4 taggers, `(inputs, axes)` signature), `SUPPORTED`, `EXCLUSIONS = []` and `validate()` (SUPPORTED first, then EXCLUSIONS, with `UnsupportedAxisValue` / `ExcludedCell` from `_op_contract`) are all present. The entry point calls `validate()` first.
- The op file does **not** declare `INVALID`.
- No XPASS-driven auto-fixes were needed: SUPPORTED == TARGET.
- **INVALID audit (feature_spec.py):** `INVALID = []`. That is correct: one dtype (bf16) and one layout (TILE) form a legal pair, and INPUTS are scenario dicts, so DRAM×width_sharded never arises. The canonical bf8b+ROW_MAJOR entry is not applicable because neither value is in TARGET. This is not a norm-like op. No issues.

## Blocking-model / design conformance
- The algorithm, topology and work distribution match the design: no program, zero blocks, zero cores.
- There are no block knobs, so there is nothing to collapse and no DRY risk. The "Phase 0 is multi-core" rule does not apply because no program exists.
- The data-movement budget (0 B on every tier) matches the implementation.

## L1 Ledger Audit
- **Currency:** the ledger declares no CBs, and the implementation declares none. ✓
- **Capacity vs live set / page format vs DEST / disjoint lifetimes:** not applicable (no CBs).
- **Bounds:** `shard_bytes(y) = shard_bytes(x)`, bounded by x's own placement. c4 is 1310720 B over its shard cores, within BB-05's 1347776 B per core.
- **Traffic budget:** 0 DRAM/NoC/L1 bytes. The cheapest split is "none", and that is what is implemented. Nothing is deferred.
- **Per-core footprint:** `shard_bytes(y)` on y's shard cores for c4, and 0 for DRAM cases. No term scales with a knob.

## Precision Baseline
The result's values are **unspecified** (torch.empty_like), so no output value is graded (`helpers.TOLERANCES = ("metadata", None)`). The measurable quantity is **write-through fidelity** of the new buffer: write `randn*4+1` into y, read it back, and check that x is bit-unchanged. Results come from `test_gen_empty_like_precision_baseline.py`.

| Shape | Memory | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | got/true ratio (median, p5, p95) |
|-------|--------|-----|-------------|--------------|------------------|-----------------------|
| (1,1,1,5120) | DRAM/INTERLEAVED | 1.0 | 0.0 | 0.0 | 0.0 | 1.0, 1.0, 1.0 |
| (1,8,1,1280) | DRAM/INTERLEAVED | 1.0 | 0.0 | 0.0 | 0.0 | 1.0, 1.0, 1.0 |
| (1,1,16,5120) | DRAM/INTERLEAVED | 1.0 | 0.0 | 0.0 | 0.0 | 1.0, 1.0, 1.0 |
| (1,1,32,20480) | L1/WIDTH_SHARDED | 1.0 | 0.0 | 0.0 | 0.0 | 1.0, 1.0, 1.0 |

**Assessment:** the buffer is exact. It is not aliased and x is untouched. There is no scale or structural signal.
**Recommended tolerances:** no value tolerance applies. The metadata gate holds.

### Host-visible cost (the contract's perf metric; device-ns is structurally 0)
Median of 500 calls, after the fix:

| Case | op (ns) | stock `ttnn.empty_like` | bound (`allocate_tensor_on_device` only) | op/stock | op/bound |
|---|---|---|---|---|---|
| c1 DRAM | 7360 | 5790 | 5580 | 1.27 | 1.32 |
| c2 DRAM | 7390 | 5750 | 5580 | 1.29 | 1.32 |
| c3 DRAM | 7330 | 5750 | 5550 | 1.27 | 1.32 |
| c4 L1 WS (perf-flagged) | 43940 | 44989 | 41609 | 0.98 | 1.06 |

Before the fix the op measured 12.4 µs on DRAM cases and 50.7 µs on c4. The contract goal is faster than stock in every case and within 1.35× of the bound. The bound is met everywhere. Beating stock is met on c4 but not yet on c1–c3; that is Refinement 1.

## Verifier CLI Summary
Run with `EVAL_CAPTURE_L1=0` (artifact: `verifier_artifacts/verifier_report.json`):
- supported_pass: 22
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 2 (`test_host_tensor_raises`, `test_rank3_raises`: validation tests, ValueError raised before tagging, as expected)

**Harness finding (escalation, not an op defect).** With the runner default `EVAL_CAPTURE_L1=1` (artifact: `verifier_artifacts/verifier_report_l1capture.json`), the result is `supported_pass 6 / supported_fail 16`.
- All 18 failing tests (16 cells plus the 2 validation tests) fail with the same error: `eval.l1_profiling.L1ProfilingError: L1 profiling returned peak_total=0; expected a positive allocation peak from the graded operation`.
- Every op assertion in those tests passed. The instrumentation raises afterwards because the DRAM-interleaved cases allocate **no L1 at all**. That is correct by contract: x is in DRAM, y is in DRAM, and there are no programs or CBs.
- The c4 cells pass because y's L1 shard gives a positive peak.
- The op cannot fix this honestly. Allocating L1 to satisfy the instrument would violate the spec.
- **Fix needed in the eval harness:** `eval/l1_profiling.py` should accept `peak_total == 0` (record 0) at least for zero-program creation ops. I did not edit eval/, which is harness-owned.

## Recommendations
- **Harness:** fix the `peak_total=0` rejection above. Until then, judge gen_empty_like golden runs with `EVAL_CAPTURE_L1=0`, or read failures whose only error is `L1ProfilingError peak_total=0` as passing.
- **TARGET − SUPPORTED = ∅ on every axis.** There are no generality refinements, so the queue is perf-only.
- Remaining headroom is roughly 1.8 µs per call of Python and pybind attribute access in `validate()`. That is Refinement 1. Once op/stock < 1 on all four cases and op/bound is close to 1, nothing remains: the bound is the mandated `allocate_tensor_on_device` call itself.
- No L1 or memory-pressure concerns. y's footprint equals x's.
