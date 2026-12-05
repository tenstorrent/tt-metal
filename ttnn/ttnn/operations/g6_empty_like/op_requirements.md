# Operation Requirements: g6_empty_like

## Definition
- **Formula**: `shape(y)=shape(x)`, `dtype(y)=dtype(x)`, `layout(y)=layout(x)`, `memory_config(y)=memory_config(x)` (shard spec included), `device(y)=device(x)`, `buffer(y)` new; `y[i]` unspecified ∀ i
- **PyTorch Reference**: `torch.empty_like(input_tensor)`
- **Import Path**: `from ttnn.operations.g6_empty_like import g6_empty_like`
- **Function Signature**: `g6_empty_like(input_tensor: ttnn.Tensor) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Golden runs**: the runner's default L1 capture (`EVAL_CAPTURE_L1=1`) fails every DRAM cell with `L1ProfilingError peak_total=0`. This is a harness defect: the op allocates no L1 there, which is correct by contract (see verification_report.md). Judge refinements with `EVAL_CAPTURE_L1=0`, or treat failures whose only error is that one as passing.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED in_buffer**: ["dram", "l1"]
- **SUPPORTED in_scheme**: ["interleaved", "width_sharded"]
- **SUPPORTED == TARGET on every axis**. No generality candidates remain (TARGET − SUPPORTED = ∅; INVALID = ∅; EXCLUSIONS = ∅).
- **Cores**: none. Zero device programs by contract (host allocation from `x.spec`). The multi-core rule does not apply.
- **Compute config**: none (the op does no arithmetic).
- **Golden baseline**: 22 / 22 axis-tagged cells pass (24/24 tests with `EVAL_CAPTURE_L1=0`). supported_fail / xpass_drift / xfail_wrong_mode = 0.
- **Host cost after verifier fix** (median ns, op / stock `ttnn.empty_like` / bare `allocate_tensor_on_device`):
  - c1–c3 DRAM: ≈7350 / 5750 / 5570, so op/stock 1.27 and op/bound 1.32.
  - c4 L1 WS: 43940 / 44989 / 41609, so op/stock 0.98 and op/bound 1.06.

### [x] Refinement 1 — Trim the remaining per-call host overhead on the perf-flagged c4 profile

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags **c4** as the mandatory perf target:
- Shape (1,1,32,20480), bfloat16 TILE, L1 WIDTH_SHARDED (geometry from `auto_shard_config`), `gate: metadata`, no fidelity.
- Perf goal: faster than the incumbent (stock `ttnn.empty_like`) in every production case, and within 1.35× of the bound.
- Device-ns is structurally 0 (no program), so the metric is **host-visible ns per call**. The bound is a bare `ttnn.allocate_tensor_on_device(x.spec, x.device())`.

What remains above the bound is about 1.8–2.3 µs per call, all in `validate()`. Roughly ten pybind attribute reads cost about 0.16–0.3 µs each:
- `is_tensor_storage_on_device`
- `x.spec`
- `spec.shape.rank`
- `spec.memory_config`
- `.dtype` / `.layout`
- `.buffer_type` / `.memory_layout`
- `x.device()`

Shrink that fixed cost toward the bound, for example:
- Fewer or cheaper binding crossings: `storage_type()` instead of `is_tensor_storage_on_device`, and a single combined key read.
- A cheaper key.

Constraints:
- Every call must still validate: the device check, the rank-4 check, and the cell check against SUPPORTED/EXCLUSIONS via the existing per-cell verdict cache. Nothing may be skipped or cached across tensors in a way that could pass an unsupported cell.
- The result must still be allocated with `ttnn.allocate_tensor_on_device` from x's spec on x's device.
- No program, and no other tensor-creating ttnn call.
- No SUPPORTED change.

`ttnn/ttnn/operations/examples/master.md` does not apply: its kernel and data-movement levers have nothing to act on here.

**Verifier notes**: this is the only queue entry. No generality candidates exist, so per the cadence the remaining phases are perf. The same `validate()` cost sits on c1–c3, the only cases still slower than stock (op/stock ≈1.27); they are the guard set and should also end below 1.0 if the fixed overhead drops by about 1.6 µs. If op/bound reaches about 1.0 on every case, the roofline is reached and no further perf refinement should be filed.

**Done when**:
- Measured host-ns per call improves on c4: median of ≥500 calls, measured as in `test_g6_empty_like_precision_baseline.py`.
- c4 stays < 1.0× stock and ≤ 1.35× the bound.
- No regression on the guard set: c1, c2 and c3 (DRAM interleaved), which also cover the second kernel-free path.
- The golden suite is green: 22/22 supported_pass with `EVAL_CAPTURE_L1=0`.
- The acceptance, baseline and refusal-stability tests pass.

**Outcome**: host-ns per call (median of 500, `test_g6_empty_like_precision_baseline.py`, same session before/after): c4 43500 → ~42-44k (alloc-dominated, ±1.5 µs run drift that moves the bound too), op/stock 0.98 → 0.95–0.98 and op/bound 1.05 → 1.01; guard set c1/c2/c3 7540/7530/7539 → 6030/6009/6060 (op/stock 1.27 → 1.04, op/bound 1.32 → 1.07). Root cause was not the attribute reads but Python-level `enum.Enum.__hash__` (~0.19 µs × 4 per dict key) and `is_tensor_storage_on_device`; fixed with an `id()`-keyed verdict cache, a last-supported-`TensorSpec` equality fast path (C++ `__eq__`, ~60 ns), and the device check folded into the `device()` read the allocation needs. Remaining ~0.35 µs over bound on DRAM is the extra Python call level (entry → validate), the tuple return and one spec compare; stock itself sits ~0.15–0.2 µs over bound, so beating stock on DRAM would need inlining validate() into the entry point, which the registry model's `validate()` gate forbids. c4 (and c1–c3) are at op/bound ≈ 1.0–1.07: roofline reached, no further perf refinement warranted.
