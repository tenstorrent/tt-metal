# Operation Requirements: g6_empty

## Definition
- **Formula**: `shape(out)=shape, dtype(out)=dtype, layout(out)=layout, placement(out)=memory_config` on every device of `device`; `out` is new storage on every call; `out[i]` is unspecified for every logical index `i`.
- **PyTorch Reference**: `torch.empty(tuple(shape), dtype=torch.bfloat16)` (shape and dtype only; no value is compared)
- **Import Path**: `from ttnn.operations.g6_empty import g6_empty`
- **Function Signature**: `g6_empty(shape, *, dtype: ttnn.DataType, layout: ttnn.Layout, device: ttnn.MeshDevice, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED out_scheme**: [interleaved, width_sharded] (`width_sharded` added at verification as a drift fix: the same allocation call, verified on device for c3)
- **Cores**: none, by design. The op launches zero device programs (spec rule 1); the allocation replicates over every device of the mesh.
- **Compute config**: none (no arithmetic)
- **Golden baseline**: 19 / 19 axis-tagged cells `supported_pass`, 22/22 tests pass (with `EVAL_CAPTURE_L1=0`; see verification_report.md for the harness L1-capture issue)

TARGET − SUPPORTED is empty on every axis, so there are no generality refinements. The queue
holds only perf work. Cost here means host-visible cost per call: device-ns is 0 by
construction, because no program runs.

### [ ] Refinement 1 — Cut host cost per call on the perf-flagged cases (c1, c3)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags c1 `(1,1,1,5120)` (DRAM interleaved, 160 tiles, called 64× per model setup) as the mandatory perf target. It also flags c3 `(1,1,32,20480)` (L1 width-sharded on (0,0)-(9,3), shard [32,512], 640 tiles). Both need the same lever. The perf goal for both is to be faster than the incumbent (stock `ttnn.empty`) and within 1.35× of the hardware bound. For this op the bound is the bare `ttnn.allocate_tensor_on_device(...)` call. No value is graded, and the gate is metadata only. Measured baseline (`test_g6_empty_precision_baseline.py`, µs/call including deallocate):

| Case | g6_empty | bare alloc (bound) | ttnn.empty (stock) | op/bound |
|------|---------:|-------------------:|-------------------:|---------:|
| c1 | 12.51 | 8.90 | 9.25 | 1.41× |
| c3 | 28.24 | 23.31 | 23.78 | 1.21× |
| c2 | 12.25 | 9.03 | 9.22 | 1.36× |
| c8 | 12.20 | 8.92 | 9.22 | 1.37× |

The whole gap (about 3.3 µs on DRAM, about 5 µs on c3) is host Python before the allocation:
- `_check_request`
- building the scenario dict
- the tagger loop
- the SUPPORTED/EXCLUSIONS loops
- repeated nanobind enum and attribute lookups: `ttnn.BufferType.*`, `ttnn.TensorMemoryLayout.*`, `memory_config.shard_spec`, `spec.grid.num_cores()`
- `ttnn.Shape(list(shape))`

The design's Perf lamps name exactly this region. They also suggest timing the `TensorSpec` overload of
`allocate_tensor_on_device` against the shape+dtype overload. Possible levers include:
- caching enum constants at module scope
- a fast path that skips the generic tagger loop when the memory config is DRAM interleaved
- reading each attribute only once

Any lever must keep the validation order and semantics (a ValueError before the support refusal, and
the same refusal classes), the registry declarations, and new storage on every call.

**Verifier notes**: this is the only queue entry, because generality is exhausted. The cadence is all perf. The zero-program, no-write, no-cache and no-delegation MUST rules stay binding: a result cache or a rotated buffer pool would be fast and forbidden (rule 3), and `ttnn.empty` delegation is forbidden (rule 2). `validate()` must stay the first statement and must still raise the registry refusals. Optimize it; do not bypass it.

**Done when**:
- On a quiet run of the baseline test, g6_empty's host µs/call is below stock `ttnn.empty` on every baseline shape (c2, c1, c8, c3), and at most 1.35× the bare-allocation bound on c1 and c3.
- Zero programs remain: `num_program_cache_entries()` is unchanged.
- The acceptance suite and the golden suite stay green (22/22, verify_supported loud categories all 0).
- No regression in metadata or validation behaviour on the guard set: c1 for DRAM interleaved and c3 for L1 width-sharded, plus every malformed-request case.
