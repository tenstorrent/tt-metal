# Operation Design: gen_empty_like

## Overview

| Field | Value |
|-------|-------|
| Classification | creation (host-side allocation; **zero device programs**) |
| Goal | Return a newly allocated device tensor with `input_tensor`'s shape, dtype, layout and memory configuration (shard spec included), values unspecified, at the cost of one host-side allocation and nothing else. |
| Math | `shape(y)=shape(x)`, `dtype(y)=dtype(x)`, `layout(y)=layout(x)`, `memory_config(y)=memory_config(x)`, `device(y)=device(x)`; `buffer(y)` new; `y[i]` unspecified ∀ i |
| References | `docs/explorations/gen_empty_like/DOSSIER.md`, `risks.md`, `oracle/pytorch_gen_empty_like.py` (`torch.empty_like`); `eval/golden_tests/gen_empty_like/{feature_spec,helpers}.py`; `eval/op_template.py` (registry model); `ttnn/cpp/ttnn-nanobind/operations/core.cpp:274-281` (`allocate_tensor_on_device(tensor_spec, mesh_device)`); `ttnn/cpp/ttnn-nanobind/pytensor.cpp:857` (`Tensor.spec`) |

### The one mechanism

```python
def gen_empty_like(input_tensor):
    validate(input_tensor)                      # first line
    return ttnn.allocate_tensor_on_device(input_tensor.spec, input_tensor.device())
```

That is the whole op. No program descriptor, no kernel, no `ttnn.generic_op`, no fill / copy /
conversion, no read of `input_tensor`'s data (host or device). `input_tensor.spec` carries shape,
dtype, layout (page config) and the full `MemoryConfig` including the shard spec, so the result's
placement is x's by construction — no memory config or shard spec is rebuilt (risk R1).

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | `ttnn.Tensor` | yes | rank 4, on device; values never read | — | n/a (no kernel) |

No `dtype` / `layout` / `device` / `memory_config` / `compute_kernel_config` parameters (spec: not
parameters; no compute configuration exists).

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | rank 4 `(d0, d1, d2, d3)`; contract cases (1,1,1,5120), (1,8,1,1280), (1,1,16,5120), (1,1,32,20480) |
| Dtype | bfloat16 |
| Layout | TILE |
| Memory | DRAM interleaved or L1 width-sharded (any shard spec x carries) |
| Storage | device tensor (`ttnn.is_tensor_storage_on_device`) — else `ValueError` |

### Output

| Property | Value |
|----------|-------|
| Shape | `input_tensor.shape` |
| Dtype | `input_tensor.dtype` |
| Layout | `input_tensor.layout` |
| Memory | `input_tensor.memory_config()` verbatim (buffer type, memory layout, shard spec) — taken from `input_tensor.spec` |
| Device | `input_tensor.device()` (over a mesh: every chip gets its own buffer with x's per-device spec) |
| Storage | newly allocated buffer; never x, a view of x, or a cached/pooled earlier result |

## Registry model (op file contract)

| Item | Value |
|------|-------|
| `INPUT_TAGGERS` | `tag_dtype → inputs[0]["dtype"]`, `tag_layout → inputs[0]["layout"]`, `tag_in_buffer → "dram"/"l1"` (buffer part of `inputs[0]["memory"]`, lower-cased), `tag_in_scheme → "interleaved"/"width_sharded"` (scheme part, lower-cased). Exactly these four; no size/rank/alignment tagger. |
| `SUPPORTED` | equal to `TARGET` on every axis: `dtype:[bfloat16]`, `layout:[TILE_LAYOUT]`, `in_buffer:["dram","l1"]`, `in_scheme:["interleaved","width_sharded"]` |
| `EXCLUSIONS` | `[]` |
| `validate(input_tensor)` | (1) not a device tensor → `ValueError`; (2) rank ≠ 4 → `ValueError`; (3) build scenario `{"input_shape", "dtype", "layout", "memory": "<BUF>/<SCHEME>"}` from x (same string form as `axes.memory_string`: `"DRAM/INTERLEAVED"`, `"L1/WIDTH_SHARDED"`), apply `INPUT_TAGGERS`, then `UnsupportedAxisValue` per SUPPORTED axis, then `ExcludedCell` (none). The rank/device checks run before tagging so a host tensor never reaches `memory_config()`. |
| Entry point | `validate(input_tensor)` is its first line |
| INVALID | none (feature_spec.py: `INVALID = []`); the op never checks INVALID |

Structural impossibilities: none to add.

## Blocking Model

This op moves no data and runs no kernel. The blocking model is still stated so that the
"no scheme" decision is explicit and auditable rather than an omission.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| d0 (batch) | independent — y[i] depends on no other position (it depends on nothing at all) | none — no block is ever formed | n/a: zero blocks | n/a | none — no core executes anything; allocator places x's spec | none needed |
| d1 (channel) | independent — same reason | none | n/a: zero blocks | n/a | none | none needed |
| d2 (H, tile rows) | independent — same reason | none | n/a: zero blocks | n/a | none | none needed |
| d3 (W, tile cols; the c4 shard axis) | independent — same reason; the width shard is pinned by x's shard spec | none | n/a: zero blocks | n/a (shard geometry is x's, copied, never chosen) | the allocator places y's shards on x's shard cores (from x's spec) — a placement, not a work assignment | none needed |

Why no axis carries an extent knob: an extent sizes work a core performs. The contract makes every
value of y unspecified, so the minimal (and correct) work is zero; any block — and therefore any
extent, any core, any CB — is pure cost the contract measures (rule 1). The "Phase 0 is multi-core"
rule is vacuous: there is no Phase-0 program to be single- or multi-core.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| — (no CBs) | — | — | Nothing to overlap: no data movement, no compute |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 budget (BB-05: 1347776 B/core) | y's own shard per core (c4) | none needed: y's per-core shard equals x's, which already fits; c4 total 1310720 B over its shard cores | If x fits, y's identical shard per core fits only if the allocator has room; an OOM raises from `allocate_tensor_on_device` on the host (no launch to fail) |

(No helper, transport, index-width or DEST cap applies: no kernel exists.)

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| R-alloc: host allocation from `input_tensor.spec` | **built** | every call (all four cases: DRAM interleaved and L1 width-sharded) | none | Minimum = 0 bytes across every tier (no value is owed). Actual = 0: x not read, y not written, 0 programs. Domain: the whole contract; no other regime applies because every other regime does strictly more work for an unspecified result. | Nothing — no fixed per-block cost exists to amortize. The only fixed cost is one allocator call per invocation, frequency = once per call, irreducible (the spec requires a new buffer every call). |
| R-fill: allocate + one fill/no-op program | **rejected** — superseded by R-alloc | — | whole tensor | writes all of y (327680–1310720 B) + one program fixed cost | — ; violates rule 1 (no program) |
| R-wrap: call an existing creation/copy op (`ttnn.empty_like`, `ttnn.empty`, `clone`, `to_memory_config`) | **rejected** — superseded by R-alloc | — | — | ≥ same as R-alloc, possibly a program; violates rule 4 and the one-dispatch rule | — |
| R-pool: reuse a cached/pooled buffer across calls | **rejected** — violates rule 3 (new storage each call); aliases an earlier live result | — | — | 0, but wrong semantics | — |
| R-default-placement: allocate DRAM interleaved / rebuilt shard spec, then convert | **rejected** — superseded by R-alloc (x's spec carries the placement) | — | — | extra program + full copy | — |

There is no `deferred` row: no capability of TARGET is unbuilt, and SUPPORTED == TARGET.

### Traffic ranking

| Candidate | DRAM bytes | NoC bytes | Programs | Rank |
|-----------|-----------|-----------|----------|------|
| No split — host allocation only (R-alloc) | 0 | 0 | 0 | **1 (chosen)** |
| Any split of any axis (independent or "dependent + combine") with a fill/copy | ≥ |y| written | ≥ 0 | 1 | rejected |

Every split costs more than zero bytes; zero is achievable, so it is chosen. Operand-reuse check:
x is never read, so no operand is reuse-shared. Stall-shadow check: no stage waits (there are no
stages).

### Block schedule

```
validate(input_tensor)                                  # host
y = allocate_tensor_on_device(input_tensor.spec, input_tensor.device())   # host, allocator only
return y
```

| Operation | Block shape | Resident across it | Inits / mcast / barriers |
|-----------|-------------|--------------------|--------------------------|
| `validate` | — | — | none |
| `allocate_like` | the whole tensor spec (one allocation) | — | none; no device dispatch, no barrier, no program-cache entry |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Host-side per-call overhead | The whole cost is Python + the allocator; `validate()` (taggers, scenario string build, `memory_config()` query) may rival the allocation itself for the small DRAM cases | Measure `validate` vs. allocation separately; if validate dominates, cache the per-(dtype, layout, buffer_type, memory_layout) verdict in a dict keyed on cheap enums (still validating every call, never skipping it). Compare against stock `ttnn.empty_like` as the incumbent. |

Overlap and grid-synchronization lamps do not apply (no blocks, no grid).

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| x | bfloat16 TILE, x's placement | not touched | never read on host or device |
| y | bfloat16 TILE, x's `TensorSpec` | `ttnn.allocate_tensor_on_device(spec, device)` → `create_device_tensor` | allocator reserves DRAM banks (interleaved) or the same L1 shard cores/shape (width-sharded) as x |

Placement axis as TARGET (`in_buffer` × `in_scheme`): all values are realized by the same call —
copying x's spec is placement-agnostic, so neither sharding value is a knob-turn or a
scheme-change; each is zero additional work. A physical shard is never consumed (nothing reads).

Trace: the model allocates this op's outputs before trace capture; the op issues no device
command, so a replay contains nothing of it.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | none (no device work) |
| Grid | none; y's shard grid (c4) is x's shard grid, copied via the spec |
| Per-core work | 0 |
| Remainder | n/a — tile padding of y (e.g. d2=1, 16 → padded to 32) comes from x's spec; no `ceil` computed by the op |

Single regime → no selection predicate, no regime-pinned tests needed.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| — | — | — | — | No CBs: no program exists | — | — | — | — |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|-----------------|-------------|---------|----------|-----------|----------------|
| 1 | `validate` | — | no (host Python) | — | — | — |
| 2 | `allocate_like` | whole spec | no (host binding) | — | — | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `allocate_like` | host API | `ttnn.allocate_tensor_on_device(tensor_spec, mesh_device)` | `ttnn/cpp/ttnn-nanobind/operations/core.cpp:274-281` | `tensor_spec=input_tensor.spec`, `mesh_device=input_tensor.device()` | — | — | none |
| spec source | host API | `Tensor.spec` property | `ttnn/cpp/ttnn-nanobind/pytensor.cpp:857` | — | — | — | none |
| refusals | host | `UnsupportedAxisValue`, `ExcludedCell` | `ttnn/ttnn/operations/_op_contract.py:27,31` | — | — | — | none |

Helpers considered and rejected: every kernel_lib helper (tilize, untilize, reduce, eltwise,
matmul, mcast) — rejected because the op has no compute or data-movement phase; a helper would
require a program, which rule 1 forbids. Do **not** use the second `allocate_tensor_on_device`
overload `(shape, dtype, layout, device, mem_config)` (`core.cpp:289-302`): it rebuilds the
TensorSpec from parts (risk of losing spec details); pass x's spec object directly.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| R1 placement not x's (c4) | `generic_op_template/template_op.py` defaults outputs to `DRAM_MEMORY_CONFIG` | Allocate from `input_tensor.spec`; never construct a MemoryConfig or shard spec |
| R2 aliasing | Values unchecked → returning x or a cached tensor passes metadata checks | One fresh `allocate_tensor_on_device` per call; no module-level cache of tensors |
| R3 program launched for nothing | Pipeline habit: build a program descriptor | Op file contains no `ProgramDescriptor`, no `generic_op`, no kernel dir; test asserts zero program-cache entries added |
| R4 wrapping an existing op | `ttnn.empty_like` would give identical metadata | Rule 4: only `ttnn.allocate_tensor_on_device` may create the tensor |
| validate() on a host tensor | `memory_config()` / `device()` on a host tensor errors with an unhelpful message | Check `ttnn.is_tensor_storage_on_device` first → `ValueError` |
| Mesh device | `input_tensor.device()` returns the MeshDevice; binding takes `MeshDevice*` | Pass it straight through |
