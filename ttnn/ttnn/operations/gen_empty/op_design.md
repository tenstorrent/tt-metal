# Operation Design: gen_empty

## Overview

| Field | Value |
|-------|-------|
| Classification | creation (host-side allocation only; **no device program, no kernels, no CBs**) |
| Goal | Return a newly allocated device tensor of the given per-device `shape`, `dtype`, `layout` and `memory_config`, replicated on every device of `device`, with unspecified content. A call launches **zero** device programs, moves no bytes, and does not wait for the device. |
| Math | `shape(out)=shape; dtype(out)=dtype; layout(out)=layout; placement(out)=memory_config` on every device; `out` = new storage; `out[i]` unspecified for every `i` |
| References | Spec: `docs/explorations/gen_empty/spec/gen_empty.txt` (the prompt is authoritative); `docs/explorations/gen_empty/DOSSIER.md`, `risks.md`; golden suite `eval/golden_tests/gen_empty/{feature_spec.py,helpers.py}`; allocation API `ttnn/cpp/ttnn-nanobind/operations/core.cpp:289-307` → `ttnn/core/tensor/tensor_ops.cpp:101-127`; registry model `eval/op_template.py` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `shape` | list/tuple of 4 `int` (positional) | yes | exactly 4 Python ints (not bool), each ≥ 1 | — | host only |
| `dtype` | `ttnn.DataType` (kw-only) | yes | SUPPORTED: `ttnn.bfloat16` | none | host only |
| `layout` | `ttnn.Layout` (kw-only) | yes | SUPPORTED: `ttnn.TILE_LAYOUT` | none | host only |
| `device` | `ttnn.MeshDevice` (kw-only) | yes | an open mesh device (4 chips in production, a mesh of 1 in tests) | none | host only |
| `memory_config` | `ttnn.MemoryConfig` (kw-only) | yes | DRAM INTERLEAVED, or L1 WIDTH_SHARDED whose shard spec covers the tile-padded shape exactly | none | host only |

There is no CT/RT argument of any kernel: there is no kernel.

## Tensors

### Input

None. The op takes no tensor, reads no tensor data.

### Output

| Property | Value |
|----------|-------|
| Shape | logical `shape` = `(d_0, d_1, d_2, d_3)` per device; padded shape `(d_0, d_1, ceil(d_2/32)*32, ceil(d_3/32)*32)` (padding is not part of the result) |
| Dtype | `dtype` (bfloat16) |
| Layout | `layout` (TILE) |
| Memory | `memory_config` **exactly as passed** (buffer type, memory layout, and for width-sharded: shard grid, shard shape, orientation unchanged) |
| Devices | every device of `device`, replicated (`replicated_over_mesh(mesh_device->shape())`, `tensor_ops.cpp:119`) |
| Storage | new on every call; never cached, never a view, never reused |
| Content | unspecified; **never written** |

## Blocking Model

This op is the degenerate case of the blocking model: it has **zero work units**. No byte crosses
any memory tier, no core runs a kernel, so there is nothing to block, split or buffer. The model is
still stated explicitly so that no later refinement "adds" a program by mistake (risk R1).

The only cost of a call is host-side: argument validation, building one `TensorSpec`, and one
mesh-buffer allocation. That allocation is the whole op.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `d_0` (batch) | independent: no element value is defined, so no result spans any axis | none (no blocks exist) | whole extent, not blocked | n/a: no work to block | not assigned: no core runs | none: no work at any size |
| `d_1` (outer) | independent: same reason | none | whole extent | n/a | not assigned | none |
| `d_2` (tile rows, padded to `ceil(d_2/32)`) | independent: same reason | none | whole extent | n/a | not assigned; in width-sharded placement every shard holds the whole padded height (`memory_config` decides, the op does not) | none |
| `d_3` (tile cols) | independent: same reason | none | whole extent | n/a | not assigned; in width-sharded placement the caller's shard spec cuts `d_3` into `num_cores` shards of `shard_w`, and the op copies that cut unchanged | none |
| mesh device | independent: replicated, each device's buffer is separate | none | all devices | `replicated_over_mesh` inside `create_device_tensor` | every device gets one buffer (rule 5) | none |

Every cell answers "not split / not assigned" on purpose: with no work, any split is pure cost. The
only "knob" the op honors is `memory_config`, and the **caller** owns it. The op passes it through
unchanged and never picks a placement.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| (none) | — | — | No CB exists, because no kernel exists. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Width-sharded shard geometry | shard height must equal `d_0*d_1*ceil(d_2/32)*32`; `shard_w * num_cores(grid)` must equal `d_3` | host `ValueError` before the support check (spec, Validation) | the allocator would build a tensor whose shards do not cover the shape: wrong placement for the consumer |
| L1 budget (BB-05) | per-core L1 the output occupies (width-sharded only): `shard_h*shard_w*2` B | none needed: c3 is 32×512 bf16 = 32768 B ≤ 1347776 B | n/a for production shapes; the allocator raises on an allocation failure |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R-alloc-interleaved**: allocate the DRAM-interleaved buffer on every device, return it | **built** (Phase 0) | `memory_config.buffer_type == DRAM and memory_layout == INTERLEAVED` → `out_scheme == "interleaved"` | none: no block | Minimum is 0 B on every tier (the content is unspecified, so nothing must move). Actual: 0 B DRAM, 0 B NoC, 0 B L1, 0 programs. It meets the minimum. | Nothing: no fixed per-block cost exists. The only fixed costs are once per call (validation, one `TensorSpec`, one mesh allocation), and no blocking changes them. |
| **R-alloc-width-sharded**: same allocation with the caller's L1 width-sharded `memory_config` | **deferred** (refinement 1). Positive reason: Phase 0 holds one placement (D8). The case needs no algorithm: it is the same `allocate_tensor_on_device` call with a different `MemoryConfig`. Reachable by adding `"width_sharded"` to `SUPPORTED["out_scheme"]`. Validation of the shard spec is already Phase 0 work, so nothing else changes. | `memory_config.buffer_type == L1 and memory_layout == WIDTH_SHARDED` and the shard spec covers the padded shape → `out_scheme == "width_sharded"` | none | 0 B on every tier; it meets the minimum | as above |
| Program that writes the output (zero-fill / any fill) | **rejected**: superseded by R-alloc. It writes 40 to 2560 pages per call that nobody may read, adds one program per call over a baseline of zero, and is forbidden by spec rules 1 and 6. | — | — | ≥ 1× output bytes written to DRAM/L1 per call, against a minimum of 0 | — |
| Host tensor built and copied to the device | **rejected**: superseded by R-alloc. It is a host→device transfer per call (forbidden, rule 1, X6). | — | — | 1× output bytes over PCIe per call, against 0 | — |
| Delegation to an existing creation op (`ttnn.empty` / `zeros` / `full` / …) | **rejected**: forbidden by rule 2 (X1). `ttnn.allocate_tensor_on_device` is the allowed tensor-allocation API. | — | — | — | — |
| Cached / pooled / rotated result tensor | **rejected**: forbidden by rule 3 (X2). Every call allocates. | — | — | — | — |

Regime selection is `tag_out_scheme(memory_config)`. Both rows take the same code path (one
allocation call). Only the SUPPORTED gate differs, so there is no runtime dispatch to pin.

### Traffic ranking

| Candidate | DRAM bytes | NoC bytes | Programs | Rank |
|-----------|-----------|-----------|----------|------|
| Allocate only (chosen) | 0 | 0 | 0 | 1: it meets the minimum |
| Allocate + device fill program, any split (height, width, block, or one core) | output size, written once | output size | 1 | rejected: every split is strictly worse than not running |
| Host build + copy | 0 DRAM reads; output size written over PCIe | — | 0 programs, but a transfer and a wait | rejected |

There is no dependent axis, so there is no combine candidate. There is no operand, so the
operand-reuse check is vacuous. There is no waiting stage, so the stall-shadow check is vacuous.

### Block schedule

```text
validate_request(shape, dtype, layout, device, memory_config)   # host; raises ValueError/RuntimeError, then support refusal
spec   = derive_tensor_spec(shape, dtype, layout, memory_config) # host; ttnn.Shape + TensorLayout(dtype, PageConfig(layout), memory_config)
out    = allocate_on_every_device(spec, device)                  # host; ttnn.allocate_tensor_on_device → create_device_tensor (replicated)
return out
```

| Operation | Block shape | Resident across it | Frequency of inits / mcast / barriers |
|-----------|-------------|--------------------|---------------------------------------|
| `validate_request` | whole request | — | once per call; no device query beyond `isinstance(device, ttnn.MeshDevice)` |
| `derive_tensor_spec` | whole tensor | — | once per call; no program-cache lookup, no hashing of a program |
| `allocate_on_every_device` | whole tensor, one buffer per device | — | once per call; **no** enqueue, **no** `synchronize_device`, **no** barrier, **no** write |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Host cost of the Python validation path | All per-call cost is host-side (c1 is called 64 times at setup). A heavy validator, for example one that builds shard-spec objects twice or calls `ttnn.Shape` repeatedly, is the only thing that can be slow. | Compare the time of a bare `ttnn.allocate_tensor_on_device(...)` against `gen_empty(...)` on c1. Keep the validator to plain-int arithmetic and attribute reads. |
| Shape+dtype overload vs. `TensorSpec` overload of `allocate_tensor_on_device` | Both overloads (`core.cpp:274-279` and `:289-307`) end in `create_device_tensor`. One may build fewer temporaries from Python. | Time both on c1. Pick the faster one; the result is identical. |

The grid-synchronization and overlap lamps do not apply: no grid and no pipeline exist.

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| Host: validation + spec | Python ints / `ttnn.MemoryConfig` | pure Python | no device access |
| Host: allocation | `TensorSpec(shape, TensorLayout(bf16, TILE, memory_config))` | `ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, memory_config)` | allocator bookkeeping only; replicated over the mesh |
| Device | — | **nothing** | no page is read or written, no kernel launches, no NoC traffic |

Placement as a TARGET axis (`out_scheme`):

| `out_scheme` value | Cost class | Why |
|--------------------|-----------|-----|
| `"interleaved"` | built (Phase 0) | DRAM interleaved allocation |
| `"width_sharded"` | **knob-turn** (SUPPORTED-list change only) | The shard spec is the caller's and is passed through to the same allocation. No work is cut along `d_3`, because no work exists. No zero-copy CB is needed, because no kernel consumes the shard. |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | none (zero device work) |
| Grid | none: no core is used. Not "single core": no core at all. |
| Per-core work | 0 |
| Remainder | n/a. The tile geometry used only for validation is alignment-aware and per-image: padded height = `d_0*d_1*ceil(d_2/32)*32`, tile count = `d_0*d_1*ceil(d_2/32)*ceil(d_3/32)` |

The rule "Phase 0 is multi-core" is satisfied vacuously and intentionally. Adding cores would mean
adding a program, which spec rules 1 and 6 forbid.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| (none) | — | — | — | No kernel exists, so no CB exists. See `l1_ledger.md`. | — | — | — | — |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|-----------------|-------------|---------|----------|-----------|----------------|
| 1 | `validate_request` | request | host Python | — | — | — |
| 2 | `derive_tensor_spec` | whole tensor | host Python | — | — | — |
| 3 | `allocate_on_every_device` | whole tensor × mesh | ttnn allocation API | — | — | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `allocate_on_every_device` | host API | `ttnn.allocate_tensor_on_device(shape, dtype, layout, mesh_device, memory_config)` | `ttnn/cpp/ttnn-nanobind/operations/core.cpp:289-307` → `ttnn::create_device_tensor` `ttnn/core/tensor/tensor_ops.cpp:101-127` (replicates via `replicated_over_mesh`, `:119`) | `ttnn.Shape(list(shape))`, `dtype`, `layout`, `device`, `memory_config` (pass the object unchanged; never `None`, which would default to DRAM interleaved at `:298`) | — | — | none |
| `validate_request` | host Python | `isinstance` / int checks; `memory_config.buffer_type`, `.memory_layout`, `.shard_spec.grid.num_cores()`, `.shard_spec.shape` | `eval/golden_tests/gen_empty/helpers.py` (`_memory_config_mismatch` shows the attributes the suite compares) | — | — | — | none |

No compute-kernel helper is considered: there is no compute phase, so the kernel-helper library
does not apply.

### Entry-point contract for the implementer (decisions, not code)

| # | Decision |
|---|----------|
| 1 | Signature: `gen_empty(shape, *, dtype, layout, device, memory_config)`. No defaults on the keywords. |
| 2 | First line: `validate(shape, dtype=..., layout=..., device=..., memory_config=...)`. Inside `validate`, the malformed-request checks run **before** the SUPPORTED/EXCLUSIONS loop and raise `ValueError` (never a `SupportRefusal`). Order: (a) `shape` is a list/tuple of exactly 4 `int` (excluding `bool`), each ≥ 1; (b) `device` is a `ttnn.MeshDevice`; (c) `memory_config` is a `ttnn.MemoryConfig` and is either (DRAM, INTERLEAVED) or (L1, WIDTH_SHARDED) with a non-None shard spec; (d) for width-sharded: `shard_h == d_0*d_1*ceil(d_2/32)*32` and `shard_w * grid.num_cores() == d_3`. |
| 3 | Taggers on the scenario `({"shape","dtype","layout","memory_config"},)`: `tag_dtype` → `inputs[0]["dtype"]`, `tag_layout` → `inputs[0]["layout"]`, `tag_out_scheme` → `"width_sharded"` if `memory_config.memory_layout == WIDTH_SHARDED` else `"interleaved"`. No other tagger. |
| 4 | Phase 0 `SUPPORTED = {"dtype": [ttnn.bfloat16], "layout": [ttnn.TILE_LAYOUT], "out_scheme": ["interleaved"]}`; `EXCLUSIONS = []`. No size, shape or rank axis. |
| 5 | Body after validate: one `ttnn.allocate_tensor_on_device(...)` call, then return. No `ttnn.empty` or any other creation/fill/copy op, no `ttnn.synchronize_device`, no `from_torch`, no `copy_host_to_device_tensor`, no program descriptor, no `ttnn.generic_op`, no module-level tensor cache. |
| 6 | No program cache entry is ever created. The acceptance test asserts `device.num_program_cache_entries()` is unchanged across calls. |

## Structural impossibilities

None beyond `feature_spec.INVALID = []`.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| R1: a program is launched "to satisfy the pipeline" | Planner and implementer are built to emit kernels | No kernel, CB or descriptor exists in this design. The acceptance test asserts zero new program-cache entries. |
| R2: delegation to `ttnn.empty` | It gives the same metadata | API Mapping pins `ttnn.allocate_tensor_on_device`, the allowed allocation API |
| R3: reused or aliased result | It is tempting as a host-cost optimization | Allocate on every call. The test keeps 3 results alive and checks that their per-device buffer addresses are pairwise distinct. |
| R4: `memory_config=None` or a rebuilt config | The binding defaults to DRAM interleaved when `memory_config` is None (`core.cpp:298`) | Pass the caller's object unchanged. The test compares buffer type, layout, grid, shard shape and orientation. |
| R4b: padded shape returned as logical | 10 of 11 shapes have `d_2 < 32` | Pass the logical `ttnn.Shape(shape)`. TensorLayout pads internally. The test checks `out.shape == shape`. |
| R5: one device only | Tests run on a mesh of 1 | `create_device_tensor` replicates over `mesh_device->shape()` by default (`tensor_ops.cpp:115-120`). Do not pass a topology. The test checks every device tensor. |
| Validation vs. support refusal order | `SupportRefusal` subclasses `NotImplementedError` ⊂ `RuntimeError`, and the suite rejects it for malformed requests | Malformed checks raise `ValueError` before the SUPPORTED loop (contract #2) |
