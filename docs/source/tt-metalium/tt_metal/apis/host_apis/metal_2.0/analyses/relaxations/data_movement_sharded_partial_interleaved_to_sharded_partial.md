# TensorParameter relaxations — `data_movement/sharded_partial/interleaved_to_sharded_partial`

**Author:** Edwin and Claude

**Purpose:** State the Metal 2.0 `TensorSpecRelaxations` declaration this op requires, per `TensorParameter`, so that neither the auditor nor the porter has to derive it. The readiness sheet's `TensorParameter relaxation` cell points here.

**Covers one sheet row:** `data_movement/sharded_partial/interleaved_to_sharded_partial` · `InterleavedToShardedPartialDeviceOperation` · `InterleavedToShardedPartialProgramFactory`. The sibling op `sharded_to_interleaved_partial` is a separate row (cell `none`) and is not covered.

---

## Contract — read this before using the document

This document is **authoritative but perishable**. The audit recipe forbids re-deriving a relaxation, so there is no scan to fall back on.

> **If any validity check fails, do not substitute your own judgement. Stop, and report the relaxation verdict as UNCONFIRMED.**

### Validity checks — confirm all five before applying anything below

Paths are under `ttnn/cpp/ttnn/operations/data_movement/sharded_partial/interleaved_to_sharded_partial/device/`.

1. **The key holds the input fixed exactly as the declaration matches it.** In `compute_program_hash` (`interleaved_to_sharded_partial_op.cpp`), no two inputs that differ in padded shape, dtype, page config (including `Tile`) or memory config may share a cache entry. Today this is `hash_tensorspec_with_relaxation(input_tensor.tensor_spec(), {.match_padded_shape_only = true, .relax_tensor_layout_alignment = true})` (#63798). A stricter key still passes. **If any of those terms can differ within one entry, STOP.**
2. **The key holds the output's padded shape and its whole `TensorLayout` (alignment included) fixed.** Today: `hash_tensorspec_with_relaxation(compute_output_specs(...), {.match_padded_shape_only = true})` (#67987). The op still creates its own output from `compute_output_specs` (`tensor_args_t` is the single input `Tensor`; no preallocated output), and that function still builds the output layout without a custom alignment.
3. **Nothing on the host reads the input's logical shape, the input's `TensorLayout` alignment, or the output's logical shape.** Check `create_descriptor` and `override_runtime_arguments` (`interleaved_to_sharded_partial_program_factory.cpp`) and `calculate_starting_idx_h` (`data_movement/sharded/sharded_common.cpp`). They read the input's `padded_shape()` and `physical_volume()`. `buffer()->alignment()` is the allocator's alignment for the buffer type, not `TensorLayout` alignment, and is fine.
4. **A cache hit refreshes only addresses and `starting_idx_h`.** `override_runtime_arguments` patches reader RTA 0 and 7, DRAM-writer RTA 0, and the L1 output CB address. Every other per-core runtime arg is built once, at the miss, from padded values. This is what rules out `dynamic_tensor_shape`.
5. **One factory, and the miss validator runs on hits.** `program_factory_t` has one alternative, and the op declares no `validate_on_program_cache_hit`, so `validate_on_program_cache_miss` runs on every hit (`ttnn/api/ttnn/device_operation.hpp`, `use_cached_mesh_workload`). It still requires a TILE input with a 32×32 tile in an INTERLEAVED memory layout, and reads no logical shape.

*Provenance, not a gate:* analysed against `main` at `63777b7017f` (2026-12-03), which includes #63798 (`fa826ca2a9a`), #64757 (`0ce993add26`), #67812 (`ee6f1615215`) and #67987 (`26824e0dfaf`). Readiness CSV dated 2026-12-03.

---

## 1. For the auditor

**Relaxation verdict: `legality`.** The declaration is in §2; carry it into the brief. This clears the relaxation conjunct only.

Why `legality` and not `none`: the key deliberately leaves free the input's logical shape and `Alignment`, and the output's logical width. So one cache entry serves calls whose `TensorSpec`s differ in exactly those terms, and under the default exact match the second such call would throw on the hit. Nothing about the padded shape is dynamic, so this is not a `dynamic` verdict.

No pre-port fix is owed. #67987 closed the last gap (the output's padded shape was not keyed); see §3, *Claims that did not survive*.

The sheet's cell currently reads `Padded Shape + Alignment`, which is not in the audit's vocabulary. Once this document lands, the cell should read `legality (see analysis)`.

---

## 2. For the porter — what to write

### `InterleavedToShardedPartialProgramFactory`

| Slot | Condition | Declaration |
|---|---|---|
| `input` | always | `{.match_padded_shape_only = true, .relax_tensor_layout_alignment = true}` |
| `output` | always (L1-sharded, where the output CB is a DFB borrowed from it, and DRAM-sharded alike) | `{.match_padded_shape_only = true}` |

- **Do not** leave either slot at `{}`. Both throw on a legitimate hit (§3).
- **Do not** set `match_padded_shape_only` alone on the input. It still requires equal `Alignment`, and the key does not hold that fixed; `test_interleaved_to_sharded_partial_same_padded_shape_different_alignment` is the pair that would throw.
- **Do not** add `relax_tensor_layout_alignment` to the output. Its alignment is always the default for its layout, and the key includes it.
- **Do not** set `dynamic_tensor_shape` on either slot. It frees the padded shape, and the factory builds padded-derived runtime args at the miss that a hit never refreshes (validity check 4). On the sharded output it would also move the accessor's shape into runtime args for no reason.
- **Do not** set `relax_logical_rank` or `match_page_size`. Both are inert without `dynamic_tensor_shape`.
- **There is no conditional.** The declaration does not depend on the output buffer type, the shard scheme, the dtypes or the architecture.

---

## 3. Why — the derivation

### The key, per slot

`match_padded_shape_only` frees the logical shape and requires the padded shape and the rest of `tensor_layout` to match; `relax_tensor_layout_alignment` additionally frees `Alignment`. Neither changes the `TensorAccessor` configuration (`tensor_spec_relaxations.hpp`). The key uses the framework's own `hash_tensorspec_with_relaxation` with the same flags as the declaration, so for both slots the key and the declaration admit exactly the same set of specs.

**Input** (`interleaved_to_sharded_partial_op.cpp:119-120`):

| Field | Status | Evidence |
|---|---|---|
| padded shape, dtype, page config, memory config | keyed | `op.cpp:119-120` |
| `Tile` | keyed (page config); also validated to 32×32 on every call | `op.cpp:31-38` |
| memory layout | keyed; also validated INTERLEAVED on every call | `op.cpp:46-48` |
| logical shape | **free** | |
| `Alignment` | **free** | |

**Output** (`compute_output_specs`, `op.cpp:61-84`; keyed at `op.cpp:121-122`):

| Field | Status | Evidence |
|---|---|---|
| dims 0..-2 | from the input's padded shape and `physical_volume()` | `op.cpp:63-70` |
| logical width | **free**: it is the input's logical width | `op.cpp:73` |
| padded shape | keyed | `op.cpp:121-122` |
| layout (dtype, page config, memory config with shard spec) | from keyed attributes and the input's layout; keyed | `op.cpp:75-83` |
| `Alignment` | default for TILE (the tile), keyed | `op.cpp:82-83`; `page_config.cpp`, `create_default_alignment_tile` |

Sharded distribution geometry of the output is a function of its padded shape and shard spec, both keyed. The input is interleaved, so it has none.

### Why the program tolerates it

Every host read is of a keyed value or is refreshed on a hit:

| Read | Destination | Evidence |
|---|---|---|
| input `padded_shape()[-1]`, `physical_volume()` | per-core RTAs and work split, built at the miss; keyed | `program_factory.cpp:100-110` |
| input and output `dtype()` | CB data formats, compute kernel present or not; keyed | `program_factory.cpp:70-71`, `:80` |
| output `shard_spec()`, `memory_config()` | core set, CB sizes, kernel choice; keyed | `program_factory.cpp:73-78`, `:213` |
| `buffer()->buffer_type()`, `buffer()->alignment()` | scratch CB, CB page sizes, kernel choice; allocator constants per buffer type, keyed through the memory config | `program_factory.cpp:83-84`, `:139`, `:145`, `:171` |
| `TensorAccessorArgs(*src_buffer)`, `TensorAccessorArgs(*dst_buffer)` | CTAs: interleaved TILE page size, and the DRAM-sharded output's geometry; keyed | `program_factory.cpp:193`, `:223` |
| `calculate_starting_idx_h(input, …)` | reader RTA 7, refreshed by the override (padded values only anyway) | `sharded_common.cpp:17-29`; `program_factory.cpp:441-463` |
| buffer addresses | refreshed by the override | `program_factory.cpp:443-483` |

The freed terms (input logical shape and `Alignment`, output logical width) are never read. Two calls that share a key build the same program; the freed terms only say which part of the same padded storage is logical data.

### Is the reuse real?

- `test_interleaved_to_sharded_partial_same_padded_shape_different_alignment` (`tests/tt_eager/python_api_testing/unit_testing/misc/test_sharded.py:459`) asserts one entry for a plain `[1,1,64,64]` input and a `[1,1,30,64]` input padded to the same shape. This is the reuse the input's two flags preserve.
- `test_interleaved_to_sharded_partial_program_cache_reuse` (`test_sharded.py:407`) asserts one entry across `slice_index`. Unrelated to the declaration, but it is why the override exists.
- Output logical width varies within an entry whenever an input's logical width is not a tile multiple (for example 33 and 64, both padded to 64); `test_interleaved_to_sharded_partial_keeps_logical_width` (`tests/ttnn/unit_tests/operations/data_movement/test_interleaved_to_sharded.py`) covers such widths.
- Model call sites loop over `slice_index` on a fixed tensor (`models/demos/falcon7b_common/tt/falcon_mlp.py`, `models/demos/t3000/falcon40b/tt/model_utils.py`, `models/demos/vision/generative/stable_diffusion/wormhole/tt/ttnn_functional_cross_attention.py`).

### Claims that did not survive

- **"The output is derived from keyed values and strict."** Not since #64757: the output's width is the input's logical width, which the input term leaves free. The output therefore needs `match_padded_shape_only`.
- **"An input over-padded in width shares an entry with a plain input and the port throws on the output."** True until #67987, which keys the output's padded shape. `test_interleaved_to_sharded_partial_width_overpadded_input_gets_own_program` (`test_sharded.py:527`) now asserts two entries for that pair. The earlier fix document (`<op_dir>/TENSOR_RELAXATION_AUDIT.md` in the Cache_Audit tree) is retired.
- **"Hash the input's whole `TensorSpec`."** Overtaken by #64663 (`relax_tensor_layout_alignment` under `match_padded_shape_only`) and #63798. It would also give up the reuse `test_sharded.py:459` asserts.
- **"The provisional finding `match_padded_shape` is the whole answer."** Partly: it is right for the output, but the input also needs `relax_tensor_layout_alignment`.
- **"The width-over-padded case may be wrong on a cache miss"** (the earlier fix document's *Not covered*). `test_sharded.py:527` checks that output's values against torch for width and block sharding.

---

## 4. Not covered

- **Row-major branch.** Unreachable today (validate forces TILE, `op.cpp:27`). If that restriction is lifted, re-audit: the row-major page size and the scratch CB would then depend on the width.
- **Rank.** `compute_output_specs` writes `shape[0..2]`, so it assumes a padded input of rank 4 or more. Not a cache-key question.
- **`grid_size` is keyed but not read by the factory.** A stricter key than needed; FYI only.
- **The port's own mechanics.** Nothing here is a porting instruction beyond §2.
