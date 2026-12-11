# Metal 2.0 Audit Findings — `data_movement/sharded_partial/sharded_to_interleaved_partial`

- **`ShardedToInterleavedPartialDeviceOperation`** (`device/sharded_to_interleaved_partial_device_operation.{hpp,cpp}`)
  - `ShardedToInterleavedPartialProgramFactory` (`device/sharded_to_interleaved_partial_program_factory.{hpp,cpp}`) — the only factory.

The op owns no kernels. Every kernel it runs is borrowed: the reader from `eltwise/unary`, the two writers from `data_movement/sharded`, and the compute kernel from the shared `ttnn/cpp/ttnn/kernel/compute/` pool.

The sibling op `interleaved_to_sharded_partial` (same `sharded_partial/` folder) is a separate DeviceOperation with no shared factory or kernel file, so it is audited on its own (`../interleaved_to_sharded_partial/METAL2_PREPORT_AUDIT.md`).

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`

**Code audited at:** `63777b7017f` (`main`, 2026-12-03). Readiness sheet fetched fresh in this session (2026-12-03). First audit of this op (no earlier `METAL2_PREPORT_AUDIT.md` in this directory). Last commit touching the op directory: `eaaac823501` (header move, no behaviour change).

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/data_movement/sharded_partial/sharded_to_interleaved_partial` |
| **Overall** | **GREEN** |
| **DOps / Factories** | `ShardedToInterleavedPartialDeviceOperation` → `ShardedToInterleavedPartialProgramFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | Yes |
| *Prereqs* — Cross-op escapes | Ok (all kernels borrowed; a `_metal2` fork exists beside every one) |
| *Feature Support* — overall | GREEN (no Appendix A entry fires) |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | Yes |
| *TTNN Readiness* — Concept (current) | `descriptor` |
| *TTNN Readiness* — Execution Model | `SPMD` |
| *TTNN Readiness* — Custom hash | No (default reflection hash; no backdoor `attribute_values` / `to_hash`) |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | No |
| *TTNN Readiness* — Pybind `create_descriptor` | No |
| *TTNN Readiness* — Op-owned tensors | No |
| *TTNN Readiness* — Target concept | `ProgramSpecFactoryConcept` |
| *Port work* — Offset base pointer | none |
| *Port work* — Tensor bindings (per binding) | `input` clean (borrowed DFB) · `output` (= `cache_tensor`) Case 1 |
| *TTNN Readiness* — TensorParameter relaxation | `none` (clears) |
| *Port work* — TensorAccessor 3rd arg | none — no accessor passes a 3rd arg |
| *Port work* — CB endpoints | all legal (1:1) |

## Result

**GREEN → brief issued** (`METAL2_PORT_BRIEF.md`). Every gate clears. The port is a `ProgramSpecFactoryConcept` port of one factory, binding four existing `_metal2` kernel forks. The main things to watch are covered in the brief: the output tensor is the caller's `cache_tensor` (an in-place write), the compute fork has drifted from its legacy original, and the row-major writer fork takes one more argument than the legacy kernel.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** GREEN. One sheet row (`data_movement/sharded_partial/sharded_to_interleaved_partial`, `ShardedToInterleavedPartialDeviceOperation`, `ShardedToInterleavedPartialProgramFactory`): `Is able to port?` = `yes`, `Concept` = `descriptor`, `Porting Target` = `ProgramSpecFactoryConcept`, `Op Classification` = `PD Op (pointer-patching)`, `Known op issues` empty. Cross-check against the code is clean:
  - `Concept` = `descriptor`: `create_descriptor(...)` returns a `ProgramDescriptor` (`program_factory.hpp:14-18`).
  - `Custom hash` = `no`, backdoor `no`: no `compute_program_hash` on the device op (`device_operation.hpp:14-32`); `ShardedToInterleavedPartialParams` / `Inputs` carry no `attribute_values` / `to_hash` (`device_operation_types.hpp`).
  - `get_dynamic_runtime_args` = `no`: no such hook.
  - `Override runtime args method?` = `no`: none on the factory.
  - `Pybind descriptor` = `no`: `sharded_to_interleaved_partial_nanobind.cpp` binds only the user-facing function (`bind_function<"sharded_to_interleaved_partial">`).
  - `Smuggled pointer` = `no`: the only address goes in as `Buffer*` (`program_factory.cpp:218`).
  - Factory set: one row, one factory. Match. No cross-column invariant violated.
- **TensorParameter relaxation:** GREEN. Value verbatim: `none`. Consistent with the code: the default reflection hash covers both `tensor_args` tensors' full `TensorSpec` and every attribute, `slice_index` included.
- **Device 2.0 (every kernel used):** GREEN. All four kernels the factory can bind use `DataflowBuffer`, `Noc` and `TensorAccessor`; none uses a legacy address generator or raw NoC call. The one CB-index free call is sanctioned: `get_tile_size(cb_id_out)` (`writer_unary_sharded_blocks_interleaved_start_id.cpp:31`). The compute kernel goes through the kernel library (`ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp`) over `DataflowBuffer`s.
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | `push_s2i_partial_cb_pair` (`program_factory.cpp:25-43`) never sets `global_circular_buffer` |
  | CBDescriptor `address_offset` (non-zero) | N/A | never set |
  | GlobalSemaphore in a compute kernel | N/A | no semaphores |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | no semaphores |
  | Fabric mux | N/A | |
  | RPCM with per-route or auto-selected links | N/A | |
  | MeshSocket | N/A | |
  | Fused CCL op signalers | N/A | |

- **CB endpoints (GATE-free):** all legal; see Port-work summary.
- **Offset base pointers:** GREEN. The single address argument is a bare `Buffer*` base: writer RTA[0] `dst_buffer` (`program_factory.cpp:218`). The input reaches the reader through a CB backed by `src_buffer` (`:126-133`), not an address. The row-major writer's column shift rides each write as `offset_bytes` on the unshifted accessor (`writer_unary_stick_layout_…:27-30`, `:44`), not as a folded base. The op is in neither triage table, and the scan agrees.
- **TensorParameter analysis (Case 2):** GREEN — no Case 2 binding.
- **TensorAccessor 3rd argument:** N/A — no accessor passes a 3rd argument.

## Port-work summary  *(mirrors the brief)*

- **Tensor bindings:**
  - `input` — **clean** (borrowed DFB). `c_0` is backed by `src_buffer` (`program_factory.cpp:126-133`, `cb.buffer = bound_buffer` at `:41`). The reader only `push_back`s it (`reader_unary_sharded.cpp:20-21`).
  - `output` (the caller's `cache_tensor`; `create_output_tensors` returns it, `device_operation.cpp:65-69`) — **Case 1**. `Buffer*` at writer RTA[0] (`program_factory.cpp:218`) + `TensorAccessorArgs(*dst_buffer)` CTAs (`:163`) → `TensorAccessor(dst_args, dst_addr)` (`writer_unary_sharded_blocks_interleaved_start_id.cpp:28-33`; row-major writer `:25-30`).
- **TensorParameter relaxation:** none — every slot strict.
- **TensorAccessor 3rd arg:** none.
- **CB endpoints:**
  - `c_0`, no format change (it is also the writer's CB): reader PRODUCER (`push_back`), writer CONSUMER (`wait_front`/`pop_front`) → 1:1.
  - `c_0`, format change (`convert_df`, `program_factory.cpp:112`): reader PRODUCER, compute CONSUMER → 1:1. `c_16` (`:135-146`, not borrowed): compute PRODUCER, writer CONSUMER → 1:1.
  - No dead CB, no scratch CB.

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all four kernels are borrowed, and each has a `_metal2` fork beside it, already bound by the ported `data_movement/sharded/sharded_to_interleaved`. Rung 1 (reuse) for all four. Fit, checked kernel by kernel:

  | Legacy kernel (path used) | Fork | Fit |
  |---|---|---|
  | `eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp` (all) | `reader_unary_sharded_metal2.cpp` | ✓ `dfb::in`, named RTA `num_tiles_per_core` |
  | `data_movement/sharded/device/kernels/dataflow/writer_unary_sharded_blocks_interleaved_start_id.cpp` (TILE) | `…_metal2.cpp` | ✓ `dfb::out`, `tensor::dst`, eight named RTAs that map 1:1 onto the host's RTA[1..8] (`block_height_tiles`, `block_width_tiles`, `unpadded_block_height_tiles`, `unpadded_block_width_tiles`, `output_width_tiles`, `block_num_tiles`, `start_id_offset`, `start_id_base`). The fork reads the tile size with `dfb_out.get_entry_size()` (same value on WH/BH) |
  | `data_movement/sharded/device/kernels/dataflow/writer_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp` (row-major, cannot be reached) | `…_metal2.cpp` | ⚠ the fork reads one RTA the legacy kernel has no counterpart for: `block_num_units` (rows the reader pushed; the fork waits for and pops that count instead of `block_height`). Supply `num_units_per_shard`. Its other names: `block_height`, `block_width_bytes`, `padded_block_width_bytes`, `input_width_offset_bytes`, `start_id` |
  | `ttnn/cpp/ttnn/kernel/compute/eltwise_copy.cpp` (format change) | `eltwise_copy_metal2.cpp` | ⚠ `dfb::in`, `dfb::out`, named CTA `per_core_tile_cnt`. The fork's body has drifted from the original: the original now calls `ckl::copy` (kernel library, `#55584`), the fork keeps a hand-written `copy_tile` / `pack_tile` loop. Both wait, pop, reserve and push one tile at a time with no data-format reconfig, so behaviour should match; it is the fork already in production use by `sharded_to_interleaved` |

  Sunset list (other legacy binders, **not** authorization): `reader_unary_sharded.cpp` is also bound by `experimental/slice_write` (two factories) and `tests/ttnn/unit_tests/gtests/test_generic_op.cpp`. `ttnn/cpp/ttnn/kernel/compute/eltwise_copy.cpp` is also bound by `data_movement/copy` (`copy_same_memory_config_program_factory.cpp`). The two `writer_unary_*_interleaved_start_id.cpp` writers have no other legacy op binder; this op is their last (the row-major one is also named in `tests/tt_eager/.../test_reshard.py`).
- **Indexed-collection args:** none. Every RTA and CTA is a fixed, nameable field.
- **Anything else:**
  - **In-place output.** The output tensor is the caller's `cache_tensor` (`compute_output_specs` returns its spec, `device_operation.cpp:59-63`; `create_output_tensors` returns the tensor itself, `:65-69`). `tensor_args` and `tensor_return_value` therefore hold the same tensor. Declare one `TensorParameter` for it (the factory reads it as `output_tensor`, `program_factory.cpp:52`). The framework resolves bindings by `MeshTensor` identity, so either handle works; don't declare it twice.
  - Row-major branches (`program_factory.cpp:83-91`, `:168-171`, `:228-235`) cannot be reached (validate forces TILE, `device_operation.cpp:24`) but must be carried.
  - `ProgramSpecFactoryConcept` fits: the factory has no override, and the only per-call value besides the addresses is `starting_idx_h`, which depends on the hashed `slice_index` and so is fixed per cache entry.

## Team-only

- **Out-of-directory coupling & donor kind:** ✓ clean.
  - Function-call escapes: kernels include only `tt_metal` API headers (`api/dataflow/*`, `api/tensor/noc_traits.h`, `api/compute/*`) and the kernel library `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp` (compute only, over `DataflowBuffer`s) ✓. Host side includes `data_movement/sharded/sharded_common.hpp` for `calculate_starting_idx_h` (host helper, not a kernel escape).
  - Borrowed kernel files:

    | Kernel | Owner | Path used | Other legacy binders | `_metal2` fork |
    |---|---|---|---|---|
    | `eltwise/unary/.../reader_unary_sharded.cpp` | `eltwise/unary` (cross-family) | all | `experimental/slice_write` ×2, generic-op gtest | yes |
    | `data_movement/sharded/.../writer_unary_sharded_blocks_interleaved_start_id.cpp` | `data_movement/sharded` (in-family) | TILE | none | yes |
    | `data_movement/sharded/.../writer_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp` | `data_movement/sharded` (in-family) | row-major (dead) | none (named in `test_reshard.py`) | yes |
    | `ttnn/kernel/compute/eltwise_copy.cpp` | shared kernel pool | format change | `data_movement/copy` | yes |

  - Who borrows from this op: nobody (it owns no kernels and exports no builder).
- **Relaxation candidates (FALLIBLE):** none. The default hash covers every tensor's full spec; nothing to mine.
- **TTNN factory analysis:** concept `descriptor`; op-owned tensors none; SPMD; no pybound `create_descriptor`; no custom hash; no `get_dynamic_runtime_args`; no `override_runtime_arguments`; target `ProgramSpecFactoryConcept`. No hit validator, so `validate_on_program_cache_miss` also runs on hits.

## Misc anomalies

1. **`output_mem_config` is hashed but never read.** It is an attribute (`device_operation_types.hpp:15`) and so enters the default hash, but neither validate nor the factory reads it. The output is always the caller's `cache_tensor`.
2. **`output_dtype` only feeds a no-op check.** The factory takes the output format from the cache tensor's dtype (`program_factory.cpp:58`), not from `output_dtype`. Validate only uses it in a TILE check that the earlier TILE check already guarantees (`device_operation.cpp:51-56`). A caller passing an `output_dtype` that differs from the cache tensor's dtype gets the cache tensor's dtype, silently.
3. **The cache tensor is barely validated.** Validate checks its layout and divisibility (`device_operation.cpp:25-36`) but not that it is on device, allocated, interleaved, or that its width matches the input's. The writer's accessor follows whatever layout the cache tensor has.
4. **Row-major path is dead, and would ignore `slice_index`.** Validate forces TILE (`device_operation.cpp:24`). On the row-major branch the host pushes `h0` as the writer's start row (`program_factory.cpp:234`) with no `starting_idx_h`, so a row-major partial write would land in slice 0. RTA[1] `tensor_w` (`:229`) is never read by the row-major writer (it reads args 0 and 2-6).
5. **`is_l1_aligned = true` is a constant** (`program_factory.cpp:55`), so the branch at `:197-201` always picks L1 alignment, and `dst_is_dram` / `is_blackhole` (`:120-121`) only feed that dead row-major value.

## Questions for the user

None.

## Recipe notes

- The fork-fit check (`port_patterns.md`, rung 1) asks the porter to compare named-arg sets, but says nothing about a fork whose *body* has drifted from its legacy original (here `eltwise_copy_metal2.cpp` keeps a hand-written loop while the original moved to `ckl::copy`). The two look equivalent, so this does not change the verdict, but a short rule would help: "if the fork's logic no longer matches the original, note it and confirm equivalence before binding."
