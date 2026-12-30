# Metal 2.0 Audit Findings — `data_movement/non_zero_indices`

- **`NonZeroIndicesDeviceOperation`** (`device/non_zero_indices_device_operation.hpp`)
  - `NonZeroIndicesProgramFactory` (`device/non_zero_indices_program_factory.cpp`) — the only factory. Single core `{0,0}`, one data-movement kernel (`device/kernels/dataflow/non_zero_indices_sc_reader.cpp`, ReaderConfig), three CBs. Two compile-time variants of the kernel, chosen by the `INPUT_IS_TILE` define: the ROW_MAJOR path and the TILE path.

No unreferenced kernel files in the op directory. There is no `experimental/quasar/` copy of this op.

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial`

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/data_movement/non_zero_indices/` |
| **Overall** | **GREEN** |
| **DOps / Factories** | `NonZeroIndicesDeviceOperation` → `NonZeroIndicesProgramFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | Yes — the one kernel is fully Device 2.0 (last raw `noc_async_read` removed by #68457, 2026-12-04) |
| *Prereqs* — Cross-op escapes | Ok — kernel includes only `tt_metal` headers; no borrowed kernels; no other op binds this kernel |
| *Feature Support* — overall | GREEN (all Appendix A entries N/A) |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | Yes |
| *TTNN Readiness* — Concept (current) | `descriptor` |
| *TTNN Readiness* — Execution Model | `SPMD` |
| *TTNN Readiness* — Custom hash | No |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | No |
| *TTNN Readiness* — Pybind `create_descriptor` | No |
| *TTNN Readiness* — Op-owned tensors | No |
| *TTNN Readiness* — Target concept | `ProgramSpecFactoryConcept` |
| *Port work* — Offset base pointer | none |
| *Port work* — Tensor bindings (per binding) | `input` Case 1 · `out_num_indices` Case 1 · `out_indices` Case 1 |
| *TTNN Readiness* — TensorParameter relaxation | `none` (clears) |
| *Port work* — TensorAccessor 3rd arg | drop (Class 2) at 3 sites |
| *Port work* — CB endpoints | self-loop (all 3 CBs, both layouts) |

**CB endpoints** are not gates: each of the three CBs is touched only by the single reader kernel, so each becomes a self-loop DFB.

## Result

**GREEN → brief issued.** Every gate clears. The one notable call is the TensorAccessor 3rd argument: the dated triage doc lists this op as **Special** (sharded raw-pack page size), but that describes code from before #47148 (2026-08-04). Today every page-size override equals the buffer's own aligned page size, so all three sites are plain Class 2 drops.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** GREEN. Sheet row `data_movement/non_zero_indices` / `NonZeroIndicesDeviceOperation` / `NonZeroIndicesProgramFactory` reads `Is able to port?` = `yes`. Cross-check against the code is clean:
  - `Concept` = `descriptor`: `create_descriptor(...)` returns `ProgramDescriptor`, no `MeshCoordinate` parameter (`device/non_zero_indices_program_factory.cpp:78`, declared `device/non_zero_indices_program_factory.hpp`).
  - `Custom hash` = `no`, backdoor = `no`: no `compute_program_hash`, `attribute_values` or `to_hash` anywhere in the op.
  - `Runtime-args update (get_dynamic_runtime_args)` = `no`: no such hook on the device-op.
  - `Override runtime args method?` = `no`: none on the factory.
  - `Pybind descriptor` = `no`: `non_zero_indices_nanobind.cpp:50` binds only the public `ttnn::nonzero` function.
  - `Smuggled pointer` = `no`: consistent — the three buffer addresses go in as `Buffer*` runtime args (`device/non_zero_indices_program_factory.cpp:169-171`), which the framework patches on cache hits (`Op Classification` = `PD Op (pointer-patching)`).
  - Factory-set match: one factory in code, one row in the sheet. No invariant violations. `Known op issues` is empty.
- **Device 2.0 (every kernel used):** GREEN. `non_zero_indices_sc_reader.cpp` uses `Noc` (`noc.async_read` / `noc.async_write` / barriers), `CircularBuffer` wrapper objects (`reserve_back` / `push_back` / `pop_front` / `get_read_ptr()` / `get_write_ptr()` methods), `use<CircularBuffer::AddrSelector::WRITE_PTR>`, and `TensorAccessor`. No raw `noc_async_*` calls, no address generators, no CB-index free functions, no semaphores. The last raw call (sharded ROW_MAJOR read) was replaced by #68457.
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | |
  | CBDescriptor `address_offset` (non-zero) | N/A | no CB sets `address_offset` |
  | GlobalSemaphore in a compute kernel | N/A | no compute kernel |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | no semaphores |
  | Fabric mux | N/A | |
  | RPCM with per-route or auto-selected links | N/A | |
  | MeshSocket | N/A | |
  | Fused CCL op signalers | N/A | |

- **CB endpoints (GATE-free):** all three CBs are self-loops (one toucher each, both layouts). Detail under Port-work summary.
- **Offset base pointers:** GREEN. All three address args are bare `Buffer*` (`device/non_zero_indices_program_factory.cpp:169-171`) with no host offset added. The op is not in `2026-07-19_offset_base_pointers.md`; the scan agrees.
- **TensorParameter analysis (Case 2):** GREEN — no Case 2 binding. All three tensors reach the kernel as a base fed straight into a `TensorAccessor` (Case 1, detail below).
- **TensorAccessor 3rd argument:** GREEN — three sites, all Class 2 (redundant, drop). The triage doc `2026-07-06_tensor_accessor_3rd_arg_triage.md` lists `non_zero_indices` as **Special** ("sharded raw-pack … branches `last_dim × NUM_BYTES` for sharded vs `aligned_page_size` for interleaved"). That branch is gone: #47148 (`87a6e615dd3`, 2026-08-04, after the doc's date) changed the sharded path to pass `aligned_page_size` too, and reads only the valid row bytes into the CB instead. Own classification:

  | Site | Tensor | Sharded? | Value passed (host source) | Kernel default it replaces | Class |
  |---|---|---|---|---|---|
  | `non_zero_indices_sc_reader.cpp:59` `s0` (ROW_MAJOR) | `input` | either (interleaved or sharded) | RTA 6 = `input.mesh_buffer().aligned_page_size()` (`program_factory.cpp:40`) | `TensorAccessorArgs::AlignedPageSize` from the same buffer | **2 (a)** — equals the aligned page; same value used verbatim on the sharded path, so no change in addressing |
  | `non_zero_indices_sc_reader.cpp:145` `s0` (TILE) | `input` | either | RTA 10 = `input.mesh_buffer().aligned_page_size()` (`program_factory.cpp:63`) | same | **2 (a)** |
  | `non_zero_indices_sc_reader.cpp:25` `out1` | `out_indices` | interleaved (validated, `device_operation.cpp` validate) | RTA 3 = `out_indices.mesh_buffer().aligned_page_size()` (`program_factory.cpp:30`) | same | **2 (a)**, also **(c)** — only `page_id = 0` is ever used |

## Port-work summary  *(mirrors the brief)*

- **Tensor bindings** (per binding), all delivered today as `Buffer*` runtime args (correct on cache hits today; not the stale-pointer hazard):
  - `input` — RTA 0 → `TensorAccessor(src0_args, input_addr, …)` (`:59` RM, `:145` TILE), all reads via `noc.async_read(s0, …)` and `s0.get_noc_addr(page_id)` → **Case 1**.
  - `out_num_indices` — RTA 1 → `TensorAccessor(dst0_args, output_addr_0)` (`:24`), written via `noc.async_write(…, out0, …)` (`:241`) → **Case 1**.
  - `out_indices` — RTA 2 → `TensorAccessor(dst1_args, output_addr_1, …)` (`:25`), written via `noc.async_write(…, out1, …)` (`:247`) → **Case 1**.
- **TensorParameter relaxation:** none (sheet value `none`).
- **TensorAccessor 3rd arg:** drop at `non_zero_indices_sc_reader.cpp:25`, `:59`, `:145`. The RTAs that fed them stay — each is also used as a transfer size (RTA 3 at `:250`, RTA 6 at `:82`, RTA 10 at `:175`).
- **CB endpoints:** self-loop on all three, in both the ROW_MAJOR and TILE variants:
  - CB 0 `input_cb` (`program_factory.cpp:103`) — reader `reserve_back` / `push_back` / `get_read_ptr` / `pop_front`.
  - CB 1 `output_cb_0` (`program_factory.cpp:114`) — reader `reserve_back` / `get_write_ptr` / `push_back`; nothing drains it.
  - CB 2 `output_cb_1` (`program_factory.cpp:125`) — reader `reserve_back` / `get_write_ptr` / `push_back`; nothing drains it.

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding shapes to watch):** none.
- **Cross-op / shared kernels:** none. The kernel is owned by this op and bound only by `NonZeroIndicesProgramFactory` (filename grep under `ttnn/cpp/ttnn/operations/` finds no other factory). No `_metal2` sibling exists. Convert it in place. (A comment in `models/experimental/ops/quasar/tests/vad_variant_ops/test_equivalents.py:92` names the kernel; it is a test note, not a binder.)
- **Indexed-collection args:** none. Every RTA and CTA is read at a fixed index.
- **RTA list differs by layout.** RTAs 0-3 are common; RTAs 4-9 (ROW_MAJOR: `total_rows`, `elements_per_page`, `aligned_page_size`, `shards_per_row`, `logical_N`, `logical_H`) and RTAs 4-10 (TILE: `B`, `N`, `logical_H`, `logical_C`, `num_tile_rows`, `num_tile_cols`, `tile_page_size`) mean different things under the `INPUT_IS_TILE` define (`program_factory.cpp:53-60`, `:72`; kernel `:43-52`, `:137-143`). The named-arg schema has to follow the define.
- **`pop_front` without `wait_front`** on `input_cb` (kernel `:122`, `:228`): fine for a self-loop on Gen1; leave it as is.
- **`Buffer*` runtime args go away.** The `std::variant<uint32_t, Buffer*>` list (`program_factory.cpp:167-175`) becomes three `TensorParameter`s plus named scalar RTAs.

## Team-only

- **Out-of-directory coupling & donor shape:** ✓ clean.
  - Includes: `api/dataflow/dataflow_api.h`, `api/dataflow/noc.h`, `api/dataflow/circular_buffer.h`, `api/tensor/noc_traits.h` — all `tt_metal/*`, no concern.
  - Borrowed kernel files: none. Lent kernel files: none. Host builders exported to other ops: none (`ttnn::prim::nonzero` is called only from `non_zero_indices.cpp:17`).
- **Relaxation candidates:** none (no custom hash).
- **TTNN factory analysis:**
  - Op-owned tensors: none (sheet cell blank; `descriptor` concept cannot carry them).
  - Execution model: SPMD, single core `{0,0}` (`program_factory.cpp:90`).
  - Pybind `create_descriptor`: none. Other pybind: `ttnn::nonzero` only.
  - Custom hash: none (default hash over attributes + tensor specs).
  - `get_dynamic_runtime_args`: none. `override_runtime_arguments`: none.
  - Target concept: `ProgramSpecFactoryConcept` (sheet `Porting Target`).

## Misc anomalies  *(team-only, non-gating)*

- **Size check can wrap for very large inputs.** `device/non_zero_indices_device_operation.cpp:57` computes `total_elements * 4 * sizeof(uint32_t)` in 64-bit, then casts it to `uint32_t` before `round_up`. For a volume of 2^28 elements or more the cast wraps (2^28 → 0), so the L1-size check can pass when it should fail. `compute_output_specs` has a similar wrap in `flat_n * 4` (`:78`) from 2^30 elements. Such inputs are unlikely to fit on device today, but the check is meant to guard exactly that.
- **Output CBs are sized for two pages but only one is used.** `output_cb_1` is `2 * aligned_output_bytes` (`program_factory.cpp:125`) and the kernel reserves one page once; the validation (`device_operation.cpp:55-67`) then limits input volume against twice the real need, halving the largest supported input. `output_cb_0` likewise is `2 * 32` for one 32-byte page.
- **`input_l1_offset` is likely always 0.** Kernel `:79` takes `get_noc_addr(page_id) & 15` on the sharded path; pages sit at bank base + k × aligned page size, which is at least 16-byte aligned, so the offset should always be 0.

## Recipe notes

- **Stale triage entry.** `2026-07-06_tensor_accessor_3rd_arg_triage.md` lists `non_zero_indices` as **S — Special** and describes a sharded `last_dim × NUM_BYTES` override. That was removed by #47148 (2026-08-04); the code now passes `aligned_page_size()` on every path. The recipe's "trust your read" rule handled this cleanly; the doc owner may want to move the op to Class 2.
- The readiness legend in `ttnn_op_porting_readiness.md` does not list the `Diego validation`, `Provisional relaxation finding (Edwin)`, `Pointer patching perf issue?` or `Formerly custom hashed?` columns. None affect this audit; noting them only so the legend can catch up.
