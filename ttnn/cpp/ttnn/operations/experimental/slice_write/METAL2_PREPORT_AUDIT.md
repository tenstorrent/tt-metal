# Metal 2.0 Audit Findings — `ttnn/cpp/ttnn/operations/experimental/slice_write`

- **`SliceWriteDeviceOperation`** (`device/slice_write_device_operation.{hpp,cpp}`) is one device-op with three factories. The variant is at `slice_write_device_operation.hpp:26-29` and selection at `slice_write_device_operation.cpp:16-38`.
  - `SliceWriteRMInterleavedProgramFactory` (`device/slice_write_rm_interleaved_program_factory.{hpp,cpp}`): any non-sharded input.
  - `SliceWriteRMShardedInputProgramFactory` (`device/slice_write_rm_sharded_input_program_factory.{hpp,cpp}`): sharded ROW_MAJOR input (height or block).
  - `SliceWriteTiledShardedInputProgramFactory` (`device/slice_write_tiled_sharded_input_program_factory.{hpp,cpp}`): sharded TILE input.
- Kernels bound:
  - Own kernels, all in `device/kernels/dataflow/`:
    - `slice_write_reader_interleaved.cpp` (RMInterleaved).
    - `slice_write_writer_interleaved_strided.cpp` (RMInterleaved).
    - `slice_write_writer_interleaved.cpp` (RMSharded **and** TiledSharded, so it is shared within the op).
  - Borrowed: `ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp` (RMSharded, TiledSharded).
  - Every kernel file in the op directory is referenced.
- **The output is always interleaved.** The only caller of `ttnn::prim::slice_write` is the composite (`slice_write.cpp:122-123`), which rejects sharded outputs (`slice_write.cpp:38`). The device op itself does not check this (`validate_on_program_cache_miss`, `slice_write_device_operation.cpp:40-84`).
- **This is a re-audit.** It was run against code at `db702c3314d` (main). The earlier audit (branch `iwrosz/slice_write_2.0`, commit `c6c643d33ec`, run against `8d3610f3fdb`) is superseded. See *Earlier audit: what no longer holds* below.
- `ttnn/cpp/ttnn/operations/experimental/quasar/slice_write/` is an out-of-bounds pre-port copy. It was not read and is not used as a precedent. It appears below only because it binds two of this op's kernel files by path; that was established with a path grep.
- **Shorthand used below:**
  - `rm_interleaved…cpp`, `rm_sharded_input…cpp`, and `tiled_sharded_input…cpp` (or `tiled…cpp`) are the three `device/slice_write_*_program_factory.cpp` files.
  - `reader:`, `strided:`, and `writer:` are `slice_write_reader_interleaved.cpp`, `slice_write_writer_interleaved_strided.cpp`, and `slice_write_writer_interleaved.cpp`.

**Scope:** TTNN op, Gen1 (WH/BH) target, within the scope of `audit/metal2_audit.md`.

**Recipe docs:** `9df4aa1e011d 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`.
- The docs are untracked copies in this worktree, so the provenance command prints nothing here.
- All 27 doc files match `origin/akertesz/op-porting-recipe` blob-for-blob. The line above is that ref's `git log -1` for the docs directory.

**Readiness sheet:** the launcher supplied the CSV at `analyses/ttnn_op_porting_readiness.csv` (local copy dated 2026-12-02 08:07). This audit did not fetch the sheet. All three factory rows were found, and columns were resolved by header name.

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/experimental/slice_write` |
| **Overall** | **RED** at op level, on one gate for one factory row: the readiness sheet is stale for `SliceWriteRMShardedInputProgramFactory`. **Subset RMInterleaved + TiledSharded is clear.** |
| **DOps / Factories** | `SliceWriteDeviceOperation` → `SliceWriteRMInterleavedProgramFactory`, `SliceWriteRMShardedInputProgramFactory`, `SliceWriteTiledShardedInputProgramFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | **Yes.** All four kernels (three own, one borrowed) are on Device 2.0, with no holdovers. |
| *Prereqs* — Cross-op escapes | **Ok.** <ul><li>Donor calls are Device 2.0 shapes.</li><li>The borrowed reader already has a `_metal2` fork.</li><li>Two own kernels are also bound by the quasar copy, so they must be forked, not converted in place (Heads-ups).</li></ul> |
| *Feature Support* — overall | **GREEN.** No Appendix A entry fires. |
| *Feature Support* — Variadic-CTA | Ok. Every CTA is read at a constexpr index. This recipe version has no Appendix A entry for it (see Recipe notes). |
| *TTNN Readiness* — `Is able to port?` (the gate) | The sheet reads `yes` on all three rows. <ul><li>**RMInterleaved, TiledSharded: Yes.** The primary cross-check is clean.</li><li>**RMSharded: No, the spreadsheet is broken.** `Override runtime args method? (PD only)` = `yes`, but the code has no override (#63943 removed it). GATE → readiness-sheet owner.</li></ul> |
| *TTNN Readiness* — Concept (current) | `descriptor` on all three. The sheet and the code agree. |
| *TTNN Readiness* — Execution Model | `SPMD`. The concept is not mesh-shaped, so `Secretly SPMD Workload?` does not apply. |
| *TTNN Readiness* — Custom hash | **Yes** (not a gate; the port leaves it intact). Defined at `slice_write_device_operation.cpp:86-97`, declared at `.hpp:35`. |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No. |
| *TTNN Readiness* — `override_runtime_arguments` | **RMInterleaved only:** `slice_write_rm_interleaved_program_factory.hpp:21-26`, `.cpp:327-380`. RMSharded has none (the sheet says `yes`). TiledSharded has none. |
| *TTNN Readiness* — Pybind `create_descriptor` | No. `slice_write_nanobind.cpp:50-58` binds only the composite. |
| *TTNN Readiness* — Op-owned tensors | No. |
| *TTNN Readiness* — Target concept | <ul><li>RMInterleaved: `CustomProgramSpecFactoryConcept`.</li><li>TiledSharded: `ProgramSpecFactoryConcept`.</li><li>RMSharded: the sheet says `CustomProgramSpecFactoryConcept`, derived from the stale `Override` cell. Pending reconciliation.</li></ul> |
| *Port work* — Offset base pointer | **None.** The RMSharded fold that the dated triage lists was split out by #63943: a base `Buffer*` in RTA 0 plus a per-page byte offset in RTA 9. |
| *Port work* — Tensor bindings (per binding) | <ul><li>RMInterleaved: `input` Case 1, `output` Case 1.</li><li>RMSharded: `input` clean (borrowed DFB), `output` Case 1.</li><li>TiledSharded: `input` clean (borrowed DFB), `output` Case 1.</li></ul> |
| *TTNN Readiness* — TensorParameter relaxation | `none` on all three rows (clears). |
| *Port work* — TensorAccessor 3rd arg | **Drop (Class 2)** at three accessor sites: `slice_write_reader_interleaved.cpp:25`, `slice_write_writer_interleaved_strided.cpp:73`, `slice_write_writer_interleaved.cpp:61`. No site gates. |
| *Port work* — CB endpoints | <ul><li>**1P+1C (legal):** RMInterleaved `c_0`, RMSharded `c_0`, TiledSharded `c_0`.</li><li>**Self-loop:** RMInterleaved `c_1`, which exists only when `stride[-1] != 1`; the host already allocates it conditionally.</li><li>No multi-binding and no dead CB.</li></ul> |

## Result

**RED, blocked on the TTNN factory concept gate for `SliceWriteRMShardedInputProgramFactory` only.** The readiness sheet is broken for that row, and the finding is routed to the **readiness-sheet owner**.
- The row still says the factory has an `override_runtime_arguments`. #63943 (`67bd1fbf938`, merged 2026-11-25) removed it, and that PR's own description says the cell should now read `no`.
- `Porting Target` (`CustomProgramSpecFactoryConcept`) and `Op Classification` (`PD Op (custom)`) are derived from that cell. The row's verdict therefore cannot be relied on until it is reconciled.
- **This blocker clears without touching op code:** it is a one-cell sheet edit plus re-derivation.

**`RED at op level; subset SliceWriteRMInterleavedProgramFactory + SliceWriteTiledShardedInputProgramFactory is clear`.**
- The subset clears every gate: Device 2.0, features, TTNN factory concept, offset base pointers, TensorParameter Case 2, and the TensorAccessor 3rd argument.
- A porter brief scoped to that subset is issued (`METAL2_PORT_BRIEF.md`).
- RMSharded is clean on every other subject. Once its row is reconciled, only the TTNN subject needs a cheap re-check before it can join. I expect the reconciled row to look like TiledSharded's (`Override` = `no`, `Porting Target` = `ProgramSpecFactoryConcept`), but the re-derivation is the owner's call.

**Recommendation (not a verdict).** Because the sheet fix is a single cell, waiting for it lets all three factories port in one change. That avoids an intra-op fork of `slice_write_writer_interleaved.cpp`, which TiledSharded shares with RMSharded. See Questions 2.

**Scoping call (informational subjects): run in full, for all three factories.** The only blocker is cleared *elsewhere* (a sheet edit), so a re-audit would read the same code and today's detail stays valid.

## Gate detail

### TTNN factory concept (`Is able to port?`)

**RMInterleaved and TiledSharded: GREEN.** The cell is `yes` and the cross-check is clean.

**RMSharded: RED, spreadsheet is broken, routed to the readiness-sheet owner.** The cross-check against code at `db702c3314d`, column by column:

| Column (by header) | Sheet: RMInterleaved / RMSharded / TiledSharded | Code | Verdict |
|---|---|---|---|
| `Concept` | `descriptor` / `descriptor` / `descriptor` | All three declare `static ProgramDescriptor create_descriptor(const SliceWriteParams&, const SliceWriteInputs&, Tensor&)` with no `MeshCoordinate` parameter: `rm_interleaved…hpp:16-17`, `rm_sharded_input…hpp:13-14`, `tiled_sharded_input…hpp:13-14`. There is no workload, mesh, or MetalV2 entry point. | Match |
| `Custom hash (compute_program_hash)` | `yes` / `yes` / `yes` | `slice_write_device_operation.hpp:35`, `.cpp:86-97`. The op is not pybound, so the rename caveat does not apply. | Match |
| `Runtime-args update (get_dynamic_runtime_args)` | `no` / `no` / `no` | No hook on the device op (grep). | Match |
| `Override runtime args method? (PD only)` | `yes` / **`yes`** / `no` | <ul><li>RMInterleaved: present (`hpp:21-26`, `cpp:327-380`).</li><li>**RMSharded: absent.** The header declares only `create_descriptor` (`rm_sharded_input…hpp:12-15`), and no `SliceWriteRMShardedInputProgramFactory::override_runtime_arguments` exists anywhere in the tree. It was removed by #63943.</li><li>TiledSharded: absent.</li></ul> | **CONFLICT on RMSharded** |
| `Pybind descriptor (nb::class_ of device op)` | `no` / `no` / `no` | `slice_write_nanobind.cpp:50-58` binds only `ttnn::experimental::slice_write`. | Match |
| Factory-set match | 3 rows | 3 factories in `program_factory_t`. There are no phantom or missing rows. | Match |
| Cross-column invariants | — | No `get_dynamic_runtime_args`, and no op-owned tensors on a `descriptor` row. | Hold |

Other cells were read but not vetted (they are derived or have no code counterpart):

| Column | RMInterleaved | RMSharded | TiledSharded |
|---|---|---|---|
| `Op Classification` | `PD Op (custom)` | `PD Op (custom)` | `PD Op (pointer-patching) + hash` |
| `Porting Target` | `CustomProgramSpecFactoryConcept` | `CustomProgramSpecFactoryConcept` | `ProgramSpecFactoryConcept` |
| `Known op issues` | empty | empty | empty |
| `TensorParameter relaxation` | `none` | `none` | `none` |
| `Smuggled pointer` | `no` | `no` | `no` |
| `Diego validation` | `no` | `no` | `no` |
| `Is able to port?` | `yes` | `yes` | `yes` |

The `Smuggled pointer` value agrees with the code: every address RTA is a `Buffer*`.

**Path forward.** The readiness-sheet owner sets RMSharded's `Override runtime args method?` to `no` and re-derives `Op Classification`, `Porting Target`, and `Is able to port?`. Then this one subject is re-checked; the rest of this report stays valid.
- Evidence: the #63943 description says "Readiness sheet: after this PR, RMSharded's `Override runtime args method?` is `no`; only RMInterleaved keeps an override."
- I scoped the gate per row, not per op; see Recipe notes 2.

### Device 2.0 (every kernel used)

**GREEN.** Every kernel uses the Device 2.0 surface:

| Kernel | Device 2.0 surface used |
|---|---|
| `slice_write_reader_interleaved.cpp` | <ul><li>`Noc` (`:27`).</li><li>`experimental::CB` (`:28`), which is an alias for `CircularBuffer` (`pool/device/kernels/experimental_device_api.hpp:24`).</li><li>`reserve_back` / `push_back` (`:33`, `:54`).</li><li>`noc.async_read(s0, cb_in0, …)` with a `TensorAccessor` source (`:38`).</li><li>The `cb_in0.get_write_ptr()` method (`:42`).</li><li>The donor `tt_memmove(Noc, uint32_t, uint32_t, uint32_t)` (`:43-48`). That overload (`data_movement/common/kernels/common.hpp:217-282`) is itself `noc.async_read` / `noc.async_write` over `CoreLocalMem`, with a CPU-memmove fallback.</li></ul> |
| `slice_write_writer_interleaved.cpp` | <ul><li>`Noc` (`:64`).</li><li>`experimental::CB` (`:65`).</li><li>`wait_front` / `pop_front` (`:70`, `:116`).</li><li>`noc.async_write(cb_out0, s0, …)` (`:77-82`, `:85-90`).</li><li>`async_write_barrier` (`:115`).</li></ul> |
| `slice_write_writer_interleaved_strided.cpp` | <ul><li>`Noc` (`:76`).</li><li>CBs (`:77`, `:80`).</li><li>FIFO ops (`:90`, `:113`, `:117`, `:119`, `:169`, `:173`).</li><li>NoC transfers through the accessor (`:99`, `:139`, `:142-147`).</li><li>`cb_*.get_read_ptr()` methods feeding a local byte copy (`:127-138`). The Device 2.0 migration guide's own `CircularBuffer` example reads data through `cb.get_read_ptr()`.</li></ul> |
| `eltwise/unary/.../reader_unary_sharded.cpp` (borrowed) | `DataflowBuffer dfb(cb_id_in0); dfb.push_back(…)` (`:20-21`). |

None of the four kernels contains any of the following (confirmed by grep):
- raw `noc_async_*` or `get_noc_addr`;
- any address generator;
- any CB-index free function;
- any semaphore.

The `get_arg_addr(...)` pointer walks over the RTA block (`slice_write_writer_interleaved.cpp:45-47`, `slice_write_writer_interleaved_strided.cpp:33-36`) are argument plumbing, not data-movement idioms. They are covered under Indexed-collection args.

| File | Line | Call | Wrapper in scope |
|---|---|---|---|
| — | — | none | — |

### Feature compatibility

**GREEN (no gate fired).** I grepped the op directory, the borrowed reader, and the out-of-directory helpers it uses (`padded_slice/device/slice_cb_descriptor.hpp`, `padded_slice/device/padded_slice_utils.hpp`, `pool/device/kernels/experimental_device_api.hpp`) for every recognition signal.

| Feature | Status | Notes |
|---|---|---|
| GlobalCircularBuffer | N/A | No `GlobalCircularBuffer` type, `global_circular_buffer` field, `remote_index`, or `remote_cb` anywhere. `make_slice_cb_descriptor` sets only `.buffer` (`slice_cb_descriptor.hpp:14-31`). |
| CBDescriptor `address_offset` (non-zero) | N/A | `address_offset` is never set (default 0). There is no `UpdateDynamicCircularBufferAddress` and no `cb_descriptor_from_sharded_tensor`. |
| GlobalSemaphore in a compute kernel | N/A | The op has no compute kernel and no semaphore. |
| Caller GlobalSemaphore not re-applied on a cache hit | N/A | No `GlobalSemaphore`. The only "semaphore" hit is `#include "api/dataflow/noc_semaphore.h"` inside the pool convenience header (`:17`), which is not a use. |
| Fabric mux | N/A | None. |
| RPCM with per-route or auto-selected links | N/A | None. |
| MeshSocket | N/A | None. |
| Fused CCL op signalers | N/A | None. |

### CB endpoints (GATE-free)

Every CB is either legal 1P+1C or a self-loop. The census is in Port-work. There is no multi-binding and no dead CB. Not deferred: the Device 2.0 gate is GREEN.

### Offset base pointers

**GREEN.** No address RTA folds a host-side offset into its base. I resolved each address RTA to its host computation:

| Factory | Arg (kernel + role) | Host value | Kernel use | Fold? |
|---|---|---|---|---|
| RMInterleaved | reader RTA 0, input base | `src0_buffer` as `Buffer*` (`rm_interleaved…cpp:306`, via `emplace_slice_write_runtime_args`, `slice_write_device_operation_types.hpp:36-51`). The override re-patches the bare `src_buffer->address()` (`cpp:377`). | `TensorAccessor(src_args, src_addr, stick_size)` (`reader:25`) | No |
| RMInterleaved | strided-writer RTA 0, output base | `dst_buffer` (`cpp:307`). The override re-patches the bare `dst_buffer->address()` (`cpp:378`). | accessor (`strided:73`) | No |
| RMSharded | writer RTA 0, output base | `dst_buffer` (`rm_sharded_input…cpp:312`). The per-core column offset `start[-1]·elem + width_offset` is now a **separate scalar, RTA 9** (`cpp:171-175`; index constant at `:26`). | accessor (`writer:61`). RTA 9 is applied on every page write as `.offset_bytes = dst_page_offset` (`writer:21`, `:82`, `:90`). The accessor endpoint takes `{page_id, offset_bytes}` (`tt_metal/hw/inc/api/tensor/noc_traits.h:137-155`). | No |
| TiledSharded | writer RTA 0, output base | `dst_buffer` (`tiled_sharded_input…cpp:316`). Its width offset is folded into the tile-index `start_id` (`cpp:149`, `:154`), and RTA 9 = 0 (`cpp:116-118`). | accessor (`writer:61`) | No |

Two more cases carry an offset that is not folded into a base:
- **The RMInterleaved output's last-dim start** is the CTA `begins_bytes` (`rm_interleaved…cpp:225`, `:266`). It is applied in the kernel, so it is not folded: as `.offset_bytes = page_begins_offset` on the non-strided path (`strided:142-147`, the `#else` of `LAST_DIM_STRIDED`), and as an L1 offset into the read-back page on the strided path (`strided:128`).
- **Sharded inputs** reach the kernels only through the borrowed CB (`make_slice_cb_descriptor(…, input_buffer)`, at `rm_sharded_input…cpp:275-281` and `tiled_sharded_input…cpp:275-281`). Its `address_offset` is unset.

**Reconciliation with `2026-07-19_offset_base_pointers.md`** (a dated prior). The doc lists `slice_write` under Type 2: RMSharded writer RTA[0] = `output->address() + output_start[-1]·elem_size + width_offset`.

The current code has **no fold, and the op is in the tables, so the doc is stale for this op and the subject is GREEN.**
- #63943 performed the split the doc's remedy describes: a clean base, plus the offset as a separate scalar added in the kernel.
- The offset rides the accessor's per-page `offset_bytes`, not its base, so the Type-2 "no seam for an offset base" problem does not arise.
- #63943's description asked framework (Audrey) to confirm that resolution. That is recorded here, but it is not a gate.

### TensorParameter analysis (Case 2)

**GREEN: no binding is Case 2.**

| Factory | Binding | Delivery | Kernel use | Case |
|---|---|---|---|---|
| RMInterleaved | `input` | reader RTA 0, `Buffer*` | `TensorAccessor(src_args, src_addr, stick_size)` (`reader:25`); every access goes through `noc.async_read(s0, …)` (`:38`) | **Case 1** |
| RMInterleaved | `output` | strided-writer RTA 0, `Buffer*` | accessor (`strided:73`): writes at `:139`, `:142-147`; read-back under `LAST_DIM_STRIDED` at `:99` | **Case 1** |
| RMSharded | `input` | borrowed CB `c_0` (`.buffer = input_buffer`, `rm_sharded_input…cpp:275-281`) | The reader only does `push_back`; the writer drains with `wait_front` + `noc.async_write(cb_out0, …)` | **clean** (borrowed DFB) |
| RMSharded | `output` | writer RTA 0, `Buffer*` (`cpp:312`) | accessor (`writer:61`); writes at `:77-90` | **Case 1** |
| TiledSharded | `input` | borrowed CB `c_0` (`tiled_sharded_input…cpp:275-281`) | same as RMSharded | **clean** (borrowed DFB) |
| TiledSharded | `output` | writer RTA 0, `Buffer*` (`cpp:316`) | accessor (`writer:61`) | **Case 1** |

All address RTAs are `Buffer*` deliveries. Today they are patched on a cache hit, either by the descriptor adapter or explicitly by RMInterleaved's override, so there is no stale-pointer hazard; the bindings are routine port work. `DPRINT("dst_addr…")` under `#ifdef DEBUG` (`writer:30`, `strided:22`) is not a memory access.

Op-level roll-up: **⚠ port work** (Case 1 only).

### TensorAccessor 3rd argument

**GREEN.** Every site is **Class 2** (redundant: a correct-magnitude value on an interleaved accessor that is constant per compiled program). There are three accessor sites, one of which serves two factories:

| Site | Factory | Accessor | Sharded or interleaved? | 3rd-arg value (host) | True page | Class |
|---|---|---|---|---|---|---|
| `slice_write_reader_interleaved.cpp:25` | RMInterleaved | input | interleaved: the factory is chosen only when `!input.is_sharded()` (`slice_write_device_operation.cpp:25`, `:35-36`) | RTA 1 `stick_size` = `input_padded[-1]·elem` (`rm_interleaved…cpp:42`, `:51`, `:169`) | RM page = padded row = same | **2** |
| `slice_write_writer_interleaved_strided.cpp:73` | RMInterleaved | output | interleaved (`slice_write.cpp:38`) | RTA 1 `output_stick_size` = `output_padded[-1]·elem` (`cpp:43`, `:50`, `:114`); element sizes are FATAL-checked equal (`:45-47`) | same | **2** |
| `slice_write_writer_interleaved.cpp:61` | RMSharded | output | interleaved | RTA 1 = `output_logical[-1]·elem` (`rm_sharded_input…cpp:42`, `:59`, `:118`) | RM page = padded row. It equals the logical row under the RM default alignment `{1}` (`tt_metal/impl/tensor/spec/layout/page_config.cpp:55-65`). | **2** (caveat 1) |
| `slice_write_writer_interleaved.cpp:61` | TiledSharded | output | interleaved | RTA 1 = `tt::tile_size(fmt)` (`tiled_sharded_input…cpp:47`, `:118`); dtype is FATAL-checked equal (`:223`) and the output must be TILE (`:237-240`) | 32×32 tile size (bf8 = 1088 B) = the aligned page | **2** (caveat 2) |

**Why this is not Class 1 (the page size cannot vary across cache hits).**
1. The custom hash includes the full `tensor_args` in **every** branch (`slice_write_device_operation.cpp:92-96`).
2. `SliceWriteInputs` is a reflectable aggregate, hashed field by field (`tt_stl/tt_stl/reflection.hpp:1479-1484`). There is no `std::hash<Tensor>`.
3. A `Tensor` hashes `(storage, tensor_spec)` (`ttnn/api/ttnn/tensor/tensor.hpp:258-259`), and `DeviceStorage` contributes nothing (`ttnn/api/ttnn/tensor/storage.hpp:204-205`).
4. A `TensorSpec` hashes `(logical_shape, tensor_layout)` (`tt_metal/api/tt-metalium/memory/tensor/spec/tensor_spec.hpp:110-111`). The `tensor_layout` part covers dtype, page config, memory config, and alignment (`…/spec/layout/tensor_layout.hpp:76-77`).

So the row width is pinned per cache entry. The compile-time `AlignedPageSize` that `TensorAccessorArgs(buffer)` emits is never stale on a hit, and dropping the argument is a no-op. This agrees with the sheet's relaxation `none`. No `dynamic_tensor_shape` is needed.

**Disagreement with `2026-07-06_tensor_accessor_3rd_arg_triage.md`** (a dated prior), which lists `slice_write` as Class 1 (dynamic page size). The doc is stale for this op; my reading is Class 2.

The kernel comments claiming `AlignedPageSize` "may be stale on program cache hits" are obsolete: `reader:23-24`, `strided:71-72`, `writer:59-60`.

**Only the accessor argument drops.** Each RTA stays as a named argument because it is also a transfer size:
- reader `stick_size` at `:38` and `:47`;
- strided writer `output_stick_size` at `:74`, `:99`, `:100`, `:139`, `:140`;
- writer `output_stick_size` at `:62`.

Caveats. Neither is reachable in-tree, and neither gates:
1. **RMSharded: logical vs padded width.** The value would differ from the true page only for an RM interleaved output that carries a non-default alignment (padded `[-1]` > logical `[-1]`). There, legacy code would mis-stride and dropping the argument would change behaviour.
   - No in-tree producer creates such an output: the conv slicing path writes into caller-allocated DRAM interleaved outputs.
   - RMSharded is out of the subset anyway.
   - Recorded under Misc anomalies and Questions 4.
2. **TiledSharded: 32×32 tiles assumed.** `tt::tile_size(fmt)` assumes a 32×32 tile. The factory never checks either tensor's tile shape and uses `TILE_HEIGHT` / `TILE_WIDTH` throughout, so a non-32×32 tile is already broken regardless of the 3rd argument. Recorded under Misc anomalies.

## Port-work summary  *(mirrors the brief; the brief covers the RMInterleaved + TiledSharded subset)*

- **Tensor bindings** (per binding):
  - RMInterleaved `input`: Case 1.
  - RMInterleaved `output`: Case 1.
  - TiledSharded `input`: clean (borrowed DFB → `DataflowBufferSpec::borrowed_from`).
  - TiledSharded `output`: Case 1.
  - *(RMSharded, once its row is reconciled: `input` clean (borrowed DFB), `output` Case 1.)*
- **TensorParameter relaxation:** `none` on all three rows.
- **TensorAccessor 3rd arg:** drop at `slice_write_reader_interleaved.cpp:25`, `slice_write_writer_interleaved_strided.cpp:73`, and `slice_write_writer_interleaved.cpp:61`. Only the argument goes; the RTAs remain as named args.
- **CB endpoints**, per `(CB, config)` and per node:

  | Factory | CB | Config | Touchers (per node) | Disposition |
  |---|---|---|---|---|
  | RMInterleaved | `c_0` (`rm_interleaved…cpp:234`, `:248-249`), on the full compute grid | all | <ul><li>**Reader:** FIFO producer (`reserve_back` `:33`, `push_back` `:54`). Its `get_write_ptr()` peek and `tt_memmove` under `LAST_DIM` (`:42-48`) ride the PRODUCER binding.</li><li>**Strided writer:** FIFO consumer (`wait_front` `:117`, `pop_front` `:169`). It reads entries through a `get_read_ptr()` peek on the strided path (`:130`) and as a NoC source on the non-strided path (`:142-147`, the `#else`).</li></ul> | **1P+1C** (legal) |
  | RMInterleaved | `c_1` (`cpp:235`, `:251-259`) | `stride[-1] != 1` (`LAST_DIM_STRIDED`) | **Strided writer only:** `reserve_back` (`:90`), `push_back` (`:113`), `wait_front` (`:119`), `pop_front` (`:173`), raw byte writes through `get_read_ptr()` (`:127-138`), NoC destination (`:99`) and source (`:139`). The reader never touches it. | **self-loop** |
  | RMInterleaved | `c_1` | `stride[-1] == 1` | Not allocated: the host already conditions it (`cpp:252`), and the kernel constructs it only under `#ifdef LAST_DIM_STRIDED` (`strided:78-81`). | No DFB. Keep the DFB spec conditional on the same predicate; this mirrors an existing host conditional and is not new structure. |
  | RMSharded | `c_0`, borrowed (`rm_sharded_input…cpp:275-281`), on the shard grid | all | `reader_unary_sharded.cpp` is the FIFO producer (`push_back` `:21`). The writer is the FIFO consumer (`wait_front` `:70`, `pop_front` `:116`, NoC source `:77-90`). | **1P+1C** (legal), `borrowed_from` input |
  | TiledSharded | `c_0`, borrowed (`tiled_sharded_input…cpp:275-281`), on the shard grid | all | same as RMSharded | **1P+1C** (legal), `borrowed_from` input |

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding shapes to watch): none.** I hunted for hidden second writers and found none:
  - There are no semaphores.
  - No kernel raw-writes a CB it does not FIFO-own. The reader's `tt_memmove` writes into its own `c_0` entry, and the strided writer's byte copy writes into its own self-loop `c_1`.
- **Cross-op / shared kernels:**
  - **Borrowed `eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp`** (RMSharded, TiledSharded):
    - A **`_metal2` fork already exists** beside it: `reader_unary_sharded_metal2.cpp`. Bind it; don't re-fork.
    - It fits: binding `dfb::in`, named RTA `args::num_tiles_per_core`, and no `#ifdef`s. The slice_write reader RTA 0 (`num_tiles_this_core` in TiledSharded at `tiled…cpp:192`, `num_sticks_per_core` in RMSharded at `rm_sharded…cpp:198`) maps onto it.
    - **Sunset list for the legacy original (not authorization to convert in place):**
      - slice_write RMSharded and TiledSharded;
      - `data_movement/sharded_partial/sharded_to_interleaved_partial`;
      - gtest `tests/ttnn/unit_tests/gtests/test_generic_op.cpp`.
    - No quasar factory binds the mainline `eltwise/unary/device/kernels/dataflow/` path (path grep only), so the list is complete.
  - **Lent: `slice_write_reader_interleaved.cpp` and `slice_write_writer_interleaved_strided.cpp`** (RMInterleaved).
    - Both are also bound by path from `ttnn/cpp/ttnn/operations/experimental/quasar/slice_write/device/slice_write_rm_interleaved_program_factory.cpp`. That is the out-of-bounds copy: don't read it, and don't take anything from it.
    - Converting these two files in place would change their contract under that factory. Per `port_patterns.md` (Caution: Porting a shared kernel) this is the lent case, so take **rung 2**: create `slice_write_reader_interleaved_metal2.cpp` and `slice_write_writer_interleaved_strided_metal2.cpp` beside the originals, each with the pointer comment. No fork exists yet.
    - Note: #63943's description says the quasar copy "has its own kernels". That is true only for the copy's sharded factories.
  - **Intra-op: `slice_write_writer_interleaved.cpp`** (RMSharded + TiledSharded).
    - The quasar copy binds its own same-named private copy, so it is not a binder per the census rule.
    - **Subset port:** RMSharded stays legacy, so take rung 2 and create `slice_write_writer_interleaved_metal2.cpp` beside the original. RMSharded joins the fork later.
    - **Three-factory port:** both binders port together, so in-place conversion (rung 3) becomes possible, but only if the invoker explicitly assigns that bundled port.
    - In either case, name the fork's bindings from the kernel's own vocabulary, and keep `dst_page_offset` (RTA 9) as a named arg even though TiledSharded passes 0, because RMSharded needs it.
  - **Host helper `experimental/padded_slice/device/slice_cb_descriptor.hpp`** (`make_slice_cb_descriptor`): slice_write's three factories are now its only callers. Ported factories stop calling it. Don't edit or delete it: it lives in another op's directory, and RMSharded still uses it.
- **Indexed-collection args:**

  | Kernel | Site | Dispatch | Block | Array or vararg |
  |---|---|---|---|---|
  | `slice_write_writer_interleaved_strided.cpp` | `:33-36` (`get_arg_addr(9)`, then `+ num_dims` three times) | RTA | `num_unpadded_sticks`, `num_padded_sticks`, `id_per_dim`, `rev_stride`, laid out back to back: 4·`num_dims` words. They are read in `for (j < num_dims)` loops (`:41-43`, `:94-96`, `:102-110`, `:158-166`) and at constant indices (`rev_stride[1]` at `:101` and `:157`, `rev_stride[0]` at `:137`). | **One array** of 4·`num_dims`. <ul><li>The length is fixed per program (the rank is hashed) and is at least 4.</li><li>The length is the same on every node: the host emits it for every core of the grid, including zero-work cores (`rm_interleaved…cpp:113-119`, `:125-177`). The values differ per node (`id_per_dim` is per-core), which an RTA array allows.</li></ul> |
  | `slice_write_writer_interleaved.cpp` | `:45-47` (`get_arg_addr(10)`, then `+ num_dims` twice) | RTA | `num_unpadded_sticks`, `num_padded_sticks`, `id_per_dim`: 3·`num_dims` words. Sharded inputs are rank 4 (`slice_write_device_operation.cpp:79-83`), so this is 12. | **One array** of 3·`num_dims`, for the same reasons (`rm_sharded_input…cpp:117-123`, `:196`; `tiled_sharded_input…cpp:117-123`, `:189`). |
  | `slice_write_writer_interleaved.cpp` | `:26`, `get_arg_val(per_dim_args_idx + 3 * num_dims)` | RTA | `padding_width_ntiles`, a distinct scalar after the block | **Named** (not an array element). <ul><li>Only TiledSharded supplies it, and it pushes it unconditionally (`tiled…cpp:190`).</li><li>It is read only under `UNPAD_INPUT_WIDTH` (`tiled…cpp:286-289`).</li><li>RMSharded never pushes it.</li></ul> |

  All other arguments are fixed-index named fields:
  - reader RTAs 1–6 (`reader:12-17`);
  - writer RTAs 1–9 (`writer:12-21`);
  - strided writer RTAs 1–8 (`strided:12-19`);
  - borrowed reader RTA 0;
  - every CTA, all of which are read at constexpr indices.

  RTA 0 of each own kernel is the tensor address, which becomes the tensor binding. Reader RTA 7 is emitted (`rm_interleaved…cpp:167-175`) but never read, so it has no kernel-side name (Misc anomalies).

  `id_per_dim` is already copied to a local array (`writer:48-54`, `strided:37-43`), so the block is only read, which fits array or vararg by-value access.
- **Anything else the porter needs:**
  - **Already part-modernized.** The kernels are on Device 2.0, and #63943 pre-cleared the Metal 2.0 blockers: the local `id_per_dim` copy, the conditional `cb_out`, and the clean RMSharded address RTA. The port is a binding-layer change, not an idiom rewrite.
  - **Keep the pool convenience include.** `experimental::CB` comes from `ttnn/cpp/ttnn/operations/pool/device/kernels/experimental_device_api.hpp:24`. That header is also the kernels' only include of `api/dataflow/noc.h` / `endpoints.h` (`:14-15`); `dataflow_api.h` does not include them directly. Swapping `experimental::CB` for `DataflowBuffer` therefore does not make the include unused.
  - **`tt_memmove` interop.** The reader passes raw L1 addresses from `cb_in0.get_write_ptr()` to `tt_memmove(Noc, uint32_t, uint32_t, uint32_t)` (`reader:42-48`). `DataflowBuffer` keeps a public `get_write_ptr()` for this kind of helper interop (`cb_dfb_api_whitelist.md`).
  - **Positional override.** RMInterleaved's override patches by kernel index and positional RTA (`kSliceWriteInterleaved{Reader,Writer}KernelIdx` at `.cpp:26-27`, FATAL at `:316-323`, `GetRuntimeArgs` at `:363`). The Metal 2.0 override returns a `ProgramRunArgs` keyed by name. Its refresh set is in the brief.
  - **Conditional `c_1` token.** The strided writer reads the CB-index CTA `cb_id_out` unconditionally (`strided:66`), and the host always emits it (`rm_interleaved…cpp:262-267`), but `c_1` exists only under `LAST_DIM_STRIDED`. Its `dfb::` token must be used only inside that `#ifdef`.
  - **`DEBUG` blocks.** `#ifdef DEBUG` blocks print `dst_addr` (`strided:22`, `writer:30`), and that name disappears with the tensor binding. No factory defines `DEBUG`.

## Team-only

- **Out-of-directory coupling and donor shape.** Roll-up: **✓ clean**.

  | Op kernel | Donor | Class | Functions used → shape | Status |
  |---|---|---|---|---|
  | all three own kernels | `api/dataflow/dataflow_api.h` | tt_metal | — | ✓ |
  | all three own kernels | `ttnn/operations/pool/device/kernels/experimental_device_api.hpp` | cross-family (pool) | The type alias `experimental::CB` = `CircularBuffer` (`:24`) only. No donor function is called. | ✓ (an alias, not a `CircularBuffer&` donor signature) |
  | `slice_write_reader_interleaved.cpp` | `ttnn/operations/data_movement/common/kernels/common.hpp` | cross-family (data_movement) | `tt_memmove<false,false,false,0>(Noc, uint32_t dst_l1, uint32_t src_l1, uint32_t bytes)` (`:217-282`): `Noc` plus raw L1 addresses, with no resource-handle parameter. | ✓ |
  | `reader_unary_sharded.cpp` (borrowed) | `api/dataflow/dataflow_api.h`, `dataflow_buffer.h`, `api/debug/dprint.h` | tt_metal | — | ✓ |

  Per-call detail is omitted because every entry is ✓.

  **Borrowed kernel file: `eltwise/unary/.../reader_unary_sharded.cpp`.**
  - It is broadly shared, and its `_metal2` fork exists.
  - Non-quasar fork binders:
    - copy/typecast sharded;
    - sharded_to_interleaved;
    - tilize multi-core sharded and sharded retile;
    - transpose_wh_sharded;
    - three untilize factories;
    - untilize_with_unpadding multi-core sharded;
    - `test_generic_op_program_spec` (gtest and Python).
  - The legacy sunset list is in Heads-ups.

  **Lent kernel files:** `slice_write_reader_interleaved.cpp` and `slice_write_writer_interleaved_strided.cpp` are bound by the quasar copy's RM-interleaved factory (Heads-ups).

  **Host-level callers.** No host builder function of this op is called from outside it. External code uses only the composite `ttnn::experimental::slice_write`, and a port does not affect any of these callers:
  - `sliding_window/op_slicing/op_slicing.cpp:522`;
  - the conv2d and conv_transpose2d DRAM-slicing paths, which reach it through op_slicing;
  - tt-train, which includes the header.

  **Host-side out-of-directory helpers** (not kernel coupling):
  - `experimental/padded_slice/device/slice_cb_descriptor.hpp` (`make_slice_cb_descriptor`; slice_write is its only caller);
  - `experimental/padded_slice/device/padded_slice_utils.hpp:11` (`get_num_cores_channels_from_sharded_tensor`, used by TiledSharded);
  - `data_movement/slice/device/slice_device_operation.hpp:23-25` (`get_rm_start_offset`, `get_tiled_start_offset`);
  - `tt-metalium/utils/work_split.hpp` (`split_work_to_cores`, `merge_num_sticks_to_read`).
- **Relaxation candidates:** none. The custom hash keeps the full `tensor_args` (both `TensorSpec`s) in every branch. RMInterleaved narrows only the *attribute* side (outer-dim `slice_start` and `slice_end`), and its override re-derives the start-dependent RTAs to match. That says nothing about tensor-property tolerance.
- **TTNN factory analysis.** The block below is the `ttnn_factory.md` audit deliverable.

### TTNN ProgramFactory

#### Concept
- `SliceWriteRMInterleavedProgramFactory`: **`CustomProgramSpecFactoryConcept`**. The override is at `slice_write_rm_interleaved_program_factory.hpp:21-26` / `.cpp:327-380`.
- `SliceWriteTiledShardedInputProgramFactory`: **`ProgramSpecFactoryConcept`**.
- `SliceWriteRMShardedInputProgramFactory`: **BLOCKED pending sheet reconciliation.** The sheet's `CustomProgramSpecFactoryConcept` rests on a stale `Override` = `yes`, and the code has no override.

#### Fit
- Execution model: `SPMD` (single program, not mesh-shaped).
- Op-owned device resources: none.
- Tensor-arg matching: strict (relaxation `none`). The custom hash pins both full `TensorSpec`s in every branch, so it is not looser than the declaration.
- Ported-from shape: 1:1 (`descriptor`, with `create_descriptor` on each factory struct; a `program_factory_t` variant already exists).

#### Custom compute_program_hash
- Present at `slice_write_device_operation.cpp:86-97` (declared at `.hpp:35`).
- RMInterleaved keys on `factory.index(), slice_start[-1], step, tensor_args`. The sharded factories key on `factory.index(), args, tensor_args`.
- Recorded so the porter knows it is there and leaves it alone.

#### Stop signals
- None for the RMInterleaved + TiledSharded subset.
- RMSharded is blocked on the readiness sheet (the TTNN gate), not on a missing framework capability.
- The overall result is RED.

- **Other risky pybind:** none. The nanobind exposes only the composite.

## Misc anomalies  *(team-only, non-gating)*

- `slice_write_rm_interleaved_program_factory.cpp:87-103`: four debug strings (`unpadded_sticks_str`, `padded_sticks_str`, `accumulated_str`, `rev_stride_str`) are built on every call, including every cache hit through the override, and never logged.
- `slice_write_rm_interleaved_program_factory.cpp:167-175`: reader RTA 7 (`0`) is never read; the reader reads RTAs 0–6 (`reader:11-17`). The override still rewrites it on every hit.
- `slice_write_tiled_sharded_input_program_factory.cpp:265`: `num_tiles_channel_per_core = shard_spec.shape[1] / TILE_HEIGHT` divides a **width** by `TILE_HEIGHT`. It is harmless today because both are 32.
- **`SliceWriteRMShardedInputProgramFactory` never checks the output layout.**
  - When the input is sharded, the composite never converts the output (`slice_write.cpp:31-32`, `:119-121`). A TILE interleaved output therefore reaches this factory, which writes row sticks into a tiled buffer.
  - `validate_on_program_cache_miss` has no output check. TiledSharded does check (`tiled_sharded_input…cpp:237-240`).
- **Obsolete comments** claiming the page size "may be stale on program cache hits": `slice_write_reader_interleaved.cpp:23-24`, `slice_write_writer_interleaved.cpp:59-60`, `slice_write_writer_interleaved_strided.cpp:71-72`. The hash pins both specs.
- **Misleading comment:** `addr_offset = 5; // output buffer addr, output_row_size_bytes, input_row_size_bytes, num_dims` misdescribes the slots it writes (start_id and the counts). It appears at `rm_interleaved…cpp:159`, `rm_sharded_input…cpp:191`, and `tiled_sharded_input…cpp:184`.
- **Logical vs padded width.** RMSharded takes its writer page size from the output's **logical** width (`rm_sharded_input…cpp:42`, `:59`), while RMInterleaved uses the **padded** width (`rm_interleaved…cpp:43`, `:50`). The two differ only for an RM output with a custom alignment. In that case the legacy writer mis-strides, and the Metal 2.0 drop of the 3rd arg would change behaviour.
- **TiledSharded assumes 32×32 tiles** (`tt::tile_size(fmt)` at `tiled…cpp:47`, and `TILE_HEIGHT` / `TILE_WIDTH` throughout) but never validates either tensor's tile shape.
- **Stale helper comment:** `padded_slice/device/slice_cb_descriptor.hpp:13` says the helper is "shared by the padded_slice and slice_write factories", but padded_slice no longer calls it. Once all three slice_write factories port, it has no callers.

## Per-factory attribution

There is a single DeviceOperation; its findings differ by factory.

| Factory | TTNN gate (sheet) | Device 2.0 | Features | Offset base ptr | Case 2 | 3rd arg | Target concept | Net |
|---|---|---|---|---|---|---|---|---|
| `SliceWriteRMInterleavedProgramFactory` | ✓ `yes`, cross-check clean | ✓ | N/A | clean | none | Class 2 (drop ×2) | `CustomProgramSpecFactoryConcept` | **clear** (in brief) |
| `SliceWriteRMShardedInputProgramFactory` | **✗ spreadsheet broken** (`Override` cell stale) | ✓ | N/A | clean (split by #63943) | none | Class 2 (drop; caveat 1) | pending reconciliation | **RED**, cleared by the sheet fix only |
| `SliceWriteTiledShardedInputProgramFactory` | ✓ `yes`, cross-check clean | ✓ | N/A | clean | none | Class 2 (drop) | `ProgramSpecFactoryConcept` | **clear** (in brief) |

## Earlier audit: what no longer holds

The earlier audit is `c6c643d33ec` on `iwrosz/slice_write_2.0`, run against `8d3610f3fdb` with recipe `c41f7f4ef0a`. I audited the current code independently.

| Earlier finding | Now | Why |
|---|---|---|
| TTNN gate RED on all three rows: the sheet said `Concept` = `legacy device-op`, `Custom hash` = `no`, `Override` = `n/a`, `Is able to port?` = `yes (with PD step)` | The rows now read `descriptor`, hash `yes`, `Is able to port?` `yes`. RMInterleaved and TiledSharded are clean. **A new, narrower conflict** exists on RMSharded's `Override`. | The sheet was reconciled after the earlier audit. Then #63943 removed the RMSharded override, and that one cell has not caught up. |
| "No portable subset today" | Subset RMInterleaved + TiledSharded is clear. | as above |
| Offset base pointer, Type 2, on RMSharded writer RTA[0] (`output->address() + start[-1]·elem + width_offset`) | **GREEN.** RTA 0 is a `Buffer*`, and the offset is RTA 9 `dst_page_offset`, applied via `.offset_bytes`. | #63943 (`67bd1fbf938`) |
| RMSharded `override_runtime_arguments` (it refreshed the folded address and the borrowed CB through `UpdateDynamicCircularBufferAddress`) | Removed. The descriptor adapter now rebinds the `Buffer*` RTA and the borrowed CB on a cache hit, as it does for TiledSharded. | #63943 |
| Heads-up / Q3a: the strided writer constructs `cb_out` unconditionally | Now guarded under `#ifdef LAST_DIM_STRIDED` (`strided:78-81`). | #63943 |
| Heads-up / Q3b: the writers mutate the RTA-resident `id_per_dim` in place | Now a local copy (`writer:48-54`, `strided:37-43`); the read-back copy starts from it (`strided:93-96`). | #63943 |
| Misc: `get_arg_val(21)` hard-coded for rank 4 | Now `per_dim_args_idx + 3 * num_dims` (`writer:23`, `:26`). | #63943 |
| Q2: `Smuggled pointer` vs RMSharded's raw address RTA | Moot: no raw address RTA remains. | #63943 |
| Sheet `Porting Target` = `ProgramSpecFactoryConcept` on all three rows | RMInterleaved and RMSharded: `Custom…`; TiledSharded: the base concept. RMSharded's value is stale. | The sheet was re-derived. |
| The per-dim blocks are "genuine RTA varargs" | **Array args**: the length is fixed per program, never empty, and the same on every node. | The current recipe's Indexed-collection args: a block is an array unless it is empty in some config or its length differs between nodes. |
| The legacy `reader_unary_sharded.cpp` sunset list included the untilize nd-shard factory | That factory now binds the `_metal2` fork. | Other ports since then. |
| "`make_slice_cb_descriptor` … padded_slice still uses it" | slice_write is its only caller. | padded_slice moved off it. |
| *(not covered)* | The quasar copy binds two mainline slice_write kernels by path, which forces fork rung 2 for them. | Missed earlier. |
| Line references throughout | Shifted; for example the 3rd-arg sites are now `reader:25`, `strided:73`, `writer:61`. | #63943 and the header move in #67012. |

**Still holds** (re-derived independently, not carried over):
- Device 2.0 GREEN;
- features all N/A;
- the 3rd arg is Class 2 and the triage's Class 1 row is stale;
- the CB census (1P+1C on each `c_0`, self-loop on `c_1`);
- the donor shapes are ✓;
- Misc anomalies 1–6 (debug strings, dead reader RTA 7, width/`TILE_HEIGHT`, the missing RMSharded output-layout check, the obsolete cache-hit comments, the `addr_offset` comment).

## Questions for the user

1. **Reconcile the RMSharded row (readiness-sheet owner).** Row `experimental/slice_write` / `SliceWriteRMShardedInputProgramFactory`: set `Override runtime args method? (PD only)` to `no`, then re-derive `Op Classification`, `Porting Target`, and `Is able to port?`. Evidence: `slice_write_rm_sharded_input_program_factory.hpp:12-15` has no override, and #63943 (`67bd1fbf938`) removed it and flagged this exact cell.
2. **Subset now, or all three after the sheet fix?** The two options differ only in how the kernel forks fall:

   | | Port RMInterleaved + TiledSharded now | Wait for the sheet fix and port all three in one change |
   |---|---|---|
   | `_metal2` forks of own kernels | Three: reader + strided writer (quasar binder), and an intra-op fork of `slice_write_writer_interleaved.cpp` | Two: reader + strided writer. `slice_write_writer_interleaved.cpp` can convert in place for both sharded factories (rung 3, given an explicit bundled-port assignment). |
   | RMSharded | Stays legacy and keeps binding the original writer | Ports with the others |
   | Borrowed reader | Reuses the existing `_metal2` fork | Reuses the existing `_metal2` fork |

3. **Should the quasar copy keep binding the mainline kernels?** `experimental/quasar/slice_write/device/slice_write_rm_interleaved_program_factory.cpp` binds the mainline `slice_write_reader_interleaved.cpp` and `slice_write_writer_interleaved_strided.cpp` by path. If its owner plans to delete the copy or re-point it at its own kernels, those two forks become unnecessary and the files can convert in place. Is that worth asking about before the port?
4. **(Ops team, low priority) Are custom-aligned RM outputs in scope?** RMSharded sizes the writer's page from the output's logical width (`rm_sharded_input…cpp:42`, `:59`). It is correct for every default-layout output, but not for an RM output carrying a non-default alignment. I classified the site Class 2 on the basis that no in-tree producer creates such an output; confirm if that assumption is wrong.

## Recipe notes

1. **Brief on a factory-scoped TTNN gate.** Output: the two documents says the brief is "emitted only on a fully GREEN audit … On any RED there is no brief", the brief template repeats "Never on RED", and After the audit says "On RED … No brief is written". Against that, the GATE role note says "A config-scoped GATE … still issues a brief for the clean subset", the Red-outcome scoping rule says a surviving clean subset's informational subjects run because "its brief needs them", and the TTNN subject says "if some factories clear and others don't, RED the op and offer the clean factory subset".
   - I followed the subset rule and issued a subset-scoped brief.
   - The brief template's opening blockquote ("Audit cleared all gates") and its `Gates cleared` line presume a full GREEN, so I reworded both to name the subset and the excluded factory.
   - One sentence in the Output section reconciling the two, plus a subset variant of the brief header, would remove the ambiguity.
2. **Is "spreadsheet is broken" per row or per op?** The routing rationale says "if it is wrong or silent for this op, stop rather than proceed on data we can't trust", but the gate is per factory.
   - I scoped it to the one row with the conflict. The other two rows' primary columns verify clean, and the stale cell (`Override`) feeds only that row's derived cells (`Porting Target`, `Op Classification`).
   - A line on whether one row's primary-column conflict taints sibling rows would help.
3. **A conflict in the non-gating `Override` column gates the factory.** That is correct per the routing list, and it matters, because the stale `Porting Target` would send the porter to translate an override that doesn't exist. But it is heavy for a one-cell lag that the op's own PR announced.
   - I gated, and stated plainly that the blocker clears without touching code.
   - The Red-outcome exception ("a RED that clears without touching the op's code: run them anyway") lists "an unattributed or held readiness verdict" among the elsewhere-side cases, but not a spreadsheet-broken conflict. I judged this one elsewhere-side too, since the sheet owner clears it with the op untouched. Naming it in that list would settle the case.
4. **The quasar out-of-bounds rule vs reverse coupling.** The recipe rightly puts `experimental/quasar/` out of bounds: "Don't read them, and don't let one into your report or brief", and "Nothing in that tree is a finding about the op in front of you". But a quasar copy that file-path-binds a *mainline* kernel is a real binder under `port_patterns.md`'s census rule ("check the bound *path*, not the filename"), and it changes the fork rung for that kernel.
   - I found it with a path grep, without reading the copy, and report it only as a negative pointer: these two files are shared, so don't convert them in place.
   - A sentence in Out-of-directory coupling ("a quasar copy that binds a mainline kernel by path still counts as a binder; grep, don't read") would make this explicit. Without it, a careful auditor following the out-of-bounds rule might skip the grep, or leave the finding out of the report.
5. **One base pointer, several sub-arrays.** `port_patterns.md` (Caution: Named fields stay named; indexed collections become array arguments) says "One legacy block becomes one array" and "Don't split one legacy block into several arrays, or merge several into one". These kernels take a single `get_arg_addr(n)` base and carve three or four sub-arrays from it with `+ num_dims` pointer arithmetic.
   - I treated each base as one block, and therefore one array.
   - An explicit line covering that shape would help, because the named sub-pointers invite splitting.
6. **The 3rd-arg triage's Class 1 vs relaxation `none` persists.** `2026-07-06_tensor_accessor_3rd_arg_triage.md` still lists `slice_write` as Class 1, while the sheet says `none` and the hash pins the full specs, which makes it Class 2. The earlier audit raised the same point; the triage row is still unchanged.
7. **The status-summary template's Variadic-CTA row has no Appendix A entry** in this recipe version, and the recipe mentions variadic CTAs nowhere else. I filled it with "Ok" (every CTA is read at a constexpr index), but the row may be a leftover.
