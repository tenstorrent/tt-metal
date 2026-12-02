# Metal 2.0 Port Brief — `ttnn/cpp/ttnn/operations/experimental/slice_write`

> **This brief covers a subset of the op.**
> - The audit cleared every gate for `SliceWriteRMInterleavedProgramFactory` and `SliceWriteTiledShardedInputProgramFactory`. This is your actionable input for those two.
> - `SliceWriteRMShardedInputProgramFactory` is **RED** because its readiness-sheet row is stale, and it is **not part of this port**. Leave its factory, and every kernel it binds, working unchanged.
> - The full record is in `METAL2_PREPORT_AUDIT.md`.
> - Before starting, confirm with the user whether to port this subset now or wait for the sheet fix and port all three factories together (`METAL2_PREPORT_AUDIT.md`, Questions 2). The choice changes how `slice_write_writer_interleaved.cpp` is handled (see Watch for).

**Gates cleared (RMInterleaved, TiledSharded):** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `9df4aa1e011d 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` *(carry this line into the port report's Provenance section)*. The docs were untracked copies in the audit worktree, so the provenance command printed nothing. The line above is `origin/akertesz/op-porting-recipe`, which all 27 doc files match blob-for-blob.

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`). Carry them forward:

- **Current concept:** `descriptor` for both factories (`create_descriptor` at `slice_write_rm_interleaved_program_factory.hpp:16-17` and `slice_write_tiled_sharded_input_program_factory.hpp:13-14`).
- **Op-owned tensors:** none.
- **Target concept, `SliceWriteRMInterleavedProgramFactory`:** `CustomProgramSpecFactoryConcept`.
  - Translate its `override_runtime_arguments` (`slice_write_rm_interleaved_program_factory.hpp:21-26`, `.cpp:327-380`) into the `ProgramRunArgs`-returning form.
  - Its refresh set is inherited, not decided (`ttnn_factory.md`, The cache-hit contract). The legacy override refreshes:
    - **Every reader and every writer runtime argument, on every core of the full compute grid**, including zero-work cores. The grid is `cpp:340-341`, the loop `:375-379`; the kernels run on that grid (`cpp:201`, `:276`, `:286`). The values are re-derived from the current `slice_start` and `step` through `get_slice_write_runtime_args_rm` (`cpp:346-357`).
      - In Metal 2.0 terms, that is all named RTAs and the writer's array values, for every node.
      - Two items carry no value: reader RTA 7 is never read (see Indexed-collection args), and RTA 0 is replaced by the tensor binding.
    - **Both buffer addresses** (`cpp:377-378`). These become `tensor_args` entries for the `input` and `output` `TensorParameter`s, not runtime-arg values. On this concept the framework does not refresh bindings for you (`ttnn_factory.md`, The override owns the tensor bindings too).
    - Nothing else. It touches no CB address, because this factory has no borrowed CB.
  - **Why the refresh matters.** The custom hash keys this factory only on `slice_start[-1]`, `step`, and `tensor_args` (`slice_write_device_operation.cpp:92-95`). A cache hit can therefore arrive with different outer-dim starts and ends, and the start-dependent args (`start_id`, the reader's start stick) must be re-emitted. `test_slice_write_nd` exercises this path (`tests/ttnn/unit_tests/operations/data_movement/test_slice_write.py:130-139`).
  - The `coord` parameter is unused (`cpp:332`). The override is a single program, not per-coordinate.
- **Target concept, `SliceWriteTiledShardedInputProgramFactory`:** `ProgramSpecFactoryConcept` (it has no `override_runtime_arguments`).
  - On a cache hit the framework refreshes the tensor bindings, including the borrowed input DFB's backing tensor.
  - Every other argument is pinned by the full-key hash (`slice_write_device_operation.cpp:96`).
- **Gate-cleared, confirmed absent:**
  - a `TensorParameter relaxation` other than `none` or an analysis pointer (both rows read `none`);
  - `get_dynamic_runtime_args`, which the device op does not have.
- **Present, not gates:**
  - The custom `compute_program_hash` at `slice_write_device_operation.cpp:86-97` (declared at `.hpp:35`). Leave it intact; it also serves RMSharded.
  - There is no pybound `create_descriptor`: `slice_write_nanobind.cpp:50-58` binds only the composite.
- **One variant, mixed concepts.** `program_factory_t` (`slice_write_device_operation.hpp:26-29`) keeps all three factories, and RMSharded stays a `descriptor` factory beside the two Metal 2.0 ones. `dispatch_to_mesh_workload_factory` adapts each alternative separately (`ttnn/api/ttnn/device_operation.hpp:336-365`), so the mix is legal.

## Construct — to do

**Tensor bindings** (per binding):

- **RMInterleaved `input`: Case 1** (via `TensorAccessor`) → express as `TensorParameter` / `TensorBinding`.
  - Kernel side: `TensorAccessor(src_args, src_addr, stick_size)` (`slice_write_reader_interleaved.cpp:25`) becomes `TensorAccessor(tensor::<name>)`.
  - RTA 0 `src_addr` and `TensorAccessorArgs<2>` go away.
- **RMInterleaved `output`: Case 1** → strided writer `TensorAccessor(tensor::<name>)` (`slice_write_writer_interleaved_strided.cpp:73`).
  - It is used for writes (`:139`, `:142-147`) and, under `LAST_DIM_STRIDED`, for read-back (`:99`).
  - RTA 0 `dst_addr` and `TensorAccessorArgs<5>` go away.
- **TiledSharded `input`: clean** (borrowed DFB). `c_0` becomes a `DataflowBufferSpec` with `borrowed_from` = the input `TensorParameter`.
  - Today: entry size `tt::tile_size(fmt)`, with `num_tiles_height_per_core × num_tiles_channel_per_core` entries on the shard grid (`slice_write_tiled_sharded_input_program_factory.cpp:264-281`).
  - It is built today through `make_slice_cb_descriptor` in `experimental/padded_slice/device/slice_cb_descriptor.hpp`. Stop calling that helper, but don't edit or delete it: it belongs to another op's directory, and RMSharded still uses it.
- **TiledSharded `output`: Case 1** → writer `TensorAccessor(tensor::<name>)` (`slice_write_writer_interleaved.cpp:61`, in the fork; see Watch for).
  - RTA 0 `dst_addr` and `TensorAccessorArgs<2>` go away.

**TensorParameter relaxation:** `none`. Declare each `TensorParameter` strictly from `tensor_spec()`.

**TensorAccessor 3rd arg:** drop the redundant page-size argument at the three sites below.
- `slice_write_reader_interleaved.cpp:25` (`stick_size`).
- `slice_write_writer_interleaved_strided.cpp:73` (`output_stick_size`).
- `slice_write_writer_interleaved.cpp:61` (`output_stick_size`), in the fork.

All three are Class 2, so there is no `dynamic_tensor_shape`. **Only the constructor argument drops.** Keep each RTA as a named arg, because it is also a transfer size:
- reader `:38`, `:47`;
- strided writer `:74`, `:99`, `:100`, `:139`, `:140`;
- writer `:62`.

**CB endpoints:**

| Factory | CB | Config | Disposition |
|---|---|---|---|
| RMInterleaved | `c_0` (`slice_write_rm_interleaved_program_factory.cpp:248-249`) | all | **Assign 1P+1C.** The reader is the PRODUCER (`reserve_back` `:33`, `push_back` `:54`). The strided writer is the CONSUMER (`wait_front` `:117`, `pop_front` `:169`). No flag. |
| RMInterleaved | `c_1` (`cpp:251-259`) | `stride[-1] != 1` (`LAST_DIM_STRIDED`) | **Self-loop.** The strided writer is the only toucher and does all four FIFO ops (`:90`, `:113`, `:119`, `:173`); it is single-ended. |
| RMInterleaved | `c_1` | `stride[-1] == 1` | **Conditional DFB.** Declare `c_1`'s DFB spec only when `stride[-1] != 1`, mirroring the host conditional at `cpp:252`. Do not drop it. |
| TiledSharded | `c_0`, borrowed (`slice_write_tiled_sharded_input_program_factory.cpp:275-281`) | all | **Assign 1P+1C.** `reader_unary_sharded_metal2.cpp` is the PRODUCER (`dfb::in`, `push_back`). The writer fork is the CONSUMER (`wait_front` `:70`, `pop_front` `:116`, NoC source `:77-90`). |

## Watch for

- **CB endpoints (multi-binding):** none. There are no semaphores and no hidden second writer.
  - The reader's `tt_memmove` (`slice_write_reader_interleaved.cpp:42-48`) writes into its own `c_0` entry.
  - The strided writer's byte copy (`slice_write_writer_interleaved_strided.cpp:127-138`) writes into its own self-loop `c_1`.
- **Cross-op / shared kernels:** follow `port_patterns.md`, Caution: Porting a shared kernel.
  - **`eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp`** (borrowed; TiledSharded binds it at `tiled…cpp:291-292`).
    - **A `_metal2` fork already exists** at `ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded_metal2.cpp`. Bind it; don't re-fork.
    - Fit is checked: binding `dfb::in`; named RTA `args::num_tiles_per_core`, which takes today's reader RTA 0 `num_tiles_this_core` (`tiled…cpp:192`); no `#ifdef`s; no tensor binding.
    - Other binders of the legacy original: `data_movement/sharded_partial/sharded_to_interleaved_partial`, slice_write RMSharded, and gtest `tests/ttnn/unit_tests/gtests/test_generic_op.cpp`. That is a **sunset list, not authorization to convert the kernel in place**.
  - **`slice_write_reader_interleaved.cpp` and `slice_write_writer_interleaved_strided.cpp`** (lent; RMInterleaved binds them).
    - **No fork exists yet.** This port creates `slice_write_reader_interleaved_metal2.cpp` and `slice_write_writer_interleaved_strided_metal2.cpp` beside the originals (rung 2) and adds the pointer comment to each original.
    - Other binder: `ttnn/cpp/ttnn/operations/experimental/quasar/slice_write/device/slice_write_rm_interleaved_program_factory.cpp`, which binds both originals by path. That is a **sunset list, not authorization**. It is why in-place conversion is off the table.
    - Do not read, bind, or copy anything from `experimental/quasar/`. Its `_metal2` files are not forks.
  - **`slice_write_writer_interleaved.cpp`** (intra-op; TiledSharded here, while RMSharded stays legacy and keeps binding the original).
    - **No fork exists yet.** This port creates `slice_write_writer_interleaved_metal2.cpp` beside it (rung 2) and adds the pointer comment to the original.
    - Other binder: slice_write RMSharded. That is a **sunset list, not authorization**; RMSharded joins the fork once its row is fixed. The quasar copy binds its own same-named private file, so it is not a binder.
    - Name the fork's bindings from the kernel's own vocabulary, not from TiledSharded's locals.
    - Keep `dst_page_offset` (RTA 9, `writer:20-21`) as a named arg even though TiledSharded passes 0 (`tiled…cpp:116-118`), because RMSharded needs it.
    - If the user instead assigns the bundled three-factory port after the sheet fix, this kernel can convert in place (rung 3). That is not this brief.
- **Indexed-collection args:**
  - **Strided writer, `get_arg_addr(9)` block** (`slice_write_writer_interleaved_strided.cpp:33-36`) → **one RTA array** of 4·`num_dims`.
    - Contents: `num_unpadded_sticks`, `num_padded_sticks`, `id_per_dim`, `rev_stride`.
    - The length is fixed per program (the rank is hashed) and is the same on every node, including zero-work cores (`rm_interleaved…cpp:113-119`, `:125-177`). The values differ per node.
    - The kernel's sub-pointers become offsets into the one array: `block[i]`, `block[num_dims + i]`, `block[2·num_dims + i]`, `block[3·num_dims + i]`.
    - Don't split it into four arrays, and don't move its core-invariant parts into a CRTA array.
  - **Writer fork, `get_arg_addr(per_dim_args_idx)` block** (index 10, `slice_write_writer_interleaved.cpp:23`, `:45-47`) → **one RTA array** of 3·`num_dims`, which is 12 because sharded inputs are rank 4 (`slice_write_device_operation.cpp:80-83`).
  - **`padding_width_ntiles`** (`writer:25-27`) → a **named** scalar, not an array element.
    - TiledSharded always supplies it (`tiled…cpp:190`), but the kernel reads it only under `UNPAD_INPUT_WIDTH` (`tiled…cpp:286-289`).
    - RMSharded never supplies it and never sets that define.
  - **Everything else is a named field:**
    - reader RTAs 1–6 (`reader:12-17`);
    - strided writer RTAs 1–8 (`strided:12-19`);
    - writer RTAs 1–9 (`writer:12-21`);
    - every CTA.
  - **Reader RTA 7 is never read.** The factory emits 8 reader RTAs (`rm_interleaved…cpp:167-175`), but the kernel reads 0–6. It has no kernel-side name, so there is nothing to declare or refresh. The audit records it as a misc anomaly for the ops team.
- **Anything else the porter needs:**
  - **The kernels are already part-modernized.** They are on Device 2.0, and #63943 already landed the Metal 2.0 kernel prep: the local `id_per_dim` copy (`writer:48-54`, `strided:37-43`), the guarded `cb_out` (`strided:78-81`), and the RMSharded address split. The port is a binding-layer change, not an idiom rewrite.
  - **Keep the pool convenience include** `ttnn/cpp/ttnn/operations/pool/device/kernels/experimental_device_api.hpp` in the forks.
    - It supplies `experimental::CB` (`:24`), and it is also the kernels' only include of `api/dataflow/noc.h` and `endpoints.h` (`:14-15`).
    - Swapping `experimental::CB` for `DataflowBuffer` does not make the include unused, because `Noc` still needs it.
  - **`tt_memmove` interop.** The reader passes `cb_in0.get_write_ptr() + l1_offset` to `tt_memmove(Noc, uint32_t, uint32_t, uint32_t)` under `LAST_DIM` (`reader:39-49`). The host sets `LAST_DIM` when `page_alignment_offset != 0` (`rm_interleaved…cpp:230-231`). `DataflowBuffer` keeps `get_write_ptr()` / `get_read_ptr()` public for this kind of helper interop and for the strided writer's local byte copy (`cb_dfb_api_whitelist.md`).
  - **Conditional `c_1` token.** The strided writer reads the CB-index CTA `cb_id_out` unconditionally (`strided:66`), and the host always emits it (`rm_interleaved…cpp:262-267`), but `c_1` exists only under `LAST_DIM_STRIDED`. In the fork, use its `dfb::` token only inside the `LAST_DIM_STRIDED` blocks (`strided:78-81`, `:88-114`, `:118-121`, `:125-140`, `:170-174`). The `#else` branch at `:141-148` is the non-strided path, which writes straight from `c_0`.
  - **Positional override.** The legacy override patches by kernel index and position: `kSliceWriteInterleaved{Reader,Writer}KernelIdx` (`rm_interleaved…cpp:26-27`), the FATAL at `:316-323`, and `GetRuntimeArgs` with an RTA-0 address special case (`:359-374`). The Metal 2.0 override returns names and bindings instead, so these have no counterpart.
  - **`DEBUG` blocks reference `dst_addr`** (`strided:22`, `writer:30`), a name that disappears with the binding. No factory defines `DEBUG`, so the blocks never compile today; carry them so that a `DEBUG` build would still compile.
  - **Defines carry over unchanged:**
    - reader `LAST_DIM` (`rm_interleaved…cpp:229-232`);
    - strided writer `LAST_DIM_STRIDED` (`:251-253`);
    - TiledSharded writer `UNPAD_INPUT_WIDTH` (`tiled…cpp:286-289`).
  - **Tests run on a single device.**
    - `tests/ttnn/unit_tests/operations/data_movement/test_slice_write.py`:
      - `test_slice_write_nd` (RMInterleaved, with a cache-hit check);
      - `test_slice_write_sharded_cache_hit` (RM and TILE parametrizations at `:163-164`; the TILE case is TiledSharded with a cache hit, and the RM case is RMSharded, which stays legacy);
      - `test_slice_write_last_dim_strided_wide_output` (RMInterleaved under `LAST_DIM_STRIDED`).
    - `tests/ttnn/unit_tests/operations/data_movement/test_slice_write_overlap.py`.
    - `tests/ttnn/nightly/unit_tests/operations/data_movement/test_slice_for_conv.py` (the conv DRAM-slicing path, all factories).
