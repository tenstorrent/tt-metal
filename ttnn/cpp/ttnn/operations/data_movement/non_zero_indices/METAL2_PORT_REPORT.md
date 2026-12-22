# Metal 2.0 Port Report — `data_movement/non_zero_indices`

## Outcome

**PORTED** — `NonZeroIndicesProgramFactory` (the op's only factory) and its one kernel. Build green (`./build_metal.sh --build-tests`); 92/92 tests pass, 0 skipped, on one Wormhole B0 device with `TT_METAL_WATCHER=10` and `validate_program_args = True` (checked).

Test set (confirmed with the invoker):
- `tests/ttnn/unit_tests/operations/data_movement/test_non_zero_indices.py` — row-major and tile; interleaved; height / width / block sharded, row- and column-major shard orientation, uneven shards.
- `tests/tt_eager/python_api_testing/unit_testing/misc/test_non_zero.py`
- `tests/ttnn/docs_examples/test_data_movement_examples.py::test_nonzero`

Not run: the sweep `tests/sweep_framework/sweeps/data_movement/nonzero/nonzero.py`. No C++ gtests cover this op.

## Provenance

- **Recipe docs (this port):** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial`
- **Audit docs (inherited):** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial`

## TTNN ProgramFactory

- **Concept realized:** `ProgramSpecFactoryConcept` (matches the audit). `NonZeroIndicesProgramFactory::create_descriptor` → `create_program_artifacts` (`device/non_zero_indices_program_factory.cpp`).
- **Custom hash:** none; default hash unchanged.
- **Pybind entry points removed:** none (only `ttnn::nonzero` is bound).
- **Device-op-class edits:** none. `non_zero_indices_device_operation.{hpp,cpp}` are byte-identical.
- **Open items:** none.

## Handoff points

none — no capitulation, no out-of-op call sites, no kernel-lib or framework gaps hit.

## Successes

_(notes captured during the port)_

- The brief's warning that the RTA list depends on `INPUT_IS_TILE` drove the host design directly: `compute_geometry` now returns `(name, value)` pairs, and the runtime-arg schema is built from the same list, so the RM and TILE schemas cannot drift from the values.
- The brief's 3rd-arg guidance ("drop the 3rd arg, keep the RTAs that fed it") was exactly right: `aligned_output_bytes`, `aligned_page_size` and `tile_page_size` are still transfer sizes in the kernel.
- Self-audit sweeps, each with its denominator: guard census — no differences over 10 files; `.md` citations — 0 hits over 3 changed code files; `CircularBuffer` / `CBDescriptor` / `TensorAccessorArgs` / `Buffer*` / `emplace_runtime_args` / `get_arg_val` / `get_compile_time_arg_val` — 0 hits over 10 files; `cb` names — 5 hits, all in the off-limits `validate_on_program_cache_miss` (see Open items); no `tt_metal/` file in the diff (the dirty `tt_metal/third_party/umd` submodule pre-dates the port and is not committed).
- `hw_config`: legacy `ReaderConfigDescriptor{}` resolves to the reader default (RISCV_1 / NOC_0 / dedicated), so `create_reader_datamovement_config()`. `opt_level`: no legacy setting on a DM kernel → `O2`, which is Metal 2.0's default; no compute kernel, so nothing to add.

## Friction

_(notes captured during the port)_

- **Gap — `use<AddrSelector::WRITE_PTR>` as a NoC *source*.** Kernel `:242`, `:248` (pre-port numbering) wrote out of the CB using its *write* pointer as the source. The recipe (kernel-side whitelist rule 1, the pointer-selection-wrapper note) covers `use<READ_PTR>` as a source (drop it) and `use<READ_PTR>` as a multicast destination (`read_ptr_view`), but not WRITE_PTR as a source. `dataflow_buffer.h` has no write-pointer source view: a bare `DataflowBuffer` as a source uses `get_noc_read_addr()` (`tt_metal/hw/inc/api/dataflow/dataflow_buffer.h` `noc_traits_t<DataflowBuffer>::src_addr`). I dropped the wrapper after checking the two pointers are equal at both sites on Gen1: `setup_local_cb_read_write_interfaces` sets `fifo_rd_ptr = fifo_wr_ptr = fifo_addr` each launch (`tt_metal/hw/inc/internal/circular_buffer_init.h:55,58`), `reserve_back` moves neither, and neither DFB is pushed or popped before its write. A short comment at each site records why. Suggest the recipe add this case, and say whether a `write_ptr_view` source is wanted for the general case (where the two pointers can differ).
- **Gap — `TensorAccessorArgs::is_sharded` read as a `constexpr`.** Kernel `:57` (pre-port) used `src0_args.is_sharded` to pick the sharded vs interleaved read path. With the args object gone, the recipe doesn't say what replaces it. I used `!decltype(s0)::DSpec::is_interleaved` (the accessor's `IsInterleaved` template parameter is defined as `!is_sharded`), which ported `permute` kernels already use; this moved the `s0` construction one line up. `tensor::input.args.is_sharded` (via `TensorBindingToken::args`) also exists but has no precedent on `main`. Suggest a one-line recipe note.

## Open items for downstream

- **Shared kernel touches:** none. The kernel is owned and bound only by this factory; converted in place.
- **DM self-loops (Quasar uplift):** all three DFBs (`input`, `output_0`, `output_1`) are DM self-loops on `reader`. Fine on Gen1; Gen2 rejects DM self-loops. `output_0` and `output_1` are never drained (single-ended), and `input` is fill-then-read on one RISC — candidates for `ScratchpadSpec` in the uplift, as was done for `fill_rm`.
- **Stale "CB" wording outside the port's scope.** `device/non_zero_indices_device_operation.cpp:53,55,58,61,64` still say "CB" (`indices_cb_bytes`, comments) in `validate_on_program_cache_miss`. That file is off-limits to the port; rename in a later cleanup.
- **Host reads through `ttnn::Tensor`.** `compute_geometry` and the factory body still read `input.mesh_buffer()`, `logical_shape()`, `dtype()` etc. through `ttnn::Tensor` rather than the extracted `MeshTensor`. Left as-is per the TTNN factory doc; a later pass can switch them.
- **Carried from the audit (not touched):** the 32-bit wrap in the L1 size check (`device_operation.cpp:57`, `:78`), the two-entry output DFBs where one entry is used (halves the largest supported input), and the likely-always-zero `input_l1_offset` (kernel sharded RM path). All preserved byte-for-byte.
- **Page size now comes from the tensor's description, not its buffer.** The `input` binding takes its page spacing from the tensor's `TensorSpec`; the legacy 3rd argument used `mesh_buffer().aligned_page_size()`. They are the same computation for every tensor this op's tests build. They could only differ for a sharded view tensor whose buffer was not built from its own spec, which the core tensor code says ops reject; I did not find where `nonzero` does so. This is how every Metal 2.0 tensor binding works, not something specific to this port (raised by the adversarial review).
