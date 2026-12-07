# Metal 2.0 Port Brief — `data_movement/sharded_partial/interleaved_to_sharded_partial`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Gates cleared:** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial` *(carry this line into the port report's Provenance section)*

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`). Carry them forward:

- **Current concept:** `descriptor` (`device/interleaved_to_sharded_partial_program_factory.hpp:15-16`)
- **Op-owned tensors:** none
- **Target concept:** `CustomProgramSpecFactoryConcept`; translate `override_runtime_arguments` at `device/interleaved_to_sharded_partial_program_factory.cpp:430-484` into a `ProgramRunArgs`-returning override.
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` that is neither `none` nor an analysis pointer · `get_dynamic_runtime_args`.
- **Custom hash** at `device/interleaved_to_sharded_partial_op.cpp:92-123`: leave it exactly as it is.

## Construct — to do

**Tensor bindings** (per binding):

- `input` — **Case 1** (via `TensorAccessor`) → `TensorParameter` / `TensorBinding`; the reader uses `TensorAccessor(tensor::src)`. The legacy `Buffer*` RTA 0 and `TensorAccessorArgs(*src_buffer)` CTAs (`program_factory.cpp:193`, `:200`) go away.
- `output` — **clean** when L1-sharded: the output DFB is `borrowed_from` the output `TensorParameter` (legacy `cb.buffer = dst_buffer`, `:159-166`). **Case 1** when DRAM-sharded: the writer uses `TensorAccessor(tensor::dst)`; the legacy `Buffer*` RTA 0 and `TensorAccessorArgs(*dst_buffer)` (`:223`) go away.

**TensorParameter relaxation:** `legality (see analysis)` → `analyses/relaxations/data_movement_sharded_partial_interleaved_to_sharded_partial.md`. Run its validity checks before applying (all passed at audit time). Unconditional:

- `input` → `.relaxations = {.match_padded_shape_only = true, .relax_tensor_layout_alignment = true}`
- `output` → `.relaxations = {.match_padded_shape_only = true}`

**TensorAccessor 3rd arg:** none.

**CB endpoints:**

- `c_0` without a format change (it is the output DFB): reader PRODUCER, writer CONSUMER. `borrowed_from` the output when L1-sharded.
- With a format change: `c_0` (input DFB, `:143-155`) reader PRODUCER, compute CONSUMER; `c_16` (output DFB) compute PRODUCER, writer CONSUMER, `borrowed_from` the output when L1-sharded.
- `c_1` scratch (`:171-184`): **dead under TILE** — no kernel on the TILE path references it. Drop it there and record the drop with `file:line` in the report (a dead CB has no behaviour, so removing it changes none; it frees L1 on BH/Quasar). **Live under row-major**: the `_metal2` row-major reader takes it as a Scratchpad (`scratch::scratch`), so declare a `ScratchpadSpec` bound to that reader only, under the legacy allocation condition `(src DRAM && input_unit_size % dram_alignment != 0) || Blackhole || Quasar`, sized `num_trids * align(input_unit_size + dram_alignment, dram_alignment)` (the copy derives its page size as `size / num_trids`). Do **not** drop it on the row-major path. Row-major is unreachable today (validate forces TILE, `op.cpp:27`) but must be carried.

**Override translation** (`:430-484`). Mirror exactly what it writes, no more:

- `tensor_args`: `input` and `output`, on every hit (legacy writes the input address into reader RTA 0, and the output address into DRAM-writer RTA 0 or the L1 output CB).
- `runtime_arg_values`: the reader's `start_id_base` (legacy RTA 7, `starting_idx_h` from `calculate_starting_idx_h`) on every core of `shard_spec.grid`.
- Nothing else. The DRAM writer's `start_id_base` (constant 0, `:307`) is not refreshed today; don't add it.

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all six borrowed kernels already have a `_metal2` copy beside the original in `ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/` — bind them, don't re-fork (rung 1). The ported `data_movement/sharded/interleaved_to_sharded` factory binds the same copies and shows the names they expect.
  - `dataflow/reader_unary_sharded_blocks_interleaved_start_id_metal2.cpp` — needs a `tile_bytes` compile-time arg: `convert_df ? input_unit_size : output_unit_size`.
  - `dataflow/writer_unary_sharded_blocks_start_id_metal2.cpp` — reads the tile size via `dfb_out.get_entry_size()`; byte-identical to legacy on WH/BH.
  - `dataflow/writer_unary_sharded_metal2.cpp` — binding change only.
  - `compute/eltwise_copy_metal2.cpp` — hand-written per-tile loop instead of `compute_kernel_lib::copy`; same operation order.
  - `dataflow/reader_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp` (row-major) — scratch is a Scratchpad (above). **Do not define `I2S_BANK_RUNS`**: this op has no bank-runs mode. Legacy RTA 1 `num_units_per_row` was never read and has no counterpart.
  - `dataflow/writer_unary_sharded_stick_layout_start_id_metal2.cpp` (row-major) — binding change only.
  - Other legacy binders — **sunset list, not authorization to convert the kernels in place**: `tests/tt_metal/tt_metal/data_movement/interleaved_to_sharded_hardcoded/test_interleaved_to_sharded_hardcoded.cpp` (the four `*_start_id` kernels); `sharded_to_interleaved_partial` (`compute/eltwise_copy.cpp`).
  - Ignore any copies under `experimental/quasar/`.
- **Indexed-collection args:** none.
- **Verification:** run with `TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'`. The cache-reuse tests in `tests/tt_eager/python_api_testing/unit_testing/misc/test_sharded.py` (`test_interleaved_to_sharded_partial_program_cache_reuse`, `…_same_padded_shape_different_alignment`, `…_width_overpadded_input_gets_own_program`) exercise the relaxations and the override. `tests/ttnn/unit_tests/gtests/test_interleaved_to_sharded_partial_dram_output.cpp` covers the DRAM-sharded output path.
