# Metal 2.0 Port Brief — `data_movement/non_zero_indices`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Gates cleared:** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial` *(carry this line into the port report's Provenance section)*

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`). Carry them forward:

- **Current concept:** `descriptor` — `NonZeroIndicesProgramFactory::create_descriptor` (`device/non_zero_indices_program_factory.cpp:78`), the op's only factory.
- **Op-owned tensors:** none.
- **Target concept:** `ProgramSpecFactoryConcept`. No `override_runtime_arguments` to translate. Single core `{0,0}`.
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` that is neither `none` nor an analysis pointer · `get_dynamic_runtime_args`. (Also absent, though not gates: custom hash, `override_runtime_arguments`, pybound `create_descriptor`.)

## Construct — to do

**Tensor bindings** (per binding). Today all three arrive as `Buffer*` runtime args 0-2 (`program_factory.cpp:169-171`):

- `input` — **Case 1** → `TensorParameter` / `TensorBinding`; kernel builds `TensorAccessor(tensor::<name>)` in place of `TensorAccessor(src0_args, input_addr, …)` at `non_zero_indices_sc_reader.cpp:59` (ROW_MAJOR) and `:145` (TILE). The `s0.get_noc_addr(page_id)` call at `:78` stays an accessor call.
- `out_num_indices` — **Case 1** → kernel `:24` `TensorAccessor(dst0_args, output_addr_0)`.
- `out_indices` — **Case 1** → kernel `:25` `TensorAccessor(dst1_args, output_addr_1, …)`.

The three `TensorAccessorArgs(...).append_to(compile_time_args)` calls (`program_factory.cpp:151-153`) and the kernel's `TensorAccessorArgs<3>()` chain (`:20-22`) go away with the bindings.

**TensorParameter relaxation:** `none`.

**TensorAccessor 3rd arg:** drop it at `non_zero_indices_sc_reader.cpp:25`, `:59`, `:145`. Each passes the buffer's own `aligned_page_size()`, which is what the binding supplies anyway (Class 2). Do **not** drop the runtime args that fed them: `aligned_output_bytes` (RTA 3) is the write size at `:250`, `aligned_page_size` (RM RTA 6) is the interleaved read size at `:82`, and `tile_page_size` (TILE RTA 10) is the read size at `:175`. Ignore the 3rd-arg triage doc's "Special" entry for this op — it predates #47148.

**CB endpoints:** self-loop all three (one toucher each — the reader — in both the ROW_MAJOR and TILE variants):

- CB 0 `input_cb` (`program_factory.cpp:103`)
- CB 1 `output_cb_0` (`program_factory.cpp:114`)
- CB 2 `output_cb_1` (`program_factory.cpp:125`)

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** none. `non_zero_indices_sc_reader.cpp` is owned by this op and bound only by this factory; no `_metal2` sibling exists. Convert it in place. Ignore any copies under `ttnn/cpp/ttnn/operations/experimental/quasar/` if you come across them.
- **Indexed-collection args:** none — every RTA and CTA is at a fixed index; name them all.
- **The RTA list depends on the `INPUT_IS_TILE` define** (`program_factory.cpp:137`). RTAs 0-3 are shared; 4-9 on the ROW_MAJOR path (`total_rows`, `elements_per_page`, `aligned_page_size`, `shards_per_row`, `logical_N`, `logical_H`; kernel `:43-52`) and 4-10 on the TILE path (`B`, `N`, `logical_H`, `logical_C`, `num_tile_rows`, `num_tile_cols`, `tile_page_size`; kernel `:137-143`) mean different things. The named-arg schema must follow the define (built from `compute_geometry`, `program_factory.cpp:25-74`).
- **`pop_front` without a matching `wait_front`** on `input_cb` (kernel `:122`, `:228`) — fine on a self-loop; leave it.
- **Kernel is already fully Device 2.0** (`Noc`, `CircularBuffer` objects, `use<CircularBuffer::AddrSelector::WRITE_PTR>`), so the port is a binding-layer change: CB → DFB objects, `tensor::` / `dfb::` tokens, named args.
