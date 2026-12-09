# Metal 2.0 Audit Findings — `data_movement/sharded_partial/interleaved_to_sharded_partial`

- **`InterleavedToShardedPartialDeviceOperation`** (`device/interleaved_to_sharded_partial_op.{hpp,cpp}`)
  - `InterleavedToShardedPartialProgramFactory` (`device/interleaved_to_sharded_partial_program_factory.cpp`) — the only factory.

The op owns no kernels. Every kernel it runs is borrowed from `data_movement/sharded/device/kernels/`.

The sibling op `sharded_to_interleaved_partial` (same `sharded_partial/` folder) is a separate DeviceOperation with no shared factory. It shares one borrowed kernel file (`compute/eltwise_copy.cpp`) and was audited on its own (`../sharded_to_interleaved_partial/METAL2_PREPORT_AUDIT.md`, GREEN).

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial`

**Code audited at:** `63777b7017f` (`main`, 2026-12-03). Readiness sheet read fresh in this session (2026-12-03).

**Re-audit.** The previous audit (code at `3aeae7b6fc4`, 2026-11-30) was RED on the relaxation gate. Since then:

- `ee6f1615215` (#67812) fixed the DRAM-sharded output writer's arguments (previous Misc anomaly #1). The factory now appends `TensorAccessorArgs(*dst_buffer)` (`program_factory.cpp:223`), and the writer's start base is a constant 0 (`:307`).
- `26824e0dfaf` (#67987) added the output's padded shape to the cache key (`op.cpp:121-122`).
- The relaxation analysis `analyses/relaxations/data_movement_sharded_partial_interleaved_to_sharded_partial.md` landed (`2057de4d672`), and the sheet now reads `legality (see analysis)`.
- No legacy kernel the op binds changed. One `_metal2` copy changed (`reader_unary_sharded_blocks_interleaved_start_id_metal2.cpp`, now takes `tile_bytes` as a compile-time arg).

Every subject was re-checked against the current code.

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/data_movement/sharded_partial/interleaved_to_sharded_partial` |
| **Overall** | **GREEN** |
| **DOps / Factories** | `InterleavedToShardedPartialDeviceOperation` → `InterleavedToShardedPartialProgramFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | Yes |
| *Prereqs* — Cross-op escapes | Ok (all kernels borrowed; a `_metal2` copy exists beside every one) |
| *Feature Support* — overall | GREEN (no Appendix A entry fires) |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | Yes |
| *TTNN Readiness* — Concept (current) | `descriptor` |
| *TTNN Readiness* — Execution Model | `SPMD` |
| *TTNN Readiness* — Custom hash | Yes (not a gate; port leaves it intact): `device/interleaved_to_sharded_partial_op.cpp:92-123` |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | Yes (not a gate; the porter translates it): `device/interleaved_to_sharded_partial_program_factory.cpp:430-484` |
| *TTNN Readiness* — Pybind `create_descriptor` | No |
| *TTNN Readiness* — Op-owned tensors | No |
| *TTNN Readiness* — Target concept | `CustomProgramSpecFactoryConcept` |
| *Port work* — Offset base pointer | none |
| *Port work* — Tensor bindings (per binding) | `input` Case 1 · `output` clean (borrowed DFB) when L1-sharded, Case 1 when DRAM-sharded |
| *TTNN Readiness* — TensorParameter relaxation | `legality (see analysis)` (clears → doc read, validity checks pass) |
| *Port work* — TensorAccessor 3rd arg | none — no accessor passes a 3rd arg |
| *Port work* — CB endpoints | 1:1 for `c_0` / `c_16`; scratch `c_1` → dead under TILE (drop), row-major-only Scratchpad (conditional) |

## Result

**GREEN → brief issued.** Every gate clears. The previous blocker (the relaxation analysis) has landed, and the DRAM-output writer bug the last audit flagged for a pre-port fix was fixed by #67812. The port targets `CustomProgramSpecFactoryConcept`, binds the existing `_metal2` copies of all six borrowed kernels, and declares the relaxations the analysis doc specifies.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** GREEN. One sheet row (row 75): `Is able to port?` = `yes`, `Concept` = `descriptor`, `Porting Target` = `CustomProgramSpecFactoryConcept`, `Op Classification` = `PD Op (custom)`, `Known op issues` empty, `Op-owned tensors?` empty. Cross-check against the code is clean:
  - `Concept` = `descriptor`: `create_descriptor(...)` returns a `ProgramDescriptor` (`program_factory.hpp:15-16`).
  - `Custom hash` = `yes`: `compute_program_hash` at `op.cpp:92-123`. Backdoor `no`.
  - `get_dynamic_runtime_args` = `no`: no such hook on the device-op.
  - `Override runtime args method?` = `yes`: `program_factory.hpp:20-25`, body at `program_factory.cpp:430-484`.
  - `Pybind descriptor` = `no`: `interleaved_to_sharded_partial_nanobind.cpp` binds only the user-facing function.
  - `Smuggled pointer` = `no`: addresses go in as `Buffer*` (`program_factory.cpp:284`, `:298`, `:380`, `:398`).
  - Factory set: one row, one factory. Match. No invariant violated.
- **TensorParameter relaxation:** GREEN. Cell verbatim: `legality (see analysis)`. The doc exists at `analyses/relaxations/data_movement_sharded_partial_interleaved_to_sharded_partial.md`. All five of its validity checks pass against `63777b7017f`:
  1. The key holds the input's padded shape, dtype, page config and memory config fixed (`op.cpp:119-120`).
  2. The key holds the output's padded shape and whole `TensorLayout` fixed (`op.cpp:121-122`). The output comes from `compute_output_specs` (`op.cpp:86-90`), with the default alignment (`op.cpp:80-83`).
  3. No host code reads the input's logical shape or alignment, or the output's logical shape (`program_factory.cpp:51-484`; `sharded_common.cpp:17-29`).
  4. The override refreshes only addresses and `starting_idx_h` (`program_factory.cpp:441-483`).
  5. One factory. No `validate_on_program_cache_hit`, so the miss validator runs on hits (`ttnn/api/ttnn/device_operation.hpp:390-394`). It still requires TILE, a 32×32 tile and an INTERLEAVED input (`op.cpp:27-48`).
- **Device 2.0 (every kernel used):** GREEN. All six kernels the factory can bind use `DataflowBuffer`, `Noc` and `TensorAccessor`; none uses an address generator or a raw NoC call. The CB-index free calls are sanctioned: `get_tile_size(cb_id_in0)` (`reader_unary_sharded_blocks_interleaved_start_id.cpp:41`), `get_tile_size(cb_id_out)` (`writer_unary_sharded_blocks_start_id.cpp:32`), `get_local_cb_interface(cb_id_in1).fifo_page_size` (`reader_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp:68`).
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | `push_i2s_partial_cb_pair` (`program_factory.cpp:29-47`) never sets `global_circular_buffer` |
  | CBDescriptor `address_offset` (non-zero) | N/A | never set |
  | GlobalSemaphore in a compute kernel | N/A | no semaphores |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | no semaphores |
  | Fabric mux | N/A | |
  | RPCM with per-route or auto-selected links | N/A | |
  | MeshSocket | N/A | |
  | Fused CCL op signalers | N/A | |

- **CB endpoints (GATE-free):** see Port-work summary.
- **Offset base pointers:** GREEN. Every address argument is a bare `Buffer*` base: reader RTA 0 `src_buffer` (`:284`, `:380`), DRAM writer RTA 0 `dst_buffer` (`:298`, `:398`). The override writes bare bases too (`:443`, `:466`). The row-major reader's column shift rides each read as `offset_bytes` on an unshifted accessor, not as a folded base. The op is not in the triage tables, and the scan agrees.
- **TensorParameter analysis (Case 2):** GREEN — no Case 2 binding.
- **TensorAccessor 3rd argument:** N/A — no accessor in the op passes a 3rd argument.

## Port-work summary  *(mirrors the brief)*

- **Tensor bindings:**
  - `input` — **Case 1**. `Buffer*` at reader RTA 0 + `TensorAccessorArgs(*src_buffer)` CTAs (`:193` TILE, `:200` RM) → `TensorAccessor(src_args, src_addr)`.
  - `output`, L1-sharded — **clean** (borrowed DFB): the output CB is backed by `dst_buffer` when `!dst_is_dram` (`:159-166`). The writer (`writer_unary_sharded.cpp`) only `wait_front`/`pop_front`s it.
  - `output`, DRAM-sharded — **Case 1**. `Buffer*` at writer RTA 0 + `TensorAccessorArgs(*dst_buffer)` (`:223`) → `TensorAccessor(dst_args, dst_addr)`.
- **TensorParameter relaxation** (from the analysis doc): `input` → `{.match_padded_shape_only = true, .relax_tensor_layout_alignment = true}`; `output` → `{.match_padded_shape_only = true}`. Unconditional.
- **TensorAccessor 3rd arg:** none.
- **CB endpoints:**
  - `c_0`, no format change (it is the output CB): reader PRODUCER, writer CONSUMER → 1:1. Borrowed from the output when L1-sharded.
  - `c_0`, format change (plain input CB, `:143-155`): reader PRODUCER, compute CONSUMER → 1:1. `c_16` (output CB): compute PRODUCER, writer CONSUMER → 1:1, borrowed from the output when L1-sharded.
  - `c_1` scratch → **dead under TILE, live under row-major**. It is allocated when `(src DRAM && input_unit_size % dram_alignment != 0) || Blackhole || Quasar` (`:171-184`). Under **TILE** no kernel references index 1: the TILE reader's CTAs are `{input_cb_index, num_cores, accessor}` (`:192-193`), the writer's are `{out_cb_index, accessor}` (`:212`, `:223`), and the compute kernel names only `c_0`/`c_16`. So it is allocated but unused on BH/Quasar, and not allocated on WH (tile sizes are multiples of 32). Under **row-major** only the reader touches it (`reader_unary_stick_layout_…:67`, `:84`). The `_metal2` copy of that reader takes it as a **Scratchpad** (`scratch::scratch`), not a DFB. So: no spec under TILE; a `ScratchpadSpec` bound to the row-major reader, under the legacy allocation condition, sized `num_trids * scratch_cb_page_size`. Row-major cannot be reached today (validate forces TILE, `op.cpp:27`).

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all six kernels are borrowed from `data_movement/sharded/device/kernels/`, and each has a `_metal2` copy beside it, already bound by the ported `data_movement/sharded/interleaved_to_sharded`. Rung 1 (reuse) for all six. Fit, checked kernel by kernel:
  - `reader_unary_sharded_blocks_interleaved_start_id_metal2.cpp` — same algorithm. Adds a `tile_bytes` compile-time arg in place of the device-side `get_tile_size(cb_id_in0)`. The value is the tile size of the CB it fills: `input_unit_size` when converting formats, `output_unit_size` otherwise (equal when not converting). The non-partial port passes the same expression.
  - `writer_unary_sharded_blocks_start_id_metal2.cpp` — same algorithm. Reads the tile size as `dfb_out.get_entry_size()` instead of `get_tile_size(cb_id_out)`; the copy's comment states they are byte-identical on WH/BH.
  - `writer_unary_sharded_metal2.cpp` — identical apart from the binding.
  - `compute/eltwise_copy_metal2.cpp` — a hand-written per-tile copy loop in place of `compute_kernel_lib::copy` with per-tile wait/pop/reserve/push and format reconfig disabled. Same sequence of operations.
  - `reader_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp` (row-major, unreachable) — scratch CB becomes a Scratchpad (above); legacy RTA 1 `num_units_per_row` (never read) has no counterpart. It also has an optional `I2S_BANK_RUNS` path. This op must not set that define: the partial factory has no bank-runs mode.
  - `writer_unary_sharded_stick_layout_start_id_metal2.cpp` (row-major, unreachable) — identical apart from the binding.
  - Sunset list (other legacy binders, **not** authorization): the four `*_start_id` kernels are also bound by `tests/tt_metal/tt_metal/data_movement/interleaved_to_sharded_hardcoded/test_interleaved_to_sharded_hardcoded.cpp`. `compute/eltwise_copy.cpp` is also bound by `sharded_to_interleaved_partial`. `writer_unary_sharded.cpp` has no other legacy binder.
- **Indexed-collection args:** none. The variable-length `extend_sharding_run_time_args` tail the previous audit noted is gone since #67812.
- **Anything else:**
  - **The override owns every binding.** The legacy override (`:430-484`) writes reader RTA 0 (input address), reader RTA 7 (`starting_idx_h`), DRAM-writer RTA 0 (output address) and the L1 output CB address. Translated: `tensor_args` carries `input` and `output` on every hit; `runtime_arg_values` carries the reader's `start_id_base` on every core of `shard_spec.grid`; nothing else. The DRAM writer's `start_id_base` stays at its cache-miss value of 0, as it does today.
  - Row-major branches (`:111-132`, `:198-205`, `:218-222`, `:319-415`) cannot be reached (TILE forced at `op.cpp:27`) but must be carried.

## Team-only

- **Out-of-directory coupling & donor shape:** ✓ clean.
  - Function-call escapes: kernels include only `tt_metal` API headers (`api/dataflow/*`, `api/tensor/noc_traits.h`, `api/compute/*`) and the kernel library `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp` (compute only, over `DataflowBuffer`s) ✓. `tensix_types.h` (TILE reader) is firmware, class 1.
  - Borrowed kernel files (all owned by `data_movement/sharded`, in-family):

    | Kernel | Path used | `_metal2` copy | Other legacy binders |
    |---|---|---|---|
    | `dataflow/reader_unary_sharded_blocks_interleaved_start_id.cpp` | TILE | yes | hardcoded gtest |
    | `dataflow/reader_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp` | RM (unreachable) | yes | hardcoded gtest |
    | `dataflow/writer_unary_sharded_blocks_start_id.cpp` | TILE, DRAM out | yes | hardcoded gtest |
    | `dataflow/writer_unary_sharded_stick_layout_start_id.cpp` | RM, DRAM out (unreachable) | yes | hardcoded gtest |
    | `dataflow/writer_unary_sharded.cpp` | L1 out | yes | none |
    | `compute/eltwise_copy.cpp` | format change | yes | `sharded_to_interleaved_partial` |

  - Who borrows from this op: nobody.
- **Relaxation candidates:** superseded by the checked-in analysis doc.
- **TTNN factory analysis:** concept `descriptor`; op-owned tensors none; SPMD; no pybound `create_descriptor`; custom hash `op.cpp:92-123`; no `get_dynamic_runtime_args`; `override_runtime_arguments` `program_factory.cpp:430-484`; target `CustomProgramSpecFactoryConcept`.

## Misc anomalies

1. **DRAM-sharded output with an input over-padded in width (unverified).** For the DRAM writer, `output_width_tiles` is `num_units_offset`, the *input's* padded width in tiles (`program_factory.cpp:100-101`, `:303`), and its start offset counts in input-width units (`:304`, `:314-318`). Since #64757 the output's width is the input's *logical* width. So when an input is stored wider than its tile rounding (for example logical 32, padded 64), the output is narrower than the width the writer strides by. The L1 path is covered by `test_interleaved_to_sharded_partial_width_overpadded_input_gets_own_program`. The DRAM path is reachable only through a direct `ttnn::prim` call (the public API always asks for L1). It was not run, so whether it mis-addresses is unconfirmed. Ops team, not the port.
2. **Row-major path is unreachable.** Validate forces TILE (`op.cpp:27`). The RM reader's RTA 1 `num_units_per_row` (`program_factory.cpp:381`) is never read by its kernel.
3. **`keep_l1_aligned = false` is a constant** (`program_factory.cpp:54`), so the branches at `:127-131` and `:171` that test it are fixed.
4. **Scratch CB `c_1` is allocated but unused under TILE on Blackhole/Quasar** (`program_factory.cpp:171-184`), wasting `4 × align(tile_size + 64, 64)` bytes of L1 per core. The port drops it (dead-CB rule).
5. **`grid_size` is in the key but the factory never reads it** (`op.cpp:114`). The factory uses `shard_spec.grid`; `grid_size` is only checked in validate (`op.cpp:55-58`).

## Recipe notes

- The previous audit's recipe note (no gate for "host and kernel disagree on an argument layout") still stands. It is moot for this op now that #67812 fixed the case that prompted it.
- `CB endpoints` assumes a live CB becomes a DFB. Here the existing `_metal2` copy turns a single-toucher scratch CB into a `Scratchpad`, so the disposition is "Scratchpad, conditional", which the subject's vocabulary does not name. Recorded in plain words above.
