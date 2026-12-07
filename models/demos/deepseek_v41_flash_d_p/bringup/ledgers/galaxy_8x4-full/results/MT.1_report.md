# MT.1 (fix 1): self-contained model PR maintenance

Gate: `gate MT.1 --check` PASS (all 5 units; first run: determinism, chunk8192_reference, packed_fast_tier passed, the
shared no_rebuild + served_isolation process was refused because the resident runner restart died at 0 s, F286; the
second run, runner up, passed both; determinism_max_abs_diff 0, program_builds_after_warmup_* 0, top5_overlap 1.0).

## 1. Events binding
- `mesh_event_wait_handle` + `mesh_event_synchronize_c`: from `ttnn/cpp/ttnn-nanobind/events.cpp` into
  `ttnn/ttnn/bringup/ds41/namespace_nanobind.cpp` (`bind_event_helpers`), Python `ttnn.bringup.ds41.mesh_event_wait_handle`.
- `events.cpp` = origin/main (`git diff origin/main -- ttnn/cpp/ttnn-nanobind/events.cpp`: empty; main had not changed it
  since the merge base d8954a394ca).
- Callers: `tt/ids_read.py` (PendingIds), docstrings in `tt/engram_host_cpp.py`, `tt/settings.py`. engram_host.cpp unchanged.
- No other core change (NON-MODEL CHANGE: none; events.cpp only returns to main's content).

## 2. kernel_lib copies (ttnn/ttnn/bringup/ds41/common/kernel_lib/, README.md there)
Namespaces `ds41_compute_kernel_lib` / `ds41_dataflow_kernel_lib`, each with a using-directive to main's namespace for
the shared helpers (DS41-555).

Functions / types copied (the branch's content, 2026-12-07):
- reduce_helpers_compute.hpp/.inl: `reduce` (the DFB form and the id-only form), its enums / config types
  (ReduceDataFormatReconfigMode, ReduceInputPolicy, ReduceAlgorithm, ReduceWithinTile, AccumulateReloadMode,
  ReduceInputMemoryLayout, ReduceInputBlockShape, ReducePartialScaler, AccumulationConfig, Accumulate, the type traits),
  its detail (sfpu_reduce_{max,min,sum}_fold_*, sfpu_reduce_fold_init, sfpu_copy_and_fold, sfpu_is_first_tile,
  reduce_post_mul_tile, dfb_unpacks_to_dest, reduce_accumulate_via_add, reconfig_input / reconfig_output, the policy
  predicates, reduce_init_short_with_dt, get_dst_index, reload_accumulator_if_needed, assert_input_dfb_size,
  assert_output_dfb_size). Not copied: `reduce_mean` (no ds41 caller).
- common_types.hpp: NoAccumulation, NoOp (branch-only file; main has them inside reduce_helpers_compute.hpp).
- tilize_helpers.hpp/.inl: `tilize` (both forms), tilize_config (InitUninitMode, WaitMode,
  ReconfigureRegisterDatatypeMode, Fp32Mode, RemapMode), its detail (is_fp32_input/output_format,
  has_unpack_to_dest_fp32, can_use_fast_tilize, ...).
- mcast device: mcast/kernel/mcast_args.hpp/.inl (McastArgs, McastArgsImpl, InactiveSenderPipe / receiver sentinels),
  pipes/pipe_common.hpp (SourceL1Guard, wait_write_sources_read), chain_pipe.hpp/.inl (ChainLink, ChainSenderPipe,
  ChainReceiverPipe), mcast_pipe.hpp/.inl (SenderPipe, ReceiverPipe). mcast_args.inl is identical to main's but
  defines members of the copied McastArgsImpl, so it moves with it.

Includes switched (and the names qualified with the copy's namespace):
| File | From | To |
|---|---|---|
| indexer_score/device/kernels/compute_indexer_score.cpp | kernel_lib/reduce_helpers_compute.hpp | ds41 copy (`ds41_compute_kernel_lib::reduce`) |
| rms_norm/kernels/rms_norm_ttnn_compute.cpp | kernel_lib/reduce_helpers_compute.hpp, tilize_helpers.hpp | ds41 copies (`namespace ckl = ds41_compute_kernel_lib`) |
| rms_norm/kernels/rms_norm_ttnn_reader.cpp, rms_norm_ttnn_writer.cpp | kernel_lib/mcast/kernel/mcast_args.hpp | ds41 copy (`ds41_dataflow_kernel_lib::McastArgs`) |
| sparse_sdpa/device/kernels/compute/sparse_sdpa_compute.cpp | kernel_lib/tilize_helpers.hpp | ds41 copy |
| embedding/device/kernels/compute/tilize_chunked.cpp | kernel_lib/tilize_helpers.hpp | ds41 copy |
| rotary_embedding_indexed/device/kernels/chain/compute_rope_chain.cpp | kernel_lib/tilize_helpers.hpp | ds41 copy |
| moe_block/moe_tail/.../owner_tilize_add_compute.cpp, worker_tilize_add_compute.cpp | kernel_lib/tilize_helpers.hpp | ds41 copy |
| moe_block/moe_head/.../shared_expert_row_dataflow.cpp | kernel_lib/mcast/kernel/mcast_args.hpp | ds41 copy (`using ds41_dataflow_kernel_lib::McastArgs;`) |

Kept shared, with the evidence (the brief listed them; copying them would duplicate code identical to main):
- reduce_helpers_dataflow.hpp/.inl: `git diff origin/main HEAD` shows only additions (prepare_reduce_mask,
  fill_each_face_col0_partial, prepare_partial_reduce_scalers, calculate_and_prepare_partial_reduce_scalers); the ds41
  kernels (indexer_score reader, rms_norm reader / split_reader, sparse_sdpa writer) call only
  calculate_and_prepare_reduce_scaler / prepare_reduce_scaler, unchanged.
- tilize_helpers_dataflow.hpp/.inl: no ds41 file includes it (rms_norm_sticks_local.hpp is rms_norm's own copy).
- mcast/host/mcast.hpp (+ mcast.cpp, mcast_impl, adapters; compiled into ttnn, used by rms_norm, mhc_pre, moe_head host
  code): main changed it since the merge base only to add a defaulted `observers` span to
  `Mcast::attach(ProgramDescriptor&, ...)` (empty in every ds41 call: mcast_wire.hpp extract) and its observer checks;
  mcast_impl.cpp and mcast_protocol are identical, so main's host writes the wire the copied device pipes read. A copy
  would put ~1.3k lines of host code into the ds41 build for no behaviour difference. Owner's call if wanted.

## Bytes identical
- Kernel binaries: every ds41 kernel variant the gate recompiled (built/tt-metal-cache721253017192913126/kernels, ELFs
  newer than the build) vs the pre-change ELFs of the same variant (snapshot before the run): the loaded image
  (`objcopy -O binary` + the LOAD program headers) is identical for all of them; the ELF files differ only in symbols
  (the namespace is in the mangled names).

```
rms_norm_ttnn_compute: recompiled_same=6 diff=0 new_variant=0
rms_norm_ttnn_reader: recompiled_same=2 diff=0 new_variant=0
rms_norm_ttnn_writer: recompiled_same=2 diff=0 new_variant=0
compute_indexer_score: recompiled_same=39 diff=0 new_variant=0
shared_expert_row_dataflow: recompiled_same=3 diff=0 new_variant=0
sparse_sdpa_compute: recompiled_same=6 diff=0 new_variant=0
compute_rope_chain: recompiled_same=9 diff=0 new_variant=0
tilize_chunked: recompiled_same=0 diff=0 new_variant=0
owner_tilize_add_compute: recompiled_same=3 diff=0 new_variant=0
worker_tilize_add_compute: recompiled_same=0 diff=0 new_variant=0
```
  tilize_chunked (ds41.embedding) and worker_tilize_add_compute are not built by the gate's configurations (no cached
  variant before or after); their change is the same include + qualification as owner_tilize_add_compute /
  compute_rope_chain, which compiled to identical bytes.
- Gate outputs: determinism_max_abs_diff 0; every err_layer / final_hidden / top5 within limits.

## Include closure (every kernel_lib file a ds41 source reaches; same / DIFF vs origin/main)
```
same ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp
same ttnn/cpp/ttnn/kernel_lib/dfb_helpers_compute.hpp
same ttnn/cpp/ttnn/kernel_lib/dfb_helpers_compute.inl
same ttnn/cpp/ttnn/kernel_lib/dfb_helpers_dataflow.hpp
same ttnn/cpp/ttnn/kernel_lib/dfb_helpers_dataflow.inl
same ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp
same ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp
same ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.inl
same ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp
same ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.inl
same ttnn/cpp/ttnn/kernel_lib/eltwise/core/chain.inl
same ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp
same ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.inl
same ttnn/cpp/ttnn/kernel_lib/eltwise/ternary/ternary.hpp
same ttnn/cpp/ttnn/kernel_lib/eltwise/ternary/ternary.inl
same ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp
same ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.inl
same ttnn/cpp/ttnn/kernel_lib/id_only_helpers.hpp
same ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp
DIFF ttnn/cpp/ttnn/kernel_lib/mcast/host/mcast.hpp <- ttnn/ttnn/bringup/ds41/mhc_pre/device/mcast_wire.hpp
same ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_semaphore.hpp
same ttnn/cpp/ttnn/kernel_lib/mcast/mcast_protocol.hpp
same ttnn/cpp/ttnn/kernel_lib/mcast/mcast_protocol.inl
same ttnn/cpp/ttnn/kernel_lib/reduce_helpers_common.hpp
DIFF ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp <- ttnn/ttnn/bringup/ds41/sparse_sdpa/device/kernels/dataflow/sparse_sdpa_writer.cpp
DIFF ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.inl <- ttnn/ttnn/bringup/ds41/sparse_sdpa/device/kernels/dataflow/sparse_sdpa_writer.cpp
same ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp
same ttnn/cpp/ttnn/kernel_lib/untilize_helpers.inl
```
(script: a transitive walk of the quoted #includes from ttnn/ttnn/bringup/ds41; the two DIFF entries are the shared
files above.)
