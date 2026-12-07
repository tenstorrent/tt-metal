# ds41/common/kernel_lib: the ds41 forks' own copies of kernel_lib pieces that differ from main

MT.1 (owner 2026-12-07, self-contained model PR): the ds41 device kernels must not depend on `ttnn/cpp/ttnn/kernel_lib`
content that differs from main. Each file here is the model_bringup branch's `kernel_lib` file at 2026-12-07, in its
own namespace (`ds41_compute_kernel_lib`, `ds41_dataflow_kernel_lib`) so it never collides with main's; the code and
its calls are unchanged, so the kernels' bytes are unchanged. Each copy's namespace sees main's `compute_kernel_lib` /
`dataflow_kernel_lib` through a using-directive (the shared headers identical to main: dest_helpers, dfb_helpers,
id_only_helpers, reduce_helpers_common, untilize_helpers, eltwise/, mcast_protocol, mcast_semaphore); a name the copy
declares hides main's.

| Copy | From kernel_lib | What differs from main | Used by |
|---|---|---|---|
| `reduce_helpers_compute.hpp/.inl`, `common_types.hpp` | same names | the branch's reduce() (ReduceAlgorithm Auto / AccumulateViaAdd, ReduceWithinTile, ReducePartialScaler, Accumulate); `reduce_mean` not copied (no ds41 caller) | indexer_score (compute_indexer_score.cpp), rms_norm (rms_norm_ttnn_compute.cpp) |
| `tilize_helpers.hpp/.inl` | same names | the branch's fp32 Lossless / fast-tilize static_asserts | embedding, moe_block (moe_tail owner / worker tilize_add), rms_norm, rotary_embedding_indexed, sparse_sdpa |
| `mcast/kernel/mcast_args.hpp/.inl`, `mcast/kernel/pipes/*` | `mcast/kernel/...` | main added fixed-sender observers (`observe_signal`, a `value` on send, the sender's flag held after a send, `value_landed`); the branch's pipes have none of it | rms_norm (reader / writer), moe_block (moe_head shared_expert_row_dataflow.cpp) |

Shared, not copied (the ds41 code uses only what is identical on main):
- `reduce_helpers_dataflow.hpp/.inl`: the branch only adds functions (`prepare_reduce_mask`,
  `prepare_partial_reduce_scalers`, ...); the ds41 kernels call `calculate_and_prepare_reduce_scaler` /
  `prepare_reduce_scaler`, identical on main.
- `tilize_helpers_dataflow.hpp/.inl`: no ds41 kernel includes it (rms_norm's `rms_norm_sticks_local.hpp` is its own
  copy of the part it used).
- `mcast/host/mcast.hpp` (host, compiled into ttnn): main only adds a defaulted `observers` argument to
  `Mcast::attach(ProgramDescriptor&, ...)`, empty for every ds41 call; the wire it writes (mcast_impl.cpp, the
  protocol) is identical, so the copied device pipes read it unchanged.

Include them as `"ttnn/ttnn/bringup/ds41/common/kernel_lib/<file>"` (resolved from the repo root, as
`ds41/common/kernels/ckv_round_bfp4.hpp`).
