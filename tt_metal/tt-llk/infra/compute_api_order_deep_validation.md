# Deep validation of the compute-kernel API ordering checker

- Generated: 2026-12-29T06:00:45+00:00
- Checker commit: `d2a0f7c98`
- Seed: `62681`
- Compiler: riscv-tt-elf-g++ (tenstorrent/sfpi:8.7.0[1171]) 16.2.0
- Architectures: wormhole_b0, blackhole
- Threads: UNPACK, MATH, PACK

## Summary

| Validation | Result |
| --- | --- |
| Compiling mutation campaign | 2148 invalid mutants compiled, 2148/2148 error-detected (2133 exact-rule kills + 15 rule-label survivors caught under other rules); 15 rule-label survivors (0 no-error, 0 from intentional loop-scoped DST-balance conservatism); 7 non-compiling discarded; 296 equivalent mutants compiled with 0 error findings |
| Differential generator | 20000/20000 labels matched, 0 mismatches, 0 unknown-state skips |
| Unknown-state audit | 30 unresolved-call, 15 experimental-unsupported, 0 unresolved-llk-api sites sampled from 58975 corpus fallback calls |
| Timing / peak RSS | wormhole_b0: median 1493.3 ms, p95 10372.9 ms, max 39544.7 ms; blackhole: median 1665.6 ms, p95 10685.9 ms, max 44183.3 ms; worker peak RSS median 200.1 MiB, max 254.3 MiB (per-worker PCH enabled) |

Generated at 2026-12-29T06:00:45+00:00 against the checker and rule table resolved at validation time.

## 1. Compiling mutation campaign

- Base real corpus kernels: **25** (all compiled and analyzed cleanly on 150/150 WH/BH × 3-thread baseline units; baseline advisory warnings 140, unknown-state fallbacks 0).
- Invalid mutants generated: **2155**
- Invalid mutants compiled: **2148**
- Invalid mutants killed (expected rule reported on every expected architecture): **2133**
- Invalid mutants surviving: **15**
- **Total error-detected: 2148/2148** — 15 of the 15 rule-label survivors were still caught as errors under `wrong-init`/`init-arg-mismatch` (included in the total).
- **No-error survivors: 0**; 0 of them are intentional loop-scoped DST-balance conservatism (loop-carried balance state is marked unknown to avoid false positives).
- Non-compiling mutants discarded: **7**
- Exact expected-rule detection rate over compiled invalid mutants: **99.30%**
- Equivalent mutants generated/compiled/discarded: **310 / 296 / 14** (1776 compiled WH/BH × thread units analyzed)
- Equivalent-mutant error findings (false positives): **0** across 0 mutants (advisory warnings on equivalent mutants: 1678)

### Base corpus kernels

| # | Kernel |
| ---: | --- |
| 1 | `tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy.cpp` |
| 2 | `tests/tt_metal/tt_metal/test_kernels/compute/matmul.cpp` |
| 3 | `tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp` |
| 4 | `tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp` |
| 5 | `tests/tt_metal/tt_metal/test_kernels/compute/softmax.cpp` |
| 6 | `tests/tt_metal/tt_metal/test_kernels/compute/sfpu_binary_bcast.cpp` |
| 7 | `tests/tt_metal/tt_metal/test_kernels/compute/matmul_exp_matmul.cpp` |
| 8 | `tests/tt_metal/tt_metal/test_kernels/compute/max_pool.cpp` |
| 9 | `tests/tt_metal/tt_metal/test_kernels/compute/rotary_embedding.cpp` |
| 10 | `tests/tt_metal/tt_metal/test_kernels/compute/update_cache.cpp` |
| 11 | `tests/tt_metal/tt_metal/test_kernels/compute/bmm_tilize_untilize.cpp` |
| 12 | `tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_checkpoint_loop.cpp` |
| 13 | `tests/tt_metal/tt_metal/test_kernels/compute/cb_hash_sfpu.cpp` |
| 14 | `tests/tt_metal/tt_metal/test_kernels/compute/cb_hash_trisc.cpp` |
| 15 | `tests/tt_metal/tt_metal/test_kernels/compute/keyed_rand_sfpu.cpp` |
| 16 | `tests/tt_metal/tt_metal/test_kernels/compute/transformer_attn_matmul.cpp` |
| 17 | `tt_metal/programming_examples/eltwise_binary/kernels/compute/tiles_add.cpp` |
| 18 | `tt_metal/programming_examples/eltwise_sfpu/kernels/compute/eltwise_sfpu.cpp` |
| 19 | `tt_metal/programming_examples/matmul/matmul_single_core/kernels/compute/mm.cpp` |
| 20 | `tt_metal/programming_examples/sfpu_eltwise_chain/kernels/compute/compute.cpp` |
| 21 | `tt_metal/programming_examples/custom_sfpi_add/kernels/compute/tiles_add.cpp` |
| 22 | `tt_metal/programming_examples/custom_sfpi_smoothstep/kernels/compute/tiles_smoothstep.cpp` |
| 23 | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_post_rows/kernels/compute_norm.cpp` |
| 24 | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/moe_post/kernels/compute_moe_post.cpp` |
| 25 | `models/experimental/chronos_forecast/ops/eltwise_add/kernels/compute_eltwise_add.cpp` |

### Invalid mutants by active error rule

| Rule | Generated | Compiled | Killed | Survivors | Discarded |
| --- | ---: | ---: | ---: | ---: | ---: |
| `missing-init` | 59 | 58 | 43 | 15 | 1 |
| `init-arg-mismatch` | 7 | 7 | 7 | 0 | 0 |
| `wrong-init` | 17 | 11 | 11 | 0 | 6 |
| `operand-format-mismatch` | 10 | 10 | 10 | 0 | 0 |
| `missing-uninit` | 2 | 2 | 2 | 0 | 0 |
| `deprecated-init` | 25 | 25 | 25 | 0 | 0 |
| `deprecated-api` | 1178 | 1178 | 1178 | 0 | 0 |
| `dst-balance` | 214 | 214 | 214 | 0 | 0 |
| `cb-balance` | 50 | 50 | 50 | 0 | 0 |
| `sfpu-clobber` | 4 | 4 | 4 | 0 | 0 |
| `llk-assert-failed` | 589 | 589 | 589 | 0 | 0 |

### Equivalent mutants

The equivalent set uses only semantics-preserving single edits on the same base kernels: inserting `static_assert(true, ...)`, wrapping active call statements in `if (true) { ... }`, and wrapping active calls in `do { ... } while (0)`.  All compiled units are analyzed for error findings (the FP count above).

### Survivors and root causes

Survivors grouped by root cause:

| Rule | Count | Root cause |
| --- | ---: | --- |
| `missing-init` | 7 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| `missing-init` | 7 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| `missing-init` | 1 | checker reported init-arg-mismatch, wrong-init instead of/without expected missing-init (classification/path difference) |

Full survivor list:

| ID | Rule | Base kernel | Mutation | Root cause |
| --- | --- | --- | --- | --- |
| mut-0191 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp` | delete mul_init on line 141 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| mut-0198 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp` | delete reduce_init on line 166 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| mut-0213 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp` | delete mul_bcast_cols_init on line 215 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| mut-0218 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp` | delete mul_bcast_rows_init on line 231 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| mut-0223 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/layernorm.cpp` | delete add_bcast_rows_init on line 251 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| mut-0761 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/rotary_embedding.cpp` | delete add_init on line 155 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| mut-0907 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/bmm_tilize_untilize.cpp` | delete copy_init on line 191 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| mut-0908 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/bmm_tilize_untilize.cpp` | delete matmul_init on line 199 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| mut-1173 | `missing-init` | `tests/tt_metal/tt_metal/test_kernels/compute/transformer_attn_matmul.cpp` | delete matmul_init on line 91 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| mut-1568 | `missing-init` | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_post_rows/kernels/compute_norm.cpp` | delete reduce_init on line 82 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| mut-1582 | `missing-init` | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_post_rows/kernels/compute_norm.cpp` | delete mul_bcast_cols_init on line 147 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| mut-1587 | `missing-init` | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_post_rows/kernels/compute_norm.cpp` | delete mul_bcast_rows_init on line 167 | checker detected the broken init state as init-arg-mismatch (previous init arguments no longer match the execute) instead of missing-init |
| mut-1592 | `missing-init` | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_post_rows/kernels/compute_norm.cpp` | delete copy_init on line 193 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| mut-1904 | `missing-init` | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/moe_post/kernels/compute_moe_post.cpp` | delete copy_init on line 87 | checker detected the broken init state as wrong-init (a stale/different init remains seated) instead of the labelled missing-init rule |
| mut-1908 | `missing-init` | `models/demos/blackhole/qwen38_flash_next/ttnn/fused/moe_post/kernels/compute_moe_post.cpp` | delete binary_tiles_init on line 109 | checker reported init-arg-mismatch, wrong-init instead of/without expected missing-init (classification/path difference) |

Non-compiling mutant IDs (discarded before counting): mut-0194, mut-0207, mut-0647, mut-0653, mut-0764, mut-1897, mut-2101

## 2. Seeded differential generator

- Total generated kernels: **20000** (10000 valid, 10000 with one injected defect).
- Per architecture: wormhole_b0 10000 units (5000 valid, 5000 defect); blackhole 10000 units (5000 valid, 5000 defect)
- Matched labels: **20000/20000**; mismatches: **0**; unknown-state skips (`unknown_fallback_calls > 0`): **0**.
- Valid kernels exercise constexpr locals, `if constexpr`, runtime branches, loops, inline-bool startup guards, balanced DST/CB state, and constant-true `LLK_ASSERT`; defect kernels inject one defect covering each of the 11 active error rules.

| Rule | Generated | Matched | Mismatched | Unknown-state skips | WH matched | BH matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `missing-init` | 910 | 910 | 0 | 0 | 455/455 | 455/455 |
| `init-arg-mismatch` | 909 | 909 | 0 | 0 | 454/454 | 455/455 |
| `wrong-init` | 909 | 909 | 0 | 0 | 455/455 | 454/454 |
| `operand-format-mismatch` | 909 | 909 | 0 | 0 | 454/454 | 455/455 |
| `missing-uninit` | 909 | 909 | 0 | 0 | 455/455 | 454/454 |
| `deprecated-init` | 909 | 909 | 0 | 0 | 454/454 | 455/455 |
| `deprecated-api` | 909 | 909 | 0 | 0 | 455/455 | 454/454 |
| `dst-balance` | 909 | 909 | 0 | 0 | 454/454 | 455/455 |
| `cb-balance` | 909 | 909 | 0 | 0 | 455/455 | 454/454 |
| `sfpu-clobber` | 909 | 909 | 0 | 0 | 454/454 | 455/455 |
| `llk-assert-failed` | 909 | 909 | 0 | 0 | 455/455 | 454/454 |

Valid-kernel warning events recorded (excluded from error verdict labels): 0.

## 3. Unknown-state corpus audit

Corpus fallback total: **58975** (`unresolved-call`=56906, `experimental-unsupported`=2069, `unresolved-llk-api`=0). Deterministic event-index samples were drawn from the embedded per-unit corpus manifest (seed `62681`), then the selected units were replayed with a runtime-only `_mark_unknown` capture hook; verification mismatches: **0**.

| Reason | Requested | Sampled | Distinct (file,line,callee) | Repeated-site rows | Categories |
| --- | ---: | ---: | ---: | ---: | --- |
| `unresolved-call` | 30 | 30 | 30 | 0 | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API): 19; kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU): 6; compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU): 5 |
| `experimental-unsupported` | 15 | 15 | 15 | 0 | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()): 11; experimental unpack LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()): 4 |
| `unresolved-llk-api` | 0 | 0 | 0 | 0 |  |

### Sampled unresolved-call sites

| # | Arch | Thread | Site | Callee | Classification | Evidence |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | blackhole | MATH | `ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_width_shard.cpp:121` | `gathered.wait_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: gathered.wait_front(shards); |
| 2 | blackhole | UNPACK | `ttnn/cpp/ttnn/operations/moreh/moreh_linear_backward/device/kernels/moreh_bias_backward_multi_core_h.cpp:47` | `dfb_in0_obj.wait_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_in0_obj.wait_front(onetile); |
| 3 | wormhole_b0 | PACK | `ttnn/cpp/ttnn/operations/experimental/quasar/transformer/sdpa/device/kernels/compute/sdpa.cpp:54` | `get_arg` | kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU) | evidence tt_metal/hw/inc/experimental/kernel_args.h:77: FORCE_INLINE T get_arg(RtaArg<T> arg) { |
| 4 | wormhole_b0 | MATH | `ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_r4_compute.cpp:268` | `cb_tw_r.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: cb_tw_r.pop_front(1); cb_tw_i.pop_front(1); |
| 5 | wormhole_b0 | PACK | `ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_hw.cpp:134` | `two_pass_stats_update_rows` | compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU) | evidence tt_metal/hw/inc/api/compute/welford.h:91: ALWI void two_pass_stats_update_rows(std::uint32_t input_dst_idx, std::uint32_t start_row, std::uint32_t num_rows) { |
| 6 | wormhole_b0 | UNPACK | `ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/compute/topk.cpp:425` | `copy_init` | compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU) | evidence tt_metal/hw/inc/api/compute/tile_move_copy.h:50: ALWI void copy_init( |
| 7 | blackhole | UNPACK | `ttnn/cpp/ttnn/operations/data_movement/sort/device/kernels/compute/sort_cross_core_data_exchange.cpp:124` | `index_tensor_transposed_dfb.wait_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: index_tensor_transposed_dfb.wait_front(number_of_tiles_per_core); |
| 8 | wormhole_b0 | MATH | `ttnn/cpp/ttnn/operations/eltwise/ternary/device/kernels/compute/ternary_sfpu_no_bcast_ttt.cpp:36` | `dfb_out.reserve_back` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_out.reserve_back(num_tiles_per_cycle); |
| 9 | wormhole_b0 | UNPACK | `tests/tt_metal/tt_metal/test_kernels/compute/pack_untilize_dest_2_0.cpp:43` | `OutOp` | kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU) | evidence tests/tt_metal/tt_metal/test_kernels/compute/reduce_2_0.cpp:59: experimental::pack_tile(OutOp(out_cb.write_address()), 0, 0); |
| 10 | blackhole | PACK | `ttnn/cpp/ttnn/operations/experimental/quasar/topk_large_indices/device/kernels/compute.cpp:729` | `reduce_split_segmented_row` | kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU) | evidence ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device/kernels/compute.cpp:454: FORCE_INLINE void reduce_split_segmented_row( |
| 11 | wormhole_b0 | UNPACK | `tests/tt_metal/tt_metal/test_kernels/compute/pack_untilize_2_0.cpp:40` | `InOp` | kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU) | evidence tests/tt_metal/tt_metal/test_kernels/compute/pack_block_2_0.cpp:38: experimental::copy_init(InOp(in_cb.read_address())); |
| 12 | blackhole | PACK | `ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_h.cpp:104` | `two_pass_stats_finish_shifted_mean` | compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU) | evidence tt_metal/hw/inc/api/compute/welford.h:127: ALWI void two_pass_stats_finish_shifted_mean(std::uint32_t reciprocal_bits) { |
| 13 | wormhole_b0 | MATH | `ttnn/cpp/ttnn/operations/experimental/quasar/pool_generic/device/kernels/compute/compute_pool_2d.cpp:223` | `curr_in_cb.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: curr_in_cb.pop_front(1); |
| 14 | blackhole | MATH | `tests/tt_metal/tt_metal/test_kernels/compute/reconfig_unpack_quasar.cpp:39` | `matmul_init` | compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU) | evidence tt_metal/hw/inc/api/compute/matmul.h:113: ALWI void matmul_init( |
| 15 | blackhole | MATH | `ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/reduce_hw_neg.cpp:37` | `dfb_scaler.wait_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_scaler.wait_front(1);  // scaler tile from the reader |
| 16 | wormhole_b0 | PACK | `tests/tt_metal/tt_metal/test_kernels/compute/matmul_large_block_zm_2_0.cpp:77` | `dfb_interm.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_interm.pop_front(out_subblock_num_tiles); |
| 17 | blackhole | UNPACK | `ttnn/cpp/ttnn/operations/moreh/moreh_sum/device/moreh_sum_w_impl_kernels/moreh_sum_w.cpp:130` | `dfb_reduction_input_obj.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_reduction_input_obj.pop_front(onetile); |
| 18 | blackhole | UNPACK | `ttnn/cpp/ttnn/operations/experimental/quasar/reduction/generic/device/kernels/compute/welford_reduce_w.cpp:168` | `dfb_var.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_var.pop_front(onetile); |
| 19 | wormhole_b0 | MATH | `ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_r4_compute.cpp:278` | `cb_tw_r.wait_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: cb_tw_r.wait_front(1); cb_tw_i.wait_front(1); |
| 20 | wormhole_b0 | MATH | `ttnn/cpp/ttnn/operations/experimental/minimal_matmul/device/kernels/compute_metal2.cpp:631` | `std::min` | kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU) | evidence ttnn/cpp/ttnn/operations/uniform/uniform_range.hpp:27: constexpr float minimum_normal = std::numeric_limits<float>::min(); |
| 21 | blackhole | PACK | `ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/kernels_dfb/compute/eltwise_binary_row_bcast_dfb.cpp:84` | `dfb_bcast.wait_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_bcast.wait_front(num_tiles_per_cycle); |
| 22 | blackhole | MATH | `ttnn/cpp/ttnn/operations/normalization/softmax/device/kernels/attention/compute/softmax_large_tensor.cpp:581` | `get_arg` | kernel/test/experimental helper function (declaration/definition in repo; call binding unresolved in this TU) | evidence tt_metal/hw/inc/experimental/kernel_args.h:77: FORCE_INLINE T get_arg(RtaArg<T> arg) { |
| 23 | wormhole_b0 | MATH | `ttnn/cpp/ttnn/operations/normalization/softmax/device/kernels/attention/compute/softmax_sharded.cpp:760` | `dfb_sum_scaler_obj.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_sum_scaler_obj.pop_front(1); |
| 24 | blackhole | MATH | `ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_h.cpp:94` | `dfb_in.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_in.pop_front(onetile); |
| 25 | wormhole_b0 | UNPACK | `ttnn/cpp/ttnn/operations/experimental/quasar/reduction/generic/device/kernels/compute/welford_reduce_w.cpp:114` | `dfb_in.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_in.pop_front(onetile); |
| 26 | wormhole_b0 | PACK | `tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_fp8_2_0.cpp:43` | `experimental::copy_tile` | compute API wrapper/entry point (declaration exists in api/compute; call binding unresolved in this TU) | evidence tt_metal/hw/inc/api/compute/tile_move_copy.h:133: ALWI void copy_tile(std::uint32_t in_cb_id, std::uint32_t in_tile_index, std::uint32_t dst_tile_index) { |
| 27 | blackhole | UNPACK | `ttnn/cpp/ttnn/operations/normalization/layernorm_distributed/device/kernels/compute/layernorm_pre_allgather_welford.cpp:296` | `dfb_out.reserve_back` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_out.reserve_back(2); |
| 28 | wormhole_b0 | PACK | `tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/multi_block_compute.cpp:71` | `cb_in0.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: cb_in0.pop_front(in0_block_num_tiles); |
| 29 | blackhole | MATH | `tests/tt_metal/tt_metal/test_kernels/compute/dfb_c3_pipeline_2_0.cpp:80` | `dfb_out.push_back` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_out.push_back(1); |
| 30 | blackhole | PACK | `ttnn/cpp/ttnn/operations/experimental/transformer/dit_layernorm_pre_all_gather/device/kernels/compute/layernorm_pre_allgather_welford.cpp:97` | `dfb_inp.pop_front` | dataflow-buffer / circular-buffer object method called on an unresolved descriptor object (DFB/CB object API; not a compute init/execute API) | source: dfb_inp.pop_front(block_size); |

### Sampled experimental-unsupported sites

| # | Arch | Thread | Site | Callee | Classification | Evidence |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | blackhole | MATH | `tt_metal/hw/inc/api/compute/experimental/sdpa_sub_custom.h:38` | `llk_math_eltwise_binary_sub_bcast_cols_custom` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_math_eltwise_binary_custom_api.h:43 |
| 2 | blackhole | MATH | `tt_metal/hw/inc/api/compute/experimental/matmul_custom.h:60` | `llk_math_matmul_init_no_mop` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_math_matmul_custom_api.h:37 |
| 3 | wormhole_b0 | UNPACK | `tt_metal/hw/inc/api/compute/reduce_custom.h:360` | `llk_unpack_AB_reduce_block_max_row_runtime` | experimental unpack LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/experimental/llk_unpack_AB_reduce_custom_runtime_api.h:76 |
| 4 | wormhole_b0 | UNPACK | `tt_metal/hw/inc/api/compute/reduce_custom.h:397` | `llk_unpack_AB_reduce_block_max_row_uninit_runtime` | experimental unpack LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/experimental/llk_unpack_AB_reduce_custom_runtime_api.h:113 |
| 5 | wormhole_b0 | MATH | `tt_metal/hw/inc/api/compute/experimental/sum_reduce_scalar.h:114` | `llk_math_mul_reduce_column` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/experimental/llk_math_mul_reduce_scalar_api.h:53 |
| 6 | blackhole | MATH | `tt_metal/hw/inc/api/compute/experimental/matmul_custom.h:134` | `llk_math_matmul_init_no_mop` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_math_matmul_custom_api.h:37 |
| 7 | blackhole | PACK | `tt_metal/hw/inc/api/compute/experimental/sdpa.h:488` | `llk_math_sfpu_sdpa_reduce_sum_row` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/llk_math_sdpa_reduce_row.h:40 |
| 8 | wormhole_b0 | UNPACK | `tt_metal/hw/inc/api/compute/reduce_custom.h:131` | `llk_unpack_AB_reduce_block_max_row` | experimental unpack LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/experimental/llk_unpack_AB_reduce_custom_api.h:75 |
| 9 | blackhole | UNPACK | `tt_metal/hw/inc/api/compute/reduce_custom.h:322` | `llk_unpack_AB_reduce_block_max_row_init_runtime` | experimental unpack LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_unpack_AB_reduce_custom_runtime_api.h:51 |
| 10 | blackhole | MATH | `tt_metal/hw/inc/api/compute/reduce_custom.h:363` | `llk_math_reduce_block_max_row_runtime` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_math_reduce_custom_runtime_api.h:67 |
| 11 | blackhole | MATH | `tt_metal/hw/inc/api/compute/experimental/topk_xl.h:627` | `llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/llk_math_eltwise_unary_sfpu_topk_xl.h:226 |
| 12 | wormhole_b0 | MATH | `tt_metal/hw/inc/api/compute/experimental/sdpa_sub_custom.h:27` | `llk_math_eltwise_binary_sub_bcast_cols_init_custom` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/experimental/llk_math_eltwise_binary_custom_api.h:18 |
| 13 | blackhole | MATH | `tt_metal/hw/inc/api/compute/experimental/mul_reduce_scalar.h:128` | `llk_math_mul_reduce_scalar_clear_dvalid` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_math_mul_reduce_scalar_api.h:66 |
| 14 | blackhole | MATH | `tt_metal/hw/inc/api/compute/experimental/custom_mm.h:114` | `llk_math_custom_mm_init` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_math_custom_mm_api.h:28 |
| 15 | blackhole | MATH | `tt_metal/hw/inc/api/compute/experimental/topk_xl.h:464` | `llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_rt` | experimental math LLK API excluded from the sanitizer rule model by SAN_HOOK(unsupported()) | body tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/llk_math_eltwise_unary_sfpu_topk_xl.h:147 |

### Sampled unresolved-llk-api sites

| # | Arch | Thread | Site | Callee | Classification | Evidence |
| ---: | --- | --- | --- | --- | --- | --- |

## 4. Timing and peak RSS

- Fixed random sample: **100 corpus files** (selected with seed `62681` from the 985 discovered files), all three threads on both architectures = **600 units** (analysis errors: 0).
- Worker processes: 24; peak RSS per worker across the sample: median **200.1 MiB**, min 143.2 MiB, max **254.3 MiB**; per-worker PCH: **enabled**; findings fingerprint: `6d6bde083e5710d827ab26e67d5ff95ad6b5c67465180ae646f6152a335edd22`.

Before/after per-worker PCH on the same fixed sample (all units analyzed by the same checker and rule table):

| Configuration | Arch | Units | Median wall | p95 wall | Max wall | Worker peak RSS median | Worker peak RSS max | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| without PCH | wormhole_b0 | 300 | 1741.7 ms | 10582.1 ms | 33700.3 ms | 202.4 MiB | 265.3 MiB | 0 |
| without PCH | blackhole | 300 | 1846.7 ms | 10185.3 ms | 50991.4 ms | 202.4 MiB | 265.3 MiB | 0 |
| with PCH | wormhole_b0 | 300 | 1493.3 ms | 10372.9 ms | 39544.7 ms | 200.1 MiB | 254.3 MiB | 0 |
| with PCH | blackhole | 300 | 1665.6 ms | 10685.9 ms | 44183.3 ms | 200.1 MiB | 254.3 MiB | 0 |

Findings and unknown-state fingerprint identical with and without PCH: **True** (`6d6bde083e5710d827ab26e67d5ff95ad6b5c67465180ae646f6152a335edd22`).

| Arch | Units | Median wall | p95 wall | Max wall | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| wormhole_b0 | 300 | 1493.3 ms | 10372.9 ms | 39544.7 ms | 0 |
| blackhole | 300 | 1665.6 ms | 10685.9 ms | 44183.3 ms | 0 |

Per-worker peak RSS values with PCH (MiB, sorted): 143.2, 168.1, 169.4, 172.0, 177.5, 180.7, 180.8, 182.7, 184.2, 188.9, 189.5, 200.0, 200.3, 202.6, 202.6, 204.5, 216.1, 216.7, 217.8, 220.0, 227.9, 235.3, 238.8, 254.3
Per-worker peak RSS values without PCH (MiB, sorted): 151.4, 168.0, 170.9, 173.8, 174.2, 177.2, 183.1, 184.0, 188.8, 189.4, 198.6, 200.6, 204.2, 205.9, 206.7, 208.4, 214.0, 218.1, 228.5, 245.3, 249.7, 251.9, 255.1, 265.3

