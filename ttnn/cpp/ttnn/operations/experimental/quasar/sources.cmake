# Source files for ttnn_op_experimental_quasar.
# Module owners should update this file when adding/removing/renaming source files.
#
# This library holds standalone Quasar (metal 2.0) copies of selected ops. Each op is a
# near-identical clone of its original, isolated in the ttnn::prim::qsr (device) and
# ttnn::operations::experimental::quasar (host) namespaces so it can coexist with the original.
# (pool_generic uses ttnn::operations::pool::quasar for the host side.)
# Nanobind sources (*_nanobind.cpp) are compiled with the python module via ttnn/sources.cmake.

set(TTNN_OP_EXPERIMENTAL_QUASAR_API_HEADERS
    pad/pad.hpp
    tilize/tilize.hpp
    move/move.hpp
    untilize_with_unpadding/untilize_with_unpadding.hpp
    slice/slice.hpp
    transpose/transpose.hpp
    reshard/reshard.hpp
    halo/halo.hpp
    pool_generic/generic_pools.hpp
    conv2d/conv2d.hpp
    matmul/matmul.hpp
    binary_ng/types.hpp
    binary/binary.hpp
    binary/binary_composite.hpp
    fold/fold.hpp
    interleaved_to_sharded/interleaved_to_sharded.hpp
    sharded_to_interleaved/sharded_to_interleaved.hpp
    to_memory_config/to_memory_config_op.hpp
    reshape_view/reshape.hpp
    untilize/untilize.hpp
    tilize_with_val_padding/tilize_with_val_padding.hpp
    to_layout/to_layout_op.hpp
    reallocate/reallocate.hpp
    reduction/generic/generic_reductions.hpp
    to_device/to_device.hpp
    padded_slice/padded_slice.hpp
    slice_write/slice_write.hpp
    op_slicing/op_slicing.hpp
    common/thread_plan.hpp
    softmax/softmax.hpp
    batch_norm/batch_norm.hpp
    # transformer
    transformer/sdpa_decode/sdpa_decode.hpp
    transformer/sdpa/sdpa.hpp
    # Cloned from conv/pool/experimental/ccl/deepseek_prefill/kda/etc. (ttnn::*::qsr / experimental::quasar namespaces)
    adaptive_pool/adaptive_pools.hpp
    cnn/convert_to_chw/convert_to_chw.hpp
    cnn/convert_to_hwc/convert_to_hwc.hpp
    conv3d/conv3d.hpp
    conv3d/device/conv3d_device_operation.hpp
    conv3d/device/conv3d_device_operation_types.hpp
    conv3d/device/conv3d_program_factory.hpp
    conv3d/prepare_conv3d_weights.hpp
    deepseek_prefill/attn_res_block_mix/attn_res_block_mix.hpp
    deepseek_prefill/attn_res_block_stats/attn_res_block_stats.hpp
    deepseek_prefill/attn_res_gather_softmax/attn_res_gather_softmax.hpp
    deepseek_prefill/combine/combine.hpp
    deepseek_prefill/compressor_state_exchange/compressor_state_exchange.hpp
    deepseek_prefill/csa_compressor/csa_compressor.hpp
    deepseek_prefill/dispatch/dispatch.hpp
    deepseek_prefill/extract/extract.hpp
    deepseek_prefill/inbound_socket_service_sync/inbound_socket_service_sync.hpp
    deepseek_prefill/insert/insert.hpp
    deepseek_prefill/masked_bincount/masked_bincount.hpp
    deepseek_prefill/mhc_split_sinkhorn/mhc_split_sinkhorn.hpp
    deepseek_prefill/moe_fused_swiglu/moe_fused_swiglu.hpp
    deepseek_prefill/moe_grouped_topk/moe_grouped_topk.hpp
    deepseek_prefill/moe_hash_gate/moe_hash_gate.hpp
    deepseek_prefill/moe_padding_config/moe_padding_config.hpp
    deepseek_prefill/offset_cumsum/offset_cumsum.hpp
    deepseek_prefill/outbound_socket_service_sync/outbound_socket_service_sync.hpp
    deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache.hpp
    deepseek_prefill/pack_scaled_fp8_kv_cache/shared_with_host/packed_kv_layout.hpp
    deepseek_prefill/per_token_cast_back/per_token_cast_back.hpp
    deepseek_prefill/per_token_cast_to_fp8/per_token_cast_to_fp8.hpp
    deepseek_prefill/post_combine_reduce/post_combine_reduce.hpp
    deepseek_prefill/rotary_embedding_indexed/rotary_embedding_indexed.hpp
    deepseek_prefill/unified_routed_expert_ffn/unified_routed_expert_ffn.hpp
    deepseek_prefill/update_padded_kv_cache/update_padded_kv_cache.hpp
    deepseek_prefill/zero_padded_kv_cache/zero_padded_kv_cache.hpp
    grid_sample/grid_sample.hpp
    grid_sample/grid_sample_prepare_grid.hpp
    high_bw_all_gather/high_bw_all_gather.hpp
    indexer_score/device/indexer_score_device_operation.hpp
    indexer_score/device/indexer_score_device_operation_types.hpp
    indexer_score/device/indexer_score_program_factory.hpp
    indexer_score/device/ring_indexer_score_dsa_program_factory.hpp
    indexer_score/indexer_score.hpp
    kda/affine_exclusive_scan/affine_exclusive_scan.hpp
    kda/chain_affine_transforms/chain_affine_transforms.hpp
    kda/entry_correction/entry_correction.hpp
    kda/indexed_entry_copy/indexed_entry_copy.hpp
    kda/prepare_chunk_recurrence/prepare_chunk_recurrence.hpp
    kda/qkv_causal_conv1d_silu/qkv_causal_conv1d_silu.hpp
    kda/recurrent_chunk_scan/recurrent_chunk_scan.hpp
    kda/sigmoid_gated_rms_norm/sigmoid_gated_rms_norm.hpp
    rotate/rotate.hpp
    topk_large_indices/device/topk_large_indices_device_operation.hpp
    topk_large_indices/device/topk_large_indices_device_operation_types.hpp
    topk_large_indices/device/topk_large_indices_program_factory.hpp
    topk_large_indices/topk_large_indices.hpp
    upsample/upsample.hpp
)

set(TTNN_OP_EXPERIMENTAL_QUASAR_SRCS
    # pad
    pad/pad.cpp
    pad/device/pad_device_operation.cpp
    pad/device/pad_rm_reader_writer_multi_core_default_program_factory.cpp
    pad/device/pad_rm_reader_writer_program_factory.cpp
    pad/device/pad_rm_sharded_height_only_program_factory.cpp
    pad/device/pad_rm_sharded_width_only_program_factory.cpp
    pad/device/pad_tile_multicore_program_factory.cpp
    pad/device/pad_tile_program_factory.cpp
    # tilize
    tilize/tilize.cpp
    tilize/device/tilize_device_operation.cpp
    tilize/device/tilize_multi_core_block_program_factory.cpp
    tilize/device/tilize_multi_core_default_program_factory.cpp
    tilize/device/tilize_multi_core_sharded_program_factory.cpp
    tilize/device/tilize_multi_core_width_sharded_program_factory.cpp
    tilize/device/tilize_single_core_program_factory.cpp
    # untilize_with_unpadding
    untilize_with_unpadding/untilize_with_unpadding.cpp
    untilize_with_unpadding/device/untilize_with_unpadding_device_operation.cpp
    untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_block_interleaved_program_factory.cpp
    untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_col_interleaved_program_factory.cpp
    untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_interleaved_program_factory.cpp
    untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_nd_sharded_program_factory.cpp
    untilize_with_unpadding/device/factories/untilize_with_unpadding_multi_core_sharded_program_factory.cpp
    untilize_with_unpadding/device/factories/untilize_with_unpadding_single_core_program_factory.cpp
    # slice
    slice/slice.cpp
    slice/device/slice_device_operation.cpp
    slice/device/slice_program_factory_rm.cpp
    slice/device/slice_program_factory_rm_sharded.cpp
    slice/device/slice_program_factory_rm_stride.cpp
    # padded_slice (RM Metal-2 port; used by conv2d DRAM slicing on Quasar)
    padded_slice/padded_slice.cpp
    padded_slice/device/padded_slice_device_operation.cpp
    padded_slice/device/padded_slice_utils.cpp
    padded_slice/device/padded_slice_rm_program_factory.cpp
    padded_slice/device/padded_slice_tile_program_factory.cpp
    # slice_write (RM sharded-input Metal-2 port; conv2d DRAM slice write-back on Quasar)
    slice_write/slice_write.cpp
    slice_write/device/slice_write_device_operation.cpp
    slice_write/device/slice_write_rm_sharded_input_program_factory.cpp
    slice_write/device/slice_write_rm_interleaved_program_factory.cpp
    slice_write/device/slice_write_tiled_sharded_input_program_factory.cpp
    # op_slicing (quasar fork of the conv2d DRAM output-height-slicing driver; routes per-slice
    # padded_slice / slice_write unconditionally through the quasar Metal-2 ops)
    op_slicing/op_slicing.cpp
    slice/device/slice_program_factory_tile.cpp
    slice/device/slice_program_factory_tile_tensor_args.cpp
    # transpose
    transpose/transpose.cpp
    transpose/device/transpose_device_operation.cpp
    transpose/device/transpose_utils.cpp
    transpose/device/transpose_cn_program_factory.cpp
    transpose/device/transpose_hc_rm_program_factory.cpp
    transpose/device/transpose_hc_sharded_program_factory.cpp
    transpose/device/transpose_hc_tiled_interleaved_program_factory.cpp
    transpose/device/transpose_hc_tiled_program_factory.cpp
    transpose/device/transpose_wh_program_factory.cpp
    transpose/device/transpose_wh_sharded_program_factory.cpp
    transpose/device/transpose_wh_sharded_rm_program_factory.cpp
    # reshard
    reshard/reshard.cpp
    reshard/device/reshard_device_operation.cpp
    reshard/device/reshard_program_factory_generic.cpp
    reshard/device/reshard_program_factory_same_height.cpp
    reshard/device/reshard_program_factory_same_width.cpp
    reshard/device/nd_reshard_program_factory_copy_pages.cpp
    reshard/device/nd_reshard_program_factory_copy_local.cpp
    # move
    move/move.cpp
    move/device/move_device_operation.cpp
    move/device/move_overlap_program_factory.cpp
    move/device/move_program_factory.cpp
    move/device/move_sharded_program_factory.cpp
    # halo (no nanobind; internal op)
    halo/halo.cpp
    halo/device/halo_device_operation.cpp
    halo/device/untilize_with_halo_program_factory.cpp
    # pool_generic
    pool_generic/generic_pools.cpp
    pool_generic/device/pool_op.cpp
    pool_generic/device/pool_multi_core_program_factory.cpp
    # conv2d
    conv2d/conv2d.cpp
    conv2d/device/conv2d_device_operation.cpp
    conv2d/device/conv2d_op_sharded_program_factory.cpp
    conv2d/device/conv2d_op_width_sharded_program_factory.cpp
    # binary_ng (device backend; no host op / no nanobind)
    binary_ng/device/binary_ng_device_operation.cpp
    binary_ng/device/binary_ng_metal_v2_factory.cpp
    binary_ng/device/binary_ng_quasar_native_factory.cpp
    binary_ng/device/binary_ng_utils.cpp
    # binary (host front-end: add/subtract/multiply/... -> quasar binary_ng device op)
    binary/binary.cpp
    binary/common/binary_op_utils.cpp
    binary/device/binary_composite_op.cpp
    # fold (compositional: own device op + internal pad/transpose/slice/reshard -> quasar)
    fold/fold.cpp
    fold/device/fold_device_op.cpp
    fold/device/fold_multi_core_program_factory.cpp
    fold/device/fold_multi_core_dram_program_factory.cpp
    # to_memory_config trio (interleaved_to_sharded + sharded_to_interleaved + to_memory_config dispatcher)
    interleaved_to_sharded/interleaved_to_sharded.cpp
    interleaved_to_sharded/device/interleaved_to_sharded_op.cpp
    interleaved_to_sharded/device/interleaved_to_sharded_program_factory.cpp
    sharded_to_interleaved/sharded_to_interleaved.cpp
    sharded_to_interleaved/device/sharded_to_interleaved_device_operation.cpp
    sharded_to_interleaved/device/sharded_to_interleaved_program_factory.cpp
    to_memory_config/to_memory_config_op.cpp
    # matmul
    matmul/matmul.cpp
    matmul/device/matmul_device_operation.cpp
    matmul/device/config/matmul_program_config.cpp
    matmul/device/config/matmul_unified_plan.cpp
    matmul/device/utilities/matmul_utilities.cpp
    matmul/device/factory/matmul_multicore_program_factory.cpp
    matmul/device/factory/matmul_multicore_reuse_optimized_program_factory.cpp
    matmul/device/factory/matmul_multicore_reuse_mcast_1d_program_factory.cpp
    matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.cpp
    matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp
    matmul/device/factory/matmul_multicore_reuse_batched_hs_dram_sharded_program_factory.cpp
    matmul/device/factory/matmul_unified_program_factory.cpp
    # reshape_view
    reshape_view/reshape.cpp
    reshape_view/reshape_common.cpp
    reshape_view/device/reshape_device_operation.cpp
    reshape_view/device/reshape_rm_program_factory.cpp
    reshape_view/device/reshape_tiled_program_factory.cpp
    # untilize
    untilize/untilize.cpp
    untilize/device/untilize_device_operation.cpp
    untilize/device/untilize_device_operation_types.cpp
    untilize/device/factories/untilize_multi_core_block_program_factory.cpp
    untilize/device/factories/untilize_multi_core_input_and_output_nd_shard_type_and_shard_spec_identical_program_factory.cpp
    untilize/device/factories/untilize_multi_core_input_and_output_shard_type_and_shard_spec_identical_program_factory.cpp
    untilize/device/factories/untilize_multi_core_nd_shard_input_program_factory.cpp
    untilize/device/factories/untilize_multi_core_parallelize_column_program_factory.cpp
    untilize/device/factories/untilize_multi_core_program_factory.cpp
    untilize/device/factories/untilize_multi_core_sub_core_grids_program_factory.cpp
    untilize/device/factories/untilize_single_core_program_factory.cpp
    # tilize_with_val_padding
    tilize_with_val_padding/tilize_with_val_padding.cpp
    tilize_with_val_padding/device/tilize_with_val_padding_device_operation.cpp
    tilize_with_val_padding/device/factories/tilize_with_val_padding_factory_helper.cpp
    tilize_with_val_padding/device/factories/tilize_with_val_padding_multi_core_default_program_factory.cpp
    tilize_with_val_padding/device/factories/tilize_with_val_padding_single_core_program_factory.cpp
    # to_layout (composite host op; no device op / kernels)
    to_layout/to_layout_op.cpp
    # reallocate (thin wrapper over quasar move; no device op / kernels)
    reallocate/reallocate.cpp
    # reduction/generic (pool_sum used by quasar avg_pool2d; std/var bound in std_var_nanobind.cpp)
    reduction/generic/generic_reductions.cpp
    reduction/generic/device/common.cpp
    reduction/generic/device/reduce_op.cpp
    reduction/generic/device/reduce_op_device_operation.cpp
    reduction/generic/device/reduce_op_multi_core_h_program_factory.cpp
    reduction/generic/device/reduce_op_single_core_hw_program_factory.cpp
    reduction/generic/device/welford_reduce_device_operation.cpp
    reduction/generic/device/welford_reduce_program_factory.cpp
    # to_device (thin host->device transfer wrapper; no device op / kernels)
    to_device/to_device.cpp
    # softmax (Quasar-native, last dim, three-pass streamed)
    softmax/softmax.cpp
    softmax/device/softmax_device_operation.cpp
    softmax/device/softmax_program_factory.cpp
    # batch_norm (Quasar-native, inference, per-plane)
    batch_norm/batch_norm.cpp
    batch_norm/device/batch_norm_device_operation.cpp
    batch_norm/device/batch_norm_program_factory.cpp
    # transformer (Metal 2.0 fork of operations/transformer/sdpa_decode; isolated in ttnn::prim::qsr)
    transformer/sdpa_decode/sdpa_decode.cpp
    transformer/sdpa_decode/device/sdpa_decode_device_operation.cpp
    transformer/sdpa_decode/device/sdpa_decode_program_factory.cpp
    # transformer (Metal 2.0 fork of operations/transformer/sdpa; isolated in ttnn::prim::qsr)
    transformer/sdpa/sdpa.cpp
    transformer/sdpa/device/sdpa_device_operation.cpp
    transformer/sdpa/device/sdpa_program_factory.cpp
    transformer/sdpa/device/joint_sdpa_device_operation.cpp
    transformer/sdpa/device/joint_sdpa_program_factory.cpp
)

# Standalone Quasar clones of the convolutions / sdpa / ds_prefill codeowner ops. These ops were each built as their
# own library upstream, so many define identically named file-local helpers (e.g. kernel_dir, make_cb). They are kept
# out of unity batches here so those names do not collide.
set(TTNN_OP_EXPERIMENTAL_QUASAR_CLONED_SRCS
    adaptive_pool/adaptive_pool_utils.cpp
    adaptive_pool/adaptive_pools.cpp
    cnn/convert_to_chw/convert_to_chw.cpp
    cnn/convert_to_chw/device/convert_to_chw_device_operation.cpp
    cnn/convert_to_chw/device/convert_to_chw_program_factory.cpp
    cnn/convert_to_hwc/convert_to_hwc.cpp
    cnn/convert_to_hwc/device/convert_to_hwc_device_operation.cpp
    cnn/convert_to_hwc/device/convert_to_hwc_program_factory.cpp
    cnn/convert_to_hwc/device/gather.cpp
    conv1d/conv1d.cpp
    conv3d/conv3d.cpp
    conv3d/device/conv3d_device_operation.cpp
    conv3d/device/conv3d_program_factory.cpp
    conv3d/prepare_conv3d_weights.cpp
    conv_transpose2d/conv_transpose2d.cpp
    conv_transpose2d/prepare_conv_transpose2d_weights.cpp
    deepseek_prefill/attn_res_block_mix/attn_res_block_mix.cpp
    deepseek_prefill/attn_res_block_mix/device/attn_res_block_mix_device_operation.cpp
    deepseek_prefill/attn_res_block_mix/device/attn_res_block_mix_program_factory.cpp
    deepseek_prefill/attn_res_block_stats/attn_res_block_stats.cpp
    deepseek_prefill/attn_res_block_stats/device/attn_res_block_stats_device_operation.cpp
    deepseek_prefill/attn_res_block_stats/device/attn_res_block_stats_program_factory.cpp
    deepseek_prefill/attn_res_gather_softmax/attn_res_gather_softmax.cpp
    deepseek_prefill/attn_res_gather_softmax/device/attn_res_gather_softmax_device_operation.cpp
    deepseek_prefill/attn_res_gather_softmax/device/attn_res_gather_softmax_program_factory.cpp
    deepseek_prefill/combine/combine.cpp
    deepseek_prefill/combine/device/combine_device_operation.cpp
    deepseek_prefill/combine/device/combine_program_factory.cpp
    deepseek_prefill/compressor_state_exchange/compressor_state_exchange.cpp
    deepseek_prefill/compressor_state_exchange/device/compressor_state_select.cpp
    deepseek_prefill/compressor_state_exchange/device/compressor_state_select_program_factory.cpp
    deepseek_prefill/csa_compressor/csa_compressor.cpp
    deepseek_prefill/csa_compressor/device/csa_compressor_device_operation.cpp
    deepseek_prefill/csa_compressor/device/csa_compressor_program_factory.cpp
    deepseek_prefill/dispatch/device/dispatch_device_operation.cpp
    deepseek_prefill/dispatch/device/dispatch_program_factory.cpp
    deepseek_prefill/dispatch/dispatch.cpp
    deepseek_prefill/extract/device/extract_device_operation.cpp
    deepseek_prefill/extract/device/extract_program_factory.cpp
    deepseek_prefill/extract/extract.cpp
    deepseek_prefill/inbound_socket_service_sync/device/inbound_socket_service_sync_device_operation.cpp
    deepseek_prefill/inbound_socket_service_sync/device/inbound_socket_service_sync_program_factory.cpp
    deepseek_prefill/inbound_socket_service_sync/inbound_socket_service_sync.cpp
    deepseek_prefill/insert/device/insert_device_operation.cpp
    deepseek_prefill/insert/device/insert_program_factory.cpp
    deepseek_prefill/insert/insert.cpp
    deepseek_prefill/masked_bincount/device/masked_bincount_device_operation.cpp
    deepseek_prefill/masked_bincount/device/masked_bincount_program_factory.cpp
    deepseek_prefill/masked_bincount/masked_bincount.cpp
    deepseek_prefill/mhc_split_sinkhorn/device/mhc_split_sinkhorn_device_operation.cpp
    deepseek_prefill/mhc_split_sinkhorn/device/mhc_split_sinkhorn_program_factory.cpp
    deepseek_prefill/mhc_split_sinkhorn/mhc_split_sinkhorn.cpp
    deepseek_prefill/moe_fused_swiglu/device/moe_fused_swiglu_device_operation.cpp
    deepseek_prefill/moe_fused_swiglu/device/moe_fused_swiglu_geometry.cpp
    deepseek_prefill/moe_fused_swiglu/device/moe_fused_swiglu_program_factory.cpp
    deepseek_prefill/moe_fused_swiglu/moe_fused_swiglu.cpp
    deepseek_prefill/moe_grouped_topk/device/moe_grouped_topk_device_operation.cpp
    deepseek_prefill/moe_grouped_topk/device/moe_grouped_topk_program_factory.cpp
    deepseek_prefill/moe_grouped_topk/moe_grouped_topk.cpp
    deepseek_prefill/moe_hash_gate/device/moe_hash_gate_device_operation.cpp
    deepseek_prefill/moe_hash_gate/device/moe_hash_gate_program_factory.cpp
    deepseek_prefill/moe_hash_gate/moe_hash_gate.cpp
    deepseek_prefill/moe_padding_config/device/moe_padding_config_device_operation.cpp
    deepseek_prefill/moe_padding_config/moe_padding_config.cpp
    deepseek_prefill/offset_cumsum/device/offset_cumsum_device_operation.cpp
    deepseek_prefill/offset_cumsum/device/offset_cumsum_program_factory.cpp
    deepseek_prefill/offset_cumsum/offset_cumsum.cpp
    deepseek_prefill/outbound_socket_service_sync/device/outbound_socket_service_sync_device_operation.cpp
    deepseek_prefill/outbound_socket_service_sync/device/outbound_socket_service_sync_program_factory.cpp
    deepseek_prefill/outbound_socket_service_sync/outbound_socket_service_sync.cpp
    deepseek_prefill/pack_scaled_fp8_kv_cache/device/pack_scaled_fp8_kv_cache_device_operation.cpp
    deepseek_prefill/pack_scaled_fp8_kv_cache/device/pack_scaled_fp8_kv_cache_program_factory.cpp
    deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache.cpp
    deepseek_prefill/per_token_cast_back/device/per_token_cast_back_device_operation.cpp
    deepseek_prefill/per_token_cast_back/device/per_token_cast_back_program_factory.cpp
    deepseek_prefill/per_token_cast_back/per_token_cast_back.cpp
    deepseek_prefill/per_token_cast_to_fp8/device/per_token_cast_to_fp8_device_operation.cpp
    deepseek_prefill/per_token_cast_to_fp8/device/per_token_cast_to_fp8_program_factory.cpp
    deepseek_prefill/per_token_cast_to_fp8/per_token_cast_to_fp8.cpp
    deepseek_prefill/post_combine_reduce/device/post_combine_reduce_device_operation.cpp
    deepseek_prefill/post_combine_reduce/device/post_combine_reduce_program_factory.cpp
    deepseek_prefill/post_combine_reduce/post_combine_reduce.cpp
    deepseek_prefill/rotary_embedding_indexed/device/rotary_embedding_indexed_device_operation.cpp
    deepseek_prefill/rotary_embedding_indexed/rotary_embedding_indexed.cpp
    deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_device_operation.cpp
    deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_program_factory.cpp
    deepseek_prefill/unified_routed_expert_ffn/unified_routed_expert_ffn.cpp
    deepseek_prefill/update_padded_kv_cache/device/update_padded_kv_cache_device_operation.cpp
    deepseek_prefill/update_padded_kv_cache/update_padded_kv_cache.cpp
    deepseek_prefill/zero_padded_kv_cache/device/zero_padded_kv_cache_device_operation.cpp
    deepseek_prefill/zero_padded_kv_cache/zero_padded_kv_cache.cpp
    grid_sample/device/grid_sample_bilinear_program_factory.cpp
    grid_sample/device/grid_sample_device_operation.cpp
    grid_sample/device/grid_sample_nearest_program_factory.cpp
    grid_sample/device/grid_sample_utils.cpp
    grid_sample/grid_sample.cpp
    grid_sample/grid_sample_prepare_grid.cpp
    high_bw_all_gather/device/high_bw_all_gather_device_operation.cpp
    high_bw_all_gather/device/high_bw_all_gather_fabric_factory.cpp
    high_bw_all_gather/high_bw_all_gather.cpp
    indexer_score/device/indexer_score_device_operation.cpp
    indexer_score/device/indexer_score_program_factory.cpp
    indexer_score/device/ring_indexer_score_dsa_program_factory.cpp
    kda/affine_exclusive_scan/affine_exclusive_scan.cpp
    kda/affine_exclusive_scan/device/affine_exclusive_scan_device_operation.cpp
    kda/affine_exclusive_scan/device/affine_exclusive_scan_program_factory.cpp
    kda/chain_affine_transforms/chain_affine_transforms.cpp
    kda/chain_affine_transforms/device/chain_affine_transforms_device_operation.cpp
    kda/chain_affine_transforms/device/chain_affine_transforms_program_factory.cpp
    kda/entry_correction/device/entry_correction_device_operation.cpp
    kda/entry_correction/device/entry_correction_program_factory.cpp
    kda/entry_correction/entry_correction.cpp
    kda/factory/kda_factory_utils.cpp
    kda/indexed_entry_copy/device/indexed_entry_copy_device_operation.cpp
    kda/indexed_entry_copy/device/indexed_entry_copy_program_factory.cpp
    kda/indexed_entry_copy/indexed_entry_copy.cpp
    kda/kda_performance_model.cpp
    kda/prepare_chunk_recurrence/device/prepare_chunk_recurrence_device_operation.cpp
    kda/prepare_chunk_recurrence/device/prepare_chunk_recurrence_program_factory.cpp
    kda/prepare_chunk_recurrence/prepare_chunk_recurrence.cpp
    kda/qkv_causal_conv1d_silu/device/qkv_causal_conv1d_silu_device_operation.cpp
    kda/qkv_causal_conv1d_silu/device/qkv_causal_conv1d_silu_program_factory.cpp
    kda/qkv_causal_conv1d_silu/qkv_causal_conv1d_silu.cpp
    kda/recurrent_chunk_scan/device/recurrent_chunk_scan_device_operation.cpp
    kda/recurrent_chunk_scan/device/recurrent_chunk_scan_program_factory.cpp
    kda/recurrent_chunk_scan/recurrent_chunk_scan.cpp
    kda/sigmoid_gated_rms_norm/device/sigmoid_gated_rms_norm_device_operation.cpp
    kda/sigmoid_gated_rms_norm/device/sigmoid_gated_rms_norm_program_factory.cpp
    kda/sigmoid_gated_rms_norm/sigmoid_gated_rms_norm.cpp
    ring_attention_all_gather_async/device/ring_attention_all_gather_async_device_operation.cpp
    ring_attention_all_gather_async/device/ring_attention_all_gather_async_multi_core_with_workers_program_factory.cpp
    ring_attention_all_gather_async/ring_attention_all_gather_async.cpp
    rotate/device/rotate_bilinear_program_factory.cpp
    rotate/device/rotate_device_operation.cpp
    rotate/device/rotate_nearest_program_factory.cpp
    rotate/rotate.cpp
    topk_large_indices/device/topk_large_indices_device_operation.cpp
    topk_large_indices/device/topk_large_indices_program_factory.cpp
    upsample/device/upsample_bilinear_program_factory_multicore.cpp
    upsample/device/upsample_common.cpp
    upsample/device/upsample_device_operation.cpp
    upsample/device/upsample_nearest_float_program_factory.cpp
    upsample/device/upsample_program_factory_multicore_interleaved.cpp
    upsample/device/upsample_program_factory_multicore_sharded.cpp
    upsample/upsample.cpp
)
set_source_files_properties(
    ${TTNN_OP_EXPERIMENTAL_QUASAR_CLONED_SRCS}
    PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION
            ON
)
list(APPEND TTNN_OP_EXPERIMENTAL_QUASAR_SRCS ${TTNN_OP_EXPERIMENTAL_QUASAR_CLONED_SRCS})

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/quasar/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_EXPERIMENTAL_QUASAR_NANOBIND_SRCS
    quasar_nanobind.cpp
    pad/pad_nanobind.cpp
    tilize/tilize_nanobind.cpp
    move/move_nanobind.cpp
    untilize_with_unpadding/untilize_with_unpadding_nanobind.cpp
    slice/slice_nanobind.cpp
    transpose/transpose_nanobind.cpp
    reshard/reshard_nanobind.cpp
    pool_generic/generic_pools_nanobind.cpp
    conv2d/conv2d_nanobind.cpp
    padded_slice/padded_slice_nanobind.cpp
    slice_write/slice_write_nanobind.cpp
    matmul/matmul_nanobind.cpp
    binary/binary_nanobind.cpp
    fold/fold_nanobind.cpp
    to_memory_config/to_memory_config_nanobind.cpp
    reshape_view/reshape_nanobind.cpp
    untilize/untilize_nanobind.cpp
    tilize_with_val_padding/tilize_with_val_padding_nanobind.cpp
    to_layout/to_layout_nanobind.cpp
    reallocate/reallocate_nanobind.cpp
    to_device/to_device_nanobind.cpp
    reduction/generic/std_var_nanobind.cpp
    sharded_to_interleaved/sharded_to_interleaved_nanobind.cpp
    interleaved_to_sharded/interleaved_to_sharded_nanobind.cpp
    softmax/softmax_nanobind.cpp
    batch_norm/batch_norm_nanobind.cpp
    # transformer (nested ttnn.experimental.quasar.transformer submodule)
    transformer/transformer_nanobind.cpp
    transformer/sdpa_decode/sdpa_decode_nanobind.cpp
    transformer/sdpa/sdpa_nanobind.cpp
    # Cloned from conv/pool/experimental/ccl/deepseek_prefill/kda/etc.
    adaptive_pool/adaptive_pools_nanobind.cpp
    cnn/convert_to_chw/convert_to_chw_nanobind.cpp
    cnn/convert_to_hwc/convert_to_hwc_nanobind.cpp
    conv1d/conv1d_nanobind.cpp
    conv3d/conv3d_nanobind.cpp
    conv_transpose2d/conv_transpose2d_nanobind.cpp
    deepseek_prefill/attn_res_block_mix/attn_res_block_mix_nanobind.cpp
    deepseek_prefill/attn_res_block_stats/attn_res_block_stats_nanobind.cpp
    deepseek_prefill/attn_res_gather_softmax/attn_res_gather_softmax_nanobind.cpp
    deepseek_prefill/combine/combine_nanobind.cpp
    deepseek_prefill/compressor_state_exchange/compressor_state_exchange_nanobind.cpp
    deepseek_prefill/csa_compressor/csa_compressor_nanobind.cpp
    deepseek_prefill/dispatch/dispatch_nanobind.cpp
    deepseek_prefill/extract/extract_nanobind.cpp
    deepseek_prefill/inbound_socket_service_sync/inbound_socket_service_sync_nanobind.cpp
    deepseek_prefill/insert/insert_nanobind.cpp
    deepseek_prefill/masked_bincount/masked_bincount_nanobind.cpp
    deepseek_prefill/mhc_split_sinkhorn/mhc_split_sinkhorn_nanobind.cpp
    deepseek_prefill/moe_fused_swiglu/moe_fused_swiglu_nanobind.cpp
    deepseek_prefill/moe_grouped_topk/moe_grouped_topk_nanobind.cpp
    deepseek_prefill/moe_hash_gate/moe_hash_gate_nanobind.cpp
    deepseek_prefill/moe_padding_config/moe_padding_config_nanobind.cpp
    deepseek_prefill/offset_cumsum/offset_cumsum_nanobind.cpp
    deepseek_prefill/outbound_socket_service_sync/outbound_socket_service_sync_nanobind.cpp
    deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache_nanobind.cpp
    deepseek_prefill/per_token_cast_back/per_token_cast_back_nanobind.cpp
    deepseek_prefill/per_token_cast_to_fp8/per_token_cast_to_fp8_nanobind.cpp
    deepseek_prefill/post_combine_reduce/post_combine_reduce_nanobind.cpp
    deepseek_prefill/rotary_embedding_indexed/rotary_embedding_indexed_nanobind.cpp
    deepseek_prefill/unified_routed_expert_ffn/unified_routed_expert_ffn_nanobind.cpp
    deepseek_prefill/update_padded_kv_cache/update_padded_kv_cache_nanobind.cpp
    deepseek_prefill/zero_padded_kv_cache/zero_padded_kv_cache_nanobind.cpp
    grid_sample/grid_sample_nanobind.cpp
    high_bw_all_gather/high_bw_all_gather_nanobind.cpp
    indexer_score/indexer_score_nanobind.cpp
    kda/affine_exclusive_scan/affine_exclusive_scan_nanobind.cpp
    kda/chain_affine_transforms/chain_affine_transforms_nanobind.cpp
    kda/entry_correction/entry_correction_nanobind.cpp
    kda/indexed_entry_copy/indexed_entry_copy_nanobind.cpp
    kda/kda_nanobind.cpp
    kda/prepare_chunk_recurrence/prepare_chunk_recurrence_nanobind.cpp
    kda/qkv_causal_conv1d_silu/qkv_causal_conv1d_silu_nanobind.cpp
    kda/recurrent_chunk_scan/recurrent_chunk_scan_nanobind.cpp
    kda/sigmoid_gated_rms_norm/sigmoid_gated_rms_norm_nanobind.cpp
    ring_attention_all_gather_async/ring_attention_all_gather_async_nanobind.cpp
    rotate/rotate_nanobind.cpp
    topk_large_indices/topk_large_indices_nanobind.cpp
    upsample/upsample_nanobind.cpp
)
