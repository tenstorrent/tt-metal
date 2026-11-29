// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "experimental_nanobind.hpp"

#include <nanobind/nanobind.h>

#include "ttnn/operations/generic/generic_op_nanobind.hpp"

#include "ttnn/operations/experimental/adaptive_pool/adaptive_pools_nanobind.hpp"
#include "ttnn/operations/experimental/cnn/convert_to_chw/convert_to_chw_nanobind.hpp"
#include "ttnn/operations/experimental/cnn/convert_to_hwc/convert_to_hwc_nanobind.hpp"
#include "ttnn/operations/experimental/conv3d/conv3d_nanobind.hpp"
#include "ttnn/operations/experimental/reduction/fast_reduce_nc/fast_reduce_nc_nanobind.hpp"
#include "ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc/deepseek_moe_fast_reduce_nc_nanobind.hpp"
#include "ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc_fused/deepseek_moe_fast_reduce_nc_fused_nanobind.hpp"
#include "ttnn/operations/experimental/reduction/integral_image/intimg_nanobind.hpp"
#include "ttnn/operations/experimental/reduction/deepseek_grouped_gate/deepseek_grouped_gate_nanobind.hpp"
#include "ttnn/operations/experimental/slice_write/slice_write_nanobind.hpp"
#include "ttnn/operations/experimental/ssm/hc_sum_reduce/hc_sum_reduce_nanobind.hpp"
#include "ttnn/operations/experimental/ssm/prefix_scan/prefix_scan_nanobind.hpp"
#include "ttnn/operations/experimental/ssm/repeat_and_interleave_eltwise_mul/repeat_and_interleave_eltwise_mul_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/concatenate_heads/concatenate_heads_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/create_qkv_heads/create_qkv_heads_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/create_qkv_heads_from_separate_tensors/create_qkv_heads_from_separate_tensors_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_concat_heads/nlp_concat_heads_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_concat_heads_decode/nlp_concat_heads_decode_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_concat_heads_boltz/nlp_concat_heads_boltz_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads_decode/nlp_create_qkv_heads_decode_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads_falcon7b/nlp_create_qkv_heads_falcon7b_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads_vit/nlp_create_qkv_heads_vit_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads_segformer/nlp_create_qkv_heads_segformer_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads_boltz/nlp_create_qkv_heads_boltz_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/nlp_kv_cache_load_slice/nlp_kv_cache_load_slice_nanobind.hpp"
#include "ttnn/operations/experimental/indexed_page_cache/indexed_page_cache_nanobind.hpp"
#include "ttnn/operations/experimental/paged_cache/paged_cache_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/fused_distributed_rmsnorm/rmsnorm_distributed_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/dit_layernorm_pre_all_gather/dit_layernorm_pre_all_gather_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/dit_layernorm_post_all_gather/dit_layernorm_post_all_gather_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/dit_minimal_matmul_addcmul_fused/dit_minimal_matmul_addcmul_fused_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/dit_rms_norm_unary_fused/dit_rms_norm_unary_fused_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding/rotary_embedding_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_hf/rotary_embedding_hf_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_llama_fused_qk/rotary_embedding_llama_fused_qk_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/fused_partial_rope/fused_partial_rope_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/rotate_half/rotate_half_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/split_query_key_value_and_split_heads/split_query_key_value_and_split_heads_nanobind.hpp"
#include "ttnn/operations/experimental/copy/typecast/typecast_nanobind.hpp"
#include "ttnn/operations/experimental/matmul/attn_matmul/attn_matmul_nanobind.hpp"
#include "ttnn/operations/experimental/matmul/group_attn_matmul/group_attn_matmul_nanobind.hpp"
#include "ttnn/operations/experimental/matmul_decode/matmul_decode_nanobind.hpp"
#include "ttnn/operations/experimental/ccl/ccl_experimental_nanobind.hpp"
#include "ttnn/operations/experimental/ccl/fabric_mux/fabric_mux_nanobind.hpp"
#include "ttnn/operations/experimental/plusone/plusone_nanobind.hpp"
#include "ttnn/operations/experimental/fft/fft_nanobind.hpp"
#include "ttnn/operations/experimental/quasar/quasar_nanobind.hpp"
#include "ttnn/operations/experimental/dropout/dropout_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/inbound_socket_service_sync/inbound_socket_service_sync_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/kv_fabric_push/kv_fabric_push_nanobind.hpp"
#include "ttnn/operations/experimental/rgb_to_yuv/rgb_to_yuv_nanobind.hpp"
#include "ttnn/operations/experimental/bcast_to/bcast_to_nanobind.hpp"
#include "ttnn/operations/experimental/multi_scale_deformable_attn/multi_scale_deformable_attn_nanobind.hpp"
#include "ttnn/operations/experimental/fused_msda/fused_msda_nanobind.hpp"
#include "ttnn/operations/experimental/nomic_embed_text_v2_moe/routed_combine/routed_combine_nanobind.hpp"
#include "ttnn/operations/experimental/nomic_embed_text_v2_moe/grouped_matmul_w1/grouped_matmul_w1_nanobind.hpp"
#include "ttnn/operations/experimental/nomic_embed_text_v2_moe/grouped_matmul_w2/grouped_matmul_w2_nanobind.hpp"
#include "ttnn/operations/experimental/nomic_embed_text_v2_moe/pirotski_matmul/pirotski_matmul_nanobind.hpp"
#include "ttnn/operations/experimental/nomic_embed_text_v2_moe/routing_metadata/routing_metadata_nanobind.hpp"
#include "ttnn/operations/experimental/nomic_embed_text_v2_moe/router_front_end/router_front_end_nanobind.hpp"
#include "ttnn/operations/experimental/modulated_deform_conv2d/modulated_deform_conv2d_nanobind.hpp"
#include "ttnn/operations/experimental/reshape/view_nanobind.hpp"
#include "ttnn/operations/experimental/transformer/all_reduce_create_qkv_heads/all_reduce_create_qkv_heads_nanobind.hpp"
#include "ttnn/operations/experimental/padded_slice/padded_slice_nanobind.hpp"
#include "ttnn/operations/experimental/tensor_prefetcher/tensor_prefetcher_nanobind.hpp"
#include "ttnn/operations/experimental/test/hang_device/hang_device_operation_nanobind.hpp"
#include "ttnn/operations/experimental/test/prefetcher_consumer/dram_prefetcher_consumer_nanobind.hpp"
#include "ttnn/operations/experimental/minimal_matmul/minimal_matmul_nanobind.hpp"
#include "ttnn/operations/experimental/isin/isin_nanobind.hpp"
#include "ttnn/operations/experimental/minimal_matmul/minimal_matmul_split_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/moe/moe_gate_mm/moe_gate_mm_nanobind.hpp"
#include "ttnn/operations/experimental/topk_router_gpt/topk_router_gpt_nanobind.hpp"
#include "ttnn/operations/experimental/topk_large_indices/topk_large_indices_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/mla/matmul_wo/matmul_wo_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/moe/deepseek_moe_gate/deepseek_moe_gate_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/moe/generalized_moe_gate/generalized_moe_gate_nanobind.hpp"
#include "ttnn/operations/experimental/indexer_score/indexer_score_nanobind.hpp"
#include "ttnn/operations/experimental/gemma4/sliding_ring_sdpa/sliding_ring_sdpa_nanobind.hpp"
#include "ttnn/operations/experimental/kda/kda_nanobind.hpp"
#include "ttnn/operations/experimental/ccl/moe_gpt/moe_gpt_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/dispatch/dispatch_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/dispatch_fabric2d/dispatch_fabric2d_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/combine/combine_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/combine_fabric2d/combine_fabric2d_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/compressor_state_exchange/compressor_state_exchange_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/csa_compressor/csa_compressor_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/routed_expert_ffn/routed_expert_ffn_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/unified_routed_expert_ffn_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/fused_experts_prefill/fused_experts_prefill_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/moe_fused_swiglu/moe_fused_swiglu_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/hybrid_routed_expert_ffn/hybrid_routed_expert_ffn_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_moe_post_combine_tilize/deepseek_moe_post_combine_tilize_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/post_combine_reduce_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/masked_bincount/masked_bincount_nanobind.hpp"
#include "ttnn/operations/experimental/high_bw_all_gather/high_bw_all_gather_nanobind.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/sparse_kv_push_nanobind.hpp"
#include "ttnn/operations/experimental/moe_block/moe_block_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/offset_cumsum/offset_cumsum_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/moe_padding_config/moe_padding_config_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/outbound_socket_service_sync/outbound_socket_service_sync_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/mhc_split_sinkhorn/mhc_split_sinkhorn_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/per_token_cast_to_fp8/per_token_cast_to_fp8_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/per_token_cast_back/per_token_cast_back_nanobind.hpp"
#include "ttnn/operations/experimental/fusion/fusion_dispatch_op_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/extract/extract_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/insert/insert_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/moe_grouped_topk/moe_grouped_topk_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/moe_hash_gate/moe_hash_gate_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/update_padded_kv_cache_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/zero_padded_kv_cache/zero_padded_kv_cache_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/rotary_embedding_indexed/rotary_embedding_indexed_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/attn_res_block_mix/attn_res_block_mix_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/attn_res_block_stats/attn_res_block_stats_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/attn_res_gather_softmax/attn_res_gather_softmax_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/attn_res_weighted_reduce_nc/attn_res_weighted_reduce_nc_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/moe/fused_experts/fused_experts_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/hyperconnection/fused_hyperconnection_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/mix_streams/mix_streams_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/csa_pool/csa_pool_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/engram_gate/engram_gate_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/engram_gate_prefill/engram_gate_prefill_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/fused_lightning_select_kv/fused_lightning_select_kv_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/build_candidate_pool/build_candidate_pool_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/merge_select_kv/merge_select_kv_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/flash_mqa_decode/flash_mqa_decode_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/attention_qkv_decode/attention_qkv_decode_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/all_gather_for_matmul/all_gather_for_matmul_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/width_sharded_all_reduce/width_sharded_all_reduce_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/sharded_rmsnorm/sharded_rmsnorm_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/step_context/step_context_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/ring_fixup/ring_fixup_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/sample_candidates/sample_candidates_nanobind.hpp"
#include "ttnn/operations/experimental/deepseek/compress_pool_decode/compress_pool_decode_nanobind.hpp"

namespace ttnn::operations::experimental {

void py_module(nb::module_& mod) {
    ttnn::operations::generic::bind_generic_operation_program_spec(mod);
    ttnn::operations::generic::bind_generic_operation_preparation(mod);
    slice_write::bind_slice_write(mod);
    padded_slice::bind_padded_slice(mod);

    transformer::detail::bind_concatenate_heads(mod);
    transformer::detail::bind_split_qkv(mod);
    transformer::detail::bind_nlp_create_qkv_heads(mod);
    transformer::detail::bind_create_qkv_heads_from_separate_tensors(mod);
    nlp_concat_heads_decode::detail::bind_nlp_concat_heads_decode(mod);
    nlp_concat_heads::detail::bind_nlp_concat_heads(mod);
    transformer::detail::bind_nlp_concat_heads_boltz(mod);
    transformer::detail::bind_nlp_create_qkv_heads_decode(mod);
    transformer::detail::bind_nlp_create_qkv_heads_falcon7b(mod);
    transformer::detail::bind_nlp_create_qkv_heads_vit(mod);
    transformer::detail::bind_nlp_create_qkv_heads_segformer(mod);
    transformer::detail::bind_nlp_create_qkv_heads_boltz(mod);
    transformer::detail::bind_nlp_kv_cache_load_slice(mod);
    transformer::detail::bind_all_reduce_create_qkv_heads(mod);

    transformer::bind_wan_fused_distributed_rmsnorm(mod);
    transformer::bind_dit_layernorm_pre_all_gather(mod);
    transformer::bind_dit_layernorm_post_all_gather(mod);
    transformer::bind_dit_minimal_matmul_addcmul_fused(mod);
    transformer::bind_dit_rms_norm_unary_fused(mod);
    transformer::bind_rotary_embedding(mod);
    transformer::bind_rotary_embedding_hf(mod);
    transformer::bind_rotary_embedding_llama(mod);
    transformer::bind_rotary_embedding_llama_fused_qk(mod);
    transformer::bind_fused_partial_rope(mod);
    transformer::bind_rotate_half(mod);

    create_qkv_heads::detail::bind_create_qkv_heads(mod);

    reduction::detail::bind_fast_reduce_nc(mod);
    reduction::detail::bind_deepseek_moe_fast_reduce_nc(mod);
    reduction::detail::bind_deepseek_moe_fast_reduce_nc_fused(mod);
    reduction::detail::bind_reduction_intimg_operation(mod);
    reduction::detail::bind_deepseek_grouped_gate(mod);

    ssm::detail::bind_prefix_scan(mod);
    ssm::detail::bind_repeat_and_interleave_eltwise_mul(mod);
    ssm::detail::bind_hc_sum_reduce(mod);

    cnn::detail::bind_convert_to_chw(mod);
    cnn::detail::bind_convert_to_hwc(mod);

    ttnn::operations::experimental::conv3d::detail::bind_conv3d(mod);
    adaptive_pool::bind_adaptive_avg_pool2d_operation(mod);
    adaptive_pool::bind_adaptive_max_pool2d_operation(mod);

    copy::detail::bind_typecast(mod);

    indexed_page_cache::detail::bind_experimental_indexed_page_cache_operations(mod);
    paged_cache::detail::bind_experimental_paged_cache_operations(mod);
    matmul::detail::bind_attn_matmul(mod);
    matmul::detail::bind_attn_matmul_from_cache(mod);
    matmul::detail::bind_group_attn_matmul(mod);
    matmul_decode::detail::bind_matmul_decode_operation(mod);
    matmul_decode::detail::bind_matmul_decode_descriptor(mod);
    deepseek_prefill::masked_bincount::detail::bind_experimental_masked_bincount_operation(mod);
    high_bw_all_gather::detail::bind_experimental_high_bw_all_gather_operation(mod);
    sparse_kv_push::detail::bind_experimental_sparse_kv_push_operations(mod);
    deepseek_prefill::combine_fabric2d::detail::bind_experimental_combine_fabric2d_operation(mod);
    deepseek_prefill::dispatch_fabric2d::detail::bind_experimental_dispatch_fabric2d_operation(mod);
    deepseek_prefill::offset_cumsum::detail::bind_experimental_offset_cumsum_operation(mod);
    deepseek_prefill::moe_padding_config::detail::bind_moe_padding_config(mod);
    deepseek_prefill::detail::bind_outbound_socket_service_sync(mod);
    deepseek_prefill::mhc_split_sinkhorn::detail::bind_experimental_mhc_split_sinkhorn_operation(mod);
    deepseek_prefill::detail::bind_post_combine_reduce(mod);
    deepseek_prefill::moe_grouped_topk::detail::bind_moe_grouped_topk(mod);
    deepseek_prefill::moe_hash_gate::detail::bind_moe_hash_gate(mod);
    deepseek_prefill::attn_res_block_mix::detail::bind_attn_res_block_mix(mod);
    deepseek_prefill::attn_res_block_stats::detail::bind_attn_res_block_stats(mod);
    deepseek_prefill::attn_res_gather_softmax::detail::bind_attn_res_gather_softmax(mod);
    deepseek_prefill::attn_res_weighted_reduce_nc::detail::bind_attn_res_weighted_reduce_nc(mod);
    deepseek_prefill::pack_scaled_fp8_kv_cache::detail::bind_pack_scaled_fp8_kv_cache(mod);
    deepseek_prefill::per_token_cast_to_fp8::detail::bind_experimental_per_token_cast_to_fp8_operation(mod);
    deepseek_prefill::per_token_cast_back::detail::bind_experimental_per_token_cast_back_operation(mod);

    plusone::detail::bind_experimental_plusone_operation(mod);
    fft_binding::detail::bind_experimental_fft_operation(mod);

    // Quasar (metal 2.0) ops — creates the ttnn.experimental.quasar submodule.
    quasar::bind_quasar(mod);
    // The MoE block's ops — creates the ttnn.experimental.moe_block submodule.
    moe_block::bind_moe_block(mod);
    dropout::detail::bind_experimental_dropout_operation(mod);
    deepseek_prefill::detail::bind_inbound_socket_service_sync(mod);
    deepseek_prefill::detail::bind_kv_fabric_push(mod);
    ttnn::experimental::detail::bind_rgb_to_yuv(mod);
    reshape::detail::bind_view(mod);

    test::bind_test_hang_device_operation(mod);
    // Before the consumer bench: bind_tensor_prefetcher registers the PrefetcherPipe class the
    // consumer's and validator's signatures name, so binding it first is what makes those
    // signatures print the Python type rather than a mangled C++ one.
    bind_tensor_prefetcher(mod);
    test::bind_test_dram_prefetcher_consumer(mod);

    // CCL ops
    fabric_mux::bind_fabric_mux(mod);
    auto m_experimental_ccl = mod.def_submodule("ccl_experimental", "experimental collective communication operations");
    ccl::py_module(m_experimental_ccl);

    broadcast_to::detail::bind_broadcast_to(mod);
    multi_scale_deformable_attn::detail::bind_multi_scale_deformable_attn(mod);
    fused_msda::detail::bind_fused_msda(mod);
    ttnn::experimental::nomic_embed_text_v2_moe::bind_routed_combine(mod);
    ttnn::experimental::nomic_embed_text_v2_moe::bind_grouped_matmul_w1(mod);
    ttnn::experimental::nomic_embed_text_v2_moe::bind_grouped_matmul_w2(mod);
    ttnn::experimental::nomic_embed_text_v2_moe::bind_pirotski_matmul(mod);
    ttnn::experimental::nomic_embed_text_v2_moe::bind_routing_metadata(mod);
    ttnn::experimental::nomic_embed_text_v2_moe::bind_router_front_end(mod);
    modulated_deform_conv2d::detail::bind_modulated_deform_conv2d(mod);

    minimal_matmul::detail::bind_minimal_matmul(mod);
    minimal_matmul::detail::bind_minimal_matmul_split(mod);

    isin::detail::bind_isin_operation(mod);
    deepseek::moe::detail::bind_moe_gate_mm(mod);
    deepseek::moe::detail::bind_deepseek_moe_gate(mod);
    deepseek::moe::detail::bind_generalized_moe_gate(mod);
    deepseek::moe::detail::bind_fused_experts(mod);
    deepseek::detail::bind_fused_hyperconnection(mod);
    deepseek::detail::bind_mix_streams(mod);
    deepseek::detail::bind_csa_pool_window(mod);
    deepseek::detail::bind_engram_gate(mod);
    deepseek::detail::bind_engram_gate_prefill(mod);
    deepseek::detail::bind_fused_lightning_select_kv(mod);
    deepseek::detail::bind_build_candidate_pool(mod);
    deepseek::detail::bind_merge_select_kv(mod);
    deepseek::detail::bind_flash_mqa_decode(mod);
    deepseek::detail::bind_attention_qkv_decode(mod);
    deepseek::detail::bind_all_gather_for_matmul(mod);
    deepseek::detail::bind_width_sharded_all_reduce(mod);
    deepseek::detail::bind_sharded_rmsnorm(mod);
    deepseek::detail::bind_step_context(mod);
    deepseek::detail::bind_ring_fixup(mod);
    deepseek::detail::bind_sample_candidates(mod);
    deepseek::detail::bind_compress_pool_decode(mod);
    topk_large_indices::detail::bind_topk_large_indices(mod);
    topk_router_gpt::detail::bind_topk_router_gpt(mod);
    deepseek::mla::detail::bind_matmul_wo(mod);
    indexer_score::detail::bind_indexer_score(mod);
    ttnn::experimental::gemma4::bind_sliding_ring_sdpa(mod);
    kda::detail::bind_kda(mod);
    moe_gpt::detail::bind_moe_gpt(mod);

    // DeepSeek prefill MoE operations
    deepseek_prefill::detail::bind_compressor_state_exchange(mod);
    deepseek_prefill::detail::bind_csa_compressor(mod);
    deepseek_prefill::detail::bind_dispatch(mod);
    deepseek_prefill::detail::bind_combine(mod);
    deepseek_prefill::detail::bind_routed_expert_ffn(mod);
    deepseek_prefill::detail::bind_unified_routed_expert_ffn(mod);
    deepseek_prefill::detail::bind_fused_experts_prefill(mod);
    deepseek_prefill::detail::bind_moe_fused_swiglu(mod);
    deepseek_prefill::detail::bind_hybrid_routed_expert_ffn(mod);
    deepseek_prefill::detail::bind_extract(mod);
    deepseek_prefill::detail::bind_insert(mod);
    deepseek_prefill::detail::bind_update_padded_kv_cache(mod);
    deepseek_prefill::detail::bind_zero_padded_kv_cache(mod);
    deepseek_prefill::detail::bind_rotary_embedding_indexed(mod);

    deepseek_moe_post_combine_tilize::detail::bind_deepseek_moe_post_combine_tilize(mod);
    fusion::detail::bind_fusion_dispatch_op(mod);
}

}  // namespace ttnn::operations::experimental
