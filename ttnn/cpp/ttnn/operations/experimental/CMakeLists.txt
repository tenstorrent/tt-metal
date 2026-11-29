# experimental/ is one physical directory shared by many teams' ops, so this
# file is jointly owned by every team (or named individual, for ops without a
# team owner) with a subdirectory listed below (see CODEOWNERS) rather than
# by ttnn-core. Any of those owners can add/remove their own experimental ops
# here and self-approve, without ttnn-core or infra needing to be pinged, and
# without touching ttnn/CMakeLists.txt.
#
# Everything under experimental/ is migrated in here now except transformer/,
# which is one CMake target spanning multiple teams' code and needs an
# actual target split before ownership can split too.
#
# A number of the ops below have no team-specific CODEOWNERS rule at all and
# fall back to the generic ops-leads catch-all — that's the status quo, kept
# as-is here rather than guessed at. metalium-developers-ops-leads is listed
# on this file for exactly that reason, not because it's the deliberate,
# active owner of those ops.

# metalium-developers-convolutions
add_subdirectory(adaptive_pool)
add_subdirectory(conv3d)
add_subdirectory(cnn)

# metalium-developers-ops-data-movement
add_subdirectory(ccl)
add_subdirectory(ccl/moe_gpt)

# metalium-developers-mmfusedreduce
add_subdirectory(matmul)
add_subdirectory(matmul_decode)
add_subdirectory(quasar)
add_subdirectory(reduction)

# metalium-developers-sdpa
add_subdirectory(high_bw_all_gather)
add_subdirectory(indexer_score)
add_subdirectory(kda)
add_subdirectory(sparse_kv_push)
add_subdirectory(topk_large_indices)

# metallium-maintainers-llama-models
add_subdirectory(indexed_page_cache)
add_subdirectory(paged_cache)

# Gemma4 model owners
add_subdirectory(gemma4)

# metalium-developers-external-experience
add_subdirectory(isin)

# cglagovichTT, jonathansuTT (named individuals, not a team)
add_subdirectory(minimal_matmul)
add_subdirectory(rgb_to_yuv)

# mstaletovic (named individual): the MoE block's prefill ops
add_subdirectory(moe_block)

# Jointly owned by convolutions + ops-data-movement — already covered by this
# file's CODEOWNERS union above, so no separate decision was needed to fold
# these in.
add_subdirectory(padded_slice)
add_subdirectory(slice_write)

# No team-specific CODEOWNERS rule — falls back to the ops-leads catch-all
# today. Kept as the status quo owner rather than guessed at.
add_subdirectory(bcast_to)
add_subdirectory(copy)
add_subdirectory(deepseek/mla/matmul_wo)
add_subdirectory(deepseek/hyperconnection)
add_subdirectory(deepseek/mix_streams)
add_subdirectory(deepseek/csa_pool)
add_subdirectory(deepseek/engram_gate)
add_subdirectory(deepseek/engram_gate_prefill)
add_subdirectory(deepseek/fused_lightning_select_kv)
add_subdirectory(deepseek/build_candidate_pool)
add_subdirectory(deepseek/merge_select_kv)
add_subdirectory(deepseek/flash_mqa_decode)
add_subdirectory(deepseek/attention_qkv_decode)
add_subdirectory(deepseek/all_gather_for_matmul)
add_subdirectory(deepseek/width_sharded_all_reduce)
add_subdirectory(deepseek/sharded_rmsnorm)
add_subdirectory(deepseek/step_context)
add_subdirectory(deepseek/ring_fixup)
add_subdirectory(deepseek/sample_candidates)
add_subdirectory(deepseek/compress_pool_decode)
add_subdirectory(deepseek/moe/deepseek_moe_gate)
add_subdirectory(deepseek/moe/fused_experts)
add_subdirectory(deepseek/moe/generalized_moe_gate)
add_subdirectory(deepseek/moe/moe_gate_mm)
add_subdirectory(deepseek_moe_post_combine_tilize)
add_subdirectory(dropout)
add_subdirectory(fft)
add_subdirectory(fused_msda)
add_subdirectory(modulated_deform_conv2d)
add_subdirectory(multi_scale_deformable_attn)
add_subdirectory(nomic_embed_text_v2_moe/routed_combine)
add_subdirectory(nomic_embed_text_v2_moe/grouped_matmul_w1)
add_subdirectory(nomic_embed_text_v2_moe/grouped_matmul_w2)
add_subdirectory(nomic_embed_text_v2_moe/pirotski_matmul)
add_subdirectory(nomic_embed_text_v2_moe/routing_metadata)
add_subdirectory(nomic_embed_text_v2_moe/router_front_end)
add_subdirectory(plusone)
add_subdirectory(reshape)
add_subdirectory(ssm)
add_subdirectory(tensor_prefetcher)
add_subdirectory(test)
add_subdirectory(topk_router_gpt)

# Umbrella target for everything migrated into this file: ttnncpp links this
# one target instead of enumerating these op libraries itself. Add/remove
# entries here when adding/removing one of the ops above — never in
# ttnn/CMakeLists.txt.
add_library(ttnn_op_experimental_shared INTERFACE)
add_library(TTNN::Ops::Experimental ALIAS ttnn_op_experimental_shared)
target_link_libraries(
    ttnn_op_experimental_shared
    INTERFACE
        TTNN::Ops::Experimental::AdaptivePool
        TTNN::Ops::Experimental::Conv3d
        TTNN::Ops::Experimental::CNN
        TTNN::Ops::Experimental::CCL
        TTNN::Ops::Experimental::MoEGPT
        TTNN::Ops::Experimental::Matmul
        TTNN::Ops::Experimental::MatmulDecode
        TTNN::Ops::Experimental::Quasar
        TTNN::Ops::Experimental::Reduction
        TTNN::Ops::Experimental::HighBwAllGather
        TTNN::Ops::Experimental::IndexerScore
        TTNN::Ops::Experimental::KDA
        TTNN::Ops::Experimental::SparseKvPush
        TTNN::Ops::Experimental::TopkLargeIndices
        TTNN::Ops::Experimental::Gemma4
        TTNN::Ops::Experimental::IndexedPageCache
        TTNN::Ops::Experimental::PagedCache
        TTNN::Ops::Experimental::IsIn
        TTNN::Ops::Experimental::MinimalMatmul
        TTNN::Ops::Experimental::RgbToYuv
        TTNN::Ops::Experimental::MoEBlock
        TTNN::Ops::Experimental::PaddedSlice
        TTNN::Ops::Experimental::SliceWrite
        TTNN::Ops::Experimental::BcastTo
        TTNN::Ops::Experimental::Copy
        TTNN::Ops::Experimental::Deepseek::MLA::Matmul_WO
        TTNN::Ops::Experimental::DeepSeek::HyperConnection
        TTNN::Ops::Experimental::DeepSeek::MixStreams
        TTNN::Ops::Experimental::DeepSeek::CsaPool
        TTNN::Ops::Experimental::DeepSeek::EngramGate
        TTNN::Ops::Experimental::DeepSeek::EngramGatePrefill
        TTNN::Ops::Experimental::DeepSeek::FusedLightningSelectKv
        TTNN::Ops::Experimental::DeepSeek::BuildCandidatePool
        TTNN::Ops::Experimental::DeepSeek::MergeSelectKv
        TTNN::Ops::Experimental::DeepSeek::FlashMqaDecode
        TTNN::Ops::Experimental::DeepSeek::AttentionQkvDecode
        TTNN::Ops::Experimental::DeepSeek::AllGatherForMatmul
        TTNN::Ops::Experimental::DeepSeek::WidthShardedAllReduce
        TTNN::Ops::Experimental::DeepSeek::ShardedRmsNorm
        TTNN::Ops::Experimental::DeepSeek::StepContext
        TTNN::Ops::Experimental::DeepSeek::RingFixup
        TTNN::Ops::Experimental::DeepSeek::SampleCandidates
        TTNN::Ops::Experimental::DeepSeek::CompressPoolDecode
        TTNN::Ops::Experimental::DeepSeek::MoE::DeepSeekMoeGate
        TTNN::Ops::Experimental::DeepSeek::MoE::FusedExperts
        TTNN::Ops::Experimental::DeepSeek::MoE::GeneralizedMoeGate
        TTNN::Ops::Experimental::DeepSeek::MoE::MoEGateMM
        TTNN::Ops::Experimental::DeepseekMoEPostCombineTilize
        TTNN::Ops::Experimental::Dropout
        TTNN::Ops::Experimental::FFT
        TTNN::Ops::Experimental::FusedMSDA
        TTNN::Ops::Experimental::ModulatedDeformConv2d
        TTNN::Ops::Experimental::MultiScaleDeformableAttn
        TTNN::Ops::Experimental::NomicEmbedTextV2Moe::RoutedCombine
        TTNN::Ops::Experimental::NomicEmbedTextV2Moe::GroupedMatmulW1
        TTNN::Ops::Experimental::NomicEmbedTextV2Moe::GroupedMatmulW2
        TTNN::Ops::Experimental::NomicEmbedTextV2Moe::PirotskiMatmul
        TTNN::Ops::Experimental::NomicEmbedTextV2Moe::RoutingMetadata
        TTNN::Ops::Experimental::NomicEmbedTextV2Moe::RouterFrontEnd
        TTNN::Ops::Experimental::PlusOne
        TTNN::Ops::Experimental::Reshape
        TTNN::Ops::Experimental::SSM
        TTNN::Ops::Experimental::TensorPrefetcher
        TTNN::Ops::Experimental::Test
        TTNN::Ops::Experimental::TopkRouterGpt
)

# target_link_libraries() alone is not enough: per the CMake docs, an OBJECT
# library named in a target's INTERFACE_LINK_LIBRARIES (as these leaves are,
# via the INTERFACE keyword above) is treated as a plain Interface Library by
# further consumers — only usage requirements propagate, not its compiled
# objects. So with the default LIB_TYPE=OBJECT, ttnncpp would silently end up
# without these ops' code (undefined symbols at final link time). Splice the
# object files in directly via generator expression so they still land in
# whatever ultimately links this umbrella target. TARGET_OBJECTS resolves to
# nothing (and is harmless) for leaves that aren't OBJECT libraries — e.g.
# SHARED or STATIC, both of which ttnn can compile these as depending on
# build options — so this is safe unconditionally.
target_sources(
    ttnn_op_experimental_shared
    INTERFACE
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::AdaptivePool>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Conv3d>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::CNN>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::CCL>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::MoEGPT>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Matmul>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::MatmulDecode>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Quasar>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Reduction>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::HighBwAllGather>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::IndexerScore>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::SparseKvPush>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::TopkLargeIndices>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Gemma4>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::IndexedPageCache>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::PagedCache>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::IsIn>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::MinimalMatmul>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::RgbToYuv>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::MoEBlock>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::PaddedSlice>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::SliceWrite>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::BcastTo>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Copy>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Deepseek::MLA::Matmul_WO>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::HyperConnection>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::MixStreams>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::CsaPool>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::EngramGate>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::EngramGatePrefill>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::FusedLightningSelectKv>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::BuildCandidatePool>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::MergeSelectKv>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::FlashMqaDecode>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::AttentionQkvDecode>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::AllGatherForMatmul>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::WidthShardedAllReduce>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::ShardedRmsNorm>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::StepContext>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::RingFixup>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::SampleCandidates>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::CompressPoolDecode>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::MoE::DeepSeekMoeGate>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::MoE::FusedExperts>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::MoE::GeneralizedMoeGate>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepSeek::MoE::MoEGateMM>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::DeepseekMoEPostCombineTilize>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Dropout>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::FFT>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::FusedMSDA>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::ModulatedDeformConv2d>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::MultiScaleDeformableAttn>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::NomicEmbedTextV2Moe::RoutedCombine>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::NomicEmbedTextV2Moe::GroupedMatmulW1>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::NomicEmbedTextV2Moe::GroupedMatmulW2>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::NomicEmbedTextV2Moe::PirotskiMatmul>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::NomicEmbedTextV2Moe::RoutingMetadata>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::NomicEmbedTextV2Moe::RouterFrontEnd>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::PlusOne>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Reshape>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::SSM>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::TensorPrefetcher>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::Test>
        $<TARGET_OBJECTS:TTNN::Ops::Experimental::TopkRouterGpt>
)
