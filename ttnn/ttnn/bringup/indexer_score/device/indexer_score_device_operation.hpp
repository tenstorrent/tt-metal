// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operation.hpp"
#include "indexer_score_device_operation_types.hpp"
#include "indexer_score_program_factory.hpp"
#include "ring_indexer_score_dsa_program_factory.hpp"

namespace ttnn::operations::bringup::indexer_score {

struct IndexerScoreDeviceOperation {
    using operation_attributes_t = indexer_score::operation_attributes_t;
    using tensor_args_t = indexer_score::tensor_args_t;
    using spec_return_value_t = indexer_score::spec_return_value_t;
    using tensor_return_value_t = indexer_score::tensor_return_value_t;
    // Classic factory for the unfused path (caller pre-gathers K); descriptor-based fused factory when the
    // op subsumes the SP all-gather (attrs.fused_ring set). select_program_factory picks by has_fused_ring().
    using program_factory_t =
        std::variant<program::IndexerScoreProgramFactory, program::RingIndexerScoreDsaMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // Custom hash: runtime values (cache_batch_idx / kv_len / chunk_start_idx) are excluded so they reuse
    // one program; the seq_shard_axes (SP/TP) ARE hashed.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // Re-checks the runtime values that can change on a hit (slot < B, kv_len bounds, chunk_start window).
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    // Matmul-FLOP performance model: reports ideal matmul cycles so tracy's util matches the math-util
    // test's mm_flops/(cores x cycles x peak). FLOPs count causal-valid tiles only.
    static tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> create_op_performance_model(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);

    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& q,
        const Tensor& k,
        const Tensor& weights,
        uint32_t chunk_start_idx,
        uint32_t key_compression_ratio,
        bool apply_relu,
        uint32_t num_groups,
        uint32_t block_size,
        bool synthesize_gate,
        float gate_scale,
        const IndexerScoreProgramConfig& program_config,
        const DeviceComputeKernelConfig& compute_kernel_config,
        std::optional<uint32_t> cache_batch_idx,
        std::optional<uint32_t> kv_len,
        std::vector<uint32_t> seq_shard_axes,
        std::optional<BlockCyclicLayout> block_cyclic,
        uint32_t key_stripe_split = 1);
};

}  // namespace ttnn::operations::bringup::indexer_score

namespace ttnn::experimental::bringup {

// Two public frontends over one shared device op: the lightning indexer's two flavours differ only in
// fixed knobs, so each gets its own callable. Both share the program factory + 3 kernels (flavour = compile-
// time args) and produce a row-major bf16 score. Causality: key t is visible to query s iff
// t < floor((chunk_start + s + 1) / key_compression_ratio).
//
// BLOCK-CYCLIC K LAYOUT: the gathered K cache is a per-SP-shard slab (chunked prefill + SP all-gather), so the
// reader reads it back in natural token order via an invP remap. The interface matches
// ttnn.transformer.sparse_sdpa: the caller names the MESH AXIS the cache was striped over
// (block_cyclic_sp_axis) and passes the per-shard chunk length (block_cyclic_chunk_local); `sp` is DERIVED
// from the mesh shape on that axis, so a caller cannot pass an sp that disagrees with the device.
// block_cyclic_chunk_local must be q_isl (seq sharded only on the SP axis) or tp*q_isl (tp = mesh/sp). Both
// set together, or neither = contiguous K (no remap); sp==1 is the identity.
//
// block_cyclic_cache_tp_sharded (KV dedup): the cache is striped across ALL sp*tp devices, gathered TP-inner then
// SP-outer, so the remap decodes (sp*tp, chunk_local/tp) while the causal geometry stays on (sp, chunk_local).
//
// SEQ SHARD AXES: seq_shard_axes names the mesh axes the query seq is sharded over, outermost (SP ring)
// first: [] = linear device order, [sp] = 1D SP ring, [sp, tp] = 2D SP + TP sub-shard. Seq sharded across
// BOTH axes (chunk_local == tp*q_isl, tp>1) has two forms: seq_shard_axes=[] (flat row-major linearization
// over all devices, exact only for a slab-aligned start), or [sp, tp] (the EXACT block-cyclic geometry that
// adds the TP sub-offset; rotation-safe). A lone SP axis ([sp]) with tp*q_isl is rejected (would miss the
// second axis's seq offset). The two axis roles map internally to (cluster_axis, seq_subshard_axis).

// DeepSeek-V3.2 DSA / GLM-5 (ttnn.experimental.indexer_score_dsa):
//   score[b, 0, s, t] = sum_h relu(q[b,h,s,:] . k[b,0,t,:]) * weights[b,0,s,h]
// q [B,Hi,Sq,D], k [B,1,T,D], weights [B,1,Sq,Hi] -> score [B,1,Sq,T] (all heads relu'd + summed).
// cache_batch_idx/kv_len/chunk_start_idx are re-applied each dispatch and hash-excluded (no recompile); see
// the nanobind docs for their full semantics. OMIT chunk_start_idx on a mesh (deduced as T - sp_ring*Sq).
ttnn::Tensor indexer_score_dsa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    std::optional<uint32_t> chunk_start_idx = std::nullopt,
    uint32_t key_compression_ratio = 1,
    const ttnn::operations::bringup::indexer_score::IndexerScoreProgramConfig& program_config = {},
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    std::optional<uint32_t> cache_batch_idx = std::nullopt,
    std::optional<uint32_t> kv_len = std::nullopt,
    const std::optional<std::vector<uint32_t>>& seq_shard_axes = std::nullopt,
    std::optional<uint32_t> block_cyclic_sp_axis = std::nullopt,
    std::optional<uint32_t> block_cyclic_chunk_local = std::nullopt,
    bool block_cyclic_cache_tp_sharded = false);

// MiniMax-M3 MSA (ttnn.experimental.indexer_score_msa):
//   score[b, g, s, t] = sum_{h in group g} (q[b,h,s,:] . k[b,t,:]) * scale
// Raw dot, no learned gates -- only a 1/sqrt(d) `scale` (synthesized as a constant gate, so no weights
// tensor). q [B,Hi,Sq,D], k [B,1,T,D] -> score [B,num_groups,Sq,T_out].
// num_groups: G output planes (no cross-group sum); G==1 = TP=4 group-aligned (Hi=1/device), G>1 needs all
//   heads resident + k_chunk>=64. block_size: 0 = full [B,G,Sq,T]; >0 = block-max-pool -> [B,G,Sq,T/bs].
// chunk_start_idx / seq_shard_axes / cache_batch_idx / kv_len: same semantics as indexer_score_dsa (the last
// two are runtime, hash-excluded pass-throughs -- no recompile when the slot or valid length changes). MSA
// has no TP sub-shard, so seq_shard_axes takes at most one axis ([sp]).
// block_cyclic_cache_tp_sharded: same KV-dedup key remap as indexer_score_dsa (index_k striped across sp*tp).
// num_groups is required (no default): per-GQA-group selection is MSA's purpose, so the caller must state
// the group count explicitly. It is placed before the defaulted optionals so the signature stays well-formed.
ttnn::Tensor indexer_score_msa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    uint32_t num_groups,
    std::optional<uint32_t> chunk_start_idx = std::nullopt,
    float scale = 1.0f,
    uint32_t block_size = 0,
    const ttnn::operations::bringup::indexer_score::IndexerScoreProgramConfig& program_config = {},
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    std::optional<uint32_t> cache_batch_idx = std::nullopt,
    std::optional<uint32_t> kv_len = std::nullopt,
    const std::optional<std::vector<uint32_t>>& seq_shard_axes = std::nullopt,
    std::optional<uint32_t> block_cyclic_sp_axis = std::nullopt,
    std::optional<uint32_t> block_cyclic_chunk_local = std::nullopt,
    bool block_cyclic_cache_tp_sharded = false);

// FUSED DSA (ttnn.experimental.ring_indexer_score_dsa): subsumes the SP all-gather. Instead of pre-gathering
// K, the caller hands this chip's LOCAL K shard `k_local` [B,1,sll,D] (the all-gather input) plus a
// pre-allocated `k` persistent buffer (the gather output). With cache_batch_idx, k_local may be a multi-slot
// ND-sharded cache and k is [1,1,T,D]; only the selected slot and populated block-cyclic slabs are gathered.
// co-schedules the ring_attention all-gather + the indexer compute, overlapping fabric transport with scoring:
// the reader gates each K band on only the SP shards its tiles land in (per-band overlap, not a coarse whole-
// gather barrier), then scores exactly as indexer_score_dsa. Same score semantics +
// block-cyclic remap as indexer_score_dsa. An integer `cluster_axis` keeps the existing independent axis ring.
// Explicit nullopt selects one direct-neighbor snake ring over the complete 2D mesh, with canonical row-major
// tensor and causal ranks; that mode requires Ring topology, no `seq_subshard_axis` or `block_cyclic_sp_axis`,
// and accepts `block_cyclic_chunk_local` alone with SP equal to the mesh size and chunk_local equal to Q's local
// sequence extent. `ag_multi_device_global_semaphore` are the all-gather's own out-ready semaphores;
// `ag_sub_device_id` scopes the AG worker cores (kept disjoint from the compute rectangle).
ttnn::Tensor ring_indexer_score_dsa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& k_local,
    const std::vector<tt::tt_metal::GlobalSemaphore>& ag_multi_device_global_semaphore,
    std::optional<uint32_t> cluster_axis,
    ttnn::ccl::Topology topology,
    uint32_t num_links = 1,
    std::optional<tt::tt_metal::SubDeviceId> ag_sub_device_id = std::nullopt,
    std::optional<uint32_t> chunk_start_idx = std::nullopt,
    uint32_t key_compression_ratio = 1,
    const ttnn::operations::bringup::indexer_score::IndexerScoreProgramConfig& program_config = {},
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    std::optional<uint32_t> cache_batch_idx = std::nullopt,
    std::optional<uint32_t> kv_len = std::nullopt,
    std::optional<uint32_t> seq_subshard_axis = std::nullopt,
    std::optional<uint32_t> block_cyclic_sp_axis = std::nullopt,
    std::optional<uint32_t> block_cyclic_chunk_local = std::nullopt,
    bool block_cyclic_cache_tp_sharded = false,
    // For trace replay, supplies chunk_start_idx on-device. Mutually exclusive with chunk_start_idx and kv_len.
    const std::optional<ttnn::Tensor>& chunk_start_idx_tensor = std::nullopt,
    // Real-token end (actual_end); caps the derived kv_len at ceil32(valid_end) so a partial chunk scores
    // the same window the scalar path does. Requires chunk_start_idx_tensor.
    const std::optional<ttnn::Tensor>& valid_end_tensor = std::nullopt,
    // Trace-safe cache-slot select: 1-element uint32 USER id; the reader recomposes
    // user_id * index_cache_num_layers + index_cache_layer_idx. Mutually exclusive with cache_batch_idx.
    const std::optional<ttnn::Tensor>& cache_batch_idx_tensor = std::nullopt,
    uint32_t index_cache_num_layers = 1,
    uint32_t index_cache_layer_idx = 0,
    // Bring-up fork option: natural (contiguous) query blocks with a block-cyclic key cache; see
    // operation_attributes_t::natural_query_blocks. Default false = the source's rotation-exact geometry.
    bool natural_query_blocks = false,
    // Bring-up fork block epilogue (opt-in; default 0 / nullopt / false = the program unchanged): blocks of
    // block_keys adjacent logical keys; block_bias [1, 1, Sq, NB] bf16 TILE (nonzero -> the block's scores -inf);
    // block_max_out [1, 1, Sq, NBm] fp32 RM written with each block's max; block_max_pin: +inf at each query's own
    // block. See operation_attributes_t::block_keys / tensor_args_t::block_bias.
    uint32_t block_keys = 0,
    const std::optional<ttnn::Tensor>& block_bias = std::nullopt,
    const std::optional<ttnn::Tensor>& block_max_out = std::nullopt,
    bool block_max_pin = false,
    // Bring-up fork (P.31): natural_query_blocks with the queries' own rows per SP rank; 0 = block_cyclic_chunk_local.
    uint32_t natural_query_rows = 0,
    // Bring-up fork (PB.3A, packed prefill): one lane [lo, hi) of the chunk's tokens (operation_attributes_t); hi 0 =
    // off.
    uint32_t natural_query_lane_lo = 0,
    uint32_t natural_query_lane_hi = 0,
    // Bring-up fork (PB.3A): one ring call over every lane of a packed chunk (operation_attributes_t::lane_rows).
    uint32_t lane_rows = 0,
    const std::vector<uint32_t>& lane_starts = {},
    const std::vector<uint32_t>& lane_kv_lens = {},
    const std::vector<uint32_t>& lane_buffer = {},
    const std::vector<ttnn::Tensor>& k_extra = {},
    const std::vector<ttnn::Tensor>& k_local_extra = {},
    // Bring-up fork (PB.3M): each lane buffer gathered to its own lanes' extent (operation_attributes_t).
    bool lane_own_extent = false,
    // Bring-up fork (PB.7C): per-device query-row ranges (operation_attributes_t::lane_ranges); empty = off.
    const std::vector<uint32_t>& lane_ranges = {},
    // Bring-up fork (PB.KR): every shard of the keys already in k (operation_attributes_t::keys_gathered).
    bool keys_gathered = false,
    // Bring-up fork (PB.FBM): block maxes on the compute kernel (operation_attributes_t::block_max_compute).
    bool block_max_compute = false,
    // cluster_axis=None only: the mesh axis outermost in the K-ownership / causal rank order. 0 = row-major,
    // 1 = column-major. Pass the SP axis when Q, K and the cache are SP-major.
    uint32_t full_mesh_outer_axis = 0);

}  // namespace ttnn::experimental::bringup
