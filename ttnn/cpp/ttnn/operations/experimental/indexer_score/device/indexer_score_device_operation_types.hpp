// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/block_cyclic_layout.hpp"  // ttnn::prim::BlockCyclicLayout (shared)
#include "ttnn/operations/ccl/ccl_host_types.hpp"                           // ttnn::ccl::Topology
#include "ttnn/operations/ccl/shared_with_host/snake_ring.hpp"
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>

namespace ttnn::operations::experimental::indexer_score {

// Work-unit knobs (elements, tile-aligned; SDPAProgramConfig analogue).
// One unit = q_chunk rows x k_chunk keys, all heads resident.
struct IndexerScoreProgramConfig {
    std::size_t q_chunk_size = 32;
    std::size_t k_chunk_size = 256;  // capped at T, or at one SP shard on the fused ring
};

// Shared type (sp, chunk_local) with sparse_sdpa / sparse_sdpa_msa — see block_cyclic_layout.hpp; the
// indexer reader reads K in logical order via this invP (reader_indexer_score.cpp).
using ttnn::prim::BlockCyclicLayout;

// Ring-fused indexer: the op subsumes the SP all-gather. Instead of the caller pre-gathering K, it hands the
// per-chip LOCAL K shard (tensor_args.k_local) as the all-gather INPUT and the full persistent buffer
// (tensor_args.k) as the all-gather OUTPUT. In indexed mode k_local may be a multi-slot ND-sharded cache and k
// is batch-1 scratch; only cache_batch_idx is gathered. The fused program factory co-schedules the all-gather
// (the only Linear+fuse-capable AG) into the SAME program as the indexer compute, wiring a producer->consumer
// semaphore handshake so the reader starts scoring once the gather lands. Scalar AG config only (tensors live in
// tensor_args). Routing fields are hashed because they shape AG worker allocation and topology. Semaphore
// addresses and other dispatch-time values are deliberately hash-excluded; the cache-hit override re-patches
// the four AG worker kernels and the consumer kernels. ring_size / ring_index are DERIVED from the mesh +
// coordinate (cluster_axis), not stored.
struct FusedRingConfig {
    uint32_t num_links{1};  // fabric links for the gather
    ttnn::ccl::Topology topology{ttnn::ccl::Topology::Linear};
    std::vector<tt::tt_metal::GlobalSemaphore> ag_semaphore;  // the all-gather's own out-ready semaphores
    std::optional<tt::tt_metal::SubDeviceId> ag_sub_device_id{std::nullopt};
    // Full mesh: invoke sets only full_mesh and the mesh shape. The route (topology, snake_orientation,
    // route_plan_hash) is proved by the program factory on a program-cache miss and is not part of the key: the
    // program cache is per mesh device and its fabric cannot change while it is open, so the key already fixes it.
    bool full_mesh{false};
    // Full mesh only: tensor (K ownership and causal) ranks are column-major instead of row-major, for
    // SP-major shards with SP on mesh axis 1. Set from full_mesh_outer_axis.
    bool column_major{false};
    ttnn::ccl::snake_ring::Orientation snake_orientation{ttnn::ccl::snake_ring::Orientation::Row};
    uint32_t mesh_rows{0};
    uint32_t mesh_cols{0};
    std::optional<uint64_t> route_plan_hash;
    // NOTE: the all-gather concat dim is structurally fixed to seq (dim 2) -- the reader's block-cyclic
    // permutation assumes it -- so it is a named constant at the AG call site, not a configurable field. The AG
    // workers' grid offset is likewise computed by the factory (reserved-column math), not carried here.
};

struct operation_attributes_t {
    // Absolute chunk_start of rank 0. Rank r uses chunk_start_idx + r*Sq; the per-device value is derived
    // host-side and passed to compute as a RUNTIME arg (hash-excluded), so distinct values reuse one program.
    uint32_t chunk_start_idx{0};  // elements, tile-aligned
    // Query tokens represented by one K-cache row. DSA supports 1 (legacy) and 4 (compressed keys). Query
    // placement remains in token units; K shape, kv_len, and block_cyclic.chunk_local are compressed-row units.
    // Compile-time + hashed because it changes causal mask generation and geometry.
    uint32_t key_compression_ratio{1};
    // Mesh axes the query sequence is sharded over, outermost (SP ring) first: {} = linear device order,
    // {sp} = 1D SP ring, {sp, tp} = 2D SP ring + TP sub-shard. The SP axis sets each device's causal offset;
    // the optional TP axis (only alongside an SP axis + block_cyclic) adds a Sq-row sub-offset so each device
    // owns [tp_rank*Sq, (tp_rank+1)*Sq) of its SP chip's chunk_local slab. Read via sp_axis()/tp_axis().
    // Hashed via those accessors (it shapes the causal geometry, so distinct shardings get distinct programs).
    std::vector<uint32_t> seq_shard_axes;
    std::optional<uint32_t> sp_axis() const {
        return seq_shard_axes.empty() ? std::nullopt : std::optional<uint32_t>(seq_shard_axes.front());
    }
    std::optional<uint32_t> tp_axis() const {
        return seq_shard_axes.size() >= 2 ? std::optional<uint32_t>(seq_shard_axes[1]) : std::nullopt;
    }
    // ReLU on each per-head q.kT before the gate. true = DSA/GLM (relu(q.k)*w); false = raw dot (M3 MSA).
    // Compile-time.
    bool apply_relu{true};
    // Output groups. 1 = sum ALL Hi heads -> [B,1,Sq,T] (DSA/GLM). G>1 = partition into G groups of Hi/G,
    // sum within each -> [B,G,Sq,T] (M3 per-GQA-group). Compile-time.
    uint32_t num_groups{1};
    // Block-max-pool width in keys. 0 = no pooling -> [B,G,Sq,T]. >0 = max over each block -> [B,G,Sq,T/bs]
    // (M3 block selection). Compile-time (block_tiles = block_size/TILE_WIDTH; bs==0 byte-identical). >0 needs
    // bs % TILE_WIDTH == 0, T % bs == 0, k_chunk_size % bs == 0, and blocks-per-unit <= TILE_HEIGHT.
    uint32_t block_size{0};
    // MSA has no learned gates, only a constant 1/sqrt(d) scale: when true the reader fills cb_w with
    // gate_scale in L1 (no weights tensor, no extra fill op) instead of reading DRAM. The weights handle in
    // tensor_args is then an unused placeholder (the caller passes q). Compile-time + hashed (changes the
    // reader binary); gate_scale is hashed too so distinct scales get distinct programs. DSA: false (reads
    // its learned weights), byte-identical to before.
    bool synthesize_gate{false};
    float gate_scale{1.0f};
    IndexerScoreProgramConfig program_config{};
    // Resolved (not optional) so it is part of the program-cache key; the callable fills it from the user's
    // optional config, defaulting math_fidelity to the dtype-derived choice.
    DeviceComputeKernelConfig compute_kernel_config{};
    // Indexed KV cache: selects the batch slot of a shared [B,1,T,D] k (page ids offset by
    // cache_batch_idx * Tt * Dt). NOT hashed, re-applied each dispatch, so switching slots does NOT recompile.
    std::optional<uint32_t> cache_batch_idx{std::nullopt};
    bool has_indexed_kv_cache() const { return cache_batch_idx.has_value(); }
    // Recomposition terms for the trace-safe slot select (see tensor_args::cache_batch_idx_tensor).
    // RUNTIME args, deliberately NOT hashed: cache_batch_idx is already hash-excluded so ONE cached
    // program serves every slot AND every layer, and hashing the layer index would fork it 78 ways.
    // Freezing them in a capture is still correct -- they are layer-constant, and each layer is its own
    // captured op instance. Only the per-REQUEST user id needs a tensor.
    uint32_t index_cache_num_layers{1};
    uint32_t index_cache_layer_idx{0};
    // block_max_output only: the maxima are produced only for dispatches whose valid length (in whole tiles) is at
    // least this, the length from which their consumer reads them (0: always). NOT hashed: a runtime arg.
    uint32_t block_max_from_length{0};
    // Runtime KV length: the valid prefix this dispatch (rest masked). NOT hashed, so growing kv_len <= T
    // reuses ONE program. grid/work-split/output width stay keyed on the hashed T. nullopt == T.
    std::optional<uint32_t> kv_len{std::nullopt};
    bool has_runtime_kv_len() const { return kv_len.has_value(); }
    // Resolved block-cyclic (per-SP-shard) K layout. When set, the reader remaps each logical k-tile to its
    // physical (permuted) tile, presenting K in natural key-row order. chunk_local is stored in compressed K
    // rows (the public block_cyclic_chunk_local argument remains query-token rows). HASHED (sp/chunk_local
    // shape the reader binary via compile-time arguments). nullopt == contiguous K.
    std::optional<BlockCyclicLayout> block_cyclic{std::nullopt};
    bool has_block_cyclic() const { return block_cyclic.has_value(); }
    // Ring-fused all-gather config (see FusedRingConfig). nullopt = the classic unfused path (caller pre-gathers
    // K), which selects the classic program factory and stays byte-identical.
    std::optional<FusedRingConfig> fused_ring{std::nullopt};
    bool has_fused_ring() const { return fused_ring.has_value(); }
    // Page-table mode (classic factory only): k is a block pool [NB,1,paged_block_rows,D] and tensor_args.page_table
    // [R,W] maps it to the logical k [R,1,S,D] (see logical_k_shape). Rows per block: power of two,
    // multiple of TILE_HEIGHT. HASHED: it bakes the reader's tile->block shift (compile-time) and the paged binary.
    std::optional<uint32_t> paged_block_rows{std::nullopt};
    bool has_paged_k() const { return paged_block_rows.has_value(); }
    // Logical rows per user S (multiple of TILE_HEIGHT, <= W * paged_block_rows). nullopt = W * paged_block_rows.
    // HASHED: it bakes the reader's per-user tile count. The table stride stays W entries per user.
    std::optional<uint32_t> paged_user_rows{std::nullopt};
    // Wide form: the logical k is [1,1,R*S,D] (users back to back, global row g -> user g / S). HASHED.
    bool paged_wide{false};
    // KV dedup: KEYS striped this many times finer than the queries are sharded. Deliberately NOT folded into
    // block_cyclic -- device_causal_geometry indexes by SP-ring rank, so that would shift the causal diagonal.
    uint32_t key_stripe_split{1};  // 1 = pre-dedup. HASHED: it bakes the reader's invP divisors.
    // Length-aware scoring (classic factory only; see tensor_args_t::valid_length_tensor). Key rows per lane in the
    // wide lanes form (lane u's keys start at u*valid_length_lane_rows); 0 = one lane spanning all of K. COMPILE-TIME
    // + hashed (it is the kernels' lane stride).
    uint32_t valid_length_lane_rows{0};
    // Row-write (classic factory): 0 = the writer scatters all 32 rows of every key tile (default, unchanged). c > 0 =
    // the writer scatters only the consumed rows: c rows per key tile, starting at row lane*c where
    // lane = key_tile / (valid_length_lane_rows / 32) when valid_length_lane_rows != 0, else rows 0..c-1. Other rows
    // of the output are left UNWRITTEN. COMPILE-TIME + hashed.
    uint32_t consumed_rows{0};
    // The (stripes, per-stripe chunk) pair the invP remap decodes with; the product is the global chunk either way.
    uint32_t key_stripes() const { return block_cyclic.has_value() ? block_cyclic->sp * key_stripe_split : 1; }
    uint32_t key_stripe_chunk() const {
        return block_cyclic.has_value() ? block_cyclic->chunk_local / key_stripe_split : 0;
    }
};

struct tensor_args_t {
    const Tensor& q;
    const Tensor& k;  // fused: persistent all-gather OUTPUT; batch 1 in indexed mode
    const Tensor& weights;
    // Fused only: per-chip LOCAL K [B,1,sll,D], interleaved or ND-sharded. nullopt unfused.
    std::optional<Tensor> k_local{std::nullopt};
    // Optional 1-element UINT32 row-major DRAM tensor used for trace-safe chunk positions. The kernel also
    // derives kv_len from this value so the causal position and valid prefix remain consistent.
    std::optional<Tensor> chunk_start_idx_tensor{std::nullopt};
    bool has_chunk_start_metadata() const { return chunk_start_idx_tensor.has_value(); }
    std::optional<Tensor> valid_end_tensor{std::nullopt};
    bool has_valid_end_metadata() const { return valid_end_tensor.has_value(); }
    // TRACE-SAFE cache-slot select (fused indexed mode). `cache_batch_idx` is a host runtime arg that
    // selects which (user, layer) slot of the persistent index-K cache this dispatch reads. A trace REPLAY
    // never re-runs that patch, so a captured program keeps reading the slot that was live at capture time
    // -- and capture warms user 0. The KV write is metadata-driven and lands in the right slot, so a
    // multi-user traced request scores user N's queries against user 0's index-K cache: wrong top-k, no
    // error. Hand over the 1-element uint32 USER id instead and the reader recomposes
    //     cache_batch_idx = user_id * index_cache_num_layers + index_cache_layer_idx
    // mirroring TtIndexer's own host formula. Mutually exclusive with the scalar cache_batch_idx.
    std::optional<Tensor> cache_batch_idx_tensor{std::nullopt};
    bool has_cache_slot_metadata() const { return cache_batch_idx_tensor.has_value(); }
    // Fused ring only: [B, 1, Sq, T/32] bf16 row-major DRAM tensor that also receives the maximum of each 32-key
    // block of every score row (the block maxima topk_large_indices' two-level selection takes as
    // block_max_tensor). Entries past ceil(kv_len/32) are not written.
    std::optional<Tensor> block_max_output{std::nullopt};
    bool has_block_max_output() const { return block_max_output.has_value(); }
    // Paged mode: INT32 ROW_MAJOR DRAM interleaved block table, logical shape [R, W] (its last two dims). Row b lists
    // the k pool blocks of logical batch b in order. nullopt = k is the contiguous cache.
    std::optional<Tensor> page_table{std::nullopt};
    bool has_page_table() const { return page_table.has_value(); }
    // Optional length-aware scoring (classic factory only): UINT32 ROW_MAJOR DRAM [1,1,1,N] (N <= 32), one value per
    // lane = the SAME tensor topk_large_indices reads as its valid_length_tensor (lane value = kv_block_start, offset
    // 32). The reader, compute and writer read it at kernel start and skip every K work unit whose tiles all lie at or
    // past the lane's bound of (value >> 5) + 1 tiles. Skipped output columns are left unwritten.
    std::optional<Tensor> valid_length_tensor{std::nullopt};
    bool has_valid_length() const { return valid_length_tensor.has_value(); }
};

// Shape every consumer of k's extent (T, batch slots, kv_len bound, causal geometry, output width) must use: k's
// own shape, or in page-table mode the logical [R, 1, S, D] (wide: [1, 1, R * S, D]) the table presents over the pool.
inline ttnn::Shape logical_k_shape(const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& ks = t.k.logical_shape();
    if (!attrs.paged_block_rows.has_value() || !t.page_table.has_value()) {
        return ks;
    }
    const auto& ps = t.page_table->logical_shape();
    const uint32_t rank = ps.rank();
    const uint32_t users = ps[rank - 2];
    const uint32_t user_rows = attrs.paged_user_rows.value_or(ps[rank - 1] * *attrs.paged_block_rows);
    if (attrs.paged_wide) {
        return ttnn::Shape({1u, 1u, users * user_rows, ks[3]});
    }
    return ttnn::Shape({users, 1u, user_rows, ks[3]});
}

using tensor_return_value_t = Tensor;

using spec_return_value_t = tt::tt_metal::TensorSpec;

}  // namespace ttnn::operations::experimental::indexer_score
