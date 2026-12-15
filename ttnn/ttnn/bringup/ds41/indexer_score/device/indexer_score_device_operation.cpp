// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "indexer_score_device_operation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>  // q.device()->get_view().shape() for block-cyclic sp derivation

#include "kernels/indexer_score_work_split.hpp"  // banded grid mapping (banded_core_count)
#include "indexer_score_host_common.hpp"         // program::ring_size_for (shared with the fused factory)
#include "ttnn/operations/ccl/ccl_common.hpp"    // get_linearized_index_from_physical_coord
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"

namespace ttnn::operations::bringup::ds41::indexer_score {

namespace {
bool is_replicated_across_complete_mesh(const Tensor& tensor) {
    const auto& topology = tensor.tensor_topology();
    const auto& distribution_shape = topology.distribution_shape();
    const auto& placements = topology.placements();
    return tensor.device() != nullptr && distribution_shape.mesh_size() == tensor.device()->shape().mesh_size() &&
           placements.size() == distribution_shape.dims() &&
           std::all_of(placements.begin(), placements.end(), [](const auto& placement) {
               return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(placement);
           });
}

// Largest linearized index of q's devices along the given mesh axis (0 on a single device). Used by the
// host-side chunk_start deduction.
uint32_t max_linearized_rank(const Tensor& q, std::optional<uint32_t> axis) {
    uint32_t max_rank = 0;
    if (q.device_storage().get_coords().size() > 1) {
        for (const auto& coord : q.device_storage().get_coords()) {
            max_rank = std::max(max_rank, ttnn::ccl::get_linearized_index_from_physical_coord(q, coord, axis));
        }
    }
    return max_rank;
}

// Miss-only checks: hash-pinned (placement, non-indexed k batch shape) so they can't differ on a hit. The
// slot/kv_len values that do differ on a hit live in validate_runtime_values.
// Indexed mode = a cache slot is selected, by EITHER the host scalar or the trace-safe tensor. Every
// structural contract that depends on "one slot gathered into a batch-1 scratch" must use this rather than
// cache_batch_idx.has_value(), or the metadata path falls into the non-indexed equal-batch contract.
bool selects_cache_slot(const operation_attributes_t& attrs, const tensor_args_t& t) {
    return attrs.cache_batch_idx.has_value() || t.has_cache_slot_metadata();
}

void validate_static(const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& q = t.q;
    const auto& k = t.k;
    const auto& w = t.weights;
    // On device + allocated. q/weights interleaved; k may be interleaved OR ND-sharded DRAM (a sharded k
    // pins its bank mapping via the hashed spec).
    for (const auto& [tp, name, allow_sharded] :
         {std::tuple{&q, "q", false}, std::tuple{&k, "k", true}, std::tuple{&w, "weights", false}}) {
        TT_FATAL(tp->storage_type() == StorageType::DEVICE, "indexer_score {} must be on device", name);
        TT_FATAL(tp->is_allocated(), "indexer_score {} must have an allocated buffer", name);
        if (!allow_sharded) {
            TT_FATAL(!tp->is_sharded(), "indexer_score {} must use interleaved memory", name);
        }
    }
    TT_FATAL(
        q.device() == k.device() && q.device() == w.device(), "indexer_score q, k, weights must be on the same device");

    // Non-indexed k must be single-slot [1,1,T,D] (the indexed slot < B check is runtime -> below).
    if (!selects_cache_slot(attrs, t)) {
        const uint32_t kB = k.logical_shape()[0];
        TT_FATAL(kB == 1, "indexer_score k batch must be 1 unless a cache slot is selected (got {})", kB);
    }
}

// The slot/kv_len values: hashed only by has_value(), so they can differ on a hit. Run on miss AND hit.
void validate_runtime_values(const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& k = t.k;

    // Indexed KV cache: on the fused path the full multi-slot cache is k_local while k is the batch-1
    // gathered scratch. On the classic path k itself is the cache.
    if (selects_cache_slot(attrs, t)) {
        TT_FATAL(
            !attrs.has_fused_ring() || t.k_local.has_value(), "indexer_score fused indexed cache requires k_local");
        const auto& indexed_k = attrs.has_fused_ring() ? *t.k_local : k;
        const uint32_t kB = indexed_k.logical_shape()[0];
        if (!attrs.cache_batch_idx.has_value()) {
            // Metadata path: the slot is a device word, so only the recomposition stride is checkable.
            // Skip the slot-range check ONLY -- falling through keeps the kv_len block below covered.
            TT_FATAL(
                attrs.index_cache_num_layers > 0 && attrs.index_cache_num_layers <= kB &&
                    kB % attrs.index_cache_num_layers == 0,
                "indexer_score index_cache_num_layers {} must divide the index cache's {} slots (user-major)",
                attrs.index_cache_num_layers,
                kB);
        } else {
            TT_FATAL(
                attrs.cache_batch_idx.value() < kB,
                "indexer_score cache_batch_idx ({}) must be < k batch slots ({})",
                attrs.cache_batch_idx.value(),
                kB);
        }
    }

    // Runtime KV length: kv_len <= T is the valid prefix this dispatch (not hashed -> re-checked here). The
    // chunk-window-vs-kv_len bound lives in validate_chunk_start.
    if (attrs.kv_len.has_value()) {
        const uint32_t T = k.logical_shape()[2];
        const uint32_t kv_len = attrs.kv_len.value();
        TT_FATAL(kv_len % tt::constants::TILE_WIDTH == 0, "indexer_score kv_len {} must be tile-aligned", kv_len);
        TT_FATAL(
            kv_len > 0 && kv_len <= T,
            "indexer_score kv_len {} must be in (0, T={}] (the allocated k length)",
            kv_len,
            T);
        // Block-max-pool writes whole blocks: the writer emits valid_blocks = valid_tiles / block_tiles (floor),
        // so a kv_len that lands mid-block would drop the partially-valid boundary block (compute pools it
        // correctly, but the writer never stores it, leaving a stale output column). block_size is compile-time
        // and kv_len is a runtime value re-checked on hit, so the cross-check lives here (runs miss AND hit).
        if (attrs.block_size > 0) {
            TT_FATAL(
                kv_len % attrs.block_size == 0,
                "indexer_score kv_len {} must be a multiple of block_size {} when block-max-pooling (a kv_len "
                "splitting a block drops the boundary block's score)",
                kv_len,
                attrs.block_size);
        }
    }
}

// Runs on miss AND hit (chunk_start is hash-excluded). All chunk_start checks in one place: base alignment
// and the chunk's start against T and (when set) kv_len.
//
// The causal window MAY end past the valid prefix, and past T: a chunked prefill runs a fixed chunk
// size, so a sequence's last chunk pads its query window past what the cache holds, and those pad rows
// have no keys to attend. Requiring it to fit forced callers to pass the padded window as kv_len rather
// than the prefix they populated. Nothing downstream needs it -- the banded schedule spans T either way,
// WorkUnitSpan::k_tiles() yields 0 past kv_len, and valid_prefix_tiles() saturates. What must still hold
// is that the chunk STARTS inside the prefix, else nothing is scored at all.
void validate_chunk_start(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.has_chunk_start_metadata()) {
        // Metadata path: attrs.chunk_start_idx is an inert placeholder -- the real value lives in device
        // memory, so the host cannot evaluate the alignment or the causal-window bounds below. Checking the
        // placeholder would be worse than not checking: it would always pass and read as coverage. The
        // caller owns the invariant (chunk_start tile-aligned, window within T), the same way the metadata
        // path of ring_mla demotes its host logical_n to a capacity placeholder.
        return;
    }
    const uint32_t T = t.k.logical_shape()[2];
    const uint64_t query_capacity = static_cast<uint64_t>(T) * attrs.key_compression_ratio;
    TT_FATAL(
        attrs.chunk_start_idx % tt::constants::TILE_WIDTH == 0,
        "chunk_start_idx {} must be tile-aligned",
        attrs.chunk_start_idx);
    TT_FATAL(
        attrs.chunk_start_idx < query_capacity,
        "chunk_start_idx {} starts at or past query-token capacity {} (compressed T={}, ratio={}): "
        "nothing would be scored",
        attrs.chunk_start_idx,
        query_capacity,
        T,
        attrs.key_compression_ratio);
    if (attrs.kv_len.has_value()) {
        const uint32_t kv_len = attrs.kv_len.value();
        TT_FATAL(
            attrs.chunk_start_idx < static_cast<uint64_t>(kv_len) * attrs.key_compression_ratio,
            "chunk_start_idx {} starts at or past kv_len={} compressed rows (ratio={}): nothing would be scored. "
            "The causal window may END past kv_len (pad query rows), but the chunk must BEGIN inside it",
            attrs.chunk_start_idx,
            kv_len,
            attrs.key_compression_ratio);
    }
}
// Block-cyclic layout (sp derived from block_cyclic_sp_axis, global chunk = sp*block_cyclic_chunk_local):
// sp/chunk_local are hashed and bake invP's divisors into the reader, so the per-shard chunk must be
// tile-aligned and tile the cache evenly -- miss-only (a hit can't differ). Sq <= chunk_local bounds a
// device's queries to at most one cache-slab crossing (one straddle).
void validate_block_cyclic(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!attrs.block_cyclic.has_value()) {
        return;
    }
    const uint32_t sp = attrs.block_cyclic->sp;
    const uint32_t chunk_local = attrs.block_cyclic->chunk_local;  // compressed K rows
    const uint32_t chunk_global = sp * chunk_local;
    const uint32_t T = t.k.logical_shape()[2];
    const uint32_t Sq = t.q.logical_shape()[2];
    TT_FATAL(sp >= 1, "block-cyclic sp must be >= 1 (got {})", sp);
    TT_FATAL(
        chunk_local > 0 && chunk_local % tt::constants::TILE_WIDTH == 0,
        "block_cyclic_chunk_local ({}) must be > 0 and tile-aligned",
        chunk_local);
    TT_FATAL(
        T % chunk_global == 0,
        "global chunk {} (= sp*chunk_local) must divide T {} (the cache must be a whole number of global chunks)",
        chunk_global,
        T);
    TT_FATAL(
        Sq <= chunk_local * attrs.key_compression_ratio,
        "Sq ({}) must be <= block_cyclic_chunk_local ({}) query rows; a device's queries may cross at most one "
        "cache-slab "
        "boundary (one straddle). A coarser indexer SP (Sq > chunk_local) is not yet supported.",
        Sq,
        chunk_local * attrs.key_compression_ratio);
    // The split only refines the invP divisors, so the global chunk (and the T check above) is unchanged.
    TT_FATAL(attrs.key_stripe_split >= 1, "key_stripe_split must be >= 1 (got {})", attrs.key_stripe_split);
    TT_FATAL(
        chunk_local % (attrs.key_stripe_split * tt::constants::TILE_WIDTH) == 0,
        "block_cyclic_chunk_local ({}) must split evenly into {} tile-aligned key stripes",
        chunk_local,
        attrs.key_stripe_split);
    // Fused ring: k_local is this rank's TP-REBUILT slab, so it must hold whole stripes -- a partial one would
    // desync the reader's invP (which addresses stripe s at s * sll/key_stripe_split) from the actual rows.
    if (attrs.has_fused_ring() && attrs.key_stripe_split > 1) {
        TT_FATAL(t.k_local.has_value(), "indexer_score fused: k_local is required");
        const uint32_t sll = t.k_local->logical_shape()[2];
        TT_FATAL(
            sll % (attrs.key_stripe_split * tt::constants::TILE_HEIGHT) == 0,
            "indexer_score fused: k_local seq length ({}) must split evenly into {} tile-aligned key stripes",
            sll,
            attrs.key_stripe_split);
    }
}

// Semaphore identity is hash-excluded and rebound on cache hits. Different mesh devices can also allocate the
// same L1 addresses, so re-check ownership on both misses and hits before accepting fused runtime inputs.
void validate_fused_runtime_values(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!attrs.fused_ring.has_value()) {
        return;
    }
    TT_FATAL(t.k_local.has_value(), "indexer_score fused: k_local (all-gather input) is required");
    const auto& k_local = *t.k_local;
    TT_FATAL(
        k_local.storage_type() == StorageType::DEVICE && k_local.is_allocated(),
        "indexer_score fused: k_local must be allocated on device");
    const auto& kl_mem = k_local.memory_config();
    const bool nd_sharded_dram =
        (kl_mem.memory_layout() == TensorMemoryLayout::ND_SHARDED ||
         (kl_mem.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && kl_mem.created_with_nd_shard_spec())) &&
        kl_mem.is_dram();
    TT_FATAL(
        kl_mem.memory_layout() == TensorMemoryLayout::INTERLEAVED || nd_sharded_dram,
        "indexer_score fused: k_local must be interleaved or ND-sharded DRAM (got {})",
        kl_mem.memory_layout());
    TT_FATAL(k_local.device() == t.q.device(), "indexer_score fused: k_local must be on the same mesh device as q");

    const auto& semaphores = attrs.fused_ring->ag_semaphore;
    TT_FATAL(
        semaphores.size() >= 2,
        "indexer_score fused: ag_multi_device_global_semaphore needs >= 2 global semaphores (got {})",
        semaphores.size());
    for (const auto& semaphore : semaphores) {
        TT_FATAL(
            semaphore.device() == t.q.device(),
            "indexer_score fused: all-gather semaphores must belong to the same mesh device as q");
    }
}

// Structural checks shared by every 1-element metadata tensor the fused reader consumes
// (chunk_start_idx_tensor, valid_end_tensor, cache_batch_idx_tensor). Their VALUES are read
// on-device, so only the container can be checked here -- and all three must satisfy the same
// contract, so keep it in one place rather than three drifting copies.
//
// The DRAM pin is load-bearing, not style: the reader bakes each buffer's TensorAccessorArgs in as
// COMPILE-TIME args while the program hash records only that the metadata is present, so an L1
// tensor on one dispatch and a DRAM one on the next would cache-hit a binary built for the other
// address space and resolve the address against the wrong accessor.
void validate_scalar_metadata_tensor(const Tensor& m, const Tensor& q, std::string_view name) {
    TT_FATAL(
        m.storage_type() == StorageType::DEVICE && m.is_allocated(),
        "indexer_score: {} must be allocated on device",
        name);
    TT_FATAL(m.device() == q.device(), "indexer_score: {} must be on the same mesh device as q", name);
    TT_FATAL(m.dtype() == DataType::UINT32, "indexer_score: {} must be UINT32 (got {})", name, m.dtype());
    TT_FATAL(m.layout() == Layout::ROW_MAJOR, "indexer_score: {} must be ROW_MAJOR (got {})", name, m.layout());
    TT_FATAL(
        m.logical_volume() == 1, "indexer_score: {} must hold exactly 1 element (got {})", name, m.logical_volume());
    TT_FATAL(
        m.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "indexer_score: {} must be interleaved (a sharded 1-element tensor would not sit at the single fixed "
        "address the kernel reads page 0 from)",
        name);
    TT_FATAL(m.memory_config().buffer_type() == BufferType::DRAM, "indexer_score: {} must be in DRAM", name);
}

// Validate metadata properties available without reading its device-resident value.
void validate_chunk_start_metadata(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!t.has_chunk_start_metadata()) {
        return;
    }
    // Fused-only for now: the classic (unfused) factory still bakes the causal fields as host runtime args.
    TT_FATAL(
        attrs.has_fused_ring(),
        "indexer_score: chunk_start_idx_tensor is supported only on the fused ring path "
        "(ring_indexer_score_dsa); the classic factory has no on-device metadata read");
    // kv_len is derived from chunk_start_idx_tensor on-device.
    TT_FATAL(
        !attrs.kv_len.has_value(),
        "indexer_score: kv_len must not be set alongside chunk_start_idx_tensor -- on the metadata path it is "
        "derived on-device as chunk_start_idx + sp*chunk_local (exactly what the scalar path passes)");
    // The derivation needs the slab geometry, which only the block-cyclic layout carries.
    TT_FATAL(
        attrs.has_block_cyclic(),
        "indexer_score: chunk_start_idx_tensor requires the block-cyclic layout (block_cyclic_chunk_local), "
        "whose sp/chunk_local are what the kernel derives kv_len and the causal rotation from");
    TT_FATAL(
        attrs.key_compression_ratio == 1,
        "indexer_score: chunk_start_idx_tensor / valid_end_tensor support key_compression_ratio 1 only (got {}); "
        "the valid_end cap and the fused all-gather extent are still in token units",
        attrs.key_compression_ratio);

    validate_scalar_metadata_tensor(*t.chunk_start_idx_tensor, t.q, "chunk_start_idx_tensor");
}
// Structural checks for the real-token-end tensor. Mirrors validate_chunk_start_metadata; the value is
// read on-device, so only the container and the co-requirements can be checked here.
void validate_valid_end_metadata(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!t.has_valid_end_metadata()) {
        return;
    }
    TT_FATAL(
        attrs.has_fused_ring(),
        "indexer_score: valid_end_tensor is supported only on the fused ring path "
        "(ring_indexer_score_dsa); the classic factory has no on-device metadata read");
    TT_FATAL(
        t.has_chunk_start_metadata(),
        "indexer_score: valid_end_tensor requires chunk_start_idx_tensor -- it only CAPS the bound the "
        "chunk-start derivation produces, so on its own there is nothing for it to cap");
    TT_FATAL(
        attrs.has_block_cyclic(),
        "indexer_score: valid_end_tensor requires the block-cyclic layout, whose sp/chunk_local are what "
        "the kernel derives the uncapped bound from");
    validate_scalar_metadata_tensor(*t.valid_end_tensor, t.q, "valid_end_tensor");
}

// The block maxima output: one bf16 maximum per 32-key block of each score row, row-major in DRAM, one page per row.
void validate_block_max_output(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!t.has_block_max_output()) {
        return;
    }
    const auto& m = *t.block_max_output;
    TT_FATAL(attrs.has_fused_ring(), "indexer_score: block_max_output is supported only on ring_indexer_score_dsa");
    TT_FATAL(
        attrs.num_groups == 1 && attrs.block_size == 0,
        "indexer_score: block_max_output needs one unpooled score plane");
    // Compute pools a q-row's maxima into one DEST acquire, 8 k-tiles per tile: at most the 8 tiles of half-sync
    // bf16 DEST (the only mode indexer_score accepts).
    TT_FATAL(
        attrs.program_config.k_chunk_size <= 64 * tt::constants::TILE_WIDTH,
        "indexer_score: block_max_output needs k_chunk_size <= {} (got {})",
        64 * tt::constants::TILE_WIDTH,
        attrs.program_config.k_chunk_size);
    TT_FATAL(
        m.storage_type() == StorageType::DEVICE && m.is_allocated() && m.device() == t.q.device(),
        "indexer_score: block_max_output must be allocated on q's mesh device");
    TT_FATAL(m.dtype() == DataType::BFLOAT16, "indexer_score: block_max_output must be BFLOAT16 (got {})", m.dtype());
    TT_FATAL(m.layout() == Layout::ROW_MAJOR, "indexer_score: block_max_output must be ROW_MAJOR");
    TT_FATAL(
        m.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            m.memory_config().buffer_type() == BufferType::DRAM,
        "indexer_score: block_max_output must be interleaved in DRAM");
    const auto& q_shape = t.q.logical_shape();
    const uint32_t T = t.k.logical_shape()[2];
    const ttnn::Shape expected({q_shape[0], 1, q_shape[2], T / tt::constants::TILE_WIDTH});
    TT_FATAL(
        m.logical_shape() == expected,
        "indexer_score: block_max_output has shape {}, expected {}",
        m.logical_shape(),
        expected);
    // The writer addresses rows by the packed pitch of T/32 entries.
    TT_FATAL(
        m.buffer()->page_size() == expected[-1] * sizeof(uint16_t),
        "indexer_score: block_max_output needs packed rows of {} bytes (page size {})",
        expected[-1] * sizeof(uint16_t),
        m.buffer()->page_size());
}

void validate_metadata_mode(const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_chunk_start_metadata(attrs, t);
    validate_valid_end_metadata(attrs, t);
    validate_block_max_output(attrs, t);
}

// Structural checks for the trace-safe cache-slot tensor. Mirrors validate_chunk_start_metadata: the
// value is read on-device, so only the container and the recomposition terms can be checked here.
void validate_cache_slot_metadata(const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (!t.has_cache_slot_metadata()) {
        return;
    }
    TT_FATAL(
        attrs.has_fused_ring(),
        "indexer_score: cache_batch_idx_tensor is supported only on the fused ring path (the classic factory "
        "has no indexed persistent cache to select a slot from)");
    TT_FATAL(
        !attrs.cache_batch_idx.has_value(),
        "indexer_score: cache_batch_idx and cache_batch_idx_tensor are mutually exclusive -- pass the scalar "
        "OR the 1-element user-id tensor (the tensor is the trace-safe form)");
    TT_FATAL(
        t.has_chunk_start_metadata(),
        "indexer_score: cache_batch_idx_tensor requires chunk_start_idx_tensor -- the fused all-gather "
        "derives the slot and the valid extent from the same metadata, and a slot with a host-scalar extent "
        "would be frozen at capture time anyway");
    TT_FATAL(
        attrs.key_stripe_split == 1,
        "indexer_score: cache_batch_idx_tensor cannot be combined with a TP-split key cache "
        "(key_stripe_split {} > 1, from block_cyclic_cache_tp_sharded): the deduped path hands the op a "
        "rebuilt BATCH-1 slab, so there is no slot to select -- drop cache_batch_idx_tensor",
        attrs.key_stripe_split);
    TT_FATAL(
        attrs.index_cache_layer_idx < attrs.index_cache_num_layers,
        "indexer_score: index_cache_layer_idx {} must be < index_cache_num_layers {}",
        attrs.index_cache_layer_idx,
        attrs.index_cache_num_layers);
    validate_scalar_metadata_tensor(*t.cache_batch_idx_tensor, t.q, "cache_batch_idx_tensor");
}

}  // namespace

IndexerScoreDeviceOperation::program_factory_t IndexerScoreDeviceOperation::select_program_factory(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    if (attrs.has_fused_ring()) {
        return program::RingIndexerScoreDsaMeshWorkloadFactory{};
    }
    return program::IndexerScoreProgramFactory{};
}

ttsl::hash::hash_t IndexerScoreDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    // Hash what shapes the binary, NOT the runtime values: chunk_start_idx is EXCLUDED, cache_batch_idx /
    // kv_len contribute only has_value() (so distinct slot / kv_len / chunk_start reuse one program).
    // The seq-shard axes ARE hashed (they shape the causal geometry); tensor_args cover dtype + shape.
    // apply_relu / num_groups / block_size pick the compile-time kernel path, so they MUST be hashed (else
    // DSA vs MSA, or pooled vs unpooled, would collide). Hash via the SP/TP accessors so the key is identical
    // to the pre-consolidation (cluster_axis, seq_subshard_axis) form.
    // The fused descriptor embeds the AG semaphore addresses in worker runtime arguments, but the cache-hit
    // override re-applies them to all four AG worker kernels. Semaphore identity therefore does not shape the
    // program and is deliberately excluded from the cache key (matching ExpRingJointSDPA). num_links,
    // topology, and sub-device selection still shape worker allocation/routing and must remain hashed.
    uint32_t fused_num_links = 0;
    ttnn::ccl::Topology fused_topology = ttnn::ccl::Topology::Linear;
    bool fused_has_sub_device = false;
    uint32_t fused_sub_device = 0;
    bool fused_full_mesh = false;
    bool fused_column_major = false;
    ttnn::ccl::snake_ring::Orientation fused_snake_orientation = ttnn::ccl::snake_ring::Orientation::Row;
    uint32_t fused_mesh_rows = 0;
    uint32_t fused_mesh_cols = 0;
    std::optional<uint64_t> fused_route_plan_hash;
    if (attrs.fused_ring.has_value()) {
        const auto& fused = *attrs.fused_ring;
        fused_num_links = fused.num_links;
        fused_topology = fused.topology;
        fused_has_sub_device = fused.ag_sub_device_id.has_value();
        fused_sub_device = fused_has_sub_device ? static_cast<uint32_t>(**fused.ag_sub_device_id) : 0u;
        fused_full_mesh = fused.full_mesh;
        fused_column_major = fused.column_major;
        fused_snake_orientation = fused.snake_orientation;
        fused_mesh_rows = fused.mesh_rows;
        fused_mesh_cols = fused.mesh_cols;
        fused_route_plan_hash = fused.route_plan_hash;
    }

    return tt::tt_metal::operation::hash_operation<IndexerScoreDeviceOperation>(
        attrs.apply_relu,
        attrs.key_compression_ratio,
        attrs.num_groups,
        attrs.block_size,
        attrs.synthesize_gate,  // gate read from DRAM vs filled in-kernel -> different reader binary
        attrs.gate_scale,       // the in-kernel fill value; distinct scales get distinct programs
        attrs.program_config,
        attrs.compute_kernel_config,
        attrs.sp_axis().has_value(),
        attrs.sp_axis().value_or(0u),
        attrs.tp_axis().has_value(),
        attrs.tp_axis().value_or(0u),
        attrs.has_indexed_kv_cache(),
        attrs.has_runtime_kv_len(),
        // Metadata presence selects kernels with additional CBs and accessor arguments. Its value remains dynamic.
        tensor_args.has_chunk_start_metadata(),
        tensor_args.has_valid_end_metadata(),
        // Reading the slot on-device changes the reader binary, so the PRESENCE is hashed. The layer terms
        // are NOT: cache_batch_idx is hash-excluded so one program serves every slot and layer, and hashing
        // the layer index would fork it per layer (21 programs at L78), each fork allocating two more
        // global semaphores than a tight L1_SMALL region affords. ring_joint_sdpa takes the opposite trade
        // and hashes them. Consequence of not hashing: the fused all-gather reader's layer_idx runtime
        // argument must be re-patched on every dispatch in override_runtime_arguments (see
        // ring_indexer_score_dsa_program_factory.cpp), since a cached program otherwise keeps the value
        // written at the cache-miss layer.
        tensor_args.has_cache_slot_metadata(),
        // The block maxima output adds compute, CBs and writer accessor arguments (its threshold is a runtime arg).
        tensor_args.has_block_max_output(),
        // The block-cyclic layout bakes invP divisors into the reader as compile-time arguments, so sp/chunk_local
        // must be hashed (a contiguous vs block-cyclic read, or a different layout shape, is a different binary).
        attrs.has_block_cyclic(),
        attrs.block_cyclic.has_value() ? attrs.block_cyclic->sp : 0u,
        attrs.block_cyclic.has_value() ? attrs.block_cyclic->chunk_local : 0u,
        // Fused ring selects a different program factory and compile-time kernel paths, so it MUST be hashed
        // (else a fused and an unfused dispatch with otherwise-identical shapes would collide on one program).
        attrs.has_fused_ring(),
        fused_num_links,
        fused_topology,
        fused_has_sub_device,
        fused_sub_device,
        fused_full_mesh,
        fused_column_major,
        fused_snake_orientation,
        fused_mesh_rows,
        fused_mesh_cols,
        fused_route_plan_hash,
        attrs.key_stripe_split,      // bakes the reader's invP divisors: unsplit vs tp-split must not share a program
        attrs.natural_query_blocks,  // bring-up fork: natural query blocks (linear causal geometry)
        attrs.natural_query_rows,    // bring-up fork (P.31): the queries' rows per SP rank (0 = the cache's)
        attrs.lane_rows > 0,  // bring-up fork (PB.3A): one ring call over every lane (starts / kv_lens not hashed)
        // the lane -> buffer map: each device's program binds its lane's buffers by position (one program a map)
        attrs.lane_buffer,
        attrs.lane_own_extent,    // bring-up fork (PB.3M): each lane buffer gathered to its own lanes' extent
        attrs.has_lane_ranges(),  // bring-up fork (PB.7C): per-device query-row ranges (their values not hashed)
        attrs.keys_gathered,      // bring-up fork (PB.KR): no all-gather (the keys already in k)
        // bring-up fork block epilogue: its presence adds a define, CBs and writer arguments
        attrs.block_keys,
        attrs.block_max_pin,
        attrs.block_max_compute,  // bring-up fork (PB.FBM): the block maxes on the compute kernel
        attrs.qk_transposed,      // bring-up fork (IL.1): transposed score tiles (q in srcA)
        attrs.qk_lofi,            // bring-up fork (IL.1): the qk matmul at LoFi
        tensor_args.block_bias.has_value(),
        tensor_args.block_max_out.has_value(),
        tensor_args.block_bias.has_value() ? tensor_args.block_bias->logical_shape()[-1] : 0u,
        tensor_args.block_max_out.has_value() ? tensor_args.block_max_out->logical_shape()[-1] : 0u,
        tensor_args);
}

void IndexerScoreDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    // chunk_start, cache slot, and exact kv_len are runtime values -> re-checked on hits.
    validate_runtime_values(attrs, tensor_args);
    validate_chunk_start(attrs, tensor_args);
    validate_fused_runtime_values(attrs, tensor_args);
    validate_metadata_mode(attrs, tensor_args);
    validate_cache_slot_metadata(attrs, tensor_args);
}

void IndexerScoreDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& q = tensor_args.q;
    const auto& k = tensor_args.k;
    const auto& w = tensor_args.weights;

    const auto& q_shape = q.logical_shape();
    const auto& k_shape = k.logical_shape();
    const auto& w_shape = w.logical_shape();

    // Blackhole-only: the compute kernel relies on BH fast-untilize + custom BH LLK paths. Enforce in C++
    // so a Wormhole caller fails cleanly instead of hanging at launch.
    const tt::ARCH arch = q.device()->arch();
    TT_FATAL(arch == tt::ARCH::BLACKHOLE, "indexer_score is only supported on Blackhole, got {}", arch);

    // The custom blocked bcast-col LLK + half-sync 8-head subblock were validated upstream only for bf16 DEST in
    // half-sync. Bring-up fork (hy4_preview_d_p): fp32 DEST is opt-in through the caller's compute_kernel_config
    // (fp32_dest_acc_en=True; default False = the source behaviour and program) for DSA scoring only (one head-summed
    // plane, no block pooling): the factories already size DEST (4 tiles) and the qk / accumulator CBs (Float32)
    // for it, so q.k, the gate MAC over heads and the accumulator run in fp32; the output stays bf16.
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(arch, attrs.compute_kernel_config);
    TT_FATAL(
        !fp32_dest_acc_en || (attrs.num_groups == 1 && attrs.block_size == 0 && !attrs.synthesize_gate),
        "indexer_score: fp32_dest_acc_en=true is supported only for DSA scoring (num_groups 1, block_size 0, learned "
        "gate weights); got num_groups {}, block_size {}",
        attrs.num_groups,
        attrs.block_size);
    TT_FATAL(!dst_full_sync_en, "indexer_score requires dst_full_sync_en=false (the kernel is built half-sync)");

    // Placement/layout/same-device and the non-indexed k batch shape are hash-pinned (miss only); the
    // slot/kv_len runtime values are re-checked every dispatch.
    validate_static(attrs, tensor_args);
    validate_runtime_values(attrs, tensor_args);
    validate_block_cyclic(attrs, tensor_args);
    validate_fused_runtime_values(attrs, tensor_args);
    validate_metadata_mode(attrs, tensor_args);
    validate_cache_slot_metadata(attrs, tensor_args);

    // Fused ring: k is the [B,1,T,D] gathered buffer (validated above); additionally require the per-chip LOCAL
    // K shard k_local [B,1,sll,D] (the all-gather INPUT), single-head, matching head dim, tile-aligned.
    if (attrs.has_fused_ring()) {
        const auto& fused = *attrs.fused_ring;
        const auto& kl = *tensor_args.k_local;
        const auto& kls = kl.logical_shape();
        const auto& ks = k.logical_shape();
        TT_FATAL(ks.rank() == 4, "indexer_score fused: gathered k must be rank 4");  // guard before indexing ks below
        TT_FATAL(kls.rank() == 4 && kls[1] == 1, "indexer_score fused: k_local must be [B,1,sll,D]");
        // Indexed fused mode gathers exactly one selected k_local slot into slot 0 of a batch-1 scratch.
        // Non-indexed mode retains the original equal-batch contract.
        if (selects_cache_slot(attrs, tensor_args)) {
            TT_FATAL(ks[0] == 1, "indexer_score fused indexed cache requires gathered k batch 1 (got {})", ks[0]);
        } else {
            TT_FATAL(
                kls[0] == ks[0],
                "indexer_score fused: k_local batch {} must equal gathered k batch {} when no cache slot is "
                "selected (neither cache_batch_idx nor cache_batch_idx_tensor)",
                kls[0],
                ks[0]);
        }
        TT_FATAL(kls[3] == ks[3], "indexer_score fused: k_local head dim {} != k head dim {}", kls[3], ks[3]);
        TT_FATAL(
            kl.dtype() == k.dtype(),
            "indexer_score fused: k_local dtype {} must match gathered k dtype {} (the reader reads local + "
            "remote shards as one format)",
            kl.dtype(),
            k.dtype());
        TT_FATAL(kl.layout() == Layout::TILE, "indexer_score fused: k_local must be TILE layout");
        // The all-gather writes exactly ring_size slabs of the local shard, and the reader partitions the
        // gathered T into ring_size shards (sll_t = Tt / ring_size), so T must equal ring_size * sll EXACTLY --
        // a mere divisibility check would let producer and consumer disagree on shard boundaries.
        TT_FATAL(
            kls[2] % tt::constants::TILE_WIDTH == 0,
            "indexer_score fused: k_local seq {} must be tile-aligned",
            kls[2]);
        const uint32_t ring_size = program::ring_size_for(attrs, q);  // shared with the fused factory
        TT_FATAL(
            ring_size <= kMaxRingSize,
            "indexer_score fused: ring_size {} exceeds the reader's maximum supported ring size {}",
            ring_size,
            kMaxRingSize);
        TT_FATAL(
            ks[2] == ring_size * kls[2],
            "indexer_score fused: gathered k seq {} must equal ring_size ({}) * k_local seq ({})",
            ks[2],
            ring_size,
            kls[2]);
        if (fused.full_mesh) {
            const auto mesh_shape = q.device()->get_view().shape();
            TT_FATAL(
                !attrs.sp_axis().has_value() && !attrs.tp_axis().has_value(),
                "indexer_score fused full-mesh mode requires empty SP/TP axis roles");
            TT_FATAL(
                mesh_shape.dims() == 2 && mesh_shape[0] == fused.mesh_rows && mesh_shape[1] == fused.mesh_cols &&
                    ring_size == mesh_shape.mesh_size(),
                "indexer_score fused full-mesh mapping {}x{} does not match live mesh {}",
                fused.mesh_rows,
                fused.mesh_cols,
                mesh_shape);
            TT_FATAL(
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(q) &&
                    ttnn::operations::ccl::common::has_row_major_mesh_coordinates(k) &&
                    ttnn::operations::ccl::common::has_row_major_mesh_coordinates(w) &&
                    ttnn::operations::ccl::common::has_row_major_mesh_coordinates(kl),
                "indexer_score fused full-mesh mode requires row-major tensor coordinates");
            TT_FATAL(
                is_replicated_across_complete_mesh(k),
                "indexer_score fused full-mesh mode requires complete-mesh replicated gathered K");
            // Extents, not placements. A sharded activation can carry a shard dim naming the axis it was
            // created on rather than the one its rows now sit on, which makes a placement-derived factor
            // under-count; the distribution itself is the caller's contract, checked by coordinates above.
            TT_FATAL(
                kl.logical_shape()[2] * ring_size == k.logical_shape()[2],
                "indexer_score fused full-mesh mode expects K-local to be 1/{} of the gathered K extent; got "
                "{} and {}",
                ring_size,
                kl.logical_shape()[2],
                k.logical_shape()[2]);
            TT_FATAL(
                q.logical_shape()[2] == w.logical_shape()[2],
                "indexer_score fused full-mesh mode expects Q and weights to share a per-device sequence "
                "extent; got {} and {}",
                q.logical_shape()[2],
                w.logical_shape()[2]);
            // Linear here is a full-mesh open path: same walk, no closing edge.
            TT_FATAL(
                fused.topology == ttnn::ccl::Topology::Ring || fused.topology == ttnn::ccl::Topology::Linear,
                "indexer_score fused full-mesh mode requires Ring or Linear topology");
            TT_FATAL(
                !attrs.block_cyclic.has_value() || attrs.block_cyclic->sp == ring_size,
                "indexer_score fused full-mesh block-cyclic SP ({}) must equal ring size ({})",
                attrs.block_cyclic.has_value() ? attrs.block_cyclic->sp : 0,
                ring_size);
        }
        // Only Linear/Ring assign non-zero gather targets; other topologies would leave the reader's per-band
        // gate waiting on semaphores that never advance (hang).
        TT_FATAL(
            fused.topology == ttnn::ccl::Topology::Linear || fused.topology == ttnn::ccl::Topology::Ring,
            "indexer_score fused: topology must be Linear or Ring");
        // Step-E band reorder assumes all heads resident (see the factory); reject head streaming here too so
        // the error surfaces at validate with the other shape checks, not deep in program construction.
        TT_FATAL(
            resolve_head_group(attrs.program_config, q_shape[1]) == q_shape[1],
            "indexer_score fused: head_group_size must be 0 or Hi (no head streaming)");
    }

    // Weights use projection order [B, 1, Sq, Hi].
    TT_FATAL(q_shape.rank() == 4 && k_shape.rank() == 4, "q, k must be rank 4");
    TT_FATAL(k_shape[1] == 1, "k must be single-head [B, 1, T, D], got {} heads", k_shape[1]);
    TT_FATAL(q_shape[3] == k_shape[3], "q head dim {} != k head dim {}", q_shape[3], k_shape[3]);
    TT_FATAL(q_shape[0] == 1, "q batch 1 only, got {}", q_shape[0]);
    // The learned-gate weights are validated only when present; MSA synthesizes a constant gate in-kernel
    // (the weights handle is an unused q placeholder), so its shape/dtype carry no meaning.
    if (!attrs.synthesize_gate) {
        TT_FATAL(w_shape.rank() == 4, "weights must be rank 4");
        TT_FATAL(
            w_shape[1] == 1 && w_shape[2] == q_shape[2] && w_shape[3] == q_shape[1],
            "weights must be [B, 1, Sq, Hi] matching q [B, Hi, Sq, D]");
        TT_FATAL(q_shape[0] == w_shape[0], "q/weights batch mismatch ({} vs {})", q_shape[0], w_shape[0]);
        TT_FATAL(w.dtype() == DataType::BFLOAT16, "weights must be bfloat16 (got {})", w.dtype());
        TT_FATAL(w.layout() == Layout::TILE, "weights must be TILE layout");
    }

    // q/k are matmul inputs (never packed), so each may be bfp8_b (halves BW); both bfp8 -> LoFi, any bf16
    // -> HiFi2.
    // fork: bfloat4_b too (the reference's fp4 index query / keys at the device's 4-bit width)
    TT_FATAL(
        q.dtype() == DataType::BFLOAT16 || q.dtype() == DataType::BFLOAT8_B || q.dtype() == DataType::BFLOAT4_B,
        "q must be bfloat16, bfloat8_b or bfloat4_b (got {})",
        q.dtype());
    TT_FATAL(
        k.dtype() == DataType::BFLOAT16 || k.dtype() == DataType::BFLOAT8_B || k.dtype() == DataType::BFLOAT4_B,
        "k must be bfloat16, bfloat8_b or bfloat4_b (got {})",
        k.dtype());
    TT_FATAL(q.layout() == Layout::TILE && k.layout() == Layout::TILE, "q, k must be TILE layout");

    // Tile alignment and the causal chunk window.
    const uint32_t Hi = q_shape[1];
    const uint32_t Sq = q_shape[2];
    const uint32_t D = q_shape[3];
    const uint32_t T = k_shape[2];
    TT_FATAL(
        attrs.key_compression_ratio == 1 || attrs.key_compression_ratio == 2 || attrs.key_compression_ratio == 4,
        "indexer_score key_compression_ratio must be 1 or 4, or 2 in the bring-up fork (got {})",
        attrs.key_compression_ratio);
    TT_FATAL(
        attrs.apply_relu || attrs.key_compression_ratio == 1,
        "indexer_score_msa supports key_compression_ratio=1 only");
    TT_FATAL(
        Sq % tt::constants::TILE_HEIGHT == 0 && T % tt::constants::TILE_WIDTH == 0 &&
            D % tt::constants::TILE_WIDTH == 0,
        "Sq {}, T {}, D {} must be tile-aligned",
        Sq,
        T,
        D);
    validate_chunk_start(attrs, tensor_args);  // base/stride alignment + worst-device window

    // Work-unit knobs (elements, tile-aligned); see IndexerScoreProgramConfig.
    const auto& cfg = attrs.program_config;
    TT_FATAL(
        cfg.q_chunk_size % tt::constants::TILE_HEIGHT == 0 && cfg.k_chunk_size % tt::constants::TILE_WIDTH == 0,
        "q_chunk_size {} / k_chunk_size {} must be tile-aligned",
        cfg.q_chunk_size,
        cfg.k_chunk_size);
    const uint32_t QC = cfg.q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t KC = cfg.k_chunk_size / tt::constants::TILE_WIDTH;
    const uint32_t HB = resolve_head_group(cfg, Hi);
    TT_FATAL(
        QC > 0 && (Sq / tt::constants::TILE_HEIGHT) % QC == 0,
        "q_chunk_size {} must divide Sq {}",
        cfg.q_chunk_size,
        Sq);
    TT_FATAL(KC > 0 && KC <= T / tt::constants::TILE_WIDTH, "k_chunk_size {} out of range (T={})", cfg.k_chunk_size, T);
    // KC need not divide Tt: the last unit is then partial (compute runs a full KC strip, writer clips).
    TT_FATAL(HB > 0 && Hi % HB == 0, "head_group_size {} must divide Hi {}", HB, Hi);

    // num_groups: 1 sums all heads (DSA/GLM); G>1 emits G per-group planes (M3). G>1 reuses the all-resident
    // full-strip path one group at a time (the streaming/per-column fallback is not wired for groups).
    const uint32_t G = attrs.num_groups;
    TT_FATAL(G >= 1 && Hi % G == 0, "num_groups {} must be >= 1 and divide Hi {}", G, Hi);
    if (G > 1) {
        TT_FATAL(HB == Hi, "num_groups {}>1 requires all heads resident (head_group_size 0 or Hi); got HB={}", G, HB);
        TT_FATAL(
            KC >= 2,
            "num_groups {}>1 requires k_chunk_size>=64 (the full-strip path); got k_chunk_size={}",
            G,
            cfg.k_chunk_size);
    }

    // block_size: 0 = no pooling; >0 = block-max-pool -> [B,G,Sq,T/block_size] (M3). Guards fire only when
    // pooling. A block must align to T and the k-chunk boundary, and blocks-per-unit must fit TILE_HEIGHT.
    const uint32_t bs = attrs.block_size;
    if (bs > 0) {
        TT_FATAL(
            bs % tt::constants::TILE_WIDTH == 0,
            "block_size {} must be a multiple of {}",
            bs,
            tt::constants::TILE_WIDTH);
        TT_FATAL(T % bs == 0, "block_size {} must divide T {}", bs, T);
        TT_FATAL(
            cfg.k_chunk_size % bs == 0,
            "block_size {} must divide k_chunk_size {} (a block can't straddle a work unit)",
            bs,
            cfg.k_chunk_size);
        // No partial last unit: every unit emits exactly blocks_per_unit aligned block-scores.
        const uint32_t Tt = T / tt::constants::TILE_WIDTH;
        TT_FATAL(Tt % KC == 0, "block_size pooling requires k_chunk_size {} to divide T {}", cfg.k_chunk_size, T);
        const uint32_t block_tiles = bs / tt::constants::TILE_WIDTH;
        const uint32_t blocks_per_unit = KC / block_tiles;
        // The writer writes each unit's bf16 output slice at offset unit*blocks_per_unit*2; Blackhole's 16 B
        // write/source alignment requires blocks_per_unit a multiple of 8. Net: k_chunk_size/block_size in
        // {8,16,24,32}.
        constexpr uint32_t kBf16AlignBlocks = 8;  // 16 B / 2 B
        TT_FATAL(
            blocks_per_unit % kBf16AlignBlocks == 0,
            "block_size pooling needs k_chunk_size/block_size (= {}) to be a multiple of {} so each unit's "
            "row-major output slice is 16 B-aligned; set k_chunk_size to a multiple of {}*block_size",
            blocks_per_unit,
            kBf16AlignBlocks,
            kBf16AlignBlocks);
        TT_FATAL(
            blocks_per_unit <= tt::constants::TILE_HEIGHT,
            "blocks per work unit (k_chunk_size/block_size = {}) must be <= {}; reduce k_chunk_size",
            blocks_per_unit,
            tt::constants::TILE_HEIGHT);
    }
}

IndexerScoreDeviceOperation::spec_return_value_t IndexerScoreDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& q_shape = tensor_args.q.logical_shape();
    const auto& k_shape = tensor_args.k.logical_shape();
    // score [B, num_groups, Sq, T_out], row-major bf16. num_groups==1 = head-summed (DSA/GLM); >1 = one
    // plane per GQA group (M3). T_out = T, or T/block_size when block-max-pooling.
    const uint32_t T_out = attrs.block_size ? k_shape[2] / attrs.block_size : k_shape[2];
    ttnn::Shape out_shape({q_shape[0], attrs.num_groups, q_shape[2], T_out});
    return tt::tt_metal::TensorSpec(
        out_shape,
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), tensor_args.q.memory_config()));
}

IndexerScoreDeviceOperation::tensor_return_value_t IndexerScoreDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.q.device());
}

// Matmul-FLOP performance model: report ideal matmul cycles = num_mul_adds / (cores * peak), so the
// profiler's ideal/actual ratio equals the math-util test's mm_flops / (cores * device_cycles * peak).
// Every term matches the test: causal-valid output tiles only, actual cores, fidelity-scaled BH peak.
tt::tt_metal::operation::OpPerformanceModelGeneral<IndexerScoreDeviceOperation::tensor_return_value_t>
IndexerScoreDeviceOperation::create_op_performance_model(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    const auto& q = tensor_args.q;
    const auto& k = tensor_args.k;
    const tt::tt_metal::operation::Tensors input_tensors = {q, k, tensor_args.weights};

    // Matmul throughput model is Blackhole-specific (the only validated arch).
    const tt::ARCH arch = q.device()->arch();
    if (arch != tt::ARCH::BLACKHOLE) {
        return tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t>(input_tensors, output, 0);
    }

    const auto& q_shape = q.logical_shape();
    const auto& k_shape = k.logical_shape();
    const uint32_t B = q_shape[0];
    const uint32_t Hi = q_shape[1];
    const uint32_t D = q_shape[3];
    const uint32_t Sqt = q_shape[2] / tt::constants::TILE_HEIGHT;
    const uint32_t Tt = k_shape[2] / tt::constants::TILE_WIDTH;
    const uint32_t ratio = attrs.key_compression_ratio;

    // Causal-valid output tiles V = sum_rows min(kv_len_tiles, chunk_t + row + 1) (masked future excluded;
    // matches the test's sp7_valid_tiles()). kv_len caps per-row valid columns; nullopt == full Tt.
    const uint32_t kv_len_tiles = attrs.kv_len.has_value() ? attrs.kv_len.value() / tt::constants::TILE_WIDTH : Tt;
    uint64_t valid_tiles = 0;
    for (uint32_t s = 0; s < Sqt; ++s) {
        const uint64_t query_end_exclusive =
            static_cast<uint64_t>(attrs.chunk_start_idx) + (static_cast<uint64_t>(s) + 1) * tt::constants::TILE_HEIGHT;
        const uint64_t valid_key_rows = query_end_exclusive / ratio;
        const uint64_t touched_key_tiles = (valid_key_rows + tt::constants::TILE_WIDTH - 1) / tt::constants::TILE_WIDTH;
        valid_tiles += std::min<uint64_t>(kv_len_tiles, touched_key_tiles);
    }

    // Per valid 32x32 tile per head: (32*32) outputs x 2*D FLOPs; summed over heads/tiles/batch
    // (matches the test's indexer_mm_flops()).
    const uint64_t num_mul_adds =
        2ull * valid_tiles * Hi * B * static_cast<uint64_t>(tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH) * D;

    // Cores used: the banded schedule's (group_rows x row_blocks) x cols rectangle, via the same helper the
    // factory uses (block-split included). The fused ring factory reserves columns for its all-gather workers;
    // model the same reduced compute width so ideal/actual reports use the real FPU core count.
    const uint32_t QC = attrs.program_config.q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t KC = attrs.program_config.k_chunk_size / tt::constants::TILE_WIDTH;
    const uint32_t group_count = Sqt / QC;
    const uint32_t band_count = units_in_group(KC, Tt);  // ceil(Tt/KC); shared with the factory
    const auto grid = op_grid(q.device()->compute_with_storage_grid_size(), attrs.program_config);
    uint32_t compute_grid_x = grid.x;
    if (attrs.has_fused_ring()) {
        const uint32_t ag_worker_cores = attrs.fused_ring->num_links * 2u;  // forward + backward per link
        const uint32_t reserved_cols = (ag_worker_cores + grid.y - 1) / grid.y;
        TT_FATAL(
            compute_grid_x > reserved_cols,
            "indexer_score fused: grid too small to reserve {} AG columns",
            reserved_cols);
        compute_grid_x = ring_compute_cols(
            q.device()->compute_with_storage_grid_size(), attrs.program_config, reserved_cols);  // (P1.6d)
    }
    const uint64_t num_cores = banded_core_count(group_count, band_count, compute_grid_x, grid.y);

    // Blackhole matmul peak: 4096 mul-adds/cycle/core at LoFi, scaled by the fidelity multiplier.
    const auto math_fidelity = std::get<0>(ttnn::get_compute_kernel_config_args(arch, attrs.compute_kernel_config));
    constexpr uint64_t tensix_mul_adds_per_cycle_lofi = 4096;
    const int ideal_compute_cycles = static_cast<int>(std::ceil(
        (static_cast<double>(num_mul_adds) / static_cast<double>(num_cores * tensix_mul_adds_per_cycle_lofi)) *
        static_cast<double>(tt::tt_metal::operation::OpPerformanceModel::fidelity_multiplier(math_fidelity))));

    return tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t>(
        input_tensors, output, ideal_compute_cycles);
}

std::tuple<IndexerScoreDeviceOperation::operation_attributes_t, IndexerScoreDeviceOperation::tensor_args_t>
IndexerScoreDeviceOperation::invoke(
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
    uint32_t key_stripe_split) {
    return {
        operation_attributes_t{
            .chunk_start_idx = chunk_start_idx,
            .key_compression_ratio = key_compression_ratio,
            .seq_shard_axes = std::move(seq_shard_axes),
            .apply_relu = apply_relu,
            .num_groups = num_groups,
            .block_size = block_size,
            .synthesize_gate = synthesize_gate,
            .gate_scale = gate_scale,
            .program_config = program_config,
            .compute_kernel_config = compute_kernel_config,
            .cache_batch_idx = cache_batch_idx,
            .kv_len = kv_len,
            .block_cyclic = block_cyclic,
            .key_stripe_split = key_stripe_split},
        tensor_args_t{.q = q, .k = k, .weights = weights}};
}

}  // namespace ttnn::operations::bringup::ds41::indexer_score

namespace ttnn::experimental::bringup::ds41 {

namespace {

// seq_shard_axes names the mesh axes the query seq is sharded over, outermost (SP ring) -> innermost (TP
// sub-shard). Decompose to the (SP, TP) roles the validation + causal geometry use: {} -> (none, none) =
// linear device order; {sp} -> (sp, none); {sp, tp} -> (sp, tp). allow_subshard is false for MSA (no TP
// sub-shard -> at most one axis).
std::pair<std::optional<uint32_t>, std::optional<uint32_t>> split_seq_shard_axes(
    const std::vector<uint32_t>& axes, bool allow_subshard) {
    const uint32_t max_axes = allow_subshard ? 2u : 1u;
    TT_FATAL(
        axes.size() <= max_axes,
        "indexer_score: seq_shard_axes takes at most {} axis/axes [SP{}], got {}",
        max_axes,
        allow_subshard ? ", TP" : "",
        axes.size());
    return {
        axes.empty() ? std::nullopt : std::optional<uint32_t>(axes[0]),
        axes.size() >= 2 ? std::optional<uint32_t>(axes[1]) : std::nullopt};
}

// Shared launch path for both frontends: resolve the compute-kernel config from the matmul-input dtypes,
// then pack and launch the one device op. The flavour knobs are decided by the caller below.
ttnn::Tensor launch_indexer_score(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    std::optional<uint32_t> chunk_start_idx,
    uint32_t key_compression_ratio,
    bool apply_relu,
    uint32_t num_groups,
    uint32_t block_size,
    bool synthesize_gate,
    float gate_scale,
    const ttnn::operations::bringup::ds41::indexer_score::IndexerScoreProgramConfig& program_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    std::optional<uint32_t> cache_batch_idx,
    std::optional<uint32_t> kv_len,
    std::vector<uint32_t> seq_shard_axes,
    bool allow_subshard,
    std::optional<uint32_t> block_cyclic_sp_axis,
    std::optional<uint32_t> block_cyclic_chunk_local,
    bool block_cyclic_cache_tp_sharded = false,  // KV dedup key remap; both DSA and MSA frontends pass it through
    // Fused ring (all-gather subsumed): k is the gathered [B,1,T,D] persistent output buffer, k_local is this
    // chip's SP shard = the all-gather INPUT, fused_ring carries the AG config. Both nullopt = the classic path.
    std::optional<ttnn::Tensor> k_local = std::nullopt,
    std::optional<ttnn::operations::bringup::ds41::indexer_score::FusedRingConfig> fused_ring = std::nullopt,
    // Trace-safe metadata: 1-element uint32 chunk_start_idx read on-device (see tensor_args_t). nullopt =
    // the host-scalar path, byte-identical to before.
    std::optional<ttnn::Tensor> chunk_start_idx_tensor = std::nullopt,
    // Real-token end (actual_end) read on-device, capping the derived kv_len at ceil32(valid_end) so the
    // metadata bound matches the scalar one on a partial chunk. nullopt = uncapped (padded-window end).
    std::optional<ttnn::Tensor> valid_end_tensor = std::nullopt,
    // Trace-safe cache-slot select: 1-element uint32 USER id read on-device, recomposed with the two
    // layer terms below (see tensor_args_t::cache_batch_idx_tensor). nullopt = the scalar path.
    std::optional<ttnn::Tensor> cache_batch_idx_tensor = std::nullopt,
    uint32_t index_cache_num_layers = 1,
    uint32_t index_cache_layer_idx = 0,
    // Bring-up fork: natural query blocks with a block-cyclic key cache (operation_attributes_t).
    bool natural_query_blocks = false,
    // Bring-up fork block epilogue (operation_attributes_t::block_keys, tensor_args_t::block_bias / block_max_out).
    uint32_t block_keys = 0,
    std::optional<ttnn::Tensor> block_bias = std::nullopt,
    std::optional<ttnn::Tensor> block_max_out = std::nullopt,
    bool block_max_pin = false,
    // Bring-up fork (P.31): natural_query_blocks with the queries' own rows per SP rank (operation_attributes_t).
    uint32_t natural_query_rows = 0,
    // Bring-up fork (PB.3A): one lane of a packed chunk (operation_attributes_t::natural_query_lane_lo / hi).
    uint32_t natural_query_lane_lo = 0,
    uint32_t natural_query_lane_hi = 0,
    // Bring-up fork (PB.3A): one ring call over every lane (operation_attributes_t::lane_rows).
    uint32_t lane_rows = 0,
    std::vector<uint32_t> lane_starts = {},
    std::vector<uint32_t> lane_kv_lens = {},
    std::vector<uint32_t> lane_buffer = {},
    std::vector<ttnn::Tensor> k_extra = {},
    std::vector<ttnn::Tensor> k_local_extra = {},
    // Bring-up fork (PB.3M): each lane buffer gathered to its own lanes' extent (operation_attributes_t).
    bool lane_own_extent = false,
    // Bring-up fork (PB.7C): per-device query-row ranges (operation_attributes_t::lane_ranges).
    std::vector<uint32_t> lane_ranges = {},
    // Bring-up fork (PB.KR): every shard of the keys already in k (operation_attributes_t::keys_gathered).
    bool keys_gathered = false,
    // Bring-up fork (PB.FBM): block maxes on the compute kernel (operation_attributes_t::block_max_compute).
    bool block_max_compute = false,
    // Bring-up fork (IL.1): operation_attributes_t::qk_transposed / qk_lofi.
    bool qk_transposed = false,
    bool qk_lofi = false,
    std::optional<ttnn::Tensor> block_max_output = std::nullopt,
    uint32_t block_max_from_length = 0) {
    // Decompose the seq-shard axes into the SP/TP roles the validation + causal geometry below reason about.
    const auto [cluster_axis, seq_subshard_axis] = split_seq_shard_axes(seq_shard_axes, allow_subshard);
    using OperationType = ttnn::operations::bringup::ds41::indexer_score::IndexerScoreDeviceOperation;
    using ttnn::operations::bringup::ds41::indexer_score::BlockCyclicLayout;

    const uint32_t Sq = q.logical_shape()[2];
    // Bring-up fork (P.31): natural_query_rows, checked first (the block-cyclic query checks below read it)
    if (natural_query_rows != 0) {
        TT_FATAL(
            natural_query_blocks && natural_query_rows % tt::constants::TILE_HEIGHT == 0,
            "indexer_score: natural_query_rows ({}) needs natural_query_blocks and a tile-aligned count",
            natural_query_rows);
        TT_FATAL(
            natural_query_rows >= Sq,
            "indexer_score: natural_query_rows ({}) must hold a device's Sq ({}) query rows",
            natural_query_rows,
            Sq);
    }
    TT_FATAL(
        key_compression_ratio == 1 || key_compression_ratio == 2 || key_compression_ratio == 4,
        "indexer_score: key_compression_ratio must be 1 or 4, or 2 in the bring-up fork (got {})",
        key_compression_ratio);
    const bool full_mesh = fused_ring.has_value() && fused_ring->full_mesh;

    // Block-cyclic (per-SP-shard) K layout -- interface matches ttnn.transformer.sparse_sdpa: the caller
    // names the MESH AXIS the cache was striped over (block_cyclic_sp_axis) and passes the per-shard chunk
    // length (block_cyclic_chunk_local); `sp` is DERIVED from the mesh shape on that axis, so a caller cannot
    // pass an sp that disagrees with the device. Both set together or neither. sp == 1 (single chip / size-1
    // axis) is the identity permutation, represented as no block-cyclic layout.
    if (full_mesh) {
        TT_FATAL(
            !cluster_axis.has_value() && !seq_subshard_axis.has_value(),
            "indexer_score fused full-mesh mode requires empty sequence-axis roles");
        TT_FATAL(
            !block_cyclic_sp_axis.has_value(),
            "indexer_score fused full-mesh mode takes block_cyclic_chunk_local without block_cyclic_sp_axis");
        // Complete-mesh mode expresses the sp*tp striping through sp = mesh_size directly, so the TP-dedup
        // flag is redundant here and would double-apply the split in the reader's invP divisors.
        TT_FATAL(
            !block_cyclic_cache_tp_sharded,
            "indexer_score fused full-mesh mode already stripes the key cache across every device; "
            "block_cyclic_cache_tp_sharded must be unset");
    } else {
        TT_FATAL(
            block_cyclic_sp_axis.has_value() == block_cyclic_chunk_local.has_value(),
            "indexer_score: block_cyclic_sp_axis and block_cyclic_chunk_local must both be set or both unset "
            "(got sp_axis={}, chunk_local={})",
            block_cyclic_sp_axis.has_value(),
            block_cyclic_chunk_local.has_value());

        // Same requirement as sparse_sdpa: key_stripe_split is only ever set inside the block-cyclic branch
        // below, so a tp_sharded request without a layout would leave it at 1 and score the TP-striped cache as
        // contiguous -- wrong logits, silently. Reject it here instead.
        TT_FATAL(
            !block_cyclic_cache_tp_sharded || block_cyclic_sp_axis.has_value(),
            "indexer_score: block_cyclic_cache_tp_sharded requires block_cyclic_sp_axis / block_cyclic_chunk_local");
    }
    // seq_shard_axes[1] (2D TP sub-shard) only means anything with a block-cyclic layout; reject a stray one.
    TT_FATAL(
        !seq_subshard_axis.has_value() || block_cyclic_sp_axis.has_value(),
        "indexer_score: seq_shard_axes[1] (TP sub-shard) requires a block-cyclic layout "
        "(block_cyclic_sp_axis/chunk_local)");
    // Fused ring gathers along cluster_axis while the block-cyclic shard mapping derives sp from
    // block_cyclic_sp_axis; the reader's shard math assumes sp == ring_size, so the two must be the SAME mesh
    // axis (production always passes both = the SP axis).
    if (fused_ring.has_value() && !full_mesh && block_cyclic_sp_axis.has_value()) {
        TT_FATAL(
            cluster_axis.has_value() && *cluster_axis == *block_cyclic_sp_axis,
            "indexer_score fused: block_cyclic_sp_axis ({}) must equal cluster_axis (the ring axis)",
            *block_cyclic_sp_axis);
    }
    std::optional<BlockCyclicLayout> block_cyclic = std::nullopt;
    uint32_t key_stripe_split = 1;  // >1 only for a TP-deduplicated (GLM-5.3) key cache; see below
    if (full_mesh && block_cyclic_chunk_local.has_value()) {
        const uint32_t sp = q.device()->get_view().shape().mesh_size();
        const uint32_t query_chunk_local = *block_cyclic_chunk_local;
        TT_FATAL(
            query_chunk_local == Sq,
            "indexer_score fused full-mesh block_cyclic_chunk_local ({}) must equal q_isl ({})",
            query_chunk_local,
            Sq);
        TT_FATAL(
            query_chunk_local % key_compression_ratio == 0,
            "indexer_score: block_cyclic_chunk_local ({}) must be divisible by key_compression_ratio ({})",
            query_chunk_local,
            key_compression_ratio);
        block_cyclic = BlockCyclicLayout{.sp = sp, .chunk_local = query_chunk_local / key_compression_ratio};
    } else if (block_cyclic_sp_axis.has_value()) {
        const auto mesh_shape = q.device()->get_view().shape();
        const uint32_t sp_axis = *block_cyclic_sp_axis;
        TT_FATAL(
            sp_axis < mesh_shape.dims(),
            "indexer_score: block_cyclic_sp_axis ({}) out of range for mesh rank {}",
            sp_axis,
            mesh_shape.dims());
        const uint32_t sp = mesh_shape[sp_axis];
        const uint32_t tp = static_cast<uint32_t>(mesh_shape.mesh_size()) / sp;  // remaining (TP) device count
        const uint32_t query_chunk_local = *block_cyclic_chunk_local;
        TT_FATAL(
            query_chunk_local % key_compression_ratio == 0,
            "indexer_score: block_cyclic_chunk_local ({}) must be divisible by key_compression_ratio ({})",
            query_chunk_local,
            key_compression_ratio);
        // Bring-up fork (P.31): with natural_query_rows the queries' own rows per SP rank take chunk_local's place in
        // the query checks below (the keys keep chunk_local's stripes).
        const uint32_t query_rows =
            (natural_query_blocks && natural_query_rows != 0) ? natural_query_rows : query_chunk_local;
        // chunk_local is one of exactly two legal values (the cross-check sparse_sdpa also applies): q's
        // per-chip seq length (seq sharded only on the SP axis) or tp*q_isl (seq also sliced across the TP
        // axis, post-reshard). Anything else is a producer bug.
        TT_FATAL(
            query_rows == Sq || query_rows == Sq * tp,
            "indexer_score: block_cyclic_chunk_local / natural_query_rows ({}) must be q_isl ({}) or tp*q_isl ({})",
            query_rows,
            Sq,
            Sq * tp);
        // Seq sharded across BOTH axes (chunk_local == tp*q_isl, tp > 1) needs the second axis's seq offset.
        // Two ways to supply it:
        //   (a) seq_shard_axes=[] -> the flat row-major device rank (a*B+b) folds BOTH axes in, so the LINEAR
        //       chunk_start is each device's position -- but that linear form is only exact for a slab-aligned
        //       (boundary_chip == 0) start; mid-slab (rotated) starts drift (see device_causal_geometry).
        //   (b) seq_shard_axes=[SP, TP] -> the EXACT block-cyclic geometry (mirroring rotated_chip_positions)
        //       adds the tp_rank*Sq sub-offset. Rotation-exact.
        // A lone SP axis (seq_shard_axes=[SP]) would miss the TP offset entirely -- reject that.
        const bool both_axes = (query_rows == Sq * tp && tp > 1);
        TT_FATAL(
            !(both_axes && cluster_axis.has_value() && !seq_subshard_axis.has_value()),
            "indexer_score: block_cyclic_chunk_local == tp*q_isl (tp={} > 1) with seq_shard_axes=[SP] needs the "
            "TP axis too (seq_shard_axes=[SP, TP]) so the second axis's seq offset is applied; or pass "
            "seq_shard_axes=[] (flat linearization).",
            tp);
        if (seq_subshard_axis.has_value()) {
            TT_FATAL(
                cluster_axis.has_value() && both_axes,
                "indexer_score: seq_shard_axes TP axis needs the SP axis present (seq_shard_axes=[SP, TP]) and a "
                "2D seq shard (block_cyclic_chunk_local == tp*q_isl); got has_sp_axis={}, chunk_local={}, Sq*tp={}",
                cluster_axis.has_value(),
                query_rows,
                Sq * tp);
            TT_FATAL(
                *seq_subshard_axis < mesh_shape.dims() && *seq_subshard_axis != *cluster_axis,
                "indexer_score: seq_shard_axes TP axis ({}) must be an in-range mesh axis distinct from the SP "
                "axis ({})",
                *seq_subshard_axis,
                *cluster_axis);
        }
        // block_cyclic stores the QUERY sharding {sp, chunk_local} (as in sparse_sdpa); KV dedup stripes the
        // KEYS tp-times finer, recorded separately as key_stripe_split (see operation_attributes_t).
        if (block_cyclic_cache_tp_sharded) {
            TT_FATAL(
                (query_chunk_local / key_compression_ratio) % (tp * tt::constants::TILE_WIDTH) == 0,
                "indexer_score: block_cyclic_cache_tp_sharded needs block_cyclic_chunk_local ({}) divisible by tp ({}) "
                "with a tile-aligned ({}) per-stripe chunk",
                query_chunk_local,
                tp,
                tt::constants::TILE_WIDTH);
            key_stripe_split = tp;
        }
        // sp == 1 unsplit is the identity permutation -> leave K contiguous. A tp-split cache still needs the
        // remap at sp == 1 (the gathered buffer is TP-stripe-major) and its geometry is unchanged there.
        if (sp > 1 || key_stripe_split > 1) {
            block_cyclic = BlockCyclicLayout{.sp = sp, .chunk_local = query_chunk_local / key_compression_ratio};
        }
    }

    // base = the absolute chunk_start of this op's rank 0. Omit it -> deduce the start of the gathered chunk:
    //   * block-cyclic: the gathered chunk IS the global chunk (sp*chunk_local) -> base = T - chunk.
    //   * contiguous: the gathered chunk is seq_ring*Sq. Normally seq_ring is the SP ring; for the identity
    //     block-cyclic SP=1 + TP sub-shard it is the TP ring instead.
    // The deduced window ends at T (incompatible with a growing kv_len < T -- pass chunk_start_idx there).
    TT_FATAL(
        !(chunk_start_idx.has_value() && chunk_start_idx_tensor.has_value()),
        "indexer_score: chunk_start_idx and chunk_start_idx_tensor are mutually exclusive");
    uint32_t base = 0;
    if (chunk_start_idx.has_value()) {
        base = *chunk_start_idx;
    } else {
        const uint32_t T = k.logical_shape()[2];
        if (block_cyclic.has_value()) {
            const uint32_t query_chunk = block_cyclic->sp * block_cyclic->chunk_local * key_compression_ratio;
            TT_FATAL(
                static_cast<uint64_t>(T) * key_compression_ratio >= query_chunk,
                "indexer_score: cannot deduce chunk_start_idx -- compressed T={} (ratio {}) is shorter than "
                "global query chunk={}. Pass chunk_start_idx "
                "explicitly if K does not equal history + the gathered chunk.",
                T,
                key_compression_ratio,
                query_chunk);
            base = T * key_compression_ratio - query_chunk;
        } else {
            // seq_ring = max_rank + 1 (get_linearized_index returns coord-min; get_topological_dimension would
            // over-count on a nonzero-offset sub-mesh). A TP sub-shard is possible here only for SP=1, whose
            // block-cyclic permutation is stored as contiguous, so TP is the sequence-bearing axis.
            const auto seq_axis = seq_subshard_axis.has_value() ? seq_subshard_axis : cluster_axis;
            const uint32_t seq_ring =
                ttnn::operations::bringup::ds41::indexer_score::max_linearized_rank(q, seq_axis) + 1;
            TT_FATAL(
                static_cast<uint64_t>(T) * key_compression_ratio >= seq_ring * Sq,
                "indexer_score: cannot deduce chunk_start_idx -- compressed T={} (ratio {}) < "
                "seq_ring({})*Sq({}) query tokens. Pass chunk_start_idx "
                "explicitly if K does not equal history + the gathered query chunk.",
                T,
                key_compression_ratio,
                seq_ring,
                Sq);
            base = T * key_compression_ratio - seq_ring * Sq;
        }
    }

    // Default math_fidelity follows the matmul-input dtypes (both bfp8 -> LoFi, else HiFi2); a caller config
    // overrides per field. fp32-dest acc / full-sync default off (the only modes the custom LLK is validated for).
    // fork: bfloat4_b counts as block float (LoFi multiplies its 3-bit mantissas exactly)
    const auto bfp = [](DataType d) { return d == DataType::BFLOAT8_B || d == DataType::BFLOAT4_B; };
    const bool both_bfp8 = bfp(q.dtype()) && bfp(k.dtype());
    const auto resolved = ttnn::init_device_compute_kernel_config(
        q.device()->arch(),
        compute_kernel_config,
        /*default_fidelity=*/both_bfp8 ? tt::tt_metal::MathFidelity::LoFi : tt::tt_metal::MathFidelity::HiFi2,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/false,
        /*default_l1_acc=*/false,
        /*default_dst_full_sync_en=*/false);
    auto [operation_attributes, tensor_args] = OperationType::invoke(
        q,
        k,
        weights,
        base,
        key_compression_ratio,
        apply_relu,
        num_groups,
        block_size,
        synthesize_gate,
        gate_scale,
        program_config,
        resolved,
        cache_batch_idx,
        kv_len,
        std::move(seq_shard_axes),
        block_cyclic,
        key_stripe_split);
    // Attach the fused-ring config + local shard (both nullopt on the classic path -> byte-identical behavior).
    operation_attributes.fused_ring = std::move(fused_ring);
    tensor_args.k_local = std::move(k_local);
    tensor_args.chunk_start_idx_tensor = std::move(chunk_start_idx_tensor);
    tensor_args.valid_end_tensor = std::move(valid_end_tensor);
    tensor_args.cache_batch_idx_tensor = std::move(cache_batch_idx_tensor);
    tensor_args.block_max_output = std::move(block_max_output);
    operation_attributes.block_max_from_length = block_max_from_length;
    operation_attributes.index_cache_num_layers = index_cache_num_layers;
    operation_attributes.index_cache_layer_idx = index_cache_layer_idx;
    if (natural_query_blocks) {
        TT_FATAL(
            block_cyclic.has_value() && cluster_axis.has_value() && !full_mesh,
            "indexer_score: natural_query_blocks needs a block-cyclic key cache on an SP axis ring "
            "(block_cyclic_sp_axis / block_cyclic_chunk_local, cluster_axis set, SP > 1)");
        TT_FATAL(
            !tensor_args.chunk_start_idx_tensor.has_value() && chunk_start_idx.has_value(),
            "indexer_score: natural_query_blocks needs the host-scalar chunk_start_idx (the metadata path derives "
            "the rotated geometry on device)");
    }
    operation_attributes.natural_query_blocks = natural_query_blocks;
    operation_attributes.natural_query_rows = natural_query_rows;
    TT_FATAL(
        natural_query_lane_hi == 0 || (natural_query_blocks && natural_query_lane_lo < natural_query_lane_hi &&
                                       natural_query_lane_lo % tt::constants::TILE_HEIGHT == 0),
        "indexer_score: natural_query_lane [{}, {}) needs natural_query_blocks and a tile-aligned lo < hi",
        natural_query_lane_lo,
        natural_query_lane_hi);
    operation_attributes.natural_query_lane_lo = natural_query_lane_lo;
    operation_attributes.natural_query_lane_hi = natural_query_lane_hi;
    // Bring-up fork block epilogue: the writer biases / pools the untilized scores of the fused ring program.
    const bool epilogue = block_bias.has_value() || block_max_out.has_value();
    TT_FATAL(
        epilogue == (block_keys > 0),
        "indexer_score: block_keys ({}) must be > 0 exactly when block_bias or block_max_out is given",
        block_keys);
    TT_FATAL(!block_max_pin || block_max_out.has_value(), "indexer_score: block_max_pin needs block_max_out");
    if (epilogue) {
        TT_FATAL(
            operation_attributes.fused_ring.has_value() && num_groups == 1 && block_size == 0 &&
                q.logical_shape()[0] == 1,
            "indexer_score: block_bias / block_max_out are supported by ring_indexer_score_dsa only (batch 1)");
        TT_FATAL(
            block_keys <= tt::constants::TILE_WIDTH && tt::constants::TILE_WIDTH % block_keys == 0,
            "indexer_score: block_keys ({}) must divide {}",
            block_keys,
            tt::constants::TILE_WIDTH);
        const uint32_t T = k.logical_shape()[2];
        const auto check = [&](const ttnn::Tensor& t,
                               DataType dtype,
                               Layout layout,
                               uint32_t align_cols,
                               const char* name) {
            const auto& shape = t.logical_shape();
            TT_FATAL(
                t.storage_type() == StorageType::DEVICE && t.dtype() == dtype && t.layout() == layout &&
                    t.memory_config().buffer_type() == BufferType::DRAM &&
                    t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "indexer_score: {} must be a DRAM-interleaved {} {} device tensor",
                name,
                layout,
                dtype);
            TT_FATAL(
                shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] == Sq && shape[3] % align_cols == 0 &&
                    static_cast<uint64_t>(shape[3]) * block_keys >= T,
                "indexer_score: {} must be [1, 1, Sq={}, NB] with NB a multiple of {} and NB * block_keys >= T ({}); "
                "got {}",
                name,
                Sq,
                align_cols,
                T,
                shape);
        };
        if (block_bias.has_value()) {
            check(*block_bias, DataType::BFLOAT16, Layout::TILE, 32, "block_bias");
        }
        if (block_max_out.has_value() && block_max_compute) {
            // PB.FBM: strip-major bf16 RM, one block = one key tile (32 keys)
            TT_FATAL(
                block_keys == tt::constants::TILE_WIDTH && !block_max_pin && !block_bias.has_value(),
                "indexer_score block_max_compute: needs block_keys 32, no block_max_pin, no block_bias; got block_keys "
                "{}",
                block_keys);
            const auto& t = *block_max_out;
            const auto& shape = t.logical_shape();
            const uint32_t Tt = (k.logical_shape()[2] + tt::constants::TILE_WIDTH - 1) / tt::constants::TILE_WIDTH;
            TT_FATAL(
                t.storage_type() == StorageType::DEVICE && t.dtype() == DataType::BFLOAT16 &&
                    t.layout() == Layout::ROW_MAJOR && t.memory_config().buffer_type() == BufferType::DRAM &&
                    t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "indexer_score block_max_compute: block_max_out must be a DRAM-interleaved ROW_MAJOR bf16 device "
                "tensor");
            // 512-byte pages of 8 blocks: [1, 1, Sq / 32 x NB / 8, 256], NB a multiple of 8 (the same bytes as
            // [1, 1, Sq / 32, NB x 32]; the small pages spread a strip over the DRAM banks)
            const uint32_t strips = Sq / tt::constants::TILE_HEIGHT;
            TT_FATAL(
                Sq % tt::constants::TILE_HEIGHT == 0 && shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 &&
                    shape[3] == 8 * tt::constants::TILE_HEIGHT && shape[2] % strips == 0 &&
                    (shape[2] / strips) * 8 >= Tt,
                "indexer_score block_max_compute: block_max_out must be [1, 1, Sq / 32 x NB / 8, 256] (Sq / 32 = {}, "
                "NB >= the key tiles {}); got {}",
                strips,
                Tt,
                shape);
        } else if (block_max_out.has_value()) {
            TT_FATAL(
                block_keys <= 8,
                "indexer_score: block_max_out needs block_keys <= 8 (a tile's fp32 run of 32 / block_keys values "
                "must be 16-byte aligned); got {}",
                block_keys);
            check(*block_max_out, DataType::FLOAT32, Layout::ROW_MAJOR, 4, "block_max_out");
        }
    }
    operation_attributes.block_keys = block_keys;
    TT_FATAL(!block_max_compute || block_max_out.has_value(), "indexer_score: block_max_compute needs block_max_out");
    operation_attributes.block_max_pin = block_max_pin;
    operation_attributes.block_max_compute = block_max_compute;
    // IL.1: the transposed score (fused ring, k chunk 32: the per-column head reduction) and its LoFi / bf16 options
    TT_FATAL(
        !qk_lofi || qk_transposed, "indexer_score qk_lofi: needs qk_transposed (q in srcA keeps the products exact)");
    if (qk_transposed) {
        TT_FATAL(
            fused_ring.has_value() && apply_relu && num_groups == 1 && block_size == 0 && !synthesize_gate &&
                program_config.k_chunk_size == tt::constants::TILE_WIDTH,
            "indexer_score qk_transposed: the fused ring DSA score with k_chunk_size 32 only (got k_chunk_size {})",
            program_config.k_chunk_size);
    }
    operation_attributes.qk_transposed = qk_transposed;
    operation_attributes.qk_lofi = qk_lofi;
    tensor_args.block_bias = std::move(block_bias);
    tensor_args.block_max_out = std::move(block_max_out);
    TT_FATAL(!lane_own_extent || lane_rows > 0, "indexer_score lane_own_extent: needs lane_rows (the lanes ring)");
    if (lane_rows > 0) {  // PB.3A: one ring call over every lane (operation_attributes_t::lane_rows)
        const size_t lanes = lane_starts.size();
        TT_FATAL(
            operation_attributes.fused_ring.has_value() && natural_query_blocks && natural_query_lane_hi == 0 &&
                !cache_batch_idx.has_value() && !tensor_args.cache_batch_idx_tensor.has_value(),
            "indexer_score lanes: the fused ring with natural_query_blocks, no natural_query_lane, no cache slot");
        TT_FATAL(
            lanes >= 1 && lane_kv_lens.size() == lanes && lane_buffer.size() == lanes &&
                k_extra.size() == k_local_extra.size() && k_extra.size() + 1 <= 8 &&
                lane_rows % tt::constants::TILE_HEIGHT == 0,
            "indexer_score lanes: {} lanes, {} kv_lens, {} buffers, {} / {} extra tensors (at most 7), lane_rows {}",
            lanes,
            lane_kv_lens.size(),
            lane_buffer.size(),
            k_extra.size(),
            k_local_extra.size(),
            lane_rows);
        uint32_t widest = 0;
        for (size_t l = 0; l < lanes; ++l) {
            TT_FATAL(lane_buffer[l] <= k_extra.size(), "indexer_score lanes: lane {} buffer {}", l, lane_buffer[l]);
            TT_FATAL(
                lane_starts[l] % tt::constants::TILE_WIDTH == 0, "indexer_score lanes: lane start not tile-aligned");
            widest = std::max(widest, lane_kv_lens[l]);
        }
        TT_FATAL(
            kv_len.has_value() && *kv_len == widest,
            "indexer_score lanes: kv_len must be the largest lane's ({} vs {})",
            kv_len.value_or(0),
            widest);
        for (size_t i = 0; i < k_extra.size(); ++i) {
            // (one shape: lanes of different key capacities scored wrong keys on the smaller lanes,
            // deepseek_v41_flash_d_p PB.3A tests/packed/test_onecall_sizes.py; cause not isolated)
            TT_FATAL(
                k_extra[i].logical_shape() == k.logical_shape() && k_extra[i].dtype() == k.dtype() &&
                    k_extra[i].memory_config() == k.memory_config() &&
                    k_local_extra[i].logical_shape() == tensor_args.k_local->logical_shape() &&
                    k_local_extra[i].dtype() == tensor_args.k_local->dtype() &&
                    k_local_extra[i].memory_config() == tensor_args.k_local->memory_config(),
                "indexer_score lanes: k_extra / k_local_extra must match k / k_local (one key capacity)");
        }
        operation_attributes.lane_rows = lane_rows;
        operation_attributes.lane_starts = std::move(lane_starts);
        operation_attributes.lane_kv_lens = std::move(lane_kv_lens);
        operation_attributes.lane_buffer = std::move(lane_buffer);
        operation_attributes.lane_own_extent = lane_own_extent;
        tensor_args.k_extra = std::move(k_extra);
        tensor_args.k_local_extra = std::move(k_local_extra);
    }
    TT_FATAL(
        !keys_gathered || !lane_ranges.empty(),
        "indexer_score keys_gathered: needs lane_ranges (the keys each device reads already in k)");
    if (!lane_ranges.empty()) {  // PB.7C: per-device query-row ranges (operation_attributes_t::lane_ranges)
        using A = ttnn::operations::bringup::ds41::indexer_score::operation_attributes_t;
        const uint32_t range_sq = q.logical_shape()[2];
        const uint32_t range_qc = program_config.q_chunk_size;
        TT_FATAL(
            operation_attributes.fused_ring.has_value() && natural_query_blocks && natural_query_lane_hi == 0 &&
                lane_rows == 0 && !cache_batch_idx.has_value() && !tensor_args.cache_batch_idx_tensor.has_value() &&
                !tensor_args.has_chunk_start_metadata() && !tensor_args.has_valid_end_metadata(),
            "indexer_score lane_ranges: the fused ring with natural_query_blocks; no lane_rows, natural_query_lane, "
            "cache slot or metadata tensors");
        TT_FATAL(
            lane_ranges.size() % A::kRangeStride == 0 && k_extra.size() == k_local_extra.size() &&
                k_extra.size() + 1 <= 8,
            "indexer_score lane_ranges: {} words (a multiple of {} a device), {} / {} extra tensors (at most 7)",
            lane_ranges.size(),
            A::kRangeStride,
            k_extra.size(),
            k_local_extra.size());
        uint32_t widest = 0;
        for (size_t d = 0; d < lane_ranges.size(); d += A::kRangeStride) {
            const uint32_t n = lane_ranges[d];
            TT_FATAL(
                n <= A::kRangesMax, "indexer_score lane_ranges: {} ranges on a device (at most {})", n, A::kRangesMax);
            for (uint32_t e = 0; e < n; ++e) {
                const uint32_t* r = &lane_ranges[d + 1 + e * A::kRangeWords];
                TT_FATAL(
                    r[0] < r[1] && r[1] <= range_sq && r[0] % range_qc == 0 && r[1] % range_qc == 0 &&
                        r[2] <= k_extra.size() && r[3] % tt::constants::TILE_WIDTH == 0 &&
                        r[4] % tt::constants::TILE_WIDTH == 0 && r[4] <= k.logical_shape()[2],
                    "indexer_score lane_ranges: device word {} range {}: rows [{}, {}) (Sq {}, multiples of q_chunk "
                    "{}), buffer {} (of {}), start {} and kv_len {} (multiples of 32, kv_len <= {})",
                    d,
                    e,
                    r[0],
                    r[1],
                    range_sq,
                    range_qc,
                    r[2],
                    k_extra.size() + 1,
                    r[3],
                    r[4],
                    k.logical_shape()[2]);
                widest = std::max(widest, r[4]);
            }
        }
        TT_FATAL(
            kv_len.has_value() && *kv_len >= widest,
            "indexer_score lane_ranges: kv_len must cover every range's ({} vs {})",
            kv_len.value_or(0),
            widest);
        for (size_t i = 0; i < k_extra.size(); ++i) {  // (one key capacity, as the lanes ring: DS41-328)
            TT_FATAL(
                k_extra[i].logical_shape() == k.logical_shape() && k_extra[i].dtype() == k.dtype() &&
                    k_extra[i].memory_config() == k.memory_config() &&
                    k_local_extra[i].logical_shape() == tensor_args.k_local->logical_shape() &&
                    k_local_extra[i].dtype() == tensor_args.k_local->dtype() &&
                    k_local_extra[i].memory_config() == tensor_args.k_local->memory_config(),
                "indexer_score lane_ranges: k_extra / k_local_extra must match k / k_local (one key capacity)");
        }
        operation_attributes.lane_ranges = std::move(lane_ranges);
        operation_attributes.keys_gathered = keys_gathered;
        tensor_args.k_extra = std::move(k_extra);
        tensor_args.k_local_extra = std::move(k_local_extra);
    }
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace

ttnn::Tensor ring_indexer_score_dsa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& k_local,
    const std::vector<tt::tt_metal::GlobalSemaphore>& ag_multi_device_global_semaphore,
    std::optional<uint32_t> cluster_axis,
    ttnn::ccl::Topology topology,
    uint32_t num_links,
    std::optional<tt::tt_metal::SubDeviceId> ag_sub_device_id,
    std::optional<uint32_t> chunk_start_idx,
    uint32_t key_compression_ratio,
    const ttnn::operations::bringup::ds41::indexer_score::IndexerScoreProgramConfig& program_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    std::optional<uint32_t> cache_batch_idx,
    std::optional<uint32_t> kv_len,
    std::optional<uint32_t> seq_subshard_axis,
    std::optional<uint32_t> block_cyclic_sp_axis,
    std::optional<uint32_t> block_cyclic_chunk_local,
    bool block_cyclic_cache_tp_sharded,
    const std::optional<ttnn::Tensor>& chunk_start_idx_tensor,
    const std::optional<ttnn::Tensor>& valid_end_tensor,
    const std::optional<ttnn::Tensor>& cache_batch_idx_tensor,
    uint32_t index_cache_num_layers,
    uint32_t index_cache_layer_idx,
    bool natural_query_blocks,
    uint32_t block_keys,
    const std::optional<ttnn::Tensor>& block_bias,
    const std::optional<ttnn::Tensor>& block_max_out,
    bool block_max_pin,
    uint32_t natural_query_rows,
    uint32_t natural_query_lane_lo,
    uint32_t natural_query_lane_hi,
    uint32_t lane_rows,
    const std::vector<uint32_t>& lane_starts,
    const std::vector<uint32_t>& lane_kv_lens,
    const std::vector<uint32_t>& lane_buffer,
    const std::vector<ttnn::Tensor>& k_extra,
    const std::vector<ttnn::Tensor>& k_local_extra,
    bool lane_own_extent,
    const std::vector<uint32_t>& lane_ranges,
    bool keys_gathered,
    bool block_max_compute,
    bool qk_transposed,
    bool qk_lofi,
    uint32_t full_mesh_outer_axis,
    const std::optional<ttnn::Tensor>& block_max_output,
    uint32_t block_max_from_length) {
    // Fused DSA: same knobs as indexer_score_dsa (relu, one plane, no pool, real weights) + the all-gather it
    // subsumes. The factory auto-reserves the AG worker column(s) off the compute rectangle.
    ttnn::operations::bringup::ds41::indexer_score::FusedRingConfig fused_ring;
    fused_ring.num_links = num_links;
    fused_ring.topology = topology;
    fused_ring.ag_semaphore = ag_multi_device_global_semaphore;
    fused_ring.ag_sub_device_id = ag_sub_device_id;
    const auto mesh_shape = q.device()->get_view().shape();
    const bool full_mesh = !cluster_axis.has_value();
    TT_FATAL(
        full_mesh_outer_axis < 2 && (full_mesh || full_mesh_outer_axis == 0),
        "ring_indexer_score_dsa full_mesh_outer_axis must be 0 or 1, and only applies when cluster_axis is None; "
        "got {}",
        full_mesh_outer_axis);
    fused_ring.column_major = full_mesh_outer_axis == 1;
    std::vector<uint32_t> seq_shard_axes;
    if (full_mesh) {
        const uint32_t mesh_size = mesh_shape.mesh_size();
        TT_FATAL(num_links > 0, "ring_indexer_score_dsa cluster_axis=None requires num_links > 0");
        TT_FATAL(
            topology == ttnn::ccl::Topology::Ring || topology == ttnn::ccl::Topology::Linear,
            "ring_indexer_score_dsa cluster_axis=None requires Ring or Linear topology");
        TT_FATAL(
            !seq_subshard_axis.has_value(),
            "ring_indexer_score_dsa cluster_axis=None does not allow seq_subshard_axis");
        TT_FATAL(
            !block_cyclic_sp_axis.has_value(),
            "ring_indexer_score_dsa cluster_axis=None does not allow block_cyclic_sp_axis; pass only "
            "block_cyclic_chunk_local for a full-mesh block-cyclic cache");
        TT_FATAL(
            ttnn::operations::ccl::common::has_row_major_mesh_coordinates(q) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(k) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(weights) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(k_local),
            "ring_indexer_score_dsa cluster_axis=None requires row-major mesh coordinates for Q, K, weights, and "
            "K-local");
        TT_FATAL(
            ttnn::operations::bringup::ds41::indexer_score::is_replicated_across_complete_mesh(k),
            "ring_indexer_score_dsa cluster_axis=None requires the persistent gathered K buffer replicated "
            "across the complete mesh");
        // Extents, not placements: see the matching check in the program factory. Row-major coordinates
        // above pin the device ORDER the snake walks; these pin the per-device sequence EXTENT.
        TT_FATAL(
            k_local.logical_shape()[2] * mesh_size == k.logical_shape()[2],
            "ring_indexer_score_dsa cluster_axis=None expects K-local to be 1/{} of the gathered K extent; "
            "got {} and {}",
            mesh_size,
            k_local.logical_shape()[2],
            k.logical_shape()[2]);
        TT_FATAL(
            q.logical_shape()[2] == weights.logical_shape()[2],
            "ring_indexer_score_dsa cluster_axis=None expects Q and weights to share a per-device sequence "
            "extent; got {} and {}",
            q.logical_shape()[2],
            weights.logical_shape()[2]);
        const auto fabric_config = tt::tt_fabric::GetFabricConfig(*q.device());
        // A full mesh is gathered as one snake across both axes, which only a 2D fabric can route.
        TT_FATAL(
            tt::tt_fabric::is_2d_fabric_config(fabric_config),
            "ring_indexer_score_dsa cluster_axis=None requires a 2D fabric config (FABRIC_2D or "
            "FABRIC_2D_TORUS_X/Y/XY), got {}",
            fabric_config);
        TT_FATAL(
            mesh_shape.dims() == 2 && mesh_size <= ttnn::operations::bringup::ds41::indexer_score::kMaxRingSize,
            "ring_indexer_score_dsa supports a 2D mesh of at most {} full-mesh ranks, got {}",
            ttnn::operations::bringup::ds41::indexer_score::kMaxRingSize,
            mesh_shape);
        fused_ring.full_mesh = true;
        // The route is proved on a program-cache miss (resolve_full_mesh_route in the program factory), not here,
        // where it would walk the fabric control plane on every call. It decides closure (Ring or Linear); the
        // caller's topology only asked for a full-mesh gather, so it is not kept and Ring and Linear share a program.
        fused_ring.topology = ttnn::ccl::Topology::Ring;
        fused_ring.mesh_rows = mesh_shape[0];
        fused_ring.mesh_cols = mesh_shape[1];
    } else {
        TT_FATAL(
            *cluster_axis < mesh_shape.dims(),
            "ring_indexer_score_dsa cluster_axis must be an in-range mesh axis or None; got {} for mesh {}",
            *cluster_axis,
            mesh_shape);
        seq_shard_axes.push_back(*cluster_axis);
        if (seq_subshard_axis.has_value()) {
            seq_shard_axes.push_back(*seq_subshard_axis);
        }
    }
    return launch_indexer_score(
        q,
        k,
        weights,
        chunk_start_idx,
        key_compression_ratio,
        /*apply_relu=*/true,
        /*num_groups=*/1,
        /*block_size=*/0,
        /*synthesize_gate=*/false,
        /*gate_scale=*/1.0f,
        program_config,
        compute_kernel_config,
        cache_batch_idx,
        kv_len,
        std::move(seq_shard_axes),  // [SP] or [SP, TP] for a 2D query sequence sub-shard
        /*allow_subshard=*/true,
        block_cyclic_sp_axis,
        block_cyclic_chunk_local,
        block_cyclic_cache_tp_sharded,
        k_local,
        fused_ring,
        chunk_start_idx_tensor,
        valid_end_tensor,
        cache_batch_idx_tensor,
        index_cache_num_layers,
        index_cache_layer_idx,
        natural_query_blocks,
        block_keys,
        block_bias,
        block_max_out,
        block_max_pin,
        natural_query_rows,
        natural_query_lane_lo,
        natural_query_lane_hi,
        lane_rows,
        lane_starts,
        lane_kv_lens,
        lane_buffer,
        k_extra,
        k_local_extra,
        lane_own_extent,
        lane_ranges,
        keys_gathered,
        block_max_compute,
        qk_transposed,
        qk_lofi,
        block_max_output,
        block_max_from_length);
}

}  // namespace ttnn::experimental::bringup::ds41
