// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host-side helpers shared by BOTH indexer_score program factories (the classic Program-model factory and the
// ring-fused ProgramDescriptor-model factory): per-device causal geometry, the SP-ring index lookup, and the
// persistent-cache runtime args. Kept in one place so the two factories can never drift (they produce
// byte-identical values by construction). Pure host math -- no kernel/program-model dependency.

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tt_stl/assert.hpp>                            // TT_FATAL
#include <tt-metalium/data_formats/tile_constants.hpp>  // tt::constants::TILE_WIDTH
#include <tt-metalium/vocabulary/core_coord.hpp>        // CoreCoord

#include "ttnn/distributed/types.hpp"                 // ttnn::MeshCoordinate
#include "ttnn/operations/ccl/ccl_common.hpp"         // get_linearized_index_from_physical_coord
#include "indexer_score_device_operation_types.hpp"   // operation_attributes_t, Tensor
#include "kernels/indexer_score_causal_geometry.hpp"  // shared host/device causal closed form

namespace ttnn::operations::bringup::ds41::indexer_score::program {

// This device's SP-ring size: the mesh extent along seq_shard_axes[0], or the whole mesh when the SP axis is
// unset (both-axes block-cyclic). Shared by the fused factory (schedule/AG) and the op's validate so they
// cannot disagree on the ring extent.
inline uint32_t ring_size_for(const operation_attributes_t& args, const Tensor& q) {
    return args.sp_axis().has_value() ? static_cast<uint32_t>(q.device()->get_view().shape()[*args.sp_axis()])
                                      : static_cast<uint32_t>(q.device()->get_view().shape().mesh_size());
}

// relu(q.kT) gate-mul batching that sizes cb_qk (and the compute kernel's DEST batch): batch a tile-row of
// heads (QC>1, capped at TILE_HEIGHT) or the whole plane's heads (QC==1), and — only on the single-chunk
// full-strip path (the whole plane batched, KC>=2, no head streaming) — batch the whole k chunk's columns per
// matmul<->mul switch. `subblock_basis` is the per-plane head count. Identical derivation in both factories
// (classic + fused), so it lives here; each factory keeps its own cb_qk make-call (the classic overrides it to
// 1 tile on its fuse_single path). The divisibility invariant is asserted here (only reachable at QC>1 with a
// >32-head plane; deployed cases never hit the 32-cap).
struct DsaQkBatching {
    uint32_t qk_batch_heads;  // heads batched per matmul<->mul switch (multiple of qk_subblock_h)
    uint32_t qk_col_batch;    // k-chunk columns batched (KC on the single-chunk full-strip path, else 1)
};
inline DsaQkBatching dsa_qk_batching(uint32_t subblock_basis, uint32_t QC, uint32_t KC, bool stream_heads) {
    const uint32_t qk_batch_cap = (QC == 1) ? subblock_basis : tt::constants::TILE_HEIGHT;
    const uint32_t qk_batch_heads = std::min<uint32_t>(subblock_basis, qk_batch_cap);
    TT_FATAL(
        subblock_basis % qk_batch_heads == 0,
        "indexer_score: per-plane head count {} not divisible by qk_batch_heads {} (QC>1 with >32 heads); reduce "
        "head_group_size, q_chunk_size, or raise num_groups",
        subblock_basis,
        qk_batch_heads);
    const bool single_chunk = (qk_batch_heads == subblock_basis) && !stream_heads;
    const uint32_t qk_col_batch = (KC >= 2 && single_chunk) ? KC : 1u;
    return {qk_batch_heads, qk_col_batch};
}

// Shared physical axis tables preserve harvested/non-contiguous coordinates.
// Both readers reconstruct identical row/column multicast geometry from them.
template <typename Args>
inline void append_multicast_axes(Args& args, const std::vector<std::vector<CoreCoord>>& phys) {
    for (const auto& row : phys) {
        for (uint32_t col = 0; col < row.size(); ++col) {
            TT_FATAL(
                row[col].x == phys[0][col].x && row[col].y == row[0].y,
                "indexer_score multicast requires a Cartesian physical worker mapping");
        }
    }
    for (const auto& core : phys[0]) {
        args.push_back(static_cast<uint32_t>(core.x));
    }
    for (const auto& row : phys) {
        args.push_back(static_cast<uint32_t>(row[0].y));
    }
}

// Per-device causal geometry for the block-cyclic slab layout, all in tiles. The global chunk
// [chunk_start_idx, chunk_start_idx + chunk_global) is written round-robin across the sp chips by
// update_padded_kv_cache, so chip c's Sq queries are a CONTIGUOUS logical block whose start follows the
// writer's rotation -- NOT the linear chunk_start_idx + c*Sq. Two effects of a mid-slab chunk_start_idx:
//   (a) block rotation: the starting block index (chunk_start_idx / chunk_local) can land on a chip != 0
//       (boundary_chip), rotating which chip owns which block -- so chip c's logical start is the writer's
//       update_idxt, mirroring rotated_chip_positions[c][0], not chunk_start_idx + c*chunk_local; and
//   (b) straddle: the boundary chip's Sq queries cross a slab boundary, so its causal diagonal JUMPS by
//       (chunk_global - chunk_local) tiles at q-row (chunk_local - offset).
// The linear form only misses (a) when boundary_chip != 0 -- exactly the mid-slab, non-chip-0-start case
// (e.g. the multi-turn rotated prefill). Chunk-aligned (offset == 0, boundary_chip == 0) reduces to linear.
// No block_cyclic -> plain linear. The classic both-axes case (SP axis unset,
// block_cyclic_chunk_local == tp*Sq) keeps the prior linear+straddle form; fused full-mesh is the exception and
// uses rotation-exact SP ownership. Shared by create_at (device_index from the coordinate) and override (stored
// device_index).
using DeviceCausalGeometry = CausalGeometryTiles;

// Unpack and validate host attributes before calling the shared causal-geometry implementation.
static_assert(
    kCausalTileWidth == tt::constants::TILE_WIDTH,
    "indexer_score causal geometry assumes TILE_WIDTH == 32 (the shared kernel-includable header cannot "
    "include tt-metalium constants)");

// A fused full-mesh ring has no named SP axis, but every canonical tensor rank is an SP rank and
// block-cyclic ownership is the same rotation-exact mapping as the named-axis case, so it must NOT go
// through the flat both-axes approximation. The metadata path hands this same predicate to the reader as a
// compile-time argument, so host and device select the same branch by construction.
inline bool rotation_exact_sp_geometry(const operation_attributes_t& args) {
    return args.sp_axis().has_value() || (args.has_fused_ring() && args.fused_ring->full_mesh);
}

// Query ownership on a fused full-mesh ring follows the model's SP x TP layout, not the key cache's
// sp*tp stripes: a chunk's queries are rotated at SP granularity along mesh rows (mesh_cols stripes per SP
// slab) and each mesh column then takes its Sq-row window of that rotated slab. The two agree only when the
// chunk starts on an SP-slab boundary, so causal geometry regroups the canonical tensor rank into
// (row, col) and rotates over mesh_rows slabs of mesh_cols * chunk_local. 1 everywhere else. The metadata
// path folds this into the reader's geometry split, so host and device regroup identically.
inline uint32_t query_geometry_split(const operation_attributes_t& args) {
    if (!args.has_fused_ring() || !args.fused_ring->full_mesh) {
        return 1u;
    }
    // The TP windows run along the inner mesh axis of the tensor-rank order: columns when row-major,
    // rows when column-major (SP on mesh axis 1).
    return args.fused_ring->column_major ? args.fused_ring->mesh_rows : args.fused_ring->mesh_cols;
}

struct QueryGeometryRanks {
    uint32_t device_index;
    uint32_t tp_index;
};

// (SP rank, TP window) that causal geometry sees for a canonical tensor rank (row-major, or column-major with
// full_mesh_outer_axis 1).
inline QueryGeometryRanks query_geometry_ranks(
    const operation_attributes_t& args, uint32_t device_index, uint32_t tp_index) {
    const uint32_t split = query_geometry_split(args);
    if (split == 1) {
        return {device_index, tp_index};
    }
    return {device_index / split, device_index % split};
}

// PB.3A (lane_rows > 0): a device's natural chunk offset (natural_query_blocks: the chunk token its first query is).
inline uint32_t natural_query_offset(
    const operation_attributes_t& args, uint32_t device_index, uint32_t tp_index, uint32_t Sq) {
    TT_FATAL(args.block_cyclic.has_value() && args.natural_query_blocks, "indexer_score lanes: natural query blocks");
    const uint32_t split = query_geometry_split(args);
    const uint32_t chunk_local = args.block_cyclic->chunk_local * args.key_compression_ratio * split;
    const auto ranks = query_geometry_ranks(args, device_index, tp_index);
    const uint32_t qrows = args.natural_query_rows ? args.natural_query_rows : chunk_local;
    return ranks.device_index * qrows + ranks.tp_index * Sq;
}

// PB.3A: the attributes of one lane's devices (a natural_query_lane call of that lane).
inline operation_attributes_t lane_attributes(const operation_attributes_t& args, uint32_t lane) {
    TT_FATAL(lane < args.lane_starts.size(), "indexer_score lanes: lane {} of {}", lane, args.lane_starts.size());
    operation_attributes_t a = args;
    a.chunk_start_idx = args.lane_starts[lane];
    a.kv_len = args.lane_kv_lens[lane];
    a.natural_query_lane_lo = lane * args.lane_rows;
    a.natural_query_lane_hi = (lane + 1) * args.lane_rows;
    return a;
}

inline uint32_t lane_of_device(
    const operation_attributes_t& args, uint32_t device_index, uint32_t tp_index, uint32_t Sq) {
    return natural_query_offset(args, device_index, tp_index, Sq) / args.lane_rows;
}

inline DeviceCausalGeometry device_causal_geometry(
    const operation_attributes_t& args, uint32_t device_index, uint32_t tp_index, uint32_t Sq) {
    const bool has_bc = args.block_cyclic.has_value();
    const bool rotation_exact = rotation_exact_sp_geometry(args);
    const uint32_t split = has_bc ? query_geometry_split(args) : 1u;
    TT_FATAL(
        !has_bc || args.block_cyclic->sp % split == 0,
        "indexer_score: full-mesh block-cyclic sp={} must be a multiple of the inner mesh dim ({})={}",
        has_bc ? args.block_cyclic->sp : 0u,
        (args.has_fused_ring() && args.fused_ring->column_major) ? "mesh_rows" : "mesh_cols",
        split);
    const uint32_t sp = has_bc ? args.block_cyclic->sp / split : 1u;
    // Stored block-cyclic geometry is in compressed K rows; causal ownership remains in query-token units.
    const uint32_t chunk_local = has_bc ? args.block_cyclic->chunk_local * args.key_compression_ratio * split : 0u;
    const auto ranks =
        has_bc ? query_geometry_ranks(args, device_index, tp_index) : QueryGeometryRanks{device_index, tp_index};
    device_index = ranks.device_index;
    tp_index = ranks.tp_index;
    if (has_bc && args.natural_query_blocks) {
        // Bring-up fork: natural query blocks (see operation_attributes_t::natural_query_blocks). The keys stay
        // block-cyclic; the queries of device (d, c) are the contiguous positions chunk_start + d*chunk_local +
        // c*Sq + [0, Sq): a linear diagonal with no straddle, at any tile-aligned start.
        // natural_query_rows (P.31): the queries' own per-SP-rank rows when their chunk is not the key cache's
        const uint32_t qrows = args.natural_query_rows ? args.natural_query_rows : chunk_local;
        const uint32_t off = device_index * qrows + tp_index * Sq;
        // PB.3A (packed prefill): a lane's devices take their positions relative to the lane's first token
        const bool in_lane =
            args.natural_query_lane_hi > 0 && off >= args.natural_query_lane_lo && off < args.natural_query_lane_hi;
        const uint32_t first = args.chunk_start_idx + (in_lane ? off - args.natural_query_lane_lo : off);
        return DeviceCausalGeometry{first / kCausalTileWidth, 0u, 0u};
    }
    TT_FATAL(
        !(has_bc && rotation_exact) || device_index < sp,
        "indexer_score: device_index {} out of range for block-cyclic sp={} (check seq_shard_axes[0] vs "
        "block_cyclic_sp_axis)",
        device_index,
        sp);
    return causal_geometry_tiles(
        args.chunk_start_idx, has_bc, rotation_exact, sp, chunk_local, device_index, tp_index, Sq);
}

// This device's linearized SP-ring index; 0 on a single device (no coordinate lookup needed).
inline uint32_t device_index_for(
    const operation_attributes_t& args, const ttnn::MeshCoordinate& coord, const Tensor& q) {
    if (q.device_storage().get_coords().size() <= 1) {
        return 0;
    }
    return ttnn::ccl::get_linearized_index_from_physical_coord(q, coord, args.sp_axis());
}

// The fused full-mesh ring communicates in snake order while K ownership and causal geometry stay in
// canonical row-major order (column-major when full_mesh_outer_axis is 1). Axis mode keeps the historical identity
// mapping.
inline uint32_t transport_rank_for(
    const operation_attributes_t& args, const ttnn::MeshCoordinate& coord, const Tensor& q) {
    if (!args.has_fused_ring() || !args.fused_ring->full_mesh) {
        return device_index_for(args, coord, q);
    }
    TT_FATAL(coord.dims() == 2, "indexer_score fused full-mesh transport mapping requires a 2D coordinate");
    return ttnn::ccl::snake_ring::index_from_coordinate(
        coord[0], coord[1], args.fused_ring->mesh_rows, args.fused_ring->mesh_cols, args.fused_ring->snake_orientation);
}

inline uint32_t transport_to_tensor_rank(const operation_attributes_t& args, uint32_t transport_rank) {
    if (!args.has_fused_ring() || !args.fused_ring->full_mesh) {
        return transport_rank;
    }
    const auto& fused = *args.fused_ring;
    return fused.column_major ? ttnn::ccl::snake_ring::column_major_index(
                                    transport_rank, fused.mesh_rows, fused.mesh_cols, fused.snake_orientation)
                              : ttnn::ccl::snake_ring::row_major_index(
                                    transport_rank, fused.mesh_rows, fused.mesh_cols, fused.snake_orientation);
}

// The two non-hashed runtime args derived from k's shape + the optionals. Single source for both create()
// (bakes at miss) and override_runtime_arguments() (re-patches on a hit).
struct PersistentCacheArgs {
    uint32_t k_batch_page_offset;  // cache_batch_idx * Tt * Dt; 0 when not indexed
    uint32_t kv_len_tiles;         // valid key prefix in tiles; full Tt when kv_len unset
};
inline PersistentCacheArgs persistent_cache_args(const operation_attributes_t& attrs, const Tensor& k) {
    const auto& shape = k.logical_shape();
    const uint32_t Tt = shape[2] / tt::constants::TILE_WIDTH;
    const uint32_t Dt = shape[3] / tt::constants::TILE_WIDTH;
    return {
        .k_batch_page_offset = attrs.cache_batch_idx.value_or(0) * Tt * Dt,
        .kv_len_tiles = attrs.kv_len.value_or(shape[2]) / tt::constants::TILE_WIDTH};
}

}  // namespace ttnn::operations::bringup::ds41::indexer_score::program
