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

#include <tt_stl/assert.hpp>           // TT_FATAL
#include <tt-metalium/data_formats/tile_constants.hpp>  // tt::constants::TILE_WIDTH
#include <tt-metalium/vocabulary/core_coord.hpp>        // CoreCoord

#include "ttnn/distributed/types.hpp"                 // ttnn::MeshCoordinate
#include "ttnn/operations/ccl/ccl_common.hpp"         // get_linearized_index_from_physical_coord
#include "indexer_score_device_operation_types.hpp"   // operation_attributes_t, Tensor
#include "kernels/indexer_score_causal_geometry.hpp"  // shared host/device causal closed form
#include "kernels/indexer_score_work_split.hpp"       // largest_divisor_leq

namespace ttnn::operations::experimental::indexer_score::program {

// This device's SP-ring size: the mesh extent along seq_shard_axes[0], or the whole mesh when the SP axis is
// unset (both-axes block-cyclic). Shared by the fused factory (schedule/AG) and the op's validate so they
// cannot disagree on the ring extent.
inline uint32_t ring_size_for(const operation_attributes_t& args, const Tensor& q) {
    return args.sp_axis().has_value() ? static_cast<uint32_t>(q.device()->get_view().shape()[*args.sp_axis()])
                                      : static_cast<uint32_t>(q.device()->get_view().shape().mesh_size());
}

// k columns per matmul DEST pass: the largest divisor of KC that fits the 8-tile half-sync bf16 DEST.
inline uint32_t k_cols_per_pass_for(uint32_t KC) {
    constexpr uint32_t dest_tiles = 8;
    return largest_divisor_leq(KC, dest_tiles);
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

}  // namespace ttnn::operations::experimental::indexer_score::program
