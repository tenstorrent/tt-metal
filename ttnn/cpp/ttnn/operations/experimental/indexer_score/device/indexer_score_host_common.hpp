// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host-side helpers shared by BOTH indexer_score program factories (the classic Program-model factory and the
// ring-fused ProgramDescriptor-model factory): per-device causal geometry, the SP-ring index lookup, and the
// persistent-cache runtime args. Kept in one place so the two factories can never drift (they produce
// byte-identical values by construction). Pure host math -- no kernel/program-model dependency.

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>           // TT_FATAL
#include <tt-metalium/data_formats/tile_constants.hpp>  // tt::constants::TILE_WIDTH
#include <tt-metalium/memory/tensor/tensor_types.hpp>   // cb_dataformat_for
#include <tt-metalium/vocabulary/core_coord.hpp>        // CoreCoord

#include "ttnn/distributed/types.hpp"                 // ttnn::MeshCoordinate
#include "ttnn/operations/ccl/ccl_common.hpp"         // get_linearized_index_from_physical_coord
#include "indexer_score_device_operation_types.hpp"   // operation_attributes_t, Tensor
#include "kernels/indexer_score_causal_geometry.hpp"  // shared host/device causal closed form
#include "kernels/indexer_score_work_split.hpp"       // largest_divisor_leq
#include "kernels/indexer_score_cb.hpp"               // CbArg
#include <tt-metalium/data_formats/data_format.hpp>   // tt::tile_size

namespace ttnn::operations::experimental::indexer_score::program {

// This device's SP-ring size: the mesh extent along seq_shard_axes[0], or the whole mesh when the SP axis is
// unset (both-axes block-cyclic). Shared by the fused factory (schedule/AG) and the op's validate so they
// cannot disagree on the ring extent.
inline uint32_t ring_size_for(const operation_attributes_t& args, const Tensor& q) {
    return args.sp_axis().has_value() ? static_cast<uint32_t>(q.device()->get_view().shape()[*args.sp_axis()])
                                      : static_cast<uint32_t>(q.device()->get_view().shape().mesh_size());
}

// L1 left for circular buffers on a core of q's device.
inline uint64_t l1_bytes_for_cbs(const Tensor& q) {
    const auto* device = q.device();
    return device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
}

// k_chunk_size in tiles, capped at the key extent a unit can span (T, or one SP shard on the fused ring).
inline uint32_t k_chunk_tiles(const IndexerScoreProgramConfig& cfg, uint32_t extent_tiles) {
    return static_cast<uint32_t>(std::min<std::size_t>(cfg.k_chunk_size / tt::constants::TILE_WIDTH, extent_tiles));
}

// k columns per matmul DEST pass: the largest divisor of KC that fits the 8-tile half-sync bf16 DEST.
inline uint32_t k_cols_per_pass_for(uint32_t KC) {
    constexpr uint32_t dest_tiles = 8;
    return largest_divisor_leq(KC, dest_tiles);
}

inline tt::DataFormat matmul_input_format(const Tensor& t) { return tt::tt_metal::cb_dataformat_for(t.dtype()); }

// Work-unit shape that sizes the circular buffers shared by both factories.
struct IndexerCbShape {
    uint32_t Hi;
    uint32_t QC;
    uint32_t KC;
    uint32_t Dt;
    tt::DataFormat q_fmt;
    tt::DataFormat k_fmt;
    bool apply_relu;
    uint32_t block_tiles;  // block-max-pool width in tiles; 0 = no pooling
    uint32_t key_compression_ratio;
};

// Allocate the CbArg circular buffers in slot order through make_cb(slot, tiles, format, tile_bytes). All heads
// stay resident: the gate is folded into a bf16 copy of q (cb_q_gated) once per group.
template <typename MakeCb>
void make_indexer_cbs(MakeCb&& make_cb, const IndexerCbShape& s) {
    const auto bf16 = tt::DataFormat::Float16_b;
    const uint32_t bf16_tile = tt::tile_size(bf16);
    make_cb(cb_q_arg, s.Hi * s.QC * s.Dt, s.q_fmt, tt::tile_size(s.q_fmt));
    make_cb(cb_k_arg, 2 * s.KC * s.Dt, s.k_fmt, tt::tile_size(s.k_fmt));
    // relu: one extra tile carries the reader's per-(q row, head) gate sign masks.
    make_cb(cb_w_arg, s.Hi * s.QC + (s.apply_relu ? 1 : 0), bf16, bf16_tile);
    make_cb(cb_mask_arg, s.key_compression_ratio + 1, bf16, bf16_tile);
    if (s.apply_relu) {
        // The positive-w-row and negative-w-row sums of one q row.
        make_cb(cb_qk_arg, 2 * s.KC, bf16, bf16_tile);
    }
    // cb_out_strip holds the pooled/untilized output: double-buffered rows, or with pooling a whole unit's
    // blocks so the pool and writer decouple.
    const uint32_t blocks_per_unit = s.block_tiles ? s.KC / s.block_tiles : 0;
    make_cb(cb_out_strip_arg, s.block_tiles ? std::max(2u, s.QC) * blocks_per_unit : 2 * s.KC, bf16, bf16_tile);
    if (s.block_tiles) {
        // One 1.0 reduce-MAX scaler tile and the writer's one-tile row-assembly buffer.
        make_cb(cb_scaler_arg, 1, bf16, bf16_tile);
        make_cb(cb_pool_scratch_arg, 1, bf16, bf16_tile);
    }
    // cb_acc_strip accumulates a whole unit's QC*KC strip, then untilizes under ONE pack_untilize bracket.
    // max(2*KC, .) keeps the QC<=2 double buffer and a whole multiple of QC*KC so a push never wraps mid-unit.
    make_cb(cb_acc_strip_arg, std::max(2u * s.KC, s.QC * s.KC), bf16, bf16_tile);
    make_cb(cb_q_gated_arg, s.Hi * s.QC * s.Dt, bf16, bf16_tile);
}

// Compile-time args every kernel starts with: the dims, then the CB indices in CbArg order.
inline std::vector<uint32_t> common_compile_args(
    const std::array<uint32_t, num_cb_args>& cb_id,
    uint32_t Hi,
    uint32_t Sqt,
    uint32_t Tt,
    uint32_t Dt,
    uint32_t QC,
    uint32_t KC,
    uint32_t G,
    uint32_t block_tiles,
    uint32_t key_compression_ratio) {
    std::vector<uint32_t> ct = {Hi, Sqt, Tt, Dt, QC, KC, G, block_tiles, key_compression_ratio};
    ct.insert(ct.end(), cb_id.begin(), cb_id.end());
    return ct;
}

// Block-cyclic K layout for the reader's logical_to_physical_page<>: {block_cyclic, run width in tiles, stripes,
// shard stride gap, slab stride gap}; identity {0, 1, 1, 0, 0} for a contiguous cache. Keyed on the KEY stripes
// (finer than the query SP stripes under KV dedup), not the causal geometry's query pair.
inline std::array<uint32_t, 5> block_cyclic_compile_args(const operation_attributes_t& args, uint32_t Tt) {
    if (!args.has_block_cyclic()) {
        return {0, 1, 1, 0, 0};
    }
    const uint32_t sp = args.key_stripes();
    const uint32_t run = args.key_stripe_chunk() / tt::constants::TILE_WIDTH;
    return {1, run, sp, (Tt / sp) - run, run * (sp - 1)};
}

// Named compile-time args shared by the reader, writer and compute kernels. Defaults are the classic
// (non-fused, no metadata) values; the fused factory fills in the ring, rank-mapping and metadata fields.
struct IndexerKernelArgs {
    // Banded schedule (indexer_schedule.hpp).
    uint32_t schedule_blocks = 1;
    uint32_t schedule_group_rows = 1;
    uint32_t schedule_groups = 1;
    uint32_t schedule_ring_size = 1;
    uint32_t schedule_units = 1;
    uint32_t schedule_cols = 1;
    bool apply_relu = true;
    uint32_t k_cols_per_pass = 1;
    uint32_t out_page_bytes = 0;  // row-major output page = one output row
    // Multicast: on/off per direction (q_mcast covers q and w), then the semaphore ids.
    uint32_t k_mcast = 0, q_mcast = 0;
    uint32_t k_send_sem = 0, k_recv_sem = 0, k_valid_sem = 0;
    uint32_t q_send_sem = 0, q_recv_sem = 0, q_valid_sem = 0;
    bool synthesize_gate = false;  // MSA: fill cb_w with gate_scale_bits instead of reading weights
    uint32_t gate_scale_bits = 0;  // bf16 pair
    std::array<uint32_t, 5> block_cyclic{0, 1, 1, 0, 0};  // block_cyclic_compile_args
    bool fused_ring = false;
    uint32_t physical_sp = 1;  // physical SP shard count (fused ring)
    uint32_t full_mesh_rank_mapping = 0, snake_orientation = 0, rank_mapping_mesh_rows = 0, rank_mapping_mesh_cols = 0;
    bool partial_readiness = false;
    // Trace-safe metadata: an indexer_metadata_kind (ChunkStart on the fused ring, ValidEndOnly on the classic path),
    // rt arg bases, mailbox CBs and the geometry the reader derives with.
    uint32_t metadata_mode = 0;
    uint32_t meta_rt_base = 0, cb_meta_derived = 0, cb_meta_writer = 0, meta_sq = 0, meta_rotation_exact = 0;
    uint32_t meta_key_stripe_split = 1;
    uint32_t slot_rt_base = 0, slot_local_pages = 0, cb_meta_slot = 0, slot_cache_extent = 0;
    uint32_t vend_rt_base = 0;
    // Page-table K (classic factory only): paged on/off, log2(tiles per block), page-table row entries (W), logical
    // tiles per user (S/32), and the page-table window scratch CB.
    uint32_t paged = 0;
    uint32_t paged_tpb_log2 = 0;
    uint32_t paged_pt_row_entries = 0;
    uint32_t paged_user_tiles = 0;
    uint32_t cb_pt = 0;
    // Length-aware lanes (classic factory only): lane count N (0 = off), key tiles per lane, the two bound mailbox CBs
    // (reader -> compute, reader -> writer); and row-write: consumed rows per key tile (0 = off) and key tiles per
    // lane for the row map (0 = a single lane, rows 0..c-1).
    uint32_t len_lanes = 0;
    uint32_t len_lane_tiles = 0;
    uint32_t cb_len_compute = 0;
    uint32_t cb_len_writer = 0;
    uint32_t row_write = 0;
    uint32_t row_lane_tiles = 0;
    // Block maxima output (fused ring only) and the writer's scratch row pitch for it.
    bool block_max_out = false;
    uint32_t block_max_row_bytes = 0;

    std::vector<std::pair<std::string, uint32_t>> named() const {
        return {
            {"schedule_blocks", schedule_blocks},
            {"schedule_group_rows", schedule_group_rows},
            {"schedule_groups", schedule_groups},
            {"schedule_ring_size", schedule_ring_size},
            {"schedule_units", schedule_units},
            {"schedule_cols", schedule_cols},
            {"apply_relu", apply_relu ? 1u : 0u},
            {"k_cols_per_pass", k_cols_per_pass},
            {"out_page_bytes", out_page_bytes},
            {"k_mcast", k_mcast},
            {"q_mcast", q_mcast},
            {"k_send_sem", k_send_sem},
            {"k_recv_sem", k_recv_sem},
            {"k_valid_sem", k_valid_sem},
            {"q_send_sem", q_send_sem},
            {"q_recv_sem", q_recv_sem},
            {"q_valid_sem", q_valid_sem},
            {"synthesize_gate", synthesize_gate ? 1u : 0u},
            {"gate_scale_bits", gate_scale_bits},
            {"block_cyclic", block_cyclic[0]},
            {"block_cyclic_run", block_cyclic[1]},
            {"key_stripes", block_cyclic[2]},
            {"shard_stride_gap", block_cyclic[3]},
            {"slab_stride_gap", block_cyclic[4]},
            {"fused_ring", fused_ring ? 1u : 0u},
            {"physical_sp", physical_sp},
            {"full_mesh_rank_mapping", full_mesh_rank_mapping},
            {"snake_orientation", snake_orientation},
            {"rank_mapping_mesh_rows", rank_mapping_mesh_rows},
            {"rank_mapping_mesh_cols", rank_mapping_mesh_cols},
            {"partial_readiness", partial_readiness ? 1u : 0u},
            {"metadata_mode", metadata_mode},
            {"meta_rt_base", meta_rt_base},
            {"cb_meta_derived", cb_meta_derived},
            {"cb_meta_writer", cb_meta_writer},
            {"meta_sq", meta_sq},
            {"meta_rotation_exact", meta_rotation_exact},
            {"meta_key_stripe_split", meta_key_stripe_split},
            {"slot_rt_base", slot_rt_base},
            {"slot_local_pages", slot_local_pages},
            {"cb_meta_slot", cb_meta_slot},
            {"slot_cache_extent", slot_cache_extent},
            {"vend_rt_base", vend_rt_base},
            {"paged", paged},
            {"paged_tpb_log2", paged_tpb_log2},
            {"paged_pt_row_entries", paged_pt_row_entries},
            {"paged_user_tiles", paged_user_tiles},
            {"cb_pt", cb_pt},
            {"len_lanes", len_lanes},
            {"len_lane_tiles", len_lane_tiles},
            {"cb_len_compute", cb_len_compute},
            {"cb_len_writer", cb_len_writer},
            {"row_write", row_write},
            {"row_lane_tiles", row_lane_tiles},
            {"block_max_out", block_max_out ? 1u : 0u},
            {"block_max_row_bytes", block_max_row_bytes},
        };
    }
};

// This device's rank along the TP axis (the 2D SP x TP query sub-shard); 0 when not sub-sharded or single-device.
inline uint32_t tp_index_for(const operation_attributes_t& args, const ttnn::MeshCoordinate& coord, const Tensor& q) {
    return (args.tp_axis().has_value() && q.device_storage().get_coords().size() > 1)
               ? ttnn::ccl::get_linearized_index_from_physical_coord(q, coord, args.tp_axis())
               : 0u;
}

// Pages per cache slot of a [B, 1, T, D] K cache.
inline uint32_t cache_slot_pages(const Tensor& k) {
    const auto& shape = k.logical_shape();
    return (shape[2] / tt::constants::TILE_HEIGHT) * (shape[3] / tt::constants::TILE_WIDTH);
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
// Unpack and validate host attributes before calling the shared causal-geometry implementation.
inline CausalGeometryTiles device_causal_geometry(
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
// canonical row-major order (column-major when full_mesh_outer_axis is 1). Axis mode uses the identity mapping.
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

// The two non-hashed runtime args derived from k's logical shape + the optionals. Single source for both create()
// (bakes at miss) and override_runtime_arguments() (re-patches on a hit).
struct PersistentCacheArgs {
    // cache_batch_idx * Tt * Dt; 0 when not indexed. Page-table mode: the LOGICAL tile offset
    // cache_batch_idx * Tt (Tt = S/32; none in the wide form), which the reader maps through the table.
    uint32_t k_batch_page_offset;
    uint32_t kv_len_tiles;  // valid key prefix in tiles; full Tt when kv_len unset
};
inline PersistentCacheArgs persistent_cache_args(const operation_attributes_t& attrs, const tensor_args_t& tensors) {
    const auto shape = logical_k_shape(attrs, tensors);
    const uint32_t Tt = shape[2] / tt::constants::TILE_WIDTH;
    const uint32_t Dt = shape[3] / tt::constants::TILE_WIDTH;
    return {
        .k_batch_page_offset = attrs.cache_batch_idx.value_or(0) * Tt * (attrs.has_paged_k() ? 1u : Dt),
        .kv_len_tiles = attrs.kv_len.value_or(shape[2]) / tt::constants::TILE_WIDTH};
}

}  // namespace ttnn::operations::experimental::indexer_score::program
