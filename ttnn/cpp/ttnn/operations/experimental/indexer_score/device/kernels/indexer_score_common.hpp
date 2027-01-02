// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared by reader/compute/writer: common compile-time dims, CB indices, derived tile counts, and
// WorkUnitSpan (this core's cursor over its (group-phase x k-band) rectangle; one cell = QC x up-to-KC).

#pragma once

#include <cstdint>

#include "indexer_schedule.hpp"
#include "indexer_score_cb.hpp"          // shared host/device CB-index argument layout (CbArg)
#include "indexer_score_work_split.hpp"  // shared host/device causal work-split formula

namespace iscore = ttnn::operations::experimental::indexer_score;

// Common dim args 0..8 (same in every kernel). chunk_start is NOT here -- it's a per-device RUNTIME arg,
// so distinct values reuse one program.
constexpr uint32_t num_heads = get_compile_time_arg_val(0);         // indexer heads
constexpr uint32_t q_len_tiles = get_compile_time_arg_val(1);       // q chunk rows, in tiles
constexpr uint32_t k_len_tiles = get_compile_time_arg_val(2);       // total k positions, in tiles
constexpr uint32_t head_dim_tiles = get_compile_time_arg_val(3);    // head dim, in tiles
constexpr uint32_t q_tiles_per_unit = get_compile_time_arg_val(4);  // q-tile-rows per work unit (q_chunk knob)
constexpr uint32_t k_tiles_per_unit = get_compile_time_arg_val(5);  // k tiles per work unit (k_chunk knob)
constexpr uint32_t num_out_groups = get_compile_time_arg_val(6);    // output groups; score [B, num_out_groups, Sq, T]
constexpr uint32_t block_tiles = get_compile_time_arg_val(7);       // block-max-pool width in k-tiles; 0 = no pooling
constexpr uint32_t key_compression_ratio = get_compile_time_arg_val(8);  // query tokens represented by one K row
constexpr uint32_t num_dim_args = 9;

// Heads summed per output plane. num_out_groups==1 sums all heads into one plane; >1 partitions into
// num_out_groups groups of reduce_heads each, summed within a group (per-group planes).
constexpr uint32_t reduce_heads = num_heads / num_out_groups;

// Block-max-pool: each block_tiles consecutive k-tiles max-reduce to ONE block score, so a unit emits
// blocks_per_unit tiles (col-0 = per-query block max) instead of the full KC strip.
constexpr bool block_pool = block_tiles != 0;
constexpr uint32_t blocks_per_unit = block_pool ? (k_tiles_per_unit / block_tiles) : k_tiles_per_unit;

// CB indices, forwarded from the factory in CbArg order after the dim args.
constexpr uint32_t cb_q = get_compile_time_arg_val(num_dim_args + iscore::cb_q_arg);
constexpr uint32_t cb_k = get_compile_time_arg_val(num_dim_args + iscore::cb_k_arg);
constexpr uint32_t cb_w = get_compile_time_arg_val(num_dim_args + iscore::cb_w_arg);
constexpr uint32_t cb_mask = get_compile_time_arg_val(num_dim_args + iscore::cb_mask_arg);
constexpr uint32_t cb_qk = get_compile_time_arg_val(num_dim_args + iscore::cb_qk_arg);
constexpr uint32_t cb_acc_strip = get_compile_time_arg_val(num_dim_args + iscore::cb_acc_strip_arg);
constexpr uint32_t cb_out_strip = get_compile_time_arg_val(num_dim_args + iscore::cb_out_strip_arg);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(num_dim_args + iscore::cb_scaler_arg);
constexpr uint32_t cb_pool_scratch = get_compile_time_arg_val(num_dim_args + iscore::cb_pool_scratch_arg);
constexpr uint32_t cb_block_max = get_compile_time_arg_val(num_dim_args + iscore::cb_block_max_arg);
constexpr uint32_t cb_max_slice = get_compile_time_arg_val(num_dim_args + iscore::cb_max_slice_arg);
constexpr uint32_t cb_q_gated = get_compile_time_arg_val(num_dim_args + iscore::cb_q_gated_arg);

// Dim args + CB indices are common to all kernels; per-kernel compile-time args start here.
constexpr uint32_t num_common_ct_args = num_dim_args + iscore::num_cb_args;

// One partial causal tile per compressed-key residue, followed by one all--inf tile.
constexpr uint32_t num_mask_tiles = key_compression_ratio + 1;

// 1 = sum_h w[h] * relu(q[h].k^T) (DSA), 0 = sum_h w[h] * (q[h].k^T) (MSA).
constexpr bool apply_relu = get_named_compile_time_arg_val("apply_relu") != 0;
// k columns per matmul DEST pass (host: largest divisor of KC <= 8, the half-sync bf16 DEST capacity).
constexpr uint32_t k_cols_per_pass = get_named_compile_time_arg_val("k_cols_per_pass");

// The fused ring factory's block maxima output: each k-tile of the unpooled score rows is also row-max reduced, one
// maximum per 32-key block, for valid lengths from the BlockMaxFrom runtime arg. block_max_row_bytes: the writer's
// scratch row pitch for them (see writer_indexer_score.cpp).
constexpr bool block_max_out = get_named_compile_time_arg_val("block_max_out") != 0;
constexpr uint32_t block_max_row_bytes = get_named_compile_time_arg_val("block_max_row_bytes");

// Fused ring: K starts follow the ring's arrival order (runtime args) instead of the contiguous band split.
constexpr bool fused_ring_enabled = get_named_compile_time_arg_val("fused_ring") != 0;
constexpr uint32_t band_rings = get_named_compile_time_arg_val("band_rings");

// Banded schedule: each core owns a (group-phase x band) rectangle. Its groups stream in group_phases phases
// (group = row_group + phase * group_stride); each phase walks band_count k-bands, one QC x KC unit each.
constexpr uint32_t schedule_blocks = get_named_compile_time_arg_val("schedule_blocks");
constexpr uint32_t schedule_cols = get_named_compile_time_arg_val("schedule_cols");
constexpr uint32_t group_phases = get_named_compile_time_arg_val("schedule_groups");
constexpr uint32_t group_stride = get_named_compile_time_arg_val("schedule_group_rows");

/** This core's schedule, from its identity (runtime arg 0). */
inline indexer_schedule::CoreSchedule core_schedule() {
    return indexer_schedule::for_core<fused_ring_enabled>(
        get_arg_val<uint32_t>(0),
        group_stride,
        {get_named_compile_time_arg_val("schedule_ring_size"),
         get_named_compile_time_arg_val("schedule_units"),
         0,
         0,
         schedule_blocks,
         schedule_cols});
}

// Derived tile counts for the per-unit circular-buffer blocks.
constexpr uint32_t q_group_tiles = num_heads * q_tiles_per_unit * head_dim_tiles;  // [QC][Hi][Dt]
// Gate sign tile (relu only): word q_row * num_heads + head = the head's negative-w rows of that q tile-row
// (bit r = tile row r), after the [QC][Hi] gate tiles.
constexpr uint32_t w_sign_tile = num_heads * q_tiles_per_unit;
constexpr uint32_t w_group_tiles = w_sign_tile + (apply_relu ? 1 : 0);  // [QC][Hi] (+ sign tile)
constexpr uint32_t k_chunk_tiles = k_tiles_per_unit * head_dim_tiles;   // [Dt][KC]

// k chunk tile slot of (k column, head-dim step): k-step-major [Dt][KC], so one matmul step reads
// k_cols_per_pass consecutive columns.
constexpr uint32_t k_chunk_tile(uint32_t k_col, uint32_t dim_tile) { return dim_tile * k_tiles_per_unit + k_col; }

// Thin wrapper binding the shared work-split formula to this kernel's CT dims: unmasked prefix
// k-tiles of absolute q-tile-row q_row_abs in a unit. chunk_start_tiles is the per-device runtime
// chunk-start offset (in tiles); straddle_* carry the mid-slab boundary-chip diagonal jump (0 otherwise).
// All three are compute-kernel runtime args.
inline uint32_t row_valid_prefix(
    uint32_t q_row_abs,
    uint32_t k_tile_start,
    uint32_t k_tiles_in_unit,
    uint32_t chunk_start_tiles,
    uint32_t straddle_q_tile,
    uint32_t straddle_jump_tiles) {
    return iscore::valid_prefix_tiles(
        q_row_abs,
        k_tile_start,
        k_tiles_in_unit,
        chunk_start_tiles,
        straddle_q_tile,
        straddle_jump_tiles,
        key_compression_ratio);
}

/** (group, band) cell cursor. group = absolute q-row-group index; band = absolute k-band index; the
 *  per-cell accessors feed every per-unit body (matmul / mask / untilize) identically.
 *
 *  The grid stays keyed on the COMPILE-TIME k_len_tiles (fixed). valid_k_len_tiles (runtime, <= k_len_tiles)
 *  only narrows the valid-column count per cell: bands entirely past it score nothing (k_tiles() == 0). */
struct WorkUnitSpan {
    uint32_t group = 0;
    uint32_t band = 0;
    uint32_t valid_k_len_tiles = k_len_tiles;  // populated key prefix this dispatch; default = full buffer

    void set(uint32_t g, uint32_t b) {
        group = g;
        band = b;
    }
    /** Set the runtime valid KV length (in tiles). Pass kv_len/32, or k_len_tiles for the full buffer. */
    void set_valid_k_len_tiles(uint32_t tiles) { valid_k_len_tiles = tiles; }

    uint32_t q_tile_start() const { return group * q_tiles_per_unit; }  // first q-tile-row of this cell
    uint32_t k_tile_start() const { return band * k_tiles_per_unit; }   // first k-tile of this cell
    uint32_t k_tiles() const {  // valid k-tiles in this cell: < full on the edge, 0 entirely past kv_len
        const uint32_t start = k_tile_start();
        const uint32_t left = valid_k_len_tiles > start ? valid_k_len_tiles - start : 0;
        return left < k_tiles_per_unit ? left : k_tiles_per_unit;
    }
};

/** One fused Ring Indexer work unit in shard-major physical order. Consecutive physical tiles stay within
 *  one SP shard, so the local shard can run without a Fabric dependency and every remote unit has exactly
 *  one readiness source. The block-cyclic inverse maps packed compute columns back to logical K positions.
 *
 *  KeyStripes may be finer than the physical SP sharding after a TP-inner gather. PhysicalSp remains the
 *  ring size while KeyStripes == PhysicalSp * TP and KeyStripeChunk == ChunkLocal / TP. Keep both geometries:
 *  using KeyStripes as the physical shard count shrinks tiles_per_shard, while using PhysicalSp for the
 *  logical inverse loses the TP stripe ordering. */
template <bool BlockCyclic, uint32_t KeyStripeChunk, uint32_t KeyStripes, uint32_t PhysicalSp>
struct ShardMajorWorkUnitSpan {
    uint32_t group = 0;
    uint32_t physical_tile_start = 0;
    static constexpr uint32_t tiles_per_shard = k_len_tiles / PhysicalSp;
    static constexpr uint32_t key_stripe_capacity = k_len_tiles / KeyStripes;
    uint32_t valid_k_len_tiles = k_len_tiles;

    // A block-cyclic gather rounds up to whole slabs. With TP-striped keys
    // the physical shard contains several stripes, so it is gathered in full.
    uint32_t gathered_shard_tiles() const {
        if constexpr (BlockCyclic && KeyStripes == PhysicalSp) {
            constexpr uint32_t slab = PhysicalSp * KeyStripeChunk;
            return (valid_k_len_tiles + slab - 1) / slab * KeyStripeChunk;
        }
        return tiles_per_shard;
    }

    indexer_ring_schedule::Iterator for_lane(uint32_t lane) const {
        // Only schedule the populated bands on the multiple rings. All lanes
        // include the last partial slab, then k_tiles() clips it per shard.
        // Keep the full shard stride for physical addresses.
        const uint32_t live_tiles = band_rings > 1 ? gathered_shard_tiles() : tiles_per_shard;
        const uint32_t units = (live_tiles + k_tiles_per_unit - 1) / k_tiles_per_unit;
        return {{PhysicalSp, units, tiles_per_shard, k_tiles_per_unit, schedule_blocks, schedule_cols}, lane};
    }

    template <uint32_t OrderBase>
    bool next(uint32_t g, indexer_ring_schedule::Iterator& schedule) {
        group = g;
        return schedule.next<band_rings>(
            [](uint32_t shard) { return get_common_arg_val<uint32_t>(OrderBase + shard); }, physical_tile_start);
    }
    void set_valid_k_len_tiles(uint32_t tiles) { valid_k_len_tiles = tiles; }

    uint32_t q_tile_start() const { return group * q_tiles_per_unit; }
    uint32_t shard() const { return physical_tile_start / tiles_per_shard; }
    uint32_t shard_offset() const { return physical_tile_start - shard() * tiles_per_shard; }

    uint32_t logical_tile(uint32_t col) const {
        if constexpr (!BlockCyclic) {
            return physical_tile_start + col;
        } else if constexpr (KeyStripes == PhysicalSp) {
            const uint32_t local = shard_offset() + col;
            const uint32_t slab = local / KeyStripeChunk;
            const uint32_t slab_offset = local - slab * KeyStripeChunk;
            return (slab * PhysicalSp + shard()) * KeyStripeChunk + slab_offset;
        } else {
            constexpr uint32_t key_stripe_split = KeyStripes / PhysicalSp;
            const uint32_t local = shard_offset() + col;
            const uint32_t tp_stripe = local / key_stripe_capacity;
            const uint32_t within_stripe = local - tp_stripe * key_stripe_capacity;
            const uint32_t slab = within_stripe / KeyStripeChunk;
            const uint32_t within_chunk = within_stripe - slab * KeyStripeChunk;
            const uint32_t chunk_local = KeyStripeChunk * key_stripe_split;
            return (slab * PhysicalSp + shard()) * chunk_local + tp_stripe * KeyStripeChunk + within_chunk;
        }
    }

    uint32_t capacity_tiles() const {
        const uint32_t shard_left = tiles_per_shard - shard_offset();
        return shard_left < k_tiles_per_unit ? shard_left : k_tiles_per_unit;
    }

    bool valid(uint32_t col) const { return col < capacity_tiles() && logical_tile(col) < valid_k_len_tiles; }

    // Monotone units before the causal boundary or the end of the prefix
    // are common. Check the last column first and only scan the boundary.
    uint32_t prefix_before(uint32_t width, uint32_t end) const {
        if (width && logical_tile(width - 1) < end) {
            return width;
        }
        uint32_t n = 0;
        while (n < width && logical_tile(n) < end) {
            ++n;
        }
        return n;
    }

    // Preserve the packed-prefix fast path when logical positions are monotonic (contiguous or SP-only).
    // TP-striped positions can reset at a stripe-capacity boundary; there, if any column is valid, read and
    // compute the whole in-capacity physical unit. Compute masks and writer suppresses each invalid column.
    // Entirely invalid units still return zero so all three kernels skip them together.
    uint32_t k_tiles() const {
        const uint32_t capacity = capacity_tiles();
        if constexpr (!BlockCyclic) {
            const uint32_t left = valid_k_len_tiles > physical_tile_start ? valid_k_len_tiles - physical_tile_start : 0;
            return left < capacity ? left : capacity;
        }
        if constexpr (KeyStripes == PhysicalSp) {
            return prefix_before(capacity, valid_k_len_tiles);
        }
        // Within one TP stripe logical positions increase monotonically. Only the first column of each
        // stripe segment can make an otherwise-empty unit active, so avoid scanning every KC column in
        // capacity-sized schedules whose runtime prefix is short (the common Galaxy prefill case).
        uint32_t col = 0;
        while (col < capacity) {
            if (valid(col)) {
                return capacity;
            }
            const uint32_t local = shard_offset() + col;
            const uint32_t within_stripe = local % key_stripe_capacity;
            col += key_stripe_capacity - within_stripe;
        }
        return 0;
    }
};
