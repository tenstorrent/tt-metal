// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of one expert group core. Per job: x . W0/W1 for this core's column groups and the activation ->
// cb_activated, then the whole intermediate (exchanged by rows_writer.cpp) . W2 for this core's output groups ->
// cb_rows. Each output tile sums the same K rows in the same order as compute.cpp. Weight-stationary jobs walk the
// weights in chunks and keep each (group, row tile)'s partials in cb_partials between chunks.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/dataflow/circular_buffer.h"
#include "../moe_activation.h"
#include "expert_rows_common.h"
#if MOE_W2_GGUF
#include "ttnn/operations/matmul/device/kernels/gguf/gguf_decode_pipeline.hpp"
#include "gguf_lookup_split.h"
#endif
#if MOE_W0_W1_GGUF
#include "api/debug/assert.h"
#endif

namespace {

using expert_rows::GroupRun;
using ttnn::experimental::prim::detail::MoEActivationFunction;

constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t cb_w_id = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t intermediate_tiles = get_named_compile_time_arg_val("intermediate_tiles");
constexpr uint32_t ring_cores = get_named_compile_time_arg_val("ring_cores");
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") == 1;
constexpr uint32_t cb_x_id = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_activated_id = get_named_compile_time_arg_val("cb_activated");        // this core's columns
constexpr uint32_t cb_intermediate_id = get_named_compile_time_arg_val("cb_intermediate");  // the job's every column
constexpr uint32_t cb_rows_id = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_ctl_id = get_named_compile_time_arg_val("cb_ctl");
constexpr uint32_t cb_ones_id = get_named_compile_time_arg_val("cb_ones");
constexpr uint32_t cb_partials_id = get_named_compile_time_arg_val("cb_partials");
constexpr uint32_t activated_tiles = get_named_compile_time_arg_val("activated_tiles");  // per row tile
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t chunk_tiles = get_named_compile_time_arg_val("chunk_tiles");
constexpr uint32_t chunk_blocks = get_named_compile_time_arg_val("chunk_blocks");
constexpr uint32_t w2_chunk_rows = get_named_compile_time_arg_val("w2_chunk_rows");
constexpr auto activation_function = MoEActivationFunction(get_named_compile_time_arg_val("activation_function"));

constexpr uint32_t group_tiles = expert_rows::group_tiles;
static_assert(block_tiles % group_tiles == 0, "a block holds whole K rows of a column group");

constexpr uint32_t gate_up_chunks = expert_rows::div_up(hidden_tiles, chunk_tiles);
constexpr uint32_t down_chunks = expert_rows::div_up(intermediate_tiles, w2_chunk_rows);
constexpr uint32_t unit_tiles = chunk_blocks * block_tiles;  // weight pages of one chunk unit (rows_reader.cpp)
// One-row-tile jobs take x chunks as large as their slot; weight-stationary, their passes are padded to whole units.
constexpr uint32_t single_chunk_tiles = expert_rows::single_chunk_tiles(chunk_tiles, row_tiles, hidden_tiles);
constexpr uint32_t single_chunks = expert_rows::div_up(hidden_tiles, single_chunk_tiles);
constexpr bool weight_stationary = row_tiles > 1;
constexpr uint32_t unit_blocks = weight_stationary ? chunk_blocks : 1;
constexpr uint32_t bias_rows = has_bias ? 1 : 0;
// cb_partials holds one full-width slot per (group, row tile), half groups included, so no reserve wraps the CB.
constexpr uint32_t partial_slot_tiles = group_tiles;

// intermediate columns of each ring position, and the first of them
constexpr auto shard_columns = moe_ring::make_shard_lut<intermediate_tiles, ring_cores>();
constexpr moe_ring::ShardLUT<ring_cores> make_first_column_lut() {
    moe_ring::ShardLUT<ring_cores> first{};
    uint32_t column = 0;
    for (uint32_t shard = 0; shard < ring_cores; ++shard) {
        first.data[shard] = column;
        column += moe_ring::shard_tiles(intermediate_tiles, shard, ring_cores);
    }
    return first;
}
constexpr auto shard_first_column = make_first_column_lut();

// This core's W0/W1 column groups and W2 output groups (runtime args); the last of each may be half wide.
struct CoreGroups {
    uint32_t column_groups;
    uint32_t output_groups;
    uint32_t ring_position;  // of this core's bank: the W2 row rotation
    bool half_column;        // the last column group is a half block-column
    bool half_output;        // the last output group is two tiles wide
    uint32_t output_tiles;   // real W2 output tiles
    FORCE_INLINE GroupRun columns() const { return {column_groups, half_column}; }
    FORCE_INLINE GroupRun outputs() const { return {output_groups, half_output}; }
};

// Weight tiles of one pass arrive in blocks of block_tiles; a run (one group) ends with a short block.
struct WeightStream {
    uint32_t left = 0, cur = 0;
    bool held = false;
    FORCE_INLINE uint32_t take(uint32_t tiles) {
        if (left == 0) {
            CircularBuffer cb_w(cb_w_id);
            if (held) {
                cb_w.pop_front(block_tiles);
            }
            cb_w.wait_front(block_tiles);
            held = true;
            left = block_tiles;
            cur = 0;
        }
        const uint32_t first_tile = cur;
        cur += tiles;
        left -= tiles;
        return first_tile;
    }
    FORCE_INLINE void end_run() {
        if (held) {
            CircularBuffer(cb_w_id).pop_front(block_tiles);
        }
        held = false;
        left = 0;
    }
};

// The packer's output format: the partials, or the bf16 outputs (cb_activated and cb_rows share a format).
struct PackTarget {
    bool partials = false;
    FORCE_INLINE void select(bool to_partials) {
        if (to_partials != partials) {
            if (to_partials) {
                pack_reconfig_data_format(cb_activated_id, cb_partials_id);
            } else {
                pack_reconfig_data_format(cb_partials_id, cb_activated_id);
            }
            partials = to_partials;
        }
    }
};

// The W2 rows of an output group in moe_compute's order (prepare_w2_tensor_for_moe_compute): this ring position's
// intermediate columns first, then the previous ring positions'. next() is the intermediate column of the next W2 row.
struct IntermediateColumnWalk {
    uint32_t position, column, left;
    explicit IntermediateColumnWalk(uint32_t ring_position) :
        position(ring_position), column(shard_first_column[ring_position]), left(shard_columns[ring_position]) {}
    FORCE_INLINE uint32_t next() {
        while (left == 0) {
            position = position == 0 ? ring_cores - 1 : position - 1;
            left = shard_columns[position];
            column = shard_first_column[position];
        }
        --left;
        return column++;
    }
};

// ones tile: matmul(ones, bias row) adds the bias to every row
FORCE_INLINE void fill_ones_tile() {
    CircularBuffer cb_ones(cb_ones_id);
    pack_reconfig_data_format(cb_ones_id);
    copy_init(cb_ones_id);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(0, 1.f);
#if MOE_W2_GGUF
    // the fill's SFPU work is done before the pack thread's decodes can use the shared SFPU
    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_ones.reserve_back(1);
    pack_tile(0, cb_ones_id);
    tile_regs_release();
    cb_ones.push_back(1);
    cb_ones.wait_front(1);
}

// DEST 0..width-1 <- this (group, row tile)'s partials from the previous chunk; then re-inits the matmul for `width`.
FORCE_INLINE void reload_partials(uint32_t cb_in0_id, uint32_t width) {
    CircularBuffer cb_partials(cb_partials_id);
    reconfig_data_format_srca(cb_w_id, cb_partials_id);
    copy_init(cb_partials_id);
    cb_partials.wait_front(partial_slot_tiles);
    for (uint32_t group_tile = 0; group_tile < width; ++group_tile) {
        copy_tile(cb_partials_id, group_tile, group_tile);
    }
    cb_partials.pop_front(partial_slot_tiles);
    reconfig_data_format_srca(cb_partials_id, cb_w_id);
    matmul_block_init(cb_in0_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
}

// DEST 0..tiles-1 -> one slot of group_tiles tiles of `cb_id`: a (group, row tile)'s partials (cb_partials), or an
// output group's 4 bf16 tiles of one row tile (cb_rows).
FORCE_INLINE void pack_slot(uint32_t cb_id, uint32_t tiles) {
    CircularBuffer cb(cb_id);
    tile_regs_wait();
    cb.reserve_back(group_tiles);
    for (uint32_t slot_tile = 0; slot_tile < tiles; ++slot_tile) {
        pack_tile<true>(slot_tile, cb_id, slot_tile);
    }
    cb.push_back(group_tiles);
}

// Activation of a group `width` tiles wide on the packer's SFPU; DEST 0 (and 2 for a full group) -> cb_activated from
// first_tile. The SEMWAIT also stalls CFG so that TT_SETC16 waits for math, as in compute.cpp.
FORCE_INLINE void pack_activation(uint32_t width, uint32_t first_tile) {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    if (width == group_tiles) {
        ::moe_activation::PackActivation<activation_function, /*kPairs=*/2>::compute();
    } else {
        ::moe_activation::PackActivation<activation_function, /*kPairs=*/1>::compute();
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile<true>(0, cb_activated_id, first_tile);
    if (width == group_tiles) {
        pack_tile<true>(2, cb_activated_id, first_tile + 1);
    }
}

// Pops the weight blocks that pad a one-row-tile pass to whole units (weight-stationary, rows_reader.cpp).
FORCE_INLINE void pop_unit_padding(uint32_t pass_blocks) {
    const uint32_t pad = expert_rows::unit_padding(pass_blocks, unit_blocks);
    if (pad) {
        CircularBuffer cb_w(cb_w_id);
        cb_w.wait_front(pad * block_tiles);
        cb_w.pop_front(pad * block_tiles);
    }
}

FORCE_INLINE void init_gate_up_projection() {
    // GELU initializes in PackActivation, per group
    if constexpr (activation_function != MoEActivationFunction::GELU) {
        ::moe_activation::pack_init_activation<activation_function>();
    }
    matmul_block_init(cb_x_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/group_tiles, /*rt_dim=*/1, /*kt_dim=*/1);
}

// Gate/up projection and activation of a job of one row tile: x in chunks of single_chunk_tiles, each column group's
// weights in whole runs from the stream.
FORCE_INLINE void gate_up_one_row_tile(const CoreGroups& groups, WeightStream& weights, PackTarget& pack_target) {
    CircularBuffer cb_x(cb_x_id);
    CircularBuffer cb_activated(cb_activated_id);
    init_gate_up_projection();
    for (uint32_t chunk = 0; chunk < single_chunks; ++chunk) {
        const bool last = chunk + 1 == single_chunks;
        const uint32_t k_tiles = last ? hidden_tiles - chunk * single_chunk_tiles : single_chunk_tiles;
        pack_target.select(!last);
        cb_x.wait_front(chunk_tiles * row_tiles);
        if (last) {
            cb_activated.reserve_back(row_tiles * activated_tiles);
        }
        for (uint32_t column_group = 0; column_group < groups.column_groups; ++column_group) {
            const uint32_t width = groups.columns().width(column_group);
            tile_regs_acquire();
            if (chunk > 0) {
                reload_partials(cb_x_id, width);
            } else if (width != group_tiles) {
                matmul_block_init(cb_x_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
            }
            for (uint32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
                matmul_block(cb_x_id, cb_w_id, k_tile, weights.take(width), 0, false, width, 1, 1);
            }
            if constexpr (has_bias) {
                if (last) {
                    matmul_block(cb_ones_id, cb_w_id, 0, weights.take(width), 0, false, width, 1, 1);
                }
            }
            weights.end_run();
            tile_regs_commit();
            if (last) {
                pack_activation(width, expert_rows::group_columns * column_group);
            } else {
                pack_slot(cb_partials_id, width);
            }
            tile_regs_release();
        }
        cb_x.pop_front(chunk_tiles * row_tiles);
    }
    cb_activated.push_back(row_tiles * activated_tiles);
    if constexpr (weight_stationary) {
        pop_unit_padding(expert_rows::gate_up_pass_blocks(
            groups.columns(), hidden_tiles, single_chunk_tiles, bias_rows, block_tiles));
    }
}

// Gate/up projection and activation of a job of job_row_tiles row tiles: x chunk slot = [hidden tile of the chunk][row
// tile], activated tiles -> cb_activated [row tile][activated_tiles]; each weight unit is held for all row tiles.
FORCE_INLINE void gate_up_row_tiles(uint32_t job_row_tiles, const CoreGroups& groups, PackTarget& pack_target) {
    CircularBuffer cb_x(cb_x_id);
    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_activated(cb_activated_id);
    init_gate_up_projection();
    for (uint32_t chunk = 0; chunk < gate_up_chunks; ++chunk) {
        const bool last = chunk + 1 == gate_up_chunks;
        const uint32_t k_tiles = last ? hidden_tiles - chunk * chunk_tiles : chunk_tiles;
        pack_target.select(!last);
        cb_x.wait_front(chunk_tiles * row_tiles);
        if (last) {
            cb_activated.reserve_back(row_tiles * activated_tiles);
        }
        for (uint32_t column_group = 0; column_group < groups.column_groups; ++column_group) {
            const uint32_t width = groups.columns().width(column_group);
            if (chunk == 0 && width != group_tiles) {
                matmul_block_init(cb_x_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
            }
            cb_w.wait_front(unit_tiles);
            for (uint32_t row_tile = 0; row_tile < job_row_tiles; ++row_tile) {
                tile_regs_acquire();
                if (chunk > 0) {
                    reload_partials(cb_x_id, width);
                }
                for (uint32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
                    matmul_block(
                        cb_x_id, cb_w_id, k_tile * job_row_tiles + row_tile, width * k_tile, 0, false, width, 1, 1);
                }
                if constexpr (has_bias) {
                    if (last) {
                        matmul_block(cb_ones_id, cb_w_id, 0, width * k_tiles, 0, false, width, 1, 1);
                    }
                }
                tile_regs_commit();
                if (last) {
                    pack_activation(width, row_tile * activated_tiles + expert_rows::group_columns * column_group);
                } else {
                    pack_slot(cb_partials_id, width);
                }
                tile_regs_release();
            }
            cb_w.pop_front(unit_tiles);
        }
        cb_x.pop_front(chunk_tiles * row_tiles);
    }
    cb_activated.push_back(row_tiles * activated_tiles);
}

// Down projection of a job of one row tile: each output group's W2 rows in one run from the stream.
FORCE_INLINE void down_one_row_tile(const CoreGroups& groups, WeightStream& weights, PackTarget& pack_target) {
    CircularBuffer cb_intermediate(cb_intermediate_id);
    pack_target.select(false);
    cb_intermediate.wait_front(row_tiles * intermediate_tiles);
    matmul_block_init(
        cb_intermediate_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/group_tiles, /*rt_dim=*/1, /*kt_dim=*/1);
    for (uint32_t output_group = 0; output_group < groups.output_groups; ++output_group) {
        const uint32_t width = groups.outputs().width(output_group);
        if (width != group_tiles) {
            matmul_block_init(
                cb_intermediate_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
        }
        tile_regs_acquire();
        IntermediateColumnWalk walk(groups.ring_position);
        for (uint32_t i = 0; i < intermediate_tiles; ++i) {
            const uint32_t column = walk.next();
            matmul_block(cb_intermediate_id, cb_w_id, column, weights.take(width), 0, false, width, 1, 1);
        }
        if constexpr (has_bias) {
            matmul_block(cb_ones_id, cb_w_id, 0, weights.take(width), 0, false, width, 1, 1);
        }
        weights.end_run();
        tile_regs_commit();
        pack_slot(cb_rows_id, group_tiles);
        tile_regs_release();
    }
    cb_intermediate.pop_front(row_tiles * intermediate_tiles);
    if constexpr (weight_stationary) {
        pop_unit_padding(expert_rows::down_pass_blocks(groups.outputs(), intermediate_tiles, bias_rows, block_tiles));
    }
}

// Down projection of a job of job_row_tiles row tiles: intermediate slot = [row tile][intermediate column], rows ->
// cb_rows per (output group, row tile); each W2 chunk is held for all row tiles.
FORCE_INLINE void down_row_tiles(uint32_t job_row_tiles, const CoreGroups& groups, PackTarget& pack_target) {
    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_intermediate(cb_intermediate_id);
    cb_intermediate.wait_front(row_tiles * intermediate_tiles);
    matmul_block_init(
        cb_intermediate_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/group_tiles, /*rt_dim=*/1, /*kt_dim=*/1);
    for (uint32_t output_group = 0; output_group < groups.output_groups; ++output_group) {
        const uint32_t width = groups.outputs().width(output_group);
        if (width != group_tiles) {
            matmul_block_init(
                cb_intermediate_id, cb_w_id, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
        }
        IntermediateColumnWalk chunk_start(groups.ring_position);
        for (uint32_t chunk = 0; chunk < down_chunks; ++chunk) {
            const bool last = chunk + 1 == down_chunks;
            const uint32_t k_rows = last ? intermediate_tiles - chunk * w2_chunk_rows : w2_chunk_rows;
            pack_target.select(!last);
            cb_w.wait_front(unit_tiles);
            IntermediateColumnWalk walk = chunk_start;
            for (uint32_t row_tile = 0; row_tile < job_row_tiles; ++row_tile) {
                tile_regs_acquire();
                if (chunk > 0) {
                    reload_partials(cb_intermediate_id, width);
                }
                walk = chunk_start;
                for (uint32_t k_row = 0; k_row < k_rows; ++k_row) {
                    const uint32_t in0_tile = row_tile * intermediate_tiles + walk.next();
                    matmul_block(cb_intermediate_id, cb_w_id, in0_tile, width * k_row, 0, false, width, 1, 1);
                }
                if constexpr (has_bias) {
                    if (last) {
                        matmul_block(cb_ones_id, cb_w_id, 0, width * k_rows, 0, false, width, 1, 1);
                    }
                }
                tile_regs_commit();
                if (last) {
                    pack_slot(cb_rows_id, group_tiles);
                } else {
                    pack_slot(cb_partials_id, width);
                }
                tile_regs_release();
            }
            chunk_start = walk;
            cb_w.pop_front(unit_tiles);
        }
    }
    cb_intermediate.pop_front(row_tiles * intermediate_tiles);
}

#if MOE_W2_GGUF
// GGUF: a group's fp32 sums (DEST 0..width-1 of the decoder's sections) round trip through cb_gguf_sums so that its
// bias and activation run on whole DEST sections of their own. cb_gguf_sums is one full-width slot, half groups
// included, so that the tiles a group reads back never cross the CB's end (tile indices do not wrap).
namespace gguf_sums {
constexpr uint32_t cb_sums_id = get_named_compile_time_arg_val("cb_gguf_sums");
static_assert(get_named_compile_time_arg_val("gguf_sums_tiles") == group_tiles, "cb_gguf_sums is one group slot");

// DEST 0..width-1 <- the group's sums from cb_gguf_sums, plus with a bias matmul(ones, bias) of the group's bias tiles
// in cb_bias_id (rows_reader.cpp: one group slot each, row 0 the bias). Leaves srcA on cb_bias_id with a bias, else on
// cb_gguf_sums.
FORCE_INLINE void sums_to_dest(uint32_t cb_bias_id, uint32_t width) {
    CircularBuffer cb_sums(cb_sums_id);
    cb_sums.wait_front(group_tiles);
    UNPACK(({
        const LocalCBInterface& sums = get_local_cb_interface(cb_sums_id);
        ASSERT(sums.fifo_rd_ptr + width * sums.fifo_page_size <= sums.fifo_limit);
    }));
    for (uint32_t group_tile = 0; group_tile < width; ++group_tile) {
        copy_tile(cb_sums_id, group_tile, group_tile);
    }
    cb_sums.pop_front(group_tiles);
    if constexpr (has_bias) {
        CircularBuffer cb_bias(cb_bias_id);
        reconfig_full_operand_srca(cb_sums_id, cb_bias_id);
        cb_bias.wait_front(group_tiles);
        if (width != 0) {  // a group past a core's last real output tile still takes its slots
            matmul_block_init(
                cb_ones_id, cb_bias_id, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
            matmul_block(cb_ones_id, cb_bias_id, 0, 0, 0, false, width, 1, 1);
        }
        cb_bias.pop_front(group_tiles);
    }
}

constexpr uint32_t srca_after(uint32_t cb_bias_id) { return has_bias ? cb_bias_id : cb_sums_id; }
}  // namespace gguf_sums

#if MOE_W2_GGUF
// Codebook formats: the compute threads' share of each page's lookups beside the reader's (gguf_lookup_split.h), synced
// through cb_sync. A pass adds its pages to its lookups before it starts (CodebookLookups::extend): the gate/up and
// down pages arrive in two interleaved streams, so no thread may look ahead past its pass.
template <uint32_t fmt, uint32_t cb_pages_id, uint32_t cb_sync_id>
using MoeLookups = gguf_pipeline::CodebookLookups<
    fmt,
    gguf_pipeline::LookupSplit{
        .parts = expert_rows::gguf_lookup_split<fmt>().parts,
        .reader = expert_rows::gguf_lookup_split<fmt>().reader,
        .math = expert_rows::gguf_lookup_split<fmt>().math,
        .unpack = expert_rows::gguf_lookup_split<fmt>().unpack},
    cb_pages_id,
    cb_sync_id>;
#endif

// Down projection of a job of one row tile with W2 as GGUF records (MOE_W2_GGUF_FMT): each output tile in turn over
// every intermediate column in order, its weight tiles decoded by the pack thread beside the math thread's matmul from
// the decoder's pages in cb_gguf_pages (rows_reader.cpp), as the GGUF matmul does (gguf_decode_pipeline.hpp). DEST,
// full sync, FP32: tile 0 the output tile's sum, the decode's two sets above it. With a bias, each output group's sums
// go through cb_gguf_sums for the bias (gguf_sums).
namespace gguf_w2 {
constexpr uint32_t fmt = MOE_W2_GGUF_FMT;
constexpr auto L = ckernel::gguf::page_layout<static_cast<ckernel::gguf::Format>(fmt)>();
constexpr uint32_t cb_pages_id = get_named_compile_time_arg_val("cb_gguf_pages");
constexpr uint32_t cb_bias_id = get_named_compile_time_arg_val("cb_gguf_bias");
static_assert(intermediate_tiles % L.group_tiles == 0, "the intermediate size is whole K groups");
static_assert(!weight_stationary, "W2 as GGUF records takes jobs of one row tile");
using Lookups = MoeLookups<fmt, cb_pages_id, get_named_compile_time_arg_val("cb_gguf_sync")>;

FORCE_INLINE void down_one_row_tile(
    const CoreGroups& groups, uint32_t output_tiles, PackTarget& pack_target, Lookups& lookups) {
    CircularBuffer cb_intermediate(cb_intermediate_id);
    CircularBuffer cb_rows(cb_rows_id);
    pack_target.select(false);
    lookups.extend(output_tiles * intermediate_tiles / L.page_tiles);
    cb_intermediate.wait_front(row_tiles * intermediate_tiles);
    // The SFPU (registers, constants, load macros) is one for all threads. An empty DEST section, released once the
    // pack thread's SFPU is done with the activation of the job before (kernel_main's step order), before the decoder's
    // SFPU setup.
    tile_regs_acquire();
    tile_regs_commit();
    tile_regs_wait();
    PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
    tile_regs_release();
    reconfig_full_operand_srca(cb_w_id, cb_pages_id);
    gguf_pipeline::decode_matmul_init<fmt>(cb_intermediate_id, cb_pages_id);
    constexpr uint32_t cb_sums_id = gguf_sums::cb_sums_id;
    constexpr uint32_t cb_out_id = has_bias ? cb_sums_id : cb_rows_id;
    if constexpr (has_bias) {
        pack_reconfig_data_format(cb_rows_id, cb_sums_id);
    }
    uint32_t tile = 0;
    for (uint32_t output_group = 0; output_group < groups.output_groups; ++output_group) {
        // the slot's tiles past the core's real output tiles are not written out (rows_writer.cpp)
        const uint32_t group_width = groups.outputs().width(output_group);
        const uint32_t width = output_tiles - tile < group_width ? output_tiles - tile : group_width;
        CircularBuffer(cb_out_id).reserve_back(group_tiles);
        for (uint32_t j = 0; j < width; ++j) {
            tile_regs_acquire();
            uint32_t in0_ready = 0;  // the intermediate is in cb_intermediate already
            gguf_pipeline::decode_matmul<fmt, 32, intermediate_tiles, intermediate_tiles, 0>(
                cb_pages_id, cb_intermediate_id, 0, intermediate_tiles, lookups, in0_ready);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_out_id, j);
            tile_regs_release();
        }
        tile += width;
        CircularBuffer(cb_out_id).push_back(group_tiles);
        if constexpr (has_bias) {
            ckernel::dest_srca_mm_uninit();
            pack_reconfig_data_format(cb_sums_id, cb_rows_id);
            reconfig_full_operand_srca(cb_pages_id, cb_sums_id);
            copy_init(cb_sums_id);
            tile_regs_acquire();
            gguf_sums::sums_to_dest(cb_bias_id, width);
            tile_regs_commit();
            tile_regs_wait();
            cb_rows.reserve_back(group_tiles);
            for (uint32_t j = 0; j < width; ++j) {
                pack_tile<true>(j, cb_rows_id, j);
            }
            cb_rows.push_back(group_tiles);
            tile_regs_release();
            pack_reconfig_data_format(cb_rows_id, cb_sums_id);
            reconfig_full_operand_srca(cb_bias_id, cb_pages_id);
            gguf_pipeline::decode_matmul_init<fmt>(cb_intermediate_id, cb_pages_id);
        }
    }
    if constexpr (has_bias) {
        pack_reconfig_data_format(cb_sums_id, cb_rows_id);
    }
    cb_intermediate.pop_front(row_tiles * intermediate_tiles);
    ckernel::dest_srca_mm_uninit();
    reconfig_full_operand_srca(cb_pages_id, cb_w_id);
}
}  // namespace gguf_w2
#endif

#if MOE_W0_W1_GGUF
// Gate/up projection of a job of one row tile with W0/W1 as GGUF records (MOE_W0_W1_GGUF_FMT): per column group, each
// of its tiles (W0 then W1 of its first column, then of its second; rows_reader.cpp) over every hidden tile of the
// job's x, decoded and multiplied as the down's are (gguf_decode_pipeline.hpp) into DEST tile 0 and packed in FP32 to
// the group's slot of cb_gguf_sums; then the group's sums back into DEST, with a bias its bias (gguf_sums), and the
// activation on the pack thread -> cb_activated. The pack thread runs the decodes and the activation in its program
// order, each set up again after the other; the math thread issues no SFPU work.
namespace gguf_gu {
constexpr uint32_t fmt = MOE_W0_W1_GGUF_FMT;
constexpr auto L = ckernel::gguf::page_layout<static_cast<ckernel::gguf::Format>(fmt)>();
constexpr uint32_t cb_pages_id = get_named_compile_time_arg_val("cb_gguf_gu_pages");
constexpr uint32_t cb_sums_id = gguf_sums::cb_sums_id;
constexpr uint32_t cb_bias_id = get_named_compile_time_arg_val("cb_gguf_gu_bias");
static_assert(hidden_tiles % L.group_tiles == 0, "the hidden size is whole K groups");
static_assert(single_chunks == 1, "W0/W1 as GGUF records takes x in one chunk");
using Lookups = MoeLookups<fmt, cb_pages_id, get_named_compile_time_arg_val("cb_gguf_gu_sync")>;

FORCE_INLINE void gate_up_one_row_tile(const CoreGroups& groups, PackTarget& pack_target, Lookups& lookups) {
    CircularBuffer cb_x(cb_x_id);
    CircularBuffer cb_activated(cb_activated_id);
    CircularBuffer cb_sums(cb_sums_id);
    pack_target.select(false);
    lookups.extend(groups.columns().tiles() * hidden_tiles / L.page_tiles);
    cb_x.wait_front(chunk_tiles * row_tiles);
    cb_activated.reserve_back(row_tiles * activated_tiles);
    reconfig_full_operand_srca(cb_w_id, cb_pages_id);
    for (uint32_t column_group = 0; column_group < groups.column_groups; ++column_group) {
        const uint32_t width = groups.columns().width(column_group);
        gguf_pipeline::decode_matmul_init<fmt>(cb_x_id, cb_pages_id);
        pack_reconfig_data_format(cb_activated_id, cb_sums_id);
        cb_sums.reserve_back(group_tiles);
        for (uint32_t group_tile = 0; group_tile < width; ++group_tile) {
            tile_regs_acquire();
            uint32_t in0_ready = 0;  // x is in cb_x already
            gguf_pipeline::decode_matmul<fmt, 32, hidden_tiles, hidden_tiles, 0>(
                cb_pages_id, cb_x_id, 0, hidden_tiles, lookups, in0_ready);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_sums_id, group_tile);
            tile_regs_release();
        }
        cb_sums.push_back(group_tiles);
        ckernel::dest_srca_mm_uninit();
        pack_reconfig_data_format(cb_sums_id, cb_activated_id);
        reconfig_full_operand_srca(cb_pages_id, cb_sums_id);
        copy_init(cb_sums_id);
        // GELU initializes in PackActivation
        if constexpr (activation_function != MoEActivationFunction::GELU) {
            ::moe_activation::pack_init_activation<activation_function>();
        }
        tile_regs_acquire();
        gguf_sums::sums_to_dest(cb_bias_id, width);
        tile_regs_commit();
        pack_activation(width, expert_rows::group_columns * column_group);
        tile_regs_release();
        reconfig_full_operand_srca(gguf_sums::srca_after(cb_bias_id), cb_pages_id);
    }
    reconfig_full_operand_srca(cb_pages_id, cb_w_id);
    cb_x.pop_front(chunk_tiles * row_tiles);
    cb_activated.push_back(row_tiles * activated_tiles);
}
}  // namespace gguf_gu

gguf_gu::Lookups gguf_gu_lookups;
#endif

// row tiles of this group's job `job` (cb_ctl, rows_reader.cpp); always 1 with row_tiles = 1
FORCE_INLINE uint32_t row_tiles_of_job(uint32_t job) {
    return weight_stationary ? CircularBuffer(cb_ctl_id).read_tile_value(0, 1 + job) : 1;
}

FORCE_INLINE void gate_up_projection(
    uint32_t job, const CoreGroups& groups, WeightStream& weights, PackTarget& pack_target) {
#if MOE_W0_W1_GGUF
    gguf_gu::gate_up_one_row_tile(groups, pack_target, gguf_gu_lookups);
    return;
#endif
    const uint32_t job_row_tiles = row_tiles_of_job(job);
    if (job_row_tiles == 1) {
        gate_up_one_row_tile(groups, weights, pack_target);
    } else {
        gate_up_row_tiles(job_row_tiles, groups, pack_target);
    }
}

#if MOE_W2_GGUF
gguf_w2::Lookups gguf_lookups;
#endif

FORCE_INLINE void down_projection(
    uint32_t job, const CoreGroups& groups, WeightStream& weights, PackTarget& pack_target) {
#if MOE_W2_GGUF
    gguf_w2::down_one_row_tile(groups, groups.output_tiles, pack_target, gguf_lookups);
    return;
#endif
    const uint32_t job_row_tiles = row_tiles_of_job(job);
    if (job_row_tiles == 1) {
        down_one_row_tile(groups, weights, pack_target);
    } else {
        down_row_tiles(job_row_tiles, groups, pack_target);
    }
}

}  // namespace

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == expert_rows::idle_core) {
        return;
    }
    const CoreGroups groups{
        .column_groups = get_arg_val<uint32_t>(0),
        .output_groups = get_arg_val<uint32_t>(1),
        .ring_position = get_arg_val<uint32_t>(2),
        .half_column = get_arg_val<uint32_t>(3) == 1,
        .half_output = get_arg_val<uint32_t>(4) == 1,
        .output_tiles = get_arg_val<uint32_t>(5)};

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x_id, cb_w_id, cb_activated_id);
    if constexpr (has_bias) {
        fill_ones_tile();
    }
    CircularBuffer cb_ctl(cb_ctl_id);
    cb_ctl.wait_front(1);
    const uint32_t jobs = cb_ctl.read_tile_value(0, 0);  // this group's jobs
    if (jobs == 0) {
        return;
    }
    pack_reconfig_data_format(cb_activated_id);
    reconfig_data_format_srcb(cb_x_id);
    reconfig_data_format_srca(cb_w_id);
    MATH((ckernel::zeroacc()));
#if MOE_W2_GGUF
    ckernel::gguf_decode_overlap_init();
    gguf_lookups.start([]() { return 0u; });
#endif
#if MOE_W0_W1_GGUF
    gguf_gu_lookups.start([]() { return 0u; });
#endif
    WeightStream weights;
    PackTarget pack_target;
    // step s: the gate/up projection of job s, then the down projection of job s - 1, whose intermediate the writers
    // exchanged meanwhile
    for (uint32_t step = 0; step <= jobs; ++step) {
        if (step < jobs) {
            gate_up_projection(step, groups, weights, pack_target);
        }
        if (step > 0) {
            down_projection(step - 1, groups, weights, pack_target);
        }
    }
}
