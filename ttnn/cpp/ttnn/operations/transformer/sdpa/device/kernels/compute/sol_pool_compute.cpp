// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn block pooling compute kernel.
//
// Per unit: out[dim_tile] = sum_r pool_tile[r] @ data[r, dim_tile] accumulated in FP32 DST (HiFi4).
// When KV_DIFF_DTYPE == 1, Q units unpack from cb_q_data (bfloat16) and pack to cb_out_q (bfloat16), while K/V units
// unpack from cb_data (K.dtype) and pack to cb_out_kv (K.dtype).
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_ROW_TILES, 2 HEAD_DIM_TILES, 3 SHARD_BLOCK_TILES, 4 SHARD_ROWS,
//   5 GRID_X, 6 GRID_Y, 7 NUM_UNITS, 8 KV_DIFF_DTYPE, 9 HAS_LOGICAL_N_TENSOR.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t cb_data = 0;
constexpr uint32_t cb_q_data = 1;
constexpr uint32_t cb_pool_tiles = 2;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_out_kv = 16;
constexpr uint32_t cb_out_q = 17;

constexpr uint32_t TILE_ROWS_PER_GROUP = 64;
constexpr uint32_t ROWS_PER_BATCH = 4;

struct PoolUnit {
    uint32_t tensor;  // 0 = Q, 1 = K, 2 = V
    uint32_t head;
    uint32_t group;
};

template <uint32_t NUM_HEADS, uint32_t SHARD_ROW_TILES, uint32_t SHARD_BLOCK_TILES>
struct PoolLayout {
    static constexpr uint32_t FULL_GROUPS = (SHARD_ROW_TILES / TILE_ROWS_PER_GROUP < SHARD_BLOCK_TILES)
                                                ? SHARD_ROW_TILES / TILE_ROWS_PER_GROUP
                                                : SHARD_BLOCK_TILES;
    static constexpr uint32_t PARTIAL_GROUPS = SHARD_BLOCK_TILES - FULL_GROUPS;
    static constexpr uint32_t NUM_FULL_UNITS = 3 * NUM_HEADS * FULL_GROUPS;
    static constexpr uint32_t NUM_PARTIAL_UNITS = 3 * NUM_HEADS * PARTIAL_GROUPS;
    static constexpr uint32_t NUM_UNITS = NUM_FULL_UNITS + NUM_PARTIAL_UNITS;
    static constexpr uint32_t FULL_GROUPS_OR_1 = FULL_GROUPS ? FULL_GROUPS : 1;
    static constexpr uint32_t PARTIAL_GROUPS_OR_1 = PARTIAL_GROUPS ? PARTIAL_GROUPS : 1;

    static PoolUnit decode(uint32_t unit) {
        if (unit < NUM_FULL_UNITS) {
            return {
                unit / (NUM_HEADS * FULL_GROUPS_OR_1),
                (unit % (NUM_HEADS * FULL_GROUPS_OR_1)) / FULL_GROUPS_OR_1,
                unit % FULL_GROUPS_OR_1};
        }
        const uint32_t partial = unit - NUM_FULL_UNITS;
        return {
            partial / (NUM_HEADS * PARTIAL_GROUPS_OR_1),
            (partial % (NUM_HEADS * PARTIAL_GROUPS_OR_1)) / PARTIAL_GROUPS_OR_1,
            FULL_GROUPS + partial % PARTIAL_GROUPS_OR_1};
    }

    static void range(uint32_t core_index, uint32_t num_cores, uint32_t& start, uint32_t& count) {
        const bool one_full_per_core =
            NUM_FULL_UNITS > 0 && NUM_FULL_UNITS + (NUM_PARTIAL_UNITS > 0 ? 1u : 0u) <= num_cores;
        if (one_full_per_core) {
            if (core_index < NUM_FULL_UNITS) {
                start = core_index;
                count = 1;
                return;
            }
            const uint32_t partial_cores = num_cores - NUM_FULL_UNITS;
            const uint32_t partial_core_index = core_index - NUM_FULL_UNITS;
            start = NUM_FULL_UNITS + partial_core_index * NUM_PARTIAL_UNITS / partial_cores;
            count = NUM_FULL_UNITS + (partial_core_index + 1) * NUM_PARTIAL_UNITS / partial_cores - start;
            return;
        }
        start = core_index * NUM_UNITS / num_cores;
        count = (core_index + 1) * NUM_UNITS / num_cores - start;
    }
};

inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

}  // namespace

void kernel_main() {
    constexpr uint32_t NUM_HEADS = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD_ROW_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t HEAD_DIM_TILES = get_compile_time_arg_val(2);
    constexpr uint32_t SHARD_BLOCK_TILES = get_compile_time_arg_val(3);
    constexpr uint32_t GRID_X = get_compile_time_arg_val(5);
    constexpr uint32_t GRID_Y = get_compile_time_arg_val(6);
    constexpr uint32_t NUM_UNITS = get_compile_time_arg_val(7);
    constexpr uint32_t KV_DIFF_DTYPE = get_compile_time_arg_val(8);

    static_assert(HEAD_DIM_TILES <= 4, "HEAD_DIM_TILES output tiles must fit the half-sync fp32 DST (4 tiles)");

    constexpr uint32_t NUM_CORES = GRID_X * GRID_Y;
    using Layout = PoolLayout<NUM_HEADS, SHARD_ROW_TILES, SHARD_BLOCK_TILES>;
    static_assert(Layout::NUM_UNITS == NUM_UNITS, "host unit count must match the kernel layout");

    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    uint32_t unit_start = 0;
    uint32_t unit_count = 0;
    Layout::range(core_index, NUM_CORES, unit_start, unit_count);
    if (unit_count == 0) {
        return;
    }

    CircularBuffer pool_tiles_cb(cb_pool_tiles);
    CircularBuffer zero_cb(cb_zero);

    // Matmul unpacks in0 (cb_pool_tiles) into srcB and in1 (cb_data) into srcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_pool_tiles, cb_data, cb_out_kv);
    uint32_t cb_srca = cb_data;
    uint32_t cb_pack = cb_out_kv;
    zero_cb.wait_front(1);

    for (uint32_t unit = unit_start; unit < unit_start + unit_count; ++unit) {
        const PoolUnit coords = Layout::decode(unit);
        const uint32_t group = coords.group;
        const bool use_q_cbs = (KV_DIFF_DTYPE != 0) && (coords.tensor == 0);
        const uint32_t cb_unit_data = use_q_cbs ? cb_q_data : cb_data;
        const uint32_t cb_unit_out = use_q_cbs ? cb_out_q : cb_out_kv;
        CircularBuffer data_cb(cb_unit_data);
        CircularBuffer out_cb(cb_unit_out);

        const uint32_t first_row = group * TILE_ROWS_PER_GROUP;
        const uint32_t end_row = min_u(first_row + TILE_ROWS_PER_GROUP, SHARD_ROW_TILES);

        const uint32_t cb_next_srca = end_row <= first_row ? cb_zero : cb_unit_data;
        if (cb_next_srca != cb_srca) {
            reconfig_data_format_srca(cb_srca, cb_next_srca);
            cb_srca = cb_next_srca;
        }

        tile_regs_acquire();
        if (end_row <= first_row) {
            copy_init(cb_zero);
            for (uint32_t dim_tile = 0; dim_tile < HEAD_DIM_TILES; ++dim_tile) {
                copy_tile(cb_zero, 0, dim_tile);
            }
        } else {
            matmul_init(cb_pool_tiles, cb_unit_data);
            for (uint32_t batch_row = first_row; batch_row < end_row; batch_row += ROWS_PER_BATCH) {
                const uint32_t rows_in_batch = min_u(ROWS_PER_BATCH, end_row - batch_row);
                data_cb.wait_front(ROWS_PER_BATCH * HEAD_DIM_TILES);
                pool_tiles_cb.wait_front(ROWS_PER_BATCH);
                for (uint32_t row = 0; row < rows_in_batch; ++row) {
                    for (uint32_t dim_tile = 0; dim_tile < HEAD_DIM_TILES; ++dim_tile) {
                        matmul_tiles(cb_pool_tiles, cb_unit_data, row, row * HEAD_DIM_TILES + dim_tile, dim_tile);
                    }
                }
                pool_tiles_cb.pop_front(ROWS_PER_BATCH);
                data_cb.pop_front(ROWS_PER_BATCH * HEAD_DIM_TILES);
            }
        }
        tile_regs_commit();
        tile_regs_wait();

        if constexpr (KV_DIFF_DTYPE) {
            if (cb_unit_out != cb_pack) {
                pack_reconfig_data_format(cb_pack, cb_unit_out);
                cb_pack = cb_unit_out;
            }
        }
        out_cb.reserve_back(HEAD_DIM_TILES);
        for (uint32_t dim_tile = 0; dim_tile < HEAD_DIM_TILES; ++dim_tile) {
            pack_tile<true>(dim_tile, cb_unit_out, dim_tile);
        }
        out_cb.push_back(HEAD_DIM_TILES);
        tile_regs_release();
    }
}
