// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn block pooling compute kernel.
//
// Per HEAD_DIM_TILES-wide unit: out[dim_tile] = sum_r pool_tile[r] @ data[r, dim_tile] accumulated in FP32 DST
// (HiFi2, bit-exact for BF16/BFP8_b).
// Full blocks read directly from cb_pool_table (zero L1-to-L1 NoC copies); partial tail blocks consume cb_pool_tiles.
// When KV_DIFF_DTYPE == 1, Q units unpack from cb_q_data (bfloat16) and pack to cb_out_q (bfloat16), while K/V units
// unpack from cb_data (K.dtype) and pack to cb_out_kv (K.dtype).
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_ROW_TILES, 2 HEAD_DIM_TILES, 3 SHARD_BLOCK_TILES, 4 SHARD_ROWS,
//   5 GRID_X, 6 GRID_Y, 7 NUM_UNITS, 8 KV_DIFF_DTYPE, 9 HAS_LOGICAL_N_TENSOR, 10 PACK_KVC.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "internal/tt-1xx/cache.h"

namespace {

constexpr uint32_t cb_data = 0;
constexpr uint32_t cb_q_data = 1;
constexpr uint32_t cb_pool_tiles = 2;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_meta = 4;
constexpr uint32_t cb_pool_table = 5;
constexpr uint32_t cb_out_kv = 16;
constexpr uint32_t cb_out_q = 17;

constexpr uint32_t BLOCK_TOKENS = 64;
constexpr uint32_t TILE_ROWS_PER_GROUP = 64;
constexpr uint32_t ROWS_PER_BATCH = 8;

struct PoolUnit {
    uint32_t tensor;  // 0 = Q, 1 = K, 2 = V
    uint32_t head;
    uint32_t group;
};

template <uint32_t NUM_HEADS, uint32_t SHARD_ROW_TILES, uint32_t SHARD_BLOCK_TILES, uint32_t KV_DIFF_DTYPE>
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
    static constexpr uint32_t PART_ROWS =
        (PARTIAL_GROUPS > 0) ? (SHARD_ROW_TILES - FULL_GROUPS * TILE_ROWS_PER_GROUP) : 0u;

    static constexpr uint32_t div_up_ct(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

    static constexpr uint32_t calc_group_load(uint32_t n_full, uint32_t n_part, uint32_t n_cores, uint32_t tile_bytes) {
        const uint32_t max_f = div_up_ct(n_full, n_cores);
        const uint32_t rem_f = n_full % n_cores;
        const uint32_t light = (rem_f > 0u) ? (n_cores - rem_f) : n_cores;
        uint32_t heavy_rows = max_f * TILE_ROWS_PER_GROUP;
        uint32_t light_rows = (n_full / n_cores) * TILE_ROWS_PER_GROUP;
        if (n_part > 0u) {
            if (rem_f > 0u && light > 0u && n_part <= light * 2u) {
                light_rows += div_up_ct(n_part, light) * PART_ROWS;
            } else {
                heavy_rows += (n_part / n_cores) * PART_ROWS;
                light_rows += div_up_ct(n_part, n_cores) * PART_ROWS;
            }
        }
        return ((heavy_rows > light_rows) ? heavy_rows : light_rows) * tile_bytes;
    }

    static constexpr uint32_t best_q_cores(uint32_t num_cores) {
        if (num_cores <= 1u) {
            return num_cores;
        }
        uint32_t best_qc = 1u;
        uint32_t best_cost = 0xFFFFFFFFu;
        for (uint32_t qc = 1u; qc < num_cores; ++qc) {
            const uint32_t q_cost = calc_group_load(NUM_HEADS * FULL_GROUPS, NUM_HEADS * PARTIAL_GROUPS, qc, 2048u);
            const uint32_t kv_cost =
                calc_group_load(2u * NUM_HEADS * FULL_GROUPS, 2u * NUM_HEADS * PARTIAL_GROUPS, num_cores - qc, 1088u);
            const uint32_t cost = (q_cost > kv_cost) ? q_cost : kv_cost;
            if (cost < best_cost) {
                best_cost = cost;
                best_qc = qc;
            }
        }
        return best_qc;
    }

    static PoolUnit decode_full(uint32_t u) {
        return {
            u / (NUM_HEADS * FULL_GROUPS_OR_1),
            (u % (NUM_HEADS * FULL_GROUPS_OR_1)) / FULL_GROUPS_OR_1,
            u % FULL_GROUPS_OR_1};
    }

    static PoolUnit decode_partial(uint32_t u) {
        return {
            u / (NUM_HEADS * PARTIAL_GROUPS_OR_1),
            (u % (NUM_HEADS * PARTIAL_GROUPS_OR_1)) / PARTIAL_GROUPS_OR_1,
            FULL_GROUPS + u % PARTIAL_GROUPS_OR_1};
    }

    static void assign_group(
        uint32_t local_idx,
        uint32_t group_cores,
        uint32_t n_full,
        uint32_t n_part,
        uint32_t full_off,
        uint32_t part_off,
        uint32_t& f_start,
        uint32_t& f_count,
        uint32_t& p_start,
        uint32_t& p_count) {
        const uint32_t base_f = n_full / group_cores;
        const uint32_t rem_f = n_full % group_cores;
        f_start = full_off + local_idx * base_f + (local_idx < rem_f ? local_idx : rem_f);
        f_count = base_f + (local_idx < rem_f ? 1u : 0u);

        const uint32_t light_cores = group_cores - rem_f;
        if (n_part > 0u && rem_f > 0u && light_cores > 0u && n_part <= light_cores * 2u) {
            if (local_idx < rem_f) {
                p_start = 0u;
                p_count = 0u;
            } else {
                const uint32_t li = local_idx - rem_f;
                const uint32_t base_p = n_part / light_cores;
                const uint32_t rem_p = n_part % light_cores;
                p_start = part_off + li * base_p + (li < rem_p ? li : rem_p);
                p_count = base_p + (li < rem_p ? 1u : 0u);
            }
        } else {
            const uint32_t r = (local_idx >= rem_f) ? (local_idx - rem_f) : (local_idx + group_cores - rem_f);
            const uint32_t base_p = n_part / group_cores;
            const uint32_t rem_p = n_part % group_cores;
            p_start = part_off + r * base_p + (r < rem_p ? r : rem_p);
            p_count = base_p + (r < rem_p ? 1u : 0u);
        }
    }

    template <uint32_t NUM_CORES>
    static void assign(
        uint32_t core_index,
        uint32_t& f_start,
        uint32_t& f_count,
        uint32_t& p_start,
        uint32_t& p_count) {
        if constexpr (KV_DIFF_DTYPE != 0 && NUM_CORES >= 2u) {
            constexpr uint32_t Q_CORES = best_q_cores(NUM_CORES);
            constexpr uint32_t KV_CORES = NUM_CORES - Q_CORES;
            constexpr uint32_t N_Q_FULL = NUM_HEADS * FULL_GROUPS;
            constexpr uint32_t N_Q_PART = NUM_HEADS * PARTIAL_GROUPS;
            if (core_index < Q_CORES) {
                assign_group(core_index, Q_CORES, N_Q_FULL, N_Q_PART, 0u, 0u, f_start, f_count, p_start, p_count);
            } else {
                assign_group(
                    core_index - Q_CORES,
                    KV_CORES,
                    2u * N_Q_FULL,
                    2u * N_Q_PART,
                    N_Q_FULL,
                    N_Q_PART,
                    f_start,
                    f_count,
                    p_start,
                    p_count);
            }
        } else {
            assign_group(
                core_index, NUM_CORES, NUM_FULL_UNITS, NUM_PARTIAL_UNITS, 0u, 0u, f_start, f_count, p_start, p_count);
        }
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
    using Layout = PoolLayout<NUM_HEADS, SHARD_ROW_TILES, SHARD_BLOCK_TILES, KV_DIFF_DTYPE>;
    static_assert(Layout::NUM_UNITS == NUM_UNITS, "host unit count must match the kernel layout");

    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    uint32_t f_start = 0, f_count = 0, p_start = 0, p_count = 0;
    Layout::template assign<NUM_CORES>(core_index, f_start, f_count, p_start, p_count);
    if (f_count + p_count == 0) {
        return;
    }

    CircularBuffer pool_tiles_cb(cb_pool_tiles);
    CircularBuffer zero_cb(cb_zero);
    CircularBuffer meta_cb(cb_meta);
    CircularBuffer pool_table_cb(cb_pool_table);

    // Matmul unpacks in0 (cb_pool_table) into srcB and in1 (cb_data) into srcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_pool_table, cb_data, cb_out_kv);
    uint32_t cb_srca = cb_data;
    uint32_t cb_pack = cb_out_kv;
    bool matmul_configured = false;

    meta_cb.wait_front(1);
    const volatile uint32_t* meta =
        reinterpret_cast<const volatile uint32_t*>(ckernel::get_tile_address(cb_meta, 0));
    invalidate_l1_cache();
    const uint32_t valid_end = meta[0];
    meta_cb.pop_front(1);
    const uint32_t valid_tile_rows = (valid_end + 31u) / 32u;

    zero_cb.wait_front(1);
    pool_table_cb.wait_front(32);

    constexpr uint32_t DATA_PAGES_PER_BATCH = ROWS_PER_BATCH * HEAD_DIM_TILES;

    auto process_unit = [&](const PoolUnit& coords) {
        const bool use_q_cbs = (KV_DIFF_DTYPE != 0) && (coords.tensor == 0);
        const uint32_t cb_unit_data = use_q_cbs ? cb_q_data : cb_data;
        const uint32_t cb_unit_out = use_q_cbs ? cb_out_q : cb_out_kv;
        CircularBuffer data_cb(cb_unit_data);
        CircularBuffer out_cb(cb_unit_out);

        const uint32_t first_row = coords.group * TILE_ROWS_PER_GROUP;
        const uint32_t end_row = min_u(first_row + TILE_ROWS_PER_GROUP, SHARD_ROW_TILES);
        const uint32_t active_end_row = min_u(end_row, valid_tile_rows);

        const uint32_t cb_next_srca = active_end_row <= first_row ? cb_zero : cb_unit_data;
        if (cb_next_srca != cb_srca) {
            reconfig_data_format_srca(cb_srca, cb_next_srca);
            cb_srca = cb_next_srca;
            matmul_configured = false;
        }

        tile_regs_acquire();
        if (active_end_row <= first_row) {
            copy_init(cb_zero);
            for (uint32_t dim_tile = 0; dim_tile < HEAD_DIM_TILES; ++dim_tile) {
                copy_tile(cb_zero, 0, dim_tile);
            }
            matmul_configured = false;
        } else {
            if (!matmul_configured) {
                matmul_block_init(cb_pool_table, cb_unit_data, false, HEAD_DIM_TILES, 1, 1);
                matmul_configured = true;
            }
            const bool unit_all_full = (active_end_row * 32u <= valid_end) && ((active_end_row & 1u) == 0u);
            for (uint32_t batch_row = first_row; batch_row < active_end_row; batch_row += ROWS_PER_BATCH) {
                const uint32_t rows_in_batch = min_u(ROWS_PER_BATCH, active_end_row - batch_row);
                data_cb.wait_front(DATA_PAGES_PER_BATCH);
                if (unit_all_full) {
                    for (uint32_t row = 0; row < rows_in_batch; ++row) {
                        const uint32_t block = (batch_row + row) >> 1;
                        matmul_block(
                            cb_pool_table, cb_unit_data, block & 31u, row * HEAD_DIM_TILES, 0, false, HEAD_DIM_TILES, 1, 1);
                    }
                } else {
                    for (uint32_t row = 0; row < rows_in_batch; ++row) {
                        const uint32_t tile_row = batch_row + row;
                        const uint32_t block = tile_row >> 1;
                        const uint32_t block_len = min_u(BLOCK_TOKENS, valid_end - block * BLOCK_TOKENS);
                        const uint32_t valid_cols = min_u(32u, valid_end - 32u * tile_row);
                        if (block_len == BLOCK_TOKENS && valid_cols == 32u) {
                            matmul_block(
                                cb_pool_table,
                                cb_unit_data,
                                block & 31u,
                                row * HEAD_DIM_TILES,
                                0,
                                false,
                                HEAD_DIM_TILES,
                                1,
                                1);
                        } else {
                            pool_tiles_cb.wait_front(1);
                            matmul_block_init(cb_pool_tiles, cb_unit_data, false, HEAD_DIM_TILES, 1, 1);
                            matmul_block(
                                cb_pool_tiles, cb_unit_data, 0, row * HEAD_DIM_TILES, 0, false, HEAD_DIM_TILES, 1, 1);
                            pool_tiles_cb.pop_front(1);
                            matmul_block_init(cb_pool_table, cb_unit_data, false, HEAD_DIM_TILES, 1, 1);
                        }
                    }
                }
                data_cb.pop_front(DATA_PAGES_PER_BATCH);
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
    };

    for (uint32_t u = f_start; u < f_start + f_count; ++u) {
        process_unit(Layout::decode_full(u));
    }
    for (uint32_t u = p_start; u < p_start + p_count; ++u) {
        process_unit(Layout::decode_partial(u));
    }
}
