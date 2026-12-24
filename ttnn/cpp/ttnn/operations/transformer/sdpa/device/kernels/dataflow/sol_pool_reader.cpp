// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn block pooling reader kernel.
//
// Pools each 64-token block of Q, K, and V into its arithmetic mean across live tokens (0.0 for empty/padding blocks).
// A work unit is (tensor in 0..2, head in 0..NUM_HEADS-1, group in 0..SHARD_BLOCK_TILES-1), where one group covers up
// to 64 input tile rows (32 blocks of 64 tokens -> 1 output tile row of 32 pooled blocks across all HEAD_DIM_TILES).
// Full blocks read directly from cb_pool_table in compute (zero L1-to-L1 NoC copy); only partial tail blocks push
// custom pool tiles to cb_pool_tiles.
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_ROW_TILES, 2 HEAD_DIM_TILES, 3 SHARD_BLOCK_TILES, 4 SHARD_ROWS,
//   5 GRID_X, 6 GRID_Y, 7 NUM_UNITS, 8 KV_DIFF_DTYPE, 9 HAS_LOGICAL_N_TENSOR, 10 PACK_KVC,
//   then TensorAccessorArgs of q_in, k_in, v_in [, logical_n_tensor].
// Common runtime args:
//   0 q_in addr, 1 k_in addr, 2 v_in addr, 3 shard_idx, 4 logical_n (or logical_n_tensor addr).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "metadata_scalar_read.hpp"

namespace {

constexpr uint32_t cb_data = 0;
constexpr uint32_t cb_q_data = 1;
constexpr uint32_t cb_pool_tiles = 2;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_meta = 4;
constexpr uint32_t cb_pool_table = 5;

constexpr uint32_t TILE_BYTES = 2048;  // bf16 tile bytes (pooling, zero, and table tiles)
constexpr uint32_t BLOCK_TOKENS = 64;
constexpr uint32_t TILE_ROWS_PER_GROUP = 64;  // 32 blocks x 2 tile rows each
constexpr uint32_t ROWS_PER_BATCH = 8;
constexpr uint32_t BATCHES_IN_CB = 3;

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

    // Water-fill full and partial units across cores; when KV_DIFF_DTYPE == 1, partition Q (bf16) and K/V (bf8)
    // proportionally by tile byte weight so every core has equal DRAM bytes and zero dtype switches.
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

// bf16(1/len) for len = 0..64 (len 0 unused).
constexpr uint16_t RECIP_BF16[65] = {
    0x0000, 0x3f80, 0x3f00, 0x3eab, 0x3e80, 0x3e4d, 0x3e2b, 0x3e12, 0x3e00, 0x3de4, 0x3dcd, 0x3dba, 0x3dab,
    0x3d9e, 0x3d92, 0x3d89, 0x3d80, 0x3d71, 0x3d64, 0x3d58, 0x3d4d, 0x3d43, 0x3d3a, 0x3d32, 0x3d2b, 0x3d24,
    0x3d1e, 0x3d18, 0x3d12, 0x3d0d, 0x3d09, 0x3d04, 0x3d00, 0x3cf8, 0x3cf1, 0x3cea, 0x3ce4, 0x3cdd, 0x3cd8,
    0x3cd2, 0x3ccd, 0x3cc8, 0x3cc3, 0x3cbf, 0x3cba, 0x3cb6, 0x3cb2, 0x3cae, 0x3cab, 0x3ca7, 0x3ca4, 0x3ca1,
    0x3c9e, 0x3c9b, 0x3c98, 0x3c95, 0x3c92, 0x3c90, 0x3c8d, 0x3c8b, 0x3c89, 0x3c86, 0x3c84, 0x3c82, 0x3c80};

inline uint32_t tile_elem(uint32_t row, uint32_t col) {
    const uint32_t face = ((row >> 4) << 1) | (col >> 4);
    return face * 256 + (row & 15) * 16 + (col & 15);
}

inline void write_row(uint32_t tile_addr, uint32_t row, uint32_t num_cols, uint16_t value) {
    CoreLocalMem<volatile uint32_t> words(tile_addr);
    const uint32_t value_pair = (static_cast<uint32_t>(value) << 16) | value;
    uint32_t col = 0;
    for (; col + 1 < num_cols; col += 2) {
        words[tile_elem(row, col) >> 1] = value_pair;
    }
    if (col < num_cols) {
        CoreLocalMem<volatile uint16_t> elems(tile_addr);
        elems[tile_elem(row, col)] = value;
    }
}

inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

}  // namespace

void kernel_main() {
    constexpr uint32_t NUM_HEADS = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD_ROW_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t HEAD_DIM_TILES = get_compile_time_arg_val(2);
    constexpr uint32_t SHARD_BLOCK_TILES = get_compile_time_arg_val(3);
    constexpr uint32_t SHARD_ROWS = get_compile_time_arg_val(4);
    constexpr uint32_t GRID_X = get_compile_time_arg_val(5);
    constexpr uint32_t GRID_Y = get_compile_time_arg_val(6);
    constexpr uint32_t NUM_UNITS = get_compile_time_arg_val(7);
    constexpr uint32_t KV_DIFF_DTYPE = get_compile_time_arg_val(8);
    constexpr uint32_t HAS_LOGICAL_N_TENSOR = get_compile_time_arg_val(9);

    constexpr auto q_in_args = TensorAccessorArgs<11>();
    constexpr auto k_in_args = TensorAccessorArgs<q_in_args.next_compile_time_args_offset()>();
    constexpr auto v_in_args = TensorAccessorArgs<k_in_args.next_compile_time_args_offset()>();

    constexpr uint32_t NUM_CORES = GRID_X * GRID_Y;
    using Layout = PoolLayout<NUM_HEADS, SHARD_ROW_TILES, SHARD_BLOCK_TILES, KV_DIFF_DTYPE>;
    static_assert(Layout::NUM_UNITS == NUM_UNITS, "host unit count must match the kernel layout");

    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    uint32_t f_start = 0, f_count = 0, p_start = 0, p_count = 0;
    Layout::template assign<NUM_CORES>(core_index, f_start, f_count, p_start, p_count);
    if (f_count + p_count == 0) {
        return;
    }

    const auto q_in = TensorAccessor(q_in_args, get_common_arg_val<uint32_t>(0));
    const auto k_in = TensorAccessor(k_in_args, get_common_arg_val<uint32_t>(1));
    const auto v_in = TensorAccessor(v_in_args, get_common_arg_val<uint32_t>(2));
    const uint32_t shard_idx = get_common_arg_val<uint32_t>(3);

    Noc noc;
    CircularBuffer data_cb(cb_data);
    CircularBuffer q_data_cb(cb_q_data);
    CircularBuffer pool_tiles_cb(cb_pool_tiles);
    CircularBuffer zero_cb(cb_zero);
    CircularBuffer meta_cb(cb_meta);
    CircularBuffer pool_table_cb(cb_pool_table);

    meta_cb.reserve_back(1);
    const uint32_t meta_addr = meta_cb.get_write_ptr();
    uint32_t logical_n = 0;
    if constexpr (HAS_LOGICAL_N_TENSOR) {
        constexpr auto logical_n_args = TensorAccessorArgs<v_in_args.next_compile_time_args_offset()>();
        logical_n = trace_metadata::read_metadata_scalar_u32(
            noc, logical_n_args, get_common_arg_val<uint32_t>(4), meta_addr);
    } else {
        logical_n = get_common_arg_val<uint32_t>(4);
    }

    const uint64_t shard_start = static_cast<uint64_t>(shard_idx) * SHARD_ROWS;
    uint32_t valid_end = 0;
    if (static_cast<uint64_t>(logical_n) > shard_start) {
        const uint64_t rem = static_cast<uint64_t>(logical_n) - shard_start;
        valid_end = rem < SHARD_ROWS ? static_cast<uint32_t>(rem) : SHARD_ROWS;
    }
    const uint32_t valid_tile_rows = (valid_end + 31u) / 32u;

    {
        CoreLocalMem<volatile uint32_t> meta_words(meta_addr);
        meta_words[0] = valid_end;
        [[maybe_unused]] const uint32_t meta_fence = meta_words[0];
    }
    meta_cb.push_back(1);

    zero_cb.reserve_back(1);
    const uint32_t zero_tile_addr = zero_cb.get_write_ptr();
    pool_table_cb.reserve_back(32);
    const uint32_t table_addr = pool_table_cb.get_write_ptr();
    bool table_built = false;
    auto build_table = [&]() {
        noc.async_write_zeros(CoreLocalMem<uint32_t>(zero_tile_addr), TILE_BYTES);
        for (uint32_t row = 0; row < 32; ++row) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(table_addr + row * TILE_BYTES), TILE_BYTES);
        }
        noc.write_zeros_l1_barrier();
        for (uint32_t row = 0; row < 32; ++row) {
            write_row(table_addr + row * TILE_BYTES, row, 32, RECIP_BF16[BLOCK_TOKENS]);
        }
        zero_cb.push_back(1);
        pool_table_cb.push_back(32);
        table_built = true;
    };

    constexpr uint32_t DATA_PAGES_PER_BATCH = ROWS_PER_BATCH * HEAD_DIM_TILES;
    uint32_t data_tile_bytes[2] = {data_cb.get_tile_size(), 0};
    uint32_t data_cb_base[2] = {data_cb.get_write_ptr(), 0};
    if constexpr (KV_DIFF_DTYPE) {
        data_tile_bytes[1] = q_data_cb.get_tile_size();
        data_cb_base[1] = q_data_cb.get_write_ptr();
    }

    bool pending = false;
    uint32_t pending_trid = 2;
    CircularBuffer* pending_data_cb = &data_cb;
    auto finish_pending = [&]() {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = pending_trid});
        pending_data_cb->push_back(DATA_PAGES_PER_BATCH);
        pending = false;
    };

    auto process_unit = [&](const PoolUnit& coords) {
        const uint32_t first_row = coords.group * TILE_ROWS_PER_GROUP;
        const uint32_t end_row = min_u(first_row + TILE_ROWS_PER_GROUP, SHARD_ROW_TILES);
        const uint32_t active_end_row = min_u(end_row, valid_tile_rows);
        if (active_end_row <= first_row) {
            return;
        }

        const uint32_t ring = (KV_DIFF_DTYPE && coords.tensor == 0) ? 1u : 0u;
        CircularBuffer& unit_data_cb = ring ? q_data_cb : data_cb;
        const uint32_t DATA_TILE_BYTES = data_tile_bytes[ring];
        const uint32_t DATA_CB_BYTES = BATCHES_IN_CB * DATA_PAGES_PER_BATCH * DATA_TILE_BYTES;
        if constexpr (KV_DIFF_DTYPE) {
            if (pending && pending_data_cb != &unit_data_cb) {
                finish_pending();
            }
        }

        const uint32_t head_row_base = coords.head * SHARD_ROW_TILES;
        auto read_page = [&](uint32_t page, uint32_t dst_addr, uint32_t trid) {
            if (coords.tensor == 0) {
                noc.async_read<NocOptions::TXN_ID>(
                    q_in, CoreLocalMem<uint32_t>(dst_addr), DATA_TILE_BYTES, {.page_id = page}, {}, {.trid = trid});
            } else if (coords.tensor == 1) {
                noc.async_read<NocOptions::TXN_ID>(
                    k_in, CoreLocalMem<uint32_t>(dst_addr), DATA_TILE_BYTES, {.page_id = page}, {}, {.trid = trid});
            } else {
                noc.async_read<NocOptions::TXN_ID>(
                    v_in, CoreLocalMem<uint32_t>(dst_addr), DATA_TILE_BYTES, {.page_id = page}, {}, {.trid = trid});
            }
        };

        const bool unit_all_full = (active_end_row * 32u <= valid_end) && ((active_end_row & 1u) == 0u);
        const uint32_t dim_stagger = core_index % HEAD_DIM_TILES;
        for (uint32_t batch_row = first_row; batch_row < active_end_row; batch_row += ROWS_PER_BATCH) {
            const uint32_t rows_in_batch = min_u(ROWS_PER_BATCH, active_end_row - batch_row);
            unit_data_cb.reserve_back(2u * DATA_PAGES_PER_BATCH);
            uint32_t data_slot = unit_data_cb.get_write_ptr();
            if (pending) {
                data_slot += DATA_PAGES_PER_BATCH * DATA_TILE_BYTES;
                if (data_slot >= data_cb_base[ring] + DATA_CB_BYTES) {
                    data_slot -= DATA_CB_BYTES;
                }
            }
            const uint32_t trid = pending ? (3u - pending_trid) : 1u;

            // Core-staggered issue order spreads simultaneous DRAM reads evenly across all 8 channels/banks
            // while writing to the exact same destination L1 offsets expected by sol_pool_compute.
            const uint32_t row_stagger = (core_index >> 2) % rows_in_batch;
            for (uint32_t ri = 0; ri < rows_in_batch; ++ri) {
                uint32_t row_in_batch = ri + row_stagger;
                if (row_in_batch >= rows_in_batch) {
                    row_in_batch -= rows_in_batch;
                }
                const uint32_t tile_row = batch_row + row_in_batch;
                const uint32_t page_base = (head_row_base + tile_row) * HEAD_DIM_TILES;
                const uint32_t row_dst_base = data_slot + row_in_batch * HEAD_DIM_TILES * DATA_TILE_BYTES;
                for (uint32_t di = 0; di < HEAD_DIM_TILES; ++di) {
                    uint32_t dim_tile = di + dim_stagger;
                    if (dim_tile >= HEAD_DIM_TILES) {
                        dim_tile -= HEAD_DIM_TILES;
                    }
                    read_page(page_base + dim_tile, row_dst_base + dim_tile * DATA_TILE_BYTES, trid);
                }
            }

            if (!table_built) {
                build_table();
            }

            // Only emit custom pool tiles for partial blocks (at most 2 tile rows in the entire shard).
            if (!unit_all_full) {
                for (uint32_t row_in_batch = 0; row_in_batch < rows_in_batch; ++row_in_batch) {
                    const uint32_t tile_row = batch_row + row_in_batch;
                    const uint32_t block = tile_row >> 1;
                    const uint32_t block_len = min_u(BLOCK_TOKENS, valid_end - block * BLOCK_TOKENS);
                    const uint32_t valid_cols = min_u(32u, valid_end - 32u * tile_row);
                    if (block_len < BLOCK_TOKENS || valid_cols < 32u) {
                        pool_tiles_cb.reserve_back(1);
                        const uint32_t pt_addr = pool_tiles_cb.get_write_ptr();
                        noc.async_write_zeros(CoreLocalMem<uint32_t>(pt_addr), TILE_BYTES);
                        noc.write_zeros_l1_barrier();
                        write_row(pt_addr, block & 31u, valid_cols, RECIP_BF16[block_len]);
                        pool_tiles_cb.push_back(1);
                    }
                }
            }

            if (pending) {
                finish_pending();
            }
            pending = true;
            pending_trid = trid;
            pending_data_cb = &unit_data_cb;
        }
    };

    for (uint32_t u = f_start; u < f_start + f_count; ++u) {
        process_unit(Layout::decode_full(u));
    }
    for (uint32_t u = p_start; u < p_start + p_count; ++u) {
        process_unit(Layout::decode_partial(u));
    }

    if (pending) {
        finish_pending();
    }
    if (!table_built) {
        build_table();
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}
