// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn block pooling reader kernel.
//
// Pools each 64-token block of Q, K, and V into its arithmetic mean across live tokens (0.0 for empty/padding blocks).
// A work unit is (tensor in 0..2, head in 0..NUM_HEADS-1, group in 0..SHARD_BLOCK_TILES-1), where one group covers up
// to 64 input tile rows (32 blocks of 64 tokens -> 1 output tile row of 32 pooled blocks).
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_ROW_TILES, 2 HEAD_DIM_TILES, 3 SHARD_BLOCK_TILES, 4 SHARD_ROWS,
//   5 GRID_X, 6 GRID_Y, 7 NUM_UNITS, 8 KV_DIFF_DTYPE, 9 HAS_LOGICAL_N_TENSOR,
//   then TensorAccessorArgs of q_in, k_in, v_in [, logical_n_tensor].
// Common runtime args:
//   0 q_in addr, 1 k_in addr, 2 v_in addr, 3 shard_idx, 4 logical_n (or logical_n_tensor addr).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "metadata_scalar_read.hpp"

namespace {

constexpr uint32_t cb_data = 0;
constexpr uint32_t cb_q_data = 1;
constexpr uint32_t cb_pool_tiles = 2;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_scratch = 4;
constexpr uint32_t cb_pool_table = 5;

constexpr uint32_t TILE_BYTES = 2048;  // bf16 tile bytes (pooling, zero, and table tiles)
constexpr uint32_t BLOCK_TOKENS = 64;
constexpr uint32_t TILE_ROWS_PER_GROUP = 64;  // 32 blocks x 2 tile rows each
constexpr uint32_t ROWS_PER_BATCH = 4;
constexpr uint32_t BATCHES_IN_CB = 3;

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

    constexpr auto q_in_args = TensorAccessorArgs<10>();
    constexpr auto k_in_args = TensorAccessorArgs<q_in_args.next_compile_time_args_offset()>();
    constexpr auto v_in_args = TensorAccessorArgs<k_in_args.next_compile_time_args_offset()>();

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

    const auto q_in = TensorAccessor(q_in_args, get_common_arg_val<uint32_t>(0));
    const auto k_in = TensorAccessor(k_in_args, get_common_arg_val<uint32_t>(1));
    const auto v_in = TensorAccessor(v_in_args, get_common_arg_val<uint32_t>(2));
    const uint32_t shard_idx = get_common_arg_val<uint32_t>(3);

    Noc noc;
    CircularBuffer data_cb(cb_data);
    CircularBuffer q_data_cb(cb_q_data);
    CircularBuffer pool_tiles_cb(cb_pool_tiles);
    CircularBuffer zero_cb(cb_zero);
    CircularBuffer pool_table_cb(cb_pool_table);
    const PrecomposedUnicastEndpoint local;

    uint32_t logical_n = 0;
    if constexpr (HAS_LOGICAL_N_TENSOR) {
        constexpr auto logical_n_args = TensorAccessorArgs<v_in_args.next_compile_time_args_offset()>();
        CircularBuffer scratch_cb(cb_scratch);
        scratch_cb.reserve_back(1);
        logical_n = trace_metadata::read_metadata_scalar_u32(
            noc, logical_n_args, get_common_arg_val<uint32_t>(4), scratch_cb.get_write_ptr());
    } else {
        logical_n = get_common_arg_val<uint32_t>(4);
    }

    const uint64_t shard_start = static_cast<uint64_t>(shard_idx) * SHARD_ROWS;
    uint32_t valid_end = 0;
    if (static_cast<uint64_t>(logical_n) > shard_start) {
        const uint64_t rem = static_cast<uint64_t>(logical_n) - shard_start;
        valid_end = rem < SHARD_ROWS ? static_cast<uint32_t>(rem) : SHARD_ROWS;
    }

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
    constexpr uint32_t POOL_TILES_CB_BYTES = BATCHES_IN_CB * ROWS_PER_BATCH * TILE_BYTES;
    const uint32_t pool_tiles_cb_base = pool_tiles_cb.get_write_ptr();

    bool pending = false;
    uint32_t pending_trid = 2;
    CircularBuffer* pending_data_cb = &data_cb;
    auto finish_pending = [&]() {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = pending_trid});
        pool_tiles_cb.push_back(ROWS_PER_BATCH);
        pending_data_cb->push_back(DATA_PAGES_PER_BATCH);
        pending = false;
    };

    auto copy_pool_tile = [&](uint32_t src_addr, uint32_t dst_addr, uint32_t trid) {
        noc.async_read<NocOptions::TXN_ID>(
            local,
            CoreLocalMem<uint32_t>(dst_addr),
            TILE_BYTES,
            {.noc_addr = get_noc_addr(src_addr)},
            {},
            {.trid = trid});
    };

    for (uint32_t unit = unit_start; unit < unit_start + unit_count; ++unit) {
        const PoolUnit coords = Layout::decode(unit);
        const uint32_t first_row = coords.group * TILE_ROWS_PER_GROUP;
        const uint32_t end_row = min_u(first_row + TILE_ROWS_PER_GROUP, SHARD_ROW_TILES);
        const uint32_t ring = (KV_DIFF_DTYPE && coords.tensor == 0) ? 1u : 0u;
        CircularBuffer& unit_data_cb = ring ? q_data_cb : data_cb;
        const uint32_t DATA_TILE_BYTES = data_tile_bytes[ring];
        const uint32_t DATA_CB_BYTES = BATCHES_IN_CB * DATA_PAGES_PER_BATCH * DATA_TILE_BYTES;
        if constexpr (KV_DIFF_DTYPE) {
            if (pending && pending_data_cb != &unit_data_cb) {
                finish_pending();
            }
        }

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

        for (uint32_t batch_row = first_row; batch_row < end_row; batch_row += ROWS_PER_BATCH) {
            const uint32_t rows_in_batch = min_u(ROWS_PER_BATCH, end_row - batch_row);
            unit_data_cb.reserve_back(2 * DATA_PAGES_PER_BATCH);
            pool_tiles_cb.reserve_back(2 * ROWS_PER_BATCH);
            uint32_t data_slot = unit_data_cb.get_write_ptr();
            uint32_t pool_tiles_slot = pool_tiles_cb.get_write_ptr();
            if (pending) {
                data_slot += DATA_PAGES_PER_BATCH * DATA_TILE_BYTES;
                if (data_slot >= data_cb_base[ring] + DATA_CB_BYTES) {
                    data_slot -= DATA_CB_BYTES;
                }
                pool_tiles_slot += ROWS_PER_BATCH * TILE_BYTES;
                if (pool_tiles_slot >= pool_tiles_cb_base + POOL_TILES_CB_BYTES) {
                    pool_tiles_slot -= POOL_TILES_CB_BYTES;
                }
            }
            const uint32_t trid = pending ? 3u - pending_trid : 1u;

            uint32_t partial_block_rows = 0;
            bool zeros_issued = false;
            auto issue_pool_tiles = [&]() {
                for (uint32_t row_in_batch = 0; row_in_batch < rows_in_batch; ++row_in_batch) {
                    const uint32_t tile_row = batch_row + row_in_batch;
                    const uint32_t pool_tile_addr = pool_tiles_slot + row_in_batch * TILE_BYTES;
                    if (32 * tile_row >= valid_end) {
                        copy_pool_tile(zero_tile_addr, pool_tile_addr, trid);
                    } else {
                        const uint32_t block = tile_row >> 1;
                        const uint32_t block_len = min_u(BLOCK_TOKENS, valid_end - block * BLOCK_TOKENS);
                        const uint32_t valid_cols = min_u(32, valid_end - 32 * tile_row);
                        if (block_len == BLOCK_TOKENS && valid_cols == 32) {
                            copy_pool_tile(table_addr + (block & 31) * TILE_BYTES, pool_tile_addr, trid);
                        } else {
                            noc.async_write_zeros(CoreLocalMem<uint32_t>(pool_tile_addr), TILE_BYTES);
                            zeros_issued = true;
                            partial_block_rows |= 1u << row_in_batch;
                        }
                    }
                }
            };

            auto issue_data_pages = [&]() {
                uint32_t offset = 0;
                for (uint32_t row_in_batch = 0; row_in_batch < rows_in_batch; ++row_in_batch) {
                    const uint32_t tile_row = batch_row + row_in_batch;
                    for (uint32_t dim_tile = 0; dim_tile < HEAD_DIM_TILES; ++dim_tile) {
                        if (32 * tile_row < valid_end) {
                            read_page(
                                (coords.head * SHARD_ROW_TILES + tile_row) * HEAD_DIM_TILES + dim_tile,
                                data_slot + offset,
                                trid);
                        } else {
                            noc.async_write_zeros(CoreLocalMem<uint32_t>(data_slot + offset), DATA_TILE_BYTES);
                            zeros_issued = true;
                        }
                        offset += DATA_TILE_BYTES;
                    }
                }
            };

            if (table_built) {
                issue_pool_tiles();
                issue_data_pages();
            } else {
                issue_data_pages();
                build_table();
                issue_pool_tiles();
            }

            if (zeros_issued) {
                noc.write_zeros_l1_barrier();
                for (uint32_t row_in_batch = 0; row_in_batch < rows_in_batch; ++row_in_batch) {
                    if (partial_block_rows & (1u << row_in_batch)) {
                        const uint32_t tile_row = batch_row + row_in_batch;
                        const uint32_t block = tile_row >> 1;
                        const uint32_t block_len = min_u(BLOCK_TOKENS, valid_end - block * BLOCK_TOKENS);
                        write_row(
                            pool_tiles_slot + row_in_batch * TILE_BYTES,
                            block & 31,
                            min_u(32, valid_end - 32 * tile_row),
                            RECIP_BF16[block_len]);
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
    }

    if (pending) {
        finish_pending();
    }
    if (!table_built) {
        noc.async_write_zeros(CoreLocalMem<uint32_t>(zero_tile_addr), TILE_BYTES);
        noc.write_zeros_l1_barrier();
        zero_cb.push_back(1);
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}
