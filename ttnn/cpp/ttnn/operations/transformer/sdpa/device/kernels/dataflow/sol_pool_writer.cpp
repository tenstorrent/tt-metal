// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn block pooling writer kernel.
//
// Writes each unit's HEAD_DIM_TILES pooled output tiles to q_bar (bfloat16), kc_local (K.dtype), or vc_local (V.dtype).
// When KV_DIFF_DTYPE == 1, q_bar tiles arrive in cb_out_q (bfloat16, 2048 B) and kc/vc tiles arrive in cb_out_kv
// (K.dtype, e.g. bfloat8_b, 1088 B).
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_ROW_TILES, 2 HEAD_DIM_TILES, 3 SHARD_BLOCK_TILES, 4 SHARD_ROWS,
//   5 GRID_X, 6 GRID_Y, 7 NUM_UNITS, 8 KV_DIFF_DTYPE, 9 HAS_LOGICAL_N_TENSOR,
//   then TensorAccessorArgs of q_bar, kc_local, vc_local.
// Common runtime args:
//   0 q_bar addr, 1 kc_local addr, 2 vc_local addr.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t cb_out_kv = 16;
constexpr uint32_t cb_out_q = 17;
constexpr uint32_t TILE_ROWS_PER_GROUP = 64;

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

    constexpr auto q_out_args = TensorAccessorArgs<10>();
    constexpr auto k_out_args = TensorAccessorArgs<q_out_args.next_compile_time_args_offset()>();
    constexpr auto v_out_args = TensorAccessorArgs<k_out_args.next_compile_time_args_offset()>();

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

    const auto q_out = TensorAccessor(q_out_args, get_common_arg_val<uint32_t>(0));
    const auto k_out = TensorAccessor(k_out_args, get_common_arg_val<uint32_t>(1));
    const auto v_out = TensorAccessor(v_out_args, get_common_arg_val<uint32_t>(2));

    Noc noc;
    CircularBuffer out_kv_cb(cb_out_kv);
    CircularBuffer out_q_cb(cb_out_q);
    const uint32_t kv_tile_bytes = out_kv_cb.get_tile_size();
    uint32_t q_tile_bytes = kv_tile_bytes;
    if constexpr (KV_DIFF_DTYPE) {
        q_tile_bytes = out_q_cb.get_tile_size();
    }

    for (uint32_t unit = unit_start; unit < unit_start + unit_count; ++unit) {
        const PoolUnit coords = Layout::decode(unit);
        const bool use_q_cb = (KV_DIFF_DTYPE != 0) && (coords.tensor == 0);
        CircularBuffer& out_cb = use_q_cb ? out_q_cb : out_kv_cb;
        const uint32_t tile_bytes = use_q_cb ? q_tile_bytes : kv_tile_bytes;

        out_cb.wait_front(HEAD_DIM_TILES);
        auto store = [&](auto& accessor) {
            for (uint32_t dim_tile = 0; dim_tile < HEAD_DIM_TILES; ++dim_tile) {
                noc.async_write(
                    out_cb,
                    accessor,
                    tile_bytes,
                    {.offset_bytes = dim_tile * tile_bytes},
                    {.page_id = (coords.head * SHARD_BLOCK_TILES + coords.group) * HEAD_DIM_TILES + dim_tile});
            }
        };
        if (coords.tensor == 0) {
            store(q_out);
        } else if (coords.tensor == 1) {
            store(k_out);
        } else {
            store(v_out);
        }
        noc.async_write_barrier();
        out_cb.pop_front(HEAD_DIM_TILES);
    }
}
