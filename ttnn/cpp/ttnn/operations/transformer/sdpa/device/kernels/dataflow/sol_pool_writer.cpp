// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn block pooling writer kernel.
//
// Writes each 1-dim-tile unit's pooled output tile to q_bar (bfloat16) and either:
//   - PACK_KVC == 0: kc_local (K.dtype) / vc_local (V.dtype), or
//   - PACK_KVC == 1: single packed kvc_local [1, 2*H, nb_pad, D] (heads 0..H-1 = KC, H..2H-1 = VC).
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_ROW_TILES, 2 HEAD_DIM_TILES, 3 SHARD_BLOCK_TILES, 4 SHARD_ROWS,
//   5 GRID_X, 6 GRID_Y, 7 NUM_UNITS, 8 KV_DIFF_DTYPE, 9 HAS_LOGICAL_N_TENSOR, 10 PACK_KVC,
//   then TensorAccessorArgs of q_bar, kc_local (or kvc_local), vc_local (or kvc_local).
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
    uint32_t tensor;    // 0 = Q, 1 = K, 2 = V
    uint32_t head;
    uint32_t group;
    uint32_t dim_tile;
};

template <uint32_t NUM_HEADS, uint32_t SHARD_ROW_TILES, uint32_t SHARD_BLOCK_TILES, uint32_t HEAD_DIM_TILES>
struct PoolLayout {
    static constexpr uint32_t FULL_GROUPS = (SHARD_ROW_TILES / TILE_ROWS_PER_GROUP < SHARD_BLOCK_TILES)
                                                ? SHARD_ROW_TILES / TILE_ROWS_PER_GROUP
                                                : SHARD_BLOCK_TILES;
    static constexpr uint32_t PARTIAL_GROUPS = SHARD_BLOCK_TILES - FULL_GROUPS;
    static constexpr uint32_t NUM_FULL_UNITS = 3 * NUM_HEADS * FULL_GROUPS * HEAD_DIM_TILES;
    static constexpr uint32_t NUM_PARTIAL_UNITS = 3 * NUM_HEADS * PARTIAL_GROUPS * HEAD_DIM_TILES;
    static constexpr uint32_t NUM_UNITS = NUM_FULL_UNITS + NUM_PARTIAL_UNITS;
    static constexpr uint32_t FULL_GROUPS_OR_1 = FULL_GROUPS ? FULL_GROUPS : 1;
    static constexpr uint32_t PARTIAL_GROUPS_OR_1 = PARTIAL_GROUPS ? PARTIAL_GROUPS : 1;

    static PoolUnit decode_full(uint32_t u) {
        const uint32_t d = u % HEAD_DIM_TILES;
        const uint32_t rem = u / HEAD_DIM_TILES;
        return {
            rem / (NUM_HEADS * FULL_GROUPS_OR_1),
            (rem % (NUM_HEADS * FULL_GROUPS_OR_1)) / FULL_GROUPS_OR_1,
            rem % FULL_GROUPS_OR_1,
            d};
    }

    static PoolUnit decode_partial(uint32_t u) {
        const uint32_t d = u % HEAD_DIM_TILES;
        const uint32_t rem = u / HEAD_DIM_TILES;
        return {
            rem / (NUM_HEADS * PARTIAL_GROUPS_OR_1),
            (rem % (NUM_HEADS * PARTIAL_GROUPS_OR_1)) / PARTIAL_GROUPS_OR_1,
            FULL_GROUPS + rem % PARTIAL_GROUPS_OR_1,
            d};
    }

    static void assign(
        uint32_t core_index,
        uint32_t num_cores,
        uint32_t& f_start,
        uint32_t& f_count,
        uint32_t& p_start,
        uint32_t& p_count) {
        const uint32_t base_f = NUM_FULL_UNITS / num_cores;
        const uint32_t rem_f = NUM_FULL_UNITS % num_cores;
        f_start = core_index * base_f + (core_index < rem_f ? core_index : rem_f);
        f_count = base_f + (core_index < rem_f ? 1u : 0u);

        const uint32_t light_cores = num_cores - rem_f;
        if (NUM_PARTIAL_UNITS > 0 && rem_f > 0 && light_cores > 0 && NUM_PARTIAL_UNITS <= light_cores * 2u) {
            if (core_index < rem_f) {
                p_start = 0;
                p_count = 0;
            } else {
                const uint32_t li = core_index - rem_f;
                const uint32_t base_p = NUM_PARTIAL_UNITS / light_cores;
                const uint32_t rem_p = NUM_PARTIAL_UNITS % light_cores;
                p_start = li * base_p + (li < rem_p ? li : rem_p);
                p_count = base_p + (li < rem_p ? 1u : 0u);
            }
        } else {
            const uint32_t r = (core_index >= rem_f) ? (core_index - rem_f) : (core_index + num_cores - rem_f);
            const uint32_t base_p = NUM_PARTIAL_UNITS / num_cores;
            const uint32_t rem_p = NUM_PARTIAL_UNITS % num_cores;
            p_start = r * base_p + (r < rem_p ? r : rem_p);
            p_count = base_p + (r < rem_p ? 1u : 0u);
        }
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
    constexpr uint32_t PACK_KVC = get_compile_time_arg_val(10);

    constexpr auto q_out_args = TensorAccessorArgs<11>();
    constexpr auto k_out_args = TensorAccessorArgs<q_out_args.next_compile_time_args_offset()>();
    constexpr auto v_out_args = TensorAccessorArgs<k_out_args.next_compile_time_args_offset()>();

    constexpr uint32_t NUM_CORES = GRID_X * GRID_Y;
    using Layout = PoolLayout<NUM_HEADS, SHARD_ROW_TILES, SHARD_BLOCK_TILES, HEAD_DIM_TILES>;
    static_assert(Layout::NUM_UNITS == NUM_UNITS, "host unit count must match the kernel layout");

    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    uint32_t f_start = 0, f_count = 0, p_start = 0, p_count = 0;
    Layout::assign(core_index, NUM_CORES, f_start, f_count, p_start, p_count);
    if (f_count + p_count == 0) {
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

    auto write_unit = [&](const PoolUnit& coords) {
        const bool use_q_cb = (KV_DIFF_DTYPE != 0) && (coords.tensor == 0);
        CircularBuffer& out_cb = use_q_cb ? out_q_cb : out_kv_cb;
        const uint32_t tile_bytes = use_q_cb ? q_tile_bytes : kv_tile_bytes;

        out_cb.wait_front(1);
        const uint32_t out_head = (PACK_KVC != 0 && coords.tensor == 2) ? (NUM_HEADS + coords.head) : coords.head;
        const uint32_t page_id = (out_head * SHARD_BLOCK_TILES + coords.group) * HEAD_DIM_TILES + coords.dim_tile;
        if (coords.tensor == 0) {
            noc.async_write(out_cb, q_out, tile_bytes, {.offset_bytes = 0}, {.page_id = page_id});
        } else if (coords.tensor == 1 || PACK_KVC != 0) {
            noc.async_write(out_cb, k_out, tile_bytes, {.offset_bytes = 0}, {.page_id = page_id});
        } else {
            noc.async_write(out_cb, v_out, tile_bytes, {.offset_bytes = 0}, {.page_id = page_id});
        }
        noc.async_write_barrier();
        out_cb.pop_front(1);
    };

    for (uint32_t u = f_start; u < f_start + f_count; ++u) {
        write_unit(Layout::decode_full(u));
    }
    for (uint32_t u = p_start; u < p_start + p_count; ++u) {
        write_unit(Layout::decode_partial(u));
    }
}
