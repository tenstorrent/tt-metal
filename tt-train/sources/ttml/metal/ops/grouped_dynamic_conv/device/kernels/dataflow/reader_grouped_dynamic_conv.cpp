// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Builds the grouped dynamic conv's constant tiles in L1, then reads its inputs for each work unit of this core (see
// the compute kernel for what each mode consumes, in the same order).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/grouped_dynamic_conv/device/grouped_dynamic_conv_layout.hpp"

constexpr uint32_t cb_const = tt::CBIndex::c_0;
constexpr uint32_t cb_input = tt::CBIndex::c_1;
constexpr uint32_t cb_dynamic = tt::CBIndex::c_2;
constexpr uint32_t cb_base = tt::CBIndex::c_3;
constexpr uint32_t cb_grad = tt::CBIndex::c_4;

constexpr uint32_t mode = get_compile_time_arg_val(0);  // 0 forward, 1 d input, 2 d dynamic, 3 d base
constexpr uint32_t row_tiles = get_compile_time_arg_val(1);
constexpr uint32_t channel_tiles = get_compile_time_arg_val(2);
constexpr uint32_t group_tiles = get_compile_time_arg_val(3);  // per offset, in the dynamic kernel's width
constexpr uint32_t kernel_size = get_compile_time_arg_val(4);
constexpr uint32_t group = get_compile_time_arg_val(5);  // channel tiles per group tile
constexpr uint32_t block_size = get_compile_time_arg_val(6);
constexpr uint32_t const_tiles = get_compile_time_arg_val(7);
constexpr uint32_t row_splits = get_compile_time_arg_val(8);
constexpr auto input_args = TensorAccessorArgs<9>();
constexpr auto dynamic_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
constexpr auto base_args = TensorAccessorArgs<dynamic_args.next_compile_time_args_offset()>();
constexpr auto grad_args = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();

constexpr ttml::metal::ops::grouped_dynamic_conv::ConstantsLayout L{kernel_size, group};
constexpr uint32_t kTile = 32U;

// The 0/1 tiles of grouped_dynamic_conv_layout.hpp, written into cb_const once per program.
void push_constants(uint32_t tile_bytes) {
    cb_reserve_back(cb_const, const_tiles);
    const uint32_t base = get_write_ptr(cb_const);
    fill_tile_zeros(base, const_tiles * tile_bytes);
    noc_async_read_barrier();
    auto set_one = [&](uint32_t tile, uint32_t i, uint32_t j) {
        reinterpret_cast<volatile tt_l1_ptr uint16_t *>(base + tile * tile_bytes)[get_tilized_idx(i, j)] =
            BF16_ONE_BITS;
    };
    for (uint32_t o = 1; o < kernel_size; ++o) {
        for (uint32_t i = 0; i < kTile; ++i) {
            if (i % block_size >= o) {
                set_one(L.shift_down(o), i, i - o);  // row i takes row i - o of its block
            }
            if (i % block_size + o < block_size) {
                set_one(L.shift_up(o), i, i + o);  // the transpose: row i takes row i + o
            }
        }
    }
    for (uint32_t j = 0; j < group; ++j) {
        for (uint32_t ch = 0; ch < kTile; ++ch) {
            set_one(L.expand(j), (kTile * j + ch) / group, ch);  // channel 32 j + ch is in this group
        }
    }
    for (uint32_t o = 0; o < kernel_size; ++o) {
        for (uint32_t i = 0; i < kTile; ++i) {
            set_one(L.select_row(o), i, o);
            set_one(L.sum_into_row(o), o, i);
        }
    }
    cb_push_back(cb_const, const_tiles);
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t input_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dynamic_addr = get_arg_val<uint32_t>(a++);
    const uint32_t base_addr = get_arg_val<uint32_t>(a++);
    const uint32_t grad_addr = get_arg_val<uint32_t>(a++);
    const uint32_t num_units = get_arg_val<uint32_t>(a++);
    const uint32_t start = get_arg_val<uint32_t>(a++);

    const uint32_t tile_bytes = get_tile_size(cb_const);
    const auto input = TensorAccessor(input_args, input_addr, tile_bytes);
    const auto dynamic = TensorAccessor(dynamic_args, dynamic_addr, tile_bytes);
    const auto base = TensorAccessor(base_args, base_addr, tile_bytes);
    const auto grad = TensorAccessor(grad_args, grad_addr, tile_bytes);

    push_constants(tile_bytes);

    auto read_kernel_inputs = [&](uint32_t r, uint32_t c) {
        // The dynamic kernel's tile of offset o for channel tile c's group tile, then the base kernel's tile c.
        cb_reserve_back(cb_dynamic, kernel_size);
        cb_reserve_back(cb_base, 1U);
        uint32_t l1 = get_write_ptr(cb_dynamic);
        for (uint32_t o = 0; o < kernel_size; ++o, l1 += tile_bytes) {
            noc_async_read_tile((r * kernel_size + o) * group_tiles + c / group, dynamic, l1);
        }
        noc_async_read_tile(c, base, get_write_ptr(cb_base));
        noc_async_read_barrier();
        cb_push_back(cb_dynamic, kernel_size);
        cb_push_back(cb_base, 1U);
    };
    // Input and grad_output tile `tile`, under one barrier.
    auto read_input_and_grad = [&](uint32_t tile) {
        cb_reserve_back(cb_input, 1U);
        cb_reserve_back(cb_grad, 1U);
        noc_async_read_tile(tile, input, get_write_ptr(cb_input));
        noc_async_read_tile(tile, grad, get_write_ptr(cb_grad));
        noc_async_read_barrier();
        cb_push_back(cb_input, 1U);
        cb_push_back(cb_grad, 1U);
    };

    for (uint32_t u = start; u < start + num_units; ++u) {
        if constexpr (mode == 0U || mode == 1U) {
            const uint32_t r = u / channel_tiles, c = u % channel_tiles;
            if constexpr (mode == 0U) {
                read_one_tile(cb_input, input, r * channel_tiles + c);
            } else {
                read_one_tile(cb_grad, grad, r * channel_tiles + c);
            }
            read_kernel_inputs(r, c);
        } else if constexpr (mode == 2U) {
            const uint32_t r = u / group_tiles, gt = u % group_tiles;
            const uint32_t c_end = (gt + 1U) * group < channel_tiles ? (gt + 1U) * group : channel_tiles;
            for (uint32_t c = gt * group; c < c_end; ++c) {
                read_input_and_grad(r * channel_tiles + c);
            }
        } else {
            // Unit u is channel tile u % channel_tiles over the row tiles of split u / channel_tiles.
            constexpr uint32_t per_split =
                ttml::metal::ops::grouped_dynamic_conv::rows_per_split(row_tiles, row_splits);
            const uint32_t c = u % channel_tiles, r0 = u / channel_tiles * per_split;
            const uint32_t r1 = r0 + per_split < row_tiles ? r0 + per_split : row_tiles;
            for (uint32_t r = r0; r < r1; ++r) {
                read_input_and_grad(r * channel_tiles + c);
            }
        }
    }
}
