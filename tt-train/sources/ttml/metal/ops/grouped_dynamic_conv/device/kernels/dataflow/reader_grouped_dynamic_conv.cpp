// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reads the grouped dynamic conv's inputs for each work unit of this core (see the compute kernel for what each mode
// consumes, in the same order). The constant tiles are read once and stay in their CB.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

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
constexpr uint32_t const_tiles = get_compile_time_arg_val(7);
constexpr auto const_args = TensorAccessorArgs<8>();
constexpr auto input_args = TensorAccessorArgs<const_args.next_compile_time_args_offset()>();
constexpr auto dynamic_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
constexpr auto base_args = TensorAccessorArgs<dynamic_args.next_compile_time_args_offset()>();
constexpr auto grad_args = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();

void kernel_main() {
    uint32_t a = 0;
    const uint32_t const_addr = get_arg_val<uint32_t>(a++);
    const uint32_t input_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dynamic_addr = get_arg_val<uint32_t>(a++);
    const uint32_t base_addr = get_arg_val<uint32_t>(a++);
    const uint32_t grad_addr = get_arg_val<uint32_t>(a++);
    const uint32_t num_units = get_arg_val<uint32_t>(a++);
    const uint32_t start = get_arg_val<uint32_t>(a++);

    const uint32_t tile_bytes = get_tile_size(cb_input);
    const auto consts = TensorAccessor(const_args, const_addr, tile_bytes);
    const auto input = TensorAccessor(input_args, input_addr, tile_bytes);
    const auto dynamic = TensorAccessor(dynamic_args, dynamic_addr, tile_bytes);
    const auto base = TensorAccessor(base_args, base_addr, tile_bytes);
    const auto grad = TensorAccessor(grad_args, grad_addr, tile_bytes);

    read_tiles_by_row(cb_const, consts, 0U, const_tiles, tile_bytes, const_tiles);

    auto read_kernel_inputs = [&](uint32_t r, uint32_t c) {
        // The dynamic kernel's tile of offset o for channel tile c's group tile, then the base kernel's tile c.
        cb_reserve_back(cb_dynamic, kernel_size);
        uint32_t l1 = get_write_ptr(cb_dynamic);
        for (uint32_t o = 0; o < kernel_size; ++o, l1 += tile_bytes) {
            noc_async_read_tile((r * kernel_size + o) * group_tiles + c / group, dynamic, l1);
        }
        noc_async_read_barrier();
        cb_push_back(cb_dynamic, kernel_size);
        read_one_tile(cb_base, base, c);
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
                read_one_tile(cb_input, input, r * channel_tiles + c);
                read_one_tile(cb_grad, grad, r * channel_tiles + c);
            }
        } else {
            const uint32_t c = u;
            for (uint32_t r = 0; r < row_tiles; ++r) {
                read_one_tile(cb_input, input, r * channel_tiles + c);
                read_one_tile(cb_grad, grad, r * channel_tiles + c);
            }
        }
    }
}
