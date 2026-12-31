// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This core's tiles of the residual, unless they are here already, half of its update, the norm's weight, then the
// gathered sums of squares, which the forwarder writes here.
//
// Compile-time args: 0 semaphore "gathered", 1 read the residual, 2.. accessors of the residual, the update and the
// weight.
// Common runtime args: 0-2 their addresses. Runtime args: 0 first tile, 1 first tile of the weight.

#include "api/dataflow/dataflow_api.h"
#include "read_half.hpp"

using namespace residual_norm;

void kernel_main() {
    constexpr uint32_t GATHERED = get_compile_time_arg_val(0);
    constexpr bool READ_RESIDUAL = get_compile_time_arg_val(1) != 0;
    constexpr auto residual_args = TensorAccessorArgs<2>();
    constexpr auto update_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto weight_args = TensorAccessorArgs<update_args.next_compile_time_args_offset()>();
    const auto residual = TensorAccessor(residual_args, get_common_arg_val<uint32_t>(0));
    const auto update = TensorAccessor(update_args, get_common_arg_val<uint32_t>(1));
    const auto weight = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t first_weight = get_arg_val<uint32_t>(1);

    if constexpr (READ_RESIDUAL) {
        const uint32_t bytes = get_tile_size(CB_RESIDUAL);
        for (uint32_t i = 0; i < TILES; ++i) {
            noc_async_read(residual.get_noc_addr(first + i), get_write_ptr(CB_RESIDUAL) + i * bytes, bytes);
        }
    }
    read_half(CB_UPDATE, 0, update, first);
    cb_push_back(CB_RESIDUAL, TILES);

    // The weight is line 0 of its tiles, in the two upper faces. Tile t's go to line t of one tile.
    constexpr uint32_t FACE = 512, LINE = 32;
    const uint32_t pages = get_write_ptr(CB_WEIGHT_PAGE);
    for (uint32_t t = 0; t < TILES; ++t) {
        noc_async_read(weight.get_noc_addr(first_weight + t), pages + t * 2 * FACE, FACE + LINE);
    }
    noc_async_read_barrier();
    cb_reserve_back(CB_WEIGHT, 1);
    const uint32_t lines = get_write_ptr(CB_WEIGHT);
    for (uint32_t t = 0; t < TILES; ++t) {
        for (uint32_t face = 0; face < 2; ++face) {
            auto* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pages + t * 2 * FACE + face * FACE);
            auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lines + face * FACE + t * LINE);
#pragma GCC unroll 8
            for (uint32_t i = 0; i < LINE / 4; ++i) {
                to[i] = from[i];
            }
        }
    }
    cb_push_back(CB_WEIGHT, 1);

    cb_reserve_back(CB_GATHERED, CHIPS * CHIP_TILES);
    auto* gathered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(GATHERED));
    noc_semaphore_wait(gathered, 1);
    noc_semaphore_set(gathered, 0);  // a trace replay does not initialize it again
    cb_push_back(CB_GATHERED, CHIPS * CHIP_TILES);
}
