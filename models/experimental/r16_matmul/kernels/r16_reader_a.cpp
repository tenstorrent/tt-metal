// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// R16 matmul A-strip mover. Strip layout and chunks: R16AStrip.
// It also reads its share of a B strip that the core's B mover sends without owning it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "r16_strip.hpp"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t semaphore_id = get_compile_time_arg_val(1);
    constexpr uint32_t kt_dim = get_compile_time_arg_val(2);
    static constexpr R16AStrip a_strip{
        .kt_dim = kt_dim,
        .row_blocks = get_compile_time_arg_val(3),
        .g_dim = get_compile_time_arg_val(4),
        .chunk_kt = get_compile_time_arg_val(5),
    };
    // Relay mode: the strip is passed core to core along the row. See r16_strip.hpp.
    constexpr bool relay = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t cb_b = get_compile_time_arg_val(7);
    constexpr uint32_t a_read_semaphore_id = get_compile_time_arg_val(8);
    constexpr uint32_t b_read_semaphore_id = get_compile_time_arg_val(9);
    static constexpr R16BStrip b_strip{
        .kt_dim = kt_dim,
        .col_blocks = get_compile_time_arg_val(10),
        .c_dim = get_compile_time_arg_val(11),
        .chunk_kt = get_compile_time_arg_val(12),
        .n_cols = get_compile_time_arg_val(13),
    };
    constexpr bool a_from_tensor = get_compile_time_arg_val(14) != 0;
    constexpr bool b_from_tensor = get_compile_time_arg_val(15) != 0;
    constexpr auto a_args = TensorAccessorArgs<16>();
    constexpr auto b_args = TensorAccessorArgs<decltype(a_args)::next_compile_time_args_offset()>();
    constexpr R16StripShape shape = a_strip.shape(cb_a, semaphore_id);

    const R16StripArgs args(0);
    if constexpr (relay) {
        r16_chain_strip(args, shape, [](uint32_t chunk, uint32_t piece) { return a_strip.piece_offset(chunk, piece); });
    } else {
        r16_move_and_read<a_from_tensor, b_from_tensor, a_strip, b_strip>(
            args,
            R16StripArgs::COUNT,
            a_args,
            shape,
            a_read_semaphore_id,
            b_args,
            b_strip.shape(cb_b, b_read_semaphore_id),
            b_from_tensor ? get_arg_val<uint32_t>(R16StripArgs::COUNT + R16ReadArgs::COUNT) : 0);
    }
}
