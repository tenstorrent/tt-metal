// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids assembly of the next pass: lane u's block [t'_u, d_u1 .. d_uk] in the token row tile and at the end of the
// pass row (behind the readback), its drafts [d_u1 .. d_uk, -1] in the draft lanes, -1 past the lanes in all three.
// Compile-time args: 0 lanes, 1 rows, 2 readback words, 3 step rows, then TensorAccessorArgs readback, step row (one
// layout
//   for all), pass row, token tile, draft lanes. Runtime args: those addresses, the step rows' last.
#include "lane_ids.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t readback_words = get_compile_time_arg_val(2), steps = get_compile_time_arg_val(3);
    static_assert(steps + 2 == rows, "a block is the next token, the first draft and one draft per step");
    constexpr auto readback_args = TensorAccessorArgs<4>();
    constexpr auto step_args = TensorAccessorArgs<readback_args.next_compile_time_args_offset()>();
    constexpr auto pass_args = TensorAccessorArgs<step_args.next_compile_time_args_offset()>();
    constexpr auto token_args = TensorAccessorArgs<pass_args.next_compile_time_args_offset()>();
    constexpr auto drafts_args = TensorAccessorArgs<token_args.next_compile_time_args_offset()>();
    constexpr uint32_t pass_bytes = (readback_words + 32) * 4, minus_one = 0xBF800000;
    const uint32_t pass = get_write_ptr(0), step_rows = pass + (pass_bytes + 63) / 64 * 64;
    const uint32_t tokens = step_rows + steps * ROW_BYTES, drafts = tokens + ROW_BYTES;
    noc_async_read(
        TensorAccessor(readback_args, get_arg_val<uint32_t>(0)).get_noc_addr(0),
        pass,
        (readback_words * 4 + 63) / 64 * 64);
    for (uint32_t i = 0; i < steps; ++i) {
        noc_async_read(
            TensorAccessor(step_args, get_arg_val<uint32_t>(4 + i)).get_noc_addr(0),
            step_rows + i * ROW_BYTES,
            ROW_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < 32; ++r) {
        words(tokens)[r] = words(drafts)[r] = minus_one;
    }
    for (uint32_t u = 0; u < lanes; ++u) {
        uint32_t* block = words(tokens) + u * rows;
        block[0] = words(pass)[lanes + u];
        block[1] = words(pass)[2 * lanes + u];
        for (uint32_t i = 0; i < steps; ++i) {
            block[2 + i] = words(step_rows + i * ROW_BYTES)[u];
        }
        for (uint32_t j = 1; j < rows; ++j) {
            words(drafts)[u * rows + j - 1] = block[j];
        }
    }
    for (uint32_t r = 0; r < 32; ++r) {
        words(pass)[readback_words + r] = words(tokens)[r];
    }
    fence();
    settle(pass + (readback_words + 31) * 4);
    const auto token_tile = TensorAccessor(token_args, get_arg_val<uint32_t>(2));
    noc_async_write(pass, TensorAccessor(pass_args, get_arg_val<uint32_t>(1)).get_noc_addr(0), pass_bytes);
    noc_async_write(tokens, token_tile.get_noc_addr(0), ROW_BYTES / 2);
    noc_async_write(tokens + ROW_BYTES / 2, token_tile.get_noc_addr(0, FACE_FP32), ROW_BYTES / 2);
    noc_async_write(drafts, TensorAccessor(drafts_args, get_arg_val<uint32_t>(3)).get_noc_addr(0), ROW_BYTES);
    noc_async_write_barrier();
}
