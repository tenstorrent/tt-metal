// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The history tiles' first rows as ROW_MAJOR pages (page r = row r).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t history_addr = get_arg_val<uint32_t>(0), out_addr = get_arg_val<uint32_t>(1),
                   first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr uint32_t rows = get_named_compile_time_arg_val("history_rows");
    constexpr uint32_t TILE = 2048, FACE = 512, FACE_ROW = 32, ROW = 64;
    constexpr auto history_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    const auto history = TensorAccessor(history_args, history_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tiles = get_write_ptr(0), lines = tiles + count * TILE;
    for (uint32_t c = 0; c < count; ++c) {
        noc_async_read(history.get_noc_addr(first + c), tiles + c * TILE, 2 * FACE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < count; ++c) {
            for (uint32_t f = 0; f < 2; ++f) {
                auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles + c * TILE + f * FACE + r * FACE_ROW);
                auto* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lines + r * count * ROW + c * ROW + f * FACE_ROW);
                for (uint32_t i = 0; i < FACE_ROW / 4; ++i) {
                    dst[i] = src[i];
                }
            }
        }
        noc_async_write(lines + r * count * ROW, out.get_noc_addr(r, first * ROW), count * ROW);
    }
    noc_async_write_barrier();
}
