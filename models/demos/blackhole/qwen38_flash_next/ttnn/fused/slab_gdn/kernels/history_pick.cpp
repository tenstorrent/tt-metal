// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The next FIR history: rows n - 3 .. n - 1 of the projection's columns as rows 0 .. 2 of a zero tile, n = the real
// rows (the ones of the row mask, which come first).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t projected_addr = get_arg_val<uint32_t>(0), mask_addr = get_arg_val<uint32_t>(1),
                   history_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   end = get_arg_val<uint32_t>(4);
    constexpr uint32_t width = get_named_compile_time_arg_val("width"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       rows = get_named_compile_time_arg_val("history_rows");
    constexpr uint32_t FACE = 512, FACE_ROW = 32;
    constexpr auto projected_args = TensorAccessorArgs<0>();
    constexpr auto mask_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto history_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);
    const auto history = TensorAccessor(history_args, history_addr);
    const uint32_t mask_l1 = get_write_ptr(3), tile = get_write_ptr(4);
    auto* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);
    uint32_t t = tile_rows - 1;
    while (true) {  // the last tile row with a real row
        noc_async_read(mask.get_noc_addr(t), mask_l1, 4096);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (m[0] != 0 || t == 0) {
            break;
        }
        --t;
    }
    uint32_t last = 31;
    while (last > 0 && m[(last >> 4) * 512 + (last & 15) * 16] == 0) {
        --last;
    }
    const uint32_t start = t * 32 + last + 1 - rows, first_tile_row = start / 32, tile_count = (t - first_tile_row) + 1;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    for (uint32_t i = 0; i < 512; ++i) {
        words[i] = 0;
    }
    for (uint32_t c = first; c < end; ++c) {
        for (uint32_t i = 0; i < tile_count; ++i) {
            noc_async_read(projected.get_noc_addr((first_tile_row + i) * width + c), tile + (1 + i) * 2048, 2048);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t row = start + i - first_tile_row * 32, r = row % 32;
            for (uint32_t f = 0; f < 2; ++f) {
                auto* src = words + (1 + row / 32) * 512 + (((r >> 4) * 2 + f) * FACE + (r & 15) * FACE_ROW) / 4;
                auto* dst = words + (f * FACE + i * FACE_ROW) / 4;
                for (uint32_t w = 0; w < FACE_ROW / 4; ++w) {
                    dst[w] = src[w];
                }
            }
        }
        noc_async_write(tile, history.get_noc_addr(c), 2048);
        noc_async_write_barrier();
    }
}
