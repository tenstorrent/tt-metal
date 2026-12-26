// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The PLE host rows (`rows` ROW_MAJOR bf16 pages of `tiles` x 32 values from value `first` x 32) -> the bf16 tiles
// `first` .. whose rows 0..rows-1 hold the rows and whose other rows are zero: ttnn.to_layout(TILE)'s zero-padded
// tilize, bit for bit. One RISC a core, one CB it owns alone. CB 0: tiles pages, then the rows staged after them (rows
// x tiles x 64 B, 64 B aligned). Compile-time args: 0 tiles, 1 rows (<= 16: faces 0 and 1), 2..
// TensorAccessorArgs(src), then TensorAccessorArgs(dst). Runtime args: 0 src address, 1 dst address, 2 the first tile.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb = 0;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t face_bytes = 512;
    constexpr uint32_t half_row_words = 8;      // 16 bf16 values
    constexpr uint32_t row_bytes = tiles * 64;  // 32 bf16 values per tile column
    constexpr uint32_t stage_pages = (rows * row_bytes + tile_bytes - 1) / tile_bytes + 1;
    static_assert(rows >= 1 && rows <= 16, "rows 0-15 of faces 0 and 1");
    static_assert(row_bytes % 64 == 0, "each staged row stays 64 B aligned");

    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0));
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1));

    const uint32_t first = get_arg_val<uint32_t>(2);
    cb_reserve_back(cb, tiles + stage_pages);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t staged = base + tiles * tile_bytes;

    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read(src.get_noc_addr(r, first * 64), staged + r * row_bytes, row_bytes);
    }
    const uint64_t zeros = get_noc_addr(my_x[0], my_y[0], MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < tiles * tile_bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, base + offset, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    for (uint32_t t = 0; t < tiles; ++t) {
        volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + t * tile_bytes);
        for (uint32_t r = 0; r < rows; ++r) {
            volatile tt_l1_ptr uint32_t* row_words =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staged + r * row_bytes);
            for (uint32_t w = 0; w < half_row_words; ++w) {
                tile[r * half_row_words + w] = row_words[t * 2 * half_row_words + w];
                tile[(face_bytes / 4) + r * half_row_words + w] =
                    row_words[t * 2 * half_row_words + half_row_words + w];
            }
        }
        noc_async_write(base + t * tile_bytes, dst.get_noc_addr(first + t, 0), tile_bytes);
    }
    noc_async_write_barrier();
}
