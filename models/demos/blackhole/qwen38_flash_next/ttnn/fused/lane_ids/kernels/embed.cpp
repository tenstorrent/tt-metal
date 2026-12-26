// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids embed: row r < rows of the output tile row is the embedding row of id r, the other rows zeros. Each core
// makes a run of the output's tiles from the same columns of the table's rows. Compile-time args: 0 rows, 1 the ids are
// row 0 of a tile (else a ROW_MAJOR row), 2 tiles of a core, 3 copies of the tile row, 4 its tiles, then
// TensorAccessorArgs ids (fp32), table (bf16 ROW_MAJOR, a page a token), out. Runtime args: those three addresses, 3
// first tile.
#include "../../kernels/settle.h"
#include "lane_ids.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), tiles = get_compile_time_arg_val(2);
    constexpr bool tiled = get_compile_time_arg_val(1) != 0;
    constexpr auto ids_args = TensorAccessorArgs<5>();
    constexpr uint32_t copies = get_compile_time_arg_val(3), width = get_compile_time_arg_val(4);
    constexpr auto table_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr uint32_t half = 32, piece = tiles * 2 * half,
                       tile_bytes = 4 * FACE_BF16;  // a face's row; a core's columns
    const uint32_t ids = get_write_ptr(0), staged = ids + ROW_BYTES, page = staged + rows * piece;
    const auto id_row = TensorAccessor(ids_args, get_arg_val<uint32_t>(0));
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(3);
    noc_async_read(id_row.get_noc_addr(0), ids, ROW_BYTES / 2);
    noc_async_read(id_row.get_noc_addr(0, tiled ? FACE_FP32 : ROW_BYTES / 2), ids + ROW_BYTES / 2, ROW_BYTES / 2);
    for (uint32_t done = 0; done < tiles * tile_bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), page + done, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read(table.get_noc_addr(int_of(words(ids)[r]), first * 2 * half), staged + r * piece, piece);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t* from = words(staged + r * piece + t * 2 * half);
            volatile tt_l1_ptr uint32_t* to =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page + t * tile_bytes + r * half);
#pragma GCC unroll 8
            for (uint32_t w = 0; w < half / 4; ++w) {
                to[w] = from[w];
                to[FACE_BF16 / 4 + w] = from[half / 4 + w];
            }
        }
    }
    settle(page + (tiles - 1) * tile_bytes + (rows - 1) * half + FACE_BF16 + half - 4);
    for (uint32_t c = 0; c < copies; ++c) {
        for (uint32_t t = 0; t < tiles; ++t) {
            noc_async_write(page + t * tile_bytes, out.get_noc_addr(c * width + first + t), tile_bytes);
        }
    }
    noc_async_write_barrier();
}
