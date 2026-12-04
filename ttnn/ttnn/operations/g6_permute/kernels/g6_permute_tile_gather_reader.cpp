// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_permute generic regime tile_gather, reader: load_block.
// TILE tensors whose last two output dims (a, b) are not the input's (H, W) in place. A block is a
// group of up to 32 output tiles; this kernel stages the input it needs:
//   kind 2 (tile_transpose, a = W, b = H): the one input tile.
//   kind 3 (tile_rows, one of a, b is an input batch dim e): n1 <= 32 whole tiles, ITS_e apart.
//   kind 4 (tile_elements, a and b both input batch dims): one tile row hh of n1 x n2 tiles, as two
//          16-element face rows each, into staging rows of 128 B (row i * 32 + j): face row 0 at byte
//          shift, face row 1 at 64 + shift, shift = the source offset mod 64, so local and remote
//          addresses agree mod 64 (Blackhole DRAM reads) for 2- and 4-byte elements alike.
// Accumulators: 0 input tile base, 1 output tile base, 2 output row start, 3 output col start,
//               4 start along the output batch dim the block spans, 5 input row h (kind 4), 6 h mod 32.
// Raw dataflow: no kernel_lib helper stages strided tiles or face rows.

#include "api/dataflow/dataflow_api.h"
#include "g6_permute_generic_common.hpp"

using namespace g6_permute_generic;

constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
constexpr uint32_t kind = get_compile_time_arg_val(1);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
constexpr uint32_t elem_bytes = get_compile_time_arg_val(3);
constexpr uint32_t stride_1 = get_compile_time_arg_val(4);  // input tiles between staged tiles (dim e or a)
constexpr uint32_t extent_1 = get_compile_time_arg_val(5);  // logical size of that dim
constexpr uint32_t start_1_acc = get_compile_time_arg_val(6);
constexpr uint32_t stride_2 = get_compile_time_arg_val(7);  // kind 4: input tiles between j (dim b)
constexpr uint32_t extent_2 = get_compile_time_arg_val(8);
constexpr uint32_t rows_h = get_compile_time_arg_val(9);  // kind 4: logical input H
constexpr uint32_t row_stage_bytes = get_compile_time_arg_val(10);
constexpr uint32_t in_aligned_page_bytes = get_compile_time_arg_val(11);
constexpr auto input_args = TensorAccessorArgs<12>();

void kernel_main() {
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    uint32_t remaining = get_arg_val<uint32_t>(1);
    Odometer odo;
    odo.load();
    const auto input = TensorAccessor(input_args, input_addr, in_aligned_page_bytes);

    for (; remaining > 0; --remaining) {
        if constexpr (kind == 4) {
            if (odo.acc[5] >= rows_h) {  // h in the last row tile's padding: no output tiles
                odo.advance();
                continue;
            }
        }
        cb_reserve_back(cb_stage, 1);
        const uint32_t stage = align64(get_write_ptr(cb_stage));
        if constexpr (kind == 2) {
            noc_async_read(input.get_noc_addr(odo.acc[0]), stage, tile_bytes);
        } else if constexpr (kind == 3) {
            const uint32_t n1 = min_u32(32, extent_1 - odo.acc[start_1_acc]);
            uint32_t slot = stage;
            uint32_t tile = odo.acc[0];
            for (uint32_t i = 0; i < n1; ++i) {
                noc_async_read(input.get_noc_addr(tile), slot, tile_bytes);
                slot += tile_bytes;
                tile += stride_1;
            }
        } else {
            constexpr uint32_t chunk_bytes = 16 * elem_bytes;
            const uint32_t n1 = min_u32(32, extent_1 - odo.acc[2]);
            const uint32_t n2 = min_u32(32, extent_2 - odo.acc[3]);
            const uint32_t src_off = tile_row_off(odo.acc[6]) * elem_bytes;
            const uint32_t shift = src_off & 63u;
            for (uint32_t i = 0; i < n1; ++i) {
                uint32_t tile = odo.acc[0] + i * stride_1;
                uint32_t row = stage + i * 32 * row_stage_bytes + shift;
                for (uint32_t j = 0; j < n2; ++j) {
                    const uint64_t src = input.get_noc_addr(tile, src_off);
                    noc_async_read(src, row, chunk_bytes);
                    noc_async_read(src + 256 * elem_bytes, row + 64, chunk_bytes);
                    row += row_stage_bytes;
                    tile += stride_2;
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_stage, 1);
        odo.advance();
    }
}
