// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/alignment.h"
#include "api/dataflow/dataflow_api.h"

namespace isunique {

constexpr uint32_t cb_chunk_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_chunk_b = get_compile_time_arg_val(1);
constexpr uint32_t cb_staging = get_compile_time_arg_val(2);
constexpr uint32_t cb_output = get_compile_time_arg_val(3);
constexpr bool row_mode = get_compile_time_arg_val(4) != 0;
constexpr uint32_t k = get_compile_time_arg_val(5);
constexpr uint32_t in_w = get_compile_time_arg_val(6);
constexpr uint32_t m = get_compile_time_arg_val(7);
constexpr uint32_t out_w = get_compile_time_arg_val(8);
constexpr uint32_t segment = get_compile_time_arg_val(9);
constexpr uint32_t chunk = get_compile_time_arg_val(10);
constexpr uint32_t block_stride = get_compile_time_arg_val(11);
constexpr uint32_t align_bytes = get_compile_time_arg_val(12);
constexpr uint32_t in_page_w = get_compile_time_arg_val(13);
constexpr uint32_t in_pages_per_row = get_compile_time_arg_val(14);
constexpr uint32_t out_page_w = get_compile_time_arg_val(15);
constexpr uint32_t out_pages_per_row = get_compile_time_arg_val(16);
constexpr auto input_args = TensorAccessorArgs<17>();
constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();

constexpr uint32_t segments_per_page = (out_page_w + segment - 1) / segment;
constexpr uint32_t units_per_row = out_pages_per_row * segments_per_page;

// Work unit u covers len flags of output row `row` from column `col`, all inside output page `page` from column
// `offset` of that page. len is 0 for a segment that lies wholly in the padding of a sharded output.
struct Unit {
    uint32_t row;
    uint32_t col;
    uint32_t page;
    uint32_t offset;
    uint32_t len;
};

FORCE_INLINE Unit unit_at(uint32_t u) {
    const uint32_t row = u / units_per_row;
    const uint32_t in_row = u - row * units_per_row;
    const uint32_t page_in_row = in_row / segments_per_page;
    const uint32_t offset = (in_row - page_in_row * segments_per_page) * segment;
    const uint32_t col = page_in_row * out_page_w + offset;
    uint32_t len = out_page_w - offset < segment ? out_page_w - offset : segment;
    if (col >= out_w) {
        len = 0;
    } else if (out_w - col < len) {
        len = out_w - col;
    }
    return {row, col, row * out_pages_per_row + page_in_row, offset, len};
}

}  // namespace isunique
