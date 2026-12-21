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
constexpr auto input_args = TensorAccessorArgs<15>();
constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();

constexpr uint32_t segments_per_page = (out_w + segment - 1) / segment;

// Output page, first column and column count of work unit u.
struct Unit {
    uint32_t page;
    uint32_t col;
    uint32_t len;
};

FORCE_INLINE Unit unit_at(uint32_t u) {
    const uint32_t page = u / segments_per_page;
    const uint32_t col = (u - page * segments_per_page) * segment;
    const uint32_t len = out_w - col < segment ? out_w - col : segment;
    return {page, col, len};
}

}  // namespace isunique
