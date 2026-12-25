// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of tilize_pieces: tile rows [start, start + count) of a row-major matrix stored as equal pieces, one page
// per row. Piece i holds rows [i * R, (i + 1) * R); all pieces share one accessor and differ in their address.
// Compile-time args: tiles per row, row bytes, R, TensorAccessorArgs(piece)
// Runtime args: count, start, address of every piece

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<3>();
    constexpr uint32_t cb = tt::CBIndex::c_0;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);

    for (uint32_t t = start; t < start + count; ++t) {
        const uint32_t row = t * 32;
        const auto piece = TensorAccessor(args, get_arg_val<uint32_t>(2 + row / R));
        const uint32_t first = row % R;
        cb_reserve_back(cb, Wt);
        uint32_t dst = get_write_ptr(cb);
        for (uint32_t r = 0; r < 32; ++r) {
            noc_async_read(piece.get_noc_addr(first + r), dst, row_bytes);
            dst += row_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb, Wt);
    }
}
