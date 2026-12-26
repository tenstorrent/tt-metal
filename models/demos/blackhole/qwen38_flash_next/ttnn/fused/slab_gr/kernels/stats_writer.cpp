// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR stats, writer: the ones column for the row sum, then one statistics tile per unit.
#include "streams.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    constexpr uint32_t cb_ones = 1;
    cb_reserve_back(cb_ones, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_ones));
    for (uint32_t i = 0; i < 1024; ++i) {
        p[i] = (i < 256 || (i >= 512 && i < 768)) && (i & 15) == 0 ? 0x3F80 : 0;  // bf16 1.0 in column 0
    }
    cb_push_back(cb_ones, 1);
    constexpr uint32_t tile_rows = get_named_compile_time_arg_val("tile_rows");
    for (uint32_t u = first; u < first + count;
         ++u) {  // row r of branch b's column 0 -> column 4 b of the row tile's one tile
        const uint32_t b = u / tile_rows, t = u % tile_rows;
        cb_wait_front(16, 1);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row = (r >> 4) * 2048 + (r & 15) * 64;
            noc_async_write(src + row, out.get_noc_addr(t, row + b * 16), 16);
        }
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
}
