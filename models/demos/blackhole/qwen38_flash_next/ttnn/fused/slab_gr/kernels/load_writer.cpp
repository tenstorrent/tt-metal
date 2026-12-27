// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR load, writer: the ones column for the row sums, then the slice's sums of a row tile (column 0) into column 4 s of
// the row tile's one statistics tile, which the eight slices fill.
#include "streams.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2), self = get_arg_val<uint32_t>(3);
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    constexpr uint32_t cb_ones = 1, cb_out = 16;
    cb_reserve_back(cb_ones, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_ones));
    for (uint32_t i = 0; i < 1024; ++i) {
        p[i] = (i < 256 || (i >= 512 && i < 768)) && (i & 15) == 0 ? 0x3F80 : 0;  // bf16 1.0 in column 0
    }
    cb_push_back(cb_ones, 1);
    const uint32_t place = self / 4 * 1024 + self % 4 * 16;  // fp32: a face is 1024 bytes, four columns are 16
    for (uint32_t t = first; t < first + count; ++t) {
        cb_wait_front(cb_out, 1);
        const uint32_t src = get_read_ptr(cb_out);
        const uint64_t page = out.get_noc_addr(t);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row = (r >> 4) * 2048 + (r & 15) * 64;
            noc_async_write(src + row, page + row + place, 16);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
