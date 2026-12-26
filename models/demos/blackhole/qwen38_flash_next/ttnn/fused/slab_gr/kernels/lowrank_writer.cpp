// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR low rank, writer: a rank tile per unit; the injection unit writes the zero tiles up to the up projection's K and
// its branch columns as one coefficient tile per branch (column 0) at page b * tile_rows + t.
#include "streams.h"
void kernel_main() {
    const uint32_t rank_addr = get_arg_val<uint32_t>(0), inject_addr = get_arg_val<uint32_t>(1),
                   first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr uint32_t width = get_named_compile_time_arg_val("width"), used = get_named_compile_time_arg_val("used"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       branches = get_named_compile_time_arg_val("branches");
    constexpr auto rank_args = TensorAccessorArgs<0>();
    constexpr auto inject_args = TensorAccessorArgs<rank_args.next_compile_time_args_offset()>();
    const auto rank = TensorAccessor(rank_args, rank_addr);
    const auto inject = TensorAccessor(inject_args, inject_addr);
    constexpr uint32_t cb_scratch = 1, tile_bytes = 2048;
    cb_reserve_back(cb_scratch, branches + 1);
    const uint32_t scratch = get_write_ptr(cb_scratch), zero = scratch + branches * tile_bytes;
    for (uint32_t i = 0; i < (branches + 1) * tile_bytes / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[i] = 0;
    }
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t t = u / used, column = u % used;
        if (column + 1 < used) {
            write_front(rank, 16, t * width + column, 1);
            continue;
        }
        for (uint32_t c = used - 1; c < width; ++c) {
            noc_async_write(zero, rank.get_noc_addr(t * width + c), tile_bytes);
        }
        cb_wait_front(17, 1);
        const auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(17));
        for (uint32_t b = 0; b < branches; ++b) {
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + b * tile_bytes);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t row = (r < 16 ? 0 : 512) + (r & 15) * 16;
                dst[row] = src[row + b];
            }
            noc_async_write(scratch + b * tile_bytes, inject.get_noc_addr(b * tile_rows + t), tile_bytes);
        }
        noc_async_write_barrier();  // the scratch tiles are rewritten for the next row tile
        cb_pop_front(17, 1);
    }
    noc_async_write_barrier();
}
