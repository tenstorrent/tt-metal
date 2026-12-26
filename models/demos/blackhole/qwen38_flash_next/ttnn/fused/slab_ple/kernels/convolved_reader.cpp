// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Convolved rows, reader: per unit the residual and gated tiles, the normalized tile row and the one before it (the
// carried tail ahead of row 0); per branch the taps; once, the row shifts by 9, 6 and 3: tile 2 k (from the same tile
// row) and 2 k + 1 (from the one before).
#include "ple_common.h"
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(5), end = get_arg_val<uint32_t>(6);
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto gated_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto normalized_args = TensorAccessorArgs<gated_args.next_compile_time_args_offset()>();
    constexpr auto tail_args = TensorAccessorArgs<normalized_args.next_compile_time_args_offset()>();
    constexpr auto taps_args = TensorAccessorArgs<tail_args.next_compile_time_args_offset()>();
    const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(0));
    const auto gated = TensorAccessor(gated_args, get_arg_val<uint32_t>(1));
    const auto normalized = TensorAccessor(normalized_args, get_arg_val<uint32_t>(2));
    const auto tail = TensorAccessor(tail_args, get_arg_val<uint32_t>(3));
    const auto tap_rows = TensorAccessor(taps_args, get_arg_val<uint32_t>(4));
    const Selectors shift(5, 2 * (taps - 1));
    for (uint32_t k = 0; k + 1 < taps; ++k) {
        const uint32_t lag = 3 * (taps - 1 - k);
        for (uint32_t r = 0; r < 32; ++r) {
            if (r >= lag) {
                shift.one(2 * k, r, r - lag);
            } else {
                shift.one(2 * k + 1, r, 32 - lag + r);
            }
        }
    }
    cb_push_back(5, 2 * (taps - 1));
    for (uint32_t u = first; u < end; ++u) {
        const uint32_t b = u / tile_rows, t = u % tile_rows;
        const bool branch = u == first || t == 0;
        if (branch) {
            cb_reserve_back(4, taps * hidden);
            uint32_t l1 = get_write_ptr(4);
            for (uint32_t k = 0; k < taps; ++k) {
                for (uint32_t h = 0; h < hidden; ++h, l1 += 2048) {
                    noc_async_read(tap_rows.get_noc_addr((k * branches + b) * hidden + h), l1, 2048);
                }
            }
        }
        fetch(residual, 0, u * hidden, hidden);
        fetch(gated, 1, u * hidden, hidden);
        fetch(normalized, 2, u * hidden, hidden);
        if (t == 0) {
            fetch(tail, 3, b * hidden, hidden);
        } else {
            fetch(normalized, 3, (u - 1) * hidden, hidden);
        }
        noc_async_read_barrier();
        if (branch) {
            cb_push_back(4, taps * hidden);
        }
        for (uint32_t cb = 0; cb < 4; ++cb) {
            cb_push_back(cb, hidden);
        }
    }
}
