// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// row_linear, reader: the low half of K of the core's weight columns, and faces 0 and 1 of every activation tile.
// Compile-time args: row_linear.h's four, then TensorAccessorArgs activation. Runtime args: row_linear.h's three, 3 the
// core's number (where it starts among the activation tiles), 4 activation address.
#include "row_linear.h"

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0), activation_trid = 15;
    constexpr auto args = TensorAccessorArgs<4>();
    const auto activation = TensorAccessor(args, get_arg_val<uint32_t>(4));
    cb_reserve_back(CB_X, k_tiles);
    const uint32_t x = get_write_ptr(CB_X);
    const WeightHalf low{CB_LOW, 0};
    low.issue();
    noc_async_read_set_trid(activation_trid);
    for (uint32_t i = 0, t = get_arg_val<uint32_t>(3) % k_tiles; i < k_tiles; ++i, t = t + 1 == k_tiles ? 0 : t + 1) {
        noc_async_read(activation.get_noc_addr(t), x + t * HALF_BYTES, HALF_BYTES);
        if (i % ACTIVATION_BATCH == ACTIVATION_BATCH - 1) {
            noc_async_read_barrier_with_trid(activation_trid);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier_with_trid(activation_trid);
    cb_push_back(CB_X, k_tiles);
    low.land();
    noc_async_read_barrier();
}
