// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows shared core j, writer (BRISC): the hidden rows, the rows' sigmoid gates spread over a score tile, the
// partial tiles to the reducers' landing slot j. Compile-time args: 0 rows, then TensorAccessorArgs hidden. Common
// runtime args: 0 hidden address, 1 started (front) count address, 2-3 the leader's NoC (x, y), 4.. the rectangle's.
#include "expert_rows.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto hidden_args = TensorAccessorArgs<1>();
    const auto hidden = TensorAccessor(hidden_args, get_common_arg_val<uint32_t>(0));
    const uint32_t j = get_absolute_logical_x();
    noc_semaphore_inc(core_addr(2, 0, get_common_arg_val<uint32_t>(1)), 1);
    cb_reserve_back(CB_X, K_TILES);
    if constexpr (!staged) {
        read_hidden(hidden, rows, get_write_ptr(CB_X), 0, K_TILES, 16 * j);
        noc_async_read_barrier();
    }
    cb_push_back(CB_X, K_TILES);
    cb_wait_front(CB_SIG, 1);
    invalidate_l1_cache();
    cb_reserve_back(CB_SCORE, 1);
    for (uint32_t r = 0; r < rows; ++r) {
        fill_row(
            get_write_ptr(CB_SCORE),
            r,
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(CB_SIG) + r * ROW_BF16));
    }
    fence();
    cb_push_back(CB_SCORE, 1);
    cb_wait_front(CB_DONE, 1);
    noc_semaphore_wait_min(flag(SEM_ROUTE), 1);  // the rectangle has started
    send_partials(get_read_ptr(CB_PART), get_write_ptr(CB_LAND), j, 4, 16 * j);
    noc_async_atomic_barrier();
}
