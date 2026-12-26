// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// predict.h, reader (NCRISC): the guess page, the hidden rows out of this core's stage before the program's hub writes
// there again (the hub counts this core's arrival first), then this core's router columns.  Compile-time args: 0 bytes
// of a router tile, then TensorAccessorArgs guess.  Common runtime args: 0 guess page, 1 router address, 2 stage, 3-4
// the hub's NoC (x, y), 5 its arrivals' count, 6.. the router's 64 pieces as expert_reader.cpp's.  Runtime args: 0
// core. Define PREDICT_HELD: the columns are in CB_RW already (hold_router.cpp).
#include "predict.h"

void kernel_main() {
    constexpr uint32_t router_tile = get_compile_time_arg_val(0);
    constexpr auto guess_args = TensorAccessorArgs<1>();
    const auto common = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
    cb_reserve_back(CB_SCRATCH, 1);
    noc_async_read(TensorAccessor(guess_args, common(0)).get_noc_addr(0), get_write_ptr(CB_SCRATCH), FULL_PAGE_BYTES);
    cb_reserve_back(CB_X, K_TILES);
    noc_async_read(get_noc_addr(common(2)), get_write_ptr(CB_X), K_TILES * TILE_BF16);
    noc_async_read_barrier();
    noc_semaphore_inc(get_noc_addr(common(3), common(4), common(5)), 1);
    cb_push_back(CB_X, K_TILES);
    cb_push_back(CB_SCRATCH, 1);
    // all at once: the solve's own reads come in bursts, and what waits behind them lands in the gaps
    const uint32_t first = get_arg_val<uint32_t>(0), router = get_write_ptr(CB_RW);
    uint32_t mine = 0;
    for (uint32_t c = first; c < COLUMNS; c += PREDICT_CORES, ++mine) {
        noc_async_read_set_trid(1 + mine);
#if !defined(PREDICT_HELD)
        router_column<router_tile>(c, common(1), 6, router + mine * K_TILES * router_tile);
#endif
    }
    for (uint32_t n = 0; n < mine; ++n) {
        cb_reserve_back(CB_RW, K_TILES);
        noc_async_read_barrier_with_trid(1 + n);
        cb_push_back(CB_RW, K_TILES);
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
}
