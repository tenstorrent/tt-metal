// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X2: the 2D path's in0 receiver (the handshake of tt-metal's reader_bmm_tile_layout_in0_receiver.cpp, one batch, one
// output block per core: reserve the K block, raise the sender's counter, wait for its VALID flag, push) plus, for a
// reduce-scatter step (XRS), the read of this core's block of the received partial R after K block nb - 2
// (xrs_resid.h). Compile-time args as tt_mm2d_in0_receiver.cpp (0 block tiles, 1 K blocks, 4 / 5 sender / receiver
// semaphore ids). Runtime args: 0 / 1 sender NoC (x, y); XRS: 2 R address, 3 first row tile, 4 first column tile,
// 5 valid rows, 6 valid columns; XRS_STASH (X3): 7 this core's column in the row. In phase 1 the core keeps the K blocks
// b with b % XRS_NBX == its column in the stash CB XRS_STCB (the in0 sender reads them from there in phases 2-4).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#ifdef XRS
#include "xrs_resid.h"
#endif

void kernel_main() {
    const uint32_t sx = get_arg_val<uint32_t>(0);
    const uint32_t sy = get_arg_val<uint32_t>(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t nblocks = get_compile_time_arg_val(1);
    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    const uint32_t sem_s_addr = get_semaphore(get_compile_time_arg_val(4));
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_compile_time_arg_val(5)));
    const uint64_t sender = get_noc_addr(sx, sy, sem_s_addr);
#ifndef XRS_NPH
#define XRS_NPH 1
#endif
#ifndef XRS_PH0
#define XRS_PH0 0
#endif
#ifdef XRS_STASH
    const uint32_t myx = get_arg_val<uint32_t>(7);
    const uint32_t stash = get_write_ptr(XRS_STCB);
    const uint32_t bb = block_tiles * get_tile_size(cb_in0);
#endif
    for (uint32_t ph = 0; ph < XRS_NPH; ++ph)
    for (uint32_t blk = 0; blk < nblocks; ++blk) {
        cb_reserve_back(cb_in0, block_tiles);
#ifdef XRS_STASH
        noc_async_writes_flushed();  // an earlier stash copy has left its slot before the sender may refill it
#endif
        noc_semaphore_set(sem_r, INVALID);
        noc_semaphore_inc(sender, 1);
        noc_semaphore_wait(sem_r, VALID);
#ifdef XRS_STASH
        if (ph == 0 && blk % XRS_NBX == myx) {
            noc_async_write(get_write_ptr(cb_in0), get_noc_addr(my_x[noc_index], my_y[noc_index], stash + (blk / XRS_NBX) * bb), bb);
        }
#endif
        cb_push_back(cb_in0, block_tiles);
#ifdef XRS
        if (blk + 2 == nblocks && ph >= XRS_PH0) {
            xrs::read_resid(get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4),
                            get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), ph - XRS_PH0);
        }
#endif
    }
    noc_async_atomic_barrier();
#ifdef XRS_STASH
    noc_async_write_barrier();
#endif
}
