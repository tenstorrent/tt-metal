// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 1D, the dedicated in0 sender's multicaster (FAB, DESIGN.md 2.41 item 4; the reader is in0d_rd.cpp on
// RISCV_0 / NoC0). This kernel (RISCV_1, NoC1) sends each landed block into the slices' box with the handshake of
// mm2d_in0_sender.cpp / tt-metal's in0 sender (the receivers' kernels are unchanged: tt_mm2d_in0_receiver.cpp,
// in0r_wr.cpp, in0r_il.cpp): wait for every receiver's credit, the linked data multicast, then the VALID flag. It reads
// nothing from DRAM; it opens no read inside the linked multicast (K2). The sender sits one row below the box's SE
// corner, outside the rectangle: every box core is a destination (ct 18) and every slice core a receiver (ct 17).
// Handshake in L1: AMM_DED_SEM = blocks landed (the reader's), AMM_DED_SEM + 1 = blocks sent (this kernel's, after the
// block's data and flag have left L1: the reader may refill the slot).
// Compile-time args: as mm2d_in0_sender.cpp (6 block tiles, 12 K blocks, 15 / 16 sender / receiver semaphore ids,
// 17 receivers, 18 destination cores). Runtime args: 2..5 the multicast rectangle (x0, y0, x1, y1).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t nblocks = get_compile_time_arg_val(12);
    constexpr uint32_t sem_s_id = get_compile_time_arg_val(15);
    constexpr uint32_t sem_r_id = get_compile_time_arg_val(16);
    constexpr uint32_t ndests = get_compile_time_arg_val(17);
    constexpr uint32_t ncores = get_compile_time_arg_val(18);
    constexpr uint32_t cb_in0 = 0;
#ifndef IN0_NSLOT
#define IN0_NSLOT 2
#endif
    const uint32_t x0 = get_arg_val<uint32_t>(2), y0 = get_arg_val<uint32_t>(3);
    const uint32_t x1 = get_arg_val<uint32_t>(4), y1 = get_arg_val<uint32_t>(5);
    const uint32_t tb = get_tile_size(cb_in0);
    const uint32_t block_bytes = block_tiles * tb;
    const uint32_t cb_base = get_write_ptr(cb_in0);
    const uint32_t sem_s_addr = get_semaphore(sem_s_id);
    const uint32_t sem_r_addr = get_semaphore(sem_r_id);
    volatile tt_l1_ptr uint32_t* sem_s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s_addr);
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_addr);
    *sem_r = VALID;
    const uint64_t mc_flag = get_noc_multicast_addr(x0, y0, x1, y1, sem_r_addr);
    volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_DED_SEM));
    volatile tt_l1_ptr uint32_t* sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_DED_SEM + 1));
    for (uint32_t g = 0; g < nblocks; ++g) {
        const uint32_t l1 = cb_base + (g % IN0_NSLOT) * block_bytes;
        {
            DeviceZoneScopedN("D1_LAND");
            while (*landed < g + 1) {
                invalidate_l1_cache();
            }
        }
        {
            DeviceZoneScopedN("D1_RECV");
            noc_semaphore_wait(sem_s, ndests);  // every receiver has reserved its slot
        }
        noc_semaphore_set(sem_s, 0);
        {
            DeviceZoneScopedN("D1_MCAST");
            noc_async_write_multicast(l1, get_noc_multicast_addr(x0, y0, x1, y1, l1), block_bytes, ncores, true);
            noc_async_writes_flushed();  // BH: the data must leave before the flag is multicast
        }
        noc_semaphore_set_multicast(sem_r_addr, mc_flag, ncores);
        noc_async_writes_flushed();
        *sent = g + 1;  // the slot's data has left L1
    }
    noc_async_write_barrier();
}
