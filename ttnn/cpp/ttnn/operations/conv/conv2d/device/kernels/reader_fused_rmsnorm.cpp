// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RMSNorm Reader (v3 - 1-to-all weight NoC multicast!):
// When DO_MCAST=1 (full grid), core (0,0) reads weight [1, 1, 32, D] once from DRAM and multicasts
// to all other cores via NoC0 (110x less weight DRAM traffic!). All cores fill cb_ones locally,
// then stream full Wt-tile rows of x [B, 1, Tp, D] into double-buffered 2*Wt cb_x.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);
    const uint32_t is_sender = get_arg_val<uint32_t>(4);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t do_mcast = get_compile_time_arg_val(1);
    constexpr uint32_t ready_sem_id = get_compile_time_arg_val(2);
    constexpr uint32_t valid_sem_id = get_compile_time_arg_val(3);
    constexpr uint32_t mcast_x0 = get_compile_time_arg_val(4);
    constexpr uint32_t mcast_y0 = get_compile_time_arg_val(5);
    constexpr uint32_t mcast_x1 = get_compile_time_arg_val(6);
    constexpr uint32_t mcast_y1 = get_compile_time_arg_val(7);
    constexpr uint32_t mcast_num_dests = get_compile_time_arg_val(8);
    constexpr uint32_t sender_x = get_compile_time_arg_val(9);
    constexpr uint32_t sender_y = get_compile_time_arg_val(10);

    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_id_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_id_ones = tt::CBIndex::c_2;

    const uint32_t x_tile_bytes = get_tile_size(cb_id_x);
    const uint32_t w_tile_bytes = get_tile_size(cb_id_w);

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_w = TensorAccessor(w_args, w_addr);

    CircularBuffer cb_x(cb_id_x);
    CircularBuffer cb_w(cb_id_w);
    CircularBuffer cb_ones(cb_id_ones);

    // Reserve cb_w & cb_ones; fill cb_ones locally with bf16 1.0f
    cb_w.reserve_back(Wt);
    cb_ones.reserve_back(1);
    uint32_t w_l1 = cb_w.get_write_ptr();

    if constexpr (do_mcast == 1) {
        const uint32_t ready_sem_addr = get_semaphore(ready_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
        volatile tt_l1_ptr uint32_t* valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_sem_addr);

        if (is_sender) {
            // Issue DRAM reads for weight while receivers signal readiness + fill cb_ones
            for (uint32_t c = 0; c < Wt; ++c) {
                noc.async_read(s_w, CoreLocalMem<uint32_t>(w_l1 + c * w_tile_bytes), w_tile_bytes, {.page_id = c}, {});
            }
            volatile tt_l1_ptr uint32_t* ones_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_ones.get_write_ptr());
            for (uint32_t k = 0; k < 512; ++k) {
                ones_u32[k] = 0x3F803F80u;
            }
            noc.async_read_barrier();
            noc_semaphore_wait(ready_ptr, mcast_num_dests);
            *ready_ptr = 0;

            uint64_t mcast_w_addr = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, w_l1);
            noc_async_write_multicast(w_l1, mcast_w_addr, Wt * w_tile_bytes, mcast_num_dests, true /*linked*/);

            *valid_ptr = 1;
            uint64_t mcast_sem_addr = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, valid_sem_addr);
            noc_semaphore_set_multicast(valid_sem_addr, mcast_sem_addr, mcast_num_dests, false /*linked*/);
            noc_async_writes_flushed();
            *valid_ptr = 0;
        } else {
            uint64_t sender_ready_addr = get_noc_addr(sender_x, sender_y, ready_sem_addr);
            noc_semaphore_inc(sender_ready_addr, 1);
            volatile tt_l1_ptr uint32_t* ones_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_ones.get_write_ptr());
            for (uint32_t k = 0; k < 512; ++k) {
                ones_u32[k] = 0x3F803F80u;
            }
            noc_semaphore_wait(valid_ptr, 1);
            *valid_ptr = 0;
        }
    } else {
        for (uint32_t c = 0; c < Wt; ++c) {
            noc.async_read(s_w, CoreLocalMem<uint32_t>(w_l1 + c * w_tile_bytes), w_tile_bytes, {.page_id = c}, {});
        }
        volatile tt_l1_ptr uint32_t* ones_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_ones.get_write_ptr());
        for (uint32_t k = 0; k < 512; ++k) {
            ones_u32[k] = 0x3F803F80u;
        }
        noc.async_read_barrier();
    }
    cb_w.push_back(Wt);
    cb_ones.push_back(1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_base = (start_row + r) * Wt;
        cb_x.reserve_back(Wt);
        uint32_t x_l1 = cb_x.get_write_ptr();
        for (uint32_t c = 0; c < Wt; ++c) {
            noc.async_read(s_x, CoreLocalMem<uint32_t>(x_l1 + c * x_tile_bytes), x_tile_bytes, {.page_id = row_base + c}, {});
        }
        noc.async_read_barrier();
        cb_x.push_back(Wt);
    }
    if constexpr (do_mcast == 1) {
        if (is_sender) {
            noc_async_write_barrier();
        }
    }
}
