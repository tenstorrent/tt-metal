// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), di reducer (j, g), writer. A group g > 0 reducer sends its fp32 sum into
// slot g - 1 of the root's cb_dsub (the same L1 address on every reducer) and raises the root's sem_sub. The root
// writes its bf16 tile: page j of act (a low-rank tile), or page 0 of gains (the inject tile).
//
// Named compile-time args: cb_dsub, cb_dfwd, cb_dout, sem_sub. Compile-time args: TensorAccessorArgs of act, gains,
// chained from 0. Runtime args: 0 is root, 1-2 root NoC x, y, 3 slot in the root's cb_dsub (NO_SLOT on the root), 4 act
// addr, 5 gains addr, 6 page, 7 is the inject tile.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"

void kernel_main() {
    const bool is_root = get_arg_val<uint32_t>(0) != 0;
    const uint32_t root_x = get_arg_val<uint32_t>(1);
    const uint32_t root_y = get_arg_val<uint32_t>(2);
    const uint32_t slot = get_arg_val<uint32_t>(3);
    const uint32_t act_addr = get_arg_val<uint32_t>(4);
    const uint32_t gains_addr = get_arg_val<uint32_t>(5);
    const uint32_t page = get_arg_val<uint32_t>(6);
    const bool is_gain = get_arg_val<uint32_t>(7) != 0;
    constexpr uint32_t cb_dsub = get_named_compile_time_arg_val("cb_dsub");
    constexpr uint32_t cb_dfwd = get_named_compile_time_arg_val("cb_dfwd");
    constexpr uint32_t cb_dout = get_named_compile_time_arg_val("cb_dout");
    constexpr uint32_t sem_sub = get_named_compile_time_arg_val("sem_sub");
    constexpr auto act_args = TensorAccessorArgs<0>();
    constexpr auto gains_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();

    if (!is_root) {
        ASSERT(slot != 0xFFFFFFFFu);  // NO_SLOT (hc_read.py): the root's, never a forwarding reducer's
        const uint32_t bytes = get_tile_size(cb_dfwd);
        cb_wait_front(cb_dfwd, 1);
        noc_async_write(
            get_read_ptr(cb_dfwd), get_noc_addr(root_x, root_y, get_write_ptr(cb_dsub) + slot * bytes), bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(sem_sub)), 1);
        cb_pop_front(cb_dfwd, 1);
        noc_async_atomic_barrier();
        return;
    }
    cb_wait_front(cb_dout, 1);
    if (is_gain) {
        noc_async_write_page(page, TensorAccessor(gains_args, gains_addr), get_read_ptr(cb_dout));
    } else {
        noc_async_write_page(page, TensorAccessor(act_args, act_addr), get_read_ptr(cb_dout));
    }
    noc_async_write_barrier();
    cb_pop_front(cb_dout, 1);
}
