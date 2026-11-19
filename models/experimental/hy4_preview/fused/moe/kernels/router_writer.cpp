// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Router core control (BRISC, NOC1) of the Hy4 decode MoE program (fused/moe/program.py): wait (bounded) for the
// hub's x (program semaphore SEM_X), start the weight streamer and compute, then send this core's FP32 score tile
// (its 32 experts for the 8 rows) to tile `column` of the hub's score buffer and count it in the hub's semaphore
// SEM_SCORES.
//
// runtime args: [column, scores_addr]
// compile-time args: [cb_x, cb_ctl, cb_out, x_tiles, hub_x, hub_y]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "moe_dm.hpp"

void kernel_main() {
    const uint32_t column = get_arg_val<uint32_t>(0);
    const uint32_t scores_addr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ctl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t x_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t hub_x = get_compile_time_arg_val(4);
    constexpr uint32_t hub_y = get_compile_time_arg_val(5);

    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
    const uint32_t released =
        hy4moe::wait_ge(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(hy4moe::SEM_X)), 1) ? 1 : 0;
    ctl[0] = released;  // the streamer's item count
    ctl[1] = 0xFFFFFFFF;  // no plain slots
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(hy4moe::SEM_LOCAL)), 1);
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, released);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, released);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, released);
    if (released) {
        cb_push_back(cb_x, x_tiles);  // written by the hub's multicast
        cb_wait_front(cb_out, 1);
        noc_async_write(
            get_read_ptr(cb_out),
            get_noc_addr(hub_x, hub_y, scores_addr + column * hy4moe::ROW_TILE_BYTES_F32),
            hy4moe::ROW_TILE_BYTES_F32);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
    // counted either way: the hub does not wait for a core that gave up
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(hy4moe::SEM_SCORES)), 1);
    noc_async_atomic_barrier();
}
