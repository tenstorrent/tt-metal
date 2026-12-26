// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lanes_head, NCRISC: this core's column groups out of its bank, IN_FLIGHT reads of a block at a time.
// Compile-time args: 0 IN_FLIGHT.  Common runtime args: 0 weight address, 1-2 gr_span's hub (x, y), 3 its started
// count. Runtime args: 0 bank, 1 first group in the bank, 2 groups, 3 groups from one to the next.

#include "api/dataflow/dataflow_api.h"
#include "lanes_head.h"

using namespace lanes_head;

void kernel_main() {
    constexpr uint32_t IN_FLIGHT = get_compile_time_arg_val(0);
    static_assert(IN_FLIGHT <= DEPTH);
    noc_semaphore_inc(
        get_noc_addr(get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3)),
        1);
    const uint32_t bank = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1);
    const uint32_t stride = get_arg_val<uint32_t>(3);
    const uint32_t blocks = get_arg_val<uint32_t>(2) * BLOCKS, buffer = get_write_ptr(CB_W);
    const uint32_t weight = get_common_arg_val<uint32_t>(0) + first * GROUP_BYTES;
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_START)), 1);
    const auto trid = [](uint32_t block) { return 1 + block % IN_FLIGHT; };
    for (uint32_t issued = 0, landed = 0; landed < blocks;) {
        while (issued < blocks && issued - landed < IN_FLIGHT) {
            const uint32_t group = issued / BLOCKS, block = issued % BLOCKS;
            const uint32_t room = (issued - landed + 1) * BLOCK;
            if (issued == landed) {
                cb_reserve_back(CB_W, room);
            } else if (!cb_pages_reservable_at_back(CB_W, room)) {
                break;
            }
            const uint32_t from = weight + group * stride * GROUP_BYTES + block * BLOCK_BYTES;
            noc_async_read_set_trid(trid(issued));
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, from), buffer + issued % DEPTH * BLOCK_BYTES, BLOCK_BYTES);
            ++issued;
        }
        noc_async_read_barrier_with_trid(trid(landed));
        cb_push_back(CB_W, BLOCK);
        ++landed;
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
}
