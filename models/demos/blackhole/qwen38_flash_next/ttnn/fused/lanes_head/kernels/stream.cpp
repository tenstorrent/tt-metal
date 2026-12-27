// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lanes_head, NCRISC: this core's column groups out of its bank, IN_FLIGHT reads of a block at a time.
// Compile-time args: 0 IN_FLIGHT, 1 the CB_HELD that is filled here (2: none; the others are full).  Common runtime
// args: 0 weight address, 1-2 gr_span's hub (x, y), 3 its started count. Runtime args: 0 bank, 1 first group in the
// bank, 2 groups, 3 groups from one to the next, 4-5 the first blocks in either CB_HELD.

#include "api/dataflow/dataflow_api.h"
#include "lanes_head.h"

using namespace lanes_head;

void kernel_main() {
    constexpr uint32_t IN_FLIGHT = get_compile_time_arg_val(0);
    constexpr uint32_t fill = get_compile_time_arg_val(1);
    static_assert(IN_FLIGHT <= DEPTH);
    noc_semaphore_inc(
        get_noc_addr(get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3)),
        1);
    const uint32_t bank = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1);
    const uint32_t groups = get_arg_val<uint32_t>(2), stride = get_arg_val<uint32_t>(3);
    const uint32_t held[] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
    const uint32_t weight = get_common_arg_val<uint32_t>(0) + first * GROUP_BYTES;
    for (uint32_t i = 0; i < 2; ++i) {
        if (held[i] != 0 && i != fill) {
            cb_reserve_back(CB_HELD[i], held[i] * BLOCK);
            cb_push_back(CB_HELD[i], held[i] * BLOCK);
        }
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_START)), 1);
    const auto trid = [](uint32_t block) { return 1 + block % IN_FLIGHT; };
    // blocks [begin, end) of the core's groups through `cb`, a buffer of `depth` blocks
    const auto stream = [&](uint32_t cb, uint32_t depth, uint32_t begin, uint32_t end) {
        const uint32_t buffer = get_write_ptr(cb);
        for (uint32_t issued = begin, landed = begin; landed < end;) {
            while (issued < end && issued - landed < IN_FLIGHT) {
                const uint32_t group = issued / BLOCKS, block = issued % BLOCKS;
                const uint32_t room = (issued - landed + 1) * BLOCK;
                if (issued == landed) {
                    cb_reserve_back(cb, room);
                } else if (!cb_pages_reservable_at_back(cb, room)) {
                    break;
                }
                const uint32_t from = weight + group * stride * GROUP_BYTES + block * BLOCK_BYTES;
                noc_async_read_set_trid(trid(issued));
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, from),
                    buffer + (issued - begin) % depth * BLOCK_BYTES,
                    BLOCK_BYTES);
                ++issued;
            }
            noc_async_read_barrier_with_trid(trid(landed));
            cb_push_back(cb, BLOCK);
            ++landed;
        }
    };
    if constexpr (fill < 2) {  // the last ones that are held: the reads go on behind them
        const uint32_t before = fill == 0 ? 0 : held[0];
        stream(CB_HELD[fill], held[fill], before, before + held[fill]);
    }
    stream(CB_W, DEPTH, held[0] + held[1], groups * BLOCKS);
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
}
