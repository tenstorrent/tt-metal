// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "key_route.hpp"

void kernel_main() {
    using namespace ink::attn;
    if (!get_arg_val<uint32_t>(0)) {
        return;
    }
    DataflowBuffer slots(0), result(2);
    unsigned epochs[2] = {};
    // CB21 is one common allocation over all helper and owner cores.
    // The decoder uses three slots of 16 tiles. The probe uses two.
    unsigned destination = DataflowBuffer(21).get_write_ptr();
#ifndef INKLING_TIMING
    constexpr auto a = TensorAccessorArgs<0>();
    const auto witness = TensorAccessor(a, get_arg_val<uint32_t>(4));
#endif
    while (true) {
        result.wait_front(1);
        unsigned ticket = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result.get_read_ptr());
        result.pop_front(1);
        if (!ticket) {
            break;
        }
        slots.wait_front(32);
        unsigned source = slots.get_read_ptr();
        unsigned side = ticket & 1;
        unsigned xy = get_arg_val<uint32_t>(1 + side);
        unsigned epoch = ++epochs[side];
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(key_route::signal + side)), epoch);
#ifdef INK_FUSED_KEY_HELPER
        for (unsigned term = 0; term < 2; ++term) {
            unsigned target = destination + key_route::offset(epoch, term);
            noc_async_write(source + term * 32768, get_noc_addr(xy & 255, xy >> 8, target), 32768);
        }
#else
        noc_async_write(source, get_noc_addr(xy & 255, xy >> 8, destination), 65536);
#endif
#ifndef INKLING_TIMING
        if (epoch == 1 || epoch == 3) {
            // The third page reuses a slot when both owners are active.
            unsigned owner = get_arg_val<uint32_t>(3) + 16 * side;
            unsigned offset = 32 * (owner * 2 + epoch / 2);
            for (unsigned i = 0; i < 32; ++i) {
                noc_async_write(source + i * 2048, witness.get_noc_addr(offset + i), 2048);
            }
        }
#endif
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(key_route::signal)), 1);
        slots.pop_front(32);
    }
    noc_async_atomic_barrier();
    for (unsigned side = 0; side < 2; ++side) {
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(key_route::signal + side)), 0);
    }
}
