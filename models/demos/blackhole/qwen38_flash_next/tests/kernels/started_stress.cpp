// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Device stress test of ttnn/fused/kernels/started.h: every core of a P-core rectangle raises every other core's
// started count, waits for its own call's raises, then writes its call number into every peer's mailbox (a CB, so the
// address is shared with the same program's previous launch) and raises the peer's arrival semaphore; after all P - 1
// arrivals it checks that every mailbox slot holds this call's number.  Each core's DRAM row accumulates (last call,
// mismatches, launches).  Launched back to back (eager and traced) with nothing between launches, so a core regularly
// runs ahead into the next launch while peers finish the previous one. Compile-time args: 0 P, 1 mailbox CB, 2 arrival
// semaphore id, 3 scratch CB (256 B), then TensorAccessorArgs of the result tensor (uint32 [P, 16] ROW_MAJOR, one 64 B
// row per core). Common runtime args: 0 started, 1 calls (global semaphore addresses), 2 result address, 3.. NoC (x, y)
// of core c at 3 + 2c.  No per-core args: core c = row-major index in the rectangle STRESS_X0 / STRESS_Y0 / STRESS_W
// (defines).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "../../ttnn/fused/kernels/started.h"

void kernel_main() {
    constexpr uint32_t P = get_compile_time_arg_val(0);
    constexpr uint32_t cb_mailbox = get_compile_time_arg_val(1);
    constexpr uint32_t arrival_sem = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(3);
    constexpr auto result_args = TensorAccessorArgs<4>();

    const fused_started::Started started{get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(1)};
    const auto result = TensorAccessor(result_args, get_common_arg_val<uint32_t>(2));
    const uint32_t me = (get_absolute_logical_y() - STRESS_Y0) * STRESS_W + (get_absolute_logical_x() - STRESS_X0);
    auto x = [](uint32_t c) { return get_common_arg_val<uint32_t>(3 + 2 * c); };
    auto y = [](uint32_t c) { return get_common_arg_val<uint32_t>(4 + 2 * c); };

    // raise first, then wait: cores that both raise and wait cannot deadlock
    for (uint32_t o = 0; o < P; ++o) {
        if (o != me) {
            started.raise(x(o), y(o));
        }
    }
    const uint32_t call = started.begin();
    started.wait(call, P - 1);

    const uint32_t mailbox = CircularBuffer(cb_mailbox).get_write_ptr();
    const uint32_t scratch = (CircularBuffer(cb_scratch).get_write_ptr() + 63) & ~63u;  // 64 B aligned (DRAM rows)
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    s[0] = call;
    for (uint32_t o = 0; o < P; ++o) {
        if (o != me) {
            noc_async_write(scratch, get_noc_addr(x(o), y(o), mailbox + me * 16), 16);
        }
    }
    noc_async_write_barrier();
    for (uint32_t o = 0; o < P; ++o) {
        if (o != me) {
            noc_semaphore_inc(get_noc_addr(x(o), y(o), get_semaphore(arrival_sem)), 1);
        }
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(arrival_sem)), P - 1);
    invalidate_l1_cache();
    uint32_t mismatches = 0;
    for (uint32_t o = 0; o < P; ++o) {
        if (o != me && reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox + o * 16)[0] != call) {
            ++mismatches;
        }
    }

    // accumulate (last call, mismatches, launches) in this core's DRAM row
    const uint64_t row = result.get_noc_addr(me);
    noc_async_read(row, scratch + 64, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* acc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 64);
    acc[0] = call;
    acc[1] = acc[1] + mismatches;
    acc[2] = acc[2] + 1;
    noc_async_write(scratch + 64, row, 64);
    noc_async_write_barrier();
}
