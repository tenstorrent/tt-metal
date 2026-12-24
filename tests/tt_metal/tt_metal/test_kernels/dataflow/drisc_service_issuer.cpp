// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Drives one paced slot of the DRISC data mover service from a Tensix core: posts a command, starts it, waits until it
// is done, stops, and waits for the hold to be acknowledged. The slot is freshly attached, so every count starts at 0.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t drisc_x = get_compile_time_arg_val(0);
    constexpr uint32_t drisc_y = get_compile_time_arg_val(1);
    constexpr uint32_t command_queue_addr = get_compile_time_arg_val(2);
    constexpr uint32_t doorbell_addr = get_compile_time_arg_val(3);
    constexpr uint32_t run_addr = get_compile_time_arg_val(4);
    constexpr uint32_t holds_addr = get_compile_time_arg_val(5);
    constexpr uint32_t command_addr = get_compile_time_arg_val(6);  // this core's L1
    constexpr uint32_t command_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t done_addr = get_compile_time_arg_val(8);         // control page, this core's L1
    constexpr uint32_t holds_acked_addr = get_compile_time_arg_val(9);  // control page, this core's L1

    const auto seat = [](uint32_t addr) { return get_noc_addr(drisc_x, drisc_y, addr); };
    const auto wait_for_one = [](uint32_t addr) {
        while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) != 1) {
            invalidate_l1_cache();
        }
    };

    // The command lands before its doorbell.
    noc_async_write(command_addr, seat(command_queue_addr), command_bytes);
    noc_async_write_barrier();
    noc_inline_dw_write<InlineWriteDst::L1>(seat(doorbell_addr), 1);
    noc_async_write_barrier();

    noc_semaphore_inc(seat(run_addr), 1);
    wait_for_one(done_addr);

    // Stop: run first, then holds.
    noc_semaphore_inc(seat(run_addr), static_cast<uint32_t>(-1));
    noc_semaphore_inc(seat(holds_addr), 1);
    wait_for_one(holds_acked_addr);
    noc_async_atomic_barrier();
}
