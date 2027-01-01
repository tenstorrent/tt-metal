// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Drives one paced slot of the DRISC data mover service from a Tensix core: starts it, posts commands as the queue has
// room, waits until they are done, stops, and waits for the hold to be acknowledged. Then posts one more command,
// discards it, and starts and stops again. The slot is freshly attached, so every count starts at 0. The commands lie
// in this core's L1 as in the queue, so both ends of each write share their offset within 16 B.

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
    constexpr uint32_t commands_addr = get_compile_time_arg_val(6);  // this core's L1
    constexpr uint32_t command_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t done_addr = get_compile_time_arg_val(8);         // control page, this core's L1
    constexpr uint32_t holds_acked_addr = get_compile_time_arg_val(9);  // control page, this core's L1
    constexpr uint32_t num_commands = get_compile_time_arg_val(10);
    constexpr uint32_t queue_capacity = get_compile_time_arg_val(11);
    constexpr uint32_t discard_addr = get_compile_time_arg_val(12);

    const auto seat = [](uint32_t addr) { return get_noc_addr(drisc_x, drisc_y, addr); };
    const auto wait_for = [](uint32_t addr, uint32_t count) {
        while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) < count) {
            invalidate_l1_cache();
        }
    };

    const auto post = [&](uint32_t i, uint32_t command) {
        // The command lands before its doorbell.
        noc_async_write(
            commands_addr + command * command_bytes,
            seat(command_queue_addr + (i % queue_capacity) * command_bytes),
            command_bytes);
        noc_async_write_barrier();
        noc_inline_dw_write<InlineWriteDst::L1>(seat(doorbell_addr), i + 1);
        noc_async_write_barrier();
    };
    const auto stop = [&](uint32_t holds) {
        // Run first, then holds.
        noc_semaphore_inc(seat(run_addr), static_cast<uint32_t>(-1));
        noc_semaphore_inc(seat(holds_addr), 1);
        wait_for(holds_acked_addr, holds);
    };

    noc_semaphore_inc(seat(run_addr), 1);
    for (uint32_t i = 0; i < num_commands; i++) {
        if (i >= queue_capacity) {
            wait_for(done_addr, i - queue_capacity + 1);
        }
        post(i, i);
    }
    wait_for(done_addr, num_commands);
    stop(1);

    // The discard lands before the start.
    post(num_commands, num_commands % queue_capacity);
    noc_inline_dw_write<InlineWriteDst::L1>(seat(discard_addr), num_commands + 1);
    noc_async_write_barrier();
    noc_semaphore_inc(seat(run_addr), 1);
    wait_for(done_addr, num_commands + 1);
    stop(2);
    noc_async_atomic_barrier();
}
