// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for frame_stats_compute.cpp, per segment in the compute's order:
// - finishing segment of unit u: A's 16 fp32 tiles (row-major) then B's 16, into `[F, H, 128, 128]` fp32 tiled a and
//   b (unit u = f H + h, pages u 16 ..);
// - sending segment: the 26 partial-sum tiles to inbox `slot` of the finishing core (same L1 address on every core),
//   then that core's semaphore `slot` is raised.
//
// - with L1_OUT the finishing segment's 32 tiles go to this core's own L1 instead (a's shard + 4096 (32 slot + t),
//   slot = the core's finishing segments so far; see kernels_openvdn.StatsL1).
//
// Compile-time args: uniform, grid width, SKIP_WRITE (timing probe), L1_OUT, then the tensor accessor args of a, b.
// Common runtime args: a, b addresses.
// Runtime args (none when uniform: core i of the grid, row-major, finishes unit i): number of segments, then per
// segment unit, finish, the finishing core's NoC x, y, slot.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_part = 25;
constexpr uint32_t cb_in[2] = {26, 27};
constexpr uint32_t TILES = 16;
constexpr uint32_t ACC_TILES = 26;
}  // namespace

void kernel_main() {
    if constexpr (get_compile_time_arg_val(2) == 2) {  // timing probe: launch only
        return;
    }
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    constexpr bool uniform = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t grid_x = get_compile_time_arg_val(1);
    const uint32_t index = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t segments = uniform ? 1 : get_arg_val<uint32_t>(0);

    constexpr bool L1_OUT = get_compile_time_arg_val(3) != 0;
    constexpr auto a_args = TensorAccessorArgs<4>();
    constexpr bool SKIP_WRITE = get_compile_time_arg_val(2) != 0;  // timing probe only: no output writes
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer out(cb_out);
    DataflowBuffer part(cb_part);
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);
    const uint32_t bytes = out.get_entry_size();
    // The inboxes' base, before any reserve (the same on every core of the program).
    const uint32_t inbox_addr[2] = {DataflowBuffer(cb_in[0]).get_write_ptr(), DataflowBuffer(cb_in[1]).get_write_ptr()};

    uint32_t slot_out = 0;
    for (uint32_t g = 0; g < segments; ++g) {
        const uint32_t u = uniform ? index : get_arg_val<uint32_t>(1 + 5 * g);
        const bool finish = uniform || get_arg_val<uint32_t>(2 + 5 * g) != 0;
        if (finish && L1_OUT) {
            // Local: one write of the unit's 32 tiles (the out buffer holds a whole unit, so they are contiguous).
            out.wait_front(2 * TILES);
            if constexpr (!SKIP_WRITE) {
                noc_async_write(out.get_read_ptr(), get_noc_addr(a_addr + slot_out * 2 * TILES * bytes), 2 * TILES * bytes);
                noc_async_write_barrier();
            }
            out.pop_front(2 * TILES);
            ++slot_out;
            continue;
        }
        if (finish) {
            for (uint32_t t = 0; t < 2 * TILES; ++t) {
                {
                    DeviceZoneScopedN("SW-WAIT");
                    out.wait_front(1);
                }
                if constexpr (SKIP_WRITE) {
                } else if (t < TILES) {
                    noc.async_write(out, a, bytes, {}, {.page_id = u * TILES + t});
                } else {
                    noc.async_write(out, b, bytes, {}, {.page_id = u * TILES + t - TILES});
                }
                noc.async_writes_flushed();
                out.pop_front(1);
            }
            continue;
        }
        const uint32_t x = get_arg_val<uint32_t>(3 + 5 * g);
        const uint32_t y = get_arg_val<uint32_t>(4 + 5 * g);
        const uint32_t slot = get_arg_val<uint32_t>(5 + 5 * g);
        part.wait_front(ACC_TILES);
        noc_async_write(part.get_read_ptr(), get_noc_addr(x, y, inbox_addr[slot]), ACC_TILES * bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(slot)), 1);
        part.pop_front(ACC_TILES);
    }
    noc_async_write_barrier();
    // The semaphore increments' acks too: one still in flight when the next program's kernel starts on this RISC
    // leaves that kernel's atomic counter short, and its noc_async_atomic_barrier never returns (frame_alpha_writer
    // hung on 4 of 32 devices in the traced block, job 272541).
    noc_async_atomic_barrier();
}
