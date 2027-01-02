// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for frame_scan2_compute.cpp, core (head, direction, row block r, column tile c):
// - each new state tile (seed without a start state, then every update) to the prefix / suffix bank `[F, H, 128,
//   128]` fp32 at frame f's (r, c);
// - each exchanged tile's hi / lo parts to inbox half e % 2 (exchange e) of the four row peers, slots c and 4 + c,
//   then a semaphore increment on each.
//
// Compile-time args: has_start, then the tensor accessor args of the bank. Common runtime args: the prefix and suffix
// banks' addresses, frames, heads, updates, the grid's width, then every scan core's NoC x, y in index order. No
// per-core args.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_inbox = 3;
constexpr uint32_t cb_hi = 8;
constexpr uint32_t cb_lo = 9;
constexpr uint32_t cb_out = 16;
constexpr uint32_t NT = 4;
constexpr uint32_t TILES = 16;
constexpr uint32_t PEERS = 4;
}  // namespace

void kernel_main() {
    const uint32_t frames = get_common_arg_val<uint32_t>(2);
    const uint32_t heads = get_common_arg_val<uint32_t>(3);
    const uint32_t updates = get_common_arg_val<uint32_t>(4);
    const uint32_t grid_x = get_common_arg_val<uint32_t>(5);
    // No per-core args: the core's place from its grid index (as the reader), its row peers' NoC x, y from the
    // common table (cores in index order).
    const uint32_t index = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t head = index / 32;
    const bool reverse = (index / 16) % 2 != 0;
    const uint32_t r = (index / 4) % 4;
    const uint32_t c = index % 4;
    const uint32_t bank_addr = get_common_arg_val<uint32_t>(reverse ? 1 : 0);  // prefix, suffix
    uint32_t xy[PEERS][2];
    for (uint32_t p = 0; p < PEERS; ++p) {
        xy[p][0] = get_common_arg_val<uint32_t>(6 + 2 * (index - c + p));
        xy[p][1] = get_common_arg_val<uint32_t>(7 + 2 * (index - c + p));
    }

    constexpr bool has_start = get_compile_time_arg_val(0) != 0;
    constexpr auto bank_args = TensorAccessorArgs<1>();

    Noc noc;
    DataflowBuffer out(cb_out);
    DataflowBuffer hi(cb_hi);
    DataflowBuffer lo(cb_lo);
    const auto bank = TensorAccessor(bank_args, bank_addr);
    const uint32_t f32_bytes = out.get_entry_size();
    const uint32_t bf16_bytes = hi.get_entry_size();
    const uint32_t inbox = DataflowBuffer(cb_inbox).get_write_ptr();  // its base, the same on every core
    const uint32_t sem = get_semaphore(0);
    const auto frame_at = [&](uint32_t step) { return reverse ? frames - 1 - step : step; };

    const auto write_out = [&](uint32_t step) {
        out.wait_front(1);
        const uint32_t page = (frame_at(step) * heads + head) * TILES + r * NT + c;
        noc.async_write(out, bank, f32_bytes, {}, {.page_id = page});
        noc.async_writes_flushed();
        out.pop_front(1);
    };
    const auto exchange = [&](uint32_t e) {
        const uint32_t half = inbox + (e % 2) * 2 * NT * bf16_bytes;
        // hi goes out while the compute still makes lo from it (both only read it); it is popped after lo.
        hi.wait_front(1);
        for (uint32_t p = 0; p < PEERS; ++p) {
            noc_async_write(hi.get_read_ptr(), get_noc_addr(xy[p][0], xy[p][1], half + c * bf16_bytes), bf16_bytes);
        }
        lo.wait_front(1);
        for (uint32_t p = 0; p < PEERS; ++p) {
            noc_async_write(
                lo.get_read_ptr(), get_noc_addr(xy[p][0], xy[p][1], half + (NT + c) * bf16_bytes), bf16_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < PEERS; ++p) {
            noc_semaphore_inc(get_noc_addr(xy[p][0], xy[p][1], sem), 1);
        }
        hi.pop_front(1);
        lo.pop_front(1);
    };

    const uint32_t first_step = has_start ? 0 : 1;
    if constexpr (!has_start) {
        write_out(0);
    }
    if (updates > 0) {
        exchange(0);
    }
    for (uint32_t u = 0; u < updates; ++u) {
        // The exchange is the next step's latency; the bank write is not, so it goes second.
        if (u + 1 < updates) {
            exchange(u + 1);
        }
        write_out(first_step + u);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
