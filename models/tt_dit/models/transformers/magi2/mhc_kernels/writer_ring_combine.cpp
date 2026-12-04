// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 ring combine (ring_experts.combine_ring), writer: each token tile's DT output tiles, at steps 0 .. S - 2 into
// the ring buffer (page tt * DT + j, the sender passes them on), at step S - 1 (this device's own shard) into the
// output [1, HL, R, d] (page (h * TS + t) * DT + j). After its tiles of a sent item (none is fine) the core adds one to
// the DONE semaphore of that item's direction's senders (one per link).
// Common runtime args: 0 buffer, 1 output, 2 ring index r, then per link the noc x, y of the forward sender, then of
// the backward sender.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ring_combine_sched.hpp"

void kernel_main() {
    const uint32_t buf_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr auto buf_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<buf_args.next_compile_time_args_offset()>();
    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t S = RC_S, L = RC_L;
    const auto buf_acc = TensorAccessor(buf_args, buf_addr, BF_TILE);
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);
    const uint32_t core_i = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y();
    const uint32_t done = get_semaphore(RC_DONE_SEM);

    Noc noc;
    CircularBuffer cbo(cb_out);
    for (uint32_t i = 0; i < S * 2 * RC_C; ++i) {
        const ring_combine::Item it = ring_combine::item<S, RC_C, RC_TS, RC_HL>(r, i);
        uint32_t m0, m1;
        ring_combine::core_range(it.m, core_i, RC_NC, &m0, &m1);
        const bool last = it.k == S - 1;
        for (uint32_t m = m0; m < m1; ++m) {
            cbo.wait_front(DT);
            const uint32_t tt = ring_combine::token_tile<IX_T, RC_TS>(it, m);
            const uint32_t h = m / it.len, t = it.t0 + (m - h * it.len);
            for (uint32_t j = 0; j < DT; ++j) {
                if (last) {
                    noc.async_write(cbo, out_acc, BF_TILE, {.offset_bytes = j * BF_TILE},
                                    {.page_id = (h * RC_TS + t) * DT + j});
                } else {
                    noc.async_write(cbo, buf_acc, BF_TILE, {.offset_bytes = j * BF_TILE}, {.page_id = tt * DT + j});
                }
            }
            noc.async_write_barrier();
            cbo.pop_front(DT);
        }
        if (!last) {
            const uint32_t dir = it.p < RC_C ? 0 : 1;
            for (uint32_t l = 0; l < L; ++l) {
                const uint32_t x = get_common_arg_val<uint32_t>(3 + 2 * (dir * L + l));
                const uint32_t y = get_common_arg_val<uint32_t>(4 + 2 * (dir * L + l));
                noc_semaphore_inc(get_noc_addr(x, y, done), 1);
            }
            noc_async_atomic_barrier();
        }
    }
}
