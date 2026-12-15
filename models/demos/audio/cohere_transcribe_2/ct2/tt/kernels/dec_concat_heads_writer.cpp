// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Zero-Compute Decoder Concat-Heads Writer (BRISC)
// Reads bottom 16 rows (Faces 2 & 3) into local cb_bot (1024B) in parallel with NCRISC,
// then writes top (cb_top) + bottom (cb_bot) directly to output [1, 1, B, 1024] TILE!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t o_addr   = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_u  = get_arg_val<uint32_t>(2);
    const uint32_t num_u    = get_arg_val<uint32_t>(3);

    constexpr uint32_t B_VAL = get_compile_time_arg_val(0);
    constexpr auto o_args    = TensorAccessorArgs<1>();
    constexpr auto out_args  = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_top = 0; // 2 x 1024B pages (from reader)
    constexpr uint32_t cb_bot = 1; // 1 x 1024B local scratch
    const auto o_acc   = TensorAccessor(o_args, o_addr);
    const auto out_acc = TensorAccessor(out_args, out_addr);

    const uint32_t bot_l1 = get_write_ptr(cb_bot);

    for (uint32_t u = start_u; u < start_u + num_u; ++u) {
        uint32_t tr = u >> 5;
        uint32_t nt = u & 31u;
        uint32_t h  = nt >> 2;
        uint32_t dt = nt & 3u;
        uint32_t b16 = (tr << 5) + 16u;
        uint32_t off0 = h * 32u;
        uint32_t off1 = 512u + off0;

        uint32_t n_valid = (b16 < B_VAL) ? (B_VAL - b16) : 0u;
        if (n_valid > 16u) n_valid = 16u;

        for (uint32_t r = 0; r < n_valid; ++r) {
            uint32_t tid = ((b16 + r) << 2) + dt;
            noc_async_read(o_acc.get_noc_addr(tid, off0), bot_l1 + r * 32u,        32u);
            noc_async_read(o_acc.get_noc_addr(tid, off1), bot_l1 + 512u + r * 32u, 32u);
        }
        if (n_valid < 16u) {
            uint32_t* p0 = reinterpret_cast<uint32_t*>(bot_l1 + n_valid * 32u);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(bot_l1 + 512u + n_valid * 32u);
            uint32_t n_u32 = (16u - n_valid) * 8u;
            for (uint32_t i = 0; i < n_u32; ++i) {
                p0[i] = 0;
                p1[i] = 0;
            }
        }
        noc_async_read_barrier();

        cb_wait_front(cb_top, 1);
        uint32_t top_l1 = get_read_ptr(cb_top);
        noc_async_write(top_l1, out_acc.get_noc_addr(u, 0u),    1024u);
        noc_async_write(bot_l1, out_acc.get_noc_addr(u, 1024u), 1024u);
        noc_async_write_barrier();
        cb_pop_front(cb_top, 1);
    }
}
