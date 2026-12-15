// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Zero-Compute Decoder Concat-Heads Reader (NCRISC)
// Reads top 16 rows (Faces 0 & 1) of each output tile (tr, nt) from o [1, B, 8, 128] TILE
// directly into cb_top (1024B pages) in parallel with BRISC reading bottom 16 rows!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t o_addr  = get_arg_val<uint32_t>(0);
    const uint32_t start_u = get_arg_val<uint32_t>(1);
    const uint32_t num_u   = get_arg_val<uint32_t>(2);

    constexpr uint32_t B_VAL = get_compile_time_arg_val(0);
    constexpr auto o_args    = TensorAccessorArgs<1>();

    constexpr uint32_t cb_top = 0; // 2 x 1024B pages
    const auto o_acc = TensorAccessor(o_args, o_addr);

    for (uint32_t u = start_u; u < start_u + num_u; ++u) {
        uint32_t tr = u >> 5;
        uint32_t nt = u & 31u;
        uint32_t h  = nt >> 2;
        uint32_t dt = nt & 3u;
        uint32_t b0 = tr << 5;
        uint32_t off0 = h * 32u;
        uint32_t off1 = 512u + off0;

        cb_reserve_back(cb_top, 1);
        uint32_t dst = get_write_ptr(cb_top);

        uint32_t n_valid = (b0 < B_VAL) ? (B_VAL - b0) : 0u;
        if (n_valid > 16u) n_valid = 16u;

        for (uint32_t r = 0; r < n_valid; ++r) {
            uint32_t tid = ((b0 + r) << 2) + dt;
            noc_async_read(o_acc.get_noc_addr(tid, off0), dst + r * 32u,        32u);
            noc_async_read(o_acc.get_noc_addr(tid, off1), dst + 512u + r * 32u, 32u);
        }
        if (n_valid < 16u) {
            uint32_t* p0 = reinterpret_cast<uint32_t*>(dst + n_valid * 32u);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(dst + 512u + n_valid * 32u);
            uint32_t n_u32 = (16u - n_valid) * 8u;
            for (uint32_t i = 0; i < n_u32; ++i) {
                p0[i] = 0;
                p1[i] = 0;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_top, 1);
    }
}
