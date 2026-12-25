// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of heads_rope. Per unit (one head of one tile row) x = [q0 q1 k0 k1 v0 v1] and the row's r = [cos sin -sin 1]:
//   q, k: out0 = x0 cos - x1 sin, out1 = x1 cos + x0 sin;  v: out = v
// All of it is multiplies that accumulate in DEST, so one init serves the whole kernel.
// Runtime args: count, start; compile-time args: H, units per batch

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(1);
    constexpr uint32_t x_cb = tt::CBIndex::c_0;
    constexpr uint32_t r_cb = tt::CBIndex::c_1;
    constexpr uint32_t out_cb = tt::CBIndex::c_16;
    enum { COS, SIN, NEG_SIN, ONE };
    CircularBuffer cb_x(x_cb);
    CircularBuffer cb_r(r_cb);
    CircularBuffer cb_o(out_cb);

    compute_kernel_hw_startup(x_cb, r_cb, out_cb);
    mul_init(x_cb, r_cb);
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t x = (u - start) % batch * 6;
        if (x == 0) {
            cb_x.wait_front(6 * batch);
        }
        cb_r.wait_front(4);
        cb_o.reserve_back(6);
        tile_regs_acquire();
        for (uint32_t s = 0; s < 4; s += 2) {
            mul_tiles(x_cb, r_cb, x + s, COS, s);
            mul_tiles(x_cb, r_cb, x + s + 1, NEG_SIN, s);
            mul_tiles(x_cb, r_cb, x + s + 1, COS, s + 1);
            mul_tiles(x_cb, r_cb, x + s, SIN, s + 1);
        }
        mul_tiles(x_cb, r_cb, x + 4, ONE, 4);
        mul_tiles(x_cb, r_cb, x + 5, ONE, 5);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 6; ++i) {
            pack_tile(i, out_cb);
        }
        tile_regs_release();
        cb_o.push_back(6);
        const bool last = u + 1 == start + count;
        if (x == 6 * (batch - 1) || last) {
            cb_x.pop_front(6 * batch);
        }
        if (u % H == H - 1 || last) {
            cb_r.pop_front(4);
        }
    }
}
