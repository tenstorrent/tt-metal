// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// MEASUREMENT ONLY: one core, in0 [rt x k tiles] (row-major) @ in1 [k x ct tiles] into DST, fp32 DEST half sync, LoFi.
// mode 0: matmul_block_k (the K loop inside one call), 1: custom_mm (full [32, 32] in0), 2: matmul_block a K step,
// 3: matmul_block_k<row_mop = true> (Blackhole row MOP: one reuse row, rt or ct 1).
// Zones MM-A (reps blocks) and MM-B (4 x reps) on every TRISC: the steady state is their difference. Then one more
// block is packed to c_16. CT args: rt, ct, k, reps, mode
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t rt = get_compile_time_arg_val(0), ct = get_compile_time_arg_val(1),
                       k = get_compile_time_arg_val(2);
    constexpr uint32_t reps = get_compile_time_arg_val(3), mode = get_compile_time_arg_val(4);
    constexpr uint32_t in0 = tt::CBIndex::c_0, in1 = tt::CBIndex::c_1, out = tt::CBIndex::c_16;
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);
    if constexpr (mode == 1) {
        custom_mm_block_init(in0, in1, out, ct);
    } else if constexpr (mode == 3) {
        matmul_block_init<true>(in0, in1, false, ct, rt, k);
        pack_init(out);
    } else {
        matmul_block_init(in0, in1, false, ct, rt, k);
        pack_init(out);
    }
    auto block = [&]() {
        if constexpr (mode == 0) {
            matmul_block_k(in0, in1, 0, 0, 0, false, ct, rt, k, k, ct);
        } else if constexpr (mode == 3) {
            matmul_block_k<true>(in0, in1, 0, 0, 0, false, ct, rt, k, k, ct);
        } else if constexpr (mode == 1) {
            custom_mm_block(in0, in1, 0, 0, 0, k, ct, rt);
        } else {
            for (uint32_t kk = 0; kk < k; ++kk) {
                matmul_block(in0, in1, kk, kk * ct, 0, false, ct, rt, k);
            }
        }
    };
    cb_wait_front(in0, rt * k);
    cb_wait_front(in1, k * ct);
    auto run = [&](uint32_t n) {
        for (uint32_t r = 0; r < n; ++r) {
            tile_regs_acquire();
            block();
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }
    };
    {
        DeviceZoneScopedN("MM-A");
        run(reps);
    }
    {
        DeviceZoneScopedN("MM-B");
        run(4 * reps);
    }
    tile_regs_acquire();
    block();
    tile_regs_commit();
    cb_reserve_back(out, rt * ct);
    tile_regs_wait();
    for (uint32_t i = 0; i < rt * ct; ++i) {
        pack_tile(i, out);
    }
    tile_regs_release();
    cb_push_back(out, rt * ct);
}
