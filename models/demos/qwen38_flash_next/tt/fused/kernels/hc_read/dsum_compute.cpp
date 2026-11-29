// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), di reducer (j, g), compute. It sums its worker group's fp32 partials of
// di tile j in fp32 on the SFPU (unpacked straight to the fp32 dest: the FPU would truncate them to tf32). A group
// g > 0 reducer hands that sum to the root (g = 0) as fp32; the root adds the other groups' sums, then applies the
// read's activation to the exact fp32 di and rounds to bf16 once, as the chain does: act = silu(di) for a low-rank
// tile, gains = sigmoid(di) for the inject tile.
//
// batched_dsum (the merged read, QWEN38_HC_READ_V2): the partials are copied into dest 1..3 together and then added
// into dest 0 one by one in the same order: the same fp32 sums (bitwise), fewer unpacker / SFPU inits per partial.
//
// Named compile-time args: cb_dgather, cb_dsub, cb_dfwd, cb_dout, batched_dsum.
// Runtime args: 0 partials in the group, 1 is root, 2 other groups (root), 3 is the inject tile.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "tools/profiler/kernel_profiler.hpp"

using namespace ckernel;

// fp32 dest tiles of one acquire (half of the 8-tile dest with fp32 accumulation): dest 0 the sum, the rest scratch.
constexpr uint32_t FP32_DEST_TILES = 4;

// dest 0 += tiles first .. n - 1 of cb in that order (fp32 on the SFPU). batched: up to FP32_DEST_TILES - 1 tiles are
// copied into dest 1.. under one copy init, then added under one add init; else one tile at a time through dest 1.
template <bool batched>
ALWI void add_tiles_into_dest0(uint32_t cb, uint32_t first, uint32_t n) {
    if constexpr (batched) {
        constexpr uint32_t scratch = FP32_DEST_TILES - 1;
        for (uint32_t k = first; k < n; k += scratch) {
            const uint32_t m = (n - k) < scratch ? (n - k) : scratch;
            copy_tile_init(cb);
            for (uint32_t b = 0; b < m; ++b) {
                copy_tile(cb, k + b, 1 + b);
            }
            add_binary_tile_init();
            for (uint32_t b = 0; b < m; ++b) {
                add_binary_tile(0, 1 + b, 0);
            }
        }
    } else {
        for (uint32_t k = first; k < n; ++k) {
            copy_tile_init(cb);
            copy_tile(cb, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
}

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const bool is_root = get_arg_val<uint32_t>(1) != 0;
    const uint32_t subs = get_arg_val<uint32_t>(2);
    const bool is_gain = get_arg_val<uint32_t>(3) != 0;
    constexpr uint32_t cb_dgather = get_named_compile_time_arg_val("cb_dgather");
    constexpr uint32_t cb_dsub = get_named_compile_time_arg_val("cb_dsub");
    constexpr uint32_t cb_dfwd = get_named_compile_time_arg_val("cb_dfwd");
    constexpr uint32_t cb_dout = get_named_compile_time_arg_val("cb_dout");
    constexpr bool batched = get_named_compile_time_arg_val("batched_dsum") != 0;

    unary_op_init_common(cb_dgather, cb_dout);
    cb_wait_front(cb_dgather, count);
    tile_regs_acquire();
    {
        DeviceZoneScopedN("dsum-group");
        copy_tile_init(cb_dgather);
        copy_tile(cb_dgather, 0, 0);
        add_tiles_into_dest0<batched>(cb_dgather, 1, count);
    }
    cb_pop_front(cb_dgather, count);

    if (!is_root) {
        tile_regs_commit();
        pack_reconfig_data_format(cb_dfwd);
        cb_reserve_back(cb_dfwd, 1);
        tile_regs_wait();
        pack_tile(0, cb_dfwd);
        tile_regs_release();
        cb_push_back(cb_dfwd, 1);
        return;
    }

    cb_wait_front(cb_dsub, subs);
    {
        DeviceZoneScopedN("dsum-root");
        add_tiles_into_dest0<batched>(cb_dsub, 0, subs);
        if (is_gain) {
            sigmoid_tile_init();
            sigmoid_tile(0);
        } else {
            silu_tile_init();
            silu_tile(0);
        }
    }
    tile_regs_commit();
    cb_reserve_back(cb_dout, 1);
    tile_regs_wait();
    pack_tile(0, cb_dout);
    tile_regs_release();
    cb_push_back(cb_dout, 1);
    cb_pop_front(cb_dsub, subs);
}
