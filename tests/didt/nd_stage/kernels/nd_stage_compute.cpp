// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One stage probe per build, selected by ND_PROBE. Each probe drives one part of the Tensix pipeline at
// high duty for `reps` inner passes and leaves a small 32-bit result in cb_out, so a fault in that part
// persists into bytes the dataflow checker compares run-to-run. Probe ids match PROBES in nd_stage_lib.py.
//
// Compile-time args: cb_in0, cb_in1, cb_out, cb_loop, rt, ct, kt, in0_tiles, in1_tiles
// Runtime args:      n_iters, reps

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

#define PROBE_MM_L1ACC 1
#define PROBE_UNPACK_PACK 4

#ifndef ND_PROBE
#error "ND_PROBE must be defined"
#endif

namespace {

// Half-sync fp32 DEST holds four tiles; every probe fills exactly that.
constexpr uint32_t DST_TILES = 4;

ALWI void pack_dst(uint32_t cb) {
    cb_reserve_back(cb, DST_TILES);
    tile_regs_wait();
    for (uint32_t i = 0; i < DST_TILES; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
    cb_push_back(cb, DST_TILES);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_loop = get_compile_time_arg_val(3);
    constexpr uint32_t rt = get_compile_time_arg_val(4);
    constexpr uint32_t ct = get_compile_time_arg_val(5);
    constexpr uint32_t kt = get_compile_time_arg_val(6);
    constexpr uint32_t in0_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t in1_tiles = get_compile_time_arg_val(8);
    static_assert(rt * ct == DST_TILES, "matmul block must fill DEST exactly");

    const uint32_t n_iters = get_arg_val<uint32_t>(0);
    const uint32_t reps = get_arg_val<uint32_t>(1);

    // The inputs are pushed once by the checker and never popped: every iteration re-reads the same tiles.
    cb_wait_front(cb_in0, in0_tiles);
    if constexpr (in1_tiles > 0) {
        cb_wait_front(cb_in1, in1_tiles);
    }

#if ND_PROBE == PROBE_MM_L1ACC
    // The production spill path: every k-sweep packs a partial and the packer adds it onto the slot it
    // packed two blocks earlier (cb_out holds two slots, so blocks alternate between them).
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_block_init(cb_in0, cb_in1, 0, ct, rt, kt);
    for (uint32_t it = 0; it < n_iters; ++it) {
        for (uint32_t b = 0; b < reps; ++b) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                matmul_block(cb_in0, cb_in1, k, k * ct, 0, 0, ct, rt, kt);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, DST_TILES);
            tile_regs_wait();
            pack_reconfig_l1_acc(b >= 2 ? 1 : 0);
            for (uint32_t i = 0; i < DST_TILES; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, DST_TILES);
        }
    }
    pack_reconfig_l1_acc(0);

#elif ND_PROBE == PROBE_UNPACK_PACK
    // Eight int32 tiles circulate cb_in0 -> cb_loop -> ... -> cb_loop -> cb_out, reps passes, with no
    // arithmetic. The host sets cb_in0 and cb_loop to unpack straight into DEST.
    constexpr uint32_t n_tiles = 2 * DST_TILES;
    compute_kernel_hw_startup(cb_in0, cb_out);
    copy_init(cb_in0);
    for (uint32_t it = 0; it < n_iters; ++it) {
        for (uint32_t p = 0; p < reps; ++p) {
            const bool first = p == 0;
            const uint32_t src = first ? cb_in0 : cb_loop;
            const uint32_t dst = p + 1 == reps ? cb_out : cb_loop;
            for (uint32_t b = 0; b < n_tiles / DST_TILES; ++b) {
                if (!first) {
                    cb_wait_front(cb_loop, DST_TILES);
                }
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST_TILES; ++i) {
                    copy_tile(src, (first ? b * DST_TILES : 0) + i, i);
                }
                tile_regs_commit();
                if (!first) {
                    cb_pop_front(cb_loop, DST_TILES);
                }
                pack_dst(dst);
            }
        }
    }

#else
#error "unknown ND_PROBE"
#endif
}
