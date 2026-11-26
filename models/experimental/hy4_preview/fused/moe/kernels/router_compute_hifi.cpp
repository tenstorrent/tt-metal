// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Router scores of the Hy4 decode MoE program (TRISC) through hifi_mm (fused/moe/program.py router_mm): what
// router_compute.cpp computes (this core's tile column of the router, 32 experts: logits = x . W[:, column] over the
// 192 K tiles, scores = sigmoid(logits), one FP32 [ROWS, 32] tile) with the row matmul of the expert kernels at all
// four fidelity phases (fused/fidelity/kernels/hifi_mm.h: the whole BF16 x BF16 product, as the standard matmul at
// HiFi4) and FP32 accumulation. The standard matmul is bound by its own instruction stream here (31 us for the 192
// tiles with the weights resident, log mlpt_rt_noread); this form multiplies 8 rows per MVMUL.
//
// ROUTER_PLAIN: one accumulator per output face (CustomMmDestLayout::Default), every K tile added in order; otherwise
// the two K faces of a tile accumulate apart (DefaultSplitAcc: the MVMULs run back to back) and are added once at
// the end, in FP32 in the SFPU (hifi_mm_merge): the sum is the same up to the order of its additions.
// ROUTER_DRAIN: as router_compute.cpp (the weight stream is always taken).
//
// compile-time args: [cb_x, cb_w, cb_out, x_tiles, kb]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "models/experimental/hy4_preview/fused/fidelity/kernels/hifi_mm.h"

// (A probe that stamped the wall clock from these threads timed out on the board at its first run, 2026-11-20
// 03:44 UTC, log mlpt_rt_rcs_plain: do not read RISCV_DEBUG_REG_WALL_CLOCK_L or store into L1 words from a compute
// thread here without first proving it in a kernel of its own. It is removed.)

void kernel_main() {
#ifdef HY4_LAUNCH_ONLY  // measurement only: what launching this program costs
    return;
#endif
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t x_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t kb = get_compile_time_arg_val(4);
    constexpr uint32_t passes = 4;  // phases 0..3: HiFi4

#if ROWS == 16
    // 16 token rows (program.py rows=16): x and the score tile are [16, 32] tiles through hifi_mm16 at the four
    // phases (one accumulator per output row group, every K tile added in order: ROUTER_PLAIN's order whether it is
    // set or not), the sigmoid over the 16 rows of both faces
    constexpr auto dest_layout = CustomMmDestLayout::Default;
    hifi_mm16_block_init<passes, 1, dest_layout>(cb_x, cb_w, cb_out, 1);
#else
#ifdef ROUTER_PLAIN
    constexpr auto dest_layout = CustomMmDestLayout::Default;
#else
    constexpr auto dest_layout = CustomMmDestLayout::DefaultSplitAcc;
#endif
    hifi_mm_block_init<passes, 1, false, dest_layout>(cb_x, cb_w, cb_out, 1);
    hifi_mm_merge_init();
#endif

    uint32_t go = 0;
    UNPACK(go = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(go = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(go = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    if (go == 0) {
#ifdef ROUTER_DRAIN  // the reader streams whatever happens: take its blocks so that it ends
        for (uint32_t k0 = 0; k0 < x_tiles; k0 += kb) {
            cb_wait_front(cb_w, kb);
            cb_pop_front(cb_w, kb);
        }
#endif
#ifdef HY4_END_MARKS  // (test only) the unpack thread ended without a start word: the core's sync word 13
        UNPACK((*reinterpret_cast<volatile uint32_t*>(HY4_SYNC + 4 * 13) = 0xE0D10000u | x_tiles));
#endif
        hifi_mm_block_uninit<dest_layout>(cb_out);
        return;
    }

    cb_wait_front(cb_x, x_tiles);
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < x_tiles; k0 += kb) {
        cb_wait_front(cb_w, kb);
#if ROWS == 16
        hifi_mm16_block<dest_layout, false>(cb_x, cb_w, k0, 0, 0, kb, 1);
#else
        hifi_mm_block<passes, dest_layout, false>(cb_x, cb_w, k0, 0, 0, kb, 1);
#endif
        cb_pop_front(cb_w, kb);
    }
#if !defined(ROUTER_PLAIN) && ROWS != 16
    hifi_mm_merge<1, dest_layout>();
#endif
    sigmoid_tile_init();
    sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, ROWS <= 4 ? 2 : ROWS / 2>(0);
    tile_regs_commit();
    cb_reserve_back(cb_out, 1);
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
#ifdef HY4_END_MARKS  // (test only) the unpack thread ended after the matmul
    UNPACK((*reinterpret_cast<volatile uint32_t*>(HY4_SYNC + 4 * 13) = 0xE0D20000u | x_tiles));
#endif
    hifi_mm_block_uninit<dest_layout>(cb_out);
}
