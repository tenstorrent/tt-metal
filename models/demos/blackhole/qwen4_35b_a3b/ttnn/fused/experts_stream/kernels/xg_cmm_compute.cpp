// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert gate|up matmul + SwiGLU for SHORT in0 tiles (TRISC): custom_mm (M = ROWS <= 8) with an SFPU-only
// epilogue, the form of the gpt_oss union kernel
// (models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_union_compute.cpp, DENSE_SILU) for Qwen4 SwiGLU:
//   for each active expert j and each (gate, up) column pair this core owns:
//     DST0 = x . Wg[:, col]; DST1 = x . Wu[:, col]            (custom_mm, DefaultSplitAcc: partials merged by the
//     finalize of each call) DST2 = scale_j . I                                       (1-tile custom_mm of the scale
//     tile (row r = w[r] in all columns) with the bfp4
//                                                               identity tile: exact, loads the per-row routing weights
//                                                               into DEST, no unpacker format switch)
//     act  = DST2 * silu(DST0) * DST1                          (SFPU row ops on the ROWS live rows only: VectorMode::R,
//     kRowIters)
// NO stock matmul / bcast / reconfig anywhere in this file (audit 1 F1/F2/E7): every non-SFPU op is followed by the
// custom_mm init_short of the next one, the kernel starts with ONE custom_mm_block_init and ends with ONE
// custom_mm_block_uninit, one constexpr kCt everywhere (E6). The expert count A comes from the reader through cb_meta
// (already clamped there, E5).
//
// compile args: [cb_x, cb_w, cb_meta, cb_sc, cb_id, cb_act, kt, pairs]; defines: ROWS (1, 2, 4, 8).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"

#ifndef ROWS
#error "ROWS (the in0 tile height) must be defined"
#endif
#if defined(USE_STOCK_BCAST) || defined(NO_EPI) || defined(STREAM_ONLY)
#error "xg_cmm_compute.cpp has exactly one form: custom_mm + SFPU-only epilogue"
#endif

// one SFPU iteration covers 2 rows of a 16-wide face; ROWS <= 4 still runs 2 iterations (the SFPU row ops need at least
// that)
constexpr uint32_t kRowIters = ROWS <= 4 ? 2 : ROWS / 2;

ALWI void silu_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, kRowIters), idst, VectorMode::R));
}
ALWI void mul_rows(uint32_t a, uint32_t b, uint32_t out) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, kRowIters, DST_ACCUM_MODE),
        a,
        b,
        out,
        VectorMode::R)));
}

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_act = get_compile_time_arg_val(5);
    constexpr uint32_t kt = get_compile_time_arg_val(6);
    constexpr uint32_t pairs = get_compile_time_arg_val(7);

    constexpr bool kTranspose = false;
    constexpr auto kLayout = CustomMmDestLayout::DefaultSplitAcc;
    constexpr uint32_t kCt = 1;  // output tiles per call: the same value in init, init_short and every execute
    custom_mm_block_init<kTranspose, kLayout>(cb_x, cb_w, cb_act, kCt);

    cb_wait_front(cb_meta, 1);
    const uint32_t num_sel = read_tile_value(cb_meta, 0, 0);
    cb_wait_front(cb_x, kt);
    cb_wait_front(cb_id, 1);

    for (uint32_t j = 0; j < num_sel; ++j) {
        cb_wait_front(cb_sc, 1);  // the writer pushes the scale tiles one by one, up to score_depth ahead
        for (uint32_t p = 0; p < pairs; ++p) {
            tile_regs_acquire();
            cb_wait_front(cb_w, kt);
            custom_mm_block<kLayout>(cb_x, cb_w, 0, 0, 0, kt);
            cb_pop_front(cb_w, kt);
            cb_wait_front(cb_w, kt);
            custom_mm_block<kLayout>(cb_x, cb_w, 0, 0, 1, kt);
            cb_pop_front(cb_w, kt);
            custom_mm_block_init_short<kTranspose, kLayout>(cb_sc, cb_id, cb_act, kCt);
            custom_mm_block<kLayout>(cb_sc, cb_id, 0, 0, 2, 1);  // row weights -> DST2

            silu_tile_init();
            silu_rows(0);
            mul_binary_tile_init();
            mul_rows(0, 1, 0);
            mul_rows(0, 2, 0);
            tile_regs_commit();

            cb_reserve_back(cb_act, 1);
            tile_regs_wait();
            pack_tile(0, cb_act);
            tile_regs_release();
            cb_push_back(cb_act, 1);

            custom_mm_block_init_short<kTranspose, kLayout>(cb_x, cb_w, cb_act, kCt);
        }
        cb_pop_front(cb_sc, 1);
    }
    cb_pop_front(cb_x, kt);
    cb_pop_front(cb_id, 1);
    custom_mm_block_uninit<kLayout>(cb_act);
}
