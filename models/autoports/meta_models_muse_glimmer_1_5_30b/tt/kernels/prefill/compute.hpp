// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute helpers shared by the prefill's layers (compute.cpp) and the drafter's context (ctx_compute.cpp).
#pragma once
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/experimental/add_rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/silu_glu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose_dest.h"

constexpr uint32_t R = PF_R, L0 = PF_L0;
constexpr auto LOFI = ckernel::MathFidelity::LoFi, HIFI2 = ckernel::MathFidelity::HiFi2, HIFI3 = ckernel::MathFidelity::HiFi3, HIFI4 = ckernel::MathFidelity::HiFi4;
// tile indices of the arena regions
constexpr uint32_t X = O_X / 4096, P = O_P / 4096, U = O_U / 4096, WT = O_WT / 4096, RED = O_RED / 4096, SQ = O_SQ / 4096;
constexpr uint32_t BC = O_BC / 4096, QIN = O_Q / 4096, QN = O_NUM / 4096;
constexpr uint32_t XN = O_XN / 2048, CST = O_CST / 2048, CS = O_CS / 2048, AGR = O_AGR / 2048;
constexpr uint32_t XH = 8 * R, ARH = 8 * R, CSH = 4 * R, QH = 4 * R;  // tiles per half-chunk in X, the all-reduce buffers, CS, Q / G
constexpr uint32_t J = CST + 8, M_LT = 9, M_UT = 10, M_Z = 11;  // constant tiles: rows of ones 0..7, all ones, masks

// Out of line: the program must fit the 69 KB kernel-config ring.
#define OUTLINE __attribute__((noinline))

template <ckernel::MathFidelity F>
OUTLINE void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, transpose, ct, rt)));
}
template <ckernel::MathFidelity F>
ALWI void mm(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt,
             uint32_t steps = 1, uint32_t stride = 0) {
    UNPACK(({ for (uint32_t k = 0; k < steps; ++k) llk_unpack_AB_matmul(in0, in1, i0 + k, i1 + k * stride, ct, rt, kt); }));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt, steps)));
}
OUTLINE void out_fmt(uint32_t cb) { pack_reconfig_data_format(cb); }
OUTLINE void bin_fmt(uint32_t a, uint32_t b) { reconfig_data_format(a, b); }
ALWI void to_pack() { tile_regs_commit(); tile_regs_wait(); }
ALWI void put(uint32_t dst, uint32_t cb, uint32_t idx) { pack_tile<true>(dst, cb, idx); }
ALWI void td_wait() { cb_wait_front(CB_TD, 1); cb_pop_front(CB_TD, 1); }
ALWI void tc_push() { cb_reserve_back(CB_TC, 1); cb_push_back(CB_TC, 1); }
// everything packed so far is in L1 before the unpacker goes on
OUTLINE void packed() { cb_reserve_back(CB_TP, 1); cb_push_back(CB_TP, 1); cb_wait_front(CB_TP, 1); cb_pop_front(CB_TP, 1); }
OUTLINE void copy_fmt() { reconfig_data_format_srca(CB_D32); copy_init(CB_D32); }

ALWI uint32_t ctl(uint32_t w) { return read_tile_value(CB_A32, O_CTRL / 4096, w); }

uint32_t s, team, me, role, h0, H = 0;  // H: the half-chunk being worked on

// tile (row i, column c) of the reduce-scatter layout: quarter c / 2, then rows, then 2 columns
constexpr uint32_t qi(uint32_t i, uint32_t c) { return (c / 2) * 2 * R + i * 2 + (c & 1); }

// sums of squares of each token over `cols` tiles from tile `base` of CB_A32, row by row, or over the 8 tiles of the
// reduce-scatter layout in CB_A16 (cols = 0): SQ (one tile per row) -> U (row i = the 32 tokens of tile row i)
OUTLINE void token_sums(uint32_t base, uint32_t cols) {
    const uint32_t cb = cols ? CB_A32 : CB_A16;
    auto idx = [&](uint32_t i, uint32_t c) { return base + (cols ? i * cols + c : qi(i, c)); };
    bin_fmt(cb, cb);
    mul_init(cb, cb, true);
    out_fmt(CB_A32);
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < (cols ? cols : 8); ++c) mul_tiles(cb, cb, idx(i, c), idx(i, c), 0);
        to_pack();
        put(0, CB_A32, SQ + i);
        tile_regs_release();
    }
    packed();
}
// U -> team reduction -> BC (one tile per row: every column = 1 / rms of the token)
OUTLINE void norm_scale(uint32_t eps) {
    mm_init<HIFI4>(CB_A16, CB_A32, 1, 1, 1, 1);
    out_fmt(CB_A32);
    tile_regs_acquire();
    for (uint32_t i = 0; i < R; ++i) mm<HIFI4>(CB_A16, CB_A32, CST + i, SQ + i, 0, 1, 1, 1);
    to_pack();
    put(0, CB_A32, U);
    tile_regs_release();
    tc_push();
    if (s == 25) {
        td_wait();
        bin_fmt(CB_A32, CB_A32);
        add_init(CB_A32, CB_A32, true);
        tile_regs_acquire();
        for (uint32_t p = 0; p < 26; p += 2) add_tiles(CB_A32, CB_A32, RED + p, RED + p + 1, 0);
        add_rsqrt_tile_init();
        add_rsqrt_tile<false, VectorMode::RC, 8, false, 0x391d89d9 /* 1 / 6656 */>(0, eps);
        transpose_dest_init<true>();
        transpose_dest<true>(0);
        to_pack();
        put(0, CB_A32, WT);
        tile_regs_release();
        tc_push();
    }
    td_wait();
    mm_init<HIFI4>(CB_A32, CB_A16, 0, 1, 1, 1);
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        mm<HIFI4>(CB_A32, CB_A16, WT, CST + i, 0, 1, 1, 1);
        to_pack();
        put(0, CB_A32, BC + i);
        tile_regs_release();
    }
    packed();
}
constexpr uint32_t EPS5 = 0x3727c5ac, EPS8 = 0x322bcc77;  // 1e-5, 1e-8

// groups of n tiles left before a ring wraps, seen from its read pointer (unpack thread)
ALWI uint32_t groups_left(uint32_t cb, uint32_t n) {
    uint32_t left = 0;
    UNPACK(({
        const auto& c = get_local_cb_interface(cb);
        left = (c.fifo_limit - c.fifo_rd_ptr) / (n * c.fifo_page_size);
    }));
    return left;
}
// tile index of group g behind the read pointer
ALWI uint32_t at_group(uint32_t g, uint32_t left) { return g * 24 - (g >= left ? W_SLOTS * 24 : 0); }

ALWI void w_wait(uint32_t groups) { if (!(DBG & 2)) cb_wait_front(CB_W, groups * 24); }
ALWI void w_pop(uint32_t groups) { if (!(DBG & 2)) cb_pop_front(CB_W, groups * 24); }

// q or k of the core's rows: rms over 128 dims, scale, rope -> Q2 (bf16) or KO (bfp8)
template <uint32_t QK_SCALE, uint32_t QK_EPS>
void qk_norm(bool rope, uint32_t cb_out, uint32_t out) {
    token_sums(QIN + H * QH, 4);
    mm_init<HIFI4>(CB_A32, CB_A16, 0, 1, 1, 1);
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        mm<HIFI4>(CB_A32, CB_A16, SQ + i, J, 0, 1, 1, 1);
        add_rsqrt_tile_init();
        add_rsqrt_tile<false, VectorMode::RC, 8, false, QK_SCALE>(0, QK_EPS);
        MATH((llk_math_matmul_init<HIFI4, MM_THROTTLE>(CB_A32, CB_A16, 0, 1, 1)));
        to_pack();
        put(0, CB_A32, BC + i);
        tile_regs_release();
    }
    packed();
    bin_fmt(CB_A32, CB_A32);
    mul_init(CB_A32, CB_A32, true);
    out_fmt(rope ? CB_A32 : cb_out);
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) mul_tiles(CB_A32, CB_A32, QIN + H * QH + i * 4 + d, BC + i, d);
        to_pack();
        for (uint32_t d = 0; d < 4; ++d) put(d, rope ? CB_A32 : cb_out, (rope ? QN : out) + i * 4 + d);
        tile_regs_release();
    }
    packed();
#ifdef O_GN  // the drafter's k_norm has a gain: 4 tiles, every row the same
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) mul_tiles(CB_A32, CB_A32, QN + i * 4 + d, O_GN / 4096 + d, d);
        to_pack();
        for (uint32_t d = 0; d < 4; ++d) put(d, CB_A32, QN + i * 4 + d);
        tile_regs_release();
    }
    packed();
#endif
    if (rope) {
        bin_fmt(CB_A32, CB_A16);
        out_fmt(cb_out);
        for (uint32_t i = 0; i < R; ++i) {
            for (uint32_t d = 0; d < 2; ++d) {
                const uint32_t a = QN + i * 4 + d, b = a + 2, c = CS + H * CSH + i * 4 + d, sn = c + 2;
                mul_init(CB_A32, CB_A16, true);
                tile_regs_acquire();
                mul_tiles(CB_A32, CB_A16, a, c, 0);
                mul_tiles(CB_A32, CB_A16, b, sn, 1);
                mul_tiles(CB_A32, CB_A16, b, c, 2);
                mul_tiles(CB_A32, CB_A16, a, sn, 3);
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 0);
                add_binary_tile_init();
                add_binary_tile(2, 3, 2);
                to_pack();
                put(0, cb_out, out + i * 4 + d);
                put(2, cb_out, out + i * 4 + d + 2);
                tile_regs_release();
            }
        }
        packed();
    }
}
