// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefill compute kernel of the 104 matmul cores: core (stream s, team t) holds R tile rows x 8 tile columns of the
// residual and runs all layers. Static buffers live in one arena seen through three CB ids (A32: fp32 through the FPU,
// D32: fp32 straight to DEST, A16: bf16) and are addressed by tile index; ordering between the threads and with the
// data-movement RISC goes through token CBs (TD: data arrived, TC: compute done, TP: packed, this core).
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
constexpr auto LOFI = ckernel::MathFidelity::LoFi, HIFI2 = ckernel::MathFidelity::HiFi2, HIFI4 = ckernel::MathFidelity::HiFi4;
// tile indices of the arena regions
constexpr uint32_t X = O_X / 4096, P = O_P / 4096, U = O_U / 4096, WT = O_WT / 4096, RED = O_RED / 4096, SQ = O_SQ / 4096;
constexpr uint32_t BC = O_BC / 4096, NW = O_NW / 4096, QIN = O_Q / 4096, GIN = O_G / 4096, NUM = O_NUM / 4096;
constexpr uint32_t MRG = O_MRG / 4096, QN = O_NUM / 4096;
constexpr uint32_t XN = O_XN / 2048, CST = O_CST / 2048, CS = O_CS / 2048, ARO = O_ARO / 2048, RSI = O_RSI / 2048;
constexpr uint32_t AGR = O_AGR / 2048, Q2 = O_Q2 / 2048, P4 = O_P4 / 2048;
constexpr uint32_t XH = 8 * R, ARH = 8 * R, CSH = 4 * R, QH = 4 * R;  // tiles per half-chunk in X, the all-reduce buffers, CS, Q / G
constexpr uint32_t J = CST + 8, M_LT = 9, M_UT = 10, M_Z = 11;  // constant tiles: rows of ones 0..7, all ones, masks

template <ckernel::MathFidelity F>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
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
ALWI void out_fmt(uint32_t cb) { pack_reconfig_data_format(cb); }
ALWI void bin_fmt(uint32_t a, uint32_t b) { reconfig_data_format(a, b); }
ALWI void to_pack() { tile_regs_commit(); tile_regs_wait(); }
ALWI void put(uint32_t dst, uint32_t cb, uint32_t idx) { pack_tile<true>(dst, cb, idx); }
ALWI void td_wait() { cb_wait_front(CB_TD, 1); cb_pop_front(CB_TD, 1); }
ALWI void tc_push() { cb_reserve_back(CB_TC, 1); cb_push_back(CB_TC, 1); }
// everything packed so far is in L1 before the unpacker goes on
ALWI void packed() { cb_reserve_back(CB_TP, 1); cb_push_back(CB_TP, 1); cb_wait_front(CB_TP, 1); cb_pop_front(CB_TP, 1); }
ALWI void copy_fmt() { reconfig_data_format_srca(CB_D32); copy_init(CB_D32); }

ALWI uint32_t ctl(uint32_t w) { return read_tile_value(CB_A32, O_CTRL / 4096, w); }

uint32_t s, team, me, role, h0, H = 0;  // H: the half-chunk being worked on

// sums of squares of each token over `cols` tiles: SQ (one tile per row) -> U (row i = the 32 tokens of tile row i)
template <typename F>
ALWI void token_sums(uint32_t cb, uint32_t cols, F idx) {
    bin_fmt(cb, cb);
    mul_init(cb, cb, true);
    out_fmt(CB_A32);
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < cols; ++c) mul_tiles(cb, cb, idx(i, c), idx(i, c), 0);
        to_pack();
        put(0, CB_A32, SQ + i);
        tile_regs_release();
    }
    packed();
}
// U -> team reduction -> BC (one tile per row: every column = 1 / rms of the token)
void norm_scale(uint32_t eps) {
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

// out = X * BC, 4 tiles per DEST section
void scale_x(uint32_t cb_out, uint32_t out) {
    bin_fmt(CB_A32, CB_A32);
    mul_init(CB_A32, CB_A32, true);
    out_fmt(cb_out);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < 8; c += 4) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; ++t) mul_tiles(CB_A32, CB_A32, X + H * XH + i * 8 + c + t, BC + i, t);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) put(t, cb_out, out + i * 8 + c + t);
            tile_regs_release();
        }
    }
}
void pre_norm() {
    token_sums(CB_A32, 8, [](uint32_t i, uint32_t c) { return X + H * XH + i * 8 + c; });
    norm_scale(EPS5);
    scale_x(CB_A16, XN);
    tc_push();
}

// groups left before the weight ring wraps, seen from its read pointer (unpack thread)
ALWI uint32_t groups_left() {
    uint32_t left = 0;
    UNPACK(({
        const auto& c = get_local_cb_interface(CB_W);
        left = (c.fifo_limit - c.fifo_rd_ptr) / (24 * c.fifo_page_size);
    }));
    return left;
}
// tile index of group g behind the read pointer
ALWI uint32_t at_group(uint32_t g, uint32_t left) { return g * 24 - (g >= left ? W_SLOTS * 24 : 0); }

// Ring blocks added up in DEST before the fp32 pack: packing with L1 accumulation costs about as much as the product
// of one 6 to 8 K-tile block. BB blocks at a time; IN_SLOTS and the blocks of every stage are multiples of it, so a batch never wraps.
struct Blk { uint32_t in, k; };  // first activation tile; first K-tile counted from the weight CB's read pointer

// sum over the batch of [R, ks] x [ks, cols], weight groups from the read pointer on; added up in P + base
template <ckernel::MathFidelity F>
ALWI void mm_batch(uint32_t ks, uint32_t cols, const Blk (&blk)[BB], uint32_t left, uint32_t base) {
    const uint32_t ct = cols == 8 ? 4 : 3, kg = 24 / cols;
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < cols; c += ct) {
            tile_regs_acquire();
            if (!(DBG & 1)) for (const Blk& q : blk) {  // DBG: bounds for PREFILL.md, 1 no products, 2 no weight stream
                for (uint32_t k = 0; k < ks;) {
                    const uint32_t kk = q.k + k, o = kk % kg, n = kg - o < ks - k ? kg - o : ks - k;
                    mm<F>(CB_IN, CB_W, q.in + i * ks + k, at_group(kk / kg, left) + o * cols + c, 0, ct, 1, ks, n, cols);
                    k += n;
                }
            }
            to_pack();
            for (uint32_t t = 0; t < ct; ++t) put(t, CB_A32, P + base + i * cols + c + t);
            tile_regs_release();
        }
    }
}
// Matmul over the activation ring: 26 blocks of ks K-tiles; `sets` weight matrices of `cols` columns share them, their
// groups interleaved block by block (weights.cpp).
template <ckernel::MathFidelity F>
void mm_ring(uint32_t ks, uint32_t cols, uint32_t sets) {
    const uint32_t gb = ks * cols / 24, kg = 24 / cols;  // groups per block and matrix, K-tiles per group
    mm_init<F>(CB_IN, CB_W, 0, cols == 8 ? 4 : 3, 1, ks);
    out_fmt(CB_A32);
    pack_reconfig_l1_acc(0);
    for (uint32_t b = 0; b < 26; b += BB) {
        cb_wait_front(CB_IN, BB * 8 * R);
        if (!(DBG & 2)) cb_wait_front(CB_W, BB * sets * gb * 24);
        const uint32_t left = groups_left();
        for (uint32_t m = 0; m < sets; ++m) {
            Blk blk[BB];
            for (uint32_t q = 0; q < BB; ++q) blk[q] = {q * 8 * R, (q * sets + m) * gb * kg};
            mm_batch<F>(ks, cols, blk, left, m * cols * R);
        }
        if (b == 0) pack_reconfig_l1_acc(1);
        cb_pop_front(CB_IN, BB * 8 * R);
        if (!(DBG & 2)) cb_pop_front(CB_W, BB * sets * gb * 24);
    }
    pack_reconfig_l1_acc(0);
}
// o_proj: 8 blocks of 4 K-tiles from head h0 on, 3 K-tiles to a group, the last group of head 7 padded
template <ckernel::MathFidelity F>
void mm_o() {
    const uint32_t n = (4 * h0) % 3 ? 12 : 11;
    mm_init<F>(CB_IN, CB_W, 0, 4, 1, 4);
    out_fmt(CB_A32);
    pack_reconfig_l1_acc(0);
    uint32_t k = (4 * h0) % 3, popped = 0;  // K position in the group sequence
    for (uint32_t b = 0; b < 8; b += BB) {
        Blk blk[BB];
        uint32_t need = 0;
        for (uint32_t q = 0; q < BB; ++q) {
            blk[q] = {q * 8 * R, k - 3 * popped};
            need = (k + 4 + 2) / 3 - popped;
            k += (h0 + b + q) % 8 == 7 ? 5 : 4;
        }
        cb_wait_front(CB_IN, BB * 8 * R);
        if (!(DBG & 2)) cb_wait_front(CB_W, need * 24);
        mm_batch<F>(4, 8, blk, groups_left(), 0);
        if (b == 0) pack_reconfig_l1_acc(1);
        const uint32_t full = b + BB == 8 ? n : k / 3;
        cb_pop_front(CB_IN, BB * 8 * R);
        if (!(DBG & 2)) cb_pop_front(CB_W, (full - popped) * 24);
        popped = full;
    }
    pack_reconfig_l1_acc(0);
}

// tile (row i, column c) of the reduce-scatter layout: quarter c / 2, then rows, then 2 columns
constexpr uint32_t qi(uint32_t i, uint32_t c) { return (c / 2) * 2 * R + i * 2 + (c & 1); }

// partial at P -> the reduce-scatter's buffers of this half-chunk
void ar_pack() {
    copy_fmt();
    out_fmt(CB_A16);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < 8; c += 4) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; ++t) copy_tile(CB_D32, P + i * 8 + c + t, t);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) {
                const uint32_t q = (c + t) / 2;
                put(t, CB_A16, H * ARH + (q == me ? RSI + me * 2 * R + i * 2 + (t & 1) : ARO + qi(i, c + t)));
            }
            tile_regs_release();
        }
    }
    packed();
    tc_push();
}
// the four chips' quarters -> this chip's quarter of the sum
void ar_sum(uint32_t h) {
    td_wait();
    bin_fmt(CB_A16, CB_A16);
    add_init(CB_A16, CB_A16, true);
    out_fmt(CB_A16);
    const uint32_t in0 = h * ARH + RSI, out = h * ARH + AGR + me * 2 * R;
    for (uint32_t t = 0; t < 2 * R; t += 2) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 2; ++d) {
            add_tiles(CB_A16, CB_A16, in0 + t + d, in0 + 2 * R + t + d, d);
            add_tiles(CB_A16, CB_A16, in0 + 4 * R + t + d, in0 + 6 * R + t + d, d);
        }
        to_pack();
        for (uint32_t d = 0; d < 2; ++d) put(d, CB_A16, out + t + d);
        tile_regs_release();
    }
    tc_push();
}
void post_norm() {
    td_wait();  // all-gather complete
    token_sums(CB_A16, 8, [](uint32_t i, uint32_t c) { return AGR + H * ARH + qi(i, c); });
    norm_scale(EPS8);
    // S = (1 / rms) x (1 + w): row 0 of the weight tiles against column 0 of BC
    mm_init<HIFI4>(CB_A32, CB_A32, 0, 4, 1, 1);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < 8; c += 4) {
            tile_regs_acquire();
            mm<HIFI4>(CB_A32, CB_A32, BC + i, NW + c, 0, 4, 1, 1);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) put(t, CB_A32, P + i * 8 + c + t);
            tile_regs_release();
        }
    }
    packed();
    bin_fmt(CB_A32, CB_A16);
    mul_init(CB_A32, CB_A16, true);
    pack_reconfig_l1_acc(1);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < 8; c += 4) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; ++t) mul_tiles(CB_A32, CB_A16, P + i * 8 + c + t, AGR + H * ARH + qi(i, c + t), t);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) put(t, CB_A32, X + H * XH + i * 8 + c + t);
            tile_regs_release();
        }
    }
    pack_reconfig_l1_acc(0);
    packed();
}

// q or k of the core's rows: rms over 128 dims, scale, rope -> Q2 (bf16) or KO (bfp8)
template <uint32_t QK_SCALE, uint32_t QK_EPS>
void qk_norm(bool rope, uint32_t cb_out, uint32_t out) {
    token_sums(CB_A32, 4, [](uint32_t i, uint32_t c) { return QIN + H * QH + i * 4 + c; });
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

struct Seg { uint32_t p0, p1; };
struct Rows { uint32_t nseg, pos[R], seg_of[R]; Seg seg[R]; } rows[NH];  // a half has R blocks, so at most R segments

// 2^(m - 1) = C0 + C1 m + C2 m^2 on [1, 2), relative error 1.8e-3
constexpr uint32_t EXP_C2 = 0x3eac3526, EXP_C1 = 0xbc69e658, EXP_C0 = 0x3f2df91e;
#ifdef TRISC_PACK
// exp(x), |x| < 88, with 1.4e-3 rms relative error before the bf16 rounding (2.1e-3 after; the exact exp rounded to bf16
// has 1.7e-3): z = round(256 (x / ln2 + 127)) holds exponent and 8 mantissa bits, a quadratic in m = 1 + frac corrects
// 1 + frac to 2^frac. Two vectors interleaved, 10 instructions each. Runs on the pack thread.
inline void fast_exp_init() {  // ADDR_MOD_6 / 7: the pack thread's invariants, dest += 2 / 0
    sfpu::_sfpu_load_config32_(p_sfpu::LREG12, 0x43b8, 0xaa3b);  // 256 / ln2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG13, 0x46fe, 0x0000);  // 256 * 127
    sfpu::_sfpu_load_config32_(p_sfpu::LREG14, EXP_C2 >> 16, EXP_C2 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, EXP_C1 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, EXP_C1 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, EXP_C0 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, EXP_C0 & 0xFFFF);
    load_replay_buf<NoExec>(0, 20, [] {
        constexpr uint32_t A = p_sfpu::LREG0, A1 = p_sfpu::LREG1, A2 = p_sfpu::LREG2;
        constexpr uint32_t B = p_sfpu::LREG3, B1 = p_sfpu::LREG4, B2 = p_sfpu::LREG5;
        TTI_SFPLOAD(A, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOAD(B, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
        TTI_SFPMAD(A, p_sfpu::LREG12, p_sfpu::LREG13, A, 0);
        TTI_SFPMAD(B, p_sfpu::LREG12, p_sfpu::LREG13, B, 0);
        TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, A, A, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, B, B, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFPSHFT(15, 0, A, 1);
        TTI_SFPSHFT(15, 0, B, 1);
        TTI_SFPSETEXP(127, A, A1, 1);  // m
        TTI_SFPSETEXP(127, B, B1, 1);
        TTI_SFPMAD(A1, p_sfpu::LREG14, p_sfpu::LREG6, A2, 0);
        TTI_SFPMAD(B1, p_sfpu::LREG14, p_sfpu::LREG6, B2, 0);
        TTI_SFPMAD(A2, A1, p_sfpu::LREG7, A1, 0);
        TTI_SFPMAD(B2, B1, p_sfpu::LREG7, B1, 0);
        TTI_SFPSETEXP(0, A1, A, 2);  // mantissa of 2^frac under the exponent bits of z
        TTI_SFPSETEXP(0, B1, B, 2);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, A, A, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, B, B, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFPSTORE(A, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPSTORE(B, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
}
inline void fast_exp_face() {
    TTI_REPLAY(0, 20, 0, 0);
    TTI_REPLAY(0, 20, 0, 0);
    TTI_REPLAY(0, 20, 0, 0);
    TTI_REPLAY(0, 20, 0, 0);
}
#endif
ALWI void exp_init() {
#if EXP_FAST
    PACK((fast_exp_init()));
#else
    exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
#endif
}
ALWI void exp_tiles(uint32_t n) {  // DEST tiles 0..n-1, before they are packed
#if EXP_FAST
    PACK(({ for (uint32_t t = 0; t < n; ++t) _llk_math_eltwise_unary_sfpu_params_(fast_exp_face, t, VectorMode::RC); }));
#else
    for (uint32_t t = 0; t < n; ++t) exp_packthread_tile<false, false, InputClamping::ClampToNegative, 8, false>(t);
#endif
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
}

// home core of a head, sigmoid(gate) -> G. On the math thread, so the pack thread's exp must be finished.
void gate_sigmoid() {
    packed();
    copy_fmt();
    out_fmt(CB_A32);
    pack_reconfig_l1_acc(0);
    for (uint32_t t = 0; t < 4 * R; t += 4) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) copy_tile(CB_D32, GIN + H * QH + t + d, d);
        sigmoid_tile_init();
        for (uint32_t d = 0; d < 4; ++d) sigmoid_tile(d);
        to_pack();
        for (uint32_t d = 0; d < 4; ++d) put(d, CB_A32, GIN + H * QH + t + d);
        tile_regs_release();
    }
    packed();
}
// home core of a head: the three shares -> sum(e v) * (sigmoid(gate) / sum(e)) -> xn (K-tiles of o_proj)
void merge_heads() {
    td_wait();
    copy_fmt();
    out_fmt(CB_A32);
    for (uint32_t i = 0; i < R; ++i) {
        const uint32_t t = 4 * R + i;
        tile_regs_acquire();
        copy_tile(CB_D32, NUM + t, 0);
        copy_tile(CB_D32, MRG + t, 1);
        copy_tile(CB_D32, MRG + 5 * R + t, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        recip_tile_init();
        recip_tile(0);
        to_pack();
        put(0, CB_A32, BC + i);
        tile_regs_release();
        copy_init(CB_D32);
    }
    packed();
    bin_fmt(CB_A32, CB_A32);
    mul_init(CB_A32, CB_A32, true);
    const uint32_t f = QIN + H * QH;  // q has been used up
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) mul_tiles(CB_A32, CB_A32, GIN + H * QH + i * 4 + d, BC + i, d);
        to_pack();
        for (uint32_t d = 0; d < 4; ++d) put(d, CB_A32, f + i * 4 + d);
        tile_regs_release();
    }
    packed();
    out_fmt(CB_A16);
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            const uint32_t t = i * 4 + d;
            mul_tiles(CB_A32, CB_A32, NUM + t, f + t, d);
            mul_tiles(CB_A32, CB_A32, MRG + t, f + t, d);
            mul_tiles(CB_A32, CB_A32, MRG + 5 * R + t, f + t, d);
        }
        to_pack();
        for (uint32_t d = 0; d < 4; ++d) put(d, CB_A16, XN + i * 4 + d);
        tile_regs_release();
    }
    tc_push();
}

// this core's share (head role / 3, KV blocks with position % 3 == role % 3): exp-weighted value sums and exp sums.
// The exponential runs on the pack thread while the FPU works on the next tile row.
void attend(bool glob) {
    const Rows& w = rows[H];
    out_fmt(CB_A32);
    for (uint32_t i = 0; i < 5 * R; ++i) {
        tile_regs_acquire();
        to_pack();
        put(0, CB_A32, NUM + i);
        tile_regs_release();
    }
    exp_init();
    for (uint32_t pass = 0; pass < 2; ++pass) {  // blocks of earlier calls, then this chunk's own
        if (pass && role % 3 == 0) {  // while the chunk's own blocks are on their way
            gate_sigmoid();
            exp_init();
        }
        for (uint32_t g = 0; g < w.nseg; ++g) {
            const uint32_t lo = glob ? 0 : (w.seg[g].p0 > 16 ? w.seg[g].p0 - 16 : 0);
            for (uint32_t b = pass ? w.seg[g].p0 : lo; b < (pass ? w.seg[g].p1 : w.seg[g].p0); ++b) {
                cb_wait_front(CB_KV, 32);
                if (b % 3 == role % 3) {
                    uint32_t live = 0, masked = 0;
                    auto mask = [&](uint32_t i, uint32_t t) -> uint32_t {
                        const int32_t e = static_cast<int32_t>(4 * b + t) - static_cast<int32_t>(w.pos[i]);
                        return e > 0 ? M_Z : e == 0 ? M_LT : (!glob && e == -64) ? M_UT : (!glob && e < -64) ? M_Z : 0;
                    };
                    mm_init<ATT_FID>(CB_A16, CB_KV, 1, 4, 1, 4);
                    out_fmt(CB_A16);
                    pack_reconfig_l1_acc(0);
                    for (uint32_t i = 0; i < R; ++i) {
                        const int32_t rel = static_cast<int32_t>(4 * b) - static_cast<int32_t>(w.pos[i]);
                        if (w.seg_of[i] != g || rel > 0 || (!glob && rel + 3 < -64)) continue;
                        live |= 1u << i;
                        for (uint32_t t = 0; t < 4; ++t) masked |= (mask(i, t) != 0) << i;
                        tile_regs_acquire();
                        mm<ATT_FID>(CB_A16, CB_KV, Q2 + i * 4, 0, 0, 4, 1, 4, 4, 4);
                        to_pack();
                        exp_tiles(4);
                        for (uint32_t t = 0; t < 4; ++t) put(t, CB_A16, P4 + i * 4 + t);
                        tile_regs_release();
                    }
                    if (masked) {
                        packed();
                        bin_fmt(CB_A16, CB_A16);
                        mul_init(CB_A16, CB_A16, true);
                        for (uint32_t i = 0; i < R; ++i) {
                            if (!(masked >> i & 1)) continue;
                            tile_regs_acquire();
                            for (uint32_t t = 0; t < 4; ++t) {
                                const uint32_t m = mask(i, t);
                                mul_tiles(CB_A16, CB_A16, P4 + i * 4 + t, m ? CST + m : J, t);
                            }
                            to_pack();
                            for (uint32_t t = 0; t < 4; ++t) put(t, CB_A16, P4 + i * 4 + t);
                            tile_regs_release();
                        }
                    }
                    if (live) {
                        packed();
                        out_fmt(CB_A32);
                        pack_reconfig_l1_acc(1);
                        mm_init<ATT_FID>(CB_A16, CB_KV, 0, 4, 1, 4);
                        for (uint32_t i = 0; i < R; ++i) {
                            if (!(live >> i & 1)) continue;
                            tile_regs_acquire();
                            mm<ATT_FID>(CB_A16, CB_KV, P4 + i * 4, 16, 0, 4, 1, 4, 4, 4);
                            to_pack();
                            for (uint32_t t = 0; t < 4; ++t) put(t, CB_A32, NUM + i * 4 + t);
                            tile_regs_release();
                        }
                        // row sums of the same rounded values: ones have no low mantissa bits, so LoFi equals HiFi2
                        mm_init<LOFI>(CB_A16, CB_A16, 0, 1, 1, 4);
                        for (uint32_t i = 0; i < R; ++i) {
                            if (!(live >> i & 1)) continue;
                            tile_regs_acquire();
                            mm<LOFI>(CB_A16, CB_A16, P4 + i * 4, J, 0, 1, 1, 4, 4, 0);
                            to_pack();
                            put(0, CB_A32, NUM + 4 * R + i);
                            tile_regs_release();
                        }
                    }
                }
                cb_pop_front(CB_KV, 32);
            }
        }
    }
    pack_reconfig_l1_acc(0);
    packed();
    tc_push();
}
// silu(gate) * up -> xn (6 K-tiles of down_proj)
void ffn_act() {
    copy_fmt();
    out_fmt(CB_A16);
    for (uint32_t t = 0; t < 6 * R; t += 2) {
        copy_init(CB_D32);
        tile_regs_acquire();
        copy_tile(CB_D32, P + t, 0);
        copy_tile(CB_D32, P + 6 * R + t, 1);
        copy_tile(CB_D32, P + t + 1, 2);
        copy_tile(CB_D32, P + 6 * R + t + 1, 3);
        silu_glu_tile_init();
        silu_glu_tile(0, 1, 0);
        silu_glu_tile(2, 3, 2);
        to_pack();
        put(0, CB_A16, XN + t);
        put(2, CB_A16, XN + t + 1);
        tile_regs_release();
    }
    tc_push();
}

void kernel_main() {
    s = get_arg_val<uint32_t>(0);
    team = get_arg_val<uint32_t>(1);
    me = get_arg_val<uint32_t>(2);
    role = get_arg_val<uint32_t>(3);
    h0 = get_arg_val<uint32_t>(4);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN, CB_W, CB_A32);
    if (DBG & 8) {  // the weight stream alone
        const uint32_t n = NL * NH * (156 + (s < 24 ? 26 : 0) + ((4 * h0) % 3 ? 12 : 11));
        for (uint32_t g = 0; g < n; ++g) { cb_wait_front(CB_W, 24); cb_pop_front(CB_W, 24); }
        packed();
        tc_push();
        return;
    }
    td_wait();
    for (uint32_t h = 0; h < NH; ++h) {
        const uint32_t c = h * CTRL_BYTES / 4;
        Rows& w = rows[h];
        w.nseg = ctl(c);
        for (uint32_t g = 0; g < w.nseg; ++g) w.seg[g] = {ctl(c + 16 + 4 * g), ctl(c + 17 + 4 * g)};
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t g = team * R + i;
            w.pos[i] = ctl(c + 64 + 4 * (g / 4)) * 4 + g % 4;
            w.seg_of[i] = ctl(c + 64 + 4 * (g / 4) + 2);
        }
    }
    for (H = 0; H < NH; ++H) {
        td_wait();
#if !IN_TENSOR
        const uint32_t x = X + H * XH;
        reconfig_data_format_srca(CB_A16);
        out_fmt(CB_A32);
        tilize_init(CB_A16, 8, CB_A32);
        for (uint32_t i = 0; i < R; ++i) tilize_block(CB_A16, 8, CB_A32, O_P / 2048 + i * 8, x + i * 8);
        tilize_uninit(CB_A16, CB_A32);
        packed();
        token_sums(CB_A32, 8, [](uint32_t i, uint32_t c) { return X + H * XH + i * 8 + c; });
        norm_scale(EPS5);
        scale_x(CB_A32, x);
        packed();
        tc_push();
#endif
    }
    bool pend[2] = {false, false}, summed[2] = {false, false};
    auto sum = [&](uint32_t h) {
        if (pend[h] && !summed[h]) {
            ar_sum(h);
            summed[h] = true;
        }
    };
    auto close = [&](uint32_t h) {  // the open all-reduce of half h, then its post norm
        if (pend[h]) {
            sum(h);
            post_norm();
            pend[h] = summed[h] = false;
        }
    };
    for (uint32_t l = 0; l < NL; ++l) {
        const bool glob = (L0 + l) % 4 == 3;
        for (H = 0; H < NH; ++H) {
            close(H);
            pre_norm();
            if (s < 24) {
                mm_ring<QKVG_FID>(8, 3, 1);
            } else {
                for (uint32_t b = 0; b < 26; ++b) { cb_wait_front(CB_IN, 8 * R); cb_pop_front(CB_IN, 8 * R); }
            }
            packed();
            if (NH == 2) sum(1 - H);
            tc_push();  // q, k, v, gate columns ready to go
            td_wait();  // this core's inputs have arrived
            if (role < 24) {
                qk_norm<0x3d88be71 /* 1 / 3.87^2 */, 0x38b33ba5 /* 1e-5 * 128 / 3.87^2 */>(!glob, CB_A16, Q2);
                attend(glob);
                if (role % 3 == 0) merge_heads();
            } else if (role == 24) {
                qk_norm<0x3c000000 /* 1 / 128 */, EPS5>(!glob, CB_KO, 0);
                tc_push();
            } else {
                copy_fmt();
                out_fmt(CB_KO);
                for (uint32_t i = 0; i < R; ++i) {
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < 4; ++d) copy_tile(CB_D32, QIN + H * QH + i * 4 + d, d);
                    to_pack();
                    for (uint32_t d = 0; d < 4; ++d) put(d, CB_KO, i * 4 + d);
                    tile_regs_release();
                }
                tc_push();
            }
            mm_o<O_FID>();
            packed();
            ar_pack();
            pend[H] = true;
        }
        for (H = 0; H < NH; ++H) {
            close(H);
            pre_norm();
            mm_ring<GU_FID>(8, 6, 2);
            packed();
            if (NH == 2) sum(1 - H);
            ffn_act();
            mm_ring<D_FID>(6, 8, 1);
            packed();
            ar_pack();
            pend[H] = true;
        }
    }
    for (H = 0; H < NH; ++H) close(H);
    packed();
    tc_push();
}
