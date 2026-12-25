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

uint32_t s, team, me;
uint32_t wi = 0;  // tile offset of the next weight inside the CB's front group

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
            for (uint32_t t = 0; t < 4; ++t) mul_tiles(CB_A32, CB_A32, X + i * 8 + c + t, BC + i, t);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) put(t, cb_out, out + i * 8 + c + t);
            tile_regs_release();
        }
    }
}
void pre_norm() {
    token_sums(CB_A32, 8, [](uint32_t i, uint32_t c) { return X + i * 8 + c; });
    norm_scale(EPS5);
    scale_x(CB_A16, XN);
    tc_push();
}

// SUMMA matmul: nb activation blocks of ks K-tiles x R rows, cols output columns -> fp32 sums at P + base.
template <ckernel::MathFidelity F>
void mm_stage(uint32_t nb, uint32_t ks, uint32_t cols, uint32_t base, uint32_t ntiles) {
    const uint32_t ct = cols == 8 ? 4 : 3;
    const uint32_t kg = 24 / cols;  // K-tiles per weight group
    mm_init<F>(CB_IN, CB_W, 0, ct, 1, 8);
    out_fmt(CB_A32);
    pack_reconfig_l1_acc(0);
    uint32_t k0 = 0, popped = 0;  // K position of this block; groups popped
    for (uint32_t b = 0; b < nb; ++b, k0 += ks) {
        cb_wait_front(CB_IN, 8 * R);
        const uint32_t g1 = (k0 + ks + kg - 1) / kg;
        cb_wait_front(CB_W, (g1 - popped) * 24);
        // the ring may wrap between groups: tile index of group g relative to the read pointer
        uint32_t left = 0;
        UNPACK(({
            const auto& c = get_local_cb_interface(CB_W);
            left = (c.fifo_limit - c.fifo_rd_ptr) / (24 * c.fifo_page_size);
        }));
        for (uint32_t i = 0; i < R; ++i) {
            for (uint32_t c = 0; c < cols; c += ct) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < ks;) {
                    const uint32_t kk = k0 + k, g = kk / kg - popped, o = kk % kg;
                    const uint32_t n = kg - o < ks - k ? kg - o : ks - k;
                    uint32_t wb = g * 24;
                    UNPACK(({ if (g >= left) wb -= W_SLOTS * 24; }));
                    mm<F>(CB_IN, CB_W, i * ks + k, wb + o * cols + c, 0, ct, 1, ks, n, cols);
                    k += n;
                }
                to_pack();
                for (uint32_t t = 0; t < ct; ++t) put(t, CB_A32, P + base + i * cols + c + t);
                tile_regs_release();
            }
        }
        if (b == 0) pack_reconfig_l1_acc(1);
        cb_pop_front(CB_IN, 8 * R);
        const uint32_t full = b + 1 == nb ? ntiles / 24 : (k0 + ks) / kg;
        if (full > popped) {
            cb_pop_front(CB_W, (full - popped) * 24);
            popped = full;
        }
    }
    pack_reconfig_l1_acc(0);
}

// tile (row i, column c) of the reduce-scatter layout: quarter c / 2, then rows, then 2 columns
constexpr uint32_t qi(uint32_t i, uint32_t c) { return (c / 2) * 2 * R + i * 2 + (c & 1); }

// partial at P -> chip sums at AGR (reduce-scatter + all-gather over fabric), added to x as a normed update
void reduce_and_add() {
    copy_fmt();
    out_fmt(CB_A16);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < 8; c += 4) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; ++t) copy_tile(CB_D32, P + i * 8 + c + t, t);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) {
                const uint32_t q = (c + t) / 2;
                put(t, CB_A16, q == me ? RSI + me * 2 * R + i * 2 + (t & 1) : ARO + qi(i, c + t));
            }
            tile_regs_release();
        }
    }
    tc_push();
    td_wait();
    bin_fmt(CB_A16, CB_A16);
    add_init(CB_A16, CB_A16, true);
    for (uint32_t t = 0; t < 2 * R; t += 2) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 2; ++d) {
            add_tiles(CB_A16, CB_A16, RSI + t + d, RSI + 2 * R + t + d, d);
            add_tiles(CB_A16, CB_A16, RSI + 4 * R + t + d, RSI + 6 * R + t + d, d);
        }
        to_pack();
        for (uint32_t d = 0; d < 2; ++d) put(d, CB_A16, AGR + me * 2 * R + t + d);
        tile_regs_release();
    }
    tc_push();
    td_wait();
}
void post_norm(uint32_t which) {
    token_sums(CB_A16, 8, [](uint32_t i, uint32_t c) { return AGR + qi(i, c); });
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
            for (uint32_t t = 0; t < 4; ++t) mul_tiles(CB_A32, CB_A16, P + i * 8 + c + t, AGR + qi(i, c + t), t);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) put(t, CB_A32, X + i * 8 + c + t);
            tile_regs_release();
        }
    }
    pack_reconfig_l1_acc(0);
    packed();
}

// q or k of the core's rows: rms over 128 dims, scale, rope -> Q2 (bf16) or KO (bfp8)
template <uint32_t QK_SCALE, uint32_t QK_EPS>
void qk_norm(bool rope, uint32_t cb_out, uint32_t out) {
    token_sums(CB_A32, 4, [](uint32_t i, uint32_t c) { return QIN + i * 4 + c; });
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
        for (uint32_t d = 0; d < 4; ++d) mul_tiles(CB_A32, CB_A32, QIN + i * 4 + d, BC + i, d);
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
                const uint32_t a = QN + i * 4 + d, b = a + 2, c = CS + i * 4 + d, sn = c + 2;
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

struct Seg { uint32_t p0, p1; } seg[8];
uint32_t nseg, row_pos[R], row_seg[R];

// this core's share (head s / 3, KV blocks with position % 3 == s % 3): exp-weighted value sums and exp sums
void attend(bool glob) {
    out_fmt(CB_A32);
    for (uint32_t i = 0; i < 5 * R; ++i) {
        tile_regs_acquire();
        to_pack();
        put(0, CB_A32, NUM + i);
        tile_regs_release();
    }
    exp_tile_init<EXP_APPROX>();
    for (uint32_t pass = 0; pass < 2; ++pass) {  // blocks of earlier calls, then this chunk's own
        for (uint32_t g = 0; g < nseg; ++g) {
            const uint32_t lo = glob ? 0 : (seg[g].p0 > 16 ? seg[g].p0 - 16 : 0);
            for (uint32_t b = pass ? seg[g].p0 : lo; b < (pass ? seg[g].p1 : seg[g].p0); ++b) {
                cb_wait_front(CB_KV, 32);
                if (b % 3 == s % 3) {
                    uint32_t live = 0;
                    mm_init<ATT_FID>(CB_A16, CB_KV, 1, 4, 1, 4);
                    out_fmt(CB_A16);
                    pack_reconfig_l1_acc(0);
                    for (uint32_t i = 0; i < R; ++i) {
                        const int32_t rel = static_cast<int32_t>(4 * b) - static_cast<int32_t>(row_pos[i]);
                        if (row_seg[i] != g || rel > 0 || (!glob && rel + 3 < -64)) continue;
                        live |= 1u << i;
                        tile_regs_acquire();
                        mm<ATT_FID>(CB_A16, CB_KV, Q2 + i * 4, 0, 0, 4, 1, 4, 4, 4);
                        exp_tile_init<EXP_APPROX>();
                        for (uint32_t t = 0; t < 4; ++t) exp_tile<EXP_APPROX>(t);
                        bool masked = false;
                        for (uint32_t t = 0; t < 4; ++t) {
                            const int32_t e = rel + static_cast<int32_t>(t);
                            const uint32_t m = e > 0 ? M_Z : e == 0 ? M_LT : (!glob && e == -64) ? M_UT : (!glob && e < -64) ? M_Z : 0;
                            if (m) {
                                if (!masked) mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_A16);
                                masked = true;
                                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_A16, CST + m, t);
                            }
                        }
                        to_pack();
                        for (uint32_t t = 0; t < 4; ++t) put(t, CB_A16, P4 + i * 4 + t);
                        tile_regs_release();
                        if (masked) mm_init<ATT_FID>(CB_A16, CB_KV, 1, 4, 1, 4);
                        else MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_A16, CB_KV, 1, 4, 1)));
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
                        mm_init<ATT_FID>(CB_A16, CB_A16, 0, 1, 1, 4);
                        for (uint32_t i = 0; i < R; ++i) {
                            if (!(live >> i & 1)) continue;
                            tile_regs_acquire();
                            mm<ATT_FID>(CB_A16, CB_A16, P4 + i * 4, J, 0, 1, 1, 4, 4, 0);
                            to_pack();
                            put(0, CB_A32, NUM + 4 * R + i);
                            tile_regs_release();
                        }
                        packed();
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
// home core of a head: the three shares -> sum(e v) / sum(e) * sigmoid(gate) -> xn (K-tiles of o_proj)
void merge_heads() {
    td_wait();
    copy_fmt();
    out_fmt(CB_A32);
    auto sum3 = [](uint32_t t) {
        copy_tile(CB_D32, NUM + t, 0);
        copy_tile(CB_D32, MRG + t, 1);
        copy_tile(CB_D32, MRG + 5 * R + t, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
    };
    for (uint32_t i = 0; i < R; ++i) {
        copy_init(CB_D32);
        tile_regs_acquire();
        sum3(4 * R + i);
        recip_tile_init();
        recip_tile(0);
        to_pack();
        put(0, CB_A32, BC + i);
        tile_regs_release();
    }
    packed();
    out_fmt(CB_A16);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t d = 0; d < 4; ++d) {
            copy_init(CB_D32);
            tile_regs_acquire();
            sum3(i * 4 + d);
            copy_init(CB_D32);
            copy_tile(CB_D32, BC + i, 1);
            copy_tile(CB_D32, GIN + i * 4 + d, 2);
            sigmoid_tile_init();
            sigmoid_tile(2);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(0, 2, 0);
            to_pack();
            put(0, CB_A16, XN + i * 4 + d);
            tile_regs_release();
        }
    }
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
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN, CB_W, CB_A32);
    td_wait();
    nseg = ctl(0);
    for (uint32_t g = 0; g < nseg; ++g) seg[g] = {ctl(16 + 4 * g), ctl(17 + 4 * g)};
    for (uint32_t i = 0; i < R; ++i) {
        const uint32_t g = team * R + i;
        row_pos[i] = ctl(64 + 4 * (g / 4)) * 4 + g % 4;
        row_seg[i] = ctl(64 + 4 * (g / 4) + 2);
    }
#if !IN_TENSOR
    reconfig_data_format_srca(CB_A16);
    out_fmt(CB_A32);
    tilize_init(CB_A16, 8, CB_A32);
    for (uint32_t i = 0; i < R; ++i) tilize_block(CB_A16, 8, CB_A32, O_P / 2048 + i * 8, X + i * 8);
    tilize_uninit(CB_A16, CB_A32);
    packed();
    token_sums(CB_A32, 8, [](uint32_t i, uint32_t c) { return X + i * 8 + c; });
    norm_scale(EPS5);
    scale_x(CB_A32, X);
    packed();
#endif
    for (uint32_t l = 0; l < NL; ++l) {
        const bool glob = (L0 + l) % 4 == 3;
        pre_norm();
        if (s < 24) {
            mm_stage<QKVG_FID>(26, 8, 3, 0, 624);
        } else {
            for (uint32_t b = 0; b < 26; ++b) { cb_wait_front(CB_IN, 8 * R); cb_pop_front(CB_IN, 8 * R); }
        }
        tc_push();  // q, k, v, gate columns ready to go
        td_wait();  // this core's inputs have arrived
        if (s < 24) {
            qk_norm<0x3d88be71 /* 1 / 3.87^2 */, 0x38b33ba5 /* 1e-5 * 128 / 3.87^2 */>(!glob, CB_A16, Q2);
            attend(glob);
            if (s % 3 == 0) merge_heads();
        } else if (s == 24) {
            qk_norm<0x3c000000 /* 1 / 128 */, EPS5>(!glob, CB_KO, 0);
            tc_push();
        } else {
            copy_fmt();
            out_fmt(CB_KO);
            for (uint32_t i = 0; i < R; ++i) {
                tile_regs_acquire();
                for (uint32_t d = 0; d < 4; ++d) copy_tile(CB_D32, QIN + i * 4 + d, d);
                to_pack();
                for (uint32_t d = 0; d < 4; ++d) put(d, CB_KO, i * 4 + d);
                tile_regs_release();
            }
            tc_push();
        }
        mm_stage<O_FID>(8, 4, 8, 0, 264);
        reduce_and_add();
        post_norm(0);
        pre_norm();
        mm_stage<GU_FID>(26, 8, 6, 0, 1248);
        mm_stage<GU_FID>(26, 8, 6, 6 * R, 1248);
        packed();
        ffn_act();
        mm_stage<D_FID>(26, 6, 8, 0, 1248);
        reduce_and_add();
        post_norm(1);
    }
    packed();
    tc_push();
}
