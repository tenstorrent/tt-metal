// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefill compute kernel of the 104 matmul cores: core (stream s, team t) holds R tile rows x 8 tile columns of the
// residual and runs all layers. Static buffers live in one arena seen through three CB ids (A32: fp32 through the FPU,
// D32: fp32 straight to DEST, A16: bf16) and are addressed by tile index; ordering between the threads and with the
// data-movement RISC goes through token CBs (TD: data arrived, TC: compute done, TP: packed, this core).
#include "compute.hpp"

constexpr uint32_t NW = O_NW / 4096, GIN = O_G / 4096, NUM = O_NUM / 4096, MRG = O_MRG / 4096;
constexpr uint32_t ARO = O_ARO / 2048, RSI = O_RSI / 2048, Q2 = O_Q2 / 2048, P4 = O_P4 / 2048;

// out = X * BC, 4 tiles per DEST section
OUTLINE void scale_x(uint32_t cb_out, uint32_t out) {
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
    token_sums(X + H * XH, 8);
    norm_scale(EPS5);
    scale_x(CB_A16, XN);
    tc_push();
}

// Sum over `n` ring blocks of [R, ks] x [ks, cols], added up in P + base. k0: K-tile behind the weight CB's read pointer where its weights start (those of the blocks are contiguous).
template <ckernel::MathFidelity F>
OUTLINE void mm_block(uint32_t ks, uint32_t cols, uint32_t k0, uint32_t base, uint32_t n) {
    const uint32_t ct = cols == 8 ? 4 : 3, kg = 24 / cols, left = groups_left(CB_W, 24);
    const uint32_t bleft = groups_left(CB_IN, 8 * R);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < cols; c += ct) {
            tile_regs_acquire();
            for (uint32_t q = 0; q < n; ++q) {
                const uint32_t in = (q - (q >= bleft ? IN_SLOTS : 0)) * 8 * R + i * ks;
                for (uint32_t k = 0; k < ks && !(DBG & 1);) {  // DBG: bounds for PREFILL.md, 1 no products, 2 no weight stream
                    const uint32_t kk = k0 + q * ks + k, o = kk % kg, m = kg - o < ks - k ? kg - o : ks - k;
                    mm<F>(CB_IN, CB_W, in + k, at_group(kk / kg, left) + o * cols + c, 0, ct, 1, ks, m, cols);
                    k += m;
                }
            }
            to_pack();
            for (uint32_t t = 0; t < ct; ++t) put(t, CB_A32, P + base + i * cols + c + t);
            tile_regs_release();
        }
    }
}
// Matmul over the activation ring: 26 blocks of ks K-tiles; `sets` weight matrices of `cols` columns share them, their
// groups interleaved block by block (weights.cpp). n: ring blocks per DEST section, more than one only for one matrix.
template <ckernel::MathFidelity F>
void mm_ring(uint32_t ks, uint32_t cols, uint32_t sets, uint32_t n) {
    const uint32_t gb = ks * cols / 24;  // groups per block and matrix
    mm_init<F>(CB_IN, CB_W, 0, cols == 8 ? 4 : 3, 1, ks);
    out_fmt(CB_A32);
    pack_reconfig_l1_acc(0);
    for (uint32_t b = 0; b < 26; b += n) {
        cb_wait_front(CB_IN, n * 8 * R);
        for (uint32_t m = 0; m < sets; ++m) {
            w_wait(n * gb);
            mm_block<F>(ks, cols, 0, m * cols * R, n);
            w_pop(n * gb);
        }
        if (b == 0) pack_reconfig_l1_acc(1);
        cb_pop_front(CB_IN, n * 8 * R);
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
    for (uint32_t b = 0; b < 8; ++b) {
        cb_wait_front(CB_IN, 8 * R);
        w_wait((k + 4 + 2) / 3 - popped);
        mm_block<F>(4, 8, k - 3 * popped, 0, 1);
        if (b == 0) pack_reconfig_l1_acc(1);
        k += (h0 + b) % 8 == 7 ? 5 : 4;
        const uint32_t full = b == 7 ? n : k / 3;
        cb_pop_front(CB_IN, 8 * R);
        w_pop(full - popped);
        popped = full;
    }
    pack_reconfig_l1_acc(0);
}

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
    token_sums(AGR + H * ARH, 0);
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

struct Seg { uint32_t p0, p1; };
struct Rows { uint32_t nseg, pos[R], seg_of[R]; Seg seg[R]; } rows[NH];  // a half has R blocks, so at most R segments

#ifdef TRISC_PACK
// exp of the scores: _sfpu_exp_21f_bf16_tti_ (exp_packthread_tile) bit for bit for |x| < 87, without its clamps of
// t = x / ln2 + 127 to 0..255 (LOADI, SWAP, GT, AND). |q| <= 3.87 and |k| <= sqrt(128), so |x| <= 43.8, for masked tokens
// too: a chunk writes whole blocks (padding included) before they are read, and a row starts at a block boundary, so no score meets
// old contents (tests/test_prefill_stale.py). Two vectors interleaved, 12 instructions each: no latency stalls.
inline void score_exp_init() {  // ADDR_MOD_6 / 7: the pack thread's invariants, dest += 2 / 0
    sfpu::_sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8, 0xaa3b);  // 1 / ln2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG13, 0x27ac, 0xa418);  // c2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG14, 0x42fe, 0x0000);  // 127
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, 0x33a8);  // c1, c0 as in the in-tree body
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, 0x5ada);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);
    load_replay_buf<NoExec>(0, 24, [] {
        constexpr uint32_t A = p_sfpu::LREG0, AE = p_sfpu::LREG1, AI = p_sfpu::LREG2;
        constexpr uint32_t B = p_sfpu::LREG3, BE = p_sfpu::LREG4, BI = p_sfpu::LREG5;
        TTI_SFPLOAD(A, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOAD(B, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
        TTI_SFPMAD(A, p_sfpu::LREG12, p_sfpu::LREG14, A, 0);  // t
        TTI_SFPMAD(B, p_sfpu::LREG12, p_sfpu::LREG14, B, 0);
        TTI_SFPEXEXP(0, A, AE, 0);
        TTI_SFPEXEXP(0, B, BE, 0);
        TTI_SFPEXMAN(0, A, AI, 0);
        TTI_SFPEXMAN(0, B, BI, 0);
        TTI_SFPSHFT(0, AE, AI, 0);  // t * 2^23: the integer part sits in the exponent field
        TTI_SFPSHFT(0, BE, BI, 0);
        TTI_SFPEXMAN(0, AI, A, sfpi::SFPEXMAN_MOD1_PAD9);  // fraction * 2^23
        TTI_SFPEXMAN(0, BI, B, sfpi::SFPEXMAN_MOD1_PAD9);
        TTI_SFPCAST(A, A, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPCAST(B, B, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(A, p_sfpu::LREG13, p_sfpu::LREG6, AE, 0);
        TTI_SFPMAD(B, p_sfpu::LREG13, p_sfpu::LREG6, BE, 0);
        TTI_SFPMAD(AE, A, p_sfpu::LREG7, A, 0);
        TTI_SFPMAD(BE, B, p_sfpu::LREG7, B, 0);
        TTI_SFPSETEXP(0, A, AI, 2);
        TTI_SFPSETEXP(0, B, BI, 2);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, AI, AI, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, BI, BI, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFPSTORE(AI, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPSTORE(BI, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
}
inline void score_exp_face() {
    TTI_REPLAY(0, 24, 0, 0);
    TTI_REPLAY(0, 24, 0, 0);
    TTI_REPLAY(0, 24, 0, 0);
    TTI_REPLAY(0, 24, 0, 0);
}
#endif
ALWI void exp_init() {
#if EXP_SHORT
    PACK((score_exp_init()));
#else
    exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
#endif
}
ALWI void exp_tiles(uint32_t n) {  // DEST tiles 0..n-1, before they are packed
    if (DBG & 32) return;
#if EXP_SHORT
    PACK(({ for (uint32_t t = 0; t < n; ++t) _llk_math_eltwise_unary_sfpu_params_(score_exp_face, t, VectorMode::RC); }));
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
                if (b % 3 == role % 3 && !(DBG & 512)) {  // DBG, ablation: 32 no exp, 64 no scores, 128 no value sums, 256 no row sums, 512 blocks only received
                    uint32_t live = 0, masked = 0;
                    // a block that no row masks: the value sums of a row start while the exp of later rows still runs
                    bool by_row = true;
                    auto mask = [&](uint32_t i, uint32_t t) -> uint32_t {
                        const int32_t e = static_cast<int32_t>(4 * b + t) - static_cast<int32_t>(w.pos[i]);
                        return e > 0 ? M_Z : e == 0 ? M_LT : (!glob && e == -64) ? M_UT : (!glob && e < -64) ? M_Z : 0;
                    };
                    mm_init<ATT_FID>(CB_A16, CB_KV, 1, SCT, 1, 4);
                    out_fmt(CB_A16);
                    pack_reconfig_l1_acc(0);
                    for (uint32_t i = 0; i < R; ++i)
                        for (uint32_t t = 0; t < 4; ++t) by_row &= mask(i, t) == 0;
                    for (uint32_t i = 0; i < R; ++i) {
                        const int32_t rel = static_cast<int32_t>(4 * b) - static_cast<int32_t>(w.pos[i]);
                        if (w.seg_of[i] != g || rel > 0 || (!glob && rel + 3 < -64)) continue;
                        live |= 1u << i;
                        for (uint32_t t = 0; t < 4; ++t) masked |= (mask(i, t) != 0) << i;
                        for (uint32_t c = 0; c < 4; c += SCT) {  // SCT 2: the exp starts after half a row's scores and hides more of the FPU's work
                            tile_regs_acquire();
                            if (!(DBG & 64)) mm<ATT_FID>(CB_A16, CB_KV, Q2 + i * 4, c, 0, SCT, 1, 4, 4, 4);
                            to_pack();
                            exp_tiles(SCT);
                            for (uint32_t t = 0; t < SCT; ++t) put(t, CB_A16, P4 + i * 4 + c + t);
                            tile_regs_release();
                        }
                        if (by_row) { cb_reserve_back(CB_TP, 1); cb_push_back(CB_TP, 1); }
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
                        if (!by_row) packed();
                        out_fmt(CB_A32);
                        pack_reconfig_l1_acc(1);
                        mm_init<ATT_FID>(CB_A16, CB_KV, 0, 4, 1, 4);
                        for (uint32_t i = 0; i < R; ++i) {
                            if (!(live >> i & 1)) continue;
                            if (by_row) { cb_wait_front(CB_TP, 1); cb_pop_front(CB_TP, 1); }
                            tile_regs_acquire();
                            if (!(DBG & 128)) mm<ATT_FID>(CB_A16, CB_KV, P4 + i * 4, 16, 0, 4, 1, 4, 4, 4);
                            to_pack();
                            for (uint32_t t = 0; t < 4; ++t) put(t, CB_A32, NUM + i * 4 + t);
                            tile_regs_release();
                        }
                        // row sums of the same rounded values: ones have no low mantissa bits, so LoFi equals HiFi2
                        mm_init<LOFI>(CB_A16, CB_A16, 0, 1, 1, 4);
                        for (uint32_t i = 0; i < R && !(DBG & 256); ++i) {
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
        token_sums(X + H * XH, 8);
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
                mm_ring<QKVG_FID>(8, 3, 1, 1);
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
            mm_ring<GU_FID>(8, 6, 2, 1);
            packed();
            if (NH == 2) sum(1 - H);
            ffn_act();
            mm_ring<D_FID>(6, 8, 1, 1);
            packed();
            ar_pack();
            pend[H] = true;
        }
    }
    for (H = 0; H < NH; ++H) close(H);
    packed();
    tc_push();
}
