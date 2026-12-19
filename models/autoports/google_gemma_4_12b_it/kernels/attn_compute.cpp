// SPDX-License-Identifier: Apache-2.0
// Attention stage, TRISC: (H cores) q/k/v RMSNorm + RoPE; (all) flash-decode chunks -> partial (O, l, m);
// (reducers) combine all partials of one q head with a weight-matrix matmul -> output tiles [users, 32].
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "attn_common.hpp"

using namespace attn;

constexpr uint32_t HDT = get_compile_time_arg_val(CT_HDT);
constexpr uint32_t NQ = get_compile_time_arg_val(CT_NQ);
constexpr uint32_t KB = get_compile_time_arg_val(CT_KB);
constexpr uint32_t NRT = get_compile_time_arg_val(CT_NRT);
constexpr uint32_t RPH = get_compile_time_arg_val(CT_RPH);
constexpr uint32_t HDTR = HDT / RPH;
constexpr uint32_t CT = KB * HDT;
constexpr uint32_t HALF = HDT / 2;
#ifdef ATTN_EXP_APPROX
constexpr bool EXP_APPROX = true;  // P = exp(S - m) only; the reducer and corr keep the accurate exp
#else
constexpr bool EXP_APPROX = false;
#endif
constexpr uint32_t DG = 4;  // dest tiles per acquire (fp32 dest)
constexpr uint32_t CGRP = get_compile_time_arg_val(CT_CGRP);
#ifndef ATTN_ABL
#define ATTN_ABL 0
#endif
// timing ablations only (wrong results): 1 no O rescale, 2 no exp in P, 4 no PV matmuls, 8 no QK matmuls
constexpr uint32_t ABL = ATTN_ABL;  // chunks per online-softmax step (S, P in one acquire)
static_assert(CGRP >= 1 && CGRP * KB <= DG, "a group's S / P tiles fit one dest acquire");
constexpr bool OF32 = get_compile_time_arg_val(CT_OF32) == 1;  // partial rows / stack in fp32

static uint32_t g_dbg = 0;
// timestamp from the pack thread (after the preceding packs were issued)
ALWI void cstamp(uint32_t w) {
#if defined(TRISC_PACK) && defined(ATTN_DBG)
    if (g_dbg) {
        reinterpret_cast<volatile uint32_t*>(g_dbg)[w] =
            *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
#endif
}

ALWI void acq() { tile_regs_acquire(); }
ALWI void rel_pack(uint32_t n, uint32_t cb, uint32_t base = 0, bool ooo = false) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        if (ooo) {
            pack_tile<true>(i, cb, base + i);
        } else {
            pack_tile(i, cb);
        }
    }
    tile_regs_release();
}

// ---------------- H: RMSNorm (+ weight) (+ RoPE) ----------------
void h_phase(uint32_t kind) {
    const bool weighted = kind != HK_V;
    const bool rope = kind != HK_V;
    if (rope) {  // RoPE rows -> tiles (cos 0..NRT-1, sin NRT..2NRT-1), before the head tiles arrive
        compute_kernel_lib::tilize<
            2 * NRT,
            CB_RSTG,
            CB_COS,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
            compute_kernel_lib::tilize_config::Fp32Mode::Lossless>(1);
    }
    cb_wait_front(CB_HX, HDT);
    cb_wait_front(CB_HSC, 1);
    cstamp(16);
    // x^2
    reconfig_data_format(CB_HX, CB_HX);
    pack_reconfig_data_format(CB_SQ);
    mul_init(CB_HX, CB_HX, false);
    cb_reserve_back(CB_SQ, HDT);
    for (uint32_t dt = 0; dt < HDT; ++dt) {
        acq();
        mul_tiles(CB_HX, CB_HX, dt, dt, 0);
        rel_pack(1, CB_SQ);
    }
    cb_push_back(CB_SQ, HDT);
    // rs = (mean(x^2) + eps)^-0.5   (column 0)
    cb_wait_front(CB_SQ, HDT);
    cb_reserve_back(CB_RS, 1);
    reconfig_data_format(CB_HSC, CB_SQ);  // SUM row reduce: scaler -> srcA, data -> srcB
    pack_reconfig_data_format(CB_RS);
    acq();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_HSC, CB_RS);
    for (uint32_t dt = 0; dt < HDT; ++dt) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_HSC, dt, 0, 0);
    }
    reduce_uninit();
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    rel_pack(1, CB_RS);
    cb_push_back(CB_RS, 1);
    cb_pop_front(CB_SQ, HDT);
    cb_wait_front(CB_RS, 1);

    // V (no weight, no rope): x * rs -> bfp8
    if (kind == HK_V || kind == HK_KV) {
        reconfig_data_format(CB_HX, CB_RS);
        pack_reconfig_data_format(CB_VOUT);
        mul_bcast_cols_init(CB_HX, CB_RS);
        cb_reserve_back(CB_VOUT, HDT);
        for (uint32_t dt = 0; dt < HDT; ++dt) {
            acq();
            mul_tiles_bcast_cols(CB_HX, CB_RS, dt, 0, 0);
            rel_pack(1, CB_VOUT);
        }
        cb_push_back(CB_VOUT, HDT);
    }
    if (!weighted) {
        cb_pop_front(CB_HX, HDT);
        cb_pop_front(CB_RS, 1);
        return;
    }
    // xw = x * w ; xn = xw * rs: tiles that RoPE rotates go to XN, the others straight to the output
    const uint32_t out = kind == HK_Q ? CB_QT : CB_KOUT;
    cb_wait_front(CB_NW, HDT);
    reconfig_data_format(CB_HX, CB_NW);
    pack_reconfig_data_format(CB_SQ);
    mul_init(CB_HX, CB_NW, false);
    cb_reserve_back(CB_SQ, HDT);
    for (uint32_t dt = 0; dt < HDT; ++dt) {
        acq();
        mul_tiles(CB_HX, CB_NW, dt, dt, 0);
        rel_pack(1, CB_SQ);
    }
    cb_push_back(CB_SQ, HDT);
    cb_wait_front(CB_SQ, HDT);
    cb_reserve_back(CB_XN, HDT);
    cb_reserve_back(out, HDT);
    reconfig_data_format(CB_SQ, CB_RS);
    mul_bcast_cols_init(CB_SQ, CB_RS);
    constexpr uint32_t G2 = 2;  // NRT and HALF are even: a pair of tiles is all rotated or all not
    for (uint32_t d0 = 0; d0 < HDT; d0 += G2) {
        const bool rot = (d0 % HALF) < NRT;
        acq();
        for (uint32_t d = 0; d < G2; ++d) {
            mul_tiles_bcast_cols(CB_SQ, CB_RS, d0 + d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(rot ? CB_XN : out);
        for (uint32_t d = 0; d < G2; ++d) {
            pack_tile<true>(d, rot ? CB_XN : out, d0 + d);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_SQ, HDT);
    cb_push_back(CB_XN, HDT);
    cb_pop_front(CB_HX, HDT);
    cb_pop_front(CB_RS, 1);
    cb_pop_front(CB_NW, HDT);

    // RoPE: out[t] = a*cos - b*sin ; out[t+HALF] = b*cos + a*sin  (a = xn[t], b = xn[t+HALF]), t < NRT
    cb_wait_front(CB_XN, HDT);
    cb_wait_front(CB_COS, 2 * NRT);
    pack_reconfig_data_format(out);
    for (uint32_t t = 0; t < NRT; ++t) {
        acq();
        reconfig_data_format(CB_XN, CB_COS);
        mul_init(CB_XN, CB_COS, false);
        mul_tiles(CB_XN, CB_COS, t, t, 0);
        mul_tiles(CB_XN, CB_COS, t + HALF, t, 2);
        mul_tiles(CB_XN, CB_COS, t + HALF, NRT + t, 1);
        mul_tiles(CB_XN, CB_COS, t, NRT + t, 3);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        add_binary_tile_init();
        add_binary_tile(2, 3, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, out, t);
        pack_tile<true>(2, out, t + HALF);
        tile_regs_release();
    }
    cb_push_back(out, HDT);
    cb_pop_front(CB_XN, HDT);
    cb_pop_front(CB_COS, 2 * NRT);
    if (kind == HK_Q) {
        compute_kernel_lib::untilize<HDT, CB_QT, CB_QROWS>(1);
    }
    cstamp(17);
}

// ---------------- chunk: flash decode over this core's pieces ----------------
void red_block();
void chunk_phase(uint32_t np) {
    constexpr bool DYN = get_compile_time_arg_val(CT_DYN) >= 1;
    uint32_t nr_prev = 0, nch = 0, mfirst = 0, mlast = 0;
    for (uint32_t pi = 0; pi < np; ++pi) {
        uint32_t nr_use = 0;
        if constexpr (DYN) {  // the reader's claim: [nch, mask_first, mask_last, red blocks after it]; nch 0 ends
            cb_wait_front(CB_PIECE, 1);
            nch = read_tile_value(CB_PIECE, 0, 0);
            mfirst = read_tile_value(CB_PIECE, 0, 1);
            mlast = read_tile_value(CB_PIECE, 0, 2);
            nr_use = nr_prev;
            nr_prev = read_tile_value(CB_PIECE, 0, 3);
            cb_pop_front(CB_PIECE, 1);
            if (nch == 0) {
                break;
            }
        } else {
            nch = read_tile_value(CB_PLAN, 0, PL_PIECES + PL_W * pi);
            mfirst = read_tile_value(CB_PLAN, 0, PL_PIECES + PL_W * pi + 1);
            mlast = read_tile_value(CB_PLAN, 0, PL_PIECES + PL_W * pi + 2);
            if (pi > 0) {
                nr_use = read_tile_value(CB_PLAN, 0, PL_PIECES + PL_W * (pi - 1) + 3);
            }
        }
        if (ROLE_R && pi > 0) {  // reducer blocks the plan puts after the previous piece
            if constexpr (get_compile_time_arg_val(CT_EAGER) == 1) {  // as many as the writer found ready
                while (true) {
                    cb_wait_front(CB_RTOK, 1);
                    const uint32_t t = read_tile_value(CB_RTOK, 0, 0);
                    cb_pop_front(CB_RTOK, 1);
                    if (t == 0) {
                        break;
                    }
                    red_block();
                }
            } else {
                for (uint32_t r = 0; r < nr_use; ++r) {
                    red_block();
                }
            }
        }
        reconfig_data_format_srca(CB_QRM);
        pack_reconfig_data_format(CB_Q);
        compute_kernel_lib::tilize<HDT, CB_QRM, CB_Q>(1);
        cb_wait_front(CB_Q, HDT);
        if (pi == 0) {
            cstamp(18);
        }
        uint32_t m_cur = CB_MA, m_prev = CB_MB, l_cur = CB_LA, l_prev = CB_LB, o_cur = CB_OA, o_prev = CB_OB;
        bool fin_done = false;
        for (uint32_t c = 0; c < nch; c += CGRP) {
            // a group of gs chunks is one online-softmax step: S, P over KBe = gs * KB tile rows (CTe K/V tiles; the
            // chunks sit back to back in CB_K / CB_V, so tile j * HDT + dt of the group is that of a KBe-row chunk)
            const uint32_t gs = nch - c < CGRP ? nch - c : CGRP;
            const uint32_t KBe = gs * KB;
            // CB counts are always whole groups (the reader pads a piece's last group, S / P push KBg tiles) so no
            // group wraps a CB end: tile indices of a group are contiguous
            constexpr uint32_t KBg = CGRP * KB, CTg = CGRP * CT;
            const bool first = c == 0;
            const bool last = c + gs == nch;
            const bool mk0 = first && mfirst, mkl = last && mlast;  // mask of the group's first / last chunk
#ifdef ATTN_ABLATE_MATH
            if (!first) {  // ablation (timing only): consume the chunk without computing it
                cb_wait_front(CB_K, CTg);
                cb_pop_front(CB_K, CTg);
                cb_wait_front(CB_V, CTg);
                cb_pop_front(CB_V, CTg);
                const uint32_t nm = (mk0 ? 1u : 0u) + (mkl && !(mk0 && gs == 1) ? 1u : 0u);
                for (uint32_t m = 0; m < nm; ++m) {
                    cb_wait_front(CB_MASK, KB);
                    cb_pop_front(CB_MASK, KB);
                }
                continue;
            }
#endif
            // S = Q K^T (+ mask)
            cb_wait_front(CB_K, CTg);
            cb_reserve_back(CB_S, KBg);
            reconfig_data_format(CB_K, CB_Q);
            pack_reconfig_data_format(CB_S);
            matmul_init(CB_Q, CB_K, 1);
            acq();
            for (uint32_t j = 0; j < KBe; ++j) {
                for (uint32_t dt = 0; dt < ((ABL & 8) ? 1 : HDT); ++dt) {
                    matmul_tiles(CB_Q, CB_K, dt, j * HDT + dt, j);
                }
            }
            // masks in chunk order (the reader pushes one KB-tile mask after each masked chunk): the group's first
            // chunk (S rows 0..KB-1), then its last chunk (rows KBe-KB..); one chunk both first and last has one mask
            const uint32_t nmask = (mk0 ? 1u : 0u) + (mkl && !(mk0 && gs == 1) ? 1u : 0u);
            if (nmask) {
                reconfig_data_format(CB_ZERO, CB_MASK);
                add_init(CB_ZERO, CB_MASK, true);
                for (uint32_t m = 0; m < nmask; ++m) {  // one mask at a time (two of them may wrap the CB end)
                    const uint32_t s0 = (m == 0 && mk0) ? 0 : KBe - KB;
                    cb_wait_front(CB_MASK, KB);
                    for (uint32_t j = 0; j < KB; ++j) {
                        add_tiles(CB_ZERO, CB_MASK, 0, j, s0 + j);
                    }
                    cb_pop_front(CB_MASK, KB);
                }
            }
            rel_pack(KBe, CB_S);
            cb_push_back(CB_S, KBg);
            if (pi == 0 && c == 0) {
                cstamp(19);
            }
            cb_pop_front(CB_K, CTg);

            // m_cur = max(rowmax(S), m_prev)
            cb_wait_front(CB_S, KBg);
            cb_reserve_back(m_cur, 1);
            reconfig_data_format(CB_S, CB_SCAL);
            pack_reconfig_data_format(m_cur);
            acq();
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S, CB_SCAL, m_cur);
            for (uint32_t j = 0; j < KBe; ++j) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S, CB_SCAL, j, 0, 0);
            }
            reduce_uninit();
            if (!first) {
                reconfig_data_format_srca(m_prev);
                copy_init(m_prev);
                copy_tile(m_prev, 0, 1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
            rel_pack(1, m_cur);
            cb_push_back(m_cur, 1);
            cb_wait_front(m_cur, 1);
            // P = exp(S - m_cur)
            cb_reserve_back(CB_P, KBg);
            reconfig_data_format(CB_S, m_cur);
            pack_reconfig_data_format(CB_P);
            sub_bcast_cols_init(CB_S, m_cur);
            exp_tile_init<EXP_APPROX>();
            acq();
            for (uint32_t j = 0; j < KBe; ++j) {
                sub_tiles_bcast_cols(CB_S, m_cur, j, 0, j);
                if constexpr (!(ABL & 2)) {
                    exp_tile<EXP_APPROX>(j, VectorMode::R);
                }
            }
            rel_pack(KBe, CB_P);
            cb_push_back(CB_P, KBg);
            if (pi == 0 && c == 0) {
                cstamp(20);
            }
            cb_pop_front(CB_S, KBg);
            cb_wait_front(CB_P, KBg);
            // corr = exp(m_prev - m_cur)
            if (!first) {
                cb_reserve_back(CB_CORR, 1);
                reconfig_data_format(m_prev, m_cur);
                pack_reconfig_data_format(CB_CORR);
                sub_init(m_prev, m_cur);
                exp_tile_init();
                acq();
                sub_tiles(m_prev, m_cur, 0, 0, 0);
                exp_tile(0, VectorMode::R);
                rel_pack(1, CB_CORR);
                cb_push_back(CB_CORR, 1);
                cb_wait_front(CB_CORR, 1);
            }
            // l_cur = rowsum(P) + l_prev * corr
            cb_reserve_back(l_cur, 1);
            reconfig_data_format(CB_SCAL, CB_P);  // SUM row reduce: scaler -> srcA
            pack_reconfig_data_format(l_cur);
            acq();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_P, CB_SCAL, l_cur);
            for (uint32_t j = 0; j < KBe; ++j) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_P, CB_SCAL, j, 0, 0);
            }
            reduce_uninit();
            if (!first) {
                reconfig_data_format(l_prev, CB_CORR);
                mul_init(l_prev, CB_CORR, false);
                mul_tiles(l_prev, CB_CORR, 0, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            rel_pack(1, l_cur);
            cb_push_back(l_cur, 1);
            // O_cur = P V + O_prev * corr; the last chunk packs O straight into the partial rows (FIN)
            cb_wait_front(CB_V, CTg);
            static_assert(HDTR % DG == 0, "FIN direct pack: a dest group within one reducer part");
            if (last && OF32) {
                cb_wait_front(l_cur, 1);
            } else if (last) {
                cb_reserve_back(CB_FIN, HDT + 2 * RPH);
                pack_reconfig_data_format(CB_FIN);
            } else {
                cb_reserve_back(o_cur, HDT);
                pack_reconfig_data_format(o_cur);
            }
            for (uint32_t d0 = 0; d0 < HDT; d0 += DG) {
                if (last && OF32) {
                    cb_reserve_back(CB_FIN, HDTR + 2);
                    pack_reconfig_data_format(CB_FIN);
                }
                acq();
                if (!first && !(ABL & 1)) {
                    reconfig_data_format(o_prev, CB_CORR);
                    mul_bcast_cols_init(o_prev, CB_CORR);
                    for (uint32_t d = 0; d < DG; ++d) {
                        mul_tiles_bcast_cols(o_prev, CB_CORR, d0 + d, 0, d);
                    }
                }
                reconfig_data_format(CB_V, CB_P);
                matmul_init(CB_P, CB_V, 0);
                for (uint32_t d = 0; d < DG; ++d) {
                    for (uint32_t j = 0; j < ((ABL & 4) ? 1 : KBe); ++j) {
                        matmul_tiles(CB_P, CB_V, j, j * HDT + d0 + d, d);
                    }
                }
                if (last && OF32) {
                    // one reducer part: O (HDTR = DG tiles), then l, m; untilized to rows straight away
                    rel_pack(DG, CB_FIN, 0, true);
                    reconfig_data_format_srca(l_cur);
                    copy_init(l_cur);
                    acq();
                    copy_tile(l_cur, 0, 0);
                    reconfig_data_format_srca(l_cur, m_cur);  // m may be bf16 (ATTN_M_EXACT)
                    copy_tile(m_cur, 0, 1);
                    rel_pack(2, CB_FIN, HDTR, true);
                    cb_push_back(CB_FIN, HDTR + 2);
                    compute_kernel_lib::untilize<HDTR + 2, CB_FIN, CB_ORM>(1);
                } else if (last) {
                    rel_pack(DG, CB_FIN, (d0 / HDTR) * (HDTR + 2) + d0 % HDTR, true);
                } else {
                    rel_pack(DG, o_cur);
                }
            }
            if (last && OF32) {
                cb_pop_front(CB_V, CTg);
                cb_pop_front(CB_P, KBg);
                cb_pop_front(l_cur, 1);
                cb_pop_front(m_cur, 1);
                if (!first) {
                    cb_pop_front(o_prev, HDT);
                    cb_pop_front(m_prev, 1);
                    cb_pop_front(l_prev, 1);
                    cb_pop_front(CB_CORR, 1);
                }
                fin_done = true;
                break;
            }
            if (last) {
                // l, m of this piece after each O part
                cb_wait_front(l_cur, 1);
                reconfig_data_format_srca(l_cur);
                copy_init(l_cur);
                acq();
                copy_tile(l_cur, 0, 0);
                reconfig_data_format_srca(l_cur, m_cur);  // m may be bf16 (ATTN_M_EXACT)
                copy_tile(m_cur, 0, 1);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t part = 0; part < RPH; ++part) {
                    pack_tile<true>(0, CB_FIN, part * (HDTR + 2) + HDTR);
                    pack_tile<true>(1, CB_FIN, part * (HDTR + 2) + HDTR + 1);
                }
                tile_regs_release();
                cb_push_back(CB_FIN, HDT + 2 * RPH);
                cb_pop_front(CB_V, CTg);
                cb_pop_front(CB_P, KBg);
                cb_pop_front(l_cur, 1);
                cb_pop_front(m_cur, 1);
                if (!first) {
                    cb_pop_front(o_prev, HDT);
                    cb_pop_front(m_prev, 1);
                    cb_pop_front(l_prev, 1);
                    cb_pop_front(CB_CORR, 1);
                }
                fin_done = true;
                break;
            }
            cb_push_back(o_cur, HDT);
            if (pi == 0 && c == 0) {
                cstamp(21);
            }
            cb_pop_front(CB_V, CTg);
            cb_pop_front(CB_P, KBg);
            if (!first) {
                cb_pop_front(o_prev, HDT);
                cb_pop_front(m_prev, 1);
                cb_pop_front(l_prev, 1);
                cb_pop_front(CB_CORR, 1);
            }
            // swap
            uint32_t tmp;
            tmp = m_cur;
            m_cur = m_prev;
            m_prev = tmp;
            tmp = l_cur;
            l_cur = l_prev;
            l_prev = tmp;
            tmp = o_cur;
            o_cur = o_prev;
            o_prev = tmp;
            cb_wait_front(o_prev, HDT);
            cb_wait_front(l_prev, 1);
        }
        // partial -> row-major rows [O part 0 | l | m | O part 1 | l | m | ...] (one row segment per reducer)
        if (fin_done) {
            cb_pop_front(CB_Q, HDT);
            if constexpr (!OF32) {
                compute_kernel_lib::untilize<HDT + 2 * RPH, CB_FIN, CB_ORM>(1);
            }
            cstamp(22);
            continue;
        }
        if constexpr (!OF32) {
            cb_reserve_back(CB_FIN, HDT + 2 * RPH);
        }
        for (uint32_t part = 0; part < RPH; ++part) {
            if constexpr (OF32) {
                cb_reserve_back(CB_FIN, HDTR + 2);
            }
            pack_reconfig_data_format(CB_FIN);
            reconfig_data_format_srca(o_prev);
            copy_init(o_prev);
            for (uint32_t d0 = 0; d0 < HDTR; d0 += DG) {
                const uint32_t n = HDTR - d0 < DG ? HDTR - d0 : DG;
                acq();
                for (uint32_t d = 0; d < n; ++d) {
                    copy_tile(o_prev, part * HDTR + d0 + d, d);
                }
                rel_pack(n, CB_FIN);
            }
            reconfig_data_format_srca(l_prev);
            copy_init(l_prev);
            acq();
            copy_tile(l_prev, 0, 0);
            reconfig_data_format_srca(l_prev, m_prev);  // m may be bf16 (ATTN_M_EXACT)
            copy_tile(m_prev, 0, 1);
            rel_pack(2, CB_FIN);
            if constexpr (OF32) {
                cb_push_back(CB_FIN, HDTR + 2);
                compute_kernel_lib::untilize<HDTR + 2, CB_FIN, CB_ORM>(1);
            }
        }
        if constexpr (!OF32) {
            cb_push_back(CB_FIN, HDT + 2 * RPH);
        }
        cb_pop_front(o_prev, HDT);
        cb_pop_front(l_prev, 1);
        cb_pop_front(m_prev, 1);
        cb_pop_front(CB_Q, HDT);
        if constexpr (!OF32) {
            compute_kernel_lib::untilize<HDT + 2 * RPH, CB_FIN, CB_ORM>(1);
        }
        cstamp(22);
    }
}

// ---------------- reducer ----------------
static uint32_t red_k = 0;  // reducer blocks done
void red_block() {
    constexpr uint32_t W = HDTR + 2;
    constexpr uint32_t NA = HDTR + 1;  // accumulators: O part tiles, then l
    const uint32_t k = red_k++;
    reconfig_data_format_srca(CB_OSTK);
    pack_reconfig_data_format(CB_STK);
    if constexpr (OF32) {
        compute_kernel_lib::tilize<
            W,
            CB_OSTK,
            CB_STK,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
            compute_kernel_lib::tilize_config::Fp32Mode::Lossless>(1);
    } else {
        compute_kernel_lib::tilize<W, CB_OSTK, CB_STK>(1);
    }
    cb_wait_front(CB_STK, W);
    if (k == 0) {
        cstamp(23);
    }
    cb_wait_front(CB_MREF, 1);
    cb_wait_front(CB_SEL, 1);
    // e = exp(m - Mref) (column 0)
    cb_reserve_back(CB_E, 1);
    reconfig_data_format(CB_STK, CB_MREF);
    pack_reconfig_data_format(CB_E);
    sub_init(CB_STK, CB_MREF);
    exp_tile_init();
    acq();
    sub_tiles(CB_STK, CB_MREF, HDTR + 1, 0, 0);
    exp_tile(0);  // rows are slots: all 32
    rel_pack(1, CB_E);
    cb_push_back(CB_E, 1);
    // eT (row 0)
    cb_wait_front(CB_E, 1);
    cb_reserve_back(CB_ET, 1);
    reconfig_data_format_srca(CB_E);
    pack_reconfig_data_format(CB_ET);
    transpose_init(CB_E);
    acq();
    transpose_tile(CB_E, 0, 0);
    rel_pack(1, CB_ET);
    cb_push_back(CB_ET, 1);
    cb_pop_front(CB_E, 1);
    // W = Sel * bcast_row(eT)
    cb_wait_front(CB_ET, 1);
    cb_reserve_back(CB_W, 1);
    reconfig_data_format(CB_SEL, CB_ET);
    pack_reconfig_data_format(CB_W);
    mul_bcast_rows_init(CB_SEL, CB_ET);
    acq();
    mul_tiles_bcast_rows(CB_SEL, CB_ET, 0, 0, 0);
    rel_pack(1, CB_W);
    cb_push_back(CB_W, 1);
    cb_pop_front(CB_ET, 1);
    cb_pop_front(CB_MREF, 1);
    cb_pop_front(CB_SEL, 1);
    // ACC += W @ [O part | l]
    cb_wait_front(CB_W, 1);
    reconfig_data_format(CB_STK, CB_W);
    pack_reconfig_data_format(CB_ACC);
    matmul_init(CB_W, CB_STK, 0);
    if (k > 0) {
        pack_reconfig_l1_acc(1);
    }
    for (uint32_t a0 = 0; a0 < NA; a0 += DG) {
        const uint32_t n = NA - a0 < DG ? NA - a0 : DG;
        acq();
        for (uint32_t d = 0; d < n; ++d) {
            matmul_tiles(CB_W, CB_STK, 0, a0 + d, d);
        }
        rel_pack(n, CB_ACC, a0, true);
    }
    if (k > 0) {
        pack_reconfig_l1_acc(0);
    }
    cb_pop_front(CB_W, 1);
    cb_pop_front(CB_STK, W);
}

// Reducer: streams the stack one 32-slot block at a time (the writer pushes each block's rows, Mref and Sel):
//   e = exp(m - Mref[user of slot]), W = Sel * e^T, ACC += [W @ O_part | W @ l] (fp32, packer L1 accumulation),
// then out = ACC_O / ACC_l. The sums run over slots in a fixed order; a user's slots depend only on its position.
// Blocks are taken between chunk pieces as the plan says (the writer frees their stack slots for later pieces).
void red_end(uint32_t nblk) {
    constexpr uint32_t NA = HDTR + 1;
    while (red_k < nblk) {
        red_block();
    }
    cb_push_back(CB_ACC, NA);
    cb_wait_front(CB_ACC, NA);
    // Linv = 1 / l
    cb_reserve_back(CB_LINV, 1);
    reconfig_data_format_srca(CB_ACC);
    pack_reconfig_data_format(CB_LINV);
    copy_init(CB_ACC);
    acq();
    copy_tile(CB_ACC, HDTR, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x0DA24260u);  // + 1e-30: rows without partials have l = 0 (and O = 0, so out = 0)
    recip_tile_init();
    recip_tile(0);
    rel_pack(1, CB_LINV);
    cb_push_back(CB_LINV, 1);
    cb_wait_front(CB_LINV, 1);
    // out[dt] = ACC_O[dt] * bcast_col(Linv)
    reconfig_data_format(CB_ACC, CB_LINV);
    pack_reconfig_data_format(CB_ROUT);
    mul_bcast_cols_init(CB_ACC, CB_LINV);
    for (uint32_t dt = 0; dt < HDTR; ++dt) {
        cb_reserve_back(CB_ROUT, 1);
        acq();
        mul_tiles_bcast_cols(CB_ACC, CB_LINV, dt, 0, 0);
        rel_pack(1, CB_ROUT);
        cb_push_back(CB_ROUT, 1);
    }
    cb_pop_front(CB_ACC, NA);
    cb_pop_front(CB_LINV, 1);
    cstamp(24);
}

void kernel_main() {
    const uint32_t hkind = get_arg_val<uint32_t>(RA_HKIND);
    g_dbg = get_arg_val<uint32_t>(RA_DBG);
    compute_kernel_hw_startup(CB_Q, CB_K, CB_S);
    if (ROLE_H && hkind != HK_NONE) {
        h_phase(hkind);
    }
    cb_wait_front(CB_PLAN, 1);
    const uint32_t np = read_tile_value(CB_PLAN, 0, PL_NPIECES);
    const uint32_t nblk = read_tile_value(CB_PLAN, 0, PL_NBLK);
    cb_wait_front(CB_SCAL, 1);
    cb_wait_front(CB_ZERO, 1);
    if (ROLE_R && nblk > 0) {
        cb_reserve_back(CB_ACC, HDTR + 1);
    }
    chunk_phase(np);
    if (ROLE_R && nblk > 0) {
        red_end(nblk);
    }
    cstamp(28);  // compute end
}
