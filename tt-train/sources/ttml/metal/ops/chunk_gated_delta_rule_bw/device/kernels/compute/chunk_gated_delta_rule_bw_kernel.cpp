// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// chunk_gated_delta_rule_bw compute (TRISC).
//
// The forward's saved intermediates h, v_new and A (= Tinv = (I + N)^-1) are inputs: the backward
// reads the inverse, the states and the corrected values and rebuilds none of them.
//
// Three stages in one binary, selected by the runtime item counts:
//   P : chunk_decay -> decay_mask(L) -> load Tinv -> chunk_prep_products
//       (kcd^T, Q, P, U) -> intra_attn -> scan_seed (u, c)
//   S : state_reverse_step.  The state block stays resident in cb_sb across
//       ALL chunk steps — it is never packed out to DRAM between steps.
//   G : the five gradients dq, dk, dv, dg, dbeta, V-accumulated inside the
//       core (dh0 = dS_0 leaves at the end of stage S).
//
// Row sums are `X @ colones` matmuls, so four of them can accumulate across the V-block loop in the packer.
//
// Sign conventions that remove constant-tile and masking work:
//   * `CST_NSTRICT` holds -1 on the strictly-lower triangle, so
//     `dAn = (Tinv^T d_attn Tinv^T) . NSTRICT` is -dA, which makes both of
//     dA's consumers (`W = -dA.L`, and the R term) plain positive products.
//   * `ndkcd = +dv_new @ S^T = -d_kcd`; its two consumers carry the sign.
//   * `M = Mraw . L` is used directly (never `Mt = Mraw . tril`): L is already
//     zero above the diagonal, and the decay-gradient term regroups as
//     `R = M . (q~ k^T) + W . (k_beta k^T)`, which needs no un-masked Mt.

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/chunk_gated_delta_rule_bw_common.hpp"

// This kernel is code-size bound, not instruction bound: ~25 distinct block
// phases per item, each expanding to a full LLK init + op sequence on three
// TRISC binaries that share ONE kernel-config ring buffer with the reader and
// writer, and at -O3 they do not fit it.
// -Os on the whole translation unit is what makes the program fit; the inner
// loops are LLK macro sequences whose cost is hardware issue, not scheduling.
#pragma GCC optimize("Os")

namespace {

static __attribute__((noipa)) void pick_sub(uint32_t Mt, uint32_t Nt, uint32_t& rt, uint32_t& ct) {
    ct = Nt;
    if (ct > DEST_LIMIT) {
        ct = DEST_LIMIT;
    }
    while (Nt % ct) {
        --ct;
    }
    rt = DEST_LIMIT / ct;
    if (rt == 0) {
        rt = 1;
    }
    if (rt > Mt) {
        rt = Mt;
    }
    while (Mt % rt) {
        --rt;
    }
}

// Block matmul.  OUT[Mt,Nt] = A[Mt,Kd] @ (tb ? B[Nt,Kd]^T : B[Kd,Nt]).  cb_colones holds ONE column-of-ones tile,
// read at a stride of 0 as every k of the [Kd,1] row-sum operand.
static __attribute__((noipa)) void mmx(
    uint32_t cba,
    uint32_t cbb,
    uint32_t cbo,
    uint32_t a0,
    uint32_t b0,
    uint32_t o0,
    uint32_t Mt,
    uint32_t Kd,
    uint32_t Nt,
    uint32_t tb) {
    uint32_t rt, ct;
    if (tb) {
        // in1-transpose reads Kd CONSECUTIVE B tiles per output column, so the
        // column extent of a subblock must be 1.
        ct = 1;
        rt = DEST_LIMIT;
        if (rt > Mt) {
            rt = Mt;
        }
        while (Mt % rt) {
            --rt;
        }
    } else {
        pick_sub(Mt, Nt, rt, ct);
    }
    // matmul maps in0 -> SrcB and in1 -> SrcA, so the reconfig operands are
    // swapped relative to every other op.  This is NOT optional: a preceding
    // copy/eltwise leaves the unpacker programmed for ITS operands, and with a
    // bfloat16 input CB anywhere in the kernel the matmul would then read
    // float32 scratch through a bfloat16 tile descriptor.
    reconfig_data_format(cbb, cba);
    matmul_block_init(cba, cbb, tb, ct, rt, Kd);
    const uint32_t b_k_stride = cbb == cb_colones ? 0 : Nt;
    for (uint32_t c0 = 0; c0 < Nt; c0 += ct) {
        for (uint32_t r0 = 0; r0 < Mt; r0 += rt) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kd; ++k) {
                const uint32_t bi = tb ? (b0 + c0 * Kd + k) : (b0 + k * b_k_stride + c0);
                matmul_block(cba, cbb, a0 + r0 * Kd + k, bi, 0, tb, ct, rt, Kd);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < rt; ++i) {
                for (uint32_t j = 0; j < ct; ++j) {
                    pack_tile<true>(i * ct + j, cbo, o0 + (r0 + i) * Nt + c0 + j);
                }
            }
            tile_regs_release();
        }
    }
}

// ---- CB block lifecycle -------------------------------------------------
static __attribute__((noipa)) void fresh_end(uint32_t cb, uint32_t n_push, uint32_t n_front) {
    cb_push_back(cb, n_push);
    cb_wait_front(cb, n_front);
}
// In-place replacement of a single-block CB backed by ACCUM_DEPTH * n pages.
static __attribute__((noipa)) void inplace_end(uint32_t cb, uint32_t n) {
    cb_push_back(cb, n);
    cb_pop_front(cb, n);
    cb_wait_front(cb, n);
}

// ---- block producers ----------------------------------------------------
// Wait for `front` tiles after the push; front == 0 replaces the block in place (push, pop the stale one, wait).
static __attribute__((noipa)) void blk_end(uint32_t cb, uint32_t n, uint32_t front) {
    cb_push_back(cb, n);
    if (front) {
        cb_wait_front(cb, front);
    } else {
        cb_pop_front(cb, n);
        cb_wait_front(cb, n);
    }
}

static __attribute__((noipa)) void p_mm(
    uint32_t cba,
    uint32_t cbb,
    uint32_t cbo,
    uint32_t a0,
    uint32_t b0,
    uint32_t Mt,
    uint32_t Kd,
    uint32_t Nt,
    uint32_t tb,
    uint32_t front,
    uint32_t nblk) {
    cb_reserve_back(cbo, nblk);
    mmx(cba, cbb, cbo, a0, b0, 0, Mt, Kd, Nt, tb);
    blk_end(cbo, nblk, front);
}
#define mm(cba, cbb, cbo, a0, b0, Mt, Kd, Nt) p_mm(cba, cbb, cbo, a0, b0, Mt, Kd, Nt, 0, (Mt) * (Nt), (Mt) * (Nt))
#define mmT(cba, cbb, cbo, a0, b0, Mt, Kd, Nt) p_mm(cba, cbb, cbo, a0, b0, Mt, Kd, Nt, 1, (Mt) * (Nt), (Mt) * (Nt))
#define mm_ip(cba, cbb, cbo, a0, b0, Mt, Kd, Nt) p_mm(cba, cbb, cbo, a0, b0, Mt, Kd, Nt, 0, 0, (Mt) * (Nt))
#define PMM(cba, cbb, cbo, a0, b0, Mt, Kd, Nt, front) p_mm(cba, cbb, cbo, a0, b0, Mt, Kd, Nt, 0, front, (Mt) * (Nt))
#define PMMB(cba, cbb, cbo, a0, b0, Mt, Kd, Nt, front, nblk) p_mm(cba, cbb, cbo, a0, b0, Mt, Kd, Nt, 0, front, nblk)

// ACC += A @ (B or B^T), summed by the packer into the reserved ACC block in L1 (fp32, never through
// SrcA).  `first` packs fresh and reserves the block, `last` publishes it; in between nothing may read it.
static __attribute__((noipa)) void mm_accum(
    uint32_t cba,
    uint32_t cbb,
    uint32_t cbacc,
    uint32_t a0,
    uint32_t b0,
    uint32_t Mt,
    uint32_t Kd,
    uint32_t Nt,
    uint32_t tb,
    bool first,
    bool last) {
    const uint32_t n = Mt * Nt;
    if (first) {
        cb_reserve_back(cbacc, n);
    }
    pack_reconfig_l1_acc(first ? 0U : 1U);
    mmx(cba, cbb, cbacc, a0, b0, 0, Mt, Kd, Nt, tb);
    pack_reconfig_l1_acc(0U);
    if (last) {
        fresh_end(cbacc, n, n);
    }
}

// OUT[Mt,Nt] = X @ D + Y @ I + A[Mt,Kd] @ B[Kd,Nt], summed in DEST (a matmul adds into DEST; only the packer clears
// it) and packed once.  D is one diagonal tile applied to every tile of the [Mt,Nt] block X, so X @ D scales X's
// columns.  X and Y are in0 (SrcB), the side whose mantissa HiFi4 keeps whole; there is no packed intermediate.
// The caller reserves OUT.
static __attribute__((noipa)) void mm_sum(
    uint32_t cbx,
    uint32_t x0,
    uint32_t cbd,
    uint32_t d0,
    uint32_t cby,
    uint32_t y0,
    uint32_t cba,
    uint32_t a0,
    uint32_t cbb,
    uint32_t b0,
    uint32_t cbo,
    uint32_t Mt,
    uint32_t Kd,
    uint32_t Nt) {
    reconfig_data_format(cbb, cba);
    matmul_block_init(cba, cbb, 0, 1, 1, 1);
    const uint32_t n = Mt * Nt;
    for (uint32_t i = 0; i < n; i += DEST_LIMIT) {
        uint32_t m = n - i;
        if (m > DEST_LIMIT) {
            m = DEST_LIMIT;
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < m; ++j) {
            const uint32_t t = i + j;
            const uint32_t r = t / Nt;
            const uint32_t c = t % Nt;
            matmul_block(cbx, cbd, x0 + t, d0, j, 0, 1, 1, 1);
            matmul_block(cby, cb_const, y0 + t, CST_IDENT, j, 0, 1, 1, 1);
            for (uint32_t k = 0; k < Kd; ++k) {
                matmul_block(cba, cbb, a0 + r * Kd + k, b0 + k * Nt + c, j, 0, 1, 1, 1);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile<true>(j, cbo, i + j);
        }
        tile_regs_release();
    }
}

// ---- elementwise blocks -------------------------------------------------
// ONE function for all three binary ops (op: 0 = mul, 1 = add, 2 = sub).  The
// op is a runtime argument on purpose: three template instantiations cost three
// copies of the LLK init sequence, and this kernel is code-size bound.
static __attribute__((noipa)) void ew_blk(
    uint32_t op, uint32_t cba, uint32_t cbb, uint32_t cbo, uint32_t a0, uint32_t b0, uint32_t o0, uint32_t n) {
    reconfig_data_format(cba, cbb);
    if (op == 0) {
        mul_init(cba, cbb);
    } else if (op == 1) {
        add_init(cba, cbb);
    } else {
        sub_init(cba, cbb);
    }
    for (uint32_t i = 0; i < n; i += DEST_LIMIT) {
        uint32_t m = n - i;
        if (m > DEST_LIMIT) {
            m = DEST_LIMIT;
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < m; ++j) {
            if (op == 0) {
                mul_tiles(cba, cbb, a0 + i + j, b0 + i + j, j);
            } else if (op == 1) {
                add_tiles(cba, cbb, a0 + i + j, b0 + i + j, j);
            } else {
                sub_tiles(cba, cbb, a0 + i + j, b0 + i + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile<true>(j, cbo, o0 + i + j);
        }
        tile_regs_release();
    }
}
#define MUL_BLK(...) ew_blk(0, __VA_ARGS__)
#define ADD_BLK(...) ew_blk(1, __VA_ARGS__)

// OUT[Mt,Nt] = A[Mt,Nt] * vec (column 0 broadcast across columns).
// `vstride` is 1 for a per-row vector and 0 when one tile serves every row —
// the stride-0 case replaces SCALAR broadcast everywhere in this kernel, so
// COL is the only broadcast flavour the binary instantiates.
static __attribute__((noipa)) void mul_bcol(
    uint32_t cba,
    uint32_t cbv,
    uint32_t cbo,
    uint32_t a0,
    uint32_t v0,
    uint32_t o0,
    uint32_t Mt,
    uint32_t Nt,
    uint32_t vstride) {
    reconfig_data_format(cba, cbv);
    mul_bcast_cols_init(cba, cbv);
    for (uint32_t r = 0; r < Mt; ++r) {
        for (uint32_t c = 0; c < Nt; c += DEST_LIMIT) {
            uint32_t m = Nt - c;
            if (m > DEST_LIMIT) {
                m = DEST_LIMIT;
            }
            tile_regs_acquire();
            for (uint32_t j = 0; j < m; ++j) {
                mul_tiles_bcast<BroadcastType::COL>(cba, cbv, a0 + r * Nt + c + j, v0 + r * vstride, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < m; ++j) {
                pack_tile<true>(j, cbo, o0 + r * Nt + c + j);
            }
            tile_regs_release();
        }
    }
}

// ---- unary blocks -------------------------------------------------------
// One function for copy and exp(copy); `do_exp` is a runtime flag for the same
// code-size reason as ew_blk's `op`.
static __attribute__((noipa)) void copy_blk(
    uint32_t cbi, uint32_t cbo, uint32_t i0, uint32_t o0, uint32_t n, uint32_t do_exp, uint32_t istride) {
    reconfig_data_format(cbi, cbi);
    copy_init(cbi);
    if (do_exp) {
        exp_tile_init();
    }
    for (uint32_t i = 0; i < n; i += DEST_LIMIT) {
        uint32_t m = n - i;
        if (m > DEST_LIMIT) {
            m = DEST_LIMIT;
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < m; ++j) {
            copy_tile(cbi, i0 + (i + j) * istride, j);
            if (do_exp) {
                exp_tile(j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile<true>(j, cbo, o0 + i + j);
        }
        tile_regs_release();
    }
}
#define COPY_BLK(cbi, cbo, i0, o0, n) copy_blk(cbi, cbo, i0, o0, n, 0, 1)
#define EXP_BLK(cbi, cbo, i0, o0, n) copy_blk(cbi, cbo, i0, o0, n, 1, 1)
// A block of zeros: the constant zero tile replicated with a stride-0 read
// (never a CPU fill).
#define ZERO_BLK(cbo, o0, n) copy_blk(cb_const, cbo, CST_ZERO, o0, n, 0, 0)

// Transpose an [Rt, Nt] tile block into an [Nt, Rt] block: input tile r*Nt + c packs to output tile c*Rt + r.
static __attribute__((noipa)) void tr_blk(
    uint32_t cbi, uint32_t cbo, uint32_t i0, uint32_t o0, uint32_t Rt, uint32_t Nt) {
    reconfig_data_format(cbi, cbi);
    transpose_init(cbi);
    const uint32_t n = Rt * Nt;
    for (uint32_t i = 0; i < n; i += DEST_LIMIT) {
        uint32_t m = n - i;
        if (m > DEST_LIMIT) {
            m = DEST_LIMIT;
        }
        tile_regs_acquire();
        transpose_block(cbi, i0 + i, 0, m);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < m; ++j) {
            const uint32_t lin = i + j;
            pack_tile<true>(j, cbo, o0 + (lin % Nt) * Rt + (lin / Nt));
        }
        tile_regs_release();
    }
}

static __attribute__((noipa)) void p_ew(
    uint32_t op, uint32_t cba, uint32_t cbb, uint32_t cbo, uint32_t a0, uint32_t b0, uint32_t n, uint32_t front) {
    cb_reserve_back(cbo, n);
    ew_blk(op, cba, cbb, cbo, a0, b0, 0, n);
    blk_end(cbo, n, front);
}
#define PMUL(...) p_ew(0, __VA_ARGS__)
#define PADD(...) p_ew(1, __VA_ARGS__)
#define PSUB(...) p_ew(2, __VA_ARGS__)

static __attribute__((noipa)) void p_mbc(
    uint32_t cba,
    uint32_t cbv,
    uint32_t cbo,
    uint32_t a0,
    uint32_t v0,
    uint32_t Mt,
    uint32_t Nt,
    uint32_t vstride,
    uint32_t front) {
    cb_reserve_back(cbo, Mt * Nt);
    mul_bcol(cba, cbv, cbo, a0, v0, 0, Mt, Nt, vstride);
    blk_end(cbo, Mt * Nt, front);
}

static __attribute__((noipa)) void p_copy(
    uint32_t cbi,
    uint32_t cbo,
    uint32_t i0,
    uint32_t n,
    uint32_t do_exp,
    uint32_t istride,
    uint32_t front,
    uint32_t nblk) {
    cb_reserve_back(cbo, nblk);
    copy_blk(cbi, cbo, i0, 0, n, do_exp, istride);
    blk_end(cbo, nblk, front);
}
// `nblk` is the block the CB transfers; `n` is how many of its tiles this phase
// actually writes (a Gamma tile is one tile of a Ct-tile column group).
#define PCOPY(cbi, cbo, i0, n, front) p_copy(cbi, cbo, i0, n, 0, 1, front, n)
#define PEXP(cbi, cbo, i0, n, front) p_copy(cbi, cbo, i0, n, 1, 1, front, n)
#define PCOPY1(cbi, cbo, i0, front, nblk) p_copy(cbi, cbo, i0, 1, 0, 1, front, nblk)
#define PZERO(cbo, n, front) p_copy(cb_const, cbo, CST_ZERO, n, 0, 0, front, n)

static __attribute__((noipa)) void p_trb(
    uint32_t cbi, uint32_t cbo, uint32_t i0, uint32_t Rt, uint32_t Nt, uint32_t front, uint32_t nblk) {
    cb_reserve_back(cbo, nblk);
    tr_blk(cbi, cbo, i0, 0, Rt, Nt);
    blk_end(cbo, nblk, front);
}
#define p_tr(cbi, cbo, i0, Rt, Nt, front) p_trb(cbi, cbo, i0, Rt, Nt, front, (Rt) * (Nt))

// ---- egress -------------------------------------------------------------
static __attribute__((noipa)) void egress_f32(uint32_t cbi, uint32_t i0, uint32_t n) {
    cb_reserve_back(cb_egr, MAXBLK);
    COPY_BLK(cbi, cb_egr, i0, 0, n);
    cb_push_back(cb_egr, MAXBLK);
}
static __attribute__((noipa)) void egress_tr(uint32_t cbi, uint32_t i0, uint32_t Rt, uint32_t Nt) {
    cb_reserve_back(cb_egr, MAXBLK);
    tr_blk(cbi, cb_egr, i0, 0, Rt, Nt);
    cb_push_back(cb_egr, MAXBLK);
}
// The prep vector block: the g column at (cbg, g0), then beta, Gamma and w out of cb_veca, gathered into one egress
// block in ST_VEC order.  Gamma's slot holds Gamma * I, the scan's block-diagonal decay operand, then zero tiles;
// exp(dc1) passes through cb_sa, whose uniform push size is KtVb.
static __attribute__((noipa)) void egress_vec4(uint32_t cbg, uint32_t g0) {
    p_copy(cb_veca, cb_sa, VA_DC1, 1, 1, 1, KtVb, KtVb);  // Gamma = exp(dc1), in column 0
    cb_reserve_back(cb_egr, MAXBLK);
    COPY_BLK(cbg, cb_egr, g0, 0, Ct);
    COPY_BLK(cb_veca, cb_egr, VA_BETA, Ct, Ct);
    mul_bcol(cb_const, cb_sa, cb_egr, CST_IDENT, 0, 2 * Ct, 1, 1, 0);
    if constexpr (Ct > 1) {
        ZERO_BLK(cb_egr, 2 * Ct + 1, Ct - 1);
    }
    COPY_BLK(cb_veca, cb_egr, VA_W, 3 * Ct, Ct);
    cb_push_back(cb_egr, MAXBLK);
    cb_pop_front(cb_sa, KtVb);
}
// dq / dk leave through cb_dqk: in the input dtype, or as fp32 planes under DQK_F32 (G > 1) that the host sums
// before rounding once.  dg, dbeta and dh0 leave as exact fp32 through cb_egr (egress_f32): the writer rounds
// them to the gate / state dtype.
static __attribute__((noipa)) void egress_dqk(uint32_t cbi, uint32_t i0, uint32_t n) {
    cb_reserve_back(cb_dqk, DQK_BLK);
    pack_reconfig_data_format(cb_dqk);
    COPY_BLK(cbi, cb_dqk, i0, 0, n);
    pack_reconfig_data_format(cb_egr);
    cb_push_back(cb_dqk, DQK_BLK);
}

// L[t,s] = exp(sum_{s<j<=t} g[j]) for s <= t, 0 above, from the f32 g column
// at (cbg, g0).  The span is a matmul of g, not decay[t] - decay[s]: both
// cumsums grow to ~|sum(g)| over the chunk, and their difference cancels at
// the ~tf32 width of the FPU source registers.  cb_ca, cb_cc and cb_cd are
// scratch; the result lands in cb_cbL and the scratch blocks are released.
static __attribute__((noipa)) void build_L(uint32_t cbg, uint32_t g0) {
    // M[j,s] = g[j] for j > s, so D = LT_ones @ M is the span for s <= t and
    // exactly 0 above the diagonal, where exp() therefore stays finite.
    p_mbc(cb_const, cbg, cb_ca, CST_SLT, g0, Ct, Ct, 1, CtCt);
    PMM(cb_const, cb_ca, cb_cc, CST_LT, 0, Ct, Ct, Ct, CtCt);
    PEXP(cb_cc, cb_cd, 0, CtCt, CtCt);
    PMUL(cb_cd, cb_const, cb_cbL, 0, CST_LT, CtCt, CtCt);

    cb_pop_front(cb_ca, CtCt);
    cb_pop_front(cb_cc, CtCt);
    cb_pop_front(cb_cd, CtCt);
}

}  // namespace

void kernel_main() {
    const uint32_t num_items = get_arg_val<uint32_t>(0);
    const uint32_t num_owned = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_const, cb_const, cb_egr);

    cb_wait_front(cb_const, NCONST_EARLY);
    cb_wait_front(cb_colones, 1);

    // =====================================================================
    // Stage P — prep.  Block = one (bh, chunk) item.
    // =====================================================================
    for (uint32_t p = 0; p < num_items; ++p) {
        cb_wait_front(cb_qin, CtKt);
        cb_wait_front(cb_kin, CtKt);
        cb_wait_front(cb_gatein, 2 * Ct);

        // q~ = q * scale (also the in-dtype -> f32 conversion); k -> f32
        p_mbc(cb_qin, cb_const, cb_ka, 0, CST_SCALE, Ct, Kt, 0, CtKt);
        PCOPY(cb_kin, cb_kb, 0, CtKt, CtKt);
        cb_pop_front(cb_qin, CtKt);
        cb_pop_front(cb_kin, CtKt);

        // ---- chunk_decay_block -----------------------------------------
        // decay = LT_ones @ g ; rmg = decay[C-1] - decay = SUT_ones @ g (the
        // exclusive reverse cumsum) ; w = exp(rmg) ; dc1 = decay + rmg.
        // The copies out of cb_gatein unpack through the ~tf32 SrcA register, but
        // every later read of g and beta goes through SrcA/SrcB at that same
        // width, so the intermediate f32 copy loses nothing.
        PCOPY(cb_gatein, cb_vecc, 0, Ct, Ct);                       // vecc[0] = g (f32)
        PMM(cb_const, cb_vecc, cb_veca, CST_LT, 0, Ct, Ct, 1, Ct);  // decay = LT_ones @ g
        // rmg = decay[C-1] - decay = SUT_ones @ g, the EXCLUSIVE reverse cumsum.
        // w = exp(rmg) is carried to stage G in the scratch rather than
        // recomputed there as exp(dc1 - decay): dc1 and decay are both
        // ~|sum(g)| and nearly equal, so subtracting them cancels
        // catastrophically at the ~tf32 width of the FPU's source registers,
        // and exp() magnifies whatever survives.
        PMM(cb_const, cb_vecc, cb_vecc, CST_SUT, 0, Ct, Ct, 1, 2 * Ct);  // vecc[Ct] = rmg
        PEXP(cb_veca, cb_veca, VA_DECAY, Ct, 2 * Ct);                    // gamma = exp(decay)
        PEXP(cb_vecc, cb_veca, Ct, Ct, 3 * Ct);
        PCOPY(cb_gatein, cb_veca, Ct, Ct, 4 * Ct);                  // beta
        PADD(cb_veca, cb_vecc, cb_veca, VA_DECAY, Ct, Ct, 5 * Ct);  // dc1 = decay + rmg
        cb_pop_front(cb_gatein, 2 * Ct);

        // ---- decay_mask_block ------------------------------------------
        build_L(cb_vecc, 0);

        // ---- Tinv ------------------------------------------------------
        // The forward's A = (I + N)^-1, built there by its blocked inverse: read, never rebuilt.  Negated, so the
        // scan's dS update reads -kcd^T and sums all three of its terms in one DEST pass.
        p_mbc(cb_kb, cb_veca, cb_kc, 0, VA_BETA, Ct, Kt, 1, CtKt);
        cb_wait_front(cb_load_item, LITEM);
        p_mbc(cb_load_item, cb_const, cb_ca, 0, CST_NEG_ONE, Ct, Ct, 0, CtCt);  // -Tinv
        cb_pop_front(cb_load_item, LITEM);

        // ---- chunk_prep_products_block ---------------------------------
        p_mbc(cb_kc, cb_veca, cb_kc, 0, VA_GAMMA, Ct, Kt, 1, 0);
        mm(cb_ca, cb_kc, cb_kd, 0, 0, Ct, Ct, Kt);  // -kcd = -Tinv @ U

        // ---- intra_attn_block ------------------------------------------
        mmT(cb_ka, cb_kb, cb_cc, 0, 0, Ct, Kt, Ct);
        PMUL(cb_cc, cb_cbL, cb_cc, 0, 0, CtCt, 0);  // cb_cc = intra

        p_mbc(cb_ka, cb_veca, cb_ka, 0, VA_GAMMA, Ct, Kt, 1, 0);
        p_mbc(cb_kb, cb_veca, cb_kb, 0, VA_W, Ct, Kt, 1, 0);

        p_tr(cb_ka, cb_ktr, 0, Ct, Kt, CtKt);
        p_tr(cb_cc, cb_ce, 0, Ct, Ct, CtCt);

        // ---- store_prep_block ------------------------------------------
        // kcd^T and Gamma depend only on the item: stage them once here, not on every scan step.
        egress_tr(cb_kd, 0, Ct, Kt);  // -kcd^T
        egress_f32(cb_kb, 0, CtKt);   // P
        egress_vec4(cb_vecc, 0);      // g, beta, Gamma, w
        cb_pop_front(cb_vecc, 2 * Ct);

        // ---- scan_seed_block, per V block ------------------------------
        for (uint32_t vb = 0; vb < NVB; ++vb) {
            cb_wait_front(cb_doin, CtVb);
            PCOPY(cb_doin, cb_vb, 0, CtVb, CtVb);
            cb_pop_front(cb_doin, CtVb);
            mm(cb_ce, cb_vb, cb_vc, 0, 0, Ct, Ct, Vb);  // u = intra^T @ do
            egress_f32(cb_vc, 0, CtVb);
            mm(cb_ktr, cb_vb, cb_sa, 0, 0, Kt, Ct, Vb);  // c = Q^T @ do
            egress_f32(cb_sa, 0, KtVb);

            cb_pop_front(cb_vb, CtVb);
            cb_pop_front(cb_vc, CtVb);
            cb_pop_front(cb_sa, KtVb);
        }

        cb_pop_front(cb_ka, CtKt);
        cb_pop_front(cb_kb, CtKt);
        cb_pop_front(cb_kc, CtKt);
        cb_pop_front(cb_kd, CtKt);
        cb_pop_front(cb_ktr, CtKt);
        cb_pop_front(cb_ca, CtCt);
        cb_pop_front(cb_cbL, CtCt);
        cb_pop_front(cb_cc, CtCt);
        cb_pop_front(cb_ce, CtCt);
        cb_pop_front(cb_veca, kNumVecASlots * Ct);
    }

    // =====================================================================
    // Stage S — the sequential scan.  The state block is resident across all
    // chunk steps; only S_i / v_new / dS / dv_new leave to DRAM.
    // =====================================================================
    for (uint32_t oi = 0; oi < num_owned; ++oi) {
        {  // one scan unit: a value head's V-block
            if constexpr (HAS_DHT) {
                cb_wait_front(cb_vin, MAXV);
                PCOPY(cb_vin, cb_sb, 0, KtVb, KtVb);
            } else {
                PZERO(cb_sb, KtVb, KtVb);
            }
            if constexpr (HAS_DHT) {
                cb_pop_front(cb_vin, MAXV);
            }

            for (uint32_t i = 0; i < NC; ++i) {
                constexpr uint32_t L_P = 0;
                constexpr uint32_t L_U = CtKt;
                constexpr uint32_t L_NKCDT = CtKt + CtVb;
                constexpr uint32_t L_C = 2 * CtKt + CtVb;
                constexpr uint32_t L_GAMMA_I = 2 * CtKt + CtVb + KtVb;
                egress_f32(cb_sb, 0, KtVb);  // dS_{i+1}, which needs none of this step's loads
                cb_wait_front(cb_load_vb, LVB);
                // dv_new = U + P @ dS.  Summed in DEST as U @ I + P @ dS it measured about 4% less accurate.
                mm(cb_load_vb, cb_sb, cb_va, L_P, 0, Ct, Kt, Vb);
                PADD(cb_load_vb, cb_va, cb_vb, L_U, 0, CtVb, CtVb);
                cb_pop_front(cb_va, CtVb);
                egress_f32(cb_vb, 0, CtVb);
                // dS = dS @ (Gamma I) + C @ I + (-kcd^T) @ dv_new, in place
                cb_reserve_back(cb_sb, KtVb);
                mm_sum(
                    cb_sb, 0, cb_load_vb, L_GAMMA_I, cb_load_vb, L_C, cb_load_vb, L_NKCDT, cb_vb, 0, cb_sb, Kt, Ct, Vb);
                cb_pop_front(cb_load_vb, LVB);
                blk_end(cb_sb, KtVb, 0);
                cb_pop_front(cb_vb, CtVb);
            }

            if constexpr (HAS_H0) {
                egress_f32(cb_sb, 0, KtVb);  // dh0 = dS_0
            }
            cb_pop_front(cb_sb, KtVb);
        }
    }

    // =====================================================================
    // Stage G — gradient assembly.  V-reduced terms accumulate in L1.
    // =====================================================================
    cb_wait_front(cb_const, NCONST);  // NSTRICT and UT
    for (uint32_t p = 0; p < num_items; ++p) {
        constexpr uint32_t I_TINV = 0;
        constexpr uint32_t I_G = CtCt;
        constexpr uint32_t I_BETA = CtCt + Ct;
        constexpr uint32_t I_GAMMA = CtCt + 2 * Ct;
        constexpr uint32_t I_W = CtCt + 3 * Ct;
        cb_wait_front(cb_qin, CtKt);
        cb_wait_front(cb_kin, CtKt);
        cb_wait_front(cb_load_item, LITEM);

        // ---- rebuild the decay vector block ----------------------------
        PMM(cb_const, cb_load_item, cb_veca, CST_LT, I_G, Ct, Ct, 1, Ct);  // decay = LT_ones @ g
        PEXP(cb_veca, cb_veca, VA_DECAY, Ct, 2 * Ct);
        PCOPY(cb_load_item, cb_veca, I_W, Ct, 3 * Ct);  // w, carried in the scratch
        PCOPY(cb_load_item, cb_veca, I_BETA, Ct, 4 * Ct);
        PCOPY(cb_load_item, cb_veca, I_GAMMA, Ct, 5 * Ct);

        build_L(cb_load_item, I_G);

        p_tr(cb_load_item, cb_ce, I_TINV, Ct, Ct, CtCt);
        cb_pop_front(cb_load_item, LITEM);

        PCOPY(cb_kin, cb_kb, 0, CtKt, CtKt);
        p_mbc(cb_qin, cb_const, cb_ke, 0, CST_SCALE, Ct, Kt, 0, CtKt);
        cb_pop_front(cb_qin, CtKt);
        cb_pop_front(cb_kin, CtKt);
        p_mbc(cb_kb, cb_veca, cb_ka, 0, VA_BETA, Ct, Kt, 1, CtKt);
        p_mbc(cb_ka, cb_veca, cb_ka, 0, VA_GAMMA, Ct, Kt, 1, 0);

        // ---- V-block loop ----------------------------------------------
        for (uint32_t vb = 0; vb < NVB; ++vb) {
            constexpr uint32_t L_VNEW = 0;
            constexpr uint32_t L_DVNEW = CtVb;
            constexpr uint32_t L_S = 2 * CtVb;
            constexpr uint32_t L_DS = 2 * CtVb + KtVb;
            const bool first = (vb == 0);
            const bool last = (vb == NVB - 1);
            cb_wait_front(cb_vin, MAXV);
            cb_wait_front(cb_doin, CtVb);
            cb_wait_front(cb_load_vb, LVB);

            PCOPY(cb_vin, cb_vb, 0, CtVb, CtVb);
            PCOPY(cb_doin, cb_va, 0, CtVb, CtVb);
            cb_pop_front(cb_vin, MAXV);
            cb_pop_front(cb_doin, CtVb);

            // dv_beta = Tinv^T @ dv_new
            mm(cb_ce, cb_load_vb, cb_vc, 0, L_DVNEW, Ct, Ct, Vb);
            // dv = dv_beta * beta   (the only V-local output)
            cb_reserve_back(cb_gegr, MAXBLK_G);
            pack_reconfig_data_format(cb_gegr);
            mul_bcol(cb_vc, cb_veca, cb_gegr, 0, VA_BETA, 0, Ct, Vb, 1);
            pack_reconfig_data_format(cb_egr);
            cb_push_back(cb_gegr, MAXBLK_G);
            // dbeta_v += rowsum_V(dv_beta * v)
            PMUL(cb_vc, cb_vb, cb_vc, 0, 0, CtVb, 0);
            mm_accum(cb_vc, cb_colones, cb_vecc, 0, 0, Ct, Vb, 1, 0, first, last);
            // v_beta = v * beta
            p_mbc(cb_vb, cb_veca, cb_vb, 0, VA_BETA, Ct, Vb, 1, 0);
            // d_attn += dv_new @ v_beta^T ; Mraw += do @ v_new^T
            mm_accum(cb_load_vb, cb_vb, cb_cd, L_DVNEW, 0, Ct, Vb, Ct, 1, first, last);
            mm_accum(cb_va, cb_load_vb, cb_cc, 0, L_VNEW, Ct, Vb, Ct, 1, first, last);
            mm_accum(cb_va, cb_load_vb, cb_kc, 0, L_S, Ct, Vb, Kt, 1, first, last);             // dQ
            mm_accum(cb_load_vb, cb_load_vb, cb_kf, L_DVNEW, L_S, Ct, Vb, Kt, 1, first, last);  // ndkcd
            // dP += v_new @ dS^T
            mm_accum(cb_load_vb, cb_load_vb, cb_kd, L_VNEW, L_DS, Ct, Vb, Kt, 1, first, last);
            // dGamma partial: rowsum_V(dS * S) as a [Kt,1] column
            PMUL(cb_load_vb, cb_load_vb, cb_sa, L_S, L_DS, KtVb, KtVb);
            cb_pop_front(cb_load_vb, LVB);
            mm_accum(cb_sa, cb_colones, cb_sb, 0, 0, Kt, Vb, 1, 0, first, last);
            cb_pop_front(cb_sa, KtVb);

            cb_pop_front(cb_va, CtVb);
            cb_pop_front(cb_vb, CtVb);
            cb_pop_front(cb_vc, CtVb);
        }

        // ---- dbeta_v out of the rolling accumulator into the column list --
        PCOPY(cb_vecc, cb_vecb, 0, Ct, Ct);  // VB_DBETA_V
        cb_pop_front(cb_vecc, Ct);

        // ---- M = Mraw . L ----------------------------------------------
        PMUL(cb_cc, cb_cbL, cb_cc, 0, 0, CtCt, 0);

        // ---- d_attn -= ndkcd @ U^T ; ndU = Tinv^T @ ndkcd --------------
        mmT(cb_kf, cb_ka, cb_ca, 0, 0, Ct, Kt, Ct);
        PSUB(cb_cd, cb_ca, cb_cd, 0, 0, CtCt, 0);
        cb_pop_front(cb_ca, CtCt);
        mm(cb_ce, cb_kf, cb_ktr, 0, 0, Ct, Ct, Kt);  // cb_ktr = ndU
        cb_pop_front(cb_kf, CtKt);

        // ---- dAn = (Tinv^T d_attn Tinv^T) . NSTRICT ; W = dAn . L ------
        mm(cb_cd, cb_ce, cb_ca, 0, 0, Ct, Ct, Ct);
        mm_ip(cb_ce, cb_ca, cb_cd, 0, 0, Ct, Ct, Ct);
        cb_pop_front(cb_ca, CtCt);
        PMUL(cb_cd, cb_const, cb_cd, 0, CST_NSTRICT, CtCt, 0);
        PMUL(cb_cd, cb_cbL, cb_cd, 0, 0, CtCt, 0);  // cb_cd = W
        cb_pop_front(cb_ce, CtCt);

        // ---- dgamma*gamma = rowsum(dQ . q~)*gamma - rowsum(ndU . U) -----
        PMUL(cb_ktr, cb_ka, cb_kf, 0, 0, CtKt, CtKt);
        PMM(cb_kf, cb_colones, cb_vecb, 0, 0, Ct, Kt, 1, 2 * Ct);  // VB_S1 = s1
        PMUL(cb_kc, cb_ke, cb_kf, 0, 0, CtKt, 0);
        PMM(cb_kf, cb_colones, cb_vecc, 0, 0, Ct, Kt, 1, Ct);   // s2
        PMUL(cb_vecc, cb_veca, cb_vecc, 0, VA_GAMMA, Ct, 0);    // s2 * gamma
        PSUB(cb_vecc, cb_vecb, cb_vecb, 0, VB_S1, Ct, 3 * Ct);  // VB_DGG = dgamma*gamma
        cb_pop_front(cb_vecc, Ct);
        cb_pop_front(cb_ka, CtKt);

        p_mbc(cb_kb, cb_veca, cb_ka, 0, VA_BETA, Ct, Kt, 1, CtKt);

        // ---- R = M . (q~ k^T) + W . (k_beta k^T) -----------------------
        mmT(cb_ke, cb_kb, cb_ca, 0, 0, Ct, Kt, Ct);
        PMUL(cb_cc, cb_ca, cb_ce, 0, 0, CtCt, CtCt);
        cb_pop_front(cb_ca, CtCt);
        mmT(cb_ka, cb_kb, cb_ca, 0, 0, Ct, Kt, Ct);
        PMUL(cb_cd, cb_ca, cb_ca, 0, 0, CtCt, 0);
        PADD(cb_ce, cb_ca, cb_ce, 0, 0, CtCt, 0);  // cb_ce = R
        cb_pop_front(cb_ca, CtCt);

        // d_decay needs rowsum(R) - rowsum(R^T).  Subtracting the two SUMS is a
        // catastrophic cancellation when the gate is strongly decaying (the two
        // sums nearly cancel and only the matmul's ~19-bit SrcA truncation
        // survives).  Subtract ELEMENTWISE first, where both operands are O(1),
        // then reduce once: same answer, one reduce instead of two.
        p_tr(cb_ce, cb_ca, 0, Ct, Ct, CtCt);
        PSUB(cb_ce, cb_ca, cb_ce, 0, 0, CtCt, 0);
        cb_pop_front(cb_ca, CtCt);
        PMM(cb_ce, cb_colones, cb_vecb, 0, 0, Ct, Ct, 1, 4 * Ct);  // VB_RMC = rowsum(R - R^T)
        cb_pop_front(cb_ce, CtCt);

        // ---- dw*w ------------------------------------------------------
        PMUL(cb_kd, cb_kb, cb_kf, 0, 0, CtKt, 0);
        PMM(cb_kf, cb_colones, cb_vecc, 0, 0, Ct, Kt, 1, Ct);
        PMUL(cb_vecc, cb_veca, cb_vecb, 0, VA_W, Ct, 5 * Ct);  // VB_DWW = dw*w
        cb_pop_front(cb_vecc, Ct);

        // ---- dq = scale * (dQ*gamma + M @ k) ---------------------------
        p_mbc(cb_kc, cb_veca, cb_kc, 0, VA_GAMMA, Ct, Kt, 1, 0);
        mm_ip(cb_cc, cb_kb, cb_kf, 0, 0, Ct, Ct, Kt);
        PADD(cb_kc, cb_kf, cb_kc, 0, 0, CtKt, 0);
        cb_reserve_back(cb_dqk, DQK_BLK);
        pack_reconfig_data_format(cb_dqk);
        mul_bcol(cb_kc, cb_const, cb_dqk, 0, CST_SCALE, 0, Ct, Kt, 0);
        pack_reconfig_data_format(cb_egr);
        cb_push_back(cb_dqk, DQK_BLK);

        // ---- dk_beta = W @ k - ndU * gamma -----------------------------
        mm_ip(cb_cd, cb_kb, cb_kc, 0, 0, Ct, Ct, Kt);
        p_mbc(cb_ktr, cb_veca, cb_ktr, 0, VA_GAMMA, Ct, Kt, 1, 0);
        PSUB(cb_kc, cb_ktr, cb_kc, 0, 0, CtKt, 0);  // cb_kc = dk_beta
        cb_pop_front(cb_ktr, CtKt);

        // ---- dbeta = dbeta_v + rowsum_K(dk_beta * k) -------------------
        PMUL(cb_kc, cb_kb, cb_kf, 0, 0, CtKt, 0);
        PMM(cb_kf, cb_colones, cb_vecc, 0, 0, Ct, Kt, 1, Ct);
        PADD(cb_vecb, cb_vecc, cb_vecb, VB_DBETA_V, 0, Ct, 6 * Ct);  // VB_DBETA = dbeta
        cb_pop_front(cb_vecc, Ct);
        egress_f32(cb_vecb, VB_DBETA, Ct);

        // ---- dk = M^T q~ + dP*w + W^T k_beta + dk_beta*beta ------------
        p_tr(cb_cc, cb_ca, 0, Ct, Ct, CtCt);
        mm_ip(cb_ca, cb_ke, cb_kf, 0, 0, Ct, Ct, Kt);
        cb_pop_front(cb_ca, CtCt);
        p_mbc(cb_kd, cb_veca, cb_kd, 0, VA_W, Ct, Kt, 1, 0);
        PADD(cb_kf, cb_kd, cb_kf, 0, 0, CtKt, 0);
        p_tr(cb_cd, cb_ca, 0, Ct, Ct, CtCt);
        mm_ip(cb_ca, cb_ka, cb_kd, 0, 0, Ct, Ct, Kt);
        cb_pop_front(cb_ca, CtCt);
        PADD(cb_kf, cb_kd, cb_kf, 0, 0, CtKt, 0);
        p_mbc(cb_kc, cb_veca, cb_kd, 0, VA_BETA, Ct, Kt, 1, 0);
        PADD(cb_kf, cb_kd, cb_kf, 0, 0, CtKt, 0);
        egress_dqk(cb_kf, 0, CtKt);

        // ---- dGamma = sum(dS . S) --------------------------------------
        // cb_sb holds the accumulated [Kt,1] column; transpose it into cb_sa
        // and reduce.  The [1,Kt] row rides in a full KtVb block: cb_sa's push
        // size must stay uniform, or a later KtVb block straddles the fifo end.
        p_trb(cb_sb, cb_sa, 0, Kt, 1, Kt, KtVb);
        PMMB(cb_sa, cb_colones, cb_vecc, 0, 0, 1, Kt, 1, Ct, Ct);  // dGamma (element [0,0] only)
        cb_pop_front(cb_sa, KtVb);
        cb_pop_front(cb_sb, Kt);
        PCOPY1(cb_veca, cb_vecb, VA_DC1, 7 * Ct, Ct);  // VB_GAMMA = Gamma
        cb_reserve_back(cb_vecc, Ct);
        MUL_BLK(cb_vecc, cb_vecb, cb_vecc, 0, VB_GAMMA, 0, 1);
        // Only tile 0 carries the scalar; the rest of the Ct-tile column must be
        // ZERO, because the LT_ones spread below sums the whole column.
        if constexpr (Ct > 1) {
            ZERO_BLK(cb_vecc, 1, Ct - 1);
        }
        inplace_end(cb_vecc, Ct);  // dGamma * Gamma, in element [0,0]
        // Spread it down the column with LT_ones: only x[0] is non-zero, so
        // (LT @ x)[t] == x[0] for every t.
        PMM(cb_const, cb_vecc, cb_vecb, CST_LT, 0, Ct, Ct, 1, 8 * Ct);  // VB_DGGAM
        cb_pop_front(cb_vecc, Ct);

        // ---- dg = UT @ (rowsum(R - R^T) + dgg) - NSTRICT @ dww + dGamma*Gamma
        PADD(cb_vecb, cb_vecb, cb_vecc, VB_RMC, VB_DGG, Ct, Ct);        // e
        PMM(cb_const, cb_vecc, cb_vecb, CST_UT, 0, Ct, Ct, 1, 9 * Ct);  // VB_UTE = UT @ e
        cb_pop_front(cb_vecc, Ct);
        PMM(cb_const, cb_vecb, cb_vecc, CST_NSTRICT, VB_DWW, Ct, Ct, 1, Ct);
        PSUB(cb_vecb, cb_vecc, cb_vecc, VB_UTE, 0, Ct, 0);
        cb_reserve_back(cb_egr, MAXBLK);
        ADD_BLK(cb_vecc, cb_vecb, cb_egr, 0, VB_DGGAM, 0, Ct);
        cb_push_back(cb_egr, MAXBLK);
        cb_pop_front(cb_vecc, Ct);

        // ---- release the item ------------------------------------------
        cb_pop_front(cb_vecb, kNumVecBSlots * Ct);
        cb_pop_front(cb_ka, CtKt);
        cb_pop_front(cb_kb, CtKt);
        cb_pop_front(cb_kc, CtKt);
        cb_pop_front(cb_kd, CtKt);
        cb_pop_front(cb_ke, CtKt);
        cb_pop_front(cb_kf, CtKt);
        cb_pop_front(cb_cbL, CtCt);
        cb_pop_front(cb_cc, CtCt);
        cb_pop_front(cb_cd, CtCt);
        cb_pop_front(cb_veca, kNumVecASlots * Ct);
    }
}
