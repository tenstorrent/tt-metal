// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA decode stage: the compute RISCs (design: tt/mk/qsa_stage.py). A command interpreter: the BRISC pushes CB_CMD
// pages {op, a, b, c} in the order it feeds the data:
//   OP_PIX {completing}: indexer q: per-head RMSNorm(1 + w) (fp32 SFPU), partial RoPE (dims 0-63); on a group
//                        completion the compressed key (mean -> RMSNorm -> RoPE at the group start)
//   OP_PREST:            q heads and k (RMSNorm, RoPE), v -> bf16, sigmoid(gate)
//   OP_SCORE {n}:        n compressed-key tile rows: S = q_idx . Kc^T (4 heads; HiFi4), relu, column sum / sqrt(128)
//   OP_ATT {nch, mask}:  a partial over nch gathered 32-token chunks: tilize, S = Q K^T (Q pre-scaled by 1/16), mask
//                        on the last chunk, m = rowmax, P = exp(S - m), l = rowsum P, O = P V
//   OP_COMB {nst}:       the owner's combine of its user's partials (stacked 8 per tile: rows 4 p + h):
//                        E = exp(m_p,h - M_h), W_s = W01 * E (row bcast), O = sum_s W_s O_s, l = sum_s W_s l_s,
//                        out = O / l * sigmoid(gate) (bf16)
// fp32 DST (half sync: 4 tiles per acquire); the fp32 CBs read by copy_tile are unpacked straight to DST. Every SFPU op
// runs on the top 16 rows only (VectorMode::R): the stage's rows are q heads 0-3, k (4), user rows 0-3 / row 0.
#pragma once

#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/compat/pin_compute.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/qsa_cbs.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/qsa_common.hpp"

// QSA_OS (env QSA_OS, bit 1: TRISC): the stage's code optimized for size (kernel text / config window; the
// GDN -> QSA program boundary waits for the config) instead of the kernel's default level
#if defined(QSA_OS) && (QSA_OS & 1) && defined(TRISC_PACK)  // (math: LLK immediates need -O3; unpack grew)
#pragma GCC push_options
#pragma GCC optimize("Os")
// the op bodies as real functions defined here (ALWI would inline them into kernel_main, outside this region)
#define QSA_OP __attribute__((noinline))
#else
#define QSA_OP ALWI
#endif
namespace qsa {

constexpr uint32_t F_EPS = 0x358637BDu;         // 1e-6f
constexpr uint32_t F_INV256 = 0x3B800000u;      // 1 / 256
constexpr uint32_t F_INV128 = 0x3C000000u;      // 1 / 128
constexpr uint32_t F_QUARTER = 0x3E800000u;     // 0.25
constexpr uint32_t F_INVSQRT128 = 0x3DB504F3u;  // 1 / sqrt(128)

// (qsa_dm.hpp cb_shift; TRISC CB addresses and sizes are in 16-B units)
ALWI void tc_shift(uint32_t cb, uint32_t off, uint32_t bytes) {
    UNPACK(({
        LocalCBInterface& i = get_local_cb_interface(cb);
        const uint32_t base = i.fifo_limit - i.fifo_size + (off >> cb_addr_shift);
        i.fifo_rd_ptr += off >> cb_addr_shift;
        i.fifo_limit = base + (bytes >> cb_addr_shift);
        i.fifo_size = bytes >> cb_addr_shift;
        i.fifo_num_pages = i.fifo_size / i.fifo_page_size;
    }));
    PACK(({
        LocalCBInterface& i = get_local_cb_interface(cb);
        const uint32_t base = i.fifo_limit - i.fifo_size + (off >> cb_addr_shift);
        i.fifo_wr_ptr += off >> cb_addr_shift;
        i.fifo_limit = base + (bytes >> cb_addr_shift);
        i.fifo_size = bytes >> cb_addr_shift;
        i.fifo_num_pages = i.fifo_size / i.fifo_page_size;
    }));
}
ALWI void tc_rewind(uint32_t cb) {
    UNPACK(({
        LocalCBInterface& i = get_local_cb_interface(cb);
        i.fifo_rd_ptr = i.fifo_limit - i.fifo_size;
    }));
    PACK(({
        LocalCBInterface& i = get_local_cb_interface(cb);
        i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
        i.fifo_wr_tile_ptr = 0;
    }));
}
// debug timestamps of the pack thread (QSA_DEBUG_TS_TRISC, env QSA_TRISC_TS=1; kept apart from QSA_DEBUG_TS since
// the B = 32 timing build is at the kernel config limit): words 48 + i of the scratch timestamp area (flushed by the
// NCRISC)
#if defined(QSA_DEBUG_TS_TRISC)
ALWI void tts(uint32_t i) {
    PACK(({
        LocalCBInterface& c = get_local_cb_interface(CB_SCR);
        reinterpret_cast<volatile uint32_t*>(((c.fifo_limit - c.fifo_size) << cb_addr_shift) + SCR_TS_OFF)[48 + i] =
            ckernel::reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }));
}
#else
ALWI void tts(uint32_t) {}
#endif

ALWI void load(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}
ALWI void pack_to(uint32_t d, uint32_t cb) {
    pack_reconfig_data_format(cb);
    pack_tile(d, cb);
}
ALWI void sfmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o, VectorMode::R);
}
ALWI void sfadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o, VectorMode::R);
}
ALWI void sfsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o, VectorMode::R);
}

// rows of cbx (nt tiles): x * rsqrt(mean(x^2) + eps) * w  -> nt tiles of out (reserved / pushed here)
ALWI void rmsnorm(uint32_t cbx, uint32_t cbw, uint32_t nt, uint32_t inv_n, uint32_t out) {
    cb_wait_front(cbx, nt);
    cb_wait_front(cbw, nt);
    cb_reserve_back(CB_TMP2, 1);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(1, 0.0f);
    for (uint32_t d = 0; d < nt; ++d) {
        load(cbx, d, 0);
        sfmul(0, 0, 0);
        sfadd(1, 0, 1);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(1);
    binop_with_scalar_tile_init();
    mul_unary_tile(1, inv_n, VectorMode::R);
    add_unary_tile(1, F_EPS, VectorMode::R);
    rsqrt_tile_init();
    rsqrt_tile(1, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(1, CB_TMP2);
    tile_regs_release();
    cb_push_back(CB_TMP2, 1);
    cb_wait_front(CB_TMP2, 1);
    cb_reserve_back(out, nt);
    for (uint32_t d = 0; d < nt; ++d) {
        tile_regs_acquire();
        load(cbx, d, 0);
        load(CB_TMP2, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1, VectorMode::R);
        load(cbw, d, 2);
        sfmul(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, out);
        tile_regs_release();
    }
    cb_push_back(out, nt);
    cb_pop_front(CB_TMP2, 1);
}

// tile d of the normalized block (front of CB_TMP) -> DST 0 (RoPE for d < 2 with cos / sin tiles ci, si of CB_ROPE)
ALWI void rope_tile(uint32_t d, uint32_t ci, uint32_t si) {
    if (d >= 2) {
        load(CB_TMP, d, 0);
        return;
    }
    load(CB_TMP, d, 0);
    load(CB_ROPE, ci, 1);
    sfmul(0, 1, 0);
    load(CB_TMP, 1 - d, 2);
    load(CB_ROPE, si, 3);
    sfmul(2, 3, 2);
    if (d == 0) {
        sfsub(0, 2, 0);  // x0 c - x1 s
    } else {
        sfadd(0, 2, 0);  // x1 c + x0 s
    }
}

// prologue part 1 (on the critical path to the score): indexer q (-> CB_QI) and, on a group completion, the
// compressed key (-> CB_KC16). Leaves CB_ROPE (rows 0-4: cos / sin at pos) for part 2.
QSA_OP void op_pix(bool completing, bool pop_rope) {
    tc_rewind(CB_TMP);
    cb_wait_front(CB_ROPE, 4);
    rmsnorm(CB_XIX, CB_WIX, 4, F_INV128, CB_TMP);
    cb_wait_front(CB_TMP, 4);
    cb_reserve_back(CB_QI, 4);
    for (uint32_t d = 0; d < 4; ++d) {
        tile_regs_acquire();
        rope_tile(d, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_QI);
        tile_regs_release();
    }
    cb_push_back(CB_QI, 4);
    tts(0);
    cb_pop_front(CB_TMP, 4);
    cb_pop_front(CB_XIX, 4);
    cb_pop_front(CB_WIX, 4);
    if (completing) {
        // mean of the 4 raw keys (rows 0-3) -> row 0
        cb_wait_front(CB_XCM, 4);
        cb_reserve_back(CB_TMP, 4);
        for (uint32_t d = 0; d < 4; ++d) {
            tile_regs_acquire();
            load(CB_XCM, d, 0);
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, F_QUARTER, VectorMode::R);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_TMP);
            tile_regs_release();
        }
        cb_push_back(CB_TMP, 4);
        cb_pop_front(CB_XCM, 4);
        rmsnorm(CB_TMP, CB_WKC, 4, F_INV128, CB_TMP);  // means at the front, normalized behind them
        cb_pop_front(CB_TMP, 4);
        cb_wait_front(CB_TMP, 4);
        cb_reserve_back(CB_KC16, 4);
        for (uint32_t d = 0; d < 4; ++d) {
            tile_regs_acquire();
            rope_tile(d, 2, 3);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_KC16);
            tile_regs_release();
        }
        cb_push_back(CB_KC16, 4);
        cb_pop_front(CB_TMP, 4);
        cb_pop_front(CB_WKC, 4);
    }
    if (pop_rope) {  // part 2 runs on a helper core (its own CB_ROPE)
        cb_pop_front(CB_ROPE, 4);
    }
}

// prologue part 2 (overlaps the score / top-k when a user is sparse): q heads (-> CB_Q32), the k | v cache row
// (-> CB_QK16 row 4, CB_V16 row 0), sigmoid(gate) (-> CB_G)
QSA_OP void op_prest(uint32_t mask) {
    tc_rewind(CB_TMP);
    if (mask & 1) {
        cb_wait_front(CB_ROPE, 4);
        cb_wait_front(CB_M4, 1);
        // q heads (rows 0-3, pre-scaled by 1/16 in the weights) and k (row 4)
        rmsnorm(CB_XQK, CB_WQK, 8, F_INV256, CB_TMP);
        cb_wait_front(CB_TMP, 8);
        cb_reserve_back(CB_Q32, 8);
        cb_reserve_back(CB_QK16, 8);
        for (uint32_t d = 0; d < 8; ++d) {
            tile_regs_acquire();
            rope_tile(d, 0, 1);
            load(CB_M4, 0, 3);
            sfmul(0, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_QK16);
            pack_to(2, CB_Q32);
            tile_regs_release();
        }
        cb_push_back(CB_QK16, 8);
        cb_push_back(CB_Q32, 8);
        cb_pop_front(CB_TMP, 8);
        cb_pop_front(CB_XQK, 8);
        cb_pop_front(CB_WQK, 8);
        cb_pop_front(CB_ROPE, 4);
        cb_pop_front(CB_M4, 1);
    }
    if (mask & 2) {
        cb_wait_front(CB_XV, 8);
        cb_reserve_back(CB_V16, 8);
        for (uint32_t d = 0; d < 8; ++d) {
            tile_regs_acquire();
            load(CB_XV, d, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_V16);
            tile_regs_release();
        }
        cb_push_back(CB_V16, 8);
        cb_pop_front(CB_XV, 8);
        cb_wait_front(CB_XG, 8);
        cb_reserve_back(CB_G, 8);
        for (uint32_t d = 0; d < 8; ++d) {
            tile_regs_acquire();
            load(CB_XG, d, 0);
            sigmoid_tile_init();
            sigmoid_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_G);
            tile_regs_release();
        }
        cb_push_back(CB_G, 8);
        cb_pop_front(CB_XG, 8);
    }
    tts(2);
}

// n compressed-key tile rows, up to 4 per DST batch (never straddling the CB_KC ring end, as the BRISC fills it)
QSA_OP void op_score(uint32_t n, uint32_t& kc_rd) {
    cb_wait_front(CB_QIS, 4);
    uint32_t i = 0;
    while (i < n) {
        uint32_t m = n - i;
        if (m > 4) {
            m = 4;
        }
        const uint32_t room = (KC_PAGES - kc_rd) / 4;
        if (m > room) {
            m = room;
        }
        cb_wait_front(CB_KC, 4 * m);
        tc_rewind(CB_SR);
        cb_reserve_back(CB_SR, m);
        tile_regs_acquire();
        reconfig_data_format(CB_KC, CB_QIS);
        matmul_init(CB_QIS, CB_KC, 1);
        for (uint32_t j = 0; j < m; ++j) {
            for (uint32_t d = 0; d < 4; ++d) {
                matmul_tiles(CB_QIS, CB_KC, d, 4 * j + d, j);
            }
        }
        relu_tile_init();
        for (uint32_t j = 0; j < m; ++j) {
            relu_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SR);
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile(j, CB_SR);
        }
        tile_regs_release();
        cb_push_back(CB_SR, m);
        cb_pop_front(CB_KC, 4 * m);
        kc_rd = (kc_rd + 4 * m) % KC_PAGES;
        cb_wait_front(CB_SR, m);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_SR);
        copy_init(CB_SR);
        for (uint32_t j = 0; j < m; ++j) {
            copy_tile(CB_SR, j, j);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        for (uint32_t j = 0; j < m; ++j) {
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < m; ++j) {
            mul_unary_tile(j, F_INVSQRT128, VectorMode::R);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SC);
        for (uint32_t j = 0; j < m; ++j) {
            cb_reserve_back(CB_SC, 1);
            pack_tile(j, CB_SC);
            cb_push_back(CB_SC, 1);
        }
        tile_regs_release();
        cb_pop_front(CB_SR, m);
        i += m;
    }
    cb_pop_front(CB_QIS, 4);
    tts(1);
}

QSA_OP void op_attend(uint32_t nch, bool masked, bool popq) {
#if defined(QSA_DBG_NOCOMPUTE)
    // timing experiment only (wrong output): consume the gathered chunks, emit uninitialized partials
    cb_wait_front(CB_QA, 8);
    for (uint32_t i = 0; i < nch; ++i) {
        cb_wait_front(CB_KVRM, 16);
        cb_pop_front(CB_KVRM, 16);
    }
    if (masked) {
        cb_wait_front(CB_MASK, 1);
        cb_pop_front(CB_MASK, 1);
    }
    cb_reserve_back(CB_MX, 1);
    cb_push_back(CB_MX, 1);
    cb_reserve_back(CB_L, 1);
    cb_push_back(CB_L, 1);
    cb_reserve_back(CB_O, 8);
    cb_push_back(CB_O, 8);
    if (popq) {
        cb_pop_front(CB_QA, 8);
    }
    return;
#endif
    tc_rewind(CB_KV);
    tc_rewind(CB_S);
    tc_rewind(CB_P);
    tc_rewind(CB_E);
    cb_wait_front(CB_QA, 8);
    for (uint32_t i = 0; i < nch; ++i) {
        cb_wait_front(CB_KVRM, 16);
        cb_reserve_back(CB_KV, 16);
        reconfig_data_format_srca(CB_KVRM);
        pack_reconfig_data_format(CB_KV);
#if QSA_KV_BFP8
        // K1-3: the chunk arrives as 16 bfp8_b tiles: unpack-copy to bf16 (exact: bfp8_b values are bf16 values)
        copy_init(CB_KVRM);
        for (uint32_t q = 0; q < 16; q += 4) {
            tile_regs_acquire();
            for (uint32_t d = 0; d < 4; ++d) {
                copy_tile(CB_KVRM, q + d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < 4; ++d) {
                pack_tile(d, CB_KV);
            }
            tile_regs_release();
        }
#else
        tilize_init(CB_KVRM, 16, CB_KV);
        tilize_block(CB_KVRM, 16, CB_KV);
        tilize_uninit(CB_KVRM, CB_KV);
#endif
        cb_push_back(CB_KV, 16);
        cb_pop_front(CB_KVRM, 16);
        cb_wait_front(CB_KV, 16 * (i + 1));
        cb_reserve_back(CB_S, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_QA);
        matmul_init(CB_QA, CB_KV, 1);
        for (uint32_t d = 0; d < 8; ++d) {
            matmul_tiles(CB_QA, CB_KV, d, 16 * i + d, 0);
        }
        const bool mk = masked && i + 1 == nch;
        if (mk) {
            cb_wait_front(CB_MASK, 1);
            load(CB_MASK, 0, 1);
            sfadd(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_S);
        tile_regs_release();
        cb_push_back(CB_S, 1);
        if (mk) {
            cb_pop_front(CB_MASK, 1);
        }
    }
    cb_wait_front(CB_S, nch);
    // m = rowmax
    cb_reserve_back(CB_MX, 1);
    tile_regs_acquire();
    load(CB_S, 0, 0);
    for (uint32_t i = 1; i < nch; ++i) {
        load(CB_S, i, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0, VectorMode::R);
    }
    sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
    sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MX);
    tile_regs_release();
    cb_push_back(CB_MX, 1);
    tts(3);
    cb_wait_front(CB_MX, 1);
    // P = exp(S - m)
#if QSA_W2
    if (nch <= 3) {  // W2: all chunks in one DST acquire (m in DST 3): one init per op, one pack sync
        cb_reserve_back(CB_P, nch);
        cb_reserve_back(CB_E, nch);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S);
        copy_init(CB_S);
        for (uint32_t i = 0; i < nch; ++i) {
            copy_tile(CB_S, i, i);
        }
        load(CB_MX, 0, 3);
        sfpu_sub_bcast_col_init();
        for (uint32_t i = 0; i < nch; ++i) {
            sfpu_sub_bcast_col(i, 3, VectorMode::R);
        }
        exp_tile_init();
        for (uint32_t i = 0; i < nch; ++i) {
            exp_tile(i, VectorMode::R);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_P);
        for (uint32_t i = 0; i < nch; ++i) {
            pack_tile(i, CB_P);
        }
        pack_reconfig_data_format(CB_E);
        for (uint32_t i = 0; i < nch; ++i) {
            pack_tile(i, CB_E);
        }
        tile_regs_release();
        cb_push_back(CB_P, nch);
        cb_push_back(CB_E, nch);
    } else
#endif
        for (uint32_t i = 0; i < nch; ++i) {
            cb_reserve_back(CB_P, 1);
            cb_reserve_back(CB_E, 1);
            tile_regs_acquire();
            load(CB_S, i, 0);
            load(CB_MX, 0, 1);
            sfpu_sub_bcast_col_init();
            sfpu_sub_bcast_col(0, 1, VectorMode::R);
            exp_tile_init();
            exp_tile(0, VectorMode::R);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_P);
            pack_to(0, CB_E);
            tile_regs_release();
            cb_push_back(CB_P, 1);
            cb_push_back(CB_E, 1);
        }
    // l = rowsum P
    cb_wait_front(CB_E, nch);
    cb_reserve_back(CB_L, 1);
    tile_regs_acquire();
    load(CB_E, 0, 0);
    for (uint32_t i = 1; i < nch; ++i) {
        load(CB_E, i, 1);
        sfadd(0, 1, 0);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_L);
    tile_regs_release();
    cb_push_back(CB_L, 1);
    tts(4);
    // O = P V
    cb_wait_front(CB_P, nch);
    cb_reserve_back(CB_O, 8);
    for (uint32_t half = 0; half < 2; ++half) {
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_P);
        matmul_init(CB_P, CB_KV, 0);
        for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t i = 0; i < nch; ++i) {
                matmul_tiles(CB_P, CB_KV, i, 16 * i + 8 + 4 * half + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, CB_O);
        }
        tile_regs_release();
    }
    cb_push_back(CB_O, 8);
    tts(5);
    cb_pop_front(CB_KV, 16 * nch);
    cb_pop_front(CB_S, nch);
    cb_pop_front(CB_P, nch);
    cb_pop_front(CB_E, nch);
    if (popq) {  // QSA_KEEPQ: the core's next partial of the same user keeps this Q
        cb_pop_front(CB_QA, 8);
    }
}

QSA_OP void op_combine(uint32_t nst) {
    tc_rewind(CB_MST);  // (the NCRISC rewinds them too, before its push: qsa_ncrisc)
    tc_rewind(CB_LST);
    tc_rewind(CB_OST);
    tc_rewind(CB_WS);
    tc_rewind(CB_EW);  // batches of 3 never straddle the ring end
    cb_wait_front(CB_MB, 1);
    cb_wait_front(CB_W01, 1);
    cb_wait_front(CB_MST, MAXSTACK);
    cb_wait_front(CB_LST, MAXSTACK);
    cb_wait_front(CB_OST, 8 * MAXSTACK);
    cb_wait_front(CB_G, 8);
    // W_s = W01 * exp(m_s - m) (bcast rows), 3 stacks per DST acquire (m in DST 3; inits once per acquire)
    for (uint32_t s0 = 0; s0 < nst; s0 += 3) {
        const uint32_t m = nst - s0 < 3 ? nst - s0 : 3;
        cb_reserve_back(CB_EW, m);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_MST);
        copy_init(CB_MST);
        for (uint32_t j = 0; j < m; ++j) {
            copy_tile(CB_MST, s0 + j, j);
        }
        load(CB_MB, 0, 3);
        sub_binary_tile_init();
        for (uint32_t j = 0; j < m; ++j) {
            sub_binary_tile(j, 3, j, VectorMode::R);
        }
        exp_tile_init();
        for (uint32_t j = 0; j < m; ++j) {
            exp_tile(j, VectorMode::R);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_EW);
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile(j, CB_EW);
        }
        tile_regs_release();
        cb_push_back(CB_EW, m);
        cb_wait_front(CB_EW, m);
        cb_reserve_back(CB_WS, m);
        tile_regs_acquire();
        reconfig_data_format(CB_W01, CB_EW);
        mul_bcast_rows_init(CB_W01, CB_EW);
        for (uint32_t j = 0; j < m; ++j) {
            mul_tiles_bcast_rows(CB_W01, CB_EW, 0, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_WS);
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile(j, CB_WS);
        }
        tile_regs_release();
        cb_push_back(CB_WS, m);
        cb_pop_front(CB_EW, m);
    }
    cb_wait_front(CB_WS, nst);
    // 1 / l
    cb_reserve_back(CB_LINV, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_LST, CB_WS);
    matmul_init(CB_WS, CB_LST, 0);
    for (uint32_t s = 0; s < nst; ++s) {
        matmul_tiles(CB_WS, CB_LST, s, s, 0);
    }
    recip_tile_init();
    recip_tile(0, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_LINV);
    tile_regs_release();
    cb_push_back(CB_LINV, 1);
    tts(6);
    cb_wait_front(CB_LINV, 1);
    // W'_s = W_s / l (row h scaled by 1 / l_h): the output needs no per-tile normalization
    cb_reserve_back(CB_WS, nst);
    for (uint32_t s = 0; s < nst; s += 2) {
        const uint32_t m = nst - s < 2 ? nst - s : 2;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_WS);
        copy_init(CB_WS);
        for (uint32_t j = 0; j < m; ++j) {
            copy_tile(CB_WS, s + j, j);
        }
        load(CB_LINV, 0, 2);
        sfpu_mul_bcast_col_init();
        for (uint32_t j = 0; j < m; ++j) {
            sfpu_mul_bcast_col(j, 2, VectorMode::R);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_WS);
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile(j, CB_WS);
        }
        tile_regs_release();
    }
    cb_push_back(CB_WS, nst);
    cb_wait_front(CB_WS, 2 * nst);
    // out tile d = sum_s W'_s O_s * sigmoid(gate) tile d, two tiles per DST acquire
    cb_reserve_back(CB_OUT, 8);
    for (uint32_t d = 0; d < 8; d += 2) {
        tile_regs_acquire();
        reconfig_data_format(CB_OST, CB_WS);
        matmul_init(CB_WS, CB_OST, 0);
        for (uint32_t j = 0; j < 2; ++j) {
            for (uint32_t s = 0; s < nst; ++s) {
                matmul_tiles(CB_WS, CB_OST, nst + s, 8 * s + d + j, j);
            }
        }
        reconfig_data_format_srca(CB_G);
        copy_init(CB_G);
        copy_tile(CB_G, d, 2);
        copy_tile(CB_G, d + 1, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0, VectorMode::R);
        mul_binary_tile(1, 3, 1, VectorMode::R);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        pack_tile(0, CB_OUT);
        pack_tile(1, CB_OUT);
        tile_regs_release();
    }
    cb_push_back(CB_OUT, 8);
    tts(7);
    cb_pop_front(CB_LINV, 1);
    cb_pop_front(CB_WS, 2 * nst);
    cb_pop_front(CB_MB, 1);
    cb_pop_front(CB_W01, 1);
    cb_pop_front(CB_MST, MAXSTACK);
    cb_pop_front(CB_LST, MAXSTACK);
    cb_pop_front(CB_OST, 8 * MAXSTACK);
    cb_pop_front(CB_G, 8);
}

QSA_OP void qsa_trisc_loop() {
    uint32_t kc_rd = 0;  // CB_KC ring position (tiles), as the BRISC's kc_wr
    for (;;) {
        cb_wait_front(CB_CMD, 1);
        const uint32_t op = read_tile_value(CB_CMD, 0, 0);
        const uint32_t a0 = read_tile_value(CB_CMD, 0, 1);
        const uint32_t a1 = read_tile_value(CB_CMD, 0, 2);
        cb_pop_front(CB_CMD, 1);
        if (op == OP_END) {
            break;
        } else if (op == OP_PIX) {
            op_pix(a0 != 0, a1 != 0);
        } else if (op == OP_PREST) {
            op_prest(a0);
        } else if (op == OP_SCORE) {
            op_score(a0, kc_rd);
        } else if (op == OP_ATT) {
            op_attend(a0, (a1 & 1) != 0, (a1 & 2) == 0);
        } else if (op == OP_COMB) {
            op_combine(a0);
        }
    }
}

// DIET2 >= 2: CBs at offsets inside their region (once per kernel, before any CB use; the builder entry calls it too)
ALWI void qsa_tc_shift() {
#if QSA_KV_BFP8
    UNPACK(({  // KVRM: a ring of 16 KVR bfp8_b tiles at the region base (qsa_dm.hpp qsa_cb_shift)
        get_local_cb_interface(CB_KVRM).fifo_page_size = KV_TB >> cb_addr_shift;
    }));
    PACK(({ get_local_cb_interface(CB_KVRM).fifo_page_size = KV_TB >> cb_addr_shift; }));
    tc_shift(CB_KVRM, 0, 16 * QSA_KVR * KV_TB);
#endif
    if constexpr (QSA_CBOFF_XQK != 0) {
        tc_shift(CB_XQK, QSA_CBOFF_XQK, QSA_CBSZ_XQK);
    }
    if constexpr (QSA_CBOFF_XV != 0) {
        tc_shift(CB_XV, QSA_CBOFF_XV, QSA_CBSZ_XV);
    }
    if constexpr (QSA_CBOFF_ROPE != 0) {
        tc_shift(CB_ROPE, QSA_CBOFF_ROPE, QSA_CBSZ_ROPE);
    }
}

ALWI void qsa_trisc() {
    qsa_tc_shift();
    compute_kernel_hw_startup(CB_QA, CB_KV, CB_S);
    qsa_trisc_loop();
}

}  // namespace qsa
#if defined(QSA_OS) && (QSA_OS & 1) && defined(TRISC_PACK)
#pragma GCC pop_options
#endif
