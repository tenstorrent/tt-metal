// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of gqa_attention. For the query rows of the core, per key chunk:
//   weights [rows][Kc] = exp(q k^T - SHIFT)    matmul in DEST, exponential on the pack thread, packed once
//   acc     [rows][D] += weights v             accumulated in L1 over the chunks
//   sums    [rows]    += weights ones          a tile times a tile of ones has the row sum in every column
// then out = acc / sums. Padded keys have zero rows in v and in ones, so they need no mask on the scores.
// Compile-time args: St, Kc, max rows. Runtime args: rows

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "exp_bits.h"

constexpr uint32_t St = get_compile_time_arg_val(0);
constexpr uint32_t Kc = get_compile_time_arg_val(1);
constexpr uint32_t Rm = get_compile_time_arg_val(2);
constexpr uint32_t D = 8;    // tiles of a head
constexpr uint32_t Dst = 8;  // DEST tiles
constexpr uint32_t q_cb = tt::CBIndex::c_0;
constexpr uint32_t k_cb = tt::CBIndex::c_1;       // [D][Kc]
constexpr uint32_t v_cb = tt::CBIndex::c_2;       // [Kc][D v, ones]
constexpr uint32_t w_cb = tt::CBIndex::c_3;       // weights as Float16_b: read side and flow control
constexpr uint32_t w_bits_cb = tt::CBIndex::c_4;  // the same memory as UInt16: pack side
constexpr uint32_t acc_cb = tt::CBIndex::c_5;
constexpr uint32_t sum_cb = tt::CBIndex::c_6;
constexpr uint32_t out_cb = tt::CBIndex::c_16;
constexpr MathFidelity ScoreFid = MathFidelity::SCORE_FID;
constexpr MathFidelity ValueFid = MathFidelity::VALUE_FID;

// Sets the packer up for runs of `width` tiles; formats and strides are already in place.
ALWI void pack_width(uint32_t cb, uint32_t width) {
    PACK((llk_pack_init<PackMode::Default, false, true, true>(cb, width)));
}

ALWI void pack_run(uint32_t dst, uint32_t cb, uint32_t index) {
    PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(dst, cb, index)));
}

// Weights of all rows for the keys [first, last) in blocks of `width`.
ALWI void scores(uint32_t rows, uint32_t first, uint32_t last, uint32_t width) {
    pack_width(w_bits_cb, width);
    mm_no_mop_init_short_fidelity<ScoreFid>(q_cb, k_cb, true, width, 1, D);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = first; c < last; c += width) {
            tile_regs_acquire();
            for (uint32_t d = 0; d < D; ++d) {
                matmul_block_no_mop_fidelity<ScoreFid>(q_cb, k_cb, D * r + d, Kc * d + c, 0, true, width, 1, D);
            }
            tile_regs_commit();
            tile_regs_wait();
            PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, exp_bits_tiles, (0), 0, VectorMode::None, width)));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            pack_run(0, w_bits_cb, r * Kc + c);
            tile_regs_release();
        }
    }
}

ALWI void values(uint32_t rows, uint32_t kc) {
    pack_width(acc_cb, D);
    mm_no_mop_init_short_fidelity<ValueFid>(w_cb, v_cb, false, D, 1, Kc);
    for (uint32_t r = 0; r < rows; ++r) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < kc; ++k) {
            matmul_block_no_mop_fidelity<ValueFid>(w_cb, v_cb, r * Kc + k, (D + 1) * k, 0, false, D, 1, Kc);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_run(0, acc_cb, r * D);
        tile_regs_release();
    }
}

ALWI void row_sums(uint32_t rows, uint32_t kc) {
    for (uint32_t r = 0; r < rows; r += Dst) {
        const uint32_t n = rows - r < Dst ? rows - r : Dst;
        pack_width(sum_cb, n);
        mm_no_mop_init_short_fidelity<ValueFid>(w_cb, v_cb, false, 1, n, Kc);
        tile_regs_acquire();
        for (uint32_t k = 0; k < kc; ++k) {
            matmul_block_no_mop_fidelity<ValueFid>(w_cb, v_cb, r * Kc + k, (D + 1) * k + D, 0, false, 1, n, Kc);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_run(0, sum_cb, r);
        tile_regs_release();
    }
}

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0);
    CircularBuffer cb_q(q_cb), cb_k(k_cb), cb_v(v_cb), cb_w(w_cb), cb_acc(acc_cb), cb_sum(sum_cb), cb_out(out_cb);

    compute_kernel_hw_startup<SrcOrder::Reverse>(q_cb, k_cb, w_bits_cb);

    PACK((ckernel::sfpu::exp_bits_init()));
    cb_q.wait_front(D * Rm);
    cb_acc.reserve_back(D * Rm);
    cb_sum.reserve_back(Rm);
    for (uint32_t c = 0; c < St; c += Kc) {
        const uint32_t kc = St - c < Kc ? St - c : Kc;
        const uint32_t full = kc / Dst * Dst;
        cb_k.wait_front(D * Kc);
        cb_w.reserve_back(Rm * Kc);
        reconfig_data_format(k_cb, q_cb);
        pack_reconfig_data_format(w_bits_cb);
        if (full) {
            scores(rows, 0, full, Dst);
        }
        if (kc != full) {
            scores(rows, full, kc, kc - full);
        }
        cb_w.push_back(Rm * Kc);
        cb_k.pop_front(D * Kc);

        cb_v.wait_front((D + 1) * Kc);
        cb_w.wait_front(Rm * Kc);
        reconfig_data_format(v_cb, w_cb);
        pack_reconfig_data_format(acc_cb);
        pack_reconfig_l1_acc(c != 0);
        values(rows, kc);
        row_sums(rows, kc);
        pack_reconfig_l1_acc(0);
        cb_v.pop_front((D + 1) * Kc);
        cb_w.pop_front(Rm * Kc);
    }
    cb_q.pop_front(D * Rm);
    cb_acc.push_back(D * Rm);
    cb_sum.push_back(Rm);
    cb_acc.wait_front(D * Rm);
    cb_sum.wait_front(Rm);
    reconfig_data_format_srca(acc_cb);
    pack_reconfig_data_format(out_cb);
    pack_width(out_cb, 1);
    copy_init(acc_cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal, DST_ACCUM_MODE>()));
    for (uint32_t r = 0; r < rows; ++r) {
        cb_out.reserve_back(D);
        for (uint32_t d = 0; d < D; d += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(acc_cb, D * r + d + i, i);
            }
            copy_tile(sum_cb, r, 4);
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, divide_four, (0), 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i, out_cb);
            }
            tile_regs_release();
        }
        cb_out.push_back(D);
    }
    cb_acc.pop_front(D * Rm);
    cb_sum.pop_front(Rm);
}
