// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The verify rows' GDN recurrence in a row loop over one (value head, state column block) item. Conv + SiLU and both
// l2 norms run once over the 32-row tile, the gates of all rows in one pass (read per row as fp32 scalars), and the
// state carries row to row in L1. The rounding points, LLK calls and DST accumulation order are the 1-row step's
// before its scalar-folded norms, so the form is bitwise its earlier self.
// With share_qk the item convolves only its own q/k tile (if any) and the writer assembles the key head's eight q/k
// tiles in cb_qkv from the twelve cores that share it; the gated norm finishes only the item's columns.
// Compile-time args: 0 rows (real rows of the tile), 1 block_tiles (the builder's vbt: state column tiles per item,
// 4 = whole head, 1 = one of four blocks), 2 share_qk.  Runtime args: 0 items on this core, then per item (block,
// own q/k tile 0..7 or 8 = none, head, first tile row).

#include <cstdint>

#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "../../kernels/source_softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "../../kernels/source_reciprocal.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

using namespace ckernel;

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_scaler = 9, cb_convsum = 10, cb_qkv = 11, cb_sq = 12, cb_gall = 13, cb_unit = 14;
constexpr uint32_t cb_qrow = 15, cb_krow = 16, cb_kcol = 17, cb_qkown = 18, cb_v = 19, cb_sdec = 20, cb_sdecc = 21;
constexpr uint32_t cb_vread = 22, cb_deltab = 23, cb_snew = 24, cb_outs = 25, cb_outg = 26, cb_rs = 27;
constexpr uint32_t cb_orows = 29, cb_snewc = 30, cb_obf = 31;
// The gated norm reuses recurrence buffers of the same format and depth. cb_obf (each row's o) is not aliased with
// cb_convsum as in gdn_step, because here the writer pops it.
constexpr uint32_t cb_nrmw = cb_sq, cb_nrm = cb_unit, cb_sig = cb_vread, cb_sqo = cb_deltab;

constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
constexpr uint32_t share_qk = get_compile_time_arg_val(2);
constexpr uint32_t no_qk_tile = 8;
constexpr uint32_t head_tiles = 4;                                // 128 / 32
constexpr uint32_t qk_tiles = 2 * head_tiles;                     // the q and k tiles of the item's key head
// conv tiles per item: the item's own q/k tile (share_qk, if any) or all eight, then its v tiles
constexpr uint32_t block_state_tiles = head_tiles * block_tiles;  // state tiles per item
constexpr uint32_t eps_bits = 0x358637BD;                         // 1e-6f: l2 norm eps and RMS_NORM_EPS
constexpr uint32_t qk_scale_bits = 0x3DB504F3;                    // 128^-0.5
constexpr uint32_t one_bits = 0x3F800000, twenty_bits = 0x41A00000;
static_assert(rows >= 1 && rows <= 32, "rows of one tile");

// Element (row, col) of a 32x32 tile in face order.
constexpr uint32_t row_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}
static_assert(block_tiles == 4 || block_tiles == 1, "a whole head or one of four column blocks");

// conv[t] = silu(bf16(sum_i slot_i[t] * tap_i[t])) for the item's `conv_tiles` tiles; taps broadcast row 0.  The reader
// pushes the inputs per tile (cb_s tile-major: tile t's slots at 3t + i; cb_t: its taps at 4t + i).
ALWI void conv_silu(uint32_t conv_tiles, uint32_t qk_conv, uint32_t qk_cb) {
    for (uint32_t t = 0; t < conv_tiles; ++t) {
        CircularBuffer(cb_p).wait_front(t + 1);
        CircularBuffer(cb_s).wait_front(3 * (t + 1));
        CircularBuffer(cb_t).wait_front(4 * (t + 1));
        tile_regs_acquire();
        reconfig_data_format(cb_s, cb_t);
        mul_bcast_rows_init(cb_s, cb_t);
        for (uint32_t tap = 0; tap < 3; ++tap) {
            mul_tiles_bcast_rows(cb_s, cb_t, 3 * t + tap, 4 * t + tap, 0);
        }
        reconfig_data_format(cb_p, cb_t);
        mul_bcast_rows_init(cb_p, cb_t);
        mul_tiles_bcast_rows(cb_p, cb_t, t, 4 * t + 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_convsum).reserve_back(1);
        pack_reconfig_data_format(cb_convsum);
        pack_tile(0, cb_convsum);
        CircularBuffer(cb_convsum).push_back(1);
        tile_regs_release();

        CircularBuffer(cb_convsum).wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_convsum);
        copy_init(cb_convsum);
        copy_tile(cb_convsum, 0, 0);
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        const uint32_t out_cb = t < qk_conv ? qk_cb : cb_v;
        CircularBuffer(out_cb).reserve_back(1);
        pack_reconfig_data_format(out_cb);
        pack_tile(0, out_cb);
        CircularBuffer(out_cb).push_back(1);
        tile_regs_release();
        CircularBuffer(cb_convsum).pop_front(1);
    }
}

// unit = x * rsqrt(sum(x*x) + eps) in the oracle's bf16 chain; the fp32 copy of unit -> out_cb.
ALWI void l2_norm(uint32_t base, uint32_t out_cb) {
    reconfig_data_format(cb_qkv, cb_qkv);
    mul_init(cb_qkv, cb_qkv);
    pack_reconfig_data_format(cb_sq);
    CircularBuffer(cb_sq).reserve_back(head_tiles);
    for (uint32_t t = 0; t < head_tiles; ++t) {
        tile_regs_acquire();
        mul_tiles(cb_qkv, cb_qkv, base + t, base + t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    CircularBuffer(cb_sq).push_back(head_tiles);

    CircularBuffer(cb_sq).wait_front(head_tiles);
    reconfig_data_format(cb_scaler, cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_convsum);
    pack_reconfig_data_format(cb_convsum);
    tile_regs_acquire();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, t, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_convsum).reserve_back(1);
    pack_tile(0, cb_convsum);
    CircularBuffer(cb_convsum).push_back(1);
    tile_regs_release();
    reduce_uninit();
    CircularBuffer(cb_sq).pop_front(head_tiles);

    // + eps -> bf16, then rsqrt -> bf16
    for (uint32_t step = 0; step < 2; ++step) {
        CircularBuffer(cb_convsum).wait_front(1);
        reconfig_data_format_srca(cb_convsum);
        copy_init(cb_convsum);
        if (step == 0) {
            binop_with_scalar_tile_init();
        } else {
            sqrt_tile_init();
            qwen38_recip_tile_init();
        }
        tile_regs_acquire();
        copy_tile(cb_convsum, 0, 0);
        if (step == 0) {
            add_unary_tile(0, eps_bits);
        } else {
            sqrt_tile(0);
            qwen38_recip_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_convsum).reserve_back(1);
        pack_tile(0, cb_convsum);
        CircularBuffer(cb_convsum).push_back(1);
        tile_regs_release();
        CircularBuffer(cb_convsum).pop_front(1);
    }

    CircularBuffer(cb_convsum).wait_front(1);
    reconfig_data_format(cb_qkv, cb_convsum);
    mul_bcast_cols_init(cb_qkv, cb_convsum);
    pack_reconfig_data_format(cb_unit);
    CircularBuffer(cb_unit).reserve_back(head_tiles);
    for (uint32_t t = 0; t < head_tiles; ++t) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_qkv, cb_convsum, base + t, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_unit);
        tile_regs_release();
    }
    CircularBuffer(cb_unit).push_back(head_tiles);
    CircularBuffer(cb_convsum).pop_front(1);

    CircularBuffer(cb_unit).wait_front(head_tiles);
    reconfig_data_format_srca(cb_unit);
    copy_init(cb_unit);
    pack_reconfig_data_format(out_cb);
    CircularBuffer(out_cb).reserve_back(head_tiles);
    for (uint32_t t = 0; t < head_tiles; ++t) {
        tile_regs_acquire();
        copy_tile(cb_unit, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
    }
    CircularBuffer(out_cb).push_back(head_tiles);
    CircularBuffer(cb_unit).pop_front(head_tiles);
}

// k_col = transpose(k) once per item (gdn_step transposes inside every step: the same data movement).
ALWI void k_columns() {
    CircularBuffer(cb_krow).wait_front(head_tiles);
    reconfig_data_format_srca(cb_krow);
    transpose_init(cb_krow);
    pack_reconfig_data_format(cb_kcol);
    CircularBuffer(cb_kcol).reserve_back(head_tiles);
    for (uint32_t i = 0; i < head_tiles; ++i) {
        tile_regs_acquire();
        transpose_tile(cb_krow, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_kcol);
        tile_regs_release();
    }
    CircularBuffer(cb_kcol).push_back(head_tiles);
}

// beta_all = bf16(sigmoid(b)) and decay_all = exp(neg_exp_A * softplus(a + dt_bias)) over every element of the a / b
// tiles (cb_ab: tile 0 = a, tile 1 = b; element (row, head)) in one SFPU pass each. The ops are lane-wise, so each
// element is bitwise gdn_step's value for that row; the row loop reads its (row, head) element as an fp32 scalar.
// dt_bias / neg_exp_A stay full tiles: an fp32 broadcast through the source registers would truncate them.
ALWI void gates_all() {
    CircularBuffer(cb_ab).wait_front(2);
    CircularBuffer(cb_dtna).wait_front(2);
    CircularBuffer(cb_gall).reserve_back(2);
    // beta: sigmoid(b) -> bf16 (cb_convsum, free after the conv) -> fp32 tile 0 of cb_gall
    tile_regs_acquire();
    reconfig_data_format_srca(cb_ab);
    copy_init(cb_ab);
    copy_tile(cb_ab, 1, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(0);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_convsum).reserve_back(1);
    pack_reconfig_data_format(cb_convsum);
    pack_tile(0, cb_convsum);
    CircularBuffer(cb_convsum).push_back(1);
    tile_regs_release();
    CircularBuffer(cb_convsum).wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_convsum);
    copy_init(cb_convsum);
    copy_tile(cb_convsum, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_gall);
    pack_tile(0, cb_gall);
    tile_regs_release();
    CircularBuffer(cb_convsum).pop_front(1);
    // decay: exp(neg_exp_A * softplus(a + dt_bias)) -> fp32 tile 1 of cb_gall
    tile_regs_acquire();
    reconfig_data_format_srca(cb_ab);
    copy_init(cb_ab);
    copy_tile(cb_ab, 0, 0);
    reconfig_data_format_srca(cb_dtna);
    copy_init(cb_dtna);
    copy_tile(cb_dtna, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    qwen38_softplus_tile(0, one_bits, one_bits, twenty_bits);
    copy_tile(cb_dtna, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_gall);
    CircularBuffer(cb_gall).push_back(2);
    tile_regs_release();
}

// One row: S' = S * decay; v_read = k S'; delta_b = ((v - v_read) * M_row) * beta; S_new = S' + k^T delta_b;
// o = (q S_new) * 128^-0.5.  The state comes from cb_state on the first row and from the previous row's cb_snewc
// afterwards; the consumed state is handed to the writer through the cb_outs alias (prefix state row).
ALWI void recurrence(uint32_t row, bool first, uint32_t beta_bits, uint32_t decay_bits) {
    const uint32_t src = first ? cb_state : cb_snewc;
    CircularBuffer(src).wait_front(block_state_tiles);

    reconfig_data_format_srca(src);
    copy_init(src);
    binop_with_scalar_tile_init();
    pack_reconfig_data_format(cb_sdec);
    CircularBuffer(cb_sdec).reserve_back(block_state_tiles);
    CircularBuffer(cb_sdecc).reserve_back(block_state_tiles);
    for (uint32_t t = 0; t < block_state_tiles; t += 2) {
        tile_regs_acquire();
        copy_tile(src, t, 0);
        mul_unary_tile(0, decay_bits);
        copy_tile(src, t + 1, 2);
        mul_unary_tile(2, decay_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sdec);
        pack_tile(2, cb_sdec);
        pack_tile(0, cb_sdecc);
        pack_tile(2, cb_sdecc);
        tile_regs_release();
    }
    CircularBuffer(cb_sdec).push_back(block_state_tiles);
    CircularBuffer(cb_sdecc).push_back(block_state_tiles);
    CircularBuffer(src).pop_front(block_state_tiles);
    if (!first) {
        // the state after `row` rows, to the writer (same bytes as cb_snewc's front)
        CircularBuffer(cb_outs).push_back(block_state_tiles);
    }
    CircularBuffer(cb_sdec).wait_front(block_state_tiles);
    CircularBuffer(cb_sdecc).wait_front(block_state_tiles);

    reconfig_data_format<SrcOrder::Reverse>(cb_krow, cb_sdec);
    matmul_init(cb_krow, cb_sdec);
    pack_reconfig_data_format(cb_vread);
    tile_regs_acquire();
    for (uint32_t j = 0; j < block_tiles; ++j) {
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(cb_krow, cb_sdec, i, i * block_tiles + j, j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_vread).reserve_back(block_tiles);
    for (uint32_t j = 0; j < block_tiles; ++j) {
        pack_tile(j, cb_vread);
    }
    CircularBuffer(cb_vread).push_back(block_tiles);
    tile_regs_release();

    CircularBuffer(cb_vread).wait_front(block_tiles);
    pack_reconfig_data_format(cb_deltab);
    CircularBuffer(cb_deltab).reserve_back(block_tiles);
    for (uint32_t j = 0; j < block_tiles; ++j) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_v);
        copy_init(cb_v);
        copy_tile(cb_v, j, 0);
        reconfig_data_format_srca(cb_vread);
        copy_init(cb_vread);
        copy_tile(cb_vread, j, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        reconfig_data_format_srca(cb_mask);
        copy_init(cb_mask);
        copy_tile(cb_mask, row, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, beta_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_deltab);
        tile_regs_release();
    }
    CircularBuffer(cb_deltab).push_back(block_tiles);
    CircularBuffer(cb_vread).pop_front(block_tiles);

    CircularBuffer(cb_deltab).wait_front(block_tiles);
    // the writer has drained the prefix state two rows back (depth 2 x block_state_tiles)
    CircularBuffer(cb_outs).reserve_back(block_state_tiles);
    CircularBuffer(cb_snew).reserve_back(block_state_tiles);
    CircularBuffer(cb_snewc).reserve_back(block_state_tiles);
    pack_reconfig_data_format(cb_snew);
    for (uint32_t i = 0; i < head_tiles; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_sdecc);
        copy_init(cb_sdecc);
        for (uint32_t j = 0; j < block_tiles; ++j) {
            copy_tile(cb_sdecc, i * block_tiles + j, j);
        }
        reconfig_data_format<SrcOrder::Reverse>(cb_kcol, cb_deltab);
        matmul_init(cb_kcol, cb_deltab);
        for (uint32_t j = 0; j < block_tiles; ++j) {
            matmul_tiles(cb_kcol, cb_deltab, i, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < block_tiles; ++j) {
            pack_tile(j, cb_snew);
        }
        for (uint32_t j = 0; j < block_tiles; ++j) {
            pack_tile(j, cb_snewc);
        }
        tile_regs_release();
    }
    CircularBuffer(cb_snew).push_back(block_state_tiles);
    CircularBuffer(cb_snewc).push_back(block_state_tiles);
    CircularBuffer(cb_sdec).pop_front(block_state_tiles);
    CircularBuffer(cb_sdecc).pop_front(block_state_tiles);
    CircularBuffer(cb_deltab).pop_front(block_tiles);

    CircularBuffer(cb_snew).wait_front(block_state_tiles);
    reconfig_data_format<SrcOrder::Reverse>(cb_qrow, cb_snew);
    matmul_init(cb_qrow, cb_snew);
    pack_reconfig_data_format(cb_obf);
    tile_regs_acquire();
    for (uint32_t j = 0; j < block_tiles; ++j) {
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(cb_qrow, cb_snew, i, i * block_tiles + j, j);
        }
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < block_tiles; ++j) {
        mul_unary_tile(j, qk_scale_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_obf).reserve_back(block_tiles);
    for (uint32_t j = 0; j < block_tiles; ++j) {
        pack_tile(j, cb_obf);
    }
    CircularBuffer(cb_obf).push_back(block_tiles);
    tile_regs_release();
    CircularBuffer(cb_snew).pop_front(block_state_tiles);
}

// gated = bf16(bf16(w * bf16(o * rsqrt(mean(o^2) + eps))) * sigmoid(z)): the mean over the head's four o tiles, the
// rest on the item's column tiles (block * block_tiles + c).
ALWI void gated_norm(uint32_t block) {
    const uint32_t col0 = block * block_tiles;
    CircularBuffer(cb_orows).wait_front(head_tiles);
    CircularBuffer(cb_w).wait_front(head_tiles);
    CircularBuffer(cb_z).wait_front(block_tiles);

    reconfig_data_format(cb_orows, cb_orows);
    mul_init(cb_orows, cb_orows);
    pack_reconfig_data_format(cb_sqo);
    CircularBuffer(cb_sqo).reserve_back(head_tiles);
    for (uint32_t j = 0; j < head_tiles; ++j) {
        tile_regs_acquire();
        mul_tiles(cb_orows, cb_orows, j, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sqo);
        tile_regs_release();
    }
    CircularBuffer(cb_sqo).push_back(head_tiles);

    CircularBuffer(cb_sqo).wait_front(head_tiles);
    reconfig_data_format(cb_scaler, cb_sqo);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sqo, cb_scaler, cb_rs);
    pack_reconfig_data_format(cb_rs);
    binop_with_scalar_tile_init();
    sqrt_tile_init();
    qwen38_recip_tile_init();
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sqo, cb_scaler, j, 1, 0);
    }
    add_unary_tile(0, eps_bits);
    sqrt_tile(0);
    qwen38_recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_rs).reserve_back(1);
    pack_tile(0, cb_rs);
    CircularBuffer(cb_rs).push_back(1);
    tile_regs_release();
    reduce_uninit();
    CircularBuffer(cb_sqo).pop_front(head_tiles);

    CircularBuffer(cb_rs).wait_front(1);
    reconfig_data_format(cb_orows, cb_rs);
    mul_bcast_cols_init(cb_orows, cb_rs);
    pack_reconfig_data_format(cb_nrm);
    CircularBuffer(cb_nrm).reserve_back(block_tiles);
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_orows, cb_rs, col0 + c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_nrm);
        tile_regs_release();
    }
    CircularBuffer(cb_nrm).push_back(block_tiles);
    CircularBuffer(cb_rs).pop_front(1);
    CircularBuffer(cb_orows).pop_front(head_tiles);

    CircularBuffer(cb_nrm).wait_front(block_tiles);
    reconfig_data_format(cb_nrm, cb_w);
    mul_bcast_rows_init(cb_nrm, cb_w);
    pack_reconfig_data_format(cb_nrmw);
    CircularBuffer(cb_nrmw).reserve_back(block_tiles);
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_nrm, cb_w, c, col0 + c, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_nrmw);
        tile_regs_release();
    }
    CircularBuffer(cb_nrmw).push_back(block_tiles);
    CircularBuffer(cb_nrm).pop_front(block_tiles);

    reconfig_data_format_srca(cb_z);
    copy_init(cb_z);
    sigmoid_tile_init<false>();
    pack_reconfig_data_format(cb_sig);
    CircularBuffer(cb_sig).reserve_back(block_tiles);
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        copy_tile(cb_z, c, 0);
        sigmoid_tile<VectorMode::RC, false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sig);
        tile_regs_release();
    }
    CircularBuffer(cb_sig).push_back(block_tiles);
    CircularBuffer(cb_z).pop_front(block_tiles);

    CircularBuffer(cb_nrmw).wait_front(block_tiles);
    CircularBuffer(cb_sig).wait_front(block_tiles);
    pack_reconfig_data_format(cb_outg);
    CircularBuffer(cb_outg).reserve_back(block_tiles);
    mul_binary_tile_init();
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_nrmw);
        copy_init(cb_nrmw);
        copy_tile(cb_nrmw, c, 0);
        reconfig_data_format_srca(cb_sig);
        copy_init(cb_sig);
        copy_tile(cb_sig, c, 1);
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_outg);
        tile_regs_release();
    }
    CircularBuffer(cb_outg).push_back(block_tiles);
    CircularBuffer(cb_nrmw).pop_front(block_tiles);
    CircularBuffer(cb_sig).pop_front(block_tiles);
}
}  // namespace

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_s, cb_t, cb_convsum);

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t block = get_arg_val<uint32_t>(1 + 4 * item);
        const uint32_t own_qk = get_arg_val<uint32_t>(2 + 4 * item);
        const uint32_t head = get_arg_val<uint32_t>(3 + 4 * item);
        const uint32_t row0 = get_arg_val<uint32_t>(4 + 4 * item);  // the item's first tile row (lanes form: lane * R)
        const uint32_t qk_conv = share_qk ? (own_qk == no_qk_tile ? 0 : 1) : qk_tiles;
        const uint32_t conv_tiles = qk_conv + block_tiles;
        {
            CircularBuffer(cb_p).wait_front(1);  // the first tile's group; the conv waits for the rest tile by tile
            CircularBuffer(cb_s).wait_front(3);
            CircularBuffer(cb_t).wait_front(4);
        }
        {
            conv_silu(conv_tiles, qk_conv, share_qk ? cb_qkown : cb_qkv);
        }
        CircularBuffer(cb_p).pop_front(conv_tiles);
        CircularBuffer(cb_s).pop_front(3 * conv_tiles);
        CircularBuffer(cb_t).pop_front(4 * conv_tiles);

        if (item == 0) {
            CircularBuffer(cb_scaler).wait_front(2);  // writer-built: tile 0 = 1.0 (sums), tile 1 = 1/128 (means)
        }
        {
            gates_all();  // needs only a / b: runs while the q/k tiles are exchanged
        }
        CircularBuffer(cb_ab).pop_front(2);
        CircularBuffer(cb_dtna).pop_front(2);
        CircularBuffer(cb_qkv).wait_front(qk_tiles);  // assembled by the writer (share_qk) or convolved here
        {
            l2_norm(0, cb_qrow);
            l2_norm(head_tiles, cb_krow);
        }
        CircularBuffer(cb_qkv).pop_front(qk_tiles);
        CircularBuffer(cb_v).wait_front(block_tiles);
        CircularBuffer(cb_qrow).wait_front(head_tiles);
        {
            k_columns();
        }
        CircularBuffer(cb_kcol).wait_front(head_tiles);
        CircularBuffer(cb_mask).wait_front(rows);
        CircularBuffer(cb_gall).wait_front(2);

        for (uint32_t row = 0; row < rows; ++row) {
            // the row's gates: element (row, head) of cb_gall's beta / decay tiles, as fp32 scalars
            const uint32_t element = row_element(row0 + row, head);
            const uint32_t beta_bits = read_tile_value(cb_gall, 0, element);
            const uint32_t decay_bits = read_tile_value(cb_gall, 1, element);
            {
                recurrence(row, row == 0, beta_bits, decay_bits);
            }
        }
        CircularBuffer(cb_gall).pop_front(2);
        // the state after every row: to the writer (prefix state rows-1)
        CircularBuffer(cb_snewc).wait_front(block_state_tiles);
        CircularBuffer(cb_snewc).pop_front(block_state_tiles);
        CircularBuffer(cb_outs).push_back(block_state_tiles);
        {
            gated_norm(block);
        }
        CircularBuffer(cb_v).pop_front(block_tiles);
        CircularBuffer(cb_qrow).pop_front(head_tiles);
        CircularBuffer(cb_krow).pop_front(head_tiles);
        CircularBuffer(cb_kcol).pop_front(head_tiles);
        CircularBuffer(cb_mask).pop_front(rows);
    }
}
