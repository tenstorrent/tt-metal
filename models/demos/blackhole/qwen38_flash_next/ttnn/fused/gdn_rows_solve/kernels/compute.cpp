// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve compute, one (value head, column block) item (32-bit dest, HiFi4):
//   conv: silu(sum_i slot_i x tap_i) for the item's own q / k tile and its v tile;
//   gates: beta = sigmoid(b), d = exp(-exp(A) softplus(a + dt)), D_r = d_0 .. d_r;
//   fold: S = D_a S_prev + k_prev^T (c_a delta_prev), the state after the previous pass's accepted rows;
//   Gram: X X^T for X = [k; q] over the head's 128 columns (norms on the diagonal, k.k and q.k off it);
//   solve: X S, then the rows one after another on 4 x 4 scalars (solve_sfpu.h): o rows and delta rows;
//   gated: o x w x (mean o^2 + eps)^-1/2 x sigmoid(z), the mean over the head's four cores.
// Runtime args: 0 head, 1 conv tiles (2: the first is the item's q / k tile).
// Define SOLVE_FOLD: the fold only.  Define SOLVE_OUT: out_column.h's product at the end; runtime arg 2: has a column.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "../../kernels/source_softplus.h"
#include "solve.h"
#include "solve_sfpu.h"
#if defined(SOLVE_OUT)
#include "out_column.h"
#endif

using namespace gdn_solve;

constexpr uint32_t EPS_BITS = 0x358637BD;  // 1e-6
constexpr uint32_t QK_SCALE = 0x3DB504F3;  // 128^-1/2
constexpr uint32_t MEAN = 0x3C000000;      // 1 / 128
constexpr uint32_t ONE = 0x3F800000, TWENTY = 0x41A00000;
constexpr int ITERS = 2 * ((ROWS + 3) / 4);  // SFPU steps per face: the short tile's rows

// Not inlined: this program's kernels are sent under the program before it only if both fit the kernel config ring.
__attribute__((noinline)) void pack_out(uint32_t cb, uint32_t n, uint32_t dst = 0) {
    pack_reconfig_data_format<true>(cb);  // short and full tiles alternate
    cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(dst + i, cb);
    }
    cb_push_back(cb, n);
}

ALWI void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// conv tile t (taps 4 t ..) on the slots 4 s .. -> `out`
ALWI void conv(uint32_t t, uint32_t s, uint32_t out) {
    cb_wait_front(CB_SLOT, TAPS * (s + 1));
    cb_wait_front(CB_TAP, TAPS * (t + 1));
    reconfig_full_operand(CB_SLOT, CB_TAP);
    mul_bcast_rows_init(CB_SLOT, CB_TAP);
    tile_regs_acquire();
    for (uint32_t i = 0; i < TAPS; ++i) {
        mul_tiles_bcast_rows(CB_SLOT, CB_TAP, s * TAPS + i, t * TAPS + i, 0);
    }
    silu_tile_init();
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, ITERS), 0, VectorMode::R)));
    tile_regs_commit();
    tile_regs_wait();
    pack_out(out, 1);
    tile_regs_release();
}

// the last pass's k rows as columns: what the fold can do before the state is in
ALWI void turn() {
    cb_wait_front(CB_KROW, HEAD_TILES);
    reconfig_full_operand_srca(CB_KROW);
    transpose_init(CB_KROW);
    tile_regs_acquire();
    for (uint32_t i = 0; i < HEAD_TILES; ++i) {
        transpose_tile(CB_KROW, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_KCOL, HEAD_TILES);
    tile_regs_release();
    cb_pop_front(CB_KROW, HEAD_TILES);
}

ALWI void fold() {
    cb_wait_front(CB_DELTA_IN, 1);
    cb_wait_front(CB_COEF, 1);
    reconfig_full_operand(CB_DELTA_IN, CB_COEF);
    mul_bcast_cols_init(CB_DELTA_IN, CB_COEF);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_DELTA_IN, CB_COEF, 0, 0, 0);
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, solve_clear_rest, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_DELTA, 1);
    tile_regs_release();

    const uint32_t total = read_tile_value(CB_COEF, 0, 1);
    cb_wait_front(CB_DELTA, 1);
    cb_wait_front(CB_KCOL, HEAD_TILES);
    cb_wait_front(CB_STATE_IN, HEAD_TILES);
    tile_regs_acquire();
    reconfig_full_operand_srca(CB_STATE_IN);
    copy_init(CB_STATE_IN);
    for (uint32_t kt = 0; kt < HEAD_TILES; ++kt) {
        copy_tile(CB_STATE_IN, kt, kt);
    }
    binop_with_scalar_tile_init();
    for (uint32_t kt = 0; kt < HEAD_TILES; ++kt) {
        mul_unary_tile(kt, total);
    }
    reconfig_full_operand<SrcOrder::Reverse>(CB_KCOL, CB_DELTA);
    matmul_init(CB_KCOL, CB_DELTA);
    for (uint32_t kt = 0; kt < HEAD_TILES; ++kt) {
        matmul_tiles(CB_KCOL, CB_DELTA, kt, 0, kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_STATE, HEAD_TILES);
    tile_regs_release();
    cb_reserve_back(CB_STATE_TOKEN, 1);
    cb_push_back(CB_STATE_TOKEN, 1);  // the writer copies the state out of CB_STATE, which this kernel holds to its end
    cb_pop_front(CB_DELTA_IN, 1);
    cb_pop_front(CB_COEF, 1);
    cb_pop_front(CB_DELTA, 1);
    cb_pop_front(CB_KCOL, HEAD_TILES);
    cb_pop_front(CB_STATE_IN, HEAD_TILES);
}

ALWI void gates() {
    cb_wait_front(CB_AB, 2);
    cb_wait_front(CB_CONST, 1);
    const uint32_t dt = read_tile_value(CB_CONST, 0, 0), rate = read_tile_value(CB_CONST, 0, 1);
    tile_regs_acquire();
    copy_from(CB_AB, 1, 0);
    copy_tile(CB_AB, 0, 1);
    sigmoid_tile_init();
    sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, ITERS>(0);
    binop_with_scalar_tile_init();
    add_unary_tile(1, dt, VectorMode::R);
    softplus_tile_init();
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        qwen38_calculate_softplus,
        (APPROX, DST_ACCUM_MODE, ITERS),
        1,
        VectorMode::R,
        ONE,
        ONE,
        TWENTY)));
    binop_with_scalar_tile_init();
    mul_unary_tile(1, rate, VectorMode::R);
    exp_tile_init<false>();
    exp_tile<false, false, InputClamping::ClampToNegative, ITERS>(1, VectorMode::R);
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, solve_totals, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_GATE, 3);
    pack_out(CB_GATE_COPY, 1, 1);
    tile_regs_release();
    cb_pop_front(CB_AB, 2);
}

ALWI void gram(uint32_t user) {
    const uint32_t x = user * HEAD_TILES;
    cb_wait_front(CB_X, x + HEAD_TILES);
    reconfig_full_operand(CB_X, CB_X);
    matmul_init(CB_X, CB_X, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < HEAD_TILES; ++i) {
        matmul_tiles(CB_X, CB_X, x + i, x + i, 0);
    }
    rsqrt_tile_init();
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, DST_ACCUM_MODE, solve_gram_eps, 0, VectorMode::None, EPS_BITS)));
    rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 4>(1, VectorMode::None);
    MATH((
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, solve_scale_q, 1, VectorMode::None, QK_SCALE)));
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_GRAM, 2);
    tile_regs_release();
}

#if !defined(SOLVE_FOLD)
// the recurrence on the rows
ALWI void rows(uint32_t head, uint32_t user) {
    cb_wait_front(CB_STATE, HEAD_TILES);
    cb_wait_front(CB_V, 1);
    cb_wait_front(CB_GATE, 3);
    cb_wait_front(CB_GRAM, 2);
    const uint32_t gate_words = get_tile_address(CB_GATE, 0), gram_words = get_tile_address(CB_GRAM, 0);
    tile_regs_acquire();
    copy_from(CB_V, 0, 1);
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_STATE);
    matmul_init(CB_X, CB_STATE);
    for (uint32_t i = 0; i < HEAD_TILES; ++i) {
        matmul_tiles(CB_X, CB_STATE, user * HEAD_TILES + i, i, 0);
    }
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, DST_ACCUM_MODE, solve_rows, 0, VectorMode::None, gate_words, gram_words, head)));
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_O, 1);
    pack_out(CB_OSQ, 1, 1);
    pack_out(CB_DELTA_OUT, 1, 2);
    tile_regs_release();
    cb_pop_front(CB_V, 1);
    cb_pop_front(CB_GATE, 3);
    cb_pop_front(CB_GRAM, 2);
    cb_pop_front(CB_STATE, HEAD_TILES);
}

// the row sums of o^2
ALWI void row_sums() {
    cb_wait_front(CB_OSQ, 1);
    cb_wait_front(CB_ONES, 1);
    reconfig_full_operand<SrcOrder::Reverse>(CB_OSQ, CB_ONES);
    matmul_init(CB_OSQ, CB_ONES);
    tile_regs_acquire();
    matmul_tiles(CB_OSQ, CB_ONES, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_SUM, 1);
    tile_regs_release();
    cb_pop_front(CB_OSQ, 1);
}

// o x w
ALWI void weigh() {
    cb_wait_front(CB_O, 1);
    cb_wait_front(CB_W, 1);
    reconfig_full_operand(CB_O, CB_W);
    mul_bcast_rows_init(CB_O, CB_W);
    tile_regs_acquire();
    mul_tiles_bcast_rows(CB_O, CB_W, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_U, 1);
    tile_regs_release();
    cb_pop_front(CB_O, 1);
}

// the gated rows
ALWI void gate() {
    cb_wait_front(CB_SUMS, HEAD_TILES);
    reconfig_full_operand(CB_SUMS, CB_SUMS);
    add_init(CB_SUMS, CB_SUMS, true);
    tile_regs_acquire();
    add_tiles(CB_SUMS, CB_SUMS, 0, 1, 0);
    add_tiles(CB_SUMS, CB_SUMS, 2, 3, 0);
    rsqrt_tile_init();
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, DST_ACCUM_MODE, solve_mean_eps, 0, VectorMode::None, MEAN, EPS_BITS)));
    rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 1>(0, VectorMode::None);
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_RS, 1);
    tile_regs_release();
    cb_pop_front(CB_SUMS, HEAD_TILES);

    cb_wait_front(CB_U, 1);
    cb_wait_front(CB_RS, 1);
    cb_wait_front(CB_Z, 1);
    reconfig_full_operand(CB_U, CB_RS);
    mul_bcast_cols_init(CB_U, CB_RS);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_U, CB_RS, 0, 0, 0);
    copy_from(CB_Z, 0, 1);
    sigmoid_tile_init();
    sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, ITERS>(1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_out(CB_GATED, 1);
    tile_regs_release();
    cb_pop_front(CB_U, 1);
    cb_pop_front(CB_RS, 1);
    cb_pop_front(CB_Z, 1);
}
#endif

void kernel_main() {
#if defined(SOLVE_FOLD)
    compute_kernel_hw_startup(CB_DELTA_IN, CB_COEF, CB_DELTA);
    turn();
    fold();
#else
    const uint32_t head = get_arg_val<uint32_t>(0), tiles = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(CB_SLOT, CB_TAP, CB_V);
    // the users' q / k tiles first: the other cores of the key head wait for them
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t u = 0; u < USERS; ++u) {
            conv(t, u * tiles + t, t + 1 == tiles ? CB_V : CB_QK);
        }
    }
    cb_pop_front(CB_SLOT, TAPS * tiles * USERS);
    cb_pop_front(CB_TAP, TAPS * tiles);
    for (uint32_t u = 0; u < USERS; ++u) {
        gates();
    }
    cb_pop_front(CB_CONST, 1);
    for (uint32_t u = 0; u < USERS; ++u) {
        turn();
        fold();
    }
    for (uint32_t u = 0; u < USERS; ++u) {
        gram(u);
    }
    for (uint32_t u = 0; u < USERS; ++u) {
        rows(head, u);
    }
    for (uint32_t u = 0; u < USERS; ++u) {
        row_sums();
    }
    cb_pop_front(CB_ONES, 1);
    for (uint32_t u = 0; u < USERS; ++u) {
        weigh();
    }
    cb_pop_front(CB_W, 1);
    for (uint32_t u = 0; u < USERS; ++u) {
        gate();
    }
    cb_pop_front(CB_X, HEAD_TILES * USERS);
#if defined(SOLVE_OUT)
    if (get_arg_val<uint32_t>(2) != 0) {
        out_column::multiply();
    }
#endif
#endif
}
