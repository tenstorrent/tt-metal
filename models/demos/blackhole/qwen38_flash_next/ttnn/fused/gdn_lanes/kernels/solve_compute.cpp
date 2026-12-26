// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes solve, compute (HiFi4, fp32 dest): the equations of solve.h, whole tiles at a time (every tile row that is
// not one of the lane's is zero in the coefficient tiles).  The gates, the l2 norms and the gated norm are
// gdn_rows_scan's. Compile-time args: 0 rows, 1 rows of all lanes.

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
#include "solve.h"

using namespace ckernel;

namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t eps_bits = 0x358637BD;       // 1e-6f: l2 norm eps and RMS_NORM_EPS
constexpr uint32_t qk_scale_bits = 0x3DB504F3;  // 128^-0.5
constexpr uint32_t one_bits = 0x3F800000, twenty_bits = 0x41A00000;
// the faces the lanes' rows reach: the SFPU leaves the others out
constexpr VectorMode faces = get_compile_time_arg_val(1) <= 16 ? VectorMode::R : VectorMode::RC;

ALWI void sqrt_rows(uint32_t dst) {
    MATH(
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt, (APPROX, 8, DST_ACCUM_MODE, false), dst, faces));
}
ALWI void mul_rows(uint32_t a, uint32_t b, uint32_t out) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE),
        a,
        b,
        out,
        faces)));
}

// beta_all = bf16(sigmoid(b)) and decay_all = exp(neg_exp_A * softplus(a + dt_bias)) over every element of the a / b
// tiles (CB_AB: tile 0 = a, tile 1 = b; element (row, head)) in one SFPU pass each. The ops are lane-wise, so each
// element is bitwise gdn_step's value for that row; the row loop reads its (row, head) element as an fp32 scalar.
// dt_bias / neg_exp_A stay full tiles: an fp32 broadcast through the source registers would truncate them.
ALWI void gates_all() {
    CircularBuffer(CB_AB).wait_front(2);
    CircularBuffer(CB_DTNA).wait_front(2);
    CircularBuffer(CB_GALL).reserve_back(2);
    // beta: sigmoid(b) -> bf16 (CB_CONVSUM, free after the conv) -> fp32 tile 0 of CB_GALL
    tile_regs_acquire();
    reconfig_data_format_srca(CB_AB);
    copy_init(CB_AB);
    copy_tile(CB_AB, 1, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<faces, false>(0);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(CB_CONVSUM).reserve_back(1);
    pack_reconfig_data_format(CB_CONVSUM);
    pack_tile(0, CB_CONVSUM);
    CircularBuffer(CB_CONVSUM).push_back(1);
    tile_regs_release();
    CircularBuffer(CB_CONVSUM).wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_CONVSUM);
    copy_init(CB_CONVSUM);
    copy_tile(CB_CONVSUM, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_GALL);
    pack_tile(0, CB_GALL);
    tile_regs_release();
    CircularBuffer(CB_CONVSUM).pop_front(1);
    // decay: exp(neg_exp_A * softplus(a + dt_bias)) -> fp32 tile 1 of CB_GALL
    tile_regs_acquire();
    reconfig_data_format_srca(CB_AB);
    copy_init(CB_AB);
    copy_tile(CB_AB, 0, 0);
    reconfig_data_format_srca(CB_DTNA);
    copy_init(CB_DTNA);
    copy_tile(CB_DTNA, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    qwen38_softplus_tile(0, one_bits, one_bits, twenty_bits);
    copy_tile(CB_DTNA, 1, 1);
    mul_binary_tile_init();
    mul_rows(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false>(0, faces);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_GALL);
    CircularBuffer(CB_GALL).push_back(2);
    tile_regs_release();
}

// The four dest tiles into the space reserved in `cb`.
ALWI void pack_row(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < HT; ++t) {
        pack_tile(t, cb);
    }
    tile_regs_release();
    CircularBuffer(cb).push_back(HT);
}

// unit = x * rsqrt(sum(x*x) + eps) in the bf16 chain -> out_cb (bf16).
ALWI void l2_norm(uint32_t base, uint32_t out_cb) {
    reconfig_data_format(CB_QKV, CB_QKV);
    mul_init(CB_QKV, CB_QKV);
    pack_reconfig_data_format(CB_SQ);
    CircularBuffer(CB_SQ).reserve_back(HT);
    tile_regs_acquire();
    for (uint32_t t = 0; t < HT; ++t) {
        mul_tiles(CB_QKV, CB_QKV, base + t, base + t, t);
    }
    pack_row(CB_SQ);

    CircularBuffer(CB_SQ).wait_front(HT);
    reconfig_data_format(CB_SCALER, CB_SQ);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, CB_CONVSUM);
    pack_reconfig_data_format(CB_CONVSUM);
    tile_regs_acquire();
    for (uint32_t t = 0; t < HT; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, t, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(CB_CONVSUM).reserve_back(1);
    pack_tile(0, CB_CONVSUM);
    CircularBuffer(CB_CONVSUM).push_back(1);
    tile_regs_release();
    reduce_uninit();
    CircularBuffer(CB_SQ).pop_front(HT);

    // + eps -> bf16, then rsqrt -> bf16
    for (uint32_t step = 0; step < 2; ++step) {
        CircularBuffer(CB_CONVSUM).wait_front(1);
        reconfig_data_format_srca(CB_CONVSUM);
        copy_init(CB_CONVSUM);
        if (step == 0) {
            binop_with_scalar_tile_init();
        } else {
            sqrt_tile_init();
            qwen38_recip_tile_init();
        }
        tile_regs_acquire();
        copy_tile(CB_CONVSUM, 0, 0);
        if (step == 0) {
            add_unary_tile(0, eps_bits);
        } else {
            sqrt_rows(0);
            qwen38_recip_tile(0, faces);
        }
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(CB_CONVSUM).reserve_back(1);
        pack_tile(0, CB_CONVSUM);
        CircularBuffer(CB_CONVSUM).push_back(1);
        tile_regs_release();
        CircularBuffer(CB_CONVSUM).pop_front(1);
    }

    CircularBuffer(CB_CONVSUM).wait_front(1);
    reconfig_data_format(CB_QKV, CB_CONVSUM);
    mul_bcast_cols_init(CB_QKV, CB_CONVSUM);
    pack_reconfig_data_format(out_cb);
    CircularBuffer(out_cb).reserve_back(HT);
    tile_regs_acquire();
    for (uint32_t t = 0; t < HT; ++t) {
        mul_tiles_bcast_cols(CB_QKV, CB_CONVSUM, base + t, 0, t);
    }
    pack_row(out_cb);
    CircularBuffer(CB_CONVSUM).pop_front(1);
}

// gated = bf16(bf16(w * bf16(o * rsqrt(mean(o^2) + eps))) * sigmoid(z)): the mean over the head's four o tiles, the
// rest on the item's column tiles (block * HT + c).
ALWI void gated_norm() {
    CircularBuffer(CB_O).wait_front(HT);
    CircularBuffer(CB_W).wait_front(HT);
    CircularBuffer(CB_Z).wait_front(HT);

    reconfig_data_format(CB_O, CB_O);
    mul_init(CB_O, CB_O);
    pack_reconfig_data_format(CB_SQO);
    CircularBuffer(CB_SQO).reserve_back(HT);
    tile_regs_acquire();
    for (uint32_t j = 0; j < HT; ++j) {
        mul_tiles(CB_O, CB_O, j, j, j);
    }
    pack_row(CB_SQO);

    CircularBuffer(CB_SQO).wait_front(HT);
    reconfig_data_format(CB_SCALER, CB_SQO);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQO, CB_SCALER, CB_RS);
    pack_reconfig_data_format(CB_RS);
    binop_with_scalar_tile_init();
    sqrt_tile_init();
    qwen38_recip_tile_init();
    tile_regs_acquire();
    for (uint32_t j = 0; j < HT; ++j) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQO, CB_SCALER, j, 1, 0);
    }
    add_unary_tile(0, eps_bits);
    sqrt_rows(0);
    qwen38_recip_tile(0, faces);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(CB_RS).reserve_back(1);
    pack_tile(0, CB_RS);
    CircularBuffer(CB_RS).push_back(1);
    tile_regs_release();
    reduce_uninit();
    CircularBuffer(CB_SQO).pop_front(HT);

    CircularBuffer(CB_RS).wait_front(1);
    reconfig_data_format(CB_O, CB_RS);
    mul_bcast_cols_init(CB_O, CB_RS);
    pack_reconfig_data_format(CB_NRM);
    CircularBuffer(CB_NRM).reserve_back(HT);
    tile_regs_acquire();
    for (uint32_t c = 0; c < HT; ++c) {
        mul_tiles_bcast_cols(CB_O, CB_RS, c, 0, c);
    }
    pack_row(CB_NRM);
    CircularBuffer(CB_RS).pop_front(1);
    CircularBuffer(CB_O).pop_front(HT);

    CircularBuffer(CB_NRM).wait_front(HT);
    reconfig_data_format(CB_NRM, CB_W);
    mul_bcast_rows_init(CB_NRM, CB_W);
    pack_reconfig_data_format(CB_NRMW);
    CircularBuffer(CB_NRMW).reserve_back(HT);
    tile_regs_acquire();
    for (uint32_t c = 0; c < HT; ++c) {
        mul_tiles_bcast_rows(CB_NRM, CB_W, c, c, c);
    }
    pack_row(CB_NRMW);
    CircularBuffer(CB_NRM).pop_front(HT);

    reconfig_data_format_srca(CB_Z);
    copy_init(CB_Z);
    sigmoid_tile_init<false>();
    pack_reconfig_data_format(CB_SIG);
    CircularBuffer(CB_SIG).reserve_back(HT);
    tile_regs_acquire();
    for (uint32_t c = 0; c < HT; ++c) {
        copy_tile(CB_Z, c, c);
    }
    for (uint32_t c = 0; c < HT; ++c) {
        sigmoid_tile<faces, false>(c);
    }
    pack_row(CB_SIG);
    CircularBuffer(CB_Z).pop_front(HT);

    CircularBuffer(CB_NRMW).wait_front(HT);
    CircularBuffer(CB_SIG).wait_front(HT);
    reconfig_data_format(CB_NRMW, CB_SIG);
    mul_init(CB_NRMW, CB_SIG);
    pack_reconfig_data_format(CB_OUTG);
    CircularBuffer(CB_OUTG).reserve_back(HT);
    tile_regs_acquire();
    for (uint32_t c = 0; c < HT; ++c) {
        mul_tiles(CB_NRMW, CB_SIG, c, c, c);
    }
    pack_row(CB_OUTG);
    CircularBuffer(CB_NRMW).pop_front(HT);
    CircularBuffer(CB_SIG).pop_front(HT);
}

ALWI void matmul_from(uint32_t in0, uint32_t in1) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1);
}
ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
// The `count` dest tiles packed into `cb`, and into `second` when given.
ALWI void pack_out(uint32_t count, uint32_t cb, uint32_t second = 0xFF) {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, count);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(i, cb);
    }
    cb_push_back(cb, count);
    if (second != 0xFF) {
        cb_reserve_back(second, count);
        pack_reconfig_data_format(second);
        for (uint32_t i = 0; i < count; ++i) {
            pack_tile(i, second);
        }
        cb_push_back(second, count);
    }
    tile_regs_release();
}

// k transposed: for this pass's products and for the next pass's state update.
ALWI void k_columns() {
    cb_wait_front(CB_KROW, HT);
    reconfig_data_format_srca(CB_KROW);
    transpose_init(CB_KROW);
    tile_regs_acquire();
    for (uint32_t i = 0; i < HT; ++i) {
        transpose_tile(CB_KROW, i, i);
    }
    pack_out(HT, CB_KCOL, CB_KOUT);
}

// S <- D S + (K_last^T W) delta_last: the state after the last pass's committed rows.
ALWI void update_state() {
    cb_wait_front(CB_SCALAR, 1);
    const uint32_t decay = read_tile_value(CB_SCALAR, 0, 0);
    cb_wait_front(CB_KPREV, HT);
    cb_wait_front(CB_WPREV, 1);
    cb_wait_front(CB_DPREV, HT);
    tile_regs_acquire();
    matmul_from(CB_KPREV, CB_WPREV);
    for (uint32_t i = 0; i < HT; ++i) {
        matmul_tiles(CB_KPREV, CB_WPREV, i, 0, i);
    }
    pack_out(HT, CB_KW);
    cb_wait_front(CB_KW, HT);
    cb_wait_front(CB_STATE, STATE_TILES);
    for (uint32_t i = 0; i < HT; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_STATE);
        copy_init(CB_STATE);
        for (uint32_t j = 0; j < HT; ++j) {
            copy_tile(CB_STATE, i * HT + j, j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < HT; ++j) {
            mul_unary_tile(j, decay);
        }
        matmul_from(CB_KW, CB_DPREV);
        for (uint32_t j = 0; j < HT; ++j) {
            matmul_tiles(CB_KW, CB_DPREV, i, j, j);
        }
        cb_reserve_back(CB_SOUT, HT);  // the same tiles under the writer's index
        pack_out(HT, CB_S);
        cb_push_back(CB_SOUT, HT);
    }
    cb_pop_front(CB_KW, HT);
}

// rows x S for the item's four column tiles.
ALWI void read_state(uint32_t row_cb, uint32_t out_cb) {
    tile_regs_acquire();
    matmul_from(row_cb, CB_S);
    for (uint32_t j = 0; j < HT; ++j) {
        for (uint32_t i = 0; i < HT; ++i) {
            matmul_tiles(row_cb, CB_S, i, i * HT + j, j);
        }
    }
    pack_out(HT, out_cb);
}

void solve() {
    cb_wait_front(CB_QROW, HT);
    cb_wait_front(CB_KCOL, HT);
    cb_wait_front(CB_S, STATE_TILES);
    read_state(CB_KROW, CB_V0);
    read_state(CB_QROW, CB_O0);

    // the triangular systems: (K K^T) and (Q K^T) times their coefficients
    cb_wait_front(CB_M, 2);
    tile_regs_acquire();
    matmul_from(CB_KROW, CB_KCOL);
    for (uint32_t i = 0; i < HT; ++i) {
        matmul_tiles(CB_KROW, CB_KCOL, i, i, 0);
        matmul_tiles(CB_QROW, CB_KCOL, i, i, 1);
    }
    load(CB_M, M_DELTA, 2);
    load(CB_M, M_OUT, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 3, 1);
    pack_out(2, CB_L);
    cb_wait_front(CB_L, 2);

    // x = beta (v - D k S), then delta = x - L delta, exact after R - 1 sweeps: the last one also gives the next pass's
    cb_wait_front(CB_DIAG, 3);
    cb_wait_front(CB_V, HT);
    cb_wait_front(CB_V0, HT);
    tile_regs_acquire();
    matmul_from(CB_DIAG, CB_V);
    for (uint32_t j = 0; j < HT; ++j) {
        matmul_tiles(CB_DIAG, CB_V, DIAG_BETA, j, j);
    }
    matmul_from(CB_DIAG, CB_V0);
    for (uint32_t j = 0; j < HT; ++j) {
        matmul_tiles(CB_DIAG, CB_V0, DIAG_READ, j, j);
    }
    pack_out(HT, rows > 1 ? CB_X : CB_DOUT, CB_DELTA);
    cb_pop_front(CB_V0, HT);
    if constexpr (rows > 1) {
        cb_wait_front(CB_X, HT);
    }
    for (uint32_t sweep = 1; sweep < rows; ++sweep) {
        cb_wait_front(CB_DELTA, HT);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < HT; ++j) {
            copy_tile(CB_X, j, j);
        }
        matmul_from(CB_L, CB_DELTA);
        for (uint32_t j = 0; j < HT; ++j) {
            matmul_tiles(CB_L, CB_DELTA, 0, j, j);
        }
        cb_pop_front(CB_DELTA, HT);
        pack_out(HT, CB_DELTA, sweep + 1 == rows ? CB_DOUT : 0xFF);
    }

    // o = (D q S + L' delta) / sqrt(128)
    cb_wait_front(CB_DELTA, HT);
    cb_wait_front(CB_O0, HT);
    tile_regs_acquire();
    matmul_from(CB_DIAG, CB_O0);
    for (uint32_t j = 0; j < HT; ++j) {
        matmul_tiles(CB_DIAG, CB_O0, DIAG_DECAY, j, j);
    }
    matmul_from(CB_L, CB_DELTA);
    for (uint32_t j = 0; j < HT; ++j) {
        matmul_tiles(CB_L, CB_DELTA, 1, j, j);
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < HT; ++j) {
        mul_unary_tile(j, qk_scale_bits);
    }
    pack_out(HT, CB_O);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_QKV, CB_QKV, CB_SQ);
    gates_all();
    cb_wait_front(CB_SCALER, 2);
    cb_wait_front(CB_QKV, 2 * HT);
    l2_norm(0, CB_QROW);
    l2_norm(HT, CB_KROW);
    k_columns();
    update_state();
    solve();
    gated_norm();
}
