// GDP decode stage, compute side: one (user, head) item from the projection outputs to p, then the state update.
//
// Math (doc/ARCH.md §2, per head; S^T is the state transposed, [128 k, 64 v], fp32):
//   c   = silu(w0 x_{t-3} + w1 x_{t-2} + w2 x_{t-1} + w3 x_t)            dense "item tile", row = 32 channels
//   q', k_j = l2norm (q also * 128^-0.5); v_j unchanged                  norms from the Gram diagonal (recurrence)
//   g = exp(-exp(A_log) softplus(dlog + dt_bias)),  b = (beta0, beta1, beta2, 1)
//   K4 = [k0;k1;k2;q'] (rows),  R = K4 S^T,  G = K4 [k0 k1 k2]  (4x3 Gram)
//   NA = -diag(b) strict_lower(G),  Winv = (I - NA)^-1 = I + NA (I + NA (I + NA))   (NA nilpotent, 4x4)
//   U4 = Winv diag(b) Vr - Winv diag(b g) R    -> rows 0..2 = the delta-rule updates u_j, row 3 = -o
//   p = rmsnorm_64(o * silu(z)) * o_norm      (computed from row 3 with -o_norm)
//   S^T <- g S^T + [k0 k1 k2] U4[0:3]                                    (after p is out: off the critical path)
// This is the 3 sequential Householder delta-rule steps of ARCH §2.5 in WY form (exact algebra), so S is read once
// and written once. FPU operands are tf32 (19 bit), accumulation and every SFPU op fp32.
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/debug/kernel_profiler.hpp"
#include "gdp_cbs.h"
#if defined(GDP_ROUND_SRCB) && defined(TRISC_MATH)
#include "../../fused/kernels/sfpu_round.h"
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// round to the nearest tf32 (the unpacker truncates fp32 operands of srcA / srcB to tf32: rounding first makes that
// exact and unbiased)
template <int ITERATIONS>
inline void gdp_round_tf32() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vInt u = sfpi::as<sfpi::vInt>(x);
        u = (u + sfpi::vInt(0x1000)) & sfpi::vInt(0xFFFFE000u);
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(u);
        sfpi::dst_reg++;
    }
}
inline void gdp_bcast_first() {
    sfpi::vFloat v = sfpi::dst_reg[0];
#pragma GCC unroll 0
    for (int i = 1; i < 32; ++i) {
        sfpi::dst_reg[i] = v;
    }
}
}  // namespace ckernel::sfpu
#endif

// stages and frequent helpers out of line: the role kernel's binaries must fit the kernel-config ring twice (two
// back-to-back programs; 69 KB), inlining them cost ~1.5x the code for no measurable speed
#ifndef GDP_STAGE
#define GDP_STAGE __attribute__((noinline, noclone))
#endif
namespace gdp {

constexpr uint32_t F_EPS_L2 = 0x358637BD;    // 1e-6
constexpr uint32_t F_EPS_RMS = 0x3727C5AC;   // 1e-5
constexpr uint32_t F_INV64 = 0x3C800000;     // 1/64
constexpr uint32_t F_ONE = 0x3F800000;       // 1.0
constexpr uint32_t F_TWENTY = 0x41A00000;    // 20.0
constexpr uint32_t F_MINUS1 = 0xBF800000;    // -1.0

// SFPU ops restricted to part of a tile (VectorMode::R = faces 0,1 = rows 0..15; None = face 0 only): most item
// tiles carry data in a few rows only, and the transcendental ops cost ~1 us per full fp32 tile.
// ITER = SFPU iterations per face (8 = the whole face, 2 = its rows 0..3). (None, 2) = rows 0..3 x cols 0..15:
// the 4x4 gate / Gram / WY matrices; (R, 2) = rows 0..3 x cols 0..31: the output row 3 (z, o, p).
template <VectorMode VM, int ITER = 8>
ALWI void mul_b(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, ITER, DST_ACCUM_MODE), a, b, o, VM)));
}
template <VectorMode VM, int ITER = 8>
ALWI void add_b(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::ADD, ITER, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), a, b, o, VM)));
}
template <VectorMode VM, int ITER = 8>
ALWI void silu_v(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, ITER), d, VM));
}
template <VectorMode VM, int ITER = 8>
ALWI void rsqrt_v(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, ITER, DST_ACCUM_MODE, false), d, VM));
}
template <VectorMode VM, int ITER = 8>
ALWI void mul_s(uint32_t d, uint32_t scalar) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, MUL_UNARY, ITER, DST_ACCUM_MODE), d, VM,
        scalar));
}
template <VectorMode VM, int ITER = 8>
ALWI void add_s(uint32_t d, uint32_t scalar) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, ADD_UNARY, ITER, DST_ACCUM_MODE), d, VM,
        scalar));
}
ALWI void softplus_f0(uint32_t d) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_softplus, (APPROX, DST_ACCUM_MODE, 2), d, VectorMode::None, F_ONE,
        F_ONE, F_TWENTY));
}
ALWI void rnd_init() { MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}))); }
template <VectorMode VM, int ITER = 8>
ALWI void rnd_only(uint32_t d) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::gdp_round_tf32<ITER>, d, VM)));
}
template <VectorMode VM, int ITER = 8>
ALWI void rnd_v(uint32_t d) {
    rnd_init();
    rnd_only<VM, ITER>(d);
}
// copies the first 32 values of the tile (face 0, all equal) over the whole tile
ALWI void bcast_first(uint32_t d) {
    MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gdp_bcast_first, d, VectorMode::None));
}

GDP_STAGE void cp(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

GDP_STAGE void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1, transpose);
}

ALWI void pack_to(uint32_t dst, uint32_t cb) {
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
}

ALWI void begin() { tile_regs_acquire(); }
ALWI void to_pack() {
    tile_regs_commit();
    tile_regs_wait();
}
ALWI void end() { tile_regs_release(); }

// Waits once for the constant CBs (call before the first item).
ALWI void wait_constants() {
    cb_wait_front(cb_cb, n_const_bf16);
    cb_wait_front(cb_cf, 2);
}

// Conv + SiLU -> cb_n (the item tile; q / k rows are not normalized here: their l2 norms come from the diagonal of
// the Gram matrix in recurrence_read); row extraction -> cb_v (v rows), cb_k4 (raw k0, k1, k2, q rows).
// k: the item's position among the items whose state update is still pending (their n stays in cb_n).
// c = silu(sum_i w_i x_i) of the x tile at the front of cb_x with history tiles h0 .. h0+2 of cb_h -> cb_out (pops
// cb_x): FPU products (bf16 x bf16, exact in fp32 DST), SFPU fp32 sum
// GDP_CONV_ROWS (role.py, NEMO_GDP_CONV_ROWS=1): the SFPU part (3 adds, silu, tf32 round: ~1.5 us on a full fp32
// tile) only on the rows a caller reads. ROWS: CONV_ALL (every row), CONV_QK (rows 0..15 = faces 0, 1: the q / k
// channels, wave 1), CONV_V (rows 16..23 = rows 0..7 of faces 2, 3: the v channels 16..21, wave 2), CONV_QKV (rows 0..21).
// Rows outside keep the finite FPU product w0 x_{t-3}: every reader of the tile selects with exact zeros there
// (Esel / Fsel / M1 Fsel), so the result is bit-identical.
constexpr uint32_t CONV_ALL = 0, CONV_QK = 1, CONV_V = 2, CONV_QKV = 3;
// SFPU iterations per face for rows 0..5 of faces 2, 3: one iteration is 4 rows x 8 (even or odd) columns, so
// rows 0..7 take 4 (3 left the odd columns of rows 4, 5 = v2 out: gdp_convrows, update rel err 2e-2)
constexpr int V_ITER = 4;
// sfpu_func over its ITER iterations of faces 2 and 3 of the tile set up by start (dst_index; 0 for binary ops,
// which address their operands themselves). Math thread only: call through MATH(()). Compiled only with
// GDP_CONV_ROWS (the default path's code is unchanged without it).
#if defined(TRISC_MATH) && defined(GDP_CONV_ROWS)
template <typename F, typename... A>
ALWI void faces23(uint32_t dst_index, F&& f, A... a) {
    _llk_math_eltwise_sfpu_start_(dst_index);
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    f(a...);
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    f(a...);
    _llk_math_eltwise_sfpu_done_();
}
ALWI void add_v(uint32_t a, uint32_t b, uint32_t o) {
    faces23(
        0,
        ::ckernel::sfpu::calculate_sfpu_binary<
            APPROX, ckernel::BinaryOp::ADD, V_ITER, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default>,
        a, b, o);
}
ALWI void silu_fv() { faces23(0, ::ckernel::sfpu::calculate_silu<DST_ACCUM_MODE, V_ITER>); }
ALWI void rnd_fv() { faces23(0, ::ckernel::sfpu::gdp_round_tf32<V_ITER>); }
#endif
template <uint32_t ROWS>
ALWI void conv_sfpu() {
#ifndef GDP_CONV_ROWS
    static_assert(ROWS == CONV_ALL);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    silu_tile_init();
    silu_tile(0);
    rnd_v<VectorMode::RC>(0);  // n is read through srcB only
#else
    static_assert(ROWS != CONV_ALL);
    add_binary_tile_init();
    if constexpr (ROWS != CONV_V) {
        add_b<VectorMode::R>(0, 1, 0);
        add_b<VectorMode::R>(2, 3, 2);
        add_b<VectorMode::R>(0, 2, 0);
    }
    if constexpr (ROWS != CONV_QK) {
        MATH((add_v(0, 1, 0)));
        MATH((add_v(2, 3, 2)));
        MATH((add_v(0, 2, 0)));
    }
    silu_tile_init();
    if constexpr (ROWS != CONV_V) {
        silu_v<VectorMode::R>(0);
    }
    if constexpr (ROWS != CONV_QK) {
        MATH((silu_fv()));
    }
    rnd_init();  // n is read through srcB only
    if constexpr (ROWS != CONV_V) {
        rnd_only<VectorMode::R>(0);
    }
    if constexpr (ROWS != CONV_QK) {
        MATH((rnd_fv()));
    }
#endif
}
#ifdef GDP_CONV_ROWS
constexpr uint32_t CONV_W1 = CONV_QK, CONV_W2 = CONV_V, CONV_ONE = CONV_QKV;
#else
constexpr uint32_t CONV_W1 = CONV_ALL, CONV_W2 = CONV_ALL, CONV_ONE = CONV_ALL;
#endif
template <uint32_t ROWS = CONV_ALL>
ALWI void conv_silu(uint32_t h0, uint32_t cb_o) {
    cb_wait_front(cb_h, h0 + 3);
    cb_wait_front(cb_hc, 6);
    cb_wait_front(cb_x, 1);
    begin();
    reconfig_data_format(cb_h, cb_hc);
    mul_init(cb_h, cb_hc, false);
    mul_tiles(cb_h, cb_hc, h0 + 0, 0, 0);
    mul_tiles(cb_h, cb_hc, h0 + 1, 1, 1);
    mul_tiles(cb_h, cb_hc, h0 + 2, 2, 2);
    reconfig_data_format(cb_x, cb_hc);
    mul_init(cb_x, cb_hc, false);
    mul_tiles(cb_x, cb_hc, 0, 3, 3);
    conv_sfpu<ROWS>();
    to_pack();
    cb_reserve_back(cb_o, 1);
    pack_to(0, cb_o);
    cb_push_back(cb_o, 1);
    end();
    cb_pop_front(cb_x, 1);
}
// Vr_vt = Fsel_vt @ n (tile i of cb_nn) -> cb_v (selections of tf32 values: exact, no rounding needed)
ALWI void v_rows(uint32_t cb_nn, uint32_t i) {
    cb_wait_front(cb_nn, i + 1);
    begin();
    mm_init(cb_cb, cb_nn);
    matmul_tiles(cb_cb, cb_nn, c_FSEL + 0, i, 1);
    matmul_tiles(cb_cb, cb_nn, c_FSEL + 1, i, 2);
    to_pack();
    cb_reserve_back(cb_v, 2);
    pack_reconfig_data_format(cb_v);
    pack_tile(1, cb_v);
    pack_tile(2, cb_v);
    cb_push_back(cb_v, 2);
    end();
}
// Two-wave landing (GDP_WAVES): wave 1 (q, k, gates) -> dense_stage<false> (conv of the q / k rows; the history stays
// for the second conv, items k .. in cb_h) and recurrence_read<false> (up to M) for every item; wave 2 (v, z: a
// second x tile with the v rows) -> v_stage, u4_stage, output_stage per item.
template <bool V_NOW = true>
GDP_STAGE void dense_stage(uint32_t k = 0) {
    {
        DeviceZoneScopedN("d-conv");
        conv_silu<V_NOW ? CONV_ONE : CONV_W1>(V_NOW ? 0 : 3 * k, cb_n);
        if constexpr (V_NOW) {
            cb_pop_front(cb_h, 3);
        }
    }
    {
        DeviceZoneScopedN("d-sel");
        // Vr_vt = Fsel_vt @ n (dst 1, 2); then K4_kt = Esel_kt @ n. n stays for the state update's K3 (k_columns).
        if constexpr (V_NOW) {
            v_rows(cb_n, k);
        }
        cb_wait_front(cb_n, k + 1);
        begin();
        mm_init(cb_cb, cb_n);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            matmul_tiles(cb_cb, cb_n, c_ESEL + kt, k, kt);
        }
        to_pack();
        cb_reserve_back(cb_k4, 4);
        pack_reconfig_data_format(cb_k4);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            pack_tile(kt, cb_k4);
        }
        cb_push_back(cb_k4, 4);
        end();
    }
}

// K3_kt = n^T @ EselT_kt (columns k0, k1, k2 of chunk kt): only the state update needs it (G = K4 K4^T)
GDP_STAGE void k3_stage() {
    {
        cb_wait_front(cb_n, 1);
        begin();
        reconfig_data_format_srca(cb_n);
        transpose_init(cb_n);
        transpose_tile(cb_n, 0, 0);
        to_pack();
        cb_reserve_back(cb_nt, 1);
        pack_to(0, cb_nt);
        cb_push_back(cb_nt, 1);
        end();
        cb_pop_front(cb_n, 1);
    }
    {
        cb_wait_front(cb_nt, 1);
        begin();
        mm_init(cb_nt, cb_cb);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            matmul_tiles(cb_nt, cb_cb, 0, c_ESELT + kt, kt);
        }
        to_pack();
        cb_reserve_back(cb_k3, 4);
        pack_reconfig_data_format(cb_k3);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            pack_tile(kt, cb_k3);
        }
        cb_push_back(cb_k3, 4);
        end();
        cb_pop_front(cb_nt, 1);
    }
}

// g, Bc, -Bc*g, Br -> cb_gb (SFPU fp32). The gate tiles carry data in face 0 only (zeros elsewhere): the
// transcendentals run on face 0, then g (all of face 0 equal) is broadcast over its tile for the state update.
GDP_STAGE void gate_stage() {
    cb_wait_front(cb_gt, 3);
    cb_wait_front(cb_hf, 2);
    begin();
    cp(cb_gt, 0, 0);
    cp(cb_hf, 0, 1);
    add_binary_tile_init();
    add_b<VectorMode::None, 2>(0, 1, 0);
    softplus_tile_init();
    softplus_f0(0);
    cp(cb_hf, 1, 1);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false, false, InputClamping::ClampToNegative, 2>(0, VectorMode::None);
    bcast_first(0);
    cp(cb_gt, 1, 1);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::None, false, DST_ACCUM_MODE, 2>(1);
    cp(cb_gt, 1, 2);  // finite everywhere; rows 0..3 become -Bc*g
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(1, 0, 2);
    binop_with_scalar_tile_init();
    mul_s<VectorMode::None, 2>(2, F_MINUS1);
    cp(cb_gt, 2, 3);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::None, false, DST_ACCUM_MODE, 2>(3);
    to_pack();
    cb_reserve_back(cb_gb, 4);
    pack_reconfig_data_format(cb_gb);
    for (uint32_t i = 0; i < 4; ++i) {
        pack_tile(i, cb_gb);
    }
    cb_push_back(cb_gb, 4);
    end();
    cb_pop_front(cb_gt, 3);
    cb_pop_front(cb_hf, 2);
}

// R = K4 S^T, G = K4 K4^T, NA, Winv, M, U4 -> cb_u / cb_uc, with K4 = diag(rk) K4raw (rk: the inverse l2 norms of
// k0, k1, k2, q, times 128^-0.5 for q): |k_i|^2 = Graw_ii, G = diag(rk) Graw diag(rk), and R = diag(rk) Rraw enters
// U4 only through M2 R = (M2 diag(rk)) Rraw. k: as in dense_stage (cb_s, cb_gb and cb_t1 hold the pending items'
// pages in front of this item's).
GDP_STAGE void u4_stage();
template <bool U4_NOW = true>
GDP_STAGE void recurrence_read(uint32_t k = 0) {
    const uint32_t sb = k * state_tiles, gb = k * 4;
    cb_wait_front(cb_k4, 4);
    cb_wait_front(cb_s, sb + state_tiles);
    cb_wait_front(cb_gb, gb + 4);
    // Rraw = K4raw S^T (dst 0, 1); Graw = K4raw K4raw^T (dst 2); D = Graw * I4 (dst 3)
    begin();
    mm_init(cb_k4, cb_s);
    for (uint32_t vt = 0; vt < 2; ++vt) {
        for (uint32_t kt = 0; kt < 4; ++kt) {
            matmul_tiles(cb_k4, cb_s, kt, sb + kt * 2 + vt, vt);
        }
    }
    mm_init(cb_k4, cb_k4, 1);
    for (uint32_t kt = 0; kt < 4; ++kt) {
        matmul_tiles(cb_k4, cb_k4, kt, kt, 2);
    }
    cp(cb_cb, c_I4, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(3, 2, 3);
    rnd_init();  // Rraw rows 0..3, D: read through srcA / srcB next
    rnd_only<VectorMode::R, 2>(0);
    rnd_only<VectorMode::R, 2>(1);
    rnd_only<VectorMode::None, 2>(3);
    to_pack();
    cb_reserve_back(cb_r, 2);
    pack_reconfig_data_format(cb_r);
    pack_tile(0, cb_r);
    pack_tile(1, cb_r);
    cb_push_back(cb_r, 2);
    cb_reserve_back(cb_c, 1);
    pack_to(2, cb_c);
    cb_push_back(cb_c, 1);
    cb_reserve_back(cb_c2, 1);
    pack_to(3, cb_c2);
    cb_push_back(cb_c2, 1);
    end();
    cb_pop_front(cb_k4, 4);

    // rr = rsqrt(D J + eps) (the norms by row), rc = rsqrt(J D + eps) * qscale_cols (rk by column);
    // NA = Graw * rr * rc * (Lneg * qscale_rows) * Br. rr, rc -> cb_t1 (the state update and M2 use them)
    cb_wait_front(cb_c, 1);
    cb_wait_front(cb_c2, 1);
    begin();
    mm_init(cb_c2, cb_cb);
    matmul_tiles(cb_c2, cb_cb, 0, c_J, 0);
    mm_init(cb_cb, cb_c2);
    matmul_tiles(cb_cb, cb_c2, c_J, 0, 1);
    binop_with_scalar_tile_init();
    add_s<VectorMode::R, 2>(0, F_EPS_L2);
    add_s<VectorMode::None, 2>(1, F_EPS_L2);
    rsqrt_tile_init();
    rsqrt_v<VectorMode::R, 2>(0);
    rsqrt_v<VectorMode::None, 2>(1);
    cp(cb_cf, c_QCOL, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(1, 2, 1);
    cp(cb_c, 0, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 0, 2);
    mul_b<VectorMode::None, 2>(2, 1, 2);
    cp(cb_cf, c_LQ, 3);  // Lneg with row 3 (q) times 128^-0.5
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 3, 2);  // G is zero outside rows 0..3 x cols 0..2 now
    cp(cb_gb, gb + 3, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 3, 2);
    to_pack();
    cb_reserve_back(cb_na, 1);
    pack_to(2, cb_na);
    cb_push_back(cb_na, 1);
    cb_reserve_back(cb_t1, 2);
    pack_reconfig_data_format(cb_t1);
    pack_tile(0, cb_t1);
    pack_tile(1, cb_t1);
    cb_push_back(cb_t1, 2);
    end();
    cb_pop_front(cb_c, 1);
    cb_pop_front(cb_c2, 1);

    // Winv = I + NA + NA^2 + NA^3 = X + X @ Y with X = I + NA, Y = NA^2 (NA nilpotent)
    cb_wait_front(cb_na, 1);
    begin();
    cp(cb_cb, c_I4, 0);
    mm_init(cb_na, cb_cb);
    matmul_tiles(cb_na, cb_cb, 0, c_I4, 0);
    mm_init(cb_na, cb_na);
    matmul_tiles(cb_na, cb_na, 0, 0, 1);
    to_pack();
    cb_reserve_back(cb_x1, 1);
    pack_to(0, cb_x1);
    cb_push_back(cb_x1, 1);
    cb_reserve_back(cb_x2, 1);
    pack_to(1, cb_x2);
    cb_push_back(cb_x2, 1);
    end();
    cb_wait_front(cb_x1, 1);
    cb_wait_front(cb_x2, 1);
    begin();
    cp(cb_cb, c_I4, 0);
    mm_init(cb_na, cb_cb);
    matmul_tiles(cb_na, cb_cb, 0, c_I4, 0);
    mm_init(cb_x1, cb_x2);
    matmul_tiles(cb_x1, cb_x2, 0, 0, 0);
    // M1 = Winv * Bc ; M2 = Winv * (-Bc g) * rc (the row norms of Rraw, by column)
    cb_wait_front(cb_t1, 2 * k + 2);
    cp(cb_gb, gb + 1, 1);
    cp(cb_gb, gb + 2, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(1, 0, 1);
    mul_b<VectorMode::None, 2>(2, 0, 2);
    cp(cb_t1, 2 * k + 1, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 3, 2);
    to_pack();
    if constexpr (U4_NOW) {
        cb_reserve_back(cb_m, 2);
        pack_reconfig_data_format(cb_m);
        pack_tile(1, cb_m);
        pack_tile(2, cb_m);
        cb_push_back(cb_m, 2);
    } else {  // M1 -> cb_c2 (free here), M2 -> cb_m
        cb_reserve_back(cb_c2, 1);
        pack_to(1, cb_c2);
        cb_push_back(cb_c2, 1);
        cb_reserve_back(cb_m, 1);
        pack_to(2, cb_m);
        cb_push_back(cb_m, 1);
    }
    end();
    cb_pop_front(cb_x1, 1);
    cb_pop_front(cb_x2, 1);
    cb_pop_front(cb_na, 1);
    if constexpr (U4_NOW) {
        u4_stage();
    } else {
        // two waves: M1F_vt = M1 @ Fsel_vt (a column selection: exact), so that on wave 2 U4_vt = M1F_vt @ n + M2 @ R_vt
        // straight from the v conv (no Vr step). cb_m pages per item: M2, M1F_0, M1F_1
        cb_wait_front(cb_c2, 1);
        begin();
        mm_init(cb_c2, cb_cb);
        matmul_tiles(cb_c2, cb_cb, 0, c_FSEL + 0, 0);
        matmul_tiles(cb_c2, cb_cb, 0, c_FSEL + 1, 1);
        to_pack();
        cb_reserve_back(cb_m, 2);
        pack_reconfig_data_format(cb_m);
        pack_tile(0, cb_m);
        pack_tile(1, cb_m);
        cb_push_back(cb_m, 2);
        end();
        cb_pop_front(cb_c2, 1);
    }
}

// two waves: the second x tile (v rows) of the item at the front: conv -> cb_nt (free until the state updates);
// U4_vt = M1F_vt @ n + M2 @ R_vt (cb_m: M2, M1F_0, M1F_1)
GDP_STAGE void v_u4_stage() {
    conv_silu<CONV_W2>(0, cb_nt);
    cb_pop_front(cb_h, 3);
    cb_wait_front(cb_m, 3);
    cb_wait_front(cb_nt, 1);
    cb_wait_front(cb_r, 2);
    begin();
    mm_init(cb_m, cb_nt);
    matmul_tiles(cb_m, cb_nt, 1, 0, 0);
    matmul_tiles(cb_m, cb_nt, 2, 0, 1);
    mm_init(cb_m, cb_r);
    matmul_tiles(cb_m, cb_r, 0, 0, 0);
    matmul_tiles(cb_m, cb_r, 0, 1, 1);
    to_pack();
    cb_reserve_back(cb_u, 2);
    cb_reserve_back(cb_uc, 2);
    pack_reconfig_data_format(cb_u);
    pack_tile(0, cb_u);
    pack_tile(1, cb_u);
    cb_push_back(cb_u, 2);
    cb_push_back(cb_uc, 2);
    end();
    cb_pop_front(cb_m, 3);
    cb_pop_front(cb_nt, 1);
    cb_pop_front(cb_r, 2);
}

// U4 = M1 @ Vr + M2 @ R (the item at the front of cb_m, cb_v, cb_r)
GDP_STAGE void u4_stage() {
    cb_wait_front(cb_m, 2);
    cb_wait_front(cb_v, 2);
    cb_wait_front(cb_r, 2);
    begin();
    mm_init(cb_m, cb_v);
    matmul_tiles(cb_m, cb_v, 0, 0, 0);
    matmul_tiles(cb_m, cb_v, 0, 1, 1);
    mm_init(cb_m, cb_r);
    matmul_tiles(cb_m, cb_r, 1, 0, 0);
    matmul_tiles(cb_m, cb_r, 1, 1, 1);
    to_pack();
    cb_reserve_back(cb_u, 2);
    cb_reserve_back(cb_uc, 2);
    pack_reconfig_data_format(cb_u);
    pack_tile(0, cb_u);
    pack_tile(1, cb_u);
    cb_push_back(cb_u, 2);
    cb_push_back(cb_uc, 2);
    end();
    cb_pop_front(cb_m, 2);
    cb_pop_front(cb_v, 2);
    cb_pop_front(cb_r, 2);
}

// p = rmsnorm(o * silu(z)) * o_norm  -> cb_out (bf16, row 3 of 2 tiles). U4 stays in cb_uc for the state update
// (k: pending items in front). (silu(z) as a separate pass ahead of the item tile cost ~0.8 us and saved 0.25 here.)
GDP_STAGE void output_stage(uint32_t k = 0) {
    cb_wait_front(cb_uc, 2 * k + 2);
    cb_wait_front(cb_z, 2);
    begin();
    cp(cb_uc, 2 * k, 0);
    cp(cb_z, 0, 1);
    cp(cb_uc, 2 * k + 1, 2);
    cp(cb_z, 1, 3);
    silu_tile_init();
    silu_v<VectorMode::R, 2>(1);
    silu_v<VectorMode::R, 2>(3);
    mul_binary_tile_init();
    mul_b<VectorMode::R, 2>(0, 1, 0);
    mul_b<VectorMode::R, 2>(2, 3, 2);
    mul_b<VectorMode::R, 2>(0, 0, 1);
    mul_b<VectorMode::R, 2>(2, 2, 3);
    to_pack();
    cb_reserve_back(cb_p, 2);
    pack_reconfig_data_format(cb_p);
    pack_tile(0, cb_p);
    pack_tile(2, cb_p);
    cb_push_back(cb_p, 2);
    cb_reserve_back(cb_p2, 2);
    pack_tile(1, cb_p2);
    pack_tile(3, cb_p2);
    cb_push_back(cb_p2, 2);
    end();
    cb_pop_front(cb_z, 2);

    cb_wait_front(cb_p, 2);
    cb_wait_front(cb_p2, 2);
    begin();
    mm_init(cb_p2, cb_cb);
    matmul_tiles(cb_p2, cb_cb, 0, c_J, 0);
    matmul_tiles(cb_p2, cb_cb, 1, c_J, 0);
    binop_with_scalar_tile_init();
    mul_s<VectorMode::R, 2>(0, F_INV64);
    add_s<VectorMode::R, 2>(0, F_EPS_RMS);
    rsqrt_tile_init();
    rsqrt_v<VectorMode::R, 2>(0);
    cp(cb_p, 0, 1);
    cp(cb_hc, 4, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::R, 2>(1, 0, 1);
    mul_b<VectorMode::R, 2>(1, 2, 1);
    cp(cb_p, 1, 2);
    cp(cb_hc, 5, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::R, 2>(2, 0, 2);
    mul_b<VectorMode::R, 2>(2, 3, 2);
#ifdef GDP_ROUND_SRCB
    // p feeds the LoFi wo matvec: round to the 1+6 mantissa bits srcB keeps (tt/fused/kernels/sfpu_round.h)
    MATH((ncf_sfpu::round_srcb_init()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ncf_sfpu::calculate_round_srcb<2>, 1, VectorMode::R)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ncf_sfpu::calculate_round_srcb<2>, 2, VectorMode::R)));
#endif
    to_pack();
    cb_reserve_back(cb_out, 2);
    pack_reconfig_data_format(cb_out);
    pack_tile(1, cb_out);
    pack_tile(2, cb_out);
    cb_push_back(cb_out, 2);
    end();
    cb_pop_front(cb_p, 2);
    cb_pop_front(cb_p2, 2);
}

// S^T <- g S^T + K3 @ U  -> cb_sn, with K3 = K3raw diag(rk): K3 U = K3raw (diag(rk) U) (rows 0..2: rk = the k norms)
GDP_STAGE void state_update() {
    cb_wait_front(cb_uc, 2);
    cb_wait_front(cb_t1, 2);
    cb_wait_front(cb_u, 2);
    begin();
    cp(cb_uc, 0, 0);
    cp(cb_uc, 1, 1);
    cp(cb_t1, 0, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::R, 2>(0, 2, 0);
    mul_b<VectorMode::R, 2>(1, 2, 1);
    rnd_v<VectorMode::R, 2>(0);
    rnd_v<VectorMode::R, 2>(1);
    to_pack();
    cb_reserve_back(cb_m, 2);
    pack_reconfig_data_format(cb_m);
    pack_tile(0, cb_m);
    pack_tile(1, cb_m);
    cb_push_back(cb_m, 2);
    end();
    cb_pop_front(cb_uc, 2);
    cb_pop_front(cb_u, 2);
    cb_pop_front(cb_t1, 2);
    k3_stage();
    cb_wait_front(cb_k3, 4);
    cb_wait_front(cb_sc, state_tiles);
    cb_wait_front(cb_m, 2);
    cb_reserve_back(cb_sn, state_tiles);
    for (uint32_t t0 = 0; t0 < state_tiles; t0 += 3) {
        const uint32_t n = (state_tiles - t0) < 3 ? (state_tiles - t0) : 3;
        begin();
        cp(cb_gb, 0, 3);
        for (uint32_t i = 0; i < n; ++i) {
            cp(cb_sc, t0 + i, i);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < n; ++i) {
            mul_binary_tile(i, 3, i);
        }
        mm_init(cb_k3, cb_m);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t t = t0 + i;
            matmul_tiles(cb_k3, cb_m, t >> 1, t & 1, i);
        }
        to_pack();
        pack_reconfig_data_format(cb_sn);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_sn);
        }
        end();
    }
    cb_push_back(cb_sn, state_tiles);
    cb_pop_front(cb_s, state_tiles);
    cb_pop_front(cb_sc, state_tiles);
    cb_pop_front(cb_m, 2);
    cb_pop_front(cb_k3, 4);
    cb_pop_front(cb_gb, 4);
    cb_pop_front(cb_hc, 6);
}

#if defined(GDP_ILV) && GDP_WAVES == 2
// GDP_ILV (role.py, NEMO_GDP_ILV=1; two waves only): the items of a core run section by section in turn (item 0's
// section, item 1's, then the next section), so one item's math overlaps the other's pack / unpack instead of each
// section waiting on the previous one of its own chain. Same math as item_wave1 / item_wave2 (bit-identical). CBs
// written by one section and read by the next hold a page set per item (role.py PER_ITEM_ILV); indices below follow
// the FIFO order of that schedule (pages are popped by the consumer of each item in item order).
namespace ilv {
GDP_STAGE void conv1(uint32_t k) { conv_silu<CONV_W1>(3 * k, cb_n); }
// K4_kt = Esel_kt @ n (item k) -> cb_k4 (4 pages per item)
GDP_STAGE void sel(uint32_t k) {
    cb_wait_front(cb_n, k + 1);
    begin();
    mm_init(cb_cb, cb_n);
    for (uint32_t kt = 0; kt < 4; ++kt) {
        matmul_tiles(cb_cb, cb_n, c_ESEL + kt, k, kt);
    }
    to_pack();
    cb_reserve_back(cb_k4, 4);
    pack_reconfig_data_format(cb_k4);
    for (uint32_t kt = 0; kt < 4; ++kt) {
        pack_tile(kt, cb_k4);
    }
    cb_push_back(cb_k4, 4);
    end();
}
// recurrence_read<false> in sections r1 .. r5 (r4 and r5 of one item back to back: cb_m holds M2, M1F_0, M1F_1 per item)
GDP_STAGE void r1(uint32_t k) {  // Rraw, Graw, D (cb_k4 of item k at the front)
    const uint32_t sb = k * state_tiles, gb = k * 4;
    cb_wait_front(cb_k4, 4);
    cb_wait_front(cb_s, sb + state_tiles);
    cb_wait_front(cb_gb, gb + 4);
    begin();
    mm_init(cb_k4, cb_s);
    for (uint32_t vt = 0; vt < 2; ++vt) {
        for (uint32_t kt = 0; kt < 4; ++kt) {
            matmul_tiles(cb_k4, cb_s, kt, sb + kt * 2 + vt, vt);
        }
    }
    mm_init(cb_k4, cb_k4, 1);
    for (uint32_t kt = 0; kt < 4; ++kt) {
        matmul_tiles(cb_k4, cb_k4, kt, kt, 2);
    }
    cp(cb_cb, c_I4, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(3, 2, 3);
    rnd_init();
    rnd_only<VectorMode::R, 2>(0);
    rnd_only<VectorMode::R, 2>(1);
    rnd_only<VectorMode::None, 2>(3);
    to_pack();
    cb_reserve_back(cb_r, 2);
    pack_reconfig_data_format(cb_r);
    pack_tile(0, cb_r);
    pack_tile(1, cb_r);
    cb_push_back(cb_r, 2);
    cb_reserve_back(cb_c, 1);
    pack_to(2, cb_c);
    cb_push_back(cb_c, 1);
    cb_reserve_back(cb_c2, 1);
    pack_to(3, cb_c2);
    cb_push_back(cb_c2, 1);
    end();
    cb_pop_front(cb_k4, 4);
}
GDP_STAGE void r2(uint32_t k) {  // rr, rc, NA (cb_c / cb_c2 of item k at the front)
    const uint32_t gb = k * 4;
    cb_wait_front(cb_c, 1);
    cb_wait_front(cb_c2, 1);
    begin();
    mm_init(cb_c2, cb_cb);
    matmul_tiles(cb_c2, cb_cb, 0, c_J, 0);
    mm_init(cb_cb, cb_c2);
    matmul_tiles(cb_cb, cb_c2, c_J, 0, 1);
    binop_with_scalar_tile_init();
    add_s<VectorMode::R, 2>(0, F_EPS_L2);
    add_s<VectorMode::None, 2>(1, F_EPS_L2);
    rsqrt_tile_init();
    rsqrt_v<VectorMode::R, 2>(0);
    rsqrt_v<VectorMode::None, 2>(1);
    cp(cb_cf, c_QCOL, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(1, 2, 1);
    cp(cb_c, 0, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 0, 2);
    mul_b<VectorMode::None, 2>(2, 1, 2);
    cp(cb_cf, c_LQ, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 3, 2);
    cp(cb_gb, gb + 3, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 3, 2);
    to_pack();
    cb_reserve_back(cb_na, 1);
    pack_to(2, cb_na);
    cb_push_back(cb_na, 1);
    cb_reserve_back(cb_t1, 2);
    pack_reconfig_data_format(cb_t1);
    pack_tile(0, cb_t1);
    pack_tile(1, cb_t1);
    cb_push_back(cb_t1, 2);
    end();
    cb_pop_front(cb_c, 1);
    cb_pop_front(cb_c2, 1);
}
GDP_STAGE void r3(uint32_t k) {  // X1 = I + NA, X2 = NA^2 (every item's NA still in cb_na: item k at index k)
    cb_wait_front(cb_na, k + 1);
    begin();
    cp(cb_cb, c_I4, 0);
    mm_init(cb_na, cb_cb);
    matmul_tiles(cb_na, cb_cb, k, c_I4, 0);
    mm_init(cb_na, cb_na);
    matmul_tiles(cb_na, cb_na, k, k, 1);
    to_pack();
    cb_reserve_back(cb_x1, 1);
    pack_to(0, cb_x1);
    cb_push_back(cb_x1, 1);
    cb_reserve_back(cb_x2, 1);
    pack_to(1, cb_x2);
    cb_push_back(cb_x2, 1);
    end();
}
GDP_STAGE void r4(uint32_t k) {  // Winv, M1 -> cb_c2, M2 -> cb_m (item k's NA / X1 / X2 at the front)
    const uint32_t gb = k * 4;
    cb_wait_front(cb_na, 1);
    cb_wait_front(cb_x1, 1);
    cb_wait_front(cb_x2, 1);
    begin();
    cp(cb_cb, c_I4, 0);
    mm_init(cb_na, cb_cb);
    matmul_tiles(cb_na, cb_cb, 0, c_I4, 0);
    mm_init(cb_x1, cb_x2);
    matmul_tiles(cb_x1, cb_x2, 0, 0, 0);
    cb_wait_front(cb_t1, 2 * k + 2);
    cp(cb_gb, gb + 1, 1);
    cp(cb_gb, gb + 2, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(1, 0, 1);
    mul_b<VectorMode::None, 2>(2, 0, 2);
    cp(cb_t1, 2 * k + 1, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::None, 2>(2, 3, 2);
    to_pack();
    cb_reserve_back(cb_c2, 1);
    pack_to(1, cb_c2);
    cb_push_back(cb_c2, 1);
    cb_reserve_back(cb_m, 1);
    pack_to(2, cb_m);
    cb_push_back(cb_m, 1);
    end();
    cb_pop_front(cb_x1, 1);
    cb_pop_front(cb_x2, 1);
    cb_pop_front(cb_na, 1);
}
GDP_STAGE void r5() {  // M1F_vt = M1 @ Fsel_vt -> cb_m
    cb_wait_front(cb_c2, 1);
    begin();
    mm_init(cb_c2, cb_cb);
    matmul_tiles(cb_c2, cb_cb, 0, c_FSEL + 0, 0);
    matmul_tiles(cb_c2, cb_cb, 0, c_FSEL + 1, 1);
    to_pack();
    cb_reserve_back(cb_m, 2);
    pack_reconfig_data_format(cb_m);
    pack_tile(0, cb_m);
    pack_tile(1, cb_m);
    cb_push_back(cb_m, 2);
    end();
    cb_pop_front(cb_c2, 1);
}
GDP_STAGE void vconv() {  // the wave-2 x tile of the item at the front -> cb_nt (2 pages)
    conv_silu<CONV_W2>(0, cb_nt);
    cb_pop_front(cb_h, 3);
}
GDP_STAGE void u4() {  // U4_vt = M1F_vt @ n + M2 @ R_vt (the item at the front of cb_m, cb_nt, cb_r)
    cb_wait_front(cb_m, 3);
    cb_wait_front(cb_nt, 1);
    cb_wait_front(cb_r, 2);
    begin();
    mm_init(cb_m, cb_nt);
    matmul_tiles(cb_m, cb_nt, 1, 0, 0);
    matmul_tiles(cb_m, cb_nt, 2, 0, 1);
    mm_init(cb_m, cb_r);
    matmul_tiles(cb_m, cb_r, 0, 0, 0);
    matmul_tiles(cb_m, cb_r, 0, 1, 1);
    to_pack();
    cb_reserve_back(cb_u, 2);
    cb_reserve_back(cb_uc, 2);
    pack_reconfig_data_format(cb_u);
    pack_tile(0, cb_u);
    pack_tile(1, cb_u);
    cb_push_back(cb_u, 2);
    cb_push_back(cb_uc, 2);
    end();
    cb_pop_front(cb_m, 3);
    cb_pop_front(cb_nt, 1);
    cb_pop_front(cb_r, 2);
}
GDP_STAGE void o1(uint32_t k) {  // -o * silu(z) -> cb_p, its square -> cb_p2 (2 pages per item each)
    cb_wait_front(cb_uc, 2 * k + 2);
    cb_wait_front(cb_z, 2);
    begin();
    cp(cb_uc, 2 * k, 0);
    cp(cb_z, 0, 1);
    cp(cb_uc, 2 * k + 1, 2);
    cp(cb_z, 1, 3);
    silu_tile_init();
    silu_v<VectorMode::R, 2>(1);
    silu_v<VectorMode::R, 2>(3);
    mul_binary_tile_init();
    mul_b<VectorMode::R, 2>(0, 1, 0);
    mul_b<VectorMode::R, 2>(2, 3, 2);
    mul_b<VectorMode::R, 2>(0, 0, 1);
    mul_b<VectorMode::R, 2>(2, 2, 3);
    to_pack();
    cb_reserve_back(cb_p, 2);
    pack_reconfig_data_format(cb_p);
    pack_tile(0, cb_p);
    pack_tile(2, cb_p);
    cb_push_back(cb_p, 2);
    cb_reserve_back(cb_p2, 2);
    pack_tile(1, cb_p2);
    pack_tile(3, cb_p2);
    cb_push_back(cb_p2, 2);
    end();
    cb_pop_front(cb_z, 2);
}
GDP_STAGE void o2() {  // RMSNorm, o_norm, srcB rounding -> cb_out (the item at the front of cb_p / cb_p2)
    cb_wait_front(cb_p, 2);
    cb_wait_front(cb_p2, 2);
    begin();
    mm_init(cb_p2, cb_cb);
    matmul_tiles(cb_p2, cb_cb, 0, c_J, 0);
    matmul_tiles(cb_p2, cb_cb, 1, c_J, 0);
    binop_with_scalar_tile_init();
    mul_s<VectorMode::R, 2>(0, F_INV64);
    add_s<VectorMode::R, 2>(0, F_EPS_RMS);
    rsqrt_tile_init();
    rsqrt_v<VectorMode::R, 2>(0);
    cp(cb_p, 0, 1);
    cp(cb_hc, 4, 2);
    mul_binary_tile_init();
    mul_b<VectorMode::R, 2>(1, 0, 1);
    mul_b<VectorMode::R, 2>(1, 2, 1);
    cp(cb_p, 1, 2);
    cp(cb_hc, 5, 3);
    mul_binary_tile_init();
    mul_b<VectorMode::R, 2>(2, 0, 2);
    mul_b<VectorMode::R, 2>(2, 3, 2);
#ifdef GDP_ROUND_SRCB
    MATH((ncf_sfpu::round_srcb_init()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ncf_sfpu::calculate_round_srcb<2>, 1, VectorMode::R)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ncf_sfpu::calculate_round_srcb<2>, 2, VectorMode::R)));
#endif
    to_pack();
    cb_reserve_back(cb_out, 2);
    pack_reconfig_data_format(cb_out);
    pack_tile(1, cb_out);
    pack_tile(2, cb_out);
    cb_push_back(cb_out, 2);
    end();
    cb_pop_front(cb_p, 2);
    cb_pop_front(cb_p2, 2);
}
}  // namespace ilv
// every item's p of a core, interleaved: trace 0x640 + 8k + stage end as in item_wave1 / item_wave2
template <class Tr>
ALWI void items_ilv(Tr& tr, uint32_t n) {
    for (uint32_t k = 0; k < n; ++k) {
        gate_stage();
        tr.mark(0x641 + 8 * k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::conv1(k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::sel(k);
        tr.mark(0x640 + 8 * k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::r1(k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::r2(k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::r3(k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::r4(k);
        ilv::r5();
        tr.mark(0x642 + 8 * k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::vconv();
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::u4();
        tr.mark(0x645 + 8 * k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::o1(k);
    }
    for (uint32_t k = 0; k < n; ++k) {
        ilv::o2();
        tr.mark(0x643 + 8 * k);
    }
}
#endif

// One item, in critical-path order. Trace (fused programs): 0x640 + 8k + stage end (1 gate + silu(z), 0 dense,
// 2 recurrence, 3 output, 4 state update; in that order).
struct NoTrace {
    ALWI void mark(uint32_t) {}
};
template <class Tr>
ALWI void item_front(Tr& tr, uint32_t k, uint32_t pending) {
    // the gate stage needs only the gate tiles, which land first: it runs while x is built
    {
        DeviceZoneScopedN("gdp-gate");
        gate_stage();
    }
    tr.mark(0x641 + 8 * k);
    {
        DeviceZoneScopedN("gdp-dense");
        dense_stage(pending);
    }
    tr.mark(0x640 + 8 * k);
    {
        DeviceZoneScopedN("gdp-recur");
        recurrence_read(pending);
    }
    tr.mark(0x642 + 8 * k);
    {
        DeviceZoneScopedN("gdp-out");
        output_stage(pending);
    }
    tr.mark(0x643 + 8 * k);
}
// two-wave landing: the wave-1 part of item k (k items in front still pending), then the wave-2 part
template <class Tr>
ALWI void item_wave1(Tr& tr, uint32_t k) {
    {
        DeviceZoneScopedN("gdp-gate");
        gate_stage();
    }
    tr.mark(0x641 + 8 * k);
    {
        DeviceZoneScopedN("gdp-dense");
        dense_stage<false>(k);
    }
    tr.mark(0x640 + 8 * k);
    {
        DeviceZoneScopedN("gdp-recur");
        recurrence_read<false>(k);
    }
    tr.mark(0x642 + 8 * k);
}
template <class Tr>
ALWI void item_wave2(Tr& tr, uint32_t k) {
    {
        DeviceZoneScopedN("gdp-v");
        v_u4_stage();
    }
    tr.mark(0x645 + 8 * k);
    {
        DeviceZoneScopedN("gdp-out");
        output_stage(k);
    }
    tr.mark(0x643 + 8 * k);
}
template <class Tr>
ALWI void item(Tr& tr, uint32_t k) {
    item_front(tr, k, 0);
    {
        DeviceZoneScopedN("gdp-supd");
        state_update();
    }
    tr.mark(0x644 + 8 * k);
}
ALWI void item() {
    NoTrace t;
    item(t, 0);
}

}  // namespace gdp
