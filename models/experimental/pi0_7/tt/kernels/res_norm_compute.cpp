// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused residual RMSNorm pair: compute. Core c holds tile column c of a, x (Mt tile rows).
//   x' = x + a * rsqrt(mean(a^2) + eps) * w1            (post norm + residual add)
//   h  = x' * rsqrt(mean(x'^2) + eps) * w2 + b2         (next pre norm, adaRMS scale / shift; if HAS2)
// The mean over the full width needs every core: each core computes its row sums of squares as a row vector,
// p = J @ (t^2)^T (J: ones in row 0, so row 0 of p holds the 32 row sums), the writer gathers row 0 of every core's p
// into the reducer's gather tiles G (row c = core c; one spare row holds eps * W), and the reducer computes Jw @ G (Jw
// = 1 / W: mean + eps over the cores, again as rows), transposes it to a column and applies rsqrt to the column faces
// only (one reducer core per tile row). Consumers broadcast column 0. Compile-time args: Mt, NC, HAS2. Runtime args:
// the tile row this core reduces (>= Mt: none)
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

constexpr uint32_t Mt = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t HAS2 = get_compile_time_arg_val(2);
constexpr uint32_t NT = NC / 32 + 1;  // gather tiles per tile row (always a spare row for eps)
#ifdef PER_ROW
constexpr uint32_t WT = Mt;  // the weights hold a value per row (RTC): tile r scales tile row r elementwise
#else
constexpr uint32_t WT = 1;  // row vectors, broadcast over the rows
#endif

// dest[0] op= weight (tile row r): elementwise with tile r (PER_ROW) or a row broadcast of tile 0
template <EltwiseBinaryType op>
FORCE_INLINE void apply_w(uint32_t cb, uint32_t r);

constexpr uint32_t cb_a = 0, cb_x = 1, cb_w1 = 2, cb_w2 = 3, cb_b2 = 4, cb_j = 5;
constexpr uint32_t cb_g1 = 6, cb_g2 = 7, cb_r1 = 8, cb_r2 = 9, cb_jw = 10;
constexpr uint32_t cb_xo = 16, cb_h = 17, cb_sq = 24, cb_p = 25, cb_s = 26, cb_rr = 27;

template <EltwiseBinaryType op>
FORCE_INLINE void row_bcast_reuse_init(uint32_t cb) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, cb)));
    MATH((llk_math_eltwise_binary_init<op, BroadcastType::ROW, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
        cb, cb, false)));
}

template <EltwiseBinaryType op>
FORCE_INLINE void row_bcast_reuse_tile(uint32_t cb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, itile)));
    MATH((llk_math_eltwise_binary<
          op,
          BroadcastType::ROW,
          DST_ACCUM_MODE,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, cb, idst, true)));
}

template <EltwiseBinaryType op>
FORCE_INLINE void apply_w(uint32_t cb, uint32_t r) {
#ifdef PER_ROW
    binary_dest_reuse_tiles_init<op, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb);
    binary_dest_reuse_tiles<op, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, r, 0);
#else
    row_bcast_reuse_init<op>(cb);
    row_bcast_reuse_tile<op>(cb, 0, 0);
#endif
}

constexpr uint32_t DB = 4;  // tiles per DST block (fp32 dest, double-buffered); Mt may be larger (160 rows: 5)

// p = J @ (t^2)^T for the Mt tiles of cb_t
FORCE_INLINE void partial(uint32_t cb_t) {
    cb_reserve_back(cb_sq, Mt);
    mul_tiles_init(cb_t, cb_t);
    for (uint32_t r0 = 0; r0 < Mt; r0 += DB) {
        const uint32_t n = Mt - r0 < DB ? Mt - r0 : DB;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            mul_tiles(cb_t, cb_t, r0 + i, r0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_sq);
        }
        tile_regs_release();
    }
    cb_push_back(cb_sq, Mt);
    cb_wait_front(cb_sq, Mt);

    cb_reserve_back(cb_p, Mt);
    matmul_init(cb_j, cb_sq, 1);
    for (uint32_t r0 = 0; r0 < Mt; r0 += DB) {
        const uint32_t n = Mt - r0 < DB ? Mt - r0 : DB;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            matmul_tiles(cb_j, cb_sq, 0, r0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_p);
        }
        tile_regs_release();
    }
    cb_push_back(cb_p, Mt);
    cb_pop_front(cb_sq, Mt);
}

// reducer of tile row rr_row: rr = rsqrt(transpose(Jw @ G)) = rsqrt(mean + eps) in column 0
FORCE_INLINE void reduce(uint32_t cb_g, uint32_t rr_row) {
    cb_wait_front(cb_g, Mt * NT);
    cb_reserve_back(cb_s, 1);
    matmul_init(cb_jw, cb_g, 0);
    tile_regs_acquire();
    for (uint32_t t = 0; t < NT; ++t) {
        matmul_tiles(cb_jw, cb_g, 0, rr_row * NT + t, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s);
    tile_regs_release();
    cb_push_back(cb_s, 1);
    cb_pop_front(cb_g, Mt * NT);
    cb_wait_front(cb_s, 1);

    cb_reserve_back(cb_rr, 1);
    transpose_init(cb_s);
    tile_regs_acquire();
    transpose_tile(cb_s, 0, 0);
    rsqrt_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false, false), 0, VectorMode::C));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rr);
    tile_regs_release();
    cb_push_back(cb_rr, 1);
    cb_pop_front(cb_s, 1);
}

void kernel_main() {
    const uint32_t rr_row = get_arg_val<uint32_t>(0);  // tile row this core reduces, or >= Mt
    const bool red = rr_row < Mt;
#ifdef NORM_ONLY
    compute_kernel_hw_startup(cb_xo, cb_xo, cb_sq);
#else
    compute_kernel_hw_startup(cb_a, cb_a, cb_sq);
#endif
    cb_wait_front(cb_j, 1);
    if (red) {
        cb_wait_front(cb_jw, 1);
    }
#ifndef NORM_ONLY
    cb_wait_front(cb_a, Mt);
    cb_wait_front(cb_x, Mt);
    cb_wait_front(cb_w1, WT);

    // x' = x + a * r1 * w1
    partial(cb_a);
    if (red) {
        reduce(cb_g1, rr_row);
    }
    cb_wait_front(cb_r1, Mt);
    cb_reserve_back(cb_xo, Mt);
    for (uint32_t r = 0; r < Mt; ++r) {
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_a, cb_r1);
        mul_tiles_bcast_cols(cb_a, cb_r1, r, r, 0);
        apply_w<EltwiseBinaryType::ELWMUL>(cb_w1, r);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, r, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_xo);
        tile_regs_release();
    }
    cb_push_back(cb_xo, Mt);
    cb_pop_front(cb_r1, Mt);
    if constexpr (!HAS2) {
        return;
    }
#endif

    // h = x' * r2 * w2 + b2
    cb_wait_front(cb_xo, Mt);
    partial(cb_xo);
    if (red) {
        reduce(cb_g2, rr_row);
    }
    cb_wait_front(cb_w2, WT);
    cb_wait_front(cb_b2, WT);
    cb_wait_front(cb_r2, Mt);
    pack_reconfig_data_format(cb_h);  // h may be bf8 (the next matmul multicasts it)
    for (uint32_t r = 0; r < Mt; ++r) {
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_xo, cb_r2);
        mul_tiles_bcast_cols(cb_xo, cb_r2, r, r, 0);
        apply_w<EltwiseBinaryType::ELWMUL>(cb_w2, r);
        apply_w<EltwiseBinaryType::ELWADD>(cb_b2, r);
        tile_regs_commit();
        cb_reserve_back(cb_h, 1);
        tile_regs_wait();
        pack_tile(0, cb_h);
        tile_regs_release();
        cb_push_back(cb_h, 1);
    }
    cb_pop_front(cb_r2, Mt);
}
