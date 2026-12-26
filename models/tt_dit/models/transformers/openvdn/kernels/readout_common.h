// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Shared by readout_compute.cpp and readout_prep_compute.cpp: the readout's SFPU routines (row norms, vdn_sfpu.h
// wrappers), circular buffer indices and the per-unit steps of the prep (gate tiles, q features).

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_rsqrt.h"
#include "experimental/llk_sfpu/ckernel_sfpu_row_common.h"
#include "vdn_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

constexpr int TILE_VECS = 32;  // SFPU vectors (4 rows x 8 even or odd columns) a 32x32 fp32 tile
constexpr int FACE_VECS = 8;
constexpr int W_SLOT = 4;
// The model reference's eps: `RMSNorm(dim, eps=1e-6)` and the square of `F.normalize`'s eps = 1e-6.
constexpr float RMS_NORM_EPS = 1e-6f;
constexpr float L2_EPS_SQUARED = 1e-12f;

// Vector of column chunk (tile t, face column fc, parity p) in half h (rows 16 h ..), relative to the current
// row group (the loops below advance dst_reg by one row group, 2 vectors, per step).
constexpr int vec(int t, int h, int fc, int p) { return t * TILE_VECS + (2 * h + fc) * FACE_VECS + p; }

// Sum over a row of the 4 tiles' squares, every lane of the row holding it.
template <int H>
sfpi_inline sfpi::vFloat row_sum_squares() {
    sfpi::vFloat a = 0.0f, b = 0.0f;
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) {
#pragma GCC unroll 2
        for (int fc = 0; fc < 2; ++fc) {
            const sfpi::vFloat x0 = sfpi::dst_reg[vec(t, H, fc, 0)];
            const sfpi::vFloat x1 = sfpi::dst_reg[vec(t, H, fc, 1)];
            a = x0 * x0 + a;
            b = x1 * x1 + b;
        }
    }
    return row_common::subvec_sum(a + b);
}

// L2 (RMS = false): s * rsqrt(sum s^2 + eps^2), rounded to bf16. RMS: x * rsqrt(sum x^2 / 128 + eps) * w, with
// row group g's w at vector 4 t + 2 fc + p of DST tile W_SLOT (the same for every row group).
template <bool RMS, int H>
sfpi_inline void norm_rows(const int g) {
    sfpi::vFloat sum = row_sum_squares<H>();
    if constexpr (RMS) {
        sum = sum * (1.0f / 128.0f) + RMS_NORM_EPS;
    } else {
        sum = sum + L2_EPS_SQUARED;
    }
    const sfpi::vFloat inv = _calculate_sqrt_body_<false, true, true>(sum);
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) {
#pragma GCC unroll 2
        for (int fc = 0; fc < 2; ++fc) {
#pragma GCC unroll 2
            for (int p = 0; p < 2; ++p) {
                sfpi::vFloat x = sfpi::dst_reg[vec(t, H, fc, p)] * inv;
                if constexpr (RMS) {
                    // dst_reg is advanced by 2 g vectors: undo it for the w face.
                    x = x * sfpi::dst_reg[W_SLOT * TILE_VECS + 4 * t + 2 * fc + p - 2 * g];
                } else {
                    x = vdn::round_bf16(x);
                }
                sfpi::dst_reg[vec(t, H, fc, p)] = x;
            }
        }
    }
}

// Per-row norm of DST tiles 0..3 in place (sqrt_init's constants must be loaded). Row group g covers rows
// 4 g .. 4 g + 3 (faces 0, 1) and 16 + 4 g .. (faces 2, 3).
template <bool RMS>
__attribute__((noinline)) void vdn_row_norm() {
    norm_rows<RMS, 0>(0);
    norm_rows<RMS, 1>(0);
    sfpi::dst_reg += 2;
    norm_rows<RMS, 0>(1);
    norm_rows<RMS, 1>(1);
    sfpi::dst_reg += 2;
    norm_rows<RMS, 0>(2);
    norm_rows<RMS, 1>(2);
    sfpi::dst_reg += 2;
    norm_rows<RMS, 0>(3);
    norm_rows<RMS, 1>(3);
}

inline void vdn_silu4() { vdn::silu_fast_tiles<4>(); }
inline void vdn_gate_mul4() { vdn::mul_round_tiles<4, 4>(); }
inline void vdn_bias_sigmoid4() { vdn::bias_sigmoid_tiles<4, 4>(); }

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace {
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t HEADS = 2;  // this device's heads: gate_up's weight and bias tiles cover both
constexpr uint32_t STATE_TILES = 16;
constexpr uint32_t cb_q = 0;     // raw q rows, bf16
constexpr uint32_t cb_w = 2;     // w face, fp32 (unpacked to DST)
constexpr uint32_t cb_hi = 3;    // state hi, bf16
constexpr uint32_t cb_lo = 4;    // state lo, bf16
constexpr uint32_t cb_qn = 5;    // q features, bf16
constexpr uint32_t cb_g = 7;     // gate, bf16
constexpr uint32_t cb_d = 10;    // gate_down rows, bf16
constexpr uint32_t cb_wg = 11;   // gate_up weight for this device's heads [128, h 128], bf16
constexpr uint32_t cb_bg = 12;   // gate_up bias tiles (the bias in row 0), bf16
constexpr uint32_t cb_out = 16;  // gated readout, bf16

FORCE_INLINE void copy_init_for(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

FORCE_INLINE void pack_tiles(uint32_t first_dst, uint32_t n, uint32_t cb) {
    cb_reserve_back(cb, n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(first_dst + i, cb);
    }
    cb_push_back(cb, n);
}

// This unit's gate tiles into cb_g, bf16, in one DST pass: the gate_up product (FPU, HiFi4, fp32 DST) in tiles 0..3,
// the bias row broadcast to 4..7 by the unpacker; on the SFPU the bias add, the bf16 rounding of gate_up's output
// and the sigmoid, rounded to bf16 (vdn_sfpu.h bias_sigmoid_tiles).
FORCE_INLINE void gate_tiles(uint32_t head) {
    cb_wait_front(cb_d, HEAD_TILES);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(cb_d, cb_wg);
    matmul_init(cb_d, cb_wg, 0);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            matmul_tiles(cb_d, cb_wg, k, k * HEADS * HEAD_TILES + head * HEAD_TILES + c, c);
        }
    }
    reconfig_data_format(cb_bg, cb_bg);
    unary_bcast_init<BroadcastType::ROW>(cb_bg);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        unary_bcast<BroadcastType::ROW>(cb_bg, head * HEAD_TILES + c, 4 + c);
    }
    unary_bcast_uninit<BroadcastType::ROW>(cb_bg);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::vdn::exp2_init()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_bias_sigmoid4, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    cb_pop_front(cb_d, HEAD_TILES);
    tile_regs_wait();
    pack_tiles(0, HEAD_TILES, cb_g);
    tile_regs_release();
}

// This unit's q features into cb_qn: SiLU, L2 norm, bf16 (4 tiles of cb_q).
FORCE_INLINE void q_features() {
    cb_wait_front(cb_q, HEAD_TILES);
    tile_regs_acquire();
    copy_init_for(cb_q);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        copy_tile(cb_q, c, c);
    }
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::vdn::exp2_init()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_silu4, 0, VectorMode::RC_custom)));
    MATH((ckernel::sfpu::sqrt_init<false>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<false>, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    cb_pop_front(cb_q, HEAD_TILES);
    tile_regs_wait();
    pack_tiles(0, HEAD_TILES, cb_qn);
    tile_regs_release();
}
}  // namespace
