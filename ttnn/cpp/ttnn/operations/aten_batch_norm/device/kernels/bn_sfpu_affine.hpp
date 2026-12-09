// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — the fused affine + padding select as ONE SFPU pass over a DEST tile (compute kernels only):
//
//     out = (row < valid_rows && col < valid_cols) ? x * scale + shift : 0
//
// x * scale + shift is one fp32 SFPMAD (rounded once in DEST, once more at pack). The padding select is
// positional — no mask operand: the valid region of a tile is a function of its mask class and the CT valid
// extents (h_valid_last, w_valid_last), so each face is specialized at compile time into
//   - a full face   (16 x 16 valid): load, MAD, store per vector;
//   - an empty face (no valid lane): store 0.0 per vector, x never read;
//   - a partial face: MAD, then predicated 0.0 on the lanes past the valid rows / columns.
// The select assigns 0.0 (never multiplies by 0), so NaN / stale bytes in the padding become exact zeros.
//
// SFPU vector geometry (Blackhole / Wormhole): a face is walked as 8 vectors [rg0-even, rg0-odd, rg1-even, ...]
// (examples/sfpu_tile_scope); vector d covers face rows 4*(d/2) .. 4*(d/2)+3 and the columns of parity d%2.
// Lane l = 8 * r + j holds face row 4*(d/2) + r, column 2*j + d%2, and LTILEID (vConstTileId) holds 2*l = 16*r + 2*j.
// So a lane is past `rows` iff tid >= 16 * (rows - 4*(d/2)) and past `cols` iff (tid & 15) >= cols - d%2.
//
// Why not the helper chain's Mask element (Phase 0): CopyTile(mask) + Mask is a second unpack per tile from a second
// CB plus a third SFPU pass, and two CopyTile types make the chain's math-MOP setup non-uniform, so the chain re-inits
// per tile; MulUnary + AddUnary are two more SFPU types (per-tile SFPU re-init, two passes). The positional select
// fused with the MAD keeps the chain CopyTile + one SFPU element + PackTile: every init is emitted once per chain call.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"  // binop_with_scalar_tile_init: the plain SFPU init
#include "api/compute/eltwise_unary/rsqrt.h"              // the exact rsqrt body and its constants
#include "channel_window.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace bn {

constexpr uint32_t SFPU_FACE_DIM = FACE_DIM;
constexpr uint32_t SFPU_TILE_DIM = TILE_DIM;

// Valid extent (0..16) inside face half `half` (0: rows / cols 0..15, 1: 16..31) of a tile valid below `valid`.
constexpr uint32_t face_valid_extent(uint32_t valid, uint32_t half) {
    return valid <= SFPU_FACE_DIM * half
               ? 0u
               : (valid - SFPU_FACE_DIM * half >= SFPU_FACE_DIM ? SFPU_FACE_DIM : valid - SFPU_FACE_DIM * half);
}

// The fused derive's runtime operands (fp32 bits), see channel_derive_vector.
struct ChannelDeriveArgs {
    std::uint32_t a_bits;
    std::uint32_t eps_bits;
    std::uint32_t weight_bits;
    std::uint32_t bias_bits;
    std::uint32_t rmean_bits;
    std::uint32_t rvar_bits;
    std::uint32_t momentum_bits;
    std::uint32_t unbias_bits;
};

#ifdef TRISC_MATH

// One face (8 vectors) at the current SFPU DEST address; advances the address by the face's 8 vectors.
template <uint32_t rows, uint32_t cols>
sfpi_inline void affine_select_face(sfpi::vFloat scale, sfpi::vFloat shift) {
    if constexpr (rows == 0 || cols == 0) {
#pragma GCC unroll 8
        for (int d = 0; d < 8; ++d) {
            sfpi::dst_reg[0] = 0.0f;
            sfpi::dst_reg++;
        }
    } else if constexpr (rows == SFPU_FACE_DIM && cols == SFPU_FACE_DIM) {
#pragma GCC unroll 8
        for (int d = 0; d < 8; ++d) {
            sfpi::vFloat v = sfpi::dst_reg[0];
            sfpi::dst_reg[0] = v * scale + shift;
            sfpi::dst_reg++;
        }
    } else {
        const sfpi::vInt tid = sfpi::vConstTileId;  // 16 * row_in_group + 2 * sfpu_col
        const sfpi::vInt col2 = tid & 15;           // 2 * sfpu_col
#pragma GCC unroll 8
        for (int d = 0; d < 8; ++d) {
            const int row_lo = 4 * (d / 2);
            const int rows_left = static_cast<int>(rows) - row_lo;  // valid rows of this row group (may be <= 0)
            const int col_lim = static_cast<int>(cols) - (d % 2);   // lanes with col2 >= col_lim are padding
            if (rows_left <= 0 || col_lim <= 0) {
                sfpi::dst_reg[0] = 0.0f;
            } else {
                sfpi::vFloat v = sfpi::dst_reg[0];
                v = v * scale + shift;
                const bool row_partial = rows_left < 4;
                const bool col_partial = col_lim < static_cast<int>(SFPU_FACE_DIM);
                if (row_partial && col_partial) {
                    v_if(tid >= 16 * rows_left || col2 >= col_lim) { v = 0.0f; }
                    v_endif;
                } else if (row_partial) {
                    v_if(tid >= 16 * rows_left) { v = 0.0f; }
                    v_endif;
                } else if (col_partial) {
                    v_if(col2 >= col_lim) { v = 0.0f; }
                    v_endif;
                }
                sfpi::dst_reg[0] = v;
            }
            sfpi::dst_reg++;
        }
    }
}

// Whole tile valid below (valid_rows, valid_cols): faces TL, TR, BL, BR in DEST order.
template <uint32_t valid_rows, uint32_t valid_cols>
inline void affine_select_faces(std::uint32_t scale_bits, std::uint32_t shift_bits) {
    const sfpi::vFloat scale = ckernel::sfpu::Converter::as_float(scale_bits);
    const sfpi::vFloat shift = ckernel::sfpu::Converter::as_float(shift_bits);
    affine_select_face<face_valid_extent(valid_rows, 0), face_valid_extent(valid_cols, 0)>(scale, shift);
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    affine_select_face<face_valid_extent(valid_rows, 0), face_valid_extent(valid_cols, 1)>(scale, shift);
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    affine_select_face<face_valid_extent(valid_rows, 1), face_valid_extent(valid_cols, 0)>(scale, shift);
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    affine_select_face<face_valid_extent(valid_rows, 1), face_valid_extent(valid_cols, 1)>(scale, shift);
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
}

template <uint32_t valid_rows, uint32_t valid_cols>
ALWI void affine_select_tile_extent(uint32_t idst, uint32_t scale_bits, uint32_t shift_bits) {
    ::ckernel::_sfpu_check_<DST_SYNC_MODE>(idst, VectorMode::None);
    _llk_math_eltwise_unary_sfpu_params_(
        affine_select_faces<valid_rows, valid_cols>, idst, VectorMode::None, scale_bits, shift_bits);
}

constexpr int MOMENT_SQUARE_ROWS = 32;  // the S2 / n input of channel_derive: the next DEST tile (+32 SFPU rows)

// ---- training (channels outer): a channel's scalars from its moments, on ONE SFPU vector ----
// In: lane 0 of vector 0 of the base slot = S1 / n, of the next slot = S2 / n (shifted by a). Out (lane 0 of vectors
// DERIVE_MEAN .. DERIVE_SHIFT of the base slot): mean = a + S1/n, invstd = rsqrt(max(S2/n - (S1/n)^2, 0) + eps) (the
// LLK's rsqrt body, in the kernel's APPROX mode, as the library's Rsqrt element), the running updates,
// scale = [w *] invstd, shift = [b -] mean * scale. The other lanes compute garbage nobody reads; a library element
// per step would run a whole 32-vector tile pass each (about forty tile passes per channel, on the critical path of
// every slice of the channel).
template <bool has_weight, bool has_bias, bool has_stats>
inline void channel_derive_vector(const ChannelDeriveArgs* p) {
    using ckernel::sfpu::Converter;
    const sfpi::vFloat d = sfpi::dst_reg[0];
    const sfpi::vFloat q = sfpi::dst_reg[MOMENT_SQUARE_ROWS];
    const sfpi::vFloat mean = d + Converter::as_float(p->a_bits);
    sfpi::vFloat var = q - d * d;
    v_if(var < 0.0f) { var = 0.0f; }
    v_endif;
    const sfpi::vFloat invstd =
        ckernel::sfpu::_calculate_sqrt_body_<APPROX, true, false>(var + Converter::as_float(p->eps_bits));
    sfpi::vFloat scale = invstd;
    if constexpr (has_weight) {
        scale = invstd * Converter::as_float(p->weight_bits);
    }
    sfpi::vFloat shift = mean * scale;
    if constexpr (has_bias) {
        shift = Converter::as_float(p->bias_bits) - shift;
    } else {
        shift = -shift;
    }
    sfpi::dst_reg[DERIVE_MEAN] = mean;
    sfpi::dst_reg[DERIVE_INVSTD] = invstd;
    if constexpr (has_stats) {
        const sfpi::vFloat m = Converter::as_float(p->momentum_bits);
        const sfpi::vFloat rm = Converter::as_float(p->rmean_bits);
        const sfpi::vFloat rv = Converter::as_float(p->rvar_bits);
        sfpi::dst_reg[DERIVE_RMEAN] = (mean - rm) * m + rm;
        sfpi::dst_reg[DERIVE_RVAR] = (var * Converter::as_float(p->unbias_bits) - rv) * m + rv;
    } else {
        sfpi::dst_reg[DERIVE_RMEAN] = 0.0f;
        sfpi::dst_reg[DERIVE_RVAR] = 0.0f;
    }
    sfpi::dst_reg[DERIVE_SCALE] = scale;
    sfpi::dst_reg[DERIVE_SHIFT] = shift;
}

template <bool has_weight, bool has_bias, bool has_stats>
ALWI void channel_derive_tile_math(uint32_t idst, const ChannelDeriveArgs* args) {
    ::ckernel::_sfpu_check_<DST_SYNC_MODE>(idst + 1, VectorMode::None);
    _llk_math_eltwise_unary_sfpu_params_(
        channel_derive_vector<has_weight, has_bias, has_stats>, idst, VectorMode::None, args);
}

#endif  // TRISC_MATH

// The fused derive: the unary-SFPU init plus the rsqrt's programmable constants (as the library's Rsqrt element).
ALWI void channel_derive_init() { ckernel::rsqrt_tile_init(); }

template <bool has_weight, bool has_bias, bool has_stats>
ALWI void channel_derive_tile(uint32_t idst, const ChannelDeriveArgs* args) {
#ifdef TRISC_MATH
    channel_derive_tile_math<has_weight, has_bias, has_stats>(idst, args);
#endif
}

// The SFPU init of affine_select_tile: the plain unary-SFPU init (ADDR_MOD_7, counters); no LUT or constants.
ALWI void affine_select_tile_init() { ckernel::binop_with_scalar_tile_init(); }

// One tile in DEST slot idst of mask class cls (CLASS_ROW_BIT: valid rows < h_valid_last, CLASS_COL_BIT: valid
// columns < w_valid_last). Tile-aligned inputs (both extents 32) only ever see class 0.
template <uint32_t h_valid_last, uint32_t w_valid_last>
ALWI void affine_select_tile(uint32_t idst, uint32_t scale_bits, uint32_t shift_bits, uint32_t cls) {
#ifdef TRISC_MATH
    constexpr bool row_pad = h_valid_last < SFPU_TILE_DIM;
    constexpr bool col_pad = w_valid_last < SFPU_TILE_DIM;
    if constexpr (!row_pad && !col_pad) {
        affine_select_tile_extent<SFPU_TILE_DIM, SFPU_TILE_DIM>(idst, scale_bits, shift_bits);
    } else {
        switch (cls) {
            case 0: affine_select_tile_extent<SFPU_TILE_DIM, SFPU_TILE_DIM>(idst, scale_bits, shift_bits); break;
            case CLASS_COL_BIT:
                affine_select_tile_extent<SFPU_TILE_DIM, w_valid_last>(idst, scale_bits, shift_bits);
                break;
            case CLASS_ROW_BIT:
                affine_select_tile_extent<h_valid_last, SFPU_TILE_DIM>(idst, scale_bits, shift_bits);
                break;
            default: affine_select_tile_extent<h_valid_last, w_valid_last>(idst, scale_bits, shift_bits); break;
        }
    }
#endif
}

}  // namespace bn
