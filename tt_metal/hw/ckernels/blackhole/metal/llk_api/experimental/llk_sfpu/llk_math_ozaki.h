// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sanitizer/api.h"
#include "sfpu/experimental/ckernel_sfpu_ozaki.h"

namespace ckernel {

inline void llk_math_ozaki_sfpu_init() {
    SAN_HOOK(unsupported());
    sfpu::_init_sfpu_config_reg();
}

inline void llk_math_ozaki_binop_cfg(const std::uint32_t op) {
    SAN_HOOK(unsupported());
    sfpu::_ozaki_binop_cfg_(op);
}

template <int TILE_STRIDE, bool REVERSE>
inline void llk_math_ozaki_binop_d(const std::uint32_t base_dst_index) {
    SAN_HOOK(unsupported());
    _llk_math_eltwise_unary_sfpu_params_(
        sfpu::_ozaki_binop_d_<TILE_STRIDE, REVERSE>, base_dst_index, VectorMode::RC_custom);
}

template <int TILE_STRIDE, bool REVERSE>
inline void llk_math_ozaki_binop_load_replay() {
    SAN_HOOK(unsupported());
    sfpu::_ozaki_binop_load_replay_<TILE_STRIDE, REVERSE>();
}

inline void llk_math_ozaki_binop_d_fast(const std::uint32_t base_dst_index) {
    SAN_HOOK(unsupported());
    _llk_math_eltwise_unary_sfpu_params_(sfpu::_ozaki_binop_d_fast_<0>, base_dst_index, VectorMode::RC_custom);
}

inline void llk_math_ozaki_colmax_abs_bcast_dst0() {
    SAN_HOOK(unsupported());
    _llk_math_eltwise_unary_sfpu_params_(sfpu::_ozaki_colmax_abs_bcast_dst0_<0>, 0, VectorMode::RC_custom);
}

inline void llk_math_ozaki_pow2_col_scale_from_dst0() {
    SAN_HOOK(unsupported());
    _llk_math_eltwise_unary_sfpu_params_(sfpu::_ozaki_pow2_col_scale_from_dst0_<8>, 0, VectorMode::RC);
}

template <int NUM_SLICES, int BITS_PER_SLICE>
inline void llk_math_ozaki_slice_b_pow2_tile() {
    SAN_HOOK(unsupported());
    _llk_math_eltwise_unary_sfpu_params_(
        sfpu::_ozaki_slice_b_pow2_tile_<NUM_SLICES, BITS_PER_SLICE>, 0, VectorMode::RC);
}

inline void llk_math_ozaki_gelu3_tile(const std::uint32_t dst_index) {
    SAN_HOOK(unsupported());
    _llk_math_eltwise_unary_sfpu_params_(sfpu::_ozaki_gelu3_fp32_<8>, dst_index, VectorMode::RC);
}

}  // namespace ckernel
