// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_is_fp16_zero.h"

namespace ckernel {
namespace sfpu {

inline void mask_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

template <int ITERATIONS, std::uint32_t SFPMEM_MODE, bool POSINF>
inline void _calculate_mask_replay_(const VectorMode vector_mode) {
    // Mask tile sits immediately after the data tile (32 slices * SFP_ROWS = 64 Dest rows).
    constexpr std::uint32_t MASK_ROW_OFFSET = 32u * ckernel::math::SFP_ROWS;
    constexpr std::uint32_t ROW_STEP = ckernel::math::SFP_ROWS;
    constexpr std::uint32_t REPLAY_START = 0;
    constexpr std::uint32_t REPLAY_LEN = 4u;

    if constexpr (POSINF) {
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, 0x7f80);
    } else {
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, 0x0000);
    }

    TTI_REPLAY(REPLAY_START, REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0, MASK_ROW_OFFSET);
    TTI_SFPSETCC(0, p_sfpu::LREG0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TT_SFPSTORE(p_sfpu::LREG7, SFPMEM_MODE, ADDR_MOD_5, 0, 0);
    TTI_SFPENCC(0, 0);

    _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS, REPLAY_START, REPLAY_LEN, ROW_STEP>(vector_mode);
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask_tile(const VectorMode vector_mode = VectorMode::None) {
    _calculate_mask_replay_<ITERATIONS, p_sfpu::sfpmem::DEFAULT, false>(vector_mode);
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_int_mask_tile(const VectorMode vector_mode = VectorMode::None) {
    _calculate_mask_replay_<ITERATIONS, p_sfpu::sfpmem::INT32, false>(vector_mode);
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask_posinf_tile(const VectorMode vector_mode = VectorMode::None) {
    _calculate_mask_replay_<ITERATIONS, p_sfpu::sfpmem::DEFAULT, true>(vector_mode);
}

// Per-face no-argument forms for the compute API (mask.h is shared by every arch and passes VectorMode::RC to
// _llk_math_eltwise_unary_sfpu_params_, which walks the faces). The replay-backed *_tile forms above walk the faces
// themselves and are used by the LLK tests.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask() {
    const int mask_val_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat mask = sfpi::dst_reg[mask_val_idx];
        v_if(_sfpu_is_fp16_zero_(mask)) { sfpi::dst_reg[0] = 0.0f; }
        v_endif
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_int_mask() {
    const int mask_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt mask = sfpi::dst_reg[mask_idx];
        // Quasar: store as INT32. SFPSTORE's default format follows ALU_FORMAT_SPEC_REG rather than the 32-bit
        // Dest mode; on the Int32 unpack-to-dest path `dst_reg[0] = 0.0f` cleared only the top 16 bits.
        v_if(mask == 0) { sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = sfpi::vInt(0); }
        v_endif
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask_posinf() {
    const int mask_val_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat mask = sfpi::dst_reg[mask_val_idx];
        v_if(_sfpu_is_fp16_zero_(mask)) { sfpi::dst_reg[0] = std::numeric_limits<float>::infinity(); }
        v_endif
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
