// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Top 4 slots of the 32-entry Quasar replay buffer (slots 28..31), kept disjoint from
// bank-0 op replays in slots 0..27 so copy_dest_value stays safe inside multi-op kernels.
constexpr std::uint32_t COPY_DEST_REPLAY_START = 28;
constexpr std::uint32_t COPY_DEST_REPLAY_LEN = 4;

/**
 * @brief Copy one Dest tile onto another, bit-exact, using a 4-instruction paired SFPLOAD/SFPSTORE replay.
 *
 * Uses ADDR_MOD_5 (dest.incr = SFP_ROWS, configured by _llk_math_eltwise_sfpu_init_) on both
 * SFPSTOREs so each 4-instruction replay copies 2 SFP passes (4 Dest rows) while hiding load-to-store
 * latency across LREG0/LREG1. When @p vector_mode is VectorMode::None (the default for callers whose
 * outer wrapper walks faces), copies one face; otherwise walks all faces selected by @p vector_mode
 * from a single 4-instruction replay load.
 */
template <
    DataFormat DATA_FORMAT,
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void copy_dest_value(
    const std::uint32_t dst_index_in,
    const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_unused,
    const VectorMode vector_mode = VectorMode::None) {
    constexpr std::uint32_t SFPMEM_MODE = _sfpu_sfpmem_type_<DATA_FORMAT>();
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    constexpr std::uint32_t ROW_STEP = ckernel::math::SFP_ROWS;
    const std::uint32_t off_src = dst_index_in * tile_stride;
    const std::uint32_t off_dst = dst_index_out * tile_stride;

    if constexpr (ITERATIONS % 2 == 0) {
        TTI_REPLAY(
            COPY_DEST_REPLAY_START,
            COPY_DEST_REPLAY_LEN,
            0 /*last*/,
            0 /*set_mutex*/,
            0 /*execute_while_loading*/,
            1 /*load_mode*/);
        TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_src);
        TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_src + ROW_STEP);
        TT_SFPSTORE(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_5, 0 /*done*/, off_dst);
        TT_SFPSTORE(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_5, 0 /*done*/, off_dst);

        if (vector_mode == VectorMode::None) {
#pragma GCC unroll 4
            for (int d = 0; d < ITERATIONS; d += 2) {
                TTI_REPLAY(
                    COPY_DEST_REPLAY_START,
                    COPY_DEST_REPLAY_LEN,
                    0 /*last*/,
                    0 /*set_mutex*/,
                    0 /*execute_while_loading*/,
                    0 /*load_mode*/);
            }
        } else {
            _llk_math_eltwise_sfpu_replay_faces_<
                ITERATIONS / 2,
                COPY_DEST_REPLAY_START,
                COPY_DEST_REPLAY_LEN,
                2 * ROW_STEP>(vector_mode);
        }
    } else {
        for (int d = 0; d < ITERATIONS; d++) {
            const std::uint32_t row = static_cast<std::uint32_t>(d) * ROW_STEP;
            TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_src + row);
            TT_SFPSTORE(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_dst + row);
        }
    }
}

template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
[[deprecated("Use copy_dest_value<DataFormat, APPROXIMATION_MODE, ITERATIONS> instead")]]
inline void copy_dest_value(
    const std::uint32_t dst_index_in,
    const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_unused,
    const VectorMode vector_mode = VectorMode::None) {
    copy_dest_value<DataFormat::Float32, APPROXIMATION_MODE, ITERATIONS, TILE_SHAPE>(
        dst_index_in, dst_index_out, dst_index_unused, vector_mode);
}

inline void copy_dest_value_init() {}

}  // namespace sfpu
}  // namespace ckernel
