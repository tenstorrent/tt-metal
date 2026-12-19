// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

// 6-instruction recorded body: 3 loads (false, cond, true) + SFPSETCC + SFPENCC + SFPSTORE.
constexpr std::uint32_t WHERE_REPLAY_START = 0;
constexpr std::uint32_t WHERE_REPLAY_LEN   = 6;

/**
 * @brief Per-lane ternary select: @c out = (cond == 0) ? false_val : true_val.
 *
 * The body is six instructions recorded once with @c REPLAY and replayed per
 * row pair: SFPLOAD false, SFPLOAD cond, SFPSETCC (cond != 0), SFPLOAD true
 * (CC-masked, so it only overwrites the cond!=0 lanes), SFPENCC, SFPSTORE.
 * The store uses ADDR_MOD_6 (dest.incr = 2), programmed by
 * @c _llk_math_eltwise_ternary_sfpu_init_ for @c SfpuType::where.
 *
 * @tparam FMT               Math-side DataFormat, values = <Float16/Float16_b/Float32/Tf32/MxFp8R/MxFp8P/Int32>.
 *         @c DataFormat::Int32 selects @c sfpmem::INT32 for every SFPLOAD/SFPSTORE; the float and MX formats
 *         select @c sfpmem::DEFAULT (see @c trisc::sfpu_dest_sfpmem_mode). The 8/16-bit integer formats are
 *         rejected at compile time.
 * @tparam APPROXIMATION_MODE Unused for @c where; kept for API parity with
 *         other SFPU kernels.
 * @tparam ITERATIONS         SFPU row-pair count per face; must be 8 (the
 *         16-row face, static-asserted by the replay helper). Section base
 *         setup is owned by @c _llk_math_eltwise_ternary_sfpu_params_; the
 *         faces are walked here, so the body is recorded once per call.
 * @tparam TILE_SHAPE         Destination tile shape used to calculate operand
 *         offsets and the faces of a tile; the default is the stride the last
 *         math init recorded.
 *
 * @param dst_index_in0 DEST tile index holding the condition operand.
 * @param dst_index_in1 DEST tile index holding the true-branch operand.
 * @param dst_index_in2 DEST tile index holding the false-branch operand.
 * @param dst_index_out DEST tile index that receives the per-lane result.
 * @param vector_mode   Faces to process (RC, R, C, or one face).
 */
template <
    DataFormat FMT,
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Recorded>
inline void calculate_where(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_in2,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode) {
    static_assert(
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
            FMT == DataFormat::Tf32 || FMT == DataFormat::MxFp8R || FMT == DataFormat::MxFp8P ||
            FMT == DataFormat::Int32,
        "Unsupported DataFormat for calculate_where().");

    constexpr std::uint32_t SFPMEM_MODE = trisc::sfpu_dest_sfpmem_mode<FMT>();

    // Raw SFPU row addressing (Dest rows), as in calculate_binary_max_min: the per-group stride comes from
    // ADDR_MOD_6 (dest.incr = 2) on the SFPSTORE, programmed by _llk_math_eltwise_ternary_sfpu_init_.
    const std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t off_cond = dst_index_in0 * tile_stride;
    const std::uint32_t off_true = dst_index_in1 * tile_stride;
    const std::uint32_t off_false = dst_index_in2 * tile_stride;
    const std::uint32_t off_out = dst_index_out * tile_stride;

    // 6-slot body recorded once per call and replayed per row pair. SFPLOAD is CC-predicated, so the false
    // operand is loaded before SFPSETCC (otherwise cond==0 lanes would never receive it).
    TTI_REPLAY(WHERE_REPLAY_START, WHERE_REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, off_false);
    TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, off_cond);
    TTI_SFPSETCC(0 /* imm12 */, p_sfpu::LREG0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, off_true);  // CC-masked
    TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: clear CC */);
    TT_SFPSTORE(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_6, 0 /* done */, off_out);

    _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS, WHERE_REPLAY_START, WHERE_REPLAY_LEN, TILE_SHAPE>(vector_mode);
}

}  // namespace sfpu
}  // namespace ckernel
