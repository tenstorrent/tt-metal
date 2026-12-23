// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <utility>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "llk_sfpu/ckernel_sfpu_relu.h"
#include "llk_sfpu/ckernel_sfpu_sqrt.h"
#include "llk_sfpu/ckernel_sfpu_typecast_fp16b_uint16.h"
#include "llk_sfpu/ckernel_sfpu_typecast_fp32_to_uint16.h"
#include "llk_sfpu/ckernel_sfpu_typecast_int32_fp16b.h"
#include "llk_sfpu/ckernel_sfpu_typecast_int32_fp32.h"
#include "llk_sfpu/ckernel_sfpu_typecast_uint16_fp32.h"
#include "sfpi.h"

namespace ckernel
{
using namespace ckernel::math;
using namespace ckernel::trisc;

/**
 * @brief Programs SFPU addrmods
 */
inline void _sfpu_configure_addrmod_()
{
    // NOTE: this kernel is typically used in conjunction with
    // A2D, which is using ADDR_MOD_0 and ADDR_MOD_1, so use one
    // that doesn't conflict!

    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_7);
}

/**
 * @brief Number of whole 16-row faces in one Dest tile slot: 4 for a 32x32 tile, 2 for 16x32 or 32x16, 1 for a 16-row
 *        slot.
 *
 * It is 0 for a slot shorter than one face. Only a recorded stride gives such a slot: the 8-row slot of a one-face
 * tile of 8 rows or fewer. The face walkers still run one face on it, see @ref SfpuFaceWalk.
 *
 * @tparam TILE_SHAPE: Destination tile shape; DstTileShape::Recorded reads the stride the last math init recorded.
 * @return Whole faces in the slot.
 */
template <trisc::DstTileShape TILE_SHAPE>
constexpr std::uint32_t _sfpu_dst_tile_faces_()
{
    return (1U << trisc::get_dest_tile_size_log2(TILE_SHAPE)) / FACE_R_DIM;
}

/**
 * @brief Sets up starting index of SFPU, Stalls till all FPU operations are done
 * @tparam TILE_SHAPE: Destination tile shape used to calculate the write address. The default, DstTileShape::Recorded,
 *         is the stride the last math init recorded, so the index names the tile a datacopy or FPU op put there.
 * @param tile_index: Use to index to a tile in Destination register
 */
template <trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Recorded>
inline void _llk_math_sfpu_start_(const std::uint32_t tile_index)
{
    LLK_ASSERT(
        _sfpu_dst_tile_faces_<TILE_SHAPE>() != 0,
        "the SFPU walks whole 16-row faces: on a Dest tile slot shorter than one face it also covers the rows after the tile");
    _set_dst_write_addr_<TILE_SHAPE>(tile_index);
    TTI_STALLWAIT(p_stall::STALL_SFPU, 0, 0, p_stall::MATH);
}

/**
 * @brief Resets dest counter to 0
 */
inline void _llk_math_sfpu_done_()
{
    _reset_counters_<p_setrwc::SET_D>();
}

/**
 * @brief Clear SrcS valids
 * @tparam SRCS_RD_DONE: Whether the source reg S read is done
 * @tparam SRCS_WR_DONE: Whether the source reg S write is done
 */
template <bool SRCS_RD_DONE, bool SRCS_WR_DONE>
inline void _llk_math_sfpu_srcs_clear_vlds_()
{
    TTI_SFPNOP(SRCS_WR_DONE, SRCS_RD_DONE, 0);
}

/**
 * @brief Increments dest counter by a face (16x16 default)
 */
inline void _llk_math_sfpu_inc_dst_face_addr_()
{
    _inc_dst_addr_<16>();
}

/**
 * @brief Initialization for SFPU operations
 */
inline void _llk_math_sfpu_init_()
{
    _init_sfpu_config_reg_();
    _sfpu_configure_addrmod_();
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

} // namespace ckernel
