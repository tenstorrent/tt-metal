// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_sync.h"

namespace ckernel
{

/**
 * @brief Returns true when @p dst_format is a 32-bit Dest-only format (Float32 or Int32)
 *        unpacked directly into Dest via UNP_DEST.
 */
inline constexpr bool _llk_math_topk_xl_copy_is_32bit_format_(const DataFormat dst_format)
{
    return dst_format == DataFormat::Float32 || dst_format == DataFormat::Int32;
}

/**
 * @brief Fills all 1024 32-bit lanes of Dest[dst_index] with FP32 -inf (0xFF800000) via SFPU.
 *
 * Uses ADDR_MOD_0 (programmed with dest.incr = SFP_ROWS in _llk_math_topk_xl_copy_init_) and
 * LREG0, leaving TopK-XL SFPU state (ADDR_MOD_6/7, replay buffer, and programmable LREG12-14)
 * untouched.
 */
inline void _llk_math_topk_xl_copy_fill_32bit_neginf_(const std::uint32_t dst_index, const DataFormat dst_format)
{
    constexpr std::uint32_t TILE_SFPU_STORES = (TILE_R_DIM * TILE_C_DIM) / (FACE_C_DIM * ckernel::math::SFP_ROWS); // 1024 / 32 = 32
    constexpr std::uint32_t SFPLOADI_LOWER   = 10;                                                                 // sfpi::SFPLOADI_MOD0_LOWER
    constexpr std::uint32_t SFPLOADI_UPPER   = 8;                                                                  // sfpi::SFPLOADI_MOD0_UPPER

    ckernel::math::_set_dst_write_addr_<trisc::DstTileShape::Tile32x32>(dst_index);
    ckernel::math::_reset_counters_<p_setrwc::SET_D>();
    TTI_STALLWAIT(p_stall::STALL_SFPU, 0, 0, p_stall::MATH);
    TTI_SFPLOADI(p_sfpu::LREG0, SFPLOADI_LOWER, 0x0000);
    TTI_SFPLOADI(p_sfpu::LREG0, SFPLOADI_UPPER, 0xFF80);
    if (dst_format == DataFormat::Int32)
    {
#pragma GCC unroll 8
        for (std::uint32_t i = 0; i < TILE_SFPU_STORES; ++i)
        {
            TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_0, 0 /*done*/, 0 /*dest_reg_addr*/);
        }
    }
    else
    {
#pragma GCC unroll 8
        for (std::uint32_t i = 0; i < TILE_SFPU_STORES; ++i)
        {
            TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::FP32, ADDR_MOD_0, 0 /*done*/, 0 /*dest_reg_addr*/);
        }
    }
    ckernel::math::_reset_counters_<p_setrwc::SET_D>();
}

/**
 * @brief Initializes the math FPU A2D datacopy MOP for TopK-XL copy.
 *
 * For 16-bit/TF32 formats (SrcA path), uses ADDR_MOD_0/1 and MOP bank0, leaving TopK-XL SFPU state
 * (ADDR_MOD_6/7, replay buffer, and LREGs) untouched, and restores AluCfgType::DEFAULT because
 * TopK-XL SFPU phases program AluCfgType::MOV_OPS_EXPLICIT_FORMAT for face transposes.
 *
 * For 32-bit formats (Float32/Int32), Unpacker 0 writes active tiles directly into Dest via
 * UNP_DEST; math programs only ADDR_MOD_0 (dest.incr = SFP_ROWS) for zero-element SFPU -inf fills.
 *
 * @tparam EN_32BIT_DEST: True when math Dest is in 32-bit mode (uses ELWADD on SrcA + zeroed SrcB
 *                        for SrcA formats; required for 32-bit unpack-to-dest formats).
 * @param dst_format: Unpacker output data format.
 */
template <bool EN_32BIT_DEST>
inline void _llk_math_topk_xl_copy_init_(const DataFormat dst_format)
{
    if (_llk_math_topk_xl_copy_is_32bit_format_(dst_format))
    {
        LLK_ASSERT(EN_32BIT_DEST, "topk_xl_copy: 32-bit unpack-to-dest requires 32-bit Dest");
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = ckernel::math::SFP_ROWS},
        }
            .set(ADDR_MOD_0);
        return;
    }

    _configure_alu_cfg_<AluCfgType::DEFAULT, EN_32BIT_DEST>(dst_format, dst_format);
    _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, EN_32BIT_DEST>(DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
}

/**
 * @brief Copies one 32x32 tile into Dest[dst_index] with -inf padding on inactive lanes.
 *
 * For 16-bit/TF32 formats, ensures AluCfgType::DEFAULT is active (software-cached no-op when
 * already programmed, automatically restoring DEFAULT after a TopK-XL SFPU phase) and copies
 * SrcA -> Dest[dst_index].
 *
 * For 32-bit formats (Float32/Int32):
 *   * When @p elements_this_tile == 0, fills Dest[dst_index] directly with FP32 -inf via SFPU
 *     without involving Unpacker 0 or reading L1.
 *   * When @p elements_this_tile > 0, lends Dest to Unpacker 0 for this tile by sending the
 *     absolute 32x32 Dest tile index over the MATH->UNPACK mailbox, draining MATH/SFPU, posting
 *     semaphore::MATH_UNPACK, and waiting for Unpacker 0 to finish and release the semaphore.
 *
 * @tparam EN_32BIT_DEST: True when math Dest is in 32-bit mode.
 * @param dst_index: Destination tile index in the current Dest section.
 * @param dst_format: Unpacker output data format.
 * @param elements_this_tile: Number of active elements in this tile (0 .. 1024).
 */
template <bool EN_32BIT_DEST>
inline void _llk_math_topk_xl_copy_(const std::uint32_t dst_index, const DataFormat dst_format, const std::uint32_t elements_this_tile)
{
    if (_llk_math_topk_xl_copy_is_32bit_format_(dst_format))
    {
        LLK_ASSERT(EN_32BIT_DEST, "topk_xl_copy: 32-bit unpack-to-dest requires 32-bit Dest");
        if (elements_this_tile == 0)
        {
            _llk_math_topk_xl_copy_fill_32bit_neginf_(dst_index, dst_format);
            return;
        }
        const std::uint32_t abs_dest_tile_idx = (trisc::_get_dest_buffer_base_() >> trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32)) + dst_index;
        mailbox_write(ThreadId::UnpackThreadId, abs_dest_tile_idx);
        TTI_STALLWAIT(p_stall::STALL_SYNC, 0, p_stall::MATH, p_stall::WAIT_SFPU);
        _llk_sync_post_(trisc::semaphore::MATH_UNPACK);
        _llk_sync_wait_<p_stall::STALL_SYNC | p_stall::STALL_MATH | p_stall::STALL_SFPU, p_stall::STALL_ON_MAX>(trisc::semaphore::MATH_UNPACK);
        return;
    }

    _configure_alu_cfg_<AluCfgType::DEFAULT, EN_32BIT_DEST>(dst_format, dst_format);
    _llk_math_eltwise_unary_datacopy_(dst_index);
}

} // namespace ckernel
