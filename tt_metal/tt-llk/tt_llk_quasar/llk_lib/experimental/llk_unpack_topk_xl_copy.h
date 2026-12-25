// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel_trisc_common.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_sync.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "llk_unpack_unary_operand_to_dest.h"

namespace ckernel
{

/**
 * @brief Returns true when @p unpack_dst_format is a 32-bit Dest-only format (Float32 or Int32)
 *        that must unpack directly into Dest via UNP_DEST rather than through SrcA.
 */
inline constexpr bool _llk_unpack_topk_xl_copy_is_32bit_format_(const DataFormat unpack_dst_format)
{
    return unpack_dst_format == DataFormat::Float32 || unpack_dst_format == DataFormat::Int32;
}

/**
 * @brief Emits the SrcB retag + zero-clear + dvalid sequence required by 32-bit Dest ELWADD datacopy.
 */
template <bool EN_32BIT_DEST>
inline void _llk_unpack_topk_xl_copy_clear_srcb_(const std::uint32_t buf_desc_id)
{
    if constexpr (EN_32BIT_DEST)
    {
        TT_INSN(retag_insn_for_cleared_srcb(buf_desc_id));
        TT_INSN(nop_insn_for_unused_unpacker_engine<p_unpacr::UNP_A>());
    }
}

/**
 * @brief Unpacks a 32-bit tile directly into math Dest (UNP_DEST).
 *
 * When @p elements_this_tile == 0, returns immediately without reading L1 or touching Dest
 * (@_llk_math_topk_xl_copy_ fills Dest directly with FP32 -inf via SFPU).
 *
 * For active partial tiles (1..1023), the producer (reader) pads the contiguous tail
 * [elements_this_tile .. 1023] in L1 with -inf before pushing to the DFB/CB, allowing this path
 * to run the ordinary full-tile UNP_DEST MOP (faster on Tensix than strided-unpack masking and
 * requiring no UNPACR_DEST_STRIDE support).
 *
 * Synchronizes with @_llk_math_topk_xl_copy_ over the MATH->UNPACK mailbox (carrying the absolute
 * 32x32 Dest tile index including the current bank offset) and semaphore::MATH_UNPACK.
 */
inline void _llk_unpack_topk_xl_copy_to_dest_(const std::uint32_t l1_tile_idx, const std::uint32_t elements_this_tile)
{
    if (elements_this_tile == 0)
    {
        // Zero-element tile: do not read L1; math fills Dest[dst_index] directly with -inf via SFPU.
        return;
    }

    const std::uint32_t abs_dest_tile_idx = mailbox_read(ThreadId::MathThreadId);
    _llk_sync_wait_<p_stall::STALL_SYNC | p_stall::STALL_UNPACK, p_stall::STALL_ON_ZERO>(trisc::semaphore::MATH_UNPACK);

    // Active tile (1..1024): producer has -inf-padded [elements_this_tile .. 1023] in L1.
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_tile_idx);
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, abs_dest_tile_idx);
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

    TTI_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::UNPACK0);
    _llk_sync_get_(trisc::semaphore::MATH_UNPACK);
}

/**
 * @brief Initializes Unpacker 0 (and SrcB zeroing when EN_32BIT_DEST on the SrcA path) for
 *        TopK-XL copy.
 *
 * Programs the bank0 MOP for the full-tile copy path (UNP_DEST for Float32/Int32, UNP_A for
 * 16-bit/TF32 formats) and clears transpose state.
 *
 * @tparam EN_32BIT_DEST: True when math Dest is in 32-bit mode.
 * @param buf_desc_id: Fixed Unpacker 0 buffer descriptor id (e.g. ckernel::trisc::BFD_ID_UNP0).
 * @param unpack_dst_format: Unpacker output format (selects UNP_DEST for Float32/Int32 vs SrcA).
 */
template <bool EN_32BIT_DEST>
inline void _llk_unpack_topk_xl_copy_init_(const std::uint32_t buf_desc_id, const DataFormat unpack_dst_format = DataFormat::Float16_b)
{
    // Clear transpose state from prior ops.
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);

    // Program bank0 MOP for the full-tile copy path.
    if (_llk_unpack_topk_xl_copy_is_32bit_format_(unpack_dst_format))
    {
        LLK_ASSERT(EN_32BIT_DEST, "topk_xl_copy: 32-bit unpack-to-dest requires 32-bit Dest");
        _llk_unpack_unary_operand_to_dest_mop_config_(buf_desc_id, DEFAULT_TENSOR_SHAPE);
    }
    else
    {
        _llk_unpack_unary_operand_mop_config_<p_unpacr::UNP_A, EN_32BIT_DEST>(buf_desc_id, 1 /*num_tiles*/);
    }
}

/**
 * @brief Unpacks a 32x32 tile into SrcA (for 16-bit/TF32 formats) or directly into math Dest
 *        (for Float32/Int32), or clears all 1024 lanes to -inf without reading L1 when
 *        @p elements_this_tile == 0.
 *
 * For active partial tiles (1..1023), the producer (reader) pads the contiguous tail
 * [elements_this_tile .. 1023] in L1 with -inf before pushing to the DFB/CB, and this function
 * runs the ordinary full-tile unpack MOP. For 32-bit formats, the destination tile index is
 * received from @_llk_math_topk_xl_copy_ over the MATH->UNPACK mailbox and synchronized via
 * semaphore::MATH_UNPACK.
 *
 * @tparam EN_32BIT_DEST: True when math Dest is in 32-bit mode.
 * @param buf_desc_id: Buffer descriptor id programmed by _llk_unpack_topk_xl_copy_init_.
 * @param l1_tile_idx: L1 tile index within the buffer descriptor.
 * @param elements_this_tile: Number of active datums in this tile (0 .. 1024).
 * @param unpack_dst_format: Unpacker output data format.
 */
template <bool EN_32BIT_DEST>
inline void _llk_unpack_topk_xl_copy_(
    const std::uint32_t buf_desc_id,
    const std::uint32_t l1_tile_idx,
    const std::uint32_t elements_this_tile,
    const DataFormat unpack_dst_format = DataFormat::Float16_b)
{
    constexpr std::uint32_t TILE_ELEMENTS = TILE_R_DIM * TILE_C_DIM; // 1024

    LLK_ASSERT(elements_this_tile <= TILE_ELEMENTS, "topk_xl_copy: elements_this_tile exceeds 1024");

    if (_llk_unpack_topk_xl_copy_is_32bit_format_(unpack_dst_format))
    {
        LLK_ASSERT(EN_32BIT_DEST, "topk_xl_copy: 32-bit unpack-to-dest requires 32-bit Dest");
        _llk_unpack_topk_xl_copy_to_dest_(l1_tile_idx, elements_this_tile);
        return;
    }

    // Zero-element path: do not read L1 source tile; clear SrcA directly to -inf and set dvalid.
    if (elements_this_tile == 0)
    {
        TTI_UNPACR_NOP(p_unpacr::UNP_A, 1 /*Set_Dvalid*/, p_unpacr::UNP_STALL_UNP_WR, 0 /*clear curr bank*/, p_unpacr::UNP_CLRSRC_NEGINF, p_unpacr::UNP_CLRSRC);
        _llk_unpack_topk_xl_copy_clear_srcb_<EN_32BIT_DEST>(buf_desc_id);
        return;
    }

    // Active tile (1..1024): producer has -inf-padded [elements_this_tile .. 1023] in L1.
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_tile_idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

} // namespace ckernel
