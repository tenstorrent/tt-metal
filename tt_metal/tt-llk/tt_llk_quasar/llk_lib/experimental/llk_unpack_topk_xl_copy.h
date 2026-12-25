// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel_dest.h"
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
 * @brief Returns the THCON UNPACK_STRIDE_MASK_VAL encoding for negative infinity
 *        matching @p unpack_dst_format.
 */
inline std::uint32_t _llk_unpack_topk_xl_copy_neginf_mask_val_(const DataFormat unpack_dst_format)
{
    switch (unpack_dst_format)
    {
        case DataFormat::Float16_b:
            return 0xFF80FF80U;
        case DataFormat::Float16:
            return 0xFC00FC00U;
        case DataFormat::Tf32:
        case DataFormat::Float32:
        case DataFormat::Int32:
            return 0xFF800000U;
        default:
            LLK_ASSERT(false, "topk_xl_copy: unsupported unpack_dst_format for -inf stride masking");
            return 0xFF800000U;
    }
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
 * @brief Unpacks @p elements_this_tile (0..1024) 32-bit datums directly into math Dest (UNP_DEST),
 *        filling all inactive lanes [elements_this_tile .. 1023] with FP32 -inf (0xFF800000).
 *
 * Synchronizes with @_llk_math_topk_xl_copy_ over the MATH->UNPACK mailbox (carrying the absolute
 * 32x32 Dest tile index including the current bank offset) and semaphore::MATH_UNPACK.
 */
inline void _llk_unpack_topk_xl_copy_to_dest_(const std::uint32_t buf_desc_id, const std::uint32_t l1_tile_idx, const std::uint32_t elements_this_tile)
{
    constexpr std::uint32_t TILE_ELEMENTS   = TILE_R_DIM * TILE_C_DIM; // 1024
    constexpr std::uint32_t NEGINF_MASK_VAL = 0xFF800000U;

    const std::uint32_t abs_dest_tile_idx  = mailbox_read(ThreadId::MathThreadId);
    const std::uint32_t dest_tile_row_base = abs_dest_tile_idx << 6; // abs_dest_tile_idx * 64 rows
    _llk_sync_wait_<p_stall::STALL_SYNC | p_stall::STALL_UNPACK, p_stall::STALL_ON_ZERO>(trisc::semaphore::MATH_UNPACK);

    if (elements_this_tile == TILE_ELEMENTS)
    {
        // Fast path: full 1024-element tile via bank0 UNP_DEST MOP.
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_tile_idx);
        TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, abs_dest_tile_idx);
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }
    else if (elements_this_tile == 0)
    {
        // Zero-element tile: fill all 64 rows (4 faces x two 8-row stride groups) with -inf.
        // UNPACR_DEST_STRIDE addresses Dest via dst_y_cntr (ROW_SEL), not dst_tile_offset_idx.
        // Init already set VAL_SOURCE = 0, OFFSET_0 = 1, NO_WRITE = 0, COL_MASK = 0.
        TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);

        _llk_stall_cfg_on_<p_stall::UNPACK0>();
        cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, NEGINF_MASK_VAL);
        cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0xFFU);

        for (std::uint32_t row = 0; row < NUM_FACES * FACE_R_DIM; row += 8)
        {
            TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, dest_tile_row_base + row);
            TT_UNPACR_DEST_STRIDE(
                0 /*Src_Reg_Y_Cntr_Incr: reset to 0*/,
                0 /*L1_Tile_Idx_or_Tile_Idx_Inc*/,
                0 /*Tile_Idx_Inc*/,
                0 /*Row_Mask_Reg_Sel: ROW_MASK0*/,
                0 /*L1_16datums_Row_Index*/,
                buf_desc_id,
                0 /*SetDatValid*/);
        }

        _llk_stall_cfg_on_<p_stall::UNPACK0>();
        cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0U);
        cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, 0U);
    }
    else
    {
        // Partial tile (1 .. 1023):
        //  1) Unpack complete active faces via UNPACR_DEST_FACE (uses TILE_SEL = abs_dest_tile_idx).
        //  2) Unpack any partially active face and fill all trailing rows/faces with -inf via row-masked
        //     UNPACR_DEST_STRIDE (COL_MASK == 0, using absolute Dest row index dest_tile_row_base + row).
        //     Uses ROW_MASK0 for the partially-masked 8-row half and ROW_MASK1 = 0xFF for all full -inf
        //     8-row halves so at most ONE _llk_stall_cfg_on_<UNPACK0>() is needed before the trailing fill.
        //  3) When rem_cols != 0, overwrite lanes [rem_cols .. 15] of the single partial row with -inf
        //     via RISC MMIO Dest access (UNPACR_DEST_STRIDE with COL_MASK != 0 corrupts all 16 lanes
        //     of the masked row on Quasar 32-bit Dest).
        const std::uint32_t row_idx             = elements_this_tile >> 4;                 // 0 .. 63
        const std::uint32_t rem_cols            = elements_this_tile & 0xFU;               // 0 .. 15
        const std::uint32_t face                = row_idx >> 4;                            // 0 .. 3
        const std::uint32_t row_in_face         = row_idx & 0xFU;                          // 0 .. 15
        const std::uint32_t face_start          = face << 4;                               // 0, 16, 32, 48
        const std::uint32_t active_rows_in_face = row_in_face + (rem_cols != 0 ? 1U : 0U); // 0 .. 16
        const std::uint32_t full_faces          = face + (active_rows_in_face == FACE_R_DIM ? 1U : 0U);

        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_tile_idx);
        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
        TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, abs_dest_tile_idx);

        for (std::uint32_t f = 0; f < full_faces; ++f)
        {
            TT_UNPACR_DEST_FACE(f, f, 0, 0, buf_desc_id, 0 /*SetDatValid*/);
        }

        const bool has_partial_face   = active_rows_in_face != 0 && active_rows_in_face < FACE_R_DIM;
        const std::uint32_t fill_face = has_partial_face ? (face + 1) : full_faces;
        const bool did_stride         = has_partial_face || fill_face < NUM_FACES;

        if (did_stride)
        {
            if (has_partial_face && active_rows_in_face > 8)
            {
                // Top 8 rows of `face` are all active; ROW_MASK0 is already 0, so unpack them before stalling cfg.
                TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, dest_tile_row_base + face_start);
                TT_UNPACR_DEST_STRIDE(0, 0, 0, 0 /*ROW_MASK0 = 0*/, face_start, buf_desc_id, 0);
            }

            // Single cfg update for the entire partial + trailing -inf stride sequence:
            // ROW_MASK0 holds the one partially-masked 8-row half (when any); ROW_MASK1 = 0xFF fills full -inf halves.
            _llk_stall_cfg_on_<p_stall::UNPACK0>();
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, NEGINF_MASK_VAL);
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0xFFU);

            if (has_partial_face)
            {
                if (active_rows_in_face <= 8)
                {
                    const std::uint32_t top_mask = (active_rows_in_face < 8) ? ((0xFFU << active_rows_in_face) & 0xFFU) : 0U;
                    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, top_mask);

                    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, dest_tile_row_base + face_start);
                    TT_UNPACR_DEST_STRIDE(0, 0, 0, 0 /*ROW_MASK0*/, face_start, buf_desc_id, 0);

                    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, dest_tile_row_base + face_start + 8);
                    TT_UNPACR_DEST_STRIDE(0, 0, 0, 1 /*ROW_MASK1 = 0xFF*/, 0, buf_desc_id, 0);
                }
                else
                {
                    const std::uint32_t bot_mask = (0xFFU << (active_rows_in_face - 8)) & 0xFFU;
                    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, bot_mask);

                    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, dest_tile_row_base + face_start + 8);
                    TT_UNPACR_DEST_STRIDE(0, 0, 0, 0 /*ROW_MASK0*/, face_start + 8, buf_desc_id, 0);
                }
            }

            for (std::uint32_t f = fill_face; f < NUM_FACES; ++f)
            {
                const std::uint32_t f_start = f << 4;
                TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, dest_tile_row_base + f_start);
                TT_UNPACR_DEST_STRIDE(0, 0, 0, 1 /*ROW_MASK1 = 0xFF*/, 0, buf_desc_id, 0);
                TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, dest_tile_row_base + f_start + 8);
                TT_UNPACR_DEST_STRIDE(0, 0, 0, 1 /*ROW_MASK1 = 0xFF*/, 0, buf_desc_id, 0);
            }
        }

        if (rem_cols != 0)
        {
            // Both Float32 and Int32 UNP_DEST paths store 32-bit words in Dest with FP32 bit-swizzle
            // (no 2's-complement-to-sign-magnitude conversion), matching UNPACR_DEST_STRIDE's MASK_VAL.
            configure_dest_access<ThreadId::UnpackThreadId>(DataFormat::Float32, /*enable_swizzle=*/true);
            tensix_sync();
            bstatus_u busy {};
            busy.unpack = 1;
            wait_bstatus_low(busy.val);

            // Unpacker 0 is now idle: restore stride mask registers without an extra _llk_stall_cfg_on_.
            if (did_stride)
            {
                cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0U);
                cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0U);
                cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, 0U);
            }

            volatile std::uint32_t* dest_row = reinterpret_cast<volatile std::uint32_t*>(RISCV_DEST_START_ADDR) + ((dest_tile_row_base + row_idx) << 4);
            for (std::uint32_t col = rem_cols; col < FACE_C_DIM; ++col)
            {
                dest_row[col] = NEGINF_MASK_VAL;
            }
            // Read back the last written lane to ensure all MMIO stores have committed to Dest
            // before SEMGET hands Dest back to Math.
            volatile std::uint32_t commit_barrier = dest_row[FACE_C_DIM - 1];
            (void)commit_barrier;
            _llk_sync_get_(trisc::semaphore::MATH_UNPACK);
            return;
        }

        if (did_stride)
        {
            // Restore stride mask registers so subsequent ops see clean state.
            _llk_stall_cfg_on_<p_stall::UNPACK0>();
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0U);
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0U);
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, 0U);
        }
    }

    TTI_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::UNPACK0);
    _llk_sync_get_(trisc::semaphore::MATH_UNPACK);
}

/**
 * @brief Initializes Unpacker 0 (and SrcB zeroing when EN_32BIT_DEST on the SrcA path) for
 *        TopK-XL partial-tile copy.
 *
 * Programs the bank0 MOP for the fast full-tile (1024-element) path (UNP_DEST for Float32/Int32,
 * UNP_A for 16-bit/TF32 formats) and clears transpose and stale strided-unpack mask state.
 *
 * @tparam EN_32BIT_DEST: True when math Dest is in 32-bit mode.
 * @param buf_desc_id: Fixed Unpacker 0 buffer descriptor id (e.g. ckernel::trisc::BFD_ID_UNP0).
 * @param unpack_dst_format: Unpacker output format (selects UNP_DEST for Float32/Int32 vs SrcA).
 */
template <bool EN_32BIT_DEST>
inline void _llk_unpack_topk_xl_copy_init_(const std::uint32_t buf_desc_id, const DataFormat unpack_dst_format = DataFormat::Float16_b)
{
    // Clear transpose and any stale strided-unpack mask state from prior ops.
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG0_UNPACK_STRIDE_COL_MASK_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_VAL_SOURCE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG2_UNPACK_STRIDE_OFFSET_0_RMW, 1);

    // Program bank0 MOP for the common full-tile (1024-element) path.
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
 * @brief Unpacks @p elements_this_tile (0..1024) linear datums of a 32x32 tile into SrcA (for
 *        16-bit/TF32 formats) or directly into math Dest (for Float32/Int32), padding all inactive
 *        lanes [elements_this_tile .. 1023] with -inf.
 *
 * When @p elements_this_tile == 0, no active L1 tile data is copied; all 1024 lanes are filled with
 * -inf. For 32-bit formats, the destination tile index is received from @_llk_math_topk_xl_copy_
 * over the MATH->UNPACK mailbox and synchronized via semaphore::MATH_UNPACK.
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
        _llk_unpack_topk_xl_copy_to_dest_(buf_desc_id, l1_tile_idx, elements_this_tile);
        return;
    }

    // Fast path: full 1024-element tile via bank0 MOP.
    if (elements_this_tile == TILE_ELEMENTS)
    {
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_tile_idx);
        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Zero-element path: do not read L1 source tile; clear SrcA directly to -inf and set dvalid.
    if (elements_this_tile == 0)
    {
        TTI_UNPACR_NOP(p_unpacr::UNP_A, 1 /*Set_Dvalid*/, p_unpacr::UNP_STALL_UNP_WR, 0 /*clear curr bank*/, p_unpacr::UNP_CLRSRC_NEGINF, p_unpacr::UNP_CLRSRC);
        _llk_unpack_topk_xl_copy_clear_srcb_<EN_32BIT_DEST>(buf_desc_id);
        return;
    }

    // Partial tile (1 .. 1023): pre-fill SrcA write bank with -inf before overwriting active lanes.
    TTI_UNPACR_NOP(p_unpacr::UNP_A, 0 /*Set_Dvalid*/, p_unpacr::UNP_STALL_UNP_WR, 0 /*clear curr bank*/, p_unpacr::UNP_CLRSRC_NEGINF, p_unpacr::UNP_CLRSRC);

    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_tile_idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);

    const std::uint32_t row_idx  = elements_this_tile >> 4;   // 0 .. 63 (16-datum rows)
    const std::uint32_t rem_cols = elements_this_tile & 0xFU; // 0 .. 15

    if (rem_cols == 0)
    {
        // Exact multiple of 16 datums (includes K = 512 -> 2 full faces).
        const std::uint32_t full_faces = row_idx >> 4;
        const std::uint32_t full_rows  = row_idx & 0xFU;

        for (std::uint32_t f = 0; f < full_faces; ++f)
        {
            const std::uint32_t set_dvalid = (full_rows == 0 && f + 1 == full_faces) ? 1U : 0U;
            TT_UNPACR0_FACE(f, f, 0, 0, buf_desc_id, set_dvalid);
        }
        for (std::uint32_t r = 0; r < full_rows; ++r)
        {
            const std::uint32_t set_dvalid = (r + 1 == full_rows) ? 1U : 0U;
            TT_UNPACR0_ROW(r, r, full_faces, full_faces, 0, 0, buf_desc_id, set_dvalid);
        }
    }
    else
    {
        // Sub-row tail: rows [0 .. row_idx - 1] are fully active, row_idx has cols [0 .. rem_cols - 1]
        // active and [rem_cols .. 15] masked to -inf, and rows [row_idx + 1 .. 63] remain -inf.
        //
        // UNPACR0_STRIDE operates within a single 16-row face (its within-face row counter does not
        // advance into the next face), so every 8-row stride group is kept strictly inside `face`.
        const std::uint32_t col_mask        = (0xFFFFU << rem_cols) & 0xFFFFU;
        const std::uint32_t neginf_mask_val = _llk_unpack_topk_xl_copy_neginf_mask_val_(unpack_dst_format);
        const std::uint32_t face            = row_idx >> 4;   // 0 .. 3
        const std::uint32_t row_in_face     = row_idx & 0xFU; // 0 .. 15
        const std::uint32_t face_start      = face << 4;      // 0, 16, 32, 48

        for (std::uint32_t f = 0; f < face; ++f)
        {
            TT_UNPACR0_FACE(f, f, 0, 0, buf_desc_id, 0 /*SetDatValid*/);
        }

        if (row_in_face >= 7)
        {
            // Place the partial row at slot 7 of an 8-row UNPACR0_STRIDE group within `face`:
            // rows [base_in_face .. row_in_face] = [row_in_face - 7 .. row_in_face] <= 15.
            const std::uint32_t base_in_face = row_in_face - 7;
            const std::uint32_t base         = face_start + base_in_face;

            for (std::uint32_t r = 0; r < base_in_face; ++r)
            {
                TT_UNPACR0_ROW(r, r, face, face, 0, 0, buf_desc_id, 0 /*SetDatValid*/);
            }

            _llk_stall_cfg_on_<p_stall::UNPACK0>();
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, neginf_mask_val);
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0x80U);
            cfg_rmw(THCON_UNPACKER0_REG0_UNPACK_STRIDE_COL_MASK_RMW, col_mask);

            TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, base);
            TT_UNPACR0_STRIDE(
                0 /*Src_Reg_Y_Cntr_Incr: reset to 0*/,
                0 /*L1_Tile_Idx_or_Tile_Idx_Inc*/,
                0 /*Tile_Idx_Inc*/,
                0 /*Row_Mask_Reg_Sel: ROW_MASK0*/,
                base /*L1_16datums_Row_Index*/,
                buf_desc_id,
                1 /*SetDatValid*/);
        }
        else
        {
            // row_in_face in 0..6: first UNPACR0_STRIDE unpacks rows [0 .. 7] of `face` with
            // `row_in_face` column-masked to -inf (temporarily writes rows [row_in_face + 1 .. 7]);
            // second UNPACR0_STRIDE overwrites rows [row_in_face + 1 .. row_in_face + 8] of `face`
            // (max row 14 <= 15) with -inf (row_mask = 0xFF, col_mask = 0 -> all 16 cols masked).
            _llk_stall_cfg_on_<p_stall::UNPACK0>();
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, neginf_mask_val);
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 1U << row_in_face);
            cfg_rmw(THCON_UNPACKER0_REG0_UNPACK_STRIDE_COL_MASK_RMW, col_mask);

            TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, face_start);
            TT_UNPACR0_STRIDE(
                0 /*Src_Reg_Y_Cntr_Incr: reset to 0*/,
                0 /*L1_Tile_Idx_or_Tile_Idx_Inc*/,
                0 /*Tile_Idx_Inc*/,
                0 /*Row_Mask_Reg_Sel: ROW_MASK0*/,
                face_start /*L1_16datums_Row_Index*/,
                buf_desc_id,
                0 /*SetDatValid*/);

            _llk_stall_cfg_on_<p_stall::UNPACK0>();
            cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0xFFU);
            cfg_rmw(THCON_UNPACKER0_REG0_UNPACK_STRIDE_COL_MASK_RMW, 0U);

            TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::ROW_SEL, p_unpacr::UNP_A, face_start + row_in_face + 1);
            TT_UNPACR0_STRIDE(
                0 /*Src_Reg_Y_Cntr_Incr: reset to 0*/,
                0 /*L1_Tile_Idx_or_Tile_Idx_Inc*/,
                0 /*Tile_Idx_Inc*/,
                0 /*Row_Mask_Reg_Sel: ROW_MASK0*/,
                0 /*L1_16datums_Row_Index*/,
                buf_desc_id,
                1 /*SetDatValid*/);
        }

        // Restore stride mask registers so subsequent ops (e.g. tilize, strided reduce) see clean state.
        _llk_stall_cfg_on_<p_stall::UNPACK0>();
        cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK0_RMW, 0U);
        cfg_rmw(THCON_UNPACKER0_REG0_UNPACK_STRIDE_COL_MASK_RMW, 0U);
        cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_MASK_VAL_RMW, 0U);
    }

    _llk_unpack_topk_xl_copy_clear_srcb_<EN_32BIT_DEST>(buf_desc_id);
}

} // namespace ckernel
