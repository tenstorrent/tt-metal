// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

using namespace ckernel;

// local function declarations
inline void eltwise_unary_configure_addrmod(const std::uint32_t dst_format);

// MOVB2D keeps the -0.0 and NaN that ELWADD's 0 + x loses; ELWADD stays for FP32 Dst, acc_to_dest and 8-bit
// integers. COL takes MOVB2D only with exact_col_bcast: it moves 4 rows per op against ELWADD's 8.
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en, bool acc_to_dest, bool exact_col_bcast>
inline bool eltwise_unary_b2d_uses_movb2d(const std::uint32_t dst_format)
{
    const bool int8 = (dst_format == to_underlying(DataFormat::UInt8)) || (dst_format == to_underlying(DataFormat::Int8));
    return (dst_format == to_underlying(DataFormat::UInt16)) ||
           (!is_fp32_dest_acc_en && !acc_to_dest && !int8 && (bcast_type == BroadcastType::SCALAR || (bcast_type == BroadcastType::COL && exact_col_bcast)));
}

// WH MOVB2D takes its exponent width from SrcA, so SrcA must hold the broadcast operand's format, not TF32.
inline bool eltwise_unary_movb2d_srca_format_ok(const std::uint32_t dst_format)
{
    return dst_format == to_underlying(DataFormat::UInt16) || math::src_zero_flag_srca_fmt == math::src_zero_flag_fmt_untracked ||
           (masked_data_format(math::src_zero_flag_srca_fmt) != to_underlying(DataFormat::Tf32) &&
            IS_A_FORMAT(math::src_zero_flag_srca_fmt) == IS_A_FORMAT(dst_format));
}

// An A2D copy into an FP32 Dst moves with MOVA2D when SrcA holds an 8-bit-exponent float. With SrcA read as TF32
// (ALU_FORMAT_SPEC_REG_SrcA_override, set around the copy) MOVA2D writes each datum to Dst32b bit for bit, so -0.0,
// NaN and subnormals survive, which an ELWADD (0 + x) would turn into +0.0, inf and 0. FP16 keeps ELWADD: its 5-bit
// exponent does not read as TF32.
inline bool eltwise_unary_a2d_fp32_uses_mova2d(const std::uint32_t dst_format)
{
    if (dst_format == 255) // unset; it masks to Bfp2_b
    {
        return false;
    }
    const std::uint32_t fmt = masked_data_format(dst_format);
    return fmt == to_underlying(DataFormat::Float16_b) || fmt == to_underlying(DataFormat::Tf32) || fmt == to_underlying(DataFormat::Float32) ||
           fmt == to_underlying(DataFormat::Bfp8_b) || fmt == to_underlying(DataFormat::Bfp4_b) || fmt == to_underlying(DataFormat::Bfp2_b);
}

// Whether the A2D MOP last programmed by eltwise_unary_configure_mop moves with MOVA2D into an FP32 Dst. The copy
// keys the SrcA TF32 override off this record, so it always matches the MOP that runs.
static bool a2d_mop_is_fp32_mova2d = false;

/**
 * @brief Copy a tile into the destination register, optionally broadcasting source B.
 *
 * For the unpack-to-dest path with 32-bit data, applies the hi16/lo16 broadcast workarounds (Issue #449);
 * otherwise runs the preconfigured datacopy MOP. When that MOP is the A2D MOVA2D into an FP32 Dst (see
 * eltwise_unary_a2d_fp32_uses_mova2d), the copy reads SrcA as TF32 through ALU_FORMAT_SPEC_REG_SrcA_override: it
 * drains MATH (STALLWAIT), sets the override, runs the MOP, drains again and restores the no-override baseline.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam unpack_to_dest: Unpack writes directly to dest (vs. via source registers).
 * @tparam acc_to_dest: Accumulate a B2D broadcast into dest instead of overwriting it; must match the init.
 * @param dst_index: Tile index into the destination register.
 * @param src_format: Source data format (DataFormat enum underlying value).
 * @param dst_format: Destination data format (DataFormat enum underlying value).
 * @param tensor_shape: Tile geometry. Only validated, not otherwise used. @ref ckernel::DEFAULT_TENSOR_SHAPE is always
 *        valid.
 * @note Call @ref _llk_math_eltwise_unary_datacopy_init_ with matching template args before this function, and
 *       @ref _llk_math_eltwise_unary_datacopy_uninit_ after it to restore modified state. dst_format must be the
 *       format the init was given.
 * @note On the unpack thread, @ref _llk_unpack_A_ must feed the tile into SrcA/SrcB (or dest for unpack-to-dest),
 *       with the same acc_to_dest.
 */
template <
    DataCopyType type,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest            = false,
    bool acc_to_dest               = false>
inline void _llk_math_eltwise_unary_datacopy_(
    const std::uint32_t dst_index,
    const std::uint32_t src_format,
    const std::uint32_t dst_format,
    [[maybe_unused]] const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    static_assert(!acc_to_dest || (type == DataCopyType::B2D && src_b_bcast_type != BroadcastType::NONE), "acc_to_dest is supported only for B2D broadcasts");
    static_assert(!(acc_to_dest && unpack_to_dest), "acc_to_dest is not supported when unpacking to dest");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_", tensor_shape);

    if (unpack_to_dest && is_32bit_input(src_format, dst_format))
    {
        math_unpack_to_dest_math_ready();
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
        math::math_unpack_to_dest_tile_ready();

        // Tile base row in Dst32b space: each 32x32 tile is 4 faces × 16 rows = 64 rows.
        const std::uint32_t tile_base = dst_index * 64;

        // Pin the math dest offset to the bank base: hardware adds it to the MOVD2B/MOVB2D immediates
        // (tile_base + row) below, and a preceding op may have left another tile's offset here.
        if constexpr (src_b_bcast_type != BroadcastType::NONE)
        {
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base());
        }

        // Switch from the default SrcA format bank to the override bank so manual SrcA_val writes control MOVB2D behavior.
        cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_override_RMW>(1);

        // The 32b hi16/lo16 MOVB2D below must not flush datums with a zero low byte; own the Src
        // zero-substitution flag via the math state tracker.
        math::_configure_preserve_zero_flag_state_();

        if constexpr (src_b_bcast_type == BroadcastType::ROW)
        {
            TTI_SETDVALID(0b10);

            // Broadcast 32-bit data in 2 parts (hi16 then lo16).
            // MOVB2D(DEST_NORM) with SrcAFmt=TF32 writes hi16 to Dst32b (Adj32 addressing).
            // MOVB2D(DEST_32B_LOW) with SrcAFmt!=TF32 writes lo16 to Dst32b.
            // Process one source row at a time so B data is consumed before overwrite.

            // Source row 0 → faces 0 (rows 0-15) and 2 (rows 32-47)
            TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0);
            TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0);

            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Tf32));

            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 0);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 8);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 32);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 40);

            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Float32));

            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 0);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 8);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 32);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 40);

            // Source row 16 → faces 1 (rows 16-31) and 3 (rows 48-63)
            TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 16);
            TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 16);

            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Tf32));

            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 16);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 24);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 48);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 56);

            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Float32));

            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 16);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 24);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 48);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 56);

            TTI_CLEARDVALID(0b10, 0);
        }
        else if constexpr (src_b_bcast_type == BroadcastType::SCALAR)
        {
            TTI_SETDVALID(0b10);

            TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0);
            TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0);

            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Tf32));

            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 0);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 8);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 16);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 24);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 32);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 40);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 48);
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 56);

            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Float32));

            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 0);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 8);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 16);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 24);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 32);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 40);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 48);
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 56);

            TTI_CLEARDVALID(0b10, 0);
        }
        else if constexpr (src_b_bcast_type == BroadcastType::COL)
        {
            TTI_SETDVALID(0b10);

#pragma GCC unroll 2
            for (int offset = 0; offset < 2; ++offset)
            {
                // Face base row in Dst32b: offset 0 = faces 0+1 (rows 0-31), offset 1 = faces 2+3 (rows 32-63).
                const std::uint32_t face_base = tile_base + offset * 32;

                TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 0);
                TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 4, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 4);
                TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 8, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 8);
                TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 12, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 12);
                TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 0);
                TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 4);
                TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 8);
                TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 12);

                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Tf32));

                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 0);
                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 4);
                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 8);
                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 12);
                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 16);
                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 20);
                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 24);
                TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 28);

                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Float32));

                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 0);
                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 4);
                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 8);
                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 12);
                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 16);
                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 20);
                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 24);
                TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 28);
            }

            TTI_CLEARDVALID(0b10, 0);
        }
        cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_override_RMW>(0);

        // The sequence above only touches the SrcA format-override bank, not the zero-flag: no
        // instruction can change ALU_ACC_CTRL_Zero_Flag_disabled_src as a side effect (it moves only on
        // an explicit cfg write), so the tracked value is still coherent -- no invalidate needed.
    }
    else
    {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

        if constexpr (is_fp32_dest_acc_en && src_b_bcast_type != BroadcastType::NONE)
        {
            // UInt16 case needs to use format switching for 32bit dest
            // without the debug bit 11 hack to write into high bits
            // avoiding BroadcastType::NONE mode as that path is used by SFPU
            if (dst_format == to_underlying(DataFormat::UInt16))
            {
                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_override_RMW>(1);
                cfg_reg_rmw_tensix<ALU_ACC_CTRL_Zero_Flag_disabled_src_RMW>(1);
                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Tf32));
            }
        }

        if constexpr (type == DataCopyType::A2D)
        {
            if (is_fp32_dest_acc_en && a2d_mop_is_fp32_mova2d)
            {
                LLK_ASSERT(eltwise_unary_a2d_fp32_uses_mova2d(dst_format), "A2D datacopy dst_format differs from the format its init programmed");
                // MOVA2D flushes -0.0 and subnormals while the Src zero flag is enabled, so a format reconfig after the
                // init must not leave the copy with a different flag than its init chose.
                math::_configure_src_zero_flag_(math::copy_zero_flag_disable);
                // The override is read when an FPU instruction enters the FPU: drain the instructions before the
                // copy before setting it, and the copy before restoring the baseline (_llk_math_hw_configure_: no
                // override, SrcA_val 0).
                constexpr std::uint32_t srca_fmt_mask = ALU_FORMAT_SPEC_REG_SrcA_val_MASK | ALU_FORMAT_SPEC_REG_SrcA_override_MASK;
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32, 0, srca_fmt_mask>(
                    (to_underlying(DataFormat::Tf32) << ALU_FORMAT_SPEC_REG_SrcA_val_SHAMT) | (1u << ALU_FORMAT_SPEC_REG_SrcA_override_SHAMT));
                ckernel_template::run();
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32, 0, srca_fmt_mask>(0);
            }
            else
            {
                ckernel_template::run();
            }
        }
        else if constexpr (type == DataCopyType::B2D)
        {
            if constexpr (src_b_bcast_type == BroadcastType::SCALAR || src_b_bcast_type == BroadcastType::ROW)
            {
                // ROW moves with MOVB2D unless acc_to_dest. Only a 16-bit Dst is checked: with an FP32 Dst, SrcA
                // selects TF32 to write 32-bit datums, a different rule.
                const bool movb2d_16b_dst =
                    !is_fp32_dest_acc_en && !acc_to_dest &&
                    (src_b_bcast_type == BroadcastType::ROW ||
                     eltwise_unary_b2d_uses_movb2d<src_b_bcast_type, is_fp32_dest_acc_en, acc_to_dest, false /*exact_col_bcast*/>(dst_format));
                LLK_ASSERT(
                    (!movb2d_16b_dst || eltwise_unary_movb2d_srca_format_ok(dst_format)),
                    "MOVB2D broadcast needs SrcA configured with the broadcast operand's exponent width, not TF32");
            }
            if constexpr (src_b_bcast_type == BroadcastType::COL)
            {
                // Mop for col broadcast only does 2 outerloops.  Needs to clear B manually and call twice
                ckernel_template::run();
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, 0);
                ckernel_template::run();
                TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, 0);
            }
            else
            {
                ckernel_template::run();
            }
        }

        if constexpr (is_fp32_dest_acc_en && src_b_bcast_type != BroadcastType::NONE)
        {
            // Undo format switching option: clear the override and zero-flag-disable bits set above so the
            // implied SrcA format and default zero-flag behavior are restored (matches the Blackhole path).
            if (dst_format == to_underlying(DataFormat::UInt16))
            {
                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_override_RMW>(0);
                cfg_reg_rmw_tensix<ALU_ACC_CTRL_Zero_Flag_disabled_src_RMW>(0);
                // The Zero_Flag_disabled_src bit was set/cleared above via raw RMW, bypassing the math
                // state tracker; invalidate the tracked state so the next configurator re-applies the flag
                // instead of taking its skip-if-set fast path (matches the Blackhole path).
                math::_invalidate_src_zero_flag_state_();
            }
        }

        math::clear_dst_reg_addr();
    }
}

/**
 * @brief Program the address-mod slots for a datacopy: single-row and 8-row (or 4-row for MOVB2D) dest/source steps.
 *
 * The increment pattern depends on the datacopy direction (A2D walks SrcA, B2D walks SrcB) and broadcast type;
 * B2D uses 4-row steps when it moves with MOVB2D.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam acc_to_dest: B2D broadcast accumulates into dest.
 * @tparam exact_col_bcast: COL broadcast moves with MOVB2D (keeps -0.0 and NaN in 16-bit dest) instead of ELWADD.
 * @param dst_format: Destination data format (DataFormat enum underlying value).
 */
template <DataCopyType type, BroadcastType bcast_type, bool is_fp32_dest_acc_en, bool acc_to_dest, bool exact_col_bcast = false>
inline void eltwise_unary_configure_addrmod(const std::uint32_t dst_format)
{
    // Use srcA for data movement
    if constexpr (type == DataCopyType::A2D)
    {
        addr_mod_t {
            .srca = {.incr = 1},
            .srcb = {.incr = 0},
            .dest = {.incr = 1},
        }
            .set(ADDR_MOD_0);

        // Just unpack into A and move to Dest
        addr_mod_t {
            .srca = {.incr = 8},
            .srcb = {.incr = 0},
            .dest = {.incr = 8},
        }
            .set(ADDR_MOD_2);
    }
    else
    {
        if constexpr (bcast_type == BroadcastType::ROW || bcast_type == BroadcastType::SCALAR)
        {
            addr_mod_t {
                .srca = {.incr = 0},
                .srcb = {.incr = 0},
                .dest = {.incr = 1},
            }
                .set(ADDR_MOD_0);

            // Just unpack into B and move to Dest
            addr_mod_t {
                .srca = {.incr = 0},
                .srcb = {.incr = 0},
                .dest = {.incr = 8},
            }
                .set(ADDR_MOD_2);
        }
        else
        {
            addr_mod_t {
                .srca = {.incr = 0},
                .srcb = {.incr = 1},
                .dest = {.incr = 1},
            }
                .set(ADDR_MOD_0);

            // Just unpack into B and move to Dest
            if (eltwise_unary_b2d_uses_movb2d<bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format)) // MOVB2D moves 4 rows per op
            {
                addr_mod_t {
                    .srca = {.incr = 0},
                    .srcb = {.incr = 4},
                    .dest = {.incr = 4},
                }
                    .set(ADDR_MOD_2);
            }
            else
            {
                addr_mod_t {
                    .srca = {.incr = 0},
                    .srcb = {.incr = 8},
                    .dest = {.incr = 8},
                }
                    .set(ADDR_MOD_2);
            }
        }
    }

    if constexpr (bcast_type != BroadcastType::NONE)
    {
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = 0},
        }
            .set(ADDR_MOD_3);
    }
}

/**
 * @brief Program the datacopy MOP, selecting the move instruction (MOVA2D/MOVB2D/ELWADD) per direction, format, and broadcast.
 *
 * A2D normally uses MOVA2D but falls back to ELWADD when dest is FP32/INT (except UInt16 and the 8-bit-exponent floats of
 * eltwise_unary_a2d_fp32_uses_mova2d, which stay on MOVA2D) or the datum is UInt8; B2D uses
 * MOVB2D (or ELWADD for column broadcast without exact_col_bcast, column/scalar broadcast into an FP32 dest, and every broadcast with
 * acc_to_dest) with loop counts derived from the broadcast type.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam is_int_fpu_en: Enable integer FPU datapath (forces the ELWADD move path like FP32 dest).
 * @tparam acc_to_dest: B2D broadcast accumulates into dest (ELWADD with dest accumulate against a zeroed SrcA).
 * @tparam exact_col_bcast: COL broadcast moves with MOVB2D (keeps -0.0 and NaN in 16-bit dest) instead of ELWADD.
 * @param rows_per_inst: Rows moved per instruction (selects single-row vs. multi-row addr mode and loop count).
 * @param total_rows: Total rows to move across the inner loop.
 * @param tensor_shape: Tile geometry; only the total face count is used today.
 * @param dst_format: Destination data format (DataFormat enum underlying value); selects UInt16 special-casing.
 */
template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en       = false,
    bool acc_to_dest         = false,
    bool exact_col_bcast     = false>
inline void eltwise_unary_configure_mop(
    std::uint32_t rows_per_inst, std::uint32_t total_rows, const ckernel::TensorShape tensor_shape, const std::uint32_t dst_format)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("eltwise_unary_configure_mop", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();

    // always move 32x32 tile, packed as 16x16x4

    if constexpr (type == DataCopyType::A2D)
    {
        std::uint32_t innerloop = (rows_per_inst == p_mova2d::MOV_1_ROW) ? total_rows : (total_rows >> 3);
        std::uint32_t outerloop = num_faces;

        a2d_mop_is_fp32_mova2d = is_fp32_dest_acc_en && eltwise_unary_a2d_fp32_uses_mova2d(dst_format);
        if (a2d_mop_is_fp32_mova2d)
        {
            // _llk_math_eltwise_unary_datacopy_ reads SrcA as TF32 around this MOP.
            ckernel_template tmp(outerloop, innerloop, TT_OP_MOVA2D(p_mov::DEST_NORM, 0, ADDR_MOD_2, p_mova2d::MOV_8_ROWS, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
        else if (
            ((is_fp32_dest_acc_en || is_int_fpu_en) && !(dst_format == to_underlying(DataFormat::UInt16))) || (dst_format == to_underlying(DataFormat::UInt8)))
        {
            // use elwadd to handle unpacking data into src A as fp16, but dest is in fp32 mode OR to handle uint8 datums
            ckernel_template tmp(outerloop, innerloop, TT_OP_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
        else if (is_fp32_dest_acc_en && (dst_format == to_underlying(DataFormat::UInt16)))
        {
            // Typecasting uint16 to 32bit data, need data to be written to lower 16 bits without modification
            // to be consumed by SFPU easily.
            ckernel_template tmp(outerloop, innerloop, TT_OP_MOVA2D(p_mov::DEST_32B_LOW, 0, ADDR_MOD_2, p_mova2d::MOV_8_ROWS, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
        else
        {
            ckernel_template tmp(outerloop, innerloop, TT_OP_MOVA2D(p_mov::DEST_NORM, 0, ADDR_MOD_2, p_mova2d::MOV_8_ROWS, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
    }
    else if constexpr (type == DataCopyType::B2D)
    {
        std::uint32_t addr_mod  = (rows_per_inst == p_movb2d::MOV_1_ROW) ? ADDR_MOD_0 : ADDR_MOD_2;
        std::uint32_t innerloop = (rows_per_inst == p_movb2d::MOV_1_ROW) ? total_rows : (total_rows >> 2);
        std::uint32_t outerloop = 4;
        auto broadcast_type     = p_movb2d::MOV_1_ROW; // No broadcast;
        const bool use_movb2d   = eltwise_unary_b2d_uses_movb2d<bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format);

        if constexpr (bcast_type == BroadcastType::COL)
        {
            innerloop = 16 >> 3; // elwadd produces 8 rows per op
            // The mop only runs for 2 outer loops and mop is called twice for col broadcast
            outerloop      = 2;
            broadcast_type = p_elwise::SRCB_BCAST_COL;
            if (use_movb2d)
            {
                innerloop      = 16 >> 2; // movb2d produces 4 rows per op
                broadcast_type = p_movb2d::MOV_4_ROWS_D0_BRCST;
            }
        }
        else if constexpr (bcast_type == BroadcastType::ROW)
        {
            innerloop      = (total_rows >> 3);
            broadcast_type = p_movb2d::MOV_8_ROW_BRCST;
        }
        else if constexpr (bcast_type == BroadcastType::SCALAR)
        {
            outerloop      = 1;
            innerloop      = num_faces * (total_rows >> 3);
            broadcast_type = p_elwise::SRCB_BCAST_ALL;
            if (use_movb2d)
            {
                broadcast_type = p_movb2d::MOV_8_ROW_BRCST_D0_BRCST;
            }
        }

        // MOVB2D cannot accumulate, so acc_to_dest always takes ELWADD; the init rejects UInt16.
        constexpr std::uint32_t dest_accum = acc_to_dest ? p_elwise::DEST_ACCUM_EN : p_elwise::DEST_ACCUM_DIS;

        if constexpr (bcast_type == BroadcastType::SCALAR)
        {
            if (use_movb2d)
            {
                ckernel_template tmp(outerloop, innerloop, TT_OP_MOVB2D(0, 0, addr_mod, broadcast_type, 0));
                tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, 0));
                tmp.program();
            }
            else
            {
                ckernel_template tmp(outerloop, innerloop, TT_OP_ELWADD(p_elwise::CLR_NONE, dest_accum, broadcast_type, addr_mod, 0 /*dst*/));
                tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, 0));
                tmp.program();
            }
        }
        else if constexpr (bcast_type == BroadcastType::COL)
        {
            if (use_movb2d)
            {
                ckernel_template tmp(outerloop, innerloop, TT_OP_MOVB2D(0, 0, addr_mod, broadcast_type, 0));
                tmp.set_end_op(TT_OP_SETRWC(0, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B));
                tmp.program();
            }
            else
            {
                ckernel_template tmp(outerloop, innerloop, TT_OP_ELWADD(p_elwise::CLR_NONE, dest_accum, broadcast_type, addr_mod, 0 /*dst*/));
                tmp.set_end_op(TT_OP_SETRWC(0, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B));
                tmp.program();
            }
        }
        else if constexpr (bcast_type == BroadcastType::ROW && acc_to_dest)
        {
            // _llk_unpack_A_ publishes one zeroed SrcA bank per tile: the tile's last ELWADD releases it.
            const auto elwadd_row = [addr_mod](const std::uint32_t clr)
            { return TT_OP_ELWADD(clr, dest_accum, p_elwise::SRCB_BCAST_ROW, addr_mod, 0 /*dst*/); };
            ckernel_template tmp(outerloop, innerloop, elwadd_row(p_elwise::CLR_NONE));
            tmp.set_last_outer_loop_instr(elwadd_row(p_elwise::CLR_A));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_B, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B));
            tmp.program();
        }
        else if constexpr (bcast_type == BroadcastType::ROW)
        {
            ckernel_template tmp(outerloop, innerloop, TT_OP_MOVB2D(0, 0, addr_mod, broadcast_type, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_B, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B));
            tmp.program();
        }
        else
        {
            ckernel_template tmp(outerloop, innerloop, TT_OP_MOVB2D(0, 0, addr_mod, rows_per_inst, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_B, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B));
            tmp.program();
        }
    }
}

/**
 * @brief Initialize the math thread (address mods and MOP) for an elementwise unary datacopy.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam is_int_fpu_en: Enable integer FPU datapath.
 * @tparam acc_to_dest: Accumulate a B2D broadcast into dest instead of overwriting it; must match @ref _llk_unpack_A_init_ and
 *         @ref _llk_unpack_A_ (a mismatch drops the accumulation or hangs on SrcA). Needs a set dst_format that is not UInt16,
 *         and FP32 dest for Int8/UInt8/Int32; not supported with unpack-to-dest.
 * @tparam exact_col_bcast: B2D COL broadcast moves with MOVB2D (keeps -0.0 and NaN in 16-bit dest, slower) instead of ELWADD.
 * @param tensor_shape: Tile geometry (face_r_dim, face grid). Total face count must be 1, 2, or 4.
 * @param dst_format: Destination data format (DataFormat enum underlying value); 255 means unset.
 * @note COL broadcast supports only a full 32x32 tile (16-row faces, 2x2 face grid).
 * @note B2D ROW broadcast does not support a 32x16 tile (2x1 face grid).
 * @note On the unpack thread, pair with @ref _llk_unpack_A_init_ which feeds the tile.
 * @note @ref _llk_math_eltwise_unary_datacopy_ runs the configured op with matching template args.
 */
template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en             = false,
    bool acc_to_dest               = false,
    bool exact_col_bcast           = false>
inline void _llk_math_eltwise_unary_datacopy_init_(
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, const std::uint32_t dst_format = 255)
{
    static_assert(!acc_to_dest || (type == DataCopyType::B2D && src_b_bcast_type != BroadcastType::NONE), "acc_to_dest is supported only for B2D broadcasts");
    static_assert(
        !exact_col_bcast || (type == DataCopyType::B2D && src_b_bcast_type == BroadcastType::COL), "exact_col_bcast applies only to B2D COL broadcast");
    if constexpr (acc_to_dest)
    {
        // ELWADD accumulates, so UInt16 (MOVB2D only) and an unset format are rejected; INT8 math needs FP32 dest.
        LLK_ASSERT(dst_format != 255 && dst_format != to_underlying(DataFormat::UInt16), "acc_to_dest broadcast needs a set dst_format other than UInt16");
        LLK_ASSERT(is_fp32_dest_acc_en || !is_int8_or_int32_format(dst_format), "acc_to_dest broadcast of Int8/UInt8/Int32 requires FP32 Dest mode");
    }
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_init_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    if constexpr (src_b_bcast_type == BroadcastType::COL)
    {
        // The COL MOP covers two faces and the execute runs it twice, so it needs a full 32x32 tile
        // (4 faces of 16 rows). A 1x32 tile was seen to hang on Wormhole.
        LLK_ASSERT(
            tensor_shape.face_r_dim == MAX_FACE_R_DIM && tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM &&
                tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM,
            "Column broadcast datacopy supports only 32x32 tiles");
    }
    if constexpr (exact_col_bcast)
    {
        // Checked here, not in the execute: only the init knows the COL MOP uses MOVB2D.
        LLK_ASSERT(
            (!eltwise_unary_b2d_uses_movb2d<src_b_bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format) ||
             eltwise_unary_movb2d_srca_format_ok(dst_format)),
            "MOVB2D broadcast needs SrcA configured with the broadcast operand's exponent width, not TF32");
    }
    if constexpr (type == DataCopyType::B2D && src_b_bcast_type == BroadcastType::ROW)
    {
        // The ROW MOP always runs 4 faces and takes each face's row from SrcB faces 0, 1, 0, 1. On a
        // 32x16 tile SrcB face 1 is the bottom face, so the bottom half takes the wrong row.
        LLK_ASSERT(!is_tensor_shape_2x1_face_grid(tensor_shape), "Row broadcast datacopy does not support 32x16 tiles");
    }

    eltwise_unary_configure_addrmod<type, src_b_bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format);

    if constexpr (type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE)
    {
        eltwise_unary_configure_mop<type, is_fp32_dest_acc_en, src_b_bcast_type, is_int_fpu_en>(p_mova2d::MOV_8_ROWS, 16, tensor_shape, dst_format);
    }
    else if constexpr (type == DataCopyType::B2D)
    {
        eltwise_unary_configure_mop<type, is_fp32_dest_acc_en, src_b_bcast_type, false /*is_int_fpu_en*/, acc_to_dest, exact_col_bcast>(
            p_movb2d::MOV_4_ROWS, 16, tensor_shape, dst_format);
    }

    TTI_SETC16(CLR_DVALID_SrcA_Disable_ADDR32, 0);

    math::reset_counters(p_setrwc::SET_ABD_F);
}

/**
 * @brief Uninitialize after an elementwise unary datacopy.
 *
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam unpack_to_dest: Whether unpack wrote directly to dest.
 * @note Reverses @ref _llk_math_eltwise_unary_datacopy_init_; currently a no-op since all state is transient.
 */
template <BroadcastType src_b_bcast_type = BroadcastType::NONE, bool unpack_to_dest = false>
inline void _llk_math_eltwise_unary_datacopy_uninit_()
{
}
