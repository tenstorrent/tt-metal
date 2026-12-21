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

// Hi16 then lo16, since MOVB2D moves 16 bits; the moves take intra-tile rows, so the math dest offset must point at the tile.
template <std::uint32_t face_base>
inline void eltwise_unary_bcast_col_32b_face_pair()
{
    static_assert(face_base == 0 || face_base == 2 * FACE_R_DIM, "face_base must be the first row of a face pair");

    // Extract all 16 source rows from dest into B register (4 rows at a time)
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 0);         // hi16 rows 0-3
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 4, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 4);     // hi16 rows 4-7
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 8, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 8);     // hi16 rows 8-11
    TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 12, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 12);   // hi16 rows 12-15
    TTI_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 0);       // lo16 rows 0-3
    TTI_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 4);   // lo16 rows 4-7
    TTI_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 8);   // lo16 rows 8-11
    TTI_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, face_base + 12); // lo16 rows 12-15

    // SrcA=Tf32: MOVB2D(DEST_NORM) writes hi16 of 32-bit dest
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));

    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 0);       // left face rows 0-3
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 4);   // left face rows 4-7
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 8);   // left face rows 8-11
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 12); // left face rows 12-15
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 16);      // right face rows 0-3
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 20);  // right face rows 4-7
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 24);  // right face rows 8-11
    TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 28); // right face rows 12-15

    // BH HW bug: MOVB2D(DEST_32B_LOW) is ignored when Fp32 dest mode is active.
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);
    // SrcA=Float32 (non-Tf32): MOVB2D(DEST_32B_LOW) writes lo16 of 32-bit dest
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));

    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 0);       // left face rows 0-3
    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 4);   // left face rows 4-7
    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 8);   // left face rows 8-11
    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 12); // left face rows 12-15
    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 16);      // right face rows 0-3
    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 20);  // right face rows 4-7
    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 24);  // right face rows 8-11
    TTI_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, face_base + 28); // right face rows 12-15

    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);
}

// The unpack to dest handshake of the math datacopy, one per kernel: true is the RISC-acknowledged one (this RISC takes its MATH_DONE post back), false
// posts the DEST slot for the unpack thread to take. Every kernel that does 32-bit unpack to dest through _llk_math_eltwise_unary_datacopy_
// specializes it to match its unpack calls: outside the tt-llk test build (ENV_LLK_INFRA) the primary template is left undefined, so a missing
// specialization fails to compile. The tt-llk test build defines the primary as false, the default pair of its unpack calls; a test kernel that
// unpacks with the other handshake specializes it. It is a class template, not a template parameter of _llk_math_eltwise_unary_datacopy_, so the
// function's signature does not depend on it.
template <bool is_fp32_dest_acc_en>
struct u2d_math_risc_ack
#ifdef ENV_LLK_INFRA
{
    static constexpr bool value = false;
}
#endif
;

// The handshake of a datacopy call: only an unpack to dest call has one, so only it needs the specialization.
template <bool unpack_to_dest, bool is_fp32_dest_acc_en>
constexpr bool u2d_math_risc_ack_of()
{
    if constexpr (unpack_to_dest)
    {
        return u2d_math_risc_ack<is_fp32_dest_acc_en>::value;
    }
    else
    {
        return false;
    }
}

// MOVB2D keeps the -0.0 and NaN that ELWADD's 0 + x loses; COL uses it only with exact_col_bcast (4 rows/op vs 8).
// Unlike WH, BH MOVB2D takes SrcA's format from the SrcB bank's implied format, so it needs no SrcA reconfig.
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en, bool acc_to_dest, bool exact_col_bcast>
inline bool eltwise_unary_b2d_uses_movb2d(const std::uint32_t dst_format)
{
    const bool int8 = (dst_format == to_underlying(DataFormat::UInt8)) || (dst_format == to_underlying(DataFormat::Int8));
    return (dst_format == to_underlying(DataFormat::UInt16)) ||
           (!is_fp32_dest_acc_en && !acc_to_dest && !int8 && (bcast_type == BroadcastType::SCALAR || (bcast_type == BroadcastType::COL && exact_col_bcast)));
}

/**
 * @brief Copy a tile into the destination register, optionally broadcasting source B.
 *
 * For the unpack-to-dest path with 32-bit data, applies the Blackhole hi16/lo16 broadcast workarounds
 * (Issue #449) and an extra zero-flag clear (budabackend#2730); otherwise runs the preconfigured datacopy MOP.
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
 * @param tensor_shape: Tile geometry. Only the total face count is used (must be 1, 2, or 4). On 32-bit unpack to dest it
 *        sets how many faces get their Dest zero flags re-cleared (budabackend#2730), so it must cover at least the
 *        faces unpacked to Dest. @ref ckernel::DEFAULT_TENSOR_SHAPE (4 faces) is always valid.
 * @note Call @ref _llk_math_eltwise_unary_datacopy_init_ with matching template args before this
 *       function, and @ref _llk_math_eltwise_unary_datacopy_uninit_ after it to restore modified state.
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
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    static_assert(!acc_to_dest || (type == DataCopyType::B2D && src_b_bcast_type != BroadcastType::NONE), "acc_to_dest is supported only for B2D broadcasts");
    static_assert(!(acc_to_dest && unpack_to_dest), "acc_to_dest is not supported when unpacking to dest");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    // For 32bit data, each half of DEST can take 16 tiles. Since dest offset is returned as if 16bit data are used, we need to
    // adjust it to offset in faces for 32bit data.
    if (unpack_to_dest && is_32bit_input(src_format, dst_format))
    {
        if constexpr (u2d_math_risc_ack_of<unpack_to_dest, is_fp32_dest_acc_en>())
        {
            math_unpack_to_dest_math_ready_risc_ack();
        }
        else
        {
            math_unpack_to_dest_math_ready();
        }
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
        math::math_unpack_to_dest_tile_ready();

        // ROW and SCALAR pin the math dest offset to the bank base: hardware adds it to the MOVD2B/MOVB2D immediates
        // (dst_index * 64 + row) of their sequences below, and a preceding op may have left another tile's offset here.
        // The column moves take intra-tile rows, so their offset points at the tile. A plain copy (NONE) only issues the
        // budabackend#2730 ZEROACC below, whose CLR_16 block index is absolute within the bank: the offset only feeds its
        // bank select, which flips once offset + index reaches 256 for 32-bit data (ZeroScope note, tt-metal#53693). Sync half stays below that
        // (offset at most base + 192, index <= 15), sync full does not: its tiles 4 to 7 reach an offset of 256 to 448. So NONE relies on the
        // previous op leaving the offset below 256 (the column broadcast below restores the bank base for that) and skips the write, as on
        // Wormhole, keeping its per-tile cost unchanged. Another op that leaves such an offset at those tiles is not covered.
        if constexpr (src_b_bcast_type != BroadcastType::NONE)
        {
            if constexpr (src_b_bcast_type == BroadcastType::COL)
            {
                math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            }
            else
            {
                TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base());
            }
        }

        // Due to bug in Blackhole Tensix (more details in budabackend/#2730) when an event with side effect of clearing DEST zero flags
        // (such as Unpack-to-dest or RISC-to-dest) and a ZEROACC instruction from packer occur in the same cycle,
        // zero flags clearing is dropped.
        // To mitigate that, we issue additional zero flag clear instruction immediately after unpack tile to dest is done.
        // RISC-to-dest event is not currently used.

        const std::uint32_t dst_format_masked = masked_data_format(dst_format);
        const int clear_fp32                  = static_cast<int>(
            dst_format_masked == static_cast<std::uint32_t>(DataFormat::Float32) || dst_format_masked == static_cast<std::uint32_t>(DataFormat::Int32) ||
            dst_format_masked == static_cast<std::uint32_t>(DataFormat::UInt32));
        const std::uint32_t tiles_per_bank = clear_fp32 ? 4 : 8;
        const std::uint32_t local_tile     = dst_index & (tiles_per_bank - 1);
#pragma GCC unroll 0
        for (std::uint32_t i = 0; i < num_faces; i++)
        {
            // Clears zero flags in DEST for one face.
            TT_ZEROACC(p_zeroacc::CLR_16, clear_fp32, 1 /*clear zero flags*/, ADDR_MOD_3, get_dest_index_in_faces(local_tile, i));
        }

        if constexpr (src_b_bcast_type != BroadcastType::NONE)
        {
            // Disable implied SrcA format inference so manual SrcA format switches take effect.
            TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1);
            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));

            // Disable zero flag to prevent mantissa flushing when exponent bits are 0.
            cfg_reg_rmw_tensix<ALU_ACC_CTRL_Zero_Flag_disabled_src_RMW>(1);

            // UNPACK_TO_DEST covers only unpacker 0 and MOVD2B doesn't wait for SrcB valid, so wait for
            // _llk_unpack_A_'s SrcB handoff (unpacker 1) before the broadcasts below write the bank.
            math::srcb_bank_wait();
        }

        if constexpr (src_b_bcast_type == BroadcastType::ROW)
        {
            // Row broadcast for 32-bit unpack-to-dest: replicate one source row across all 16
            // rows of each face pair. 32-bit dest values are written in two passes (hi16 then lo16)
            // because MOVB2D can only write 16 bits at a time.
            //
            // The sequence per source row is:
            //   1. MOVD2B(DEST_NORM):    copy hi16 of source row from dest into B register
            //   2. MOVD2B(DEST_32B_LOW): copy lo16 of source row from dest into B register
            //   3. SrcA=Tf32 + MOVB2D(DEST_NORM, MOV_8_ROW_BRCST): broadcast hi16 from B to dest
            //   4. Fp32_enabled=0 (BH HW bug: MOVB2D DEST_32B_LOW ignores writes when Fp32 is on)
            //      SrcA=Float32 + MOVB2D(DEST_32B_LOW, MOV_8_ROW_BRCST): broadcast lo16 from B to dest
            //   5. Fp32_enabled=1: restore FP32 dest mode
            // _llk_unpack_A_ hands this thread the SrcB bank (SETDVALID is unsupported on Blackhole)
            const std::uint32_t tile_base = dst_index * 64;

            // Source row 0 -> faces 0 (rows 0-15) and 2 (rows 32-47)
            TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0);   // hi16 to B
            TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0); // lo16 to B

            // SrcA=Tf32: MOVB2D(DEST_NORM) writes hi16 of 32-bit dest
            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));

            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 0);  // face 0 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 8);  // face 0 rows 8-15
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 32); // face 2 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 40); // face 2 rows 8-15

            // BH HW bug: MOVB2D(DEST_32B_LOW) is ignored when Fp32 dest mode is active.
            cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);
            // SrcA=Float32 (non-Tf32): MOVB2D(DEST_32B_LOW) writes lo16 of 32-bit dest
            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));

            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 0);  // face 0 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 8);  // face 0 rows 8-15
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 32); // face 2 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 40); // face 2 rows 8-15

            cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);

            // Source row 16 -> faces 1 (rows 16-31) and 3 (rows 48-63)
            TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 16);   // hi16 to B
            TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 16); // lo16 to B

            // SrcA=Tf32: MOVB2D(DEST_NORM) writes hi16 of 32-bit dest
            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));

            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 16); // face 1 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 24); // face 1 rows 8-15
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 48); // face 3 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 56); // face 3 rows 8-15

            // BH HW bug: MOVB2D(DEST_32B_LOW) is ignored when Fp32 dest mode is active.
            cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);
            // SrcA=Float32 (non-Tf32): MOVB2D(DEST_32B_LOW) writes lo16 of 32-bit dest
            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));

            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 16); // face 1 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 24); // face 1 rows 8-15
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 48); // face 3 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, tile_base + 56); // face 3 rows 8-15

            cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);

            TTI_CLEARDVALID(0b10, 0);
        }
        else if constexpr (src_b_bcast_type == BroadcastType::SCALAR)
        {
            // Scalar broadcast for 32-bit unpack-to-dest: replicate datum[0] of row 0 across
            // every datum in every row of all 4 faces. Same hi16/lo16 split as ROW broadcast,
            // but uses MOV_8_ROW_BRCST_D0_BRCST which broadcasts both across rows AND across
            // all 16 datums within each row.
            // _llk_unpack_A_ hands this thread the SrcB bank (SETDVALID is unsupported on Blackhole)
            const std::uint32_t tile_base = dst_index * 64;

            // Extract source scalar from dest row 0 into B register
            TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0);   // hi16 to B
            TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, tile_base + 0); // lo16 to B

            // SrcA=Tf32: MOVB2D(DEST_NORM) writes hi16 of 32-bit dest
            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));

            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 0);  // face 0 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 8);  // face 0 rows 8-15
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 16); // face 1 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 24); // face 1 rows 8-15
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 32); // face 2 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 40); // face 2 rows 8-15
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 48); // face 3 rows 0-7
            TT_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 56); // face 3 rows 8-15

            // BH HW bug: MOVB2D(DEST_32B_LOW) is ignored when Fp32 dest mode is active.
            cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);
            // SrcA=Float32 (non-Tf32): MOVB2D(DEST_32B_LOW) writes lo16 of 32-bit dest
            cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));

            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 0);  // face 0 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 8);  // face 0 rows 8-15
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 16); // face 1 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 24); // face 1 rows 8-15
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 32); // face 2 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 40); // face 2 rows 8-15
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 48); // face 3 rows 0-7
            TT_MOVB2D(p_mov::DEST_32B_LOW, p_movb2d::SRC_ZERO_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, tile_base + 56); // face 3 rows 8-15

            cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);

            TTI_CLEARDVALID(0b10, 0);
        }
        else if constexpr (src_b_bcast_type == BroadcastType::COL)
        {
            // Column broadcast for 32-bit unpack-to-dest: each source row's datum[0] is
            // replicated across all 16 datums of that row, preserving per-row uniqueness.
            // Processes 2 face pairs (row 0: faces 0+1, row 32: faces 2+3). Within
            // each pair, all 16 source rows are extracted in groups of 4, then broadcast
            // via MOV_4_ROWS_D0_BRCST to both the left face (rows 0-15) and the right
            // face (rows 16-31). Same hi16/lo16 split as ROW/SCALAR broadcasts.
            // _llk_unpack_A_ hands this thread the SrcB bank (SETDVALID is unsupported on Blackhole)

            eltwise_unary_bcast_col_32b_face_pair<0 /*face_base*/>();
            eltwise_unary_bcast_col_32b_face_pair<2 * FACE_R_DIM /*face_base*/>();

            TTI_CLEARDVALID(0b10, 0);
        }

        if constexpr (src_b_bcast_type != BroadcastType::NONE)
        {
            TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0);

            // Sync half leaves the offset at most at base + 192, below the 256 bound; sync full reaches 256 to 448 at DEST tiles 4 to 7
            if constexpr (src_b_bcast_type == BroadcastType::COL && Dst == DstSync::SyncFull)
            {
                // Restore the bank base: a following 32-bit plain copy's ZEROACC runs without programming the offset.
                TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base());
            }

            // The 32b path manipulated the flag directly above (tt-llk#449 Fp32_enabled dance); invalidate the
            // tracked state so the next op re-applies the Src zero-substitution flag.
            math::_invalidate_src_zero_flag_state_();
        }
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
                TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1);
                cfg_reg_rmw_tensix<ALU_ACC_CTRL_Zero_Flag_disabled_src_RMW>(1);
                cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));
            }
        }

        if constexpr (type == DataCopyType::A2D)
        {
            ckernel_template::run();
        }
        else if constexpr (type == DataCopyType::B2D)
        {
            if constexpr (src_b_bcast_type == BroadcastType::COL)
            {
                // Mop for col broadcast only does 2 outerloops.  Needs to clear B manually and call twice
                ckernel_template::run();
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, 0);
                ckernel_template::run();
                // With acc_to_dest the MOP already released one zeroed SrcA bank per face.
                TTI_SETRWC(acc_to_dest ? p_setrwc::CLR_B : p_setrwc::CLR_AB, 0, 0, 0, 0, 0);
            }
            else
            {
                ckernel_template::run();
            }
        }

        if constexpr (is_fp32_dest_acc_en && src_b_bcast_type != BroadcastType::NONE)
        {
            // Undo format switching option
            if (dst_format == to_underlying(DataFormat::UInt16))
            {
                TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0);
                math::_invalidate_src_zero_flag_state_();
            }
        }

        math::clear_dst_reg_addr();
    }
}

/**
 * @brief Math side of @ref _llk_unpack_A_block_: copy num_tiles tiles from start_dst_index.
 * @note On unpack to dest, four-face 32-bit tiles at 32-bit DEST take one DEST slot handshake per block; the unpack thread's
 *       @ref _llk_unpack_A_block_ must feed the same block (both threads decide by the same predicate).
 * @tparam type, Dst, is_fp32_dest_acc_en, src_b_bcast_type, unpack_to_dest: As @ref _llk_math_eltwise_unary_datacopy_.
 * @param start_dst_index: First DEST tile of the block.
 * @param num_tiles: Number of tiles of the block.
 * @param src_format: Source data format of the operand in L1.
 * @param dst_format: Destination data format the operand is converted to.
 * @param num_faces: Faces per tile, 1, 2 or 4.
 */
template <DataCopyType type, DstSync Dst, bool is_fp32_dest_acc_en, BroadcastType src_b_bcast_type = BroadcastType::NONE, bool unpack_to_dest = false>
inline void _llk_math_eltwise_unary_datacopy_block_(
    const std::uint32_t start_dst_index,
    const std::uint32_t num_tiles,
    const std::uint32_t src_format,
    const std::uint32_t dst_format,
    const std::uint32_t num_faces = 4)
{
    static_assert(
        !unpack_to_dest || (type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE), "_llk_unpack_A_block_ pairs with the plain A2D copy only");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(
        (start_dst_index + num_tiles <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");
    if constexpr (type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE && unpack_to_dest && is_fp32_dest_acc_en)
    {
        if (is_32bit_input(src_format, dst_format) && num_faces == 4)
        {
            // One DEST slot post for the block: the unpacker writes the tiles back to back from the first slot's address.
            math_unpack_to_dest_math_ready();
            math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(start_dst_index);
            math::math_unpack_to_dest_tile_ready();

            const std::uint32_t dst_format_masked = masked_data_format(dst_format);
            const int clear_fp32                  = static_cast<int>(
                dst_format_masked == (std::uint32_t)DataFormat::Float32 || dst_format_masked == (std::uint32_t)DataFormat::Int32 ||
                dst_format_masked == (std::uint32_t)DataFormat::UInt32);
            const std::uint32_t tiles_per_bank = clear_fp32 ? 4 : 8;
            // A block that fills its half takes one clear instead of one per face: the clears sit between the unpack drain and the post
#if !defined(TT_METAL_TTSIM) // one clear (CLR_HALF, zero flags cleared) for the whole half; the per-tile clears below do the rest
            if constexpr (Dst == DstSync::SyncHalf)
            {
                if (num_tiles == tiles_per_bank && (start_dst_index & (tiles_per_bank - 1)) == 0)
                {
                    TT_ZEROACC(p_zeroacc::CLR_HALF, clear_fp32, 1 /*clear zero flags*/, ADDR_MOD_3, dest_offset_id % 2);
                    return;
                }
            }
#endif
#pragma GCC unroll 0
            for (std::uint32_t tile = 0; tile < num_tiles; tile++)
            {
                const std::uint32_t local_tile = (start_dst_index + tile) & (tiles_per_bank - 1);
#pragma GCC unroll 0
                for (std::uint32_t i = 0; i < num_faces; i++)
                {
                    TT_ZEROACC(p_zeroacc::CLR_16, clear_fp32, 1 /*clear zero flags*/, ADDR_MOD_3, get_dest_index_in_faces(local_tile, i));
                }
            }
            return;
        }
    }
    for (std::uint32_t tile = 0; tile < num_tiles; tile++)
    {
        _llk_math_eltwise_unary_datacopy_<type, Dst, is_fp32_dest_acc_en, src_b_bcast_type, unpack_to_dest>(
            start_dst_index + tile, src_format, dst_format, ckernel::tensor_shape_from_num_faces(ckernel::MAX_FACE_R_DIM, num_faces));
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
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_3);

    // Use srcA for data movement
    if constexpr (type == DataCopyType::A2D) // Overrides BCAST_TYPE when type is A2D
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
}

/**
 * @brief Program the datacopy MOP, selecting the move instruction (MOVA2D/MOVB2D/ELWADD) per direction, format, and broadcast.
 *
 * A2D normally uses MOVA2D but falls back to ELWADD when dest is FP32/INT (except UInt16, which stays on MOVA2D) or the datum is UInt8; B2D uses
 * MOVB2D (or ELWADD for column broadcast without exact_col_bcast, column/scalar broadcast into an FP32 dest, and every broadcast with
 * acc_to_dest) with loop counts derived from the broadcast type.
 *
 * @tparam type: Datacopy direction, values = <A2D/B2D>
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @tparam bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam tilize: Pack in tilize layout (A2D only); collapses the outer loop to a single iteration.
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
    bool tilize              = false,
    bool is_int_fpu_en       = false,
    bool acc_to_dest         = false,
    bool exact_col_bcast     = false>
inline void eltwise_unary_configure_mop(
    std::uint32_t rows_per_inst, std::uint32_t total_rows, const ckernel::TensorShape tensor_shape, const std::uint32_t dst_format)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("eltwise_unary_configure_mop", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();

    if constexpr (type == DataCopyType::A2D)
    {
        std::uint32_t innerloop = (rows_per_inst == p_mova2d::MOV_1_ROW) ? total_rows : (total_rows >> 3);
        std::uint32_t outerloop = tilize ? 1 : num_faces;

        if (((is_fp32_dest_acc_en || is_int_fpu_en) && !(dst_format == to_underlying(DataFormat::UInt16))) || (dst_format == to_underlying(DataFormat::UInt8)))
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
        // One outer iteration per face: end_op clears a SrcB DVALID each iteration.
        std::uint32_t outerloop = num_faces;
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
            const std::uint32_t copy_op = use_movb2d ? TT_OP_MOVB2D(0, 0, addr_mod, broadcast_type, 0)
                                                     : TT_OP_ELWADD(p_elwise::CLR_NONE, dest_accum, broadcast_type, addr_mod, 0 /*dst*/);
            ckernel_template tmp(outerloop, innerloop, copy_op);
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, 0));
            tmp.program();
        }
        else if constexpr (bcast_type == BroadcastType::COL)
        {
            const std::uint32_t copy_op = use_movb2d ? TT_OP_MOVB2D(0, 0, addr_mod, broadcast_type, 0)
                                                     : TT_OP_ELWADD(p_elwise::CLR_NONE, dest_accum, broadcast_type, addr_mod, 0 /*dst*/);
            // With acc_to_dest, _llk_unpack_A_ publishes one zeroed SrcA bank per face.
            constexpr std::uint32_t clr_srca = acc_to_dest ? p_setrwc::CLR_A : 0;
            ckernel_template tmp(outerloop, innerloop, copy_op);
            tmp.set_end_op(TT_OP_SETRWC(clr_srca, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B));
            tmp.program();
        }
        else if constexpr (bcast_type == BroadcastType::ROW && acc_to_dest)
        {
            // _llk_unpack_A_ publishes one SrcB face and one zeroed SrcA bank per face.
            ckernel_template tmp(outerloop, innerloop, TT_OP_ELWADD(p_elwise::CLR_NONE, dest_accum, p_elwise::SRCB_BCAST_ROW, addr_mod, 0 /*dst*/));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B));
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
 * @tparam pack_mode: Packing layout, values = <Default/Tilize>
 * @tparam acc_to_dest: Accumulate a B2D broadcast into dest instead of overwriting it; must match @ref _llk_unpack_A_init_ and
 *         @ref _llk_unpack_A_ (a mismatch drops the accumulation or hangs on SrcA). Needs a set dst_format that is not UInt16,
 *         and FP32 dest for Int8/UInt8/Int32; not supported with unpack-to-dest.
 * @tparam exact_col_bcast: B2D COL broadcast moves with MOVB2D (keeps -0.0 and NaN in 16-bit dest, slower) instead of ELWADD.
 * @param tensor_shape: Tile geometry (face_r_dim, face grid). Total face count must be 1, 2, or 4.
 * @param dst_format: Destination data format (DataFormat enum underlying value); 255 means unset.
 * @note COL broadcast supports only a full 32x32 tile (16-row faces, 2x2 face grid).
 * @note On the unpack thread, pair with @ref _llk_unpack_A_init_ (copy/transpose) or @ref _llk_unpack_tilize_init_ (tilize),
 * which feed the tile.
 * @note @ref _llk_math_eltwise_unary_datacopy_ runs the configured op with matching template args.
 */
template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en             = false,
    PackMode pack_mode             = PackMode::Default,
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
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Tilize,
        "Blackhole _llk_math_eltwise_unary_datacopy_init_ supports only PackMode::Default and PackMode::Tilize");
    constexpr bool tilize = (pack_mode == PackMode::Tilize);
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
    eltwise_unary_configure_addrmod<type, src_b_bcast_type, is_fp32_dest_acc_en, acc_to_dest, exact_col_bcast>(dst_format);

    if constexpr (type == DataCopyType::A2D && src_b_bcast_type == BroadcastType::NONE)
    {
        // Tilize: math MOP iterates over all faces of the tile (num_faces * 16 rows).
        // Non-tilize: single 16-row face pair (MOV_8_ROWS runs twice under the hood).
        eltwise_unary_configure_mop<type, is_fp32_dest_acc_en, src_b_bcast_type, tilize, is_int_fpu_en>(
            p_mova2d::MOV_8_ROWS, tilize ? (num_faces * 16) : 16, tensor_shape, dst_format);
    }
    else if constexpr (type == DataCopyType::B2D)
    {
        eltwise_unary_configure_mop<type, is_fp32_dest_acc_en, src_b_bcast_type, false /*tilize*/, false /*is_int_fpu_en*/, acc_to_dest, exact_col_bcast>(
            p_movb2d::MOV_4_ROWS, 16, tensor_shape, dst_format);
    }

    TTI_SETC16(CLR_DVALID_SrcA_Disable_ADDR32, 0);

    math::reset_counters(p_setrwc::SET_ABD_F);
}

/**
 * @brief Uninitialize after an elementwise unary datacopy, undoing init-time workarounds.
 *
 * @tparam src_b_bcast_type: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam unpack_to_dest: Whether unpack wrote directly to dest.
 * unpack-to-dest.
 */
template <BroadcastType src_b_bcast_type = BroadcastType::NONE, bool unpack_to_dest = false>
inline void _llk_math_eltwise_unary_datacopy_uninit_()
{
}
