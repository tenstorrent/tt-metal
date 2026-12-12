// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"

// Unpack side of DEST_SRCA_MM (llk_math_dest_srca_mm.h): in0 from L1 into SrcB, and the SrcA bank handed to the math
// thread, which fills it from DEST.

/**
 * @brief Configure unpacker B to move all of an in0 tile's faces with one UNPACR.
 *
 * @param in0_num_faces: Faces of an in0 tile in L1, values = <2/4> (2: its top 16 rows)
 * @note Call after the unpacker inits of the kernel's other operands, and again after any init that sets unpacker B.
 */
inline void _llk_unpack_dest_srca_mm_init_(const std::uint32_t in0_num_faces)
{
    TT_SETADCXX(ckernel::p_setadc::UNP_B, in0_num_faces * ckernel::FACE_R_DIM * ckernel::FACE_C_DIM - 1, 0 /*x_start*/);
}

/**
 * @brief One step of dest_srca_mm: hand SrcA to the math thread, then unpack in0 into SrcB.
 *
 * @param in0_address: L1 address of the in0 tile, in 16-byte units minus one (as for @ref _llk_unpack_A_).
 * @note On the math thread, pair with @ref _llk_math_dest_srca_mm_.
 */
inline void _llk_unpack_dest_srca_mm_(const std::uint32_t in0_address)
{
    // SrcA zeroed and marked valid without an unpack: MOVD2A fills it on the math thread.
    TTI_STALLWAIT(ckernel::p_stall::STALL_UNPACK, ckernel::p_stall::UNPACK);
    TTI_UNPACR_NOP(
        ckernel::p_srcs::SrcA,
        0 /*Stream_Id*/,
        0 /*Msg_Clr_Cnt*/,
        ckernel::p_unpacr_nop::SET_DVALID,
        0 /*Clr_to1_fmt_Ctrl*/,
        ckernel::p_unpacr_nop::WAIT_LIKE_UNPACR,
        0 /*Bank_Clr_Ctrl*/,
        0 /*Src_ClrVal_Ctrl*/,
        ckernel::p_unpacr_nop::UNP_ZEROSRC);

    // in0 -> SrcB in its own config context, as _llk_unpack_AB_matmul_ does for in0.
    TTI_SETADCZW(ckernel::p_setadc::UNP_AB, 0 /*Ch1_W*/, 0 /*Ch1_Z*/, 0 /*Ch0_W*/, 0 /*Ch0_Z*/, 0b1111 /*BitMask*/);
    volatile std::uint32_t tt_reg_ptr* cfg = ckernel::get_cfg_pointer();
    ckernel::unpacker::wait_for_next_context(2 /*num_contexts*/);
    cfg[unp_cfg_context == 0 ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = in0_address;
    ckernel::semaphore_post(ckernel::semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(ckernel::p_stall::STALL_UNPACK, ckernel::p_stall::TRISC_CFG);
    TTI_UNPACR(
        ckernel::p_srcs::SrcB,
        0 /*AddrMode*/,
        0 /*CfgContextCntInc*/,
        0 /*CfgContextId*/,
        0 /*AddrCntContextId*/,
        1 /*OvrdThreadId*/,
        1 /*SetDatValid*/,
        ckernel::p_unpacr::RAREFYB_DISABLE,
        0 /*ZeroWrite2*/,
        0 /*AutoIncContextID*/,
        0 /*RowSearch*/,
        0 /*SearchCacheFlush*/,
        1 /*Last*/);
    ckernel::t6_semaphore_get(ckernel::semaphore::UNPACK_SYNC);
    ckernel::unpacker::switch_config_context(unp_cfg_context);
}

/**
 * @brief Unpack a page whose codes are 4-bit block-float datums: the codes (BFP4, the exponent forced to exp, no
 * exponent section) as FP16 to Dst16b rows from 2 m + 4 for the first address m from the math thread, then the page's
 * 32-bit words from byte words_offset (the scale fields) to the DEST tile of the second address, as many rows in. An
 * unpack-to-dest with its handshake (@ref _llk_math_dest_srca_mm_codes_post_ on the math thread). Unpacker A's formats
 * and X range are put back afterwards.
 *
 * @param address: L1 address of the page, in 16-byte units minus one.
 * @param codes: Codes at the start of the page, values = <16..1024, a multiple of 16>
 * @param exp: The shared exponent of every code (FP16 bias).
 * @param words_offset: Byte offset of the words in the page, a multiple of 64.
 * @param words: 32-bit words to unpack, a multiple of 16.
 * @param x_end: Unpacker A's X end to put back.
 * @param words_shift: Bytes added to the words' L1 address only (their DEST rows still follow words_offset), a
 * multiple of 16; negative: words before the page.
 * @note The first call reads unpacker A's formats (the page's), which the words and later unpacks use.
 */
inline void _llk_unpack_dest_srca_mm_codes_page_(
    const std::uint32_t address,
    const std::uint32_t codes,
    const std::uint32_t exp,
    const std::uint32_t words_offset,
    const std::uint32_t words,
    const std::uint32_t x_end,
    const std::int32_t words_shift = 0)
{
    constexpr std::uint32_t bfp4 = ckernel::to_underlying(DataFormat::Bfp4), fp16 = ckernel::to_underlying(DataFormat::Float16);
    volatile std::uint32_t tt_reg_ptr* cfg = ckernel::get_cfg_pointer();
    // The page's formats as configured, read once (after the configuring instructions are done).
    static std::uint32_t in_format = 0xff, out_format = 0xff;
    if (in_format == 0xff)
    {
        ckernel::tensix_sync();
        in_format  = cfg[THCON_SEC0_REG0_TileDescriptor_ADDR32] & 0x0f;
        out_format = cfg[THCON_SEC0_REG2_Out_data_format_ADDR32] & 0x0f;
    }
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::UNPACK0);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(bfp4);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(fp16);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1);
    ckernel::cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(exp);
    TT_SETADCXX(ckernel::p_setadc::UNP_A, codes - 1, 0 /*x_start*/);
    TTI_SETADCZW(ckernel::p_setadc::UNP_AB, 0 /*Ch1_W*/, 0 /*Ch1_Z*/, 0 /*Ch0_W*/, 0 /*Ch0_Z*/, 0b1111 /*BitMask*/);
    ckernel::unpacker::wait_for_next_context(2 /*num_contexts*/);
    cfg[unp_cfg_context == 0 ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = address;
    ckernel::semaphore_post(ckernel::semaphore::UNPACK_SYNC);
    ckernel::unpacker::set_dst_write_addr(unp_cfg_context, fp16);
    ckernel::unpacker::wait_for_dest_available();
    TTI_STALLWAIT(ckernel::p_stall::STALL_UNPACK, ckernel::p_stall::TRISC_CFG);
    TTI_UNPACR(
        ckernel::p_srcs::SrcA,
        0 /*AddrMode*/,
        0 /*CfgContextCntInc*/,
        0 /*CfgContextId*/,
        0 /*AddrCntContextId*/,
        1 /*OvrdThreadId*/,
        0 /*SetDatValid*/,
        ckernel::p_unpacr::RAREFYB_DISABLE,
        0 /*ZeroWrite2*/,
        0 /*AutoIncContextID*/,
        0 /*RowSearch*/,
        0 /*SearchCacheFlush*/,
        1 /*Last*/);
    ckernel::t6_semaphore_get(ckernel::semaphore::UNPACK_SYNC);
    // unpack_to_dest_tile_done's restores of this context, once the unpack is done, without its post to the math
    // thread.
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::UNPACK0);
    if (unp_cfg_context == 0)
    {
        ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
        ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    }
    else
    {
        ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
        ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
    }
    ckernel::unpacker::switch_config_context(unp_cfg_context);

    // The words, 32-bit, in the formats the page is configured for.
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::UNPACK0);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(0);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(in_format);
    ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(out_format);
    TT_SETADCXX(ckernel::p_setadc::UNP_A, words - 1, 0 /*x_start*/);
    TTI_SETADCZW(ckernel::p_setadc::UNP_AB, 0 /*Ch1_W*/, 0 /*Ch1_Z*/, 0 /*Ch0_W*/, 0 /*Ch0_Z*/, 0b1111 /*BitMask*/);
    ckernel::unpacker::wait_for_next_context(2 /*num_contexts*/);
    cfg[unp_cfg_context == 0 ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32] =
        address + static_cast<std::uint32_t>((static_cast<std::int32_t>(words_offset) + words_shift) / 16);
    ckernel::semaphore_post(ckernel::semaphore::UNPACK_SYNC);
    {
        // set_dst_write_addr with the rows past the tile.
        const std::uint32_t dst_byte_addr = 16 * (4 + ckernel::mailbox_read(ckernel::ThreadId::MathThreadId) + words_offset / 64);
        TTI_SETC16(SRCA_SET_Base_ADDR32, 0 /*setc16_value*/);
        TT_SETDMAREG(
            0 /*Payload_SigSelSize*/,
            LOWER_HALFWORD(ckernel::unpacker::canonical_unpA_z_stride(out_format) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
            0 /*SetSignalsMode*/,
            LO_16(ckernel::p_gpr_unpack::TMP_LO));
        TTI_WRCFG(ckernel::p_gpr_unpack::TMP_LO, ckernel::p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
        if (unp_cfg_context == 0)
        {
            ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
            ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dst_byte_addr);
        }
        else
        {
            ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
            ckernel::cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dst_byte_addr);
        }
    }
    TTI_STALLWAIT(ckernel::p_stall::STALL_UNPACK, ckernel::p_stall::TRISC_CFG);
    TTI_UNPACR(
        ckernel::p_srcs::SrcA,
        0 /*AddrMode*/,
        0 /*CfgContextCntInc*/,
        0 /*CfgContextId*/,
        0 /*AddrCntContextId*/,
        1 /*OvrdThreadId*/,
        0 /*SetDatValid*/,
        ckernel::p_unpacr::RAREFYB_DISABLE,
        0 /*ZeroWrite2*/,
        0 /*AutoIncContextID*/,
        0 /*RowSearch*/,
        0 /*SearchCacheFlush*/,
        1 /*Last*/);
    ckernel::t6_semaphore_get(ckernel::semaphore::UNPACK_SYNC);
    ckernel::unpacker::unpack_to_dest_tile_done(unp_cfg_context, out_format);
    ckernel::unpacker::switch_config_context(unp_cfg_context);
    TT_SETADCXX(ckernel::p_setadc::UNP_A, x_end, 0 /*x_start*/);
}
