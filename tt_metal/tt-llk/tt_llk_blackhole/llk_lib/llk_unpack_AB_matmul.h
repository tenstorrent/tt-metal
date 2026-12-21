// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "llk_assert.h"
#include "llk_matmul_forms.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_unpack.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// The auto_ttsync mode of the matmul unpack: a mode, not a flag. 0 is Auto TTSync off: the unpack polls for a free context.
inline constexpr std::uint32_t LLK_UNPACK_AUTO_TTSYNC_OFF = 0;

// llk_matmul_forms.h restates the tile and DEST geometry of ckernel_defs.h (it includes only llk_defs.h); this header sees both, so it checks them
static_assert(
    matmul_tile_dim == TILE_R_DIM && matmul_tile_dim == TILE_C_DIM && matmul_dest_tiles_fp16 == DEST_NUM_TILES_FP16,
    "llk_matmul_forms.h restates TILE_R_DIM, TILE_C_DIM and DEST_NUM_TILES_FP16 of ckernel_defs.h: update both");
// Reuse direction (ct_dim >= rt_dim) the unpack MOP was programmed for; written and read only under LLK asserts.
inline bool unpack_matmul_init_reuse_a = true;

// A kernel whose matmul calls run the ttsync unpack calls _llk_unpack_AB_matmul_ttsync_enable_ before it runs and
// _llk_unpack_AB_matmul_ttsync_restore_ after it (the compute API does, through LLK_KERNEL_ENTER and LLK_KERNEL_EXIT), so a matmul init does nothing for it.
#define LLK_UNPACK_AB_MATMUL_TTSYNC_RESTORE 1

// RESOURCEDECL(linger_time, resources, op_class) of the MOP and REPLAY op classes: the default declaration (all resources) is restored after the kernel; while
// the row GPR stores are tracked the declaration omits the GPR resources, since the unpack MOP and replay never read the address GPRs
constexpr std::uint32_t ttsync_linger_time           = 1;
constexpr std::uint32_t ttsync_resources_default     = 0x1FF;
constexpr std::uint32_t ttsync_resources_without_gpr = 0x19F;
constexpr std::uint32_t ttsync_op_class_mop          = 13;
constexpr std::uint32_t ttsync_op_class_replay       = 14;

/**
 * @brief Turn Auto TTSync on for the row address stores of the matmul unpack (auto_ttsync != 0).
 *
 * Declares the MOP and REPLAY op classes without the GPR resources, enables TTSync tracking of the GPRs and the Tensix instructions, and drains so that the
 * enable takes effect.
 * @note Call it once before the kernel runs (the TRISC wrapper does) and pair it with @ref _llk_unpack_AB_matmul_ttsync_restore_ after the kernel.
 */
inline void _llk_unpack_AB_matmul_ttsync_enable_()
{
#if !defined(TT_METAL_TTSIM) // RESOURCEDECL and Auto TTSync setup; where it is compiled out, the matmul unpack polls
    TTI_RESOURCEDECL(ttsync_linger_time, ttsync_resources_without_gpr, ttsync_op_class_mop);
    TTI_RESOURCEDECL(ttsync_linger_time, ttsync_resources_without_gpr, ttsync_op_class_replay);
    set_ttsync_enables<TRACK_GPR | TRACK_TENSIX_INSTRUCTIONS>();
    // the enable takes effect only after a drain
    TTI_STALLWAIT(p_stall::STALL_THREAD, p_stall::TRISC_CFG);
    TTI_NOP;
    tensix_sync();
#endif
}

/**
 * @brief Turn Auto TTSync off and restore the default MOP and REPLAY declarations.
 *
 * @note The counterpart of @ref _llk_unpack_AB_matmul_ttsync_enable_: a kernel that enabled it must call this after the kernel, so the next kernel on the
 *       core starts with the default state.
 */
inline void _llk_unpack_AB_matmul_ttsync_restore_()
{
#if !defined(TT_METAL_TTSIM)
    TTI_RESOURCEDECL(ttsync_linger_time, ttsync_resources_default, ttsync_op_class_mop);
    TTI_RESOURCEDECL(ttsync_linger_time, ttsync_resources_default, ttsync_op_class_replay);
    set_ttsync_enables<0>();
    tensix_sync();
#endif
}

/**
 * @brief Set the SrcA address step used to stream matmul in1 columns.
 *
 * tile_size is in unpacker L1 address units (16-byte words), not bytes. Only the
 * column-streaming path (ct_dim >= rt_dim, no in1 kernel broadcast) uses this step.
 * A stride of one restores the normal contiguous-tile step.
 */
inline void _llk_unpack_AB_matmul_set_in1_column_stride_(const std::uint32_t tile_size, const std::uint32_t stride_tiles)
{
    LLK_ASSERT(tile_size > 0 && tile_size <= 0xffff, "Matmul tile size must fit the SrcA address-step register");
    LLK_ASSERT(stride_tiles > 0 && stride_tiles <= 0xffff / tile_size, "Matmul column stride must fit the SrcA address-step register");
    TT_SETDMAREG(0, LOWER_HALFWORD(tile_size * stride_tiles), 0, LO_16(p_gpr_unpack::TILE_SIZE_A));
}

/**
 * Whether a source data format is one the 8-bit stream body serves: the block float formats of 8 bits per datum or less that the tests run
 * (test_unpack_matmul.py STREAM_NARROW_COMBINATIONS, test_matmul_in1_column_stride.py).
 *
 * @param unpack_src_format: The unpacker source format of a CB (a DataFormat value).
 * @return true for Bfp8_b and Bfp4_b.
 */
inline constexpr bool _llk_unpack_AB_matmul_narrow_format_(const std::uint32_t unpack_src_format)
{
    switch (unpack_src_format)
    {
        case to_underlying(DataFormat::Bfp8_b):
        case to_underlying(DataFormat::Bfp4_b):
            return true;
        default:
            return false;
    }
}

/**
 * @brief Program the matmul's unpack MOP: template 0 without B or halo, every MOP register written as main writes it.
 *
 * @param context_0_instr: The instruction the MOP runs while the config context is 0.
 * @param context_1_instr: The instruction the MOP runs while the config context is 1.
 */
inline void _llk_unpack_AB_matmul_program_mop_(const std::uint32_t context_0_instr, const std::uint32_t context_1_instr)
{
    ckernel_unpack_template tmp = ckernel_unpack_template(false, false, context_0_instr, 0, 0, 0, context_1_instr, 0, 0);
    tmp.program();
}

/**
 * Whether the operand a matmul streams is one of the narrow formats (_llk_unpack_AB_matmul_narrow_format_): the stream_narrow template argument of @ref _llk_unpack_AB_matmul_init_.
 * @param dest_max_tiles: The 32x32 tiles DEST holds in the kernel's sync and accumulation mode (get_dest_max_tiles); only
 *                        a full-sync 16-bit DEST (16 tiles) takes the 8-bit body, since at half sync it delays
 *                        every DEST section wherever the math thread bounds the matmul.
 * @param unpB_face_r_dim: Face rows of in0; a tile of 4 rows or fewer with fewer than 8 tiles in a row runs the math thread
 *                         at its floor on the default body, which the 8-bit body only delays, and a tile of 8 rows keeps the
 *                         default body, which streams it faster.
 * @param hifi4: A single tile at HiFi4 is bound by the math thread, which the 8-bit body only delays.
 * @param lofi: A column of tiles streamed through SrcB at LoFi reads slower on the 8-bit body than on main's.
 */
inline constexpr bool _llk_unpack_AB_matmul_stream_narrow_(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t unpA_src_format,
    const std::uint32_t unpB_src_format,
    const std::uint32_t dest_max_tiles,
    const std::uint32_t unpB_face_r_dim = 16,
    const bool hifi4                    = false,
    const bool lofi                     = false)
{
    return dest_max_tiles > 8 && (unpB_face_r_dim > 8 || (unpB_face_r_dim <= 4 && ct_dim >= 8)) && !(hifi4 && ct_dim == 1 && rt_dim == 1) &&
           !(lofi && ct_dim == 1 && rt_dim > 1) &&
           ((ct_dim >= rt_dim) ? _llk_unpack_AB_matmul_narrow_format_(unpA_src_format) : _llk_unpack_AB_matmul_narrow_format_(unpB_src_format));
}

// The instruction counts of the streamed tile body below; the MOP config sums them for the replay length
inline constexpr std::uint32_t narrow_group_len_partial = 4; // UNPACR_NOP, two UNPACR, SETADCZW
inline constexpr std::uint32_t narrow_group_len_full    = 1; // one UNPACR
inline constexpr std::uint32_t narrow_advance_len       = 3; // STALLWAIT, WRCFG, CFGSHIFTMASK, or three NOPs
inline constexpr std::uint32_t narrow_nop_len           = 1; // the closing NOP

/**
 * Record the 8-bit replay body for one streamed tile of a matmul row: the UNPACR group, the address advance and the NOP.
 *
 * @tparam SRC: The unpacker source, p_srcs::SrcA or p_srcs::SrcB.
 * @tparam CFG_REG: The base address config register of the config context the copy of the body serves.
 * @tparam STRIDE_GPR: The GPR that holds the tile size, copied to SCRATCH_SEC0_val for each tile's address step.
 * @tparam ADVANCE: true advances the base address (CFGSHIFTMASK); false keeps the length with NOPs (kernel broadcast of 1).
 * @param partial_face: Unpack the tile face by face (a tile shorter than 32 rows).
 */
template <std::uint32_t SRC, std::uint32_t CFG_REG, std::uint32_t STRIDE_GPR, bool ADVANCE>
inline void _llk_unpack_AB_matmul_narrow_tile_body_(const bool partial_face)
{
    if (partial_face)
    {
        TTI_UNPACR_NOP(SRC, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_UNPACR(SRC, 0b00010001, 0, 0, 0, 1 /*Set OvrdThreadId*/, 0 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
        TTI_UNPACR(SRC, 0b00010001, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
        TTI_SETADCZW((SRC == p_srcs::SrcA) ? p_setadc::UNP_A : p_setadc::UNP_B, 0, 0, 0, 0, 0b0101);
    }
    else
    {
        TTI_UNPACR(SRC, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
    }

    if constexpr (ADVANCE)
    {
        // CFG_REG += SCRATCH_SEC0_val; the stride is copied from the GPR every tile, so it follows a data format reconfig
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
        TTI_WRCFG(STRIDE_GPR, p_cfg::WRCFG_32b, SCRATCH_SEC0_val_ADDR32);
        TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0, CFG_REG);
    }
    else
    {
        // keep the length of the address advance
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }
    // The config write takes two cycles and the next UNPACR must see the new base address.
    TTI_NOP;
}

/**
 * The 8-bit form of @ref _llk_unpack_AB_matmul_mop_config_: the streamed operand's address advances with one
 * CFGSHIFTMASK per tile.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled; only 0 or 1 here).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled; only 0 or 1 here).
 * @param ct_dim: Number of column tiles in the output block; ct_dim >= rt_dim streams in1 (SrcA), else in0 (SrcB).
 * @param rt_dim: Number of row tiles in the output block.
 * @param unpA_partial_face: in1 is unpacked face by face.
 * @param unpB_partial_face: in0 is unpacked face by face.
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0>
inline void _llk_unpack_AB_matmul_narrow_mop_config_(
    const std::uint32_t ct_dim, const std::uint32_t rt_dim, const bool unpA_partial_face, const bool unpB_partial_face)
{
    const bool reuse_a             = ct_dim >= rt_dim;
    const bool stream_partial_face = reuse_a ? unpA_partial_face : unpB_partial_face;
    // two copies of the streamed tile body, one per config context: UNPACR group, address advance and NOP
    const std::uint32_t replay_buf_run_len =
        (stream_partial_face ? narrow_group_len_partial : narrow_group_len_full) + narrow_advance_len + narrow_nop_len;
    const std::uint32_t replay_buf_prog_len = 2 * replay_buf_run_len;

    if (reuse_a)
    {
        static_assert(kernel_broadcast_b <= 1, "kernel_broadcast>1 on matmul input 1 is not supported with reuse enabled");
        constexpr bool advance = (kernel_broadcast_b != 1);
        load_replay_buf(
            0,
            replay_buf_prog_len,
            [unpA_partial_face]
            {
                _llk_unpack_AB_matmul_narrow_tile_body_<p_srcs::SrcA, THCON_SEC0_REG3_Base_address_ADDR32, p_gpr_unpack::TILE_SIZE_A, advance>(
                    unpA_partial_face);
                _llk_unpack_AB_matmul_narrow_tile_body_<p_srcs::SrcA, THCON_SEC0_REG3_Base_cntx1_address_ADDR32, p_gpr_unpack::TILE_SIZE_A, advance>(
                    unpA_partial_face);
            });
    }
    else
    {
        static_assert(kernel_broadcast_a <= 1, "kernel_broadcast>1 on matmul input 0 is not supported with reuse enabled");
        constexpr bool advance = (kernel_broadcast_a != 1);
        load_replay_buf(
            0,
            replay_buf_prog_len,
            [unpB_partial_face]
            {
                _llk_unpack_AB_matmul_narrow_tile_body_<p_srcs::SrcB, THCON_SEC1_REG3_Base_address_ADDR32, p_gpr_unpack::TMP_LO, advance>(unpB_partial_face);
                _llk_unpack_AB_matmul_narrow_tile_body_<p_srcs::SrcB, THCON_SEC1_REG3_Base_cntx1_address_ADDR32, p_gpr_unpack::TMP_LO, advance>(
                    unpB_partial_face);
            });
    }

    _llk_unpack_AB_matmul_program_mop_(TT_OP_REPLAY(0, replay_buf_run_len, 0, 0), TT_OP_REPLAY(replay_buf_run_len, replay_buf_run_len, 0, 0));
}

/**
 * @brief Program the unpacker MOP/replay buffer for a matmul operand unpack.
 *
 * Builds a replay buffer that unpacks the streamed (non-reused) operand and advances its L1 base
 * address by one tile each step. Which operand is reused versus streamed is chosen by comparing
 * ct_dim and rt_dim (reuse_a = ct_dim >= rt_dim); operand A maps to SrcB and operand B to SrcA.
 * The address bump is suppressed under kernel broadcast.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @tparam stream_z: Faces of an in1 tile for a dense in1 whose tiles the unpack Z counter steps (INCADCZW) instead of a base
 *                   address write per tile: 2 or 4 and the in1 face count; 0 for the per tile base address.
 * @tparam reuse_dir: The held operand (matmul_reuse_a): 0 holds the operand that ct_dim >= rt_dim picks, 1 holds in0, 2 holds
 *                    in1, 3 the direction the init recorded at run time.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB).
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA).
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, std::uint32_t stream_z = 0, std::uint32_t reuse_dir = 0>
inline void _llk_unpack_AB_matmul_mop_config_(
    const std::uint32_t ct_dim, const std::uint32_t rt_dim, const ckernel::TensorShape in0_tensor_shape, const ckernel::TensorShape in1_tensor_shape)
{
    // in0/inA - loaded to SrcB
    // in1/inB - loaded to SrcA
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_mop_config_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_mop_config_", in1_tensor_shape);
    const bool unpA_partial_face = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
    const bool unpB_partial_face = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);

    const bool reuse_a                      = matmul_reuse_a<reuse_dir>(ct_dim, rt_dim);
    // the Z step of INCADCZW is a three bit field: stream_z is the faces of one in1 tile
    static_assert(stream_z == 0 || stream_z == 2 || stream_z == 4, "stream_z is the faces of an in1 tile: 2 or 4");
    LLK_ASSERT(stream_z == 0 || stream_z == in1_tensor_shape.total_num_faces(), "matmul: stream_z differs from the in1 face count");
    if constexpr (stream_z != 0 && kernel_broadcast_b != 1)
    {
        if (reuse_a && !unpA_partial_face)
        {
            // dense in1 tiles back to back: the Z counter steps one tile (stream_z faces) per UNPACR, no config read and write
            load_replay_buf(
                0,
                4,
                []
                {
                    TTI_UNPACR(
                        p_srcs::SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
                    TTI_INCADCZW(p_setadc::UNP_A, 0, 0, 0, stream_z);
                    TTI_UNPACR(
                        p_srcs::SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
                    TTI_INCADCZW(p_setadc::UNP_A, 0, 0, 0, stream_z);
                });
            _llk_unpack_AB_matmul_program_mop_(TT_OP_REPLAY(0, 2, 0, 0), TT_OP_REPLAY(2, 2, 0, 0));
            return;
        }
    }
    const std::uint32_t replay_buf_prog_len = (reuse_a && unpA_partial_face) ? 18 : ((!reuse_a && unpB_partial_face) ? 18 : 12);
    const std::uint32_t replay_buf_run_len  = replay_buf_prog_len / 2;

    if (reuse_a)
    {
        static_assert(kernel_broadcast_b <= 1, "kernel_broadcast>1 on matmul input 1 is not supported with reuse enabled");
        load_replay_buf(
            0,
            replay_buf_prog_len,
            // Lambda function to set up replay buffer
            [unpA_partial_face]
            {
                if (unpA_partial_face)
                {
                    TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
                    TTI_UNPACR(
                        p_srcs::SrcA,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        0 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_UNPACR(
                        p_srcs::SrcA,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        1 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0101); // Set ch0_z=0, ch1_z=0
                }
                else
                {
                    TTI_UNPACR(
                        p_srcs::SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
                }
                if constexpr (kernel_broadcast_b == 1)
                {
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                }
                else
                {
                    TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC0_REG3_Base_address_ADDR32);
                    TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TILE_SIZE_A);
                    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                    TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
                }
                // Added to ensure WRCFG instruction has finished, since it takes 2 cycles.
                TTI_NOP;

                if (unpA_partial_face)
                {
                    TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
                    TTI_UNPACR(
                        p_srcs::SrcA,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        0 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_UNPACR(
                        p_srcs::SrcA,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        1 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0101); // Set ch0_z=0, ch1_z=0
                }
                else
                {
                    TTI_UNPACR(
                        p_srcs::SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
                }
                if constexpr (kernel_broadcast_b == 1)
                {
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                }
                else
                {
                    TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
                    TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TILE_SIZE_A);
                    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                    TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
                }
                // Added to ensure WRCFG instruction has finished, since it takes 2 cycles.
                TTI_NOP;
            });
    }
    else
    {
        static_assert(kernel_broadcast_a <= 1, "kernel_broadcast>1 on matmul input 0 is not supported with reuse enabled");
        load_replay_buf(
            0,
            replay_buf_prog_len,
            // Lambda function to set up replay buffer
            [unpB_partial_face]
            {
                if (unpB_partial_face)
                {
                    TTI_UNPACR_NOP(p_srcs::SrcB, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
                    TTI_UNPACR(
                        p_srcs::SrcB,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        0 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_UNPACR(
                        p_srcs::SrcB,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        1 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101); // Set ch0_z=0, ch1_z=0
                }
                else
                {
                    TTI_UNPACR(
                        p_srcs::SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
                }
                if constexpr (kernel_broadcast_a == 1)
                {
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                }
                else
                {
                    TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC1_REG3_Base_address_ADDR32);
                    TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP_LO);
                    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                    TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC1_REG3_Base_address_ADDR32);
                }
                // Added to ensure WRCFG instruction has finished, since it takes 2 cycles.
                TTI_NOP;

                if (unpB_partial_face)
                {
                    TTI_UNPACR_NOP(p_srcs::SrcB, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
                    TTI_UNPACR(
                        p_srcs::SrcB,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        0 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_UNPACR(
                        p_srcs::SrcB,
                        0b00010001,
                        0,
                        0,
                        0,
                        1 /*Set OvrdThreadId*/,
                        1 /*Set Dvalid*/,
                        p_unpacr::RAREFYB_DISABLE,
                        0,
                        0 /* Set ContextIdInc */,
                        0,
                        0,
                        1);
                    TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101); // Set ch0_z=0, ch1_z=0
                }
                else
                {
                    TTI_UNPACR(
                        p_srcs::SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
                }
                if constexpr (kernel_broadcast_a == 1)
                {
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                }
                else
                {
                    TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
                    TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP_LO);
                    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                    TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
                }
                // Added to ensure WRCFG instruction has finished, since it takes 2 cycles.
                TTI_NOP;
            });
    }

    _llk_unpack_AB_matmul_program_mop_(TT_OP_REPLAY(0, replay_buf_run_len, 0, 0), TT_OP_REPLAY(replay_buf_run_len, replay_buf_run_len, 0, 0));
}

/**
 * @brief Initialize the unpacker for a matmul (A x B) operation.
 *
 * Re-enables within-face transpose if needed, programs per-unpacker datum counts (full-tile or
 * face-by-face for partial faces), stashes kt_dim into a GPR for tile-size scaling, and programs the matmul MOP
 * with the address advance the streamed operand's format calls for.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @tparam auto_ttsync: 0 polls for a free context before each row (main's unpack). Non-zero writes each row's base addresses through two GPRs and WRCFG
 *                 under Auto TTSync instead, which needs @ref _llk_unpack_AB_matmul_ttsync_enable_ to be active (the compute API brackets the
 *                 kernel with it and @ref _llk_unpack_AB_matmul_ttsync_restore_; the tt-llk harness does the same). 2 also skips the UNPACK_SYNC
 *                 post and the SEMGET, which holds only when every unpack call of the kernel is a ttsync row. Pass the same value to the execute.
 * @tparam stream_narrow: The value of @ref _llk_unpack_AB_matmul_stream_narrow_; true advances the streamed operand's
 *                        address with one CFGSHIFTMASK.
 * @tparam stream_z: As in @ref _llk_unpack_AB_matmul_mop_config_; pass the same value to the execute.
 * @tparam reuse_dir: As in @ref _llk_unpack_AB_matmul_mop_config_; pass the same value to the execute. A forced direction
 *                    needs the per row unpack with the default stream (stream_narrow, stream_z and auto_ttsync off).
 * @param transpose: Nonzero to enable within-face (16x16) transpose for SrcA.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB). A tile shorter than 32 rows is unpacked face by face.
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA). A tile shorter than 32 rows is unpacked face by face.
 * @param held_a: The operand a reuse_dir 3 block holds, 0 in1 (SrcA) or 1 in0 (SrcB); read only with reuse_dir 3. It is kept for this
 *        thread's calls (matmul_runtime_reuse_a), and the math thread's init must be given the same value.
 * @note Call @ref _llk_unpack_AB_matmul_uninit_ to restore the modified datum-count state.
 * @note With auto_ttsync, run a new init after any unpack config write, and while the form is on let no RISC store target a
 *       GPR that a MOP or replay uses.
 * @ref _llk_unpack_AB_matmul_ is the matching execute call.
 * @ref _llk_math_matmul_init_ is the matching init on the math thread (consumes SrcA/SrcB).
 */
template <
    std::uint32_t kernel_broadcast_a = 0,
    std::uint32_t kernel_broadcast_b = 0,
    std::uint32_t auto_ttsync        = LLK_UNPACK_AUTO_TTSYNC_OFF,
    bool stream_narrow               = false,
    std::uint32_t stream_z           = 0,
    std::uint32_t reuse_dir          = 0>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_init_(
    const std::uint32_t transpose               = 0,
    const std::uint32_t ct_dim                  = 1,
    const std::uint32_t rt_dim                  = 1,
    const std::uint32_t kt_dim                  = 1,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const matmul_held_a_arg<reuse_dir> held_a   = {})
{
    LLK_ASSERT(reuse_dir != 3 || held_a <= 1, "matmul: a reuse_dir 3 init is given the held operand as held_a (0 holds in1, 1 holds in0)");
    matmul_init_held_a<reuse_dir>(held_a);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_init_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_init_", in1_tensor_shape);
    // Unpacker A feeds SrcA from in1; unpacker B feeds SrcB from in0.
    const std::uint32_t unpA_face_r_dim = in1_tensor_shape.face_r_dim;
    const std::uint32_t unpB_face_r_dim = in0_tensor_shape.face_r_dim;
    const std::uint32_t unpA_num_faces  = in1_tensor_shape.total_num_faces();
    const std::uint32_t unpB_num_faces  = in0_tensor_shape.total_num_faces();
    const bool unpA_partial_face        = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
    const bool unpB_partial_face        = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);

    LLK_ASSERT(unpA_num_faces == 1 || unpA_num_faces == 2 || unpA_num_faces == 4, "unpA_num_faces must be 1, 2, or 4");
    LLK_ASSERT(unpB_num_faces == 1 || unpB_num_faces == 2 || unpB_num_faces == 4, "unpB_num_faces must be 1, 2, or 4");
    // 16x16 matmul not supported - no dedicated math path; falls to 32x32 default which is incorrect for < 4 faces
    LLK_ASSERT(!(unpA_num_faces == 1 && unpB_num_faces == 1), "16x16 by 16x16 matmul is not supported");

    if constexpr (auto_ttsync)
    {
        // the polling unpack's per row STALLWAIT(STALL_UNPACK, TRISC_CFG) also ordered the RISC cfg[] stores of the unpack configuration
        // (hw_configure) before the first UNPACR; the ttsync rows have no such stall, so the init orders them once
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    }

    // also turn on within_face_16x16_transpose if it was turned off by datacopy at runtime
    // on WH, the unpacker performs both transpose of faces as well as transpose each face.
    // the former is configured in mop, the latter is configured in cfg register in hw_configure
    // in large matmul, datacopy will disable the transpose of faces, so we need it turn it back on for matmul.
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(transpose);

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);

    if (unpA_partial_face)
    {
        // Do face by face unpacking. Need to program correct face dim
        // to compute address of the next face
        config_unpacker_x_end<p_setadc::UNP_A>(unpA_face_r_dim);
    }
    else
    {
        const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1;
        TT_SETADCXX(p_setadc::UNP_A, unpA_x_end, 0x0);
    }

    if (unpB_partial_face)
    {
        // Do face by face unpacking. Need to program correct face dim
        // to compute address of the next face
        config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);
    }
    else
    {
        // Do full tile unpacking. No need to program face dim
        // as address counter pointing to the face is not incremented
        const std::uint32_t unpB_x_end = unpB_num_faces * unpB_face_r_dim * FACE_C_DIM - 1;
        TT_SETADCXX(p_setadc::UNP_B, unpB_x_end, 0x0);
    }

    TT_SETDMAREG(0, LOWER_HALFWORD(kt_dim), 0, LO_16(p_gpr_unpack::KT_DIM)); // store kt_dim to gpr for scaling tile size

    static_assert(
        reuse_dir == 0 || reuse_dir == matmul_reuse_dir_per_call || (!stream_narrow && stream_z == 0 && !auto_ttsync),
        "a forced reuse direction runs on the per-row unpack with the default stream");
    matmul_record_init_reuse_a<reuse_dir>(ct_dim, rt_dim);
    LLK_ASSERT_BLOCK(unpack_matmul_init_reuse_a = matmul_reuse_a<reuse_dir>(ct_dim, rt_dim));
    if constexpr (stream_narrow)
    {
        _llk_unpack_AB_matmul_narrow_mop_config_<kernel_broadcast_a, kernel_broadcast_b>(ct_dim, rt_dim, unpA_partial_face, unpB_partial_face);
    }
    else
    {
        _llk_unpack_AB_matmul_mop_config_<kernel_broadcast_a, kernel_broadcast_b, stream_z, reuse_dir>(ct_dim, rt_dim, in0_tensor_shape, in1_tensor_shape);
    }
}

/**
 * @brief No-op after a matmul operation.
 *
 * x-start/x-end is transient and reprogrammed by the next operation's init (see tt-llk#1036), so
 * there is nothing to restore here.
 *
 * @note Call @ref _llk_unpack_AB_matmul_init_ before this function.
 */
inline void _llk_unpack_AB_matmul_uninit_()
{
}

/**
 * @brief The hoist_rows argument of @ref _llk_unpack_AB_matmul_ for the keys a kernel fixes at compile time.
 *
 * Where the composed run is bound by the pack, a shorter unpack call only moves the hand-off between the threads and
 * can lose; @ref matmul_default_form holds the measured choice.
 */
template <MathFidelity math_fidelity, DstSync dst_sync, bool fp32_dest = false, std::uint32_t kt_per_section = 0, DataFormat out_format = DataFormat::Invalid>
constexpr bool unpack_AB_matmul_hoist_rows()
{
    constexpr char form = matmul_default_form<math_fidelity, dst_sync, fp32_dest, kt_per_section, out_format>();
    return form == 'h' || form == 'R';
}

/**
 * @brief Unpack the operand tiles for a matmul (A x B) into SrcA and SrcB.
 *
 * Iterates over the reused dimension, computing per-tile L1 addresses (with optional kernel-
 * broadcast wraparound and kt_dim striding), and unpacks operand A to SrcB / operand B to SrcA
 * for each step while synchronizing through the unpack semaphore and config-context switching.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @tparam auto_ttsync: The value passed to @ref _llk_unpack_AB_matmul_init_.
 * @tparam dest_max_tiles: The 32x32 tiles DEST holds in the kernel's sync and accumulation mode (get_dest_max_tiles), which
 *                         bounds the tiles of a row.
 * @tparam hoist_rows: Compute the row invariants once per call on the poll path; see @ref unpack_AB_matmul_hoist_rows. The default is false, the
 *                     per-row offset multiply of the unhoisted body, which is right in every cell. The compute API passes the choice per call:
 *                     true for the keyed cells whose form table hoists and for an unkeyed call at LoFi or with a 16-bit DEST (above LoFi with a
 *                     32-bit DEST, HiFi2 blocks of 2x2 and 1x2 tiles measured slower hoisted); a test that runs the hoisted body passes true.
 * @tparam max_row_tiles: The most tiles a row of the call can have; 8 or fewer needs only the low byte of the context 1 zmask.
 * @param base_address_a: L1 base address of operand A's tile buffer.
 * @param base_address_b: L1 base address of operand B's tile buffer.
 * @param tile_index_a: Starting tile index into operand A.
 * @param tile_index_b: Starting tile index into operand B.
 * @param tile_size_a: Size of one operand A tile, used to compute per-tile offsets.
 * @param tile_size_b: Size of one operand B tile, used to compute per-tile offsets.
 * @param in0_tensor_shape: Tile shape of in0 (operand A, loaded to SrcB); must match the init call.
 * @param in1_tensor_shape: Tile shape of in1 (operand B, loaded to SrcA); must match the init call.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @tparam one_tile_calls: A 1x1 row whose streamed operand is a whole face unpacks with one direct UNPACR and skips the MOP's
 *                        address advance, so every call must write both base addresses (the next call does).
 * @tparam stream_z: The value passed to @ref _llk_unpack_AB_matmul_init_.
 * @tparam reuse_dir: The value passed to @ref _llk_unpack_AB_matmul_init_; the call's held operand follows it (matmul_call_reuse_a).
 * @param held_a: The held operand of a reuse_dir 3 call: 1 holds in0, 0 holds in1, matmul_held_a_init the one the init
 *                recorded; the other directions ignore it.
 * @note A call runs the held operand the init programmed (matmul_init_reuse_a for reuse_dir 0); a block whose ct_dim >= rt_dim
 *       picks the other one is reported by an LLK assert.
 * @note Call @ref _llk_unpack_AB_matmul_init_ with matching template args before this function, and
 *       @ref _llk_unpack_AB_matmul_uninit_ after it to restore modified state.
 * @ref _llk_math_matmul_ on the math thread consumes the SrcA/SrcB tiles unpacked here.
 */
template <
    std::uint32_t kernel_broadcast_a = 0,
    std::uint32_t kernel_broadcast_b = 0,
    std::uint32_t auto_ttsync        = LLK_UNPACK_AUTO_TTSYNC_OFF,
    std::uint32_t dest_max_tiles     = DEST_NUM_TILES_FP16,
    bool hoist_rows                  = false,
    std::uint32_t max_row_tiles      = dest_max_tiles,
    std::uint32_t stream_z           = 0,
    std::uint32_t reuse_dir          = 0,
    bool one_tile_calls              = false>
inline void _llk_unpack_AB_matmul_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    std::uint32_t ct_dim                        = 1,
    const std::uint32_t rt_dim                  = 1,
    const std::uint32_t kt_dim                  = 1,
    const std::uint32_t held_a                  = matmul_held_a_init)
{
    // In0/InA -> srcB (supports partial face)
    // In1/InB -> srcA
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_matmul_", in1_tensor_shape);
#if defined(TT_METAL_TTSIM)
    // without Auto TTSync a row's GPR stores would overtake the previous row's WRCFGs: run the polling unpack
    if constexpr (auto_ttsync != 0)
    {
        _llk_unpack_AB_matmul_<kernel_broadcast_a, kernel_broadcast_b, 0, dest_max_tiles, hoist_rows, max_row_tiles, stream_z, reuse_dir, one_tile_calls>(
            base_address_a,
            base_address_b,
            tile_index_a,
            tile_index_b,
            tile_size_a,
            tile_size_b,
            in0_tensor_shape,
            in1_tensor_shape,
            ct_dim,
            rt_dim,
            kt_dim,
            held_a);
        return;
    }
#endif

    volatile std::uint32_t* cfg = get_cfg_pointer(); // get pointer to registers for current state ID

    static_assert(
        reuse_dir == 0 || reuse_dir == matmul_reuse_dir_per_call || (!auto_ttsync && stream_z == 0),
        "a forced reuse direction runs on the per-row unpack with the default stream");
    const bool reuse_a        = matmul_call_reuse_a<reuse_dir>(ct_dim, rt_dim, held_a);
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;
    LLK_ASSERT(matmul_call_block_reuse_a<reuse_dir>(ct_dim, rt_dim, held_a) == unpack_matmul_init_reuse_a, "matmul: ct_dim >= rt_dim differs from the init's; re-init for a block of the other reuse direction");
    static_assert(
        max_row_tiles <= dest_max_tiles && max_row_tiles <= 16, "matmul: max_row_tiles above the DEST capacity or the 16 bit zmask");
    LLK_ASSERT((reuse_a ? ct_dim : rt_dim) <= max_row_tiles, "matmul: a row has more tiles than the context 1 mask covers");
    // a bit per tile of the row: 0xff covers rows of up to 8 tiles
    constexpr std::uint32_t context_1_zmask = (max_row_tiles > 8) ? 0xffff : 0xff;
    // Only one operand is unpacked here (in0 when reusing A, else in1). One flag instead of two keeps the TRISC
    // loop free of extra live registers.
    const bool partial_face = ckernel::matmul_unpack_face_by_face(reuse_a ? in0_tensor_shape : in1_tensor_shape);
    const bool unpA_partial_face = ckernel::matmul_unpack_face_by_face(in1_tensor_shape);
    // read by the two-row assert and the one-tile call test
    const bool unpB_partial_face = ckernel::matmul_unpack_face_by_face(in0_tensor_shape);

    if (!reuse_a)
    {
        TTI_MULDMAREG(0, p_gpr_unpack::TMP_LO, p_gpr_unpack::TILE_SIZE_B, p_gpr_unpack::KT_DIM);
    }

    // The poll path computes its row invariants once: on short rows the unpack thread waits on its RISC's instruction count
    constexpr bool hoisted     = hoist_rows && !auto_ttsync && kernel_broadcast_a == 0 && kernel_broadcast_b == 0;
    std::uint32_t address_a    = base_address_a + tile_size_a * tile_index_a;
    std::uint32_t address_b    = base_address_b + tile_size_b * tile_index_b;
    const std::uint32_t mop_0  = TT_OP_MOP(0, (reuse_a ? ct_dim : rt_dim) - 1, 0);
    const std::uint32_t mop_1  = mop_0 | context_1_zmask;

    if constexpr (matmul_two_row<reuse_dir>())
    {
        static_assert(kernel_broadcast_a == 0 && kernel_broadcast_b == 0, "the two-row scheme has no kernel broadcast");
        LLK_ASSERT(!unpA_partial_face && !unpB_partial_face, "matmul: the two-row scheme needs whole faces");
        // Two held tiles (rows of in0 in SrcB for reuse_dir 4, columns of in1 in SrcA for 6) go to the two banks of their source, then the
        // streamed tiles are unpacked once for both; an odd held dimension ends on one held tile.
        constexpr bool held_b      = reuse_dir == 4;
        const std::uint32_t t_even = t_dim & ~1u;
        for (std::uint32_t t = 0; t < t_even; t += 2)
        {
            const std::uint32_t row_a     = base_address_a + tile_size_a * (tile_index_a + (held_b ? t * kt_dim : 0));
            const std::uint32_t row_b     = base_address_b + tile_size_b * (tile_index_b + (held_b ? 0 : t));
            const std::uint32_t next_held = held_b ? row_a + tile_size_a * kt_dim : row_b + tile_size_b;
            LLK_ASSERT(is_valid_L1_address(next_held), "matmul: second held tile must be in valid L1 memory");

            wait_for_next_context(2);
            _llk_unpack_configure_addresses_(row_b, row_a, cfg);
            semaphore_post(semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            // the held source (SrcB for reuse_dir 4, SrcA for 6): unpack the first held tile, point the base address of its config context at the
            // second one through TMP1 and WRCFG, and unpack that. The stall before the WRCFG waits for the TMP1 writes and for the first UNPACR, which
            // may still wait for its bank; the two NOPs cover the cycles between the config write and the UNPACR that reads it.
            constexpr std::uint32_t held_src    = held_b ? p_srcs::SrcB : p_srcs::SrcA;
            constexpr std::uint32_t held_cfg_c0 = held_b ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32;
            constexpr std::uint32_t held_cfg_c1 = held_b ? THCON_SEC1_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32;
            TTI_UNPACR(held_src, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            TT_SETDMAREG(0, LOWER_HALFWORD(next_held), 0, LO_16(p_gpr_unpack::TMP1));
            TT_SETDMAREG(0, UPPER_HALFWORD(next_held), 0, HI_16(p_gpr_unpack::TMP1));
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON | (held_b ? p_stall::UNPACK1 : p_stall::UNPACK0));
            if (unp_cfg_context == 0)
            {
                TTI_WRCFG(p_gpr_unpack::TMP1, 0, held_cfg_c0);
            }
            else
            {
                TTI_WRCFG(p_gpr_unpack::TMP1, 0, held_cfg_c1);
            }
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(held_src, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            TT_INSN(unp_cfg_context == 0 ? mop_0 : mop_1);
            t6_semaphore_get(semaphore::UNPACK_SYNC);
            switch_config_context(unp_cfg_context);
        }
        if (t_even != t_dim)
        {
            wait_for_next_context(2);
            _llk_unpack_configure_addresses_(
                base_address_b + tile_size_b * (tile_index_b + (held_b ? 0 : t_even)),
                base_address_a + tile_size_a * (tile_index_a + (held_b ? t_even * kt_dim : 0)),
                cfg);
            semaphore_post(semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            if constexpr (held_b)
            {
                TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            }
            else
            {
                TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            }
            TT_INSN(unp_cfg_context == 0 ? mop_0 : mop_1);
            t6_semaphore_get(semaphore::UNPACK_SYNC);
            switch_config_context(unp_cfg_context);
        }
        return;
    }

    for (std::uint32_t t = 0; t < t_dim; t++)
    {
        if constexpr (!hoisted)
        {
            std::uint32_t offset_address_a = tile_size_a * (tile_index_a + (reuse_a ? (t * kt_dim) : (0)));
            std::uint32_t offset_address_b = tile_size_b * (tile_index_b + (reuse_a ? (0) : (t)));
            if constexpr (kernel_broadcast_a > 0)
            {
                offset_address_a = tile_size_a * ((tile_index_a + (reuse_a ? ((t * kt_dim)) : (0))) % kernel_broadcast_a);
            }
            if constexpr (kernel_broadcast_b > 0)
            {
                offset_address_b = tile_size_b * ((tile_index_b + (reuse_a ? (0) : (t))) % kernel_broadcast_b);
            }

            address_a = base_address_a + offset_address_a;
            address_b = base_address_b + offset_address_b;
        }

        if constexpr (auto_ttsync)
        {
            LLK_ASSERT(is_valid_L1_address(address_a), "L1 address_a must be in valid L1 memory region");
            LLK_ASSERT(is_valid_L1_address(address_b), "L1 address_b must be in valid L1 memory region");
            // still counted for the context poll of the kernel's other unpack calls; the SEMGET below releases it
            if constexpr (auto_ttsync != 2)
            {
                semaphore_post(semaphore::UNPACK_SYNC);
            }
            // Auto TTSync holds these stores until the previous row's WRCFGs have read the GPRs
            regfile[p_gpr_unpack::MATMUL_ROW_ADDR_B] = address_b;
            regfile[p_gpr_unpack::MATMUL_ROW_ADDR_A] = address_a;
            if (unp_cfg_context == 0)
            {
                TTI_WRCFG(p_gpr_unpack::MATMUL_ROW_ADDR_B, p_cfg::WRCFG_32b, THCON_SEC0_REG3_Base_address_ADDR32);
                TTI_WRCFG(p_gpr_unpack::MATMUL_ROW_ADDR_A, p_cfg::WRCFG_32b, THCON_SEC1_REG3_Base_address_ADDR32);
            }
            else
            {
                TTI_WRCFG(p_gpr_unpack::MATMUL_ROW_ADDR_B, p_cfg::WRCFG_32b, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
                TTI_WRCFG(p_gpr_unpack::MATMUL_ROW_ADDR_A, p_cfg::WRCFG_32b, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
            }
            TTI_NOP;
        }
        else
        {
            // Wait for free context
            wait_for_next_context(2);

            // Validate and configure addresses (note: address_b goes to SEC0, address_a to SEC1 for matmul)
            _llk_unpack_configure_addresses_(address_b, address_a, cfg);

            semaphore_post(semaphore::UNPACK_SYNC); // Trisc::SEMPOST for context acquire

            // Stall unpacker until pending CFG writes from Trisc have completed
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        }

        if (reuse_a)
        {
            if (partial_face)
            {
                TTI_UNPACR_NOP(p_srcs::SrcB, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
                // Do face by face unpacking
                TTI_UNPACR(
                    p_srcs::SrcB,
                    0b00010001,
                    0,
                    0,
                    0,
                    1 /*Set OvrdThreadId*/,
                    0 /*Set Dvalid*/,
                    p_unpacr::RAREFYB_DISABLE,
                    0,
                    0 /* Set ContextIdInc */,
                    0,
                    0,
                    1);
                TTI_UNPACR(
                    p_srcs::SrcB,
                    0b00010001,
                    0,
                    0,
                    0,
                    1 /*Set OvrdThreadId*/,
                    1 /*Set Dvalid*/,
                    p_unpacr::RAREFYB_DISABLE,
                    0,
                    0 /* Set ContextIdInc */,
                    0,
                    0,
                    1);
                TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101); // Set ch0_z=0, ch1_z=0
            }
            else
            {
                TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            }
        }
        else
        {
            if (partial_face)
            {
                // Do face by face unpacking
                TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
                TTI_UNPACR(
                    p_srcs::SrcA,
                    0b00010001,
                    0,
                    0,
                    0,
                    1 /*Set OvrdThreadId*/,
                    0 /*Set Dvalid*/,
                    p_unpacr::RAREFYB_DISABLE,
                    0,
                    0 /* Set ContextIdInc */,
                    0,
                    0,
                    1);
                TTI_UNPACR(
                    p_srcs::SrcA,
                    0b00010001,
                    0,
                    0,
                    0,
                    1 /*Set OvrdThreadId*/,
                    1 /*Set Dvalid*/,
                    p_unpacr::RAREFYB_DISABLE,
                    0,
                    0 /* Set ContextIdInc */,
                    0,
                    0,
                    1);
                TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0101); // Set ch0_z=0, ch1_z=0
            }
            else
            {
                TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            }
        }

        if (one_tile_calls && ct_dim == 1 && rt_dim == 1 && !(reuse_a ? unpA_partial_face : unpB_partial_face))
        {
            // a one-tile row: the step the MOP runs after its UNPACR is dead (the base address write, or the replay's INCADCZW Z step,
            // which the stream_z reset below undoes), and the next call writes a fresh base
            if (reuse_a)
            {
                TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            }
            else
            {
                TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0 /* Set ContextIdInc */, 0, 0, 1);
            }
        }
        else if constexpr (hoisted)
        {
            TT_INSN(unp_cfg_context == 0 ? mop_0 : mop_1);
        }
        else
        {
            TT_MOP(0, (reuse_a ? ct_dim : rt_dim) - 1, unp_cfg_context == 0 ? 0 : context_1_zmask);
        }

        if constexpr (stream_z != 0 && kernel_broadcast_b != 1)
        {
            if (reuse_a && !unpA_partial_face)
            {
                TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0001); // the next row starts at Z = 0
            }
        }

        // T6::SEMGET for context release
        if constexpr (auto_ttsync != 2)
        {
            t6_semaphore_get(semaphore::UNPACK_SYNC);
        }

        // Switch unpacker config context
        switch_config_context(unp_cfg_context);

        // the next row's addresses only where one follows: a one-row call runs no more than the per-row body
        if constexpr (hoisted)
        {
            if (t + 1 < t_dim)
            {
                address_a += reuse_a ? tile_size_a * kt_dim : 0;
                address_b += reuse_a ? 0 : tile_size_b;
            }
        }
    }
}
