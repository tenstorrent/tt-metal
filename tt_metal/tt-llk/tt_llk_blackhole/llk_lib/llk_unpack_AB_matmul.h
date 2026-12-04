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
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// The ct_dim / rt_dim the K stream MOP was built for by _llk_unpack_AB_matmul_init_, which every
// _llk_unpack_AB_matmul_k_stream_ must pass; 0 after an init that built the per-step MOP, which
// _llk_unpack_AB_matmul_ requires.
// Only written through LLK_ASSERT_BLOCK and read inside LLK_ASSERT (see llk_assert_fp32_dest_acc_en).
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t llk_assert_matmul_k_stream_ct_dim = 0;
inline std::uint32_t llk_assert_matmul_k_stream_rt_dim = 0;
#else
extern std::uint32_t llk_assert_matmul_k_stream_ct_dim;
extern std::uint32_t llk_assert_matmul_k_stream_rt_dim;
#endif

namespace ckernel::unpacker
{
// The L1 address steps of a matmul K stream, in unpacker address units (16-byte words).
struct matmul_k_stream_steps_t
{
    std::uint32_t stream_tile; // streamed operand: to its next tile of a reuse row
    std::uint32_t reuse;       // reused operand: to its next reuse row, or to its next K step when a K step is one reuse row
    std::uint32_t stream_k;    // streamed operand: its first tile of a reuse row, to the next K step
    std::uint32_t reuse_k;     // reused operand: its first reuse row, to the next K step

    constexpr bool operator==(const matmul_k_stream_steps_t& other) const
    {
        return stream_tile == other.stream_tile && reuse == other.reuse && stream_k == other.stream_k && reuse_k == other.reuse_k;
    }
};

// The steps the last _llk_unpack_AB_matmul_k_stream_ left in SCRATCH_SEC0 / SCRATCH_SEC1 and GPRs TMP2 / TMP3, which the
// next call reuses when its own are the same. A stream_tile of 0 is no steps: _llk_unpack_AB_matmul_init_ sets that,
// as the op that ran in between may have rewritten those registers.
static matmul_k_stream_steps_t matmul_k_stream_steps = {0, 0, 0, 0};
} // namespace ckernel::unpacker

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
 * @brief Program the unpacker MOP/replay buffer for a matmul operand unpack.
 *
 * Builds a replay buffer that unpacks the streamed (non-reused) operand and advances its L1 base
 * address by one tile each step. Which operand is reused versus streamed is chosen by comparing
 * ct_dim and rt_dim (reuse_a = ct_dim >= rt_dim); operand A maps to SrcB and operand B to SrcA.
 * The address bump is suppressed under kernel broadcast.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param unpA_partial_face: Whether operand A is unpacked face-by-face (partial faces).
 * @param unpB_partial_face: Whether operand B is unpacked face-by-face (partial faces).
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0>
inline void _llk_unpack_AB_matmul_mop_config_(
    const std::uint32_t ct_dim, const std::uint32_t rt_dim, const bool unpA_partial_face, const bool unpB_partial_face)
{
    // in0/inA - loaded to SrcB
    // in1/inB - loaded to SrcA

    const bool reuse_a                      = ct_dim >= rt_dim;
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

    ckernel_unpack_template tmp = ckernel_unpack_template(
        false,                                    // src B
        false,                                    // halo - just used for 4 unpacks
        TT_OP_REPLAY(0, replay_buf_run_len, 0, 0), // runs when context is 0
        0,
        0,
        0,
        TT_OP_REPLAY(replay_buf_run_len, replay_buf_run_len, 0, 0), // runs when context is 1
        0,
        0);

    tmp.program();
}

/**
 * @brief Program the unpacker MOP and replay buffer of the matmul K stream for one reuse direction.
 *
 * One MOP run is one K step: per reuse row it unpacks the reused operand's tile and then the streamed operand's
 * tiles, the same tiles in the same order as one @ref _llk_unpack_AB_matmul_ call. Every L1 address is stepped by
 * the instruction stream itself, so the RISC-V only issues one MOP per K step:
 *   - the streamed operand's base restarts from GPR TMP0 at each reuse row and takes SCRATCH_SEC0 per tile;
 *   - the reused operand's base takes SCRATCH_SEC1 per reuse row;
 *   - the K step's last tile adds the K steps to TMP0 (TMP2) and, where a K step has several reuse rows, to the
 *     reused operand's base (TMP1 += TMP3, written back).
 * Where a K step is one reuse row, SCRATCH_SEC1 is the reused operand's K step and TMP1 / TMP3 are not used.
 *
 * @tparam REUSE_A: True when in0 (SrcB) is reused along a row and in1 (SrcA) streamed, false for the opposite.
 * @param t_dim: Reuse rows per K step.
 * @param rut_dim: Streamed tiles per reuse row.
 */
template <bool REUSE_A>
inline void _llk_unpack_AB_matmul_k_stream_mop_config_(const std::uint32_t t_dim, const std::uint32_t rut_dim)
{
    // in0/inA - loaded to SrcB (unpacker 1)
    // in1/inB - loaded to SrcA (unpacker 0)
    constexpr std::uint32_t stream_src  = REUSE_A ? SrcA : SrcB;
    constexpr std::uint32_t reuse_src   = REUSE_A ? SrcB : SrcA;
    constexpr std::uint32_t stream_base = REUSE_A ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_address_ADDR32;
    constexpr std::uint32_t reuse_base  = REUSE_A ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32;

    constexpr std::uint32_t scratch_stream_tile = 0; // SCRATCH_SEC0
    constexpr std::uint32_t scratch_reuse       = 1; // SCRATCH_SEC1

    // Replay buffer: [reuse row start][streamed tile][last streamed tile of the K step]
    const bool one_reuse_row            = t_dim == 1;
    const std::uint32_t row_start_len   = one_reuse_row ? 4 : 3;
    constexpr std::uint32_t tile_len    = 3;
    const std::uint32_t k_end_len       = one_reuse_row ? 2 : 6;
    const std::uint32_t tile_start      = row_start_len;
    const std::uint32_t k_end_start     = tile_start + tile_len;
    const std::uint32_t replay_buf_len  = k_end_start + k_end_len;
    constexpr std::uint32_t replay_base = 0;

    load_replay_buf(
        replay_base,
        replay_buf_len,
        [one_reuse_row]
        {
            // Reuse row start. A CFGSHIFTMASK or WRCFG must not be directly followed by an instruction that reads the
            // word it writes. The streamed base is read two instructions after this WRCFG. The reused base is read a
            // reuse row after its CFGSHIFTMASK, and at least two instructions (a NOP and this WRCFG) after the WRCFG
            // that sets it for a K step: the one at a K end below, or the one the execute issues before the first MOP.
            if (one_reuse_row)
            {
                // TMP0 took the previous K step's ADDDMAREG, which WRCFG must not read before it completes
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
            }
            TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, stream_base);
            TTI_UNPACR_COMMON(reuse_src, 0b00000000 /*AddrMode*/, 1 /*SetDatValid*/);
            TTI_CFGSHIFTMASK(1 /*MaskMode*/, 0b011 /*AluMode: add*/, 32 - 1 /*MaskWidth*/, 0 /*RotateAmt*/, scratch_reuse, reuse_base);

            // Streamed tile; the NOP keeps the next unpack off the base the CFGSHIFTMASK is still writing
            TTI_UNPACR_COMMON(stream_src, 0b00000000 /*AddrMode*/, 1 /*SetDatValid*/);
            TTI_CFGSHIFTMASK(1 /*MaskMode*/, 0b011 /*AluMode: add*/, 32 - 1 /*MaskWidth*/, 0 /*RotateAmt*/, scratch_stream_tile, stream_base);
            TTI_NOP;

            // Last streamed tile of the K step, then both operands to the next K step
            TTI_UNPACR_COMMON(stream_src, 0b00000000 /*AddrMode*/, 1 /*SetDatValid*/);
            TTI_ADDDMAREG(0 /*OpBisConst*/, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP2);
            if (!one_reuse_row)
            {
                TTI_ADDDMAREG(0 /*OpBisConst*/, p_gpr_unpack::TMP1, p_gpr_unpack::TMP1, p_gpr_unpack::TMP3);
                // Both sums must be in their GPRs before this WRCFG and the next reuse row's read them
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                TTI_WRCFG(p_gpr_unpack::TMP1, p_cfg::WRCFG_32b, reuse_base);
                TTI_NOP;
            }
        });

    const std::uint32_t k_end = TT_OP_REPLAY(replay_base + k_end_start, k_end_len, 0, 0);

    // Outer loop: the reuse rows of a K step. Inner loop: the streamed tiles of a reuse row.
    ckernel_template tmp(t_dim, rut_dim, TT_OP_REPLAY(replay_base + tile_start, tile_len, 0, 0));
    tmp.set_start_op(TT_OP_REPLAY(replay_base, row_start_len, 0, 0));
    // A reuse row's last tile needs no step: the next reuse row restarts the streamed base from TMP0
    tmp.set_last_inner_loop_instr(one_reuse_row ? k_end : TT_OP_UNPACR_COMMON(stream_src, 0b00000000 /*AddrMode*/, 1 /*SetDatValid*/));
    tmp.set_last_outer_loop_instr(k_end);
    tmp.program();
}

/**
 * @brief Initialize the unpacker for a matmul (A x B) operation.
 *
 * Re-enables within-face transpose if needed, programs per-unpacker datum counts (full-tile or
 * face-by-face for partial faces), stashes kt_dim into a GPR for tile-size scaling, and programs
 * the matmul MOP.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @tparam K_STREAM: Program the MOP of @ref _llk_unpack_AB_matmul_k_stream_ instead of the one @ref
 *         _llk_unpack_AB_matmul_ runs. Whole tiles only (no partial faces) and no kernel broadcast.
 * @param transpose: Nonzero to enable within-face (16x16) transpose for SrcA.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @param unpA_face_r_dim: Rows per face for operand A.
 * @param unpB_face_r_dim: Rows per face for operand B.
 * @param unpA_num_faces: Number of faces for operand A, valid values = <1, 2, 4>.
 * @param unpB_num_faces: Number of faces for operand B, valid values = <1, 2, 4>.
 * @param unpA_partial_face: Whether operand A is unpacked face-by-face (partial faces).
 * @param unpB_partial_face: Whether operand B is unpacked face-by-face (partial faces).
 * @note Call @ref _llk_unpack_AB_matmul_uninit_ to restore the modified datum-count state.
 * @ref _llk_unpack_AB_matmul_ is the matching execute call, @ref _llk_unpack_AB_matmul_k_stream_ with K_STREAM.
 * @ref _llk_math_matmul_init_ is the matching init on the math thread (consumes SrcA/SrcB).
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0, bool K_STREAM = false>
__attribute__((always_inline)) inline void _llk_unpack_AB_matmul_init_(
    const std::uint32_t transpose       = 0,
    const std::uint32_t ct_dim          = 1,
    const std::uint32_t rt_dim          = 1,
    const std::uint32_t kt_dim          = 1,
    const std::uint32_t unpA_face_r_dim = FACE_R_DIM,
    const std::uint32_t unpB_face_r_dim = FACE_R_DIM,
    const std::uint32_t unpA_num_faces  = 4,
    const std::uint32_t unpB_num_faces  = 4,
    const bool unpA_partial_face        = false,
    const bool unpB_partial_face        = false)
{
    LLK_ASSERT(unpA_num_faces == 1 || unpA_num_faces == 2 || unpA_num_faces == 4, "unpA_num_faces must be 1, 2, or 4");
    LLK_ASSERT(unpB_num_faces == 1 || unpB_num_faces == 2 || unpB_num_faces == 4, "unpB_num_faces must be 1, 2, or 4");
    // 16x16 matmul not supported - no dedicated math path; falls to 32x32 default which is incorrect for < 4 faces
    LLK_ASSERT(!(unpA_num_faces == 1 && unpB_num_faces == 1), "16x16 by 16x16 matmul is not supported");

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

    if constexpr (K_STREAM)
    {
        static_assert(kernel_broadcast_a == 0 && kernel_broadcast_b == 0, "The matmul K stream does not support kernel broadcast");
        LLK_ASSERT(!unpA_partial_face && !unpB_partial_face, "The matmul K stream unpacks whole tiles, not partial faces");
        LLK_ASSERT_BLOCK(llk_assert_matmul_k_stream_ct_dim = ct_dim);
        LLK_ASSERT_BLOCK(llk_assert_matmul_k_stream_rt_dim = rt_dim);
        if (ct_dim >= rt_dim)
        {
            _llk_unpack_AB_matmul_k_stream_mop_config_<true /*REUSE_A*/>(rt_dim, ct_dim);
        }
        else
        {
            _llk_unpack_AB_matmul_k_stream_mop_config_<false /*REUSE_A*/>(ct_dim, rt_dim);
        }
        unpacker::matmul_k_stream_steps = {0, 0, 0, 0};
    }
    else
    {
        LLK_ASSERT_BLOCK(llk_assert_matmul_k_stream_ct_dim = 0);
        LLK_ASSERT_BLOCK(llk_assert_matmul_k_stream_rt_dim = 0);
        _llk_unpack_AB_matmul_mop_config_<kernel_broadcast_a, kernel_broadcast_b>(ct_dim, rt_dim, unpA_partial_face, unpB_partial_face);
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
 * @brief Unpack the operand tiles for a matmul (A x B) into SrcA and SrcB.
 *
 * Iterates over the reused dimension, computing per-tile L1 addresses (with optional kernel-
 * broadcast wraparound and kt_dim striding), and unpacks operand A to SrcB / operand B to SrcA
 * for each step while synchronizing through the unpack semaphore and config-context switching.
 *
 * @tparam kernel_broadcast_a: Tile count to wrap operand A around for kernel broadcast (0 = disabled).
 * @tparam kernel_broadcast_b: Tile count to wrap operand B around for kernel broadcast (0 = disabled).
 * @param base_address_a: L1 base address of operand A's tile buffer.
 * @param base_address_b: L1 base address of operand B's tile buffer.
 * @param tile_index_a: Starting tile index into operand A.
 * @param tile_index_b: Starting tile index into operand B.
 * @param tile_size_a: Size of one operand A tile, used to compute per-tile offsets.
 * @param tile_size_b: Size of one operand B tile, used to compute per-tile offsets.
 * @param unpA_partial_face: Whether operand A is unpacked face-by-face (partial faces).
 * @param unpB_partial_face: Whether operand B is unpacked face-by-face (partial faces).
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Number of tiles along the contraction (K) dimension.
 * @note Call @ref _llk_unpack_AB_matmul_init_ with matching template args before this function, and
 *       @ref _llk_unpack_AB_matmul_uninit_ after it to restore modified state.
 * @ref _llk_math_matmul_ on the math thread consumes the SrcA/SrcB tiles unpacked here.
 */
template <std::uint32_t kernel_broadcast_a = 0, std::uint32_t kernel_broadcast_b = 0>
inline void _llk_unpack_AB_matmul_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const bool unpA_partial_face = false,
    const bool unpB_partial_face = false,
    std::uint32_t ct_dim         = 1,
    const std::uint32_t rt_dim   = 1,
    const std::uint32_t kt_dim   = 1)
{
    // In0/InA -> srcB (supports partial face)
    // In1/InB -> srcA

    LLK_ASSERT(
        llk_assert_matmul_k_stream_ct_dim == 0, "matmul: the init recorded the K stream MOP, which _llk_unpack_AB_matmul_k_stream_ runs, not this function");

    volatile std::uint32_t *cfg = get_cfg_pointer(); // get pointer to registers for current state ID

    const bool reuse_a        = ct_dim >= rt_dim;
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;

    if (!reuse_a)
    {
        TTI_MULDMAREG(0, p_gpr_unpack::TMP_LO, p_gpr_unpack::TILE_SIZE_B, p_gpr_unpack::KT_DIM);
    }

    for (std::uint32_t t = 0; t < t_dim; t++)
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

        std::uint32_t address_a = base_address_a + offset_address_a;
        std::uint32_t address_b = base_address_b + offset_address_b;

        // Wait for free context
        wait_for_next_context(2);

        // Validate and configure addresses (note: address_b goes to SEC0, address_a to SEC1 for matmul)
        _llk_unpack_configure_addresses_(address_b, address_a, cfg);

        semaphore_post(semaphore::UNPACK_SYNC); // Trisc::SEMPOST for context acquire

        // Stall unpacker until pending CFG writes from Trisc have completed
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

        if (reuse_a)
        {
            if (unpB_partial_face)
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
            if (unpA_partial_face)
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

        TT_MOP(0, (reuse_a ? ct_dim : rt_dim) - 1, unp_cfg_context == 0 ? 0 : 0xff); // Run the MOP

        // T6::SEMGET for context release
        t6_semaphore_get(semaphore::UNPACK_SYNC);

        // Switch unpacker config context
        switch_config_context(unp_cfg_context);
    }
}

/**
 * @brief Unpack the operand tiles of k_steps consecutive K steps of a matmul (A x B) block as one instruction stream.
 *
 * Gives SrcA / SrcB the same tiles in the same order as
 *
 *   for (k = 0; k < k_steps; k++)
 *       _llk_unpack_AB_matmul_(base_address_a, base_address_b, tile_index_a + k, tile_index_b + k * in1_k_stride, ...);
 *
 * which is the K loop of a block whose in0 is row-major with kt_dim tiles per row and whose in1 is row-major with
 * in1_k_stride tiles per row. The loop above hands every K step to the unpacker with its own RISC-V handshake and
 * address writes; here the MOP recorded by the init steps all addresses itself (see @ref
 * _llk_unpack_AB_matmul_k_stream_mop_config_), and the RISC-V issues one MOP per K step behind one handshake.
 *
 * @param base_address_a: L1 base address of operand A's tile buffer.
 * @param base_address_b: L1 base address of operand B's tile buffer.
 * @param tile_index_a: Index of the first K step's tile in operand A.
 * @param tile_index_b: Index of the first K step's tile in operand B.
 * @param tile_size_a: Size of one operand A tile, in unpacker address units (16-byte words).
 * @param tile_size_b: Size of one operand B tile, in the same units.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param kt_dim: Tiles per row of operand A, i.e. its tile stride from one output row to the next.
 * @param k_steps: Number of K steps to unpack, 1 or more.
 * @param in1_k_stride: Tiles per row of operand B, i.e. its tile stride from one K step to the next.
 * @note Call @ref _llk_unpack_AB_matmul_init_ with K_STREAM and the same ct_dim / rt_dim before this function, and
 *       again after any other op: this function leaves SCRATCH_SEC0 / SCRATCH_SEC1 and GPRs TMP2 / TMP3 holding its
 *       address steps and relies on finding them there.
 * @note The in1 column stride of @ref _llk_unpack_AB_matmul_set_in1_column_stride_ does not apply: in1 columns are
 *       tile_size_b apart.
 * @ref _llk_math_matmul_ on the math thread consumes the SrcA/SrcB tiles unpacked here, in one call with the same
 *      k_steps or in k_steps calls.
 */
inline void _llk_unpack_AB_matmul_k_stream_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const std::uint32_t k_steps,
    const std::uint32_t in1_k_stride)
{
    // In0/InA -> srcB
    // In1/InB -> srcA

    LLK_ASSERT(ct_dim >= 1 && rt_dim >= 1 && k_steps >= 1, "matmul K stream: ct_dim, rt_dim and k_steps must be at least 1");
    LLK_ASSERT(
        ct_dim == llk_assert_matmul_k_stream_ct_dim && rt_dim == llk_assert_matmul_k_stream_rt_dim,
        "matmul K stream: ct_dim / rt_dim must match an init with K_STREAM, which set the MOP's loop counts");

    const bool reuse_a        = ct_dim >= rt_dim;
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;

    const std::uint32_t address_a    = base_address_a + tile_size_a * tile_index_a;
    const std::uint32_t address_b    = base_address_b + tile_size_b * tile_index_b;
    const std::uint32_t in0_row_step = tile_size_a * kt_dim;       // in0, same K step: to the next output row
    const std::uint32_t in1_k_step   = tile_size_b * in1_k_stride; // in1, same column: to the next K step

    LLK_ASSERT(is_valid_L1_address(address_a), "matmul K stream: operand A's first tile is outside L1");
    LLK_ASSERT(is_valid_L1_address(address_b), "matmul K stream: operand B's first tile is outside L1");
    LLK_ASSERT(
        is_valid_L1_address(address_a + (rt_dim - 1) * in0_row_step + (k_steps - 1) * tile_size_a), "matmul K stream: operand A's last tile is outside L1");
    LLK_ASSERT(
        is_valid_L1_address(address_b + (k_steps - 1) * in1_k_step + (ct_dim - 1) * tile_size_b), "matmul K stream: operand B's last tile is outside L1");

    const std::uint32_t stream_address  = reuse_a ? address_b : address_a;
    const std::uint32_t reuse_address   = reuse_a ? address_a : address_b;
    const std::uint32_t reuse_base      = reuse_a ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32;
    const std::uint32_t reuse_k_step    = reuse_a ? tile_size_a : in1_k_step;
    const matmul_k_stream_steps_t steps = {
        .stream_tile = reuse_a ? tile_size_b : in0_row_step,
        .reuse       = (t_dim == 1) ? reuse_k_step : (reuse_a ? in0_row_step : tile_size_b),
        .stream_k    = reuse_a ? in1_k_step : tile_size_a,
        .reuse_k     = reuse_k_step,
    };

    // As any unpack op, behind at most one earlier one. Unlike theirs, every write below is a Tensix instruction, so
    // it takes effect in order behind that one and needs no free configuration context.
    wait_for_next_context(2);
    semaphore_post(semaphore::UNPACK_SYNC);

    // The stream's UNPACRs read the context 0 base addresses, whichever context the earlier op left selected
    reset_config_context();

    if (!(steps == unpacker::matmul_k_stream_steps))
    {
        TT_SETDMAREG(0, LOWER_HALFWORD(steps.stream_tile), 0, LO_16(p_gpr_unpack::TMP0));
        TT_SETDMAREG(0, UPPER_HALFWORD(steps.stream_tile), 0, HI_16(p_gpr_unpack::TMP0));
        TT_SETDMAREG(0, LOWER_HALFWORD(steps.reuse), 0, LO_16(p_gpr_unpack::TMP1));
        TT_SETDMAREG(0, UPPER_HALFWORD(steps.reuse), 0, HI_16(p_gpr_unpack::TMP1));
        TT_SETDMAREG(0, LOWER_HALFWORD(steps.stream_k), 0, LO_16(p_gpr_unpack::TMP2));
        TT_SETDMAREG(0, UPPER_HALFWORD(steps.stream_k), 0, HI_16(p_gpr_unpack::TMP2));
        TT_SETDMAREG(0, LOWER_HALFWORD(steps.reuse_k), 0, LO_16(p_gpr_unpack::TMP3));
        TT_SETDMAREG(0, UPPER_HALFWORD(steps.reuse_k), 0, HI_16(p_gpr_unpack::TMP3));
        // WRCFG must not read a GPR before the SETDMAREGs that write it have completed
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
        TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, SCRATCH_SEC0_val_ADDR32);
        TTI_WRCFG(p_gpr_unpack::TMP1, p_cfg::WRCFG_32b, SCRATCH_SEC1_val_ADDR32);
        unpacker::matmul_k_stream_steps = steps;
    }

    // TMP0: the streamed operand's first tile of a reuse row. TMP1: the reused operand's first reuse row.
    TT_SETDMAREG(0, LOWER_HALFWORD(stream_address), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(stream_address), 0, HI_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, LOWER_HALFWORD(reuse_address), 0, LO_16(p_gpr_unpack::TMP1));
    TT_SETDMAREG(0, UPPER_HALFWORD(reuse_address), 0, HI_16(p_gpr_unpack::TMP1));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TT_WRCFG(p_gpr_unpack::TMP1, p_cfg::WRCFG_32b, reuse_base);
    TTI_NOP; // with the reuse row start's WRCFG, two instructions before the first unpack reads the reused base

    for (std::uint32_t k = 0; k < k_steps; k++)
    {
        TTI_MOP(1 /*mop_type*/, 0 /*loop_count*/, 0 /*zmask_lo16_or_loop_count*/);
    }

    // T6::SEMGET for context release
    t6_semaphore_get(semaphore::UNPACK_SYNC);

    // Leave context 1 selected: the next op writes its addresses with RISC-V stores, which must not land on the
    // context 0 base addresses this stream may still be stepping
    switch_config_context(unp_cfg_context);
}
