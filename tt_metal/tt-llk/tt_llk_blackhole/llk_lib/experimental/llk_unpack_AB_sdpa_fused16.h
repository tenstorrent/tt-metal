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
#include "llk_assert.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// QK unpack for two 8-row Q tiles that share each K tile: _llk_unpack_AB_sdpa_custom_mm_<true> with a second Q tile.
// SrcB rows per inner step: 0 = Q0 face 0, 16 = Q0 face 1, 32 = Q1 face 0, 48 = Q1 face 1.
// Q0 is read through config context 0, Q1 through context 1; both share the CH0 face counters.
// CH1 Y steps of 16 rows: +2 (0->32), +3 (32->16, wraps at 64), +2 (16->48), +1 (48->0).

inline std::uint32_t _llk_unpack_AB_sdpa_fused16_qk_replay_len_(const std::uint32_t ct_dim)
{
    return 7 + 3 * (ct_dim - 1);
}

/**
 * @brief Configure the unpack thread for @ref _llk_unpack_AB_sdpa_fused16_qk_: programs the unpacker extents and
 *        the replay program for one K tile row.
 *
 * @tparam transpose: Transpose the K faces (Haloize mode).
 * @param ct_dim: Number of K tiles per row of scores (the chunk size).
 */
template <bool transpose>
inline void _llk_unpack_AB_sdpa_fused16_qk_init_(const std::uint32_t ct_dim)
{
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(transpose ? 1 : 0);
    constexpr std::uint32_t unpA_x_end = TILE_NUM_FACES * FACE_R_DIM * FACE_C_DIM - 1;
    constexpr std::uint32_t unpB_x_end = 8 * FACE_C_DIM - 1;
    TTI_SETADCXX(p_setadc::UNP_A, unpA_x_end, 0x0);
    TTI_SETADCXX(p_setadc::UNP_B, unpB_x_end, 0x0);
    load_replay_buf(
        0,
        _llk_unpack_AB_sdpa_fused16_qk_replay_len_(ct_dim),
        [ct_dim]
        {
            TTI_UNPACR_COMMON(SrcA, 0b00000000, 1);
            TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00100000, 0, 0); // Q0 f0 -> row 0, row += 32
            TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00110001, 1, 0); // Q1 f0 -> row 32, face++, row -> 16
            TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00100000, 0, 0); // Q0 f1 -> row 16, row += 32
            TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00010100, 1, 1); // Q1 f1 -> row 48, face++, row -> 0
            // Each K tile but the last adds block_increment (SCRATCH_SEC0) to the K address; the last adds
            // inner_increment (SCRATCH_SEC1), as in _llk_unpack_AB_custom_mm_. CFGSHIFTMASK takes 2 cycles and
            // the next SrcA unpack reads the address it updates, so a NOP follows it.
            if (ct_dim == 1)
            {
                TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 1, THCON_SEC0_REG3_Base_address_ADDR32);
            }
            else
            {
                TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
            }
            TTI_NOP;
            for (std::uint32_t i = 1; i + 1 < ct_dim; i++)
            {
                TTI_UNPACR_COMMON(SrcA, 0b00000000, 1);
                TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
                TTI_NOP;
            }
            if (ct_dim > 1)
            {
                TTI_UNPACR_COMMON(SrcA, 0b00000000, 1);
                TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 1, THCON_SEC0_REG3_Base_address_ADDR32);
                TTI_NOP;
            }
        });
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

/**
 * @brief Unpack one QK chunk for two Q tiles: kt_dim rows of ct_dim K tiles into SrcA, each paired with the two Q
 *        tiles in SrcB. K is read transposed, as in _llk_unpack_AB_sdpa_custom_mm_<true>.
 *
 * @param address_k: Address of the first K tile, as the unpacker reads it (CB read pointer - 1).
 * @param address_q0: Address of Q tile 0.
 * @param address_q1: Address of Q tile 1.
 * @param address_mask: Address of the mask tile; used only with mask_chunk.
 * @param tile_size_k: K tile size, in CB address units.
 * @param kt_dim: Contraction length in tiles.
 * @param ct_dim: Number of K tiles per row of scores.
 * @param row_stride: K tiles per row of the K CB.
 * @param mask_chunk: First unpack the mask row into SrcB, for @ref _llk_math_sdpa_fused16_qk_ to broadcast into DEST.
 */
inline void _llk_unpack_AB_sdpa_fused16_qk_(
    const std::uint32_t address_k,
    const std::uint32_t address_q0,
    const std::uint32_t address_q1,
    const std::uint32_t address_mask,
    const std::uint32_t tile_size_k,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t row_stride,
    const bool mask_chunk)
{
    volatile std::uint32_t* cfg = get_cfg_pointer();
    if (mask_chunk)
    {
        // As _llk_unpack_AB_sdpa_custom_mm_ with mask_chunk. Own transaction: context 1 then takes Q1.
        wait_for_next_context(1);
        reset_config_context();
        cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = address_mask;
        semaphore_post(semaphore::UNPACK_SYNC);
        TT_SETADCXX(p_setadc::UNP_B, ct_dim * 2 * FACE_C_DIM - 1, 0x0);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00000000, 1, 1);
        TTI_SETADCXX(p_setadc::UNP_B, 8 * FACE_C_DIM - 1, 0x0);
        t6_semaphore_get(semaphore::UNPACK_SYNC);
    }
    const std::uint32_t block_increment = ct_dim > 1 ? row_stride * tile_size_k : tile_size_k;
    const std::uint32_t inner_increment = -(((ct_dim - 1) * row_stride) - 1) * tile_size_k;
    const std::uint32_t len             = _llk_unpack_AB_sdpa_fused16_qk_replay_len_(ct_dim);

    wait_for_next_context(1);
    reset_config_context();
    cfg[THCON_SEC1_REG3_Base_address_ADDR32]       = address_q0;
    cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = address_q1;
    cfg[THCON_SEC0_REG3_Base_address_ADDR32]       = address_k;
    cfg[SCRATCH_SEC0_val_ADDR32]                   = block_increment;
    cfg[SCRATCH_SEC1_val_ADDR32]                   = inner_increment;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
#pragma GCC unroll 1
    for (std::uint32_t k = 0; k < kt_dim; k++)
    {
        TT_REPLAY(0, len, 0, 0);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    wait_for_next_context(1);
    reset_config_context();
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}
