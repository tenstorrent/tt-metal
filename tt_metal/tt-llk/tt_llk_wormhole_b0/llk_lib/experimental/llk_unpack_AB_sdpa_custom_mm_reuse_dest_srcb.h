// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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
#include "experimental/llk_unpack_AB_custom_mm.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// SDPA O = P @ V with P moved from DEST into SrcB by the math thread (MOVD2B); the unpacker only streams V (in1)
// into SrcA: for each k-tile of P, the nt_dim V tiles of that row, which sit in1_k_stride tiles apart row to row.
//
// Wormhole port: Blackhole runs this from a halo-mode MOP over replayed [UNPACR, CFGSHIFTMASK, NOP] blocks; Wormhole
// has no CFGSHIFTMASK, so each tile's L1 step is RDCFG-free GPR arithmetic + REG2FLOP (custom_mm_wh::bump_base),
// issued per tile from the unpack thread.

/**
 * @brief Initialize the unpacker for sdpa_custom_mm_reuse_dest_srcb (Wormhole).
 *
 * @param nt_dim: V tiles per k-row (unused at init on Wormhole).
 * @param unpA_face_r_dim: V's face rows.
 * @param unpA_num_faces: V's face count.
 * @note Pair with @ref _llk_math_sdpa_custom_mm_reuse_dest_srcb_init_ on the math thread.
 */
__attribute__((always_inline)) inline void _llk_unpack_AB_sdpa_custom_mm_reuse_dest_srcb_init_(
    [[maybe_unused]] const std::uint32_t nt_dim = 1, const std::uint32_t unpA_face_r_dim = FACE_R_DIM, const std::uint32_t unpA_num_faces = 4)
{
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    const std::uint32_t unpA_x_end = unpA_num_faces * unpA_face_r_dim * FACE_C_DIM - 1;
    TT_SETADCXX(p_setadc::UNP_A, unpA_x_end, 0x0);
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

/**
 * @brief Unpack the V tiles of one P @ V block: kt_dim rows of nt_dim tiles, rows in1_k_stride tiles apart.
 *
 * @note The math thread moves P into SrcB; the caller sets SrcB's dummy valid (llk_unpack_A_sdpa_set_srcb_dummy_valid).
 */
inline void _llk_unpack_AB_sdpa_custom_mm_reuse_dest_srcb_(
    const std::uint32_t base_address_a,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_size_a,
    const std::uint32_t kt_dim       = 1,
    const std::uint32_t nt_dim       = 1,
    const std::uint32_t in1_k_stride = 1)
{
    using namespace custom_mm_wh;
    volatile std::uint32_t* cfg = get_cfg_pointer();

    const std::uint32_t address_a       = base_address_a + tile_size_a * tile_index_a;
    const std::uint32_t block_increment = tile_size_a;
    const std::uint32_t inner_increment = (in1_k_stride - nt_dim + 1) * tile_size_a;

    wait_for_next_context(1);
    reset_config_context();

    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address_a;
    set_gpr32(GPR_ADDR_A, address_a);
    set_gpr32(GPR_BLOCK_A, block_increment);
    set_gpr32(GPR_INNER_A, inner_increment);

    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

    for (std::uint32_t kt = 0; kt < kt_dim; kt++)
    {
        for (std::uint32_t nt = 0; nt < nt_dim; nt++)
        {
            TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000000, 1); // V tile, set dvalid
            bump_base<THCON_SEC0_REG3_Base_address_ADDR32>(GPR_ADDR_A, nt + 1 == nt_dim ? GPR_INNER_A : GPR_BLOCK_A);
        }
    }

    t6_semaphore_get(semaphore::UNPACK_SYNC);
    wait_for_next_context(1);
    reset_config_context();

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}
