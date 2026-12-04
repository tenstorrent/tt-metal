// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"

// Unpacker 0 (SrcA) geometry and counter state that kernels set or restore around stock LLK unpacks. Call these
// from the UNPACK thread, inside UNPACK(( )).

namespace ckernel
{

// Unpacker 0 reads x_end + 1 datums per row: its X counter's end, with the start at 0.
inline void _llk_unpack_A_set_x_end_(const std::uint32_t x_end)
{
    TT_SETADCXX(p_setadc::UNP_A, x_end, 0);
}

// Unpacker 0 back to one full face per row read (FACE_R_DIM * FACE_C_DIM datums), the stock LLK X end.
inline void _llk_unpack_A_reset_x_end_()
{
    TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1, 0);
}

// Unpacker 0's L1 Z stride, in bytes: how far each Z step moves the read address.
inline void _llk_unpack_A_set_z_stride_(const std::uint32_t z_stride)
{
    cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_RMW>(z_stride);
}

// Undoes the row-major mode llk_unpack_A_top32_rm_init leaves: resets unpacker 0's X/Y and Z/W counters and restores
// the tile's X dimension (one face per context) and the face-row Y stride.
inline void _llk_unpack_A_top32_rm_uninit_()
{
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(FACE_R_DIM * FACE_C_DIM | (FACE_R_DIM * FACE_C_DIM << 16));
    cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_XY_REG_1_Ystride_RMW>(FACE_C_DIM);
}

// Turns unpacker 0's in-face transpose (haloize mode) off and resets its X/Y and Z/W counters, as a transpose unpack
// leaves them, without waiting for earlier unpacks.
inline void _llk_unpack_A_transpose_uninit_()
{
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
}

} // namespace ckernel
