// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel.h"

// DEST width bits for one thread at a time, without _llk_set_fp32_dest_acc_'s three-thread handshake. The caller drains
// the thread (tensix_sync) on either side and keeps the other threads off DEST while the width differs.

namespace ckernel
{

// MATH: the FPU's and SFPU's DEST width, fp32 (true) or 16-bit (false).
inline void _llk_math_set_dest_fp32_(const bool fp32)
{
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(fp32);
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_SFPU_Fp32_enabled_RMW>(fp32);
}

// PACK: whether the packer reads DEST as 32-bit data (nonzero) or 16-bit (0).
inline void _llk_pack_set_dest_read_32b_(const std::uint32_t read_32b)
{
    cfg_reg_rmw_tensix<PCK_DEST_RD_CTRL_Read_32b_data_RMW>(read_32b);
}

} // namespace ckernel
