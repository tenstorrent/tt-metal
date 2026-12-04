// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_gpr_map.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"

// Packer geometry and GPR state that kernels set around stock LLK packs. Call these from the PACK thread, inside
// PACK(( )).

namespace ckernel
{

// The packer reads one datum per DEST row, from column `column` of each face row (its X counter's start and end).
inline void _llk_pack_select_dest_column_(const std::uint32_t column)
{
    TT_SETADCXX(p_setadc::PAC, column, column);
}

// Clears the high 16 bits of the packer's OUTPUT_ADDR_OFFSET GPR, which fast-tilize packs add to the L1 address.
inline void _llk_pack_clear_output_addr_offset_hi_()
{
    TT_SETDMAREG(0, 0, 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
}

} // namespace ckernel
