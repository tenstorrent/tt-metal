// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace ckernel
{

// One tile of a tilize-A unpack whose SrcB is a column-broadcast operand read once per face row: per face, unpacker 0
// tilizes FACE_R_DIM rows of A through the tilize MOP _llk_unpack_tilizeA_B_init_ programs, then unpacker 1 publishes B
// on faces 0 and 2 only, after A, so a COL-broadcast math op keeps B across both A face columns.
//
// address_a: L1 address (16-byte units) of the tile's first A row. face_col_offset / face_row_offset: 16-byte units
// from a face to the face beside it / below it in A's row-major block. address_b: L1 address of B. Call from the UNPACK
// thread after _llk_unpack_tilizeA_B_init_.
inline void _llk_unpack_tilizeA_B_bcast_col_(
    const std::uint32_t address_a, const std::uint32_t address_b, const std::uint32_t face_col_offset, const std::uint32_t face_row_offset)
{
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();

    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);

#pragma GCC unroll 0
    for (std::uint32_t face = 0; face < 4u; ++face)
    {
        const std::uint32_t address_face_a = address_a + ((face & 1u) ? face_col_offset : 0u) + ((face >= 2u) ? face_row_offset : 0u);
        wait_for_next_context(2);
        _llk_unpack_configure_addresses_(address_face_a, address_b, cfg);
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

        TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b1010);
        ckernel_unpack_template::run(FACE_R_DIM - 1u, unp_cfg_context == 0 ? 0 : 0xffff);
        TTI_UNPACR(p_srcs::SrcA, 0b0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        if ((face & 1u) == 0u)
        {
            // Publish B after A so Blackhole's implied SrcB format is TF32
            // when COL math starts the face row. Math retains that B across
            // both A face columns and clears it exactly twice per tile.
            TTI_UNPACR(p_srcs::SrcB, 0b10, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        }

        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
    }
}

} // namespace ckernel
