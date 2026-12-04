// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "sfpi.h"
#include "sfpu/experimental/ckernel_sfpu_block_max8.h"

// Block maxima of BlockSize consecutive columns over an eight-row band of a bfloat16 DEST tile: the generalization of
// block_max8::reduce_eight_rows to any power-of-two block size up to 8. Math thread.

namespace ckernel::sfpu
{

// Loads the band at left-face DST row `address` into LREG0..7, reduces each run of BlockSize columns to its maximum
// with pairwise maxima and strided shuffles, and stores the even LREGs back over the input (loads precede stores). Uses
// LREG0..7 directly: call it from a non-inlined function, which keeps it apart from the SFPI register allocator.
template <std::uint32_t BlockSize>
inline void calculate_block_max_rows(std::uint32_t address)
{
    using namespace ckernel::sfpu::block_max8;
    TT_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address);
    TT_SFPLOAD(p_sfpu::LREG1, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address + 2);
    TT_SFPLOAD(p_sfpu::LREG2, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address + FACE_R_DIM);
    TT_SFPLOAD(p_sfpu::LREG3, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address + FACE_R_DIM + 2);
    TT_SFPLOAD(p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address + 4);
    TT_SFPLOAD(p_sfpu::LREG5, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address + 6);
    TT_SFPLOAD(p_sfpu::LREG6, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address + FACE_R_DIM + 4);
    TT_SFPLOAD(p_sfpu::LREG7, sfpi::SFPLOAD_MOD0_FMT_FP16B, ADDR_MOD_7, address + FACE_R_DIM + 6);

    max_four_pairs();
#pragma GCC unroll 4
    for (std::uint32_t stride = 1; stride < BlockSize / 2; stride *= 2)
    {
        shuffle_four_pairs<true>();
#pragma GCC unroll 4
        for (std::uint32_t step = 1; step < stride; ++step)
        {
            shuffle_four_pairs<false>();
        }
        max_four_pairs();
    }

    TT_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD_7, address);
    TT_SFPSTORE(p_sfpu::LREG2, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD_7, address + FACE_R_DIM);
    TT_SFPSTORE(p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD_7, address + 4);
    TT_SFPSTORE(p_sfpu::LREG6, sfpi::SFPSTORE_MOD0_FMT_FP16B, ADDR_MOD_7, address + FACE_R_DIM + 4);
}

} // namespace ckernel::sfpu
