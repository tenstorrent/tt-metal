// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "sfpi.h"

// Top-K index separation for compact indices: each top-K index word holds a 13-bit position and a 3-bit bank; this
// writes the public index ABI word (bank, then position, then the device) to DST + 128 and leaves the key in place.
// Math thread, through _llk_math_eltwise_unary_sfpu_params_ with VectorMode::RC_custom.

namespace ckernel::sfpu
{

// Device: this device's index in its group, below 8. Requires separate_indices_init(17): ADDR_MOD_0 stride 2,
// LREG12 = 17, indices at DST + 128. Runs the same 64 full-K2048 face-pair steps as ordinary index separation.
template <std::uint32_t Device>
inline void calculate_topk_compact_separate_indices()
{
    static_assert(Device < 8);
    load_replay_buf<Exec>(
        0,
        15,
        []
        {
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
            TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_USHORT, 0xe000);
            TTI_SFPAND(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);
            TTI_SFPXOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            TTI_SFPSHFT(1, p_sfpu::LREG2, p_sfpu::LREG2, 1);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, Device);
            TTI_SFPSHFT(0, p_sfpu::LREG12, p_sfpu::LREG2, 0);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 128);
        });
    for (std::uint32_t i = 1; i < 64; ++i)
    {
        TTI_REPLAY(0, 15, 0, 0);
    }
}

} // namespace ckernel::sfpu
