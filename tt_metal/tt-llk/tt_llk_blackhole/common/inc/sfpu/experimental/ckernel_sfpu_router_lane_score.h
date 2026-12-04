// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// The K-split router's lane reduce in one SFPU pass, MATH thread: the sum of a lane's K-group partials, its scale and
// its sigmoid over one 1x32 tile in DST (row 0 of face 0, row 16 of face 1). SFPTRANSPs gather the row's 32 values
// into LREG0, the exact sigmoid runs once over all 32 lanes, and a last SFPTRANSP scatters the scores back.

#pragma once

#if defined(TRISC_MATH)
#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_sfpu_sigmoid.h"

namespace ckernel::sfpu
{

// Scores the row gathered in LREG0 (lane row 0: row 0 even columns, 1: row 16 even, 2: row 0 odd, 3: row 16 odd) and
// stores it where the packer reads the 1x32 tile. Rows 1-3 and 17-19 receive the other lane rows, which nothing packs.
// ACCURATE takes the accurate sigmoid in a 16-bit Dest too; without SCORE the row is only scaled.
template <bool DO_SCALE, bool FP32_DEST, bool ACCURATE = false, bool SCORE = true>
inline void router_lane_score_lreg0(std::uint32_t scale_bits)
{
    using namespace ckernel;
    sfpi::vFloat x = sfpi::l_reg[sfpi::LRegs::LReg0];
    if constexpr (DO_SCALE)
    {
        const sfpi::vFloat scale = sfpu::Converter::as_float(scale_bits);
        x                        = x * scale;
    }
    if constexpr (SCORE)
    {
        constexpr bool accurate = FP32_DEST || ACCURATE;
        x                       = sfpu::_sfpu_sigmoid_<accurate>(x);
    }
    if constexpr (!FP32_DEST)
    {
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = x;
    TTI_SFPNOP;
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 16);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 18);
}

// The NUM_GROUPS bf16 1x32 partials of one lane, gathered back to back into one 16x16 face at the current DST tile
// (partial g in rows 2g and 2g + 1), summed in fp32 in the FPU path's pair order ((p0 + p1) + (p2 + p3)) + ..., then
// scaled and scored. Unlike the FPU path no sum or scaled logit is rounded to bf16 before the sigmoid.
template <std::uint32_t NUM_GROUPS, bool DO_SCALE, bool FP32_DEST, bool ACCURATE = false, bool SCORE = true>
inline void router_lane_sum_score(std::uint32_t scale_bits)
{
    using namespace ckernel;
    constexpr std::uint32_t row_groups = NUM_GROUPS / 2;
    static_assert(NUM_GROUPS % 2 == 0 && row_groups >= 1 && row_groups <= 4, "one face holds 2 to 8 partials");
    // Row group k's even columns into LREG k, its odd ones into LREG 4 + k.
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
    if constexpr (row_groups > 1)
    {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 4);
        TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 6);
    }
    if constexpr (row_groups > 2)
    {
        TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 8);
        TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 10);
    }
    if constexpr (row_groups > 3)
    {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 12);
        TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 14);
    }
    // Lane row k of LREG s (of LREG 4 + s) is now row 4k + s of the even (odd) columns: partial 2k + s / 2, half s % 2.
    // Lane rows of unloaded row groups carry stale values into pair sums that are never added.
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    // LREG k now holds pair k's sum in router_lane_score_lreg0's lane-row layout.
    TTI_SFPTRANSP(0, 0, 0, 0);
    if constexpr (row_groups > 1)
    {
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
    }
    if constexpr (row_groups > 2)
    {
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
    }
    if constexpr (row_groups > 3)
    {
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
    }
    router_lane_score_lreg0<DO_SCALE, FP32_DEST, ACCURATE, SCORE>(scale_bits);
}

} // namespace ckernel::sfpu
#endif
