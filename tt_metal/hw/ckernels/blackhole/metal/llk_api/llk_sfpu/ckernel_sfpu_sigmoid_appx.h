// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// result = lut(x) + 0.5 over the 3-entry 8-bit SFPLUT table in LReg0/1/2 (sigmoid_appx_init).
//
// Software-pipelined raw TTI, 4 slots per row: rows alternate their LUT result between LReg4 and
// LReg5, and each row's load and store sit between the previous row's SFPLUT and its SFPADDI. The
// two-row steady state is recorded into the replay buffer on every call and replayed. Stores walk
// dest through ADDR_MOD_6 (dest += 2, programmed by sigmoid_appx_init), so there is no TTINCRWC per
// row. Requires ADDR_MOD_6 = dest + 2 and ADDR_MOD_7 = 0 on entry.
template <int ITERATIONS = 8>
inline void calculate_sigmoid_appx() {
    static_assert(ITERATIONS >= 4 && ITERATIONS % 2 == 0, "calculate_sigmoid_appx pipelines rows in pairs");
    constexpr unsigned HALF_BF16 = 0x3F00;  // SFPADDI immediate: 0.5f
    constexpr unsigned LUT_MODE = sfpi::SFPLUT_MOD0_SGN_RETAIN;

    // Rows 0 and 1 in flight.
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPLUT(p_sfpu::LREG4, LUT_MODE, 0);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 /*row 1*/);
    TTI_SFPLUT(p_sfpu::LREG5, LUT_MODE, 0);
    TTI_SFPADDI(HALF_BF16, p_sfpu::LREG4, 0);
    // Body for rows r, r+1 (r even): load r+2, store r, lut r+2, addi r+1; then the same one row
    // on. The two rows still unstored put each load four dest steps ahead of the counter.
    load_replay_buf<Exec>(0 /*start*/, 8 /*len*/, [] {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 4 /*row r+2*/);
        TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPLUT(p_sfpu::LREG4, LUT_MODE, 0);
        TTI_SFPADDI(HALF_BF16, p_sfpu::LREG5, 0);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 4 /*row r+3*/);
        TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPLUT(p_sfpu::LREG5, LUT_MODE, 0);
        TTI_SFPADDI(HALF_BF16, p_sfpu::LREG4, 0);
    });
#pragma GCC unroll 8
    for (int d = 4; d < ITERATIONS; d += 2) {
        TTI_REPLAY(0, 8, 0, 0);
    }
    // Drain rows ITERATIONS-2 and ITERATIONS-1.
    TTI_SFPADDI(HALF_BF16, p_sfpu::LREG5, 0);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
}

inline void sigmoid_appx_init() {
    // calculate_sigmoid_appx stores through ADDR_MOD_6 and needs dest += 2 per row: the invariant hw_configure sets,
    // programmed here again so the kernel does not depend on it. ADDR_MOD_7 must be 0.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);

    // Load the 3 fp16b LUT coefficients into LReg0-2
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut8si(0.22656f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut8si(0.26562f, -0.04687f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut8si(0.0f, 0.5f);
}

}  // namespace sfpu
}  // namespace ckernel
