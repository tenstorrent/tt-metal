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
// Even ITERATIONS >= 2 run software-pipelined raw TTI, 4 slots per row: rows alternate their LUT
// result between LReg4 and LReg5, and each row's load and store sit between the previous row's
// SFPLUT and its SFPADDI. The two-row steady state is recorded into the replay buffer on every
// call and replayed. Stores walk dest through ADDR_MOD_6 (dest += 2, programmed per call), so
// there is no TTINCRWC per row. Requires ADDR_MOD_7 = 0 on entry. Other counts take the sfpi row
// loop.
template <int ITERATIONS = 8>
inline void calculate_sigmoid_appx() {
    if constexpr (ITERATIONS >= 2 && ITERATIONS % 2 == 0) {
        constexpr unsigned HALF_BF16 = 0x3F00;  // SFPADDI immediate: 0.5f
        constexpr unsigned LUT_MODE = sfpi::SFPLUT_MOD0_SGN_RETAIN;
        constexpr int REPLAY_LEN = 8;

        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);

        // Rows 0 and 1 in flight.
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLUT(p_sfpu::LREG4, LUT_MODE, 0);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 /*row 1*/);
        TTI_SFPLUT(p_sfpu::LREG5, LUT_MODE, 0);
        TTI_SFPADDI(HALF_BF16, p_sfpu::LREG4, 0);
        if constexpr (ITERATIONS >= 4) {
            // Body for rows r, r+1 (r even): load r+2, store r, lut r+2, addi r+1; then the same one
            // row on. The two rows still unstored put each load four dest steps ahead of the counter.
            // Recording executes it once, for rows 0 and 1.
            load_replay_buf<Exec>(0 /*start*/, REPLAY_LEN, [] {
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
                TTI_REPLAY(0 /*start_idx*/, REPLAY_LEN /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
            }
        }
        // Drain rows ITERATIONS-2 and ITERATIONS-1.
        TTI_SFPADDI(HALF_BF16, p_sfpu::LREG5, 0);
        TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    } else {
        sfpi::vLut8si si0 = sfpi::l_reg[sfpi::LRegs::LReg0];
        sfpi::vLut8si si1 = sfpi::l_reg[sfpi::LRegs::LReg1];
        sfpi::vLut8si si2 = sfpi::l_reg[sfpi::LRegs::LReg2];

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat val = sfpi::dst_reg[0];

            sfpi::dst_reg[0] = sfpi::lut(val, si0, si1, si2) + 0.5f;

            sfpi::dst_reg++;
        }

        sfpi::l_reg[sfpi::LRegs::LReg0] = si0;
        sfpi::l_reg[sfpi::LRegs::LReg1] = si1;
        sfpi::l_reg[sfpi::LRegs::LReg2] = si2;
    }
}

inline void sigmoid_appx_init() {
    // Load the 3 fp16b LUT coefficients into LReg0-2
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut8si(0.22656f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut8si(0.26562f, -0.04687f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut8si(0.0f, 0.5f);
}

}  // namespace sfpu
}  // namespace ckernel
