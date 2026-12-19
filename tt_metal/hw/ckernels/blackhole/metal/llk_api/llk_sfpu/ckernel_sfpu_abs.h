// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "lltt.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void abs_init() {
    // calculate_abs_int32 advances dest through ADDR_MOD_6 on its macro load (Blackhole has no addr_mod base,
    // so the load names the physical slot). Float abs does not read it.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    // InstructionTemplate[0]: SFPABS (int); the macro fills in VC and VD.
    TTI_SFPABS(0, 0, 12, sfpi::SFPABS_MOD1_INT);
    {
        // Slot bits: [6] VD=LREG16, [5:3] delay, [2:0] template select (simple: 4 + index; store: 3).
        constexpr uint simple_bits = 0x40 | (0 << 3) | 4;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x40 | (1 << 3) | 3;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    // The store reuses the load Mod0 (INT32).
    TTI_SFPCONFIG(0x110, 8, 1);
}

}  // namespace sfpu
}  // namespace ckernel

#include "ckernel_sfpu_abs_bf16.h"

namespace ckernel {
namespace sfpu {

// Whether BF16 DEST runs the generated abs kernel as one call over the whole tile.
inline constexpr bool abs_bf16_whole_tile = true;
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_abs() {
    if constexpr (!is_fp32_dest_acc_en && ITERATIONS == 32) {
        if (bf16_dest_abs()) {
            calculate_abs_bf16<ITERATIONS>();
            return;
        }
    }
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat v = dst_reg[0];
        dst_reg[0] = sfpi::abs(v);
        dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_abs_int32() {
    // SFPLOADMACRO schedules SFPABS (simple slot, result in LREG16) and the INT32 store of each row.
#ifndef DISABLE_SFPLOADMACRO
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
#else
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPABS_MOD1_INT);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_6, 0);
    }
#endif
}

}  // namespace sfpu
}  // namespace ckernel
