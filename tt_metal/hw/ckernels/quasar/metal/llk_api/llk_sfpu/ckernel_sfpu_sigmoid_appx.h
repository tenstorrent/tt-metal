// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// result = lut(x) + 0.5, Blackhole coefficients. sigmoid_appx_init loads the table into the LUT
// config registers, overwriting the SFPU constants in LReg9-11, so no sfpi code that needs them may
// run between the init and the loop.

/**
 * @brief Approximate sigmoid math policy, shared by Dest and SrcS: lut(x) + 0.5 with the 3-segment fp8 SFPU LUT.
 *
 * @note init_op() overwrites the SFPU constants in LReg9-11 (0.0, 1.0 and the programmable -1.0,
 *       vConstFloatPrgm3) with the table: no sfpi code that needs them may run between it and the rows.
 */
struct SigmoidAppxMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // Load the 3 fp8 LUT coefficient pairs into the LUT config registers. Written through
        // _sfpu_load_config32_ because the assembler rejects an sfpi SFPCONFIG to CREG 9 and 10
        // (tt-metal #51346).
        math::_sfpu_load_config32_(sfpi::CREG_IDX_LUT_SLOPES + 0, 0, sfpi::sLut8si(0.22656f, 0.0f).get());
        math::_sfpu_load_config32_(sfpi::CREG_IDX_LUT_SLOPES + 1, 0, sfpi::sLut8si(0.26562f, -0.04687f).get());
        math::_sfpu_load_config32_(sfpi::CREG_IDX_LUT_SLOPES + 2, 0, sfpi::sLut8si(0.0f, 0.5f).get());
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) { return sfpi::lut<sfpi::LutMode::Fp8x3>(in) + 0.5f; }
};

// Passes are pipelined in pairs (4 slots each): each pass's load and store sit between the previous
// pass's LUT and its add. The stores advance Dest through ADDR_MOD_6, set by sigmoid_appx_init.
// Values carried between passes are pinned through l_reg[] so the recorded body ends in the state it
// starts in. Quasar cannot execute while recording, so the body is recorded, then replayed per pass.
inline constexpr sfpi::LRegs SIGMOID_APPX_EVEN_LREG = sfpi::LRegs::LReg4;
inline constexpr sfpi::LRegs SIGMOID_APPX_ODD_LREG = sfpi::LRegs::LReg5;
inline constexpr unsigned SIGMOID_APPX_REPLAY_START = 0;
inline constexpr unsigned SIGMOID_APPX_REPLAY_LEN = 8;

/**
 * @brief Approximate sigmoid of a Dest span in place: the row of @ref SigmoidAppxMath, its LUT and its add
 *        software-pipelined across the passes.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref sigmoid_appx_init before this.
 */
template <int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_sigmoid_appx() {
    static_assert(ITERATIONS >= 2 && ITERATIONS % 2 == 0, "calculate_sigmoid_appx pipelines passes in pairs");
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;

    // Passes 0 and 1 in flight.
    {
        sfpi::vFloat even = sfpi::lut<sfpi::LutMode::Fp8x3>(Input{}.load(0));
        sfpi::l_reg[SIGMOID_APPX_ODD_LREG] = sfpi::lut<sfpi::LutMode::Fp8x3>(Input{}.load(1));
        sfpi::l_reg[SIGMOID_APPX_EVEN_LREG] = even + 0.5f;
    }
    // Body for passes r, r+1 (r even): load r+2, store r, lut r+2, addi r+1; then the same one pass
    // on. The two passes still unstored put each load two passes ahead of the counter.
    TTI_REPLAY(SIGMOID_APPX_REPLAY_START, SIGMOID_APPX_REPLAY_LEN, 0, 0, 0, 1);
    {
        sfpi::vFloat even = sfpi::l_reg[SIGMOID_APPX_EVEN_LREG];
        sfpi::vFloat odd = sfpi::l_reg[SIGMOID_APPX_ODD_LREG];
        sfpi::vFloat next = Input{}.load(2);
        Output{}.store(0, even);
        even = sfpi::lut<sfpi::LutMode::Fp8x3>(next);
        odd += 0.5f;
        next = Input{}.load(2);
        Output{}.store(0, odd);
        sfpi::l_reg[SIGMOID_APPX_ODD_LREG] = sfpi::lut<sfpi::LutMode::Fp8x3>(next);
        sfpi::l_reg[SIGMOID_APPX_EVEN_LREG] = even + 0.5f;
    }
#pragma GCC unroll 8
    for (int d = 2; d < ITERATIONS; d += 2) {
        TTI_REPLAY(SIGMOID_APPX_REPLAY_START, SIGMOID_APPX_REPLAY_LEN, 0, 0, 0, 0);
    }
    // Drain passes ITERATIONS-2 and ITERATIONS-1.
    {
        sfpi::vFloat even = sfpi::l_reg[SIGMOID_APPX_EVEN_LREG];
        sfpi::vFloat odd = sfpi::l_reg[SIGMOID_APPX_ODD_LREG];
        odd += 0.5f;
        Output{}.store(0, even);
        Output{}.store(0, odd);
    }
}

/** @brief SrcS approximate sigmoid op type; Sfpi only. Its init_op() overwrites the SFPU constants in LReg9-11. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using SigmoidAppxSrcs = SrcsUnary<SigmoidAppxMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

inline void sigmoid_appx_init() {
    // calculate_sigmoid_appx stores through ADDR_MOD_6: Dest += SFP_ROWS per pass.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);

    SigmoidAppxMath::init_op();
}

}  // namespace sfpu
}  // namespace ckernel
