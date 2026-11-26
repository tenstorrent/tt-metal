// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

/** @brief Abs math policy, shared by Dest and SrcS. */
struct AbsMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return sfpi::abs(x); }
};

inline void abs_init() {
    // calculate_abs_int32 advances Dest through ADDR_MOD_6 on its store (the SFPU load/store addr_mod
    // field is 3 bits wide on Quasar, so the store names the slot directly). Float abs does not read it.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

// Whether BF16 DEST runs the generated abs kernel as one call over the whole tile.
inline constexpr bool abs_bf16_whole_tile = false;

/**
 * @brief Float abs of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = 8,
    bool is_fp32_dest_acc_en = true,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_abs() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<AbsMath, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS abs op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using AbsSrcs = SrcsUnary<AbsMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

// Replay window of the row body: recorded into replay bank 0 on every call (the bank mac, gcd and
// binary max/min record into), so an op that records into those slots at init time must be
// re-initialised after this one. Needs ADDR_MOD_6 = {dest.incr = SFP_ROWS} from abs_init().
constexpr std::uint32_t ABS_INT32_REPLAY_SLOT = 0;
constexpr std::uint32_t ABS_INT32_REPLAY_LEN = 3;

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_abs_int32() {
    static_assert(ITERATIONS >= 1, "the recorded row body is replayed once per row");
    // sfpi emits the row body (SFPLOAD, SFPABS, SFPSTORE: sfpi::abs(vInt) is the dedicated integer
    // SFPABS) straight into the replay buffer. Quasar's REPLAY cannot execute while loading, so the
    // body is recorded without executing and then replayed once per row: one RISC issue per row.
    // The store advances Dest by one sfpi row (SFP_ROWS Dest counter rows) through ADDR_MOD_6, in
    // place of a TTINCRWC, which would be a fourth instruction in the window.
    TTI_REPLAY(ABS_INT32_REPLAY_SLOT, ABS_INT32_REPLAY_LEN, 0, 0, 0, 1);
    const sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
    sfpi::dst_reg[0].mode<sfpi::DataLayout::M32>(ADDR_MOD_6) = sfpi::abs(v);
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_REPLAY(ABS_INT32_REPLAY_SLOT, ABS_INT32_REPLAY_LEN, 0, 0, 0, 0);
    }
}

}  // namespace sfpu
}  // namespace ckernel
