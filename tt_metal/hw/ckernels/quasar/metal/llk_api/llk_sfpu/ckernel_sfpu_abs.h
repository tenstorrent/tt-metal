// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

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

template <bool APPROXIMATION_MODE, int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_abs() {
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat v = dst_reg[0];
        dst_reg[0] = sfpi::abs(v);
        dst_reg++;
    }
}

// Replay window of the row body: recorded into replay bank 0 on every call (the bank mac, gcd and
// binary max/min record into), so an op that records into those slots at init time must be
// re-initialised after this one. Needs ADDR_MOD_6 = {dest.incr = SFP_ROWS} from abs_init().
constexpr std::uint32_t ABS_INT32_REPLAY_SLOT = 0;
constexpr std::uint32_t ABS_INT32_REPLAY_LEN = 3;

/** @brief Int32 abs math policy; sign-magnitude clears the sign, two's complement takes the integer SFPABS. */
template <bool SIGN_MAGNITUDE_FORMAT>
struct AbsIntMath {
    using value_type = sfpi::vInt;
    sfpi_inline static sfpi::vInt apply(sfpi::vInt v) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            return sfpi::abs(sfpi::as<sfpi::vSMag>(v));
        } else {
            return sfpi::abs(v);
        }
    }
};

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

/** @brief Math of op::Abs on Dest and SrcS: float layouts, I32 (two's complement) and SM32 (sign-magnitude). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Abs, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        AbsIntMath<LAYOUT == sfpi::DataLayout::SM32>,
        AbsMath>;
};

/** @brief Dest two's-complement Int32 abs op type: a replayed row body whose store advances Dest by ADDR_MOD_6. */
template <int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AbsIntMath<false /*SIGN_MAGNITUDE_FORMAT*/>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<AbsIntMath<false /*SIGN_MAGNITUDE_FORMAT*/>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>,
          1 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void init_op() { abs_init(); }
    static void calculate() {
        static_assert(ITERATIONS >= 1, "the recorded row body is replayed once per row");
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
        // The result is a magnitude, so its I32 store issues the SFPSTORE an M32 store would.
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt, ADDR_MOD_6>>;
        // sfpi emits the row body (SFPLOAD, SFPABS, SFPSTORE: sfpi::abs(vInt) is the dedicated integer
        // SFPABS) straight into the replay buffer. Quasar's REPLAY cannot execute while loading, so the
        // body is recorded without executing and then replayed once per row: one RISC issue per row.
        // The store advances Dest by one sfpi row (SFP_ROWS Dest counter rows) through ADDR_MOD_6, in
        // place of a TTINCRWC, which would be a fourth instruction in the window.
        TTI_REPLAY(ABS_INT32_REPLAY_SLOT, ABS_INT32_REPLAY_LEN, 0, 0, 0, 1);
        using Math = AbsIntMath<false /*SIGN_MAGNITUDE_FORMAT*/>;
        calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Output{}, Input{});
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_REPLAY(ABS_INT32_REPLAY_SLOT, ABS_INT32_REPLAY_LEN, 0, 0, 0, 0);
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
