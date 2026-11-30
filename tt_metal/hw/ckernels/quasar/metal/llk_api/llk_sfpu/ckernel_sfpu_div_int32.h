// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

/** @brief Int32 true-division math policy, out = float(in0) / float(in1), shared by Dest and SrcS. */
struct DivInt32Math {
    using value_type = sfpi::vInt;

    static void init_op() { _init_reciprocal_<false>(); }

    // The operands are sign-magnitude, the form the int32 -> fp32 conversion takes.
    sfpi_inline static sfpi::vFloat apply(sfpi::vSMag in0, sfpi::vSMag in1) {
        sfpi::vFloat result = 1.0f;

        v_if(in0 == 0 || in0 != in1) {
            sfpi::vFloat float_in0 = sfpi::convert<sfpi::vFloat>(in0, sfpi::RoundMode::Nearest);
            sfpi::vFloat float_in1 = sfpi::convert<sfpi::vFloat>(in1, sfpi::RoundMode::Nearest);
            sfpi::vFloat recip_in1 = _sfpu_reciprocal_<2>(float_in1);
            result = float_in0 * recip_in1;
            // Residual correction using the remainder (a - q*b) * (1/b). The reciprocal is only
            // accurate to ~1 ulp, so exact quotients (e.g. 28/14) can land 1 ulp off (2.0000001).
            // One residual step snaps exact quotients to the correct value
            // Note: this cannot recover precision already lost when |operand| > 2^24 is rounded during
            // the int32 -> fp32 conversion.
            //   in1 == 0: recip is +/-inf and (a - inf*0) would produce a NaN, corrupting the
            //             intended inf/-inf/NaN result of division by zero.
            v_if(in1 != 0) { result = result + (float_in0 - result * float_in1) * recip_in1; }
            v_endif;
        }
        v_endif;
        return result;
    }

    // An I32 SrcS slice holds sign-magnitude Int32, so its values are taken as they are.
    sfpi_inline static sfpi::vFloat apply(sfpi::vInt in0, sfpi::vInt in1) {
        return apply(sfpi::as<sfpi::vSMag>(in0), sfpi::as<sfpi::vSMag>(in1));
    }
};

/**
 * @brief Int32 true division over two Dest operand tiles into a float result tile.
 *
 * @tparam LAYOUT: SFPSTORE format of the result; Default lets the HW derive it from the ALU config.
 * @note Call @ref div_init first.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_div_int32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    // The inputs are in 2's complement form: the I32 load into vSMag converts them.
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vSMag>>;
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const Input in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Input in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Output out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<DivInt32Math, 1 /*ITERATIONS*/>(in0, in1, out);
        sfpi::dst_reg++;
    }
}

/** @brief SrcS Int32 true-division op type: I32 operands, F32 result; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using DivInt32Srcs =
    SrcsBinary<DivInt32Math, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>(), sfpi::DataLayout::F32>;

template <bool APPROXIMATION_MODE>
inline void div_init() {
    DivInt32Math::init_op();
}

}  // namespace ckernel::sfpu
