// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_trisc_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// atan2(y, x) of one row, quadrant-resolved, IEEE corner cases (|x| == |y|, both zero, negative x including -0.0, NaN).
// Dest width and APPROXIMATION_MODE select independent pieces:
//   polynomial: 7-term on a 32-bit Dest, else 3-term; APPROXIMATION_MODE does not select it
//   store rounding: round-to-nearest bf16 on a 16-bit Dest only; a 32-bit Dest keeps the full-width result
//   reciprocal: LUT seed only when APPROXIMATION_MODE or a 16-bit Dest; LUT seed plus two Newton-Raphson steps for a
//               32-bit Dest without APPROXIMATION_MODE
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_atan2_(sfpi::vFloat y, sfpi::vFloat x) {
    // Reciprocal only: LUT seed is bf16-accurate; two Newton steps are used solely on
    // the precise FP32-Dest path. Polynomial degree and store rounding stay on Dest width.
    constexpr int recip_iterations = (APPROXIMATION_MODE || !is_fp32_dest_acc_en) ? 0 : 2;

    sfpi::vFloat r;
    sfpi::vFloat q;
    sfpi::vFloat s;

    // setsgn (not abs) clears the sign bit, so a ±NaN operand still reaches max — the NaN
    // special case at the end depends on that.
    auto [min, max] = sfpi::min_max(sfpi::setsgn(x, 0 /* sgn */), sfpi::setsgn(y, 0 /* sgn */));

    // a = min(|x|, |y|) / max(|x|, |y|), i.e. a is on [0, 1].
    sfpi::vFloat a = min * _sfpu_reciprocal_<recip_iterations>(max);

    // Minimax atan(a): Dest width only — 7-term on FP32 Dest, 3-term otherwise.
    // APPROXIMATION_MODE does not select this path.

    if constexpr (is_fp32_dest_acc_en) {
        q = 0x1.01cp-8f;
        s = a * a;
        sfpi::vFloat c6 = -0x1.4bcp-6f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c6.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c5 = 0x1.93p-5f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c5.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c4 = -0x1.48cp-4f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c4.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c3 = 0x1.bd4p-4f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c3.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c2 = -0x1.24p-3f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c2.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c1 = 0x1.99938ap-3f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c1.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c0 = -0x1.555558p-2f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c0.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    } else {
        q = -0x1.de8p-5f;
        s = a * a;
        sfpi::vFloat c1 = 0x1.668p-3f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c1.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c0 = -0x1.54p-2f;
        q = __builtin_rvtt_sfpmad(q.get(), s.get(), c0.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    }
    sfpi::vFloat half_pi = 0x1.921fb6p+0f;
    sfpi::vFloat t = q * s;
    sfpi::vFloat x_abs = sfpi::setsgn(x, 0 /* sgn */);
    r = t * a + a;

    // Special cases:

    v_if(sfpi::as<sfpi::vInt>(min) >= sfpi::as<sfpi::vInt>(x_abs)) {
        // if |y| ≥ |x| then r = π/2 - r
        r = half_pi - r;
        v_if(sfpi::as<sfpi::vInt>(min) >= sfpi::as<sfpi::vInt>(max)) {
            // if |x| = |y| (including both infinite), then r = π/4
            r = sfpi::addexp(half_pi, -1 /* exp */);
            v_if(max == 0.0f) {
                // if both zero, then r = ±0
                // SFPI note: the later v_if(x < 0.0f) behaves like a signbit check, so r=-0
                // is handled by that path.
                r = 0.0f;
            }
            v_endif;
        }
        v_endif;
    }
    v_endif;

    // if sign of x is negative (including x=-0), then r = π - r
    v_if(x < 0.0f) {
        sfpi::vFloat pi = sfpi::addexp(half_pi, 1 /* exp */);
        r = pi - r;
    }
    v_endif;

    // 16-bit Dest only. FP32 Dest keeps the full-width result, including APPROXIMATION_MODE.
    if constexpr (!is_fp32_dest_acc_en) {
        r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
    }

    r = sfpi::copysgn(r, y);

    // As integers, every NaN bit pattern sorts above +inf; min_max propagated a NaN operand
    // into max (see above), so this one compare catches NaN in either operand.
    sfpi::vFloat infinity = std::numeric_limits<float>::infinity();
    v_if(sfpi::as<sfpi::vInt>(infinity) < sfpi::as<sfpi::vInt>(max)) { r = std::numeric_limits<float>::quiet_NaN(); }
    v_endif;

    return r;
}

/** @brief atan2 math policy (inputs: y, x), shared by Dest and SrcS. */
template <bool APPROXIMATION_MODE, bool IS_FP32>
struct Atan2Math {
    using value_type = sfpi::vFloat;

    // LUT-only reciprocal, or the Newton-Raphson constant for the precise FP32 path.
    static void init_op() { _init_reciprocal_<APPROXIMATION_MODE || !IS_FP32>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat y, sfpi::vFloat x) {
        return _sfpu_atan2_<APPROXIMATION_MODE, IS_FP32>(y, x);
    }
};

/** @brief Math of op::Atan2 on Dest and SrcS; a 32-bit layout takes the 7-term polynomial. */
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Atan2<APPROXIMATION_MODE>, LAYOUT> {
    using type = Atan2Math<APPROXIMATION_MODE, LAYOUT == sfpi::DataLayout::F32>;
};

// atan2(in0, in1) over two Dest tiles into a third, which may be either input; call calculate_sfpu_atan2_init with
// the same arguments first.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool is_fp32_dest_acc_en = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_atan2(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    SfpuDestOp<Atan2Math<APPROXIMATION_MODE, is_fp32_dest_acc_en>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::
        calculate(dst_index_in0, dst_index_in1, dst_index_out);
}

// Programs the reciprocal Atan2Math uses; APPROXIMATION_MODE and is_fp32_dest_acc_en as for calculate_sfpu_atan2.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_sfpu_atan2_init() {
    Atan2Math<APPROXIMATION_MODE, is_fp32_dest_acc_en>::init_op();
}

}  // namespace sfpu
}  // namespace ckernel
