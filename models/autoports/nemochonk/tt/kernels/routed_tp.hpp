// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

// W2 accumulates into FP32. Reuse the BF16 page on the wire to carry
// the bits of binary16(x/8) with 128 added to the magnitude. This keeps
// every transport code (including encoded zero) a normal BF16. The extra
// range covers the checkpoint bound 333 * 256 * 3.2 for a TP shard.
namespace routed_tp {
#ifdef TRISC_MATH
inline sfpi::vFloat encode(sfpi::vFloat x) {
    using namespace sfpi;
    vFloat mag = sfpi::abs(x);
    v_if(as<vInt>(mag) >= 0x48fff000) {
        // |x| >= 524160, infinities and NaNs get a finite transport
        // sentinel. Decode propagates a nonfinite result.
        mag = 0x1p19f;
    }
    v_endif;
    v_if(mag < 0x1p-11f) {
        // Round subnormals to the 2^-21 quantum using the FP32 ulp
        // at 4. Keep both operations separate, including under -ffast-math.
        vFloat rounded = mag + 4.0f;
        vFloat small = sfpi::copysgn(rounded, rounded) - 4.0f;
        mag = (small + 0x1p-11f) * 0.5f;
    }
    v_endif;
    // Three leading fraction bits move into the exponent byte. BF16
    // packing rounds the seven remaining significant fraction bits.
    vUInt code = (as<vUInt>(mag) << 3) + 0x34800000U;
    return sfpi::copysgn(as<vFloat>(code), x);
}

inline sfpi::vFloat decode(sfpi::vFloat wire) {
    using namespace sfpi;
    vUInt code = as<vUInt>(sfpi::abs(wire));
    vFloat mag = as<vFloat>((code >> 3) + 0x39700000U);
    v_if(mag < 0x1p-11f) {
        // Also accept raw zero in the 256 padded values or an idle row.
        mag = sfpi::max((mag + mag) - 0x1p-11f, 0.0f);
    }
    v_endif;
    v_if(mag >= 0x1p19f) { mag = as<vFloat>(vUInt(0x7f800000U)); }
    v_endif;
    return sfpi::copysgn(mag, wire);
}

inline void encode_face() {
    // The two lane parities of one live row per worker.
    for (uint32_t i = 0; i < 2; ++i) {
        sfpi::dst_reg[0] = encode(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

inline void reduce_face() {
    using namespace sfpi;
    for (uint32_t i = 0; i < 8; ++i) {
        // Preserve the pairwise reduction order through the final add.
        const auto left = decode(dst_reg[0]) + decode(dst_reg[32]);
        const auto right = decode(dst_reg[64]) + decode(dst_reg[96]);
#ifdef NEMO_ROUTED_RMS
        dst_reg[0] = left + right;
#else
        // Round once for both TF32 inputs to the FPU normalization.
        vUInt bits = as<vUInt>(left + right);
        vUInt odd = (bits >> 13) & 1;
        dst_reg[0] = as<vFloat>((bits + 0x0fffU + odd) & 0xffffe000U);
#endif
        dst_reg++;
    }
}
#endif

ALWI void send() {
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(encode_face, 0, VectorMode::R)));
}

ALWI void reduce() {
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(reduce_face, 0, VectorMode::RC)));
}
}  // namespace routed_tp
