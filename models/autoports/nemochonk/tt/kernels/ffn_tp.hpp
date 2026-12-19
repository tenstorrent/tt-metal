// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"

// Binary16 in the existing BF16 TP pages. As in routed_tp, bias the
// magnitude by 128 so even signed zero is a normal BF16 on the wire.
// Unscaled here. For a W2 shard, 256 times the largest absolute row
// sum is below 16,695 (shared) or 52,766 (dense) on this checkpoint.
namespace ffn_tp {
#ifdef TRISC_MATH
ALWI sfpi::vFloat encode(sfpi::vFloat x) {
    using namespace sfpi;
    vFloat mag = sfpi::abs(x);
    // Three high fraction bits move into the exponent byte. The
    // existing BF16 packer rounds the remaining seven fraction bits.
    vUInt code = (as<vUInt>(mag) << 3) + 0x40800000U;
    v_if(mag < 0x1p-14f) {
        // The FP32 ulp at 0.5 is the binary16 subnormal quantum
        // 2^-24. Its low ten bits hold the rounded magnitude, with
        // a possible carry into the first normal code.
        code = (as<vUInt>(mag + 0.5f) << 16) + 0x00800000U;
    }
    v_endif;
    v_if(as<vInt>(mag) >= 0x477ff000) {
        // Overflow, NaN and infinity get a finite transport sentinel.
        code = 0x7c800000U;
    }
    v_endif;
    return sfpi::copysgn(as<vFloat>(code), x);
}

ALWI sfpi::vFloat decode(sfpi::vFloat wire) {
    using namespace sfpi;
    vUInt code = as<vUInt>(sfpi::abs(wire));
    vFloat y = as<vFloat>((code >> 3) + 0x37f00000U);
    // For an exponent-zero half, y has an implicit leading one.
    // Undo it with 2*y - 2^-14. Larger exponents take y unchanged.
    vFloat mag = sfpi::min(y, sfpi::max((y + y) - 0x1p-14f, 0.0f));
    v_if(y >= 0x1p16f) { mag = as<vFloat>(vUInt(0x7f800000U)); }
    v_endif;
    return sfpi::copysgn(mag, wire);
}

template <uint32_t steps>
inline void encode_face() {
    for (uint32_t i = 0; i < steps; ++i) {
        sfpi::dst_reg[0] = encode(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

// Ordinary reductions use contiguous DST 0..3. Early MoE reductions
// keep the first rank in its result slot and reuse DST 3..5 for peers.
template <uint32_t dst = 0, uint32_t first = 1>
ALWI sfpi::vFloat sum() {
    using namespace sfpi;
    const auto lo = decode(dst_reg[32 * dst]) + decode(dst_reg[32 * first]);
    const auto hi = decode(dst_reg[32 * (first + 1)]) + decode(dst_reg[32 * (first + 2)]);
    return lo + hi;
}

template <uint32_t dst, uint32_t first>
inline void reduce_face() {
    for (uint32_t i = 0; i < 8; ++i) {
        sfpi::dst_reg[32 * dst] = sum<dst, first>();
        sfpi::dst_reg++;
    }
}
#endif

// Two parity vectors per face for single-row tiles. Batched dense
// workers cover both upper faces of each group of up to eight rows.
template <uint32_t steps = 2>
ALWI void send([[maybe_unused]] uint32_t tile = 0) {
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(encode_face<steps>, tile, VectorMode::R)));
}

template <uint32_t dst = 0, uint32_t first = 1>
ALWI void reduce() {
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(reduce_face<dst, first>, 0, VectorMode::RC)));
}
}  // namespace ffn_tp
