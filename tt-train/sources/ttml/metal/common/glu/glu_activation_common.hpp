// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// What the host and the compute kernels share about the gated activations: the activation's id, swigluoai's
// default constants, the alpha range its SFPU routines take, and how a compute kernel reads the two constants.
//
// Included by host code and by compute kernels: it uses nothing but fixed-width integers.

#pragma once

#include <cstdint>

namespace ttml::metal {

// How a gated feed-forward block combines its gate and up branches into h:
//   Silu       h = silu(gate) * up
//   SwigluOai  h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g),   g = min(gate, limit)
// A compute kernel gets the value as a compile-time argument.
enum class GluActivationKind : uint32_t { Silu = 0, SwigluOai = 1 };

inline constexpr float kSwigluOaiDefaultAlpha = 1.702F;
inline constexpr float kSwigluOaiDefaultLimit = 7.0F;

// The alpha values swigluoai's SFPU routines take. They switch to products scaled by 2^64 at the whole-number gate
// trunc(-64 / alpha), which keeps alpha * |gate| within alpha of 64 there. Above the range that product falls far
// enough below 64 for a scaled gradient to overflow; below it the routines were not checked.
inline constexpr float kSwigluOaiMinAlpha = 0.00390625F;  // 2^-8
inline constexpr float kSwigluOaiMaxAlpha = 8.0F;

// The largest limit swigluoai's SFPU routines take. At the switch gate the gradient routine forms
// (up + 1) * a'(g) * dL/dh at 2^64 times its value, with up + 1 as large as limit + 1. For dL/dh at the top of BF16
// that product stays in fp32 while (limit + 1) * (t - 1) * exp(-t) * 2^64 < 1, t = alpha * |switch gate|. Over the
// alpha range t is smallest just above alpha = 64 / 9 (56.9), which allows limit + 1 up to about 4,900.
inline constexpr float kSwigluOaiMaxLimit = 1024.0F;

// alpha and limit as swigluoai's SFPU routines read them, from the bit patterns of two fp32 values that reach a
// compute kernel as compile-time arguments.
template <uint32_t alpha_bits, uint32_t limit_bits>
struct SwigluOaiConstants {
    static constexpr float alpha = __builtin_bit_cast(float, alpha_bits);
    static constexpr float limit = __builtin_bit_cast(float, limit_bits);
};

}  // namespace ttml::metal
