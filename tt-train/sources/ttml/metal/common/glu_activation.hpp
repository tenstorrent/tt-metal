// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ttml::metal {

// How a gated feed-forward block combines its gate and up branches into h:
//   Silu       h = silu(gate) * up
//   SwigluOai  h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g),   g = min(gate, limit)
enum class GluActivationKind : uint32_t { Silu = 0, SwigluOai = 1 };

struct GluActivation {
    GluActivationKind kind{GluActivationKind::Silu};
    // SwigluOai's two constants, both positive. Silu does not read them.
    float alpha{1.702F};
    float limit{7.0F};
};

// The activation named "silu" or "swigluoai"; alpha and limit are taken for "swigluoai" only.
// Throws std::invalid_argument for any other name.
inline GluActivation glu_activation_from_name(const std::string_view name, const float alpha, const float limit) {
    if (name == "silu") {
        return GluActivation{};
    }
    if (name == "swigluoai") {
        return GluActivation{.kind = GluActivationKind::SwigluOai, .alpha = alpha, .limit = limit};
    }
    throw std::invalid_argument("Unknown activation '" + std::string(name) + "': expected 'silu' or 'swigluoai'");
}

}  // namespace ttml::metal
