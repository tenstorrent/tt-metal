// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <tt_stl/assert.hpp>

#include "metal/common/glu/glu_activation_common.hpp"

namespace ttml::metal {

// A gated activation (see GluActivationKind) with its constants.
struct GluActivation {
    GluActivationKind kind{GluActivationKind::Silu};
    // SwigluOai's two constants (see check_swigluoai_constants). Silu does not read them.
    float alpha{kSwigluOaiDefaultAlpha};
    float limit{kSwigluOaiDefaultLimit};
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

// Fails unless the swigluoai kernels take these constants: alpha in [kSwigluOaiMinAlpha, kSwigluOaiMaxAlpha] and a
// positive limit of at most kSwigluOaiMaxLimit. `op` names the caller in the message.
inline void check_swigluoai_constants(const float alpha, const float limit, const std::string_view op) {
    TT_FATAL(
        alpha >= kSwigluOaiMinAlpha && alpha <= kSwigluOaiMaxAlpha,
        "{}: alpha must be in [{}, {}]. Got: {}",
        op,
        kSwigluOaiMinAlpha,
        kSwigluOaiMaxAlpha,
        alpha);
    TT_FATAL(
        limit > 0.0F && limit <= kSwigluOaiMaxLimit,
        "{}: limit must be positive and at most {}. Got: {}",
        op,
        kSwigluOaiMaxLimit,
        limit);
}

}  // namespace ttml::metal
