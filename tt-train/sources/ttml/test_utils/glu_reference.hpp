// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>

#include "metal/common/glu/glu_activation.hpp"

namespace ttml::test_utils {

// One element of a gated activation h = act(gate, up) in float64, with its partial derivatives.
struct GluElement {
    double h;
    double dh_dgate;
    double dh_dup;
};

// The float64 reference of one element of `activation`:
//     SiLU gating: h = silu(gate) * up
//     swigluoai:   h = (u + 1) * g * sigmoid(alpha * g),   g = min(gate, limit),   u = clamp(up, -limit, limit)
// A clamped input passes no gradient; one exactly at its limit does, as PyTorch's clamp and the kernels have it, and
// an infinity a clamp bounds acts as the limit. The other special inputs (NaN, gate = -inf, an infinite SiLU input)
// and the cut-off below which the kernels' gradients are dL/dh * 0 follow each kernel's own rules, which the tests
// that sweep every bf16 gate add around this reference.
// sigmoid(-x) is computed directly rather than as 1 - sigmoid(x), which loses precision for large x.
inline GluElement glu_reference(const metal::GluActivation& activation, const double gate, const double up) {
    const auto sigmoid = [](const double x) { return 1.0 / (1.0 + std::exp(-x)); };
    if (activation.kind == metal::GluActivationKind::SwigluOai) {
        const double alpha = activation.alpha;
        const double limit = activation.limit;
        const double g = std::min(gate, limit);
        const double u = std::clamp(up, -limit, limit);
        const double s = sigmoid(alpha * g);
        return GluElement{
            .h = (u + 1.0) * g * s,
            .dh_dgate = gate <= limit ? (u + 1.0) * s * (1.0 + alpha * g * sigmoid(-alpha * g)) : 0.0,
            .dh_dup = up >= -limit && up <= limit ? g * s : 0.0,
        };
    }
    const double s = sigmoid(gate);
    return GluElement{
        .h = gate * s * up,
        .dh_dgate = up * s * (1.0 + gate * sigmoid(-gate)),
        .dh_dup = gate * s,
    };
}

}  // namespace ttml::test_utils
