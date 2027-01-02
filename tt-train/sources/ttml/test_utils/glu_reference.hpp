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
// A clamped input passes no gradient; one exactly at its limit does, as PyTorch's clamp and the kernels have it.
// Inputs are finite: the special-value rules of the every-gate sweeps (NaN, infinities, the cut-off of
// swigluoai_gate_bw_sfpu.h) are not part of it.
inline GluElement glu_reference(const metal::GluActivation& activation, const double gate, const double up) {
    if (activation.kind == metal::GluActivationKind::SwigluOai) {
        const double alpha = activation.alpha;
        const double limit = activation.limit;
        const double g = std::min(gate, limit);
        const double u = std::clamp(up, -limit, limit);
        const double s = 1.0 / (1.0 + std::exp(-alpha * g));
        return GluElement{
            .h = (u + 1.0) * g * s,
            .dh_dgate = gate <= limit ? (u + 1.0) * s * (1.0 + alpha * g * (1.0 - s)) : 0.0,
            .dh_dup = up >= -limit && up <= limit ? g * s : 0.0,
        };
    }
    const double s = 1.0 / (1.0 + std::exp(-gate));
    return GluElement{
        .h = gate * s * up,
        .dh_dgate = up * s * (1.0 + gate * (1.0 - s)),
        .dh_dup = gate * s,
    };
}

}  // namespace ttml::test_utils
