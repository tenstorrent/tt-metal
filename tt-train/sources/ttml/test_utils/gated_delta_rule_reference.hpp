// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ttml::test_utils {

// A gated delta rule problem on the host, token-major: q, k [B, T, HK, K]; v [B, T, HV, V]; g, beta [B, T, HV];
// h0 [B, HV, K, V], or empty for a zero initial state.  Value head h reads key head h / (HV / HK).
struct GatedDeltaRuleProblem {
    uint32_t B, T, HK, HV, K, V;
    std::span<const float> q, k, v, g, beta, h0;
    double scale;
};

// o [T, V] of one value head, and its states: S_0 .. S_T as [T + 1, K, V] (S_0 the initial state) when they were
// kept, else S_T alone as [K, V].
struct GatedDeltaRuleHeadForward {
    std::vector<double> o, states;
};

// Value head h of sequence b, token by token in double: S = exp(g) S; S += k (beta (v - S^T k))^T; o = scale S^T q.
// One head at a time, so keeping every state costs (T + 1) * K * V doubles, not B * HV times that.
inline GatedDeltaRuleHeadForward gated_delta_rule_head_forward(
    const GatedDeltaRuleProblem& p, uint32_t b, uint32_t h, bool keep_states) {
    const size_t kv = size_t{p.K} * p.V;
    const uint32_t hk = h / (p.HV / p.HK);
    GatedDeltaRuleHeadForward out{
        std::vector<double>(size_t{p.T} * p.V, 0.0),
        std::vector<double>(keep_states ? (size_t{p.T} + 1U) * kv : kv, 0.0)};
    double* s = out.states.data();
    if (!p.h0.empty()) {
        const auto h0 = p.h0.subspan((size_t{b} * p.HV + h) * kv, kv);
        std::copy(h0.begin(), h0.end(), s);
    }
    std::vector<double> read(p.V);
    for (uint32_t t = 0; t < p.T; ++t) {
        if (keep_states) {
            std::copy(s, s + kv, s + kv);
            s += kv;
        }
        const size_t gate_at = (size_t{b} * p.T + t) * p.HV + h;
        const float* q = &p.q[((size_t{b} * p.T + t) * p.HK + hk) * p.K];
        const float* k = &p.k[((size_t{b} * p.T + t) * p.HK + hk) * p.K];
        const float* v = &p.v[((size_t{b} * p.T + t) * p.HV + h) * p.V];
        const double decay = std::exp(static_cast<double>(p.g[gate_at]));
        std::fill(read.begin(), read.end(), 0.0);
        for (uint32_t i = 0; i < p.K; ++i) {
            for (uint32_t j = 0; j < p.V; ++j) {
                s[i * p.V + j] *= decay;
                read[j] += s[i * p.V + j] * k[i];
            }
        }
        for (uint32_t j = 0; j < p.V; ++j) {
            read[j] = (v[j] - read[j]) * p.beta[gate_at];
        }
        double* o = &out.o[size_t{t} * p.V];
        for (uint32_t i = 0; i < p.K; ++i) {
            for (uint32_t j = 0; j < p.V; ++j) {
                s[i * p.V + j] += k[i] * read[j];
                o[j] += p.scale * s[i * p.V + j] * q[i];
            }
        }
    }
    return out;
}

}  // namespace ttml::test_utils
