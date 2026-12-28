// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/chunk_gated_delta_rule_bw/chunk_gated_delta_rule_bw.hpp"
#include "ops/chunk_gated_delta_rule_composite.hpp"
#include "ops/chunk_gated_delta_rule_op.hpp"
#include "test_utils/gated_delta_rule_reference.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"

// The fused backward consumes the intermediates (h, v_new, A) the composite forward saves, so every accuracy test
// runs forward -> backward on the device and compares the gradients with the token-by-token definition of the
// recurrence differentiated by hand in double precision (the same oracle as the Python tests).

namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using ttml::metal::ChunkGatedDeltaRuleBwNeeds;
using ttml::test_utils::make_uniform_vector;

constexpr auto kBF16 = ttnn::DataType::BFLOAT16;
constexpr auto kF32 = ttnn::DataType::FLOAT32;

// Gradients are accumulated in fp32 and rounded once to bf16 on the way out; the worst relative error of this suite
// is 7.8e-3 (dg of the one-head accuracy case; 6.3e-3 for the TP4 nightly case).
constexpr float kMaxRelativeL2 = 2e-2F;

struct Dims {
    uint32_t B, T, HK, HV, K, V, C;
};

// Flat host copies of the problem in the layouts the op takes: token-major [B, T, H*D], gates [B, T, HV],
// states [B, HV, K, V].
struct Problem {
    Dims d;
    std::vector<float> q, k, v, g, beta, d_out, h0, d_final;
};

struct Reference {
    std::vector<double> dq, dk, dv, dg, dbeta, dh0;
};

// Unit-norm rows of length `dim`: the recurrence diverges for keys that are not L2-normalized.
void l2_normalize_rows(std::vector<float>& x, size_t dim) {
    for (size_t i = 0; i < x.size(); i += dim) {
        double norm = 0.0;
        for (size_t j = 0; j < dim; ++j) {
            norm += static_cast<double>(x[i + j]) * x[i + j];
        }
        const auto inv = static_cast<float>(1.0 / std::sqrt(norm + 1e-12));
        for (size_t j = 0; j < dim; ++j) {
            x[i + j] *= inv;
        }
    }
}

// Each tensor draws from its own seed, seed .. seed + 7.
Problem make_problem(const Dims& d, bool with_state, bool with_d_final, uint32_t seed) {
    Problem p{.d = d};
    const size_t tokens = static_cast<size_t>(d.B) * d.T;
    p.q = make_uniform_vector(tokens * d.HK * d.K, -1.0F, 1.0F, seed);
    p.k = make_uniform_vector(tokens * d.HK * d.K, -1.0F, 1.0F, seed + 1U);
    l2_normalize_rows(p.q, d.K);
    l2_normalize_rows(p.k, d.K);
    p.v = make_uniform_vector(tokens * d.HV * d.V, -1.0F, 1.0F, seed + 2U);
    // Log-space decay as weak as the Python tests' WEAK_GATE (about -0.016 per token): a chunk keeps e^-0.5 .. e^-1 of
    // the state, so a scan that drops or doubles the carried dS fails.
    p.g = make_uniform_vector(tokens * d.HV, -0.03F, -0.002F, seed + 3U);
    p.beta = make_uniform_vector(tokens * d.HV, 0.2F, 0.9F, seed + 4U);
    p.d_out = make_uniform_vector(tokens * d.HV * d.V, -1.0F, 1.0F, seed + 5U);
    const size_t state = static_cast<size_t>(d.B) * d.HV * d.K * d.V;
    if (with_state) {
        p.h0 = make_uniform_vector(state, -0.2F, 0.2F, seed + 6U);
    }
    if (with_d_final) {
        p.d_final = make_uniform_vector(state, -0.2F, 0.2F, seed + 7U);
    }
    return p;
}

// The token-by-token definition, differentiated by hand (reverse accumulation over t):
//   P_t = exp(g_t) S_{t-1};  r_t = P_t^T k_t;  u_t = beta_t (v_t - r_t);  S_t = P_t + k_t u_t^T;  o_t = S_t^T (scale
//   q_t)
// `p` must hold the values the device saw (after bf16 rounding), so the reference does not measure the rounding.
Reference reference_vjp(const Problem& p, float scale) {
    const auto& [B, T, HK, HV, K, V, C] = p.d;
    const ttml::test_utils::GatedDeltaRuleProblem forward{B, T, HK, HV, K, V, p.q, p.k, p.v, p.g, p.beta, p.h0, scale};
    Reference ref{
        .dq = std::vector<double>(p.q.size(), 0.0),
        .dk = std::vector<double>(p.k.size(), 0.0),
        .dv = std::vector<double>(p.v.size(), 0.0),
        .dg = std::vector<double>(p.g.size(), 0.0),
        .dbeta = std::vector<double>(p.beta.size(), 0.0),
        .dh0 = std::vector<double>(p.h0.size(), 0.0)};
    const size_t kv = static_cast<size_t>(K) * V;

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t hv = 0; hv < HV; ++hv) {
            const uint32_t hk = hv / (HV / HK);
            const auto q_at = [&](uint32_t t) { return (static_cast<size_t>(b) * T + t) * HK * K + hk * K; };
            const auto v_at = [&](uint32_t t) { return (static_cast<size_t>(b) * T + t) * HV * V + hv * V; };
            const auto g_at = [&](uint32_t t) { return (static_cast<size_t>(b) * T + t) * HV + hv; };
            const size_t state_at = (static_cast<size_t>(b) * HV + hv) * kv;
            // S_0 .. S_T: S(t) is the state entering token t.
            const auto states = ttml::test_utils::gated_delta_rule_head_forward(forward, b, hv, /*keep_states=*/true);
            const auto S = [&](uint32_t t) { return &states.states[t * kv]; };

            std::vector<double> dS(kv, 0.0);
            if (!p.d_final.empty()) {
                std::copy(p.d_final.begin() + state_at, p.d_final.begin() + state_at + kv, dS.begin());
            }
            std::vector<double> dP(kv), du(V), dr(V), r(V);
            for (uint32_t t = T; t-- > 0;) {
                const double a = std::exp(static_cast<double>(p.g[g_at(t)]));
                const double beta = p.beta[g_at(t)];
                const float* d_o = &p.d_out[v_at(t)];
                const double* s_prev = S(t);
                const double* s_next = S(t + 1U);
                for (uint32_t j = 0; j < V; ++j) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < K; ++i) {
                        acc += a * s_prev[i * V + j] * p.k[q_at(t) + i];
                    }
                    r[j] = acc;
                }

                // o_t = S_t^T (scale q_t)
                for (uint32_t i = 0; i < K; ++i) {
                    double dq = 0.0;
                    for (uint32_t j = 0; j < V; ++j) {
                        dq += s_next[i * V + j] * d_o[j];
                        dS[i * V + j] += static_cast<double>(scale) * p.q[q_at(t) + i] * d_o[j];
                    }
                    ref.dq[q_at(t) + i] += scale * dq;
                }
                // S_t = P_t + k_t u_t^T
                for (uint32_t j = 0; j < V; ++j) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < K; ++i) {
                        acc += dS[i * V + j] * p.k[q_at(t) + i];
                    }
                    du[j] = acc;
                }
                for (uint32_t i = 0; i < K; ++i) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j < V; ++j) {
                        acc += dS[i * V + j] * beta * (p.v[v_at(t) + j] - r[j]);
                    }
                    ref.dk[q_at(t) + i] += acc;
                }
                // u_t = beta_t (v_t - r_t)
                double dbeta = 0.0;
                for (uint32_t j = 0; j < V; ++j) {
                    dbeta += du[j] * (p.v[v_at(t) + j] - r[j]);
                    ref.dv[v_at(t) + j] += beta * du[j];
                    dr[j] = -beta * du[j];
                }
                ref.dbeta[g_at(t)] += dbeta;
                // r_t = P_t^T k_t, then P_t = exp(g_t) S_{t-1}
                double da = 0.0;
                for (uint32_t i = 0; i < K; ++i) {
                    double dk = 0.0;
                    for (uint32_t j = 0; j < V; ++j) {
                        dk += a * s_prev[i * V + j] * dr[j];
                        dP[i * V + j] = dS[i * V + j] + p.k[q_at(t) + i] * dr[j];
                        da += s_prev[i * V + j] * dP[i * V + j];
                    }
                    ref.dk[q_at(t) + i] += dk;
                }
                ref.dg[g_at(t)] += da * a;
                for (size_t x = 0; x < kv; ++x) {
                    dS[x] = a * dP[x];
                }
            }
            if (!p.h0.empty()) {
                std::copy(dS.begin(), dS.end(), ref.dh0.begin() + state_at);
            }
        }
    }
    return ref;
}

std::vector<float> to_host(const ttnn::Tensor& t) {
    return ttml::core::to_vector<float>(t);
}

// Host problem -> device tensors, and back: the problem is overwritten with what the device holds, so bf16 rounding of
// the inputs is part of the problem and not of the error.
struct DeviceProblem {
    ttnn::Tensor q, k, v, g, beta, d_out;
    std::optional<ttnn::Tensor> h0, d_final;
};

DeviceProblem upload(
    Problem& p, bool head_major_d_out, ttnn::DataType gate_dtype = kF32, ttnn::DataType state_dtype = kF32) {
    auto* device = &ttml::autograd::ctx().get_device();
    const auto& [B, T, HK, HV, K, V, C] = p.d;
    const auto as = [&](ttnn::DataType dtype, std::vector<float>& x, const ttnn::Shape& shape) {
        auto t = dtype == kBF16 ? ttml::core::from_vector<float, kBF16>(x, shape, device)
                                : ttml::core::from_vector<float, kF32>(x, shape, device);
        x = to_host(t);
        return t;
    };
    auto q = as(kBF16, p.q, ttnn::Shape({B, 1U, T, HK * K}));
    auto k = as(kBF16, p.k, ttnn::Shape({B, 1U, T, HK * K}));
    auto v = as(kBF16, p.v, ttnn::Shape({B, 1U, T, HV * V}));
    auto g = as(gate_dtype, p.g, ttnn::Shape({B, 1U, T, HV}));
    auto beta = as(gate_dtype, p.beta, ttnn::Shape({B, 1U, T, HV}));
    auto d_out = as(kBF16, p.d_out, ttnn::Shape({B, 1U, T, HV * V}));  // also rounds the host copy
    if (head_major_d_out) {
        // [B, T, HV*V] -> [B*HV, 1, T, V]
        std::vector<float> head_major(p.d_out.size());
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < HV; ++h) {
                    for (uint32_t j = 0; j < V; ++j) {
                        head_major[((static_cast<size_t>(b) * HV + h) * T + t) * V + j] =
                            p.d_out[((static_cast<size_t>(b) * T + t) * HV + h) * V + j];
                    }
                }
            }
        }
        d_out = ttml::core::from_vector<float, kBF16>(head_major, ttnn::Shape({B * HV, 1U, T, V}), device);
    }
    std::optional<ttnn::Tensor> h0, d_final;
    if (!p.h0.empty()) {
        h0 = as(state_dtype, p.h0, ttnn::Shape({B, HV, K, V}));
    }
    if (!p.d_final.empty()) {
        d_final = as(kBF16, p.d_final, ttnn::Shape({B, HV, K, V}));
    }
    return DeviceProblem{q, k, v, g, beta, d_out, h0, d_final};
}

// The forward's saved intermediates, as the op consumes them.
ttml::ops::ChunkGatedDeltaRuleCompositeResult run_forward(
    const DeviceProblem& dp, const Dims& d, std::optional<float> scale = std::nullopt) {
    return ttml::ops::chunk_gated_delta_rule_fw_composite(
        dp.q,
        dp.k,
        dp.v,
        dp.g,
        dp.beta,
        d.K,
        dp.h0,
        d.C,
        scale,
        kF32,
        /*return_intermediates=*/true);
}

std::vector<std::optional<ttnn::Tensor>> run_backward(
    const DeviceProblem& dp,
    const Dims& d,
    const ttml::ops::ChunkGatedDeltaRuleCompositeResult& fw,
    std::optional<float> scale = std::nullopt,
    const std::optional<ttnn::Tensor>& d_final = std::nullopt,
    const ChunkGatedDeltaRuleBwNeeds& needs = {}) {
    return ttml::metal::chunk_gated_delta_rule_bw(
        dp.q, dp.k, dp.v, dp.g, dp.beta, dp.d_out, *fw.h, *fw.v_new, *fw.a, d.K, dp.h0, d_final, d.C, scale, needs);
}

void expect_close(const std::vector<double>& reference, const ttnn::Tensor& got, const std::string& name) {
    const float error = ttml::test_utils::relative_l2(to_host(got), reference);
    EXPECT_TRUE(std::isfinite(error)) << name;
    EXPECT_LE(error, kMaxRelativeL2) << name << ": relative L2 error against the double-precision oracle";
}

void expect_close(
    const std::vector<double>& reference, const std::optional<ttnn::Tensor>& got, const std::string& name) {
    ASSERT_TRUE(got.has_value()) << name << " was not returned";
    expect_close(reference, *got, name);
}

void expect_all_gradients_close(
    const Reference& ref, const std::vector<std::optional<ttnn::Tensor>>& grads, bool has_state) {
    ASSERT_EQ(grads.size(), 6U);
    expect_close(ref.dq, grads[0], "dq");
    expect_close(ref.dk, grads[1], "dk");
    expect_close(ref.dv, grads[2], "dv");
    expect_close(ref.dg, grads[3], "dg");
    expect_close(ref.dbeta, grads[4], "dbeta");
    if (has_state) {
        expect_close(ref.dh0, grads[5], "dh0");
    } else {
        EXPECT_FALSE(grads[5].has_value()) << "dh0 must be empty without an initial state";
    }
}

float default_scale(uint32_t K) {
    return 1.0F / std::sqrt(static_cast<float>(K));
}

class ChunkGatedDeltaRuleBwTest : public ttml::test_utils::DeviceSuiteTest {
protected:
    void TearDown() override {
        ttml::autograd::ctx().reset_graph();
    }
};

struct AccuracyCase {
    Dims dims;
    bool with_state;
    bool with_d_final;
    bool head_major_d_out;
    ttnn::DataType gate_dtype = kF32;
};

class ChunkGatedDeltaRuleBwAccuracyTest : public ChunkGatedDeltaRuleBwTest,
                                          public ::testing::WithParamInterface<AccuracyCase> {};

TEST_P(ChunkGatedDeltaRuleBwAccuracyTest, MatchesRecurrentOracle) {
    const auto& c = GetParam();
    auto problem = make_problem(c.dims, c.with_state, c.with_d_final, /*seed=*/11U);
    const auto dp = upload(problem, c.head_major_d_out, c.gate_dtype);

    const auto fw = run_forward(dp, c.dims);
    const auto grads = run_backward(dp, c.dims, fw, std::nullopt, dp.d_final);

    // dq, dk, dv come back in q's dtype, dg and dbeta in the gates' and dh0 in the initial state's (FLOAT32 here).
    const std::vector<ttnn::DataType> dtypes = {kBF16, kBF16, kBF16, c.gate_dtype, c.gate_dtype, kF32};
    for (size_t i = 0; i < grads.size(); ++i) {
        if (grads[i].has_value()) {
            EXPECT_EQ(grads[i]->dtype(), dtypes[i]) << "gradient " << i;
        }
    }
    const auto ref = reference_vjp(problem, default_scale(c.dims.K));
    expect_all_gradients_close(ref, grads, c.with_state);
}

// {B, T, HK, HV, K, V, C}, with_state, with_d_final, head_major_d_out[, gate_dtype]
INSTANTIATE_TEST_SUITE_P(
    Cases,
    ChunkGatedDeltaRuleBwAccuracyTest,
    ::testing::Values(
        AccuracyCase{{1, 128, 1, 1, 32, 32, 32}, false, false, false},  // one head, no optional inputs
        AccuracyCase{{1, 128, 2, 4, 64, 64, 32}, true, true, false},    // GVA G=2, both states
        AccuracyCase{{2, 128, 1, 3, 64, 64, 64}, true, false, true},    // GVA G=3, batch 2, chunk 64, head-major d_out
        AccuracyCase{{1, 128, 2, 2, 64, 128, 64}, false, true, false},  // K != V
        // 320 items, more than the 110 or 130 cores, at Vb = 2 (V is not split: B*HV is far over 24 scan units),
        // with bf16 gates.
        AccuracyCase{{5, 64, 2, 32, 64, 64, 32}, true, true, false, kBF16},
        // The Qwen3.8 TP4 heads: two V blocks of Vb = 2 (B*HV*NVB = 24 scan units) and a double-buffered
        // cb_load_vb, the only case here with more than one V block at Vb > 1.
        AccuracyCase{{1, 128, 4, 12, 128, 128, 64}, true, false, true}));

// The Qwen3.8 TP=4 training step's backward (4 key heads, 12 value heads, K = V = 128, head-major d_out, bf16 gates,
// no states) at a sequence the double precision oracle handles in seconds; the full 8192 tokens are covered by the
// Python test.
TEST_F(ChunkGatedDeltaRuleBwTest, NIGHTLY_QwenTp4HeadsAtSequence2048) {
    const Dims dims{1, 2048, 4, 12, 128, 128, 64};
    auto problem = make_problem(dims, /*with_state=*/false, /*with_d_final=*/false, /*seed=*/5U);
    const auto dp = upload(problem, /*head_major_d_out=*/true, kBF16);
    const auto fw = run_forward(dp, dims);
    const auto grads = run_backward(dp, dims, fw);
    expect_all_gradients_close(reference_vjp(problem, default_scale(dims.K)), grads, /*has_state=*/false);
}

// `needs` skips the G-plane sum of dq or dk (G = 2 here), which then comes back empty; the other gradients are always
// returned.
TEST_F(ChunkGatedDeltaRuleBwTest, NeedsClearsOnlyTheRequestedGradients) {
    const Dims dims{1, 64, 2, 4, 32, 32, 32};
    auto problem = make_problem(dims, /*with_state=*/true, /*with_d_final=*/false, /*seed=*/3U);
    const auto dp = upload(problem, /*head_major_d_out=*/false);
    const auto fw = run_forward(dp, dims);
    const auto grads = run_backward(dp, dims, fw, std::nullopt, std::nullopt, {.dq = false, .dk = true});
    ASSERT_EQ(grads.size(), 6U);
    EXPECT_FALSE(grads[0].has_value());
    const auto ref = reference_vjp(problem, default_scale(dims.K));
    expect_close(ref.dk, grads[1], "dk");
    expect_close(ref.dv, grads[2], "dv");
    expect_close(ref.dh0, grads[5], "dh0");
}

// ops::chunk_gated_delta_rule end to end: requires_grad -> needs, the initial state's dtype split (the forward takes
// it in FLOAT32, dh0 comes back in its own BFLOAT16) and add_grad.  k and beta are frozen leaves: they get no
// gradient, while the others match the oracle.
TEST_F(ChunkGatedDeltaRuleBwTest, AutogradOpWithFrozenLeaves) {
    using ttml::autograd::create_tensor;
    const Dims dims{1, 128, 2, 4, 64, 64, 32};
    auto problem = make_problem(dims, /*with_state=*/true, /*with_d_final=*/false, /*seed=*/17U);
    const auto dp = upload(problem, /*head_major_d_out=*/true, kF32, /*state_dtype=*/kBF16);

    const auto q = create_tensor(dp.q, true);
    const auto k = create_tensor(dp.k, false);
    const auto v = create_tensor(dp.v, true);
    const auto g = create_tensor(dp.g, true);
    const auto beta = create_tensor(dp.beta, false);
    const auto h0 = create_tensor(*dp.h0, true);
    auto out = ttml::ops::chunk_gated_delta_rule(q, k, v, g, beta, dims.K, dims.C, std::nullopt, h0);
    out->set_grad(dp.d_out);
    out->backward();

    EXPECT_FALSE(k->is_grad_initialized());
    EXPECT_FALSE(beta->is_grad_initialized());
    EXPECT_EQ(g->get_grad().dtype(), kF32);
    EXPECT_EQ(h0->get_grad().dtype(), kBF16);
    const auto ref = reference_vjp(problem, default_scale(dims.K));
    expect_close(ref.dq, q->get_grad(), "dq");
    expect_close(ref.dv, v->get_grad(), "dv");
    expect_close(ref.dg, g->get_grad(), "dg");
    expect_close(ref.dh0, h0->get_grad(), "dh0");
}

// The tensors a backward launch reads: the inputs, the states and the saved forward.
std::vector<ttnn::Tensor> launch_inputs(
    const DeviceProblem& dp, const ttml::ops::ChunkGatedDeltaRuleCompositeResult& fw) {
    return {dp.q, dp.k, dp.v, dp.g, dp.beta, dp.d_out, *dp.h0, *dp.d_final, *fw.h, *fw.v_new, *fw.a};
}

std::vector<ttnn::Tensor> returned(const std::vector<std::optional<ttnn::Tensor>>& grads) {
    std::vector<ttnn::Tensor> tensors;
    for (const auto& grad : grads) {
        if (grad.has_value()) {
            tensors.push_back(*grad);
        }
    }
    return tensors;
}

// A program-cache hit must read the new run's buffers and the new scale: the first run's tensors stay alive so the
// second run's land elsewhere, and `scale` is a runtime argument that the override has to refresh.  Both runs carry
// initial_state and d_final_state, so the override's slots for them and for dh0 are checked too.  One value head of
// two_core_group_units(3) chunks gives some cores three items and the others two, so the hit is checked in both core
// groups.  A different attribute that is baked into the program (d_final_state absent) must miss.  Every count is
// read just before the backward, after the uploads and the forward, which add programs of their own (the bf16 d_final
// upload does).
TEST_F(ChunkGatedDeltaRuleBwTest, ProgramCacheHitReadsNewBuffersAndScale) {
    using ttml::test_utils::CacheExpectation;
    using ttml::test_utils::expect_cache;
    using ttml::test_utils::expect_new_buffers;
    auto* device = &ttml::autograd::ctx().get_device();
    // G == 1: the host-side sum over value heads adds no program.
    const Dims dims{1, tt::constants::TILE_HEIGHT * ttml::test_utils::two_core_group_units(3U), 1, 1, 32, 32, 32};

    auto problem_a = make_problem(dims, true, true, /*seed=*/21U);
    const auto dp_a = upload(problem_a, false);
    const auto fw_a = run_forward(dp_a, dims);
    const auto grads_a = run_backward(dp_a, dims, fw_a, std::nullopt, dp_a.d_final);

    auto problem_b = make_problem(dims, true, true, /*seed=*/31U);
    const auto dp_b = upload(problem_b, false);
    const auto fw_b = run_forward(dp_b, dims);
    expect_new_buffers(launch_inputs(dp_a, fw_a), launch_inputs(dp_b, fw_b), "run B's inputs");
    const auto before_b = device->num_program_cache_entries();
    const auto grads_b = run_backward(dp_b, dims, fw_b, std::nullopt, dp_b.d_final);
    expect_cache(before_b, CacheExpectation::Hit, "a second input set at the same shape");
    expect_new_buffers(returned(grads_a), returned(grads_b), "run B's gradients");
    expect_all_gradients_close(reference_vjp(problem_b, default_scale(dims.K)), grads_b, true);

    // Same buffers, new scale: still a hit, and the gradients follow the new scale.
    const float scale = 0.25F;
    const auto grads_scaled = run_backward(dp_b, dims, fw_b, scale, dp_b.d_final);
    expect_cache(before_b, CacheExpectation::Hit, "a new scale (a runtime argument)");
    // h, v_new and A do not depend on the scale (it only multiplies q in the output), so the saved forward is reused.
    expect_all_gradients_close(reference_vjp(problem_b, scale), grads_scaled, true);

    // d_final_state is part of the program: dropping it compiles a different one.
    auto problem_c = make_problem(dims, true, false, /*seed=*/41U);
    const auto dp_c = upload(problem_c, false);
    const auto fw_c = run_forward(dp_c, dims);
    const auto before_c = device->num_program_cache_entries();
    const auto grads_c = run_backward(dp_c, dims, fw_c);
    expect_cache(before_c, CacheExpectation::Miss, "dropping d_final_state");
    expect_all_gradients_close(reference_vjp(problem_c, default_scale(dims.K)), grads_c, true);
}

// ---- validation: every case perturbs one thing of otherwise valid (all-zero) inputs ----

struct ZeroInputs {
    ttnn::Tensor q, k, v, g, beta, d_out, h, v_new, a;
};

ZeroInputs zero_inputs(const Dims& d) {
    auto* device = &ttml::autograd::ctx().get_device();
    const uint32_t BH = d.B * d.HV;
    const auto zeros = [&](const ttnn::Shape& shape, ttnn::DataType dtype) {
        return ttml::core::zeros(shape, device, dtype);
    };
    return {
        zeros(ttnn::Shape({d.B, 1U, d.T, d.HK * d.K}), kBF16),
        zeros(ttnn::Shape({d.B, 1U, d.T, d.HK * d.K}), kBF16),
        zeros(ttnn::Shape({d.B, 1U, d.T, d.HV * d.V}), kBF16),
        zeros(ttnn::Shape({d.B, 1U, d.T, d.HV}), kF32),
        zeros(ttnn::Shape({d.B, 1U, d.T, d.HV}), kF32),
        zeros(ttnn::Shape({d.B, 1U, d.T, d.HV * d.V}), kBF16),
        zeros(ttnn::Shape({BH, d.T / d.C, d.K, d.V}), kF32),
        zeros(ttnn::Shape({BH, 1U, d.T, d.V}), kF32),
        zeros(ttnn::Shape({BH, 1U, d.T, d.C}), kF32)};
}

void call_backward(const ZeroInputs& in, uint32_t key_head_dim, uint32_t chunk_size) {
    ttml::metal::chunk_gated_delta_rule_bw(
        in.q,
        in.k,
        in.v,
        in.g,
        in.beta,
        in.d_out,
        in.h,
        in.v_new,
        in.a,
        key_head_dim,
        std::nullopt,
        std::nullopt,
        chunk_size);
}

TEST_F(ChunkGatedDeltaRuleBwTest, ValidInputsAreAccepted) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    EXPECT_NO_THROW(call_backward(zero_inputs(d), d.K, d.C));
}

// ttnn builds the outputs, whose shapes need the geometry, before it validates: an extent that would divide by zero
// there must be rejected first.
TEST_F(ChunkGatedDeltaRuleBwTest, RejectsExtentsThatWouldDivideByZero) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    const auto in = zero_inputs(d);
    EXPECT_THAT(
        [&] { call_backward(in, /*key_head_dim=*/0U, d.C); },
        ThrowsMessage<std::runtime_error>(HasSubstr("key_head_dim must be a positive multiple of 32, got 0")));
    EXPECT_THAT(
        [&] { call_backward(in, /*key_head_dim=*/64U, d.C); },
        ThrowsMessage<std::runtime_error>(HasSubstr("q must be [B,1,T,HK*K] with K=64")));
    EXPECT_THAT(
        [&] { call_backward(in, d.K, /*chunk_size=*/0U); },
        ThrowsMessage<std::runtime_error>(HasSubstr("chunk_size must be 32 or 64, got 0")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsUnsupportedChunkSize) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    EXPECT_THAT(
        [&] { call_backward(zero_inputs(d), d.K, 16U); },
        ThrowsMessage<std::runtime_error>(HasSubstr("chunk_size must be 32 or 64")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsSequenceThatIsNotAMultipleOfChunk) {
    const Dims d{1, 96, 1, 1, 32, 32, 64};  // 96 = 1.5 chunks
    EXPECT_THAT(
        [&] { call_backward(zero_inputs(d), d.K, d.C); },
        ThrowsMessage<std::runtime_error>(HasSubstr("must be a multiple of chunk_size")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsValueHeadsNotDivisibleByKeyHeads) {
    const Dims d{1, 64, 2, 3, 32, 32, 32};  // 2 key heads, 3 value heads
    EXPECT_THAT(
        [&] { call_backward(zero_inputs(d), d.K, d.C); },
        ThrowsMessage<std::runtime_error>(HasSubstr("HK=2 must divide HV=3")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsHeadDimOffTheTileGrid) {
    const Dims d{1, 64, 1, 1, 48, 32, 32};
    EXPECT_THAT(
        [&] { call_backward(zero_inputs(d), d.K, d.C); },
        ThrowsMessage<std::runtime_error>(HasSubstr("key_head_dim must be a positive multiple of 32, got 48")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsRank3Inputs) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    auto in = zero_inputs(d);
    in.q = ttnn::reshape(in.q, ttnn::Shape({d.B, d.T, d.HK * d.K}));
    EXPECT_THAT(
        [&] { call_backward(in, d.K, d.C); }, ThrowsMessage<std::runtime_error>(HasSubstr("inputs must be rank 4")));
}

// At chunk 64 with K = 256 the forward runs but no V block of the backward fits L1.  With gradients enabled the
// autograd op rejects it before the forward runs: no program is compiled.
TEST_F(ChunkGatedDeltaRuleBwTest, AutogradOpRejectsABackwardThatCannotRunBeforeTheForward) {
    using ttml::autograd::create_tensor;
    const Dims d{1, 64, 1, 1, 256, 32, 64};
    const auto in = zero_inputs(d);
    auto* device = &ttml::autograd::ctx().get_device();
    const auto before = device->num_program_cache_entries();
    EXPECT_THAT(
        [&] {
            ttml::ops::chunk_gated_delta_rule(
                create_tensor(in.q, true),
                create_tensor(in.k, true),
                create_tensor(in.v, true),
                create_tensor(in.g, true),
                create_tensor(in.beta, true),
                d.K,
                d.C);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("no V block fits L1")));
    EXPECT_EQ(device->num_program_cache_entries(), before) << "the forward must not run";
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsHostTensor) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    auto in = zero_inputs(d);
    in.q = in.q.cpu();
    EXPECT_THAT(
        [&] { call_backward(in, d.K, d.C); }, ThrowsMessage<std::runtime_error>(HasSubstr("q must be on Device")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsDeallocatedQ) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    auto in = zero_inputs(d);
    in.q.deallocate(/*force=*/true);
    EXPECT_THAT([&] { call_backward(in, d.K, d.C); }, ThrowsMessage<std::runtime_error>(HasSubstr("q buffer is null")));
}

// `like`'s shape, dtype and memory config on `tile`, uninitialized: validation rejects it before any kernel reads it.
ttnn::Tensor on_tile(const ttnn::Tensor& like, const tt::tt_metal::Tile& tile) {
    const tt::tt_metal::TensorSpec spec(
        like.logical_shape(),
        tt::tt_metal::TensorLayout(like.dtype(), ttnn::PageConfig(ttnn::Layout::TILE, tile), like.memory_config()));
    return ttnn::create_device_tensor(spec, like.device());
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsNonDefaultTiles) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    const tt::tt_metal::Tile half_height({16U, 32U});
    const tt::tt_metal::Tile transposed({32U, 32U}, /*transpose_tile=*/true);
    for (const auto& tile : {half_height, transposed}) {
        auto in = zero_inputs(d);
        in.k = on_tile(in.k, tile);
        EXPECT_THAT(
            [&] { call_backward(in, d.K, d.C); },
            ThrowsMessage<std::runtime_error>(HasSubstr("k tiles must be 32x32, got")));
        in = zero_inputs(d);
        in.a = on_tile(in.a, tile);
        EXPECT_THAT(
            [&] { call_backward(in, d.K, d.C); },
            ThrowsMessage<std::runtime_error>(HasSubstr("a tiles must be 32x32, got")));
    }
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsSavedTensorsInTheWrongDtype) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    auto in = zero_inputs(d);
    in.v_new = ttnn::typecast(in.v_new, kBF16);
    EXPECT_THAT(
        [&] { call_backward(in, d.K, d.C); },
        ThrowsMessage<std::runtime_error>(HasSubstr("v_new has unsupported dtype")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsSavedTensorsFromAnotherChunkSize) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    auto in = zero_inputs(d);
    in.a = zero_inputs(Dims{1, 64, 1, 1, 32, 32, 64}).a;  // [1, 1, 64, 64]: saved with chunk 64, called with 32
    EXPECT_THAT([&] { call_backward(in, d.K, d.C); }, ThrowsMessage<std::runtime_error>(HasSubstr("a shape")));
}

TEST_F(ChunkGatedDeltaRuleBwTest, RejectsMismatchedGateDtypes) {
    const Dims d{1, 64, 1, 1, 32, 32, 32};
    auto in = zero_inputs(d);
    in.beta = ttnn::typecast(in.beta, kBF16);
    EXPECT_THAT(
        [&] { call_backward(in, d.K, d.C); },
        ThrowsMessage<std::runtime_error>(HasSubstr("beta has unsupported dtype")));
}

}  // namespace
