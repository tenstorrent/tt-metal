// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The two swigluoai activation ops, metal::swigluoai_elemwise_fw and metal::swiglu_elemwise_bw with the swigluoai
// activation: their accuracy, program-cache, in-place and validation tests, with NaN inputs among them, which Python
// cannot send to the device. tests/python/test_swigluoai_elemwise.py checks the bindings only. With
//     g = min(gate, limit),   u = clamp(up, -limit, limit),   a(x) = x * s(alpha * x),   s = sigmoid
// the ops compute
//     h        = (u + 1) * a(g)
//     dL/dgate = dL/dh * (u + 1) * a'(g)   where gate <= limit, else 0
//     a'(x)    = s(alpha x) * (1 + alpha x s(-alpha x))
//     dL/dup   = dL/dh * a(g)              where -limit <= up <= limit, else 0
// The program-cache tests launch an op again with the same specs and fresh tensors while every earlier tensor stays
// alive, so the cache hit must read and write the new buffers.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/glu/glu_activation.hpp"
#include "metal/ops/swiglu_elemwise_bw/swiglu_elemwise_bw.hpp"
#include "metal/ops/swigluoai_elemwise_fw/swigluoai_elemwise_fw.hpp"
#include "test_utils/bf16_ulp.hpp"
#include "test_utils/device_tensors.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "tt-metalium/data_formats/bfloat16.hpp"

class SwigluOaiOpTest : public ttml::test_utils::DeviceSuiteTest {};

namespace {

using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using ttml::test_utils::device_with_empty_program_cache;
using ttml::test_utils::expect_each_within_bf16_ulp;
using ttml::test_utils::expect_new_buffers;
using ttml::test_utils::expect_unchanged;
using ttml::test_utils::filled_on_device_in_tiles;
using ttml::test_utils::on_device_padded_to;
using ttml::test_utils::two_core_group_rows_shape;
using ttml::test_utils::zeros_on_device;

// Each result is rounded to bf16 once from fp32, so every element is within 1 ULP (measured 0.51).
constexpr double kMaxUlp = 1.0;
constexpr float kBf16Max = 3.3895313892515355e+38F;
constexpr float kSmallestNormal = 1.1754943508222875e-38F;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// The activation's two numbers. The defaults are the model's.
struct Constants {
    float alpha = 1.702F;
    float limit = 7.0F;
};

ttml::metal::GluActivation swigluoai(const Constants& c = {}) {
    return {.kind = ttml::metal::GluActivationKind::SwigluOai, .alpha = c.alpha, .limit = c.limit};
}

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// float64 h. A NaN gate or up and gate = -inf (as -inf * 0) give NaN; the other infinities are clamped.
double forward_reference(double gate, double up, const Constants& c = {}) {
    if (std::isnan(gate) || std::isnan(up) || gate == -kInf) {
        return kNaN;
    }
    const double limit = c.limit;
    const double g = std::min(gate, limit);
    return (std::clamp(up, -limit, limit) + 1.0) * g * sigmoid(c.alpha * g);
}

struct Grads {
    double dgate;
    double dup;
};

// float64 gradients, with the routine's conventions: no gradient through a clamped value, whatever dL/dh is, a value
// at the limit included in the unclamped ones; dL/dh * 0 for a finite gate with alpha * gate below -190 ln 2, where
// the sigmoid is too small to hold: zero, or NaN for an infinite or NaN dL/dh; a NaN dL/d(gate) for a NaN gate,
// gate = -inf or a NaN up; a NaN dL/d(up) for a NaN gate or gate = -inf where up is not clamped; no gradient for a
// NaN up.
Grads backward_reference(double gate, double up, double dh, const Constants& c = {}) {
    const double alpha = c.alpha;
    const double limit = c.limit;
    const bool gate_gives_nan = std::isnan(gate) || gate == -kInf;
    const bool vanished = std::isfinite(gate) && alpha * gate < -190.0 * std::numbers::ln2;
    const double g = std::min(gate, limit);
    Grads out{0.0, 0.0};
    if (gate_gives_nan || std::isnan(up)) {
        out.dgate = kNaN;
    } else if (vanished) {
        out.dgate = dh * 0.0;
    } else if (gate <= limit) {
        const double s = sigmoid(alpha * g);
        out.dgate = dh * (std::clamp(up, -limit, limit) + 1.0) * (s * (1.0 + alpha * g * sigmoid(-alpha * g)));
    }
    if (!std::isnan(up) && up >= -limit && up <= limit) {
        if (gate_gives_nan) {
            out.dup = kNaN;
        } else if (vanished) {
            out.dup = dh * 0.0;
        } else {
            out.dup = dh * g * sigmoid(alpha * g);
        }
    }
    return out;
}

// Whether `got` is `expected` as a bf16 DEST stores it, within kMaxUlp (see matches_bf16_dest).
bool matches(float got, double expected) {
    return ttml::test_utils::matches_bf16_dest(got, expected, kMaxUlp);
}

// ----------------------------------------------------------------------------
// Random inputs
// ----------------------------------------------------------------------------

struct Inputs {
    ttnn::Tensor gate;
    ttnn::Tensor up;
    ttnn::Tensor dh;
    xt::xarray<float> gate_stored;  // what the kernels read: the values rounded to bf16
    xt::xarray<float> up_stored;
    xt::xarray<float> dh_stored;
};

// gate and up in [-12, 12] reach both sides of every clamp of the default limit; dL/dh in [-1, 1].
Inputs make_inputs(const std::vector<uint32_t>& shape, uint32_t seed) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    Inputs in;
    in.gate = core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -12.0F, 12.0F, seed), device);
    in.up = core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -12.0F, 12.0F, seed + 1U), device);
    in.dh = core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 2U), device);
    in.gate_stored = core::to_xtensor(in.gate);
    in.up_stored = core::to_xtensor(in.up);
    in.dh_stored = core::to_xtensor(in.dh);
    return in;
}

void expect_forward(const ttnn::Tensor& h, const Inputs& in, const std::string& label, const Constants& c = {}) {
    xt::xarray<double> expected = xt::zeros<double>(in.gate_stored.shape());
    for (size_t i = 0; i < expected.size(); ++i) {
        expected.data()[i] = forward_reference(in.gate_stored.data()[i], in.up_stored.data()[i], c);
    }
    expect_each_within_bf16_ulp(ttml::core::to_xtensor(h), expected, label, kMaxUlp);
}

void expect_backward(
    const ttml::metal::SwigluElemwiseBwResult& grads,
    const Inputs& in,
    const std::string& label,
    const Constants& c = {}) {
    xt::xarray<double> expected_dgate = xt::zeros<double>(in.gate_stored.shape());
    xt::xarray<double> expected_dup = xt::zeros<double>(in.gate_stored.shape());
    for (size_t i = 0; i < expected_dgate.size(); ++i) {
        const auto expected =
            backward_reference(in.gate_stored.data()[i], in.up_stored.data()[i], in.dh_stored.data()[i], c);
        expected_dgate.data()[i] = expected.dgate;
        expected_dup.data()[i] = expected.dup;
    }
    expect_each_within_bf16_ulp(ttml::core::to_xtensor(grads.dL_dlinear1), expected_dgate, label + " dgate", kMaxUlp);
    expect_each_within_bf16_ulp(ttml::core::to_xtensor(grads.dL_dgate), expected_dup, label + " dup", kMaxUlp);
}

// The same op with its default activation: h = silu(gate) * up.
void expect_silu_backward(
    const ttml::metal::SwigluElemwiseBwResult& grads, const Inputs& in, const std::string& label) {
    xt::xarray<double> expected_dgate = xt::zeros<double>(in.gate_stored.shape());
    xt::xarray<double> expected_dup = xt::zeros<double>(in.gate_stored.shape());
    for (size_t i = 0; i < expected_dgate.size(); ++i) {
        const double gate = in.gate_stored.data()[i];
        const double s = sigmoid(gate);
        expected_dgate.data()[i] =
            in.dh_stored.data()[i] * in.up_stored.data()[i] * (s * (1.0 + gate * sigmoid(-gate)));
        expected_dup.data()[i] = in.dh_stored.data()[i] * gate * s;
    }
    expect_each_within_bf16_ulp(ttml::core::to_xtensor(grads.dL_dlinear1), expected_dgate, label + " dgate", kMaxUlp);
    expect_each_within_bf16_ulp(ttml::core::to_xtensor(grads.dL_dgate), expected_dup, label + " dup", kMaxUlp);
}

void check_forward(uint32_t batch, uint32_t seq, uint32_t inner) {
    const auto in = make_inputs({batch, 1U, seq, inner}, 100U + inner);
    const Constants c;
    const auto h = ttml::metal::swigluoai_elemwise_fw(in.gate, in.up, c.alpha, c.limit);
    ASSERT_EQ(h.logical_shape(), ttnn::Shape({batch, 1U, seq, inner}));
    expect_forward(h, in, "forward");
}

void check_backward(uint32_t batch, uint32_t seq, uint32_t inner) {
    const auto in = make_inputs({batch, 1U, seq, inner}, 200U + inner);
    const auto grads = ttml::metal::swiglu_elemwise_bw(in.gate, in.up, in.dh, swigluoai());
    ASSERT_EQ(grads.dL_dlinear1.logical_shape(), ttnn::Shape({batch, 1U, seq, inner}));
    ASSERT_EQ(grads.dL_dgate.logical_shape(), ttnn::Shape({batch, 1U, seq, inner}));
    expect_backward(grads, in, "backward");
}

// ----------------------------------------------------------------------------
// Every BF16 gate
// ----------------------------------------------------------------------------

constexpr uint32_t kGates = 65536U;
constexpr uint32_t kWidth = 256U;

// A bf16 TILE tensor [1, 1, values / kWidth, kWidth] of raw bit patterns.
ttnn::Tensor from_bf16_bits(const std::vector<bfloat16>& values) {
    return ttml::test_utils::from_bf16_bits(
        values, ttnn::Shape({1U, 1U, static_cast<uint32_t>(values.size() / kWidth), kWidth}));
}

// Every one of the 65536 bf16 bit patterns, `sets` times over.
ttnn::Tensor every_gate(size_t sets) {
    std::vector<bfloat16> gates(sets * kGates);
    for (size_t i = 0; i < gates.size(); ++i) {
        gates[i] = std::bit_cast<bfloat16>(static_cast<uint16_t>(i % kGates));
    }
    return from_bf16_bits(gates);
}

// values[s] next to every gate of set s.
ttnn::Tensor per_set(const std::vector<float>& values) {
    std::vector<bfloat16> out(values.size() * kGates);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = ttml::test_utils::bf16_bits_of(values[i / kGates]);
    }
    return from_bf16_bits(out);
}

size_t count_nan(const std::vector<float>& values) {
    return static_cast<size_t>(std::count_if(values.begin(), values.end(), [](float v) { return std::isnan(v); }));
}

constexpr float kFloatInf = std::numeric_limits<float>::infinity();
constexpr float kFloatNaN = std::numeric_limits<float>::quiet_NaN();
// 127 mantissas of either sign with an all-ones exponent.
constexpr size_t kNaNGatesPerSet = 2U * 127U;

}  // namespace

// ============================================================================
// Section 1: accuracy against a float64 oracle
// ============================================================================
// A row goes through the kernels in blocks of four tiles. I/32 of 1 and 3 is a short block alone, 16 is full blocks
// alone with batch > 1, and 40 x 150 is a full block followed by a short one in a shape that is not whole tiles.

TEST_F(SwigluOaiOpTest, Forward_MatchesReference_1x256x32) {
    check_forward(1U, 256U, 32U);
}

TEST_F(SwigluOaiOpTest, Forward_MatchesReference_1x128x96) {
    check_forward(1U, 128U, 96U);
}

TEST_F(SwigluOaiOpTest, Forward_MatchesReference_2x64x512) {
    check_forward(2U, 64U, 512U);
}

TEST_F(SwigluOaiOpTest, Forward_MatchesReference_1x40x150) {
    check_forward(1U, 40U, 150U);
}

TEST_F(SwigluOaiOpTest, Backward_MatchesReference_1x256x32) {
    check_backward(1U, 256U, 32U);
}

TEST_F(SwigluOaiOpTest, Backward_MatchesReference_1x128x96) {
    check_backward(1U, 128U, 96U);
}

TEST_F(SwigluOaiOpTest, Backward_MatchesReference_2x64x512) {
    check_backward(2U, 64U, 512U);
}

TEST_F(SwigluOaiOpTest, Backward_MatchesReference_1x40x150) {
    check_backward(1U, 40U, 150U);
}

// Every one of the 65536 bf16 bit patterns as the gate, next to each up value: ordinary ones, the limit on either
// side, up + 1 = 0, the extremes of bf16, both infinities and a NaN. This reaches what random values do not: the
// underflow of exp, the 2^64-scaled product for very negative gates, and infinite and NaN inputs. A subnormal gate
// may be read as zero.
TEST_F(SwigluOaiOpTest, Forward_EveryBf16Gate) {
    using namespace ttml;
    const Constants c;
    const std::vector<float> ups = {
        1.0F,
        -0.5F,
        3.0F,
        c.limit,
        -c.limit,
        300.0F,
        -1.0F,
        kBf16Max,
        -kBf16Max,
        kSmallestNormal,
        kFloatInf,
        -kFloatInf,
        kFloatNaN};
    const auto gate = every_gate(ups.size());
    const auto up = per_set(ups);
    const auto got = core::to_vector(metal::swigluoai_elemwise_fw(gate, up, c.alpha, c.limit));
    const auto gate_stored = core::to_vector(gate);
    const auto up_stored = core::to_vector(up);
    ASSERT_EQ(got.size(), gate_stored.size());
    ASSERT_EQ(count_nan(gate_stored), kNaNGatesPerSet * ups.size()) << "every NaN gate must reach the device as a NaN";
    ASSERT_EQ(count_nan(up_stored), size_t{kGates}) << "the NaN up must reach the device as a NaN";

    size_t mismatches = 0;
    std::ostringstream first_mismatches;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = gate_stored[i];
        const double u = up_stored[i];
        const double expected = forward_reference(g, u);
        bool ok = matches(got[i], expected);
        if (g != 0.0 && std::abs(g) < static_cast<double>(kSmallestNormal)) {
            ok = ok || matches(got[i], forward_reference(0.0, u));
        }
        if (!ok && mismatches++ < 8U) {
            first_mismatches << "\n  gate " << g << ", up " << u << ": h " << got[i] << " (expected " << expected
                             << ")";
        }
    }
    EXPECT_EQ(mismatches, 0U) << "results beyond " << kMaxUlp << " bf16 ULP or of the wrong class"
                              << first_mismatches.str();
}

// The same gates next to pairs of dL/dh and up: ordinary values, up at and past the limit on either side, up + 1 = 0,
// the largest dL/dh against the smallest up + 1, the extremes of bf16 on either operand, an infinite or NaN up, and
// an infinite or NaN dL/dh next to an ordinary up, a clamped one and up + 1 = 0.
TEST_F(SwigluOaiOpTest, Backward_EveryBf16Gate) {
    using namespace ttml;
    const Constants c;
    struct Pair {
        float dh;
        float up;
    };
    const std::vector<Pair> pairs = {
        {1.0F, 1.0F},
        {-0.5F, 3.0F},
        {1.0F, c.limit},
        {1.0F, -c.limit},
        {1.0F, 7.03125F},
        {1.0F, -7.03125F},
        {1.0F, -1.0F},
        {kBf16Max, -0.99609375F},
        {kBf16Max, 1.0F},
        {kSmallestNormal, 1.0F},
        {4.0F, kSmallestNormal},
        {1.0F, kFloatInf},
        {1.0F, -kFloatInf},
        {1.0F, kFloatNaN},
        {kFloatInf, 1.0F},
        {kFloatInf, 7.03125F},
        {kFloatInf, -1.0F},
        {kFloatNaN, 1.0F},
        {kFloatNaN, 7.03125F}};
    std::vector<float> dhs;
    std::vector<float> ups;
    for (const auto& pair : pairs) {
        dhs.push_back(pair.dh);
        ups.push_back(pair.up);
    }
    const auto gate = every_gate(ups.size());
    const auto up = per_set(ups);
    const auto dh = per_set(dhs);
    const auto grads = metal::swiglu_elemwise_bw(gate, up, dh, swigluoai());
    const auto got_dgate = core::to_vector(grads.dL_dlinear1);
    const auto got_dup = core::to_vector(grads.dL_dgate);
    const auto gate_stored = core::to_vector(gate);
    const auto up_stored = core::to_vector(up);
    const auto dh_stored = core::to_vector(dh);
    ASSERT_EQ(got_dgate.size(), gate_stored.size());
    ASSERT_EQ(got_dup.size(), gate_stored.size());
    ASSERT_EQ(count_nan(gate_stored), kNaNGatesPerSet * ups.size()) << "every NaN gate must reach the device as a NaN";
    ASSERT_EQ(count_nan(up_stored), size_t{kGates}) << "the NaN up must reach the device as a NaN";
    ASSERT_EQ(count_nan(dh_stored), 2U * size_t{kGates}) << "each NaN dL/dh must reach the device as a NaN";

    size_t mismatches = 0;
    std::ostringstream first_mismatches;
    for (size_t i = 0; i < gate_stored.size(); ++i) {
        const double g = gate_stored[i];
        const double u = up_stored[i];
        const double d = dh_stored[i];
        const auto expected = backward_reference(g, u, d);
        bool dgate_ok = matches(got_dgate[i], expected.dgate);
        bool dup_ok = matches(got_dup[i], expected.dup);
        if (g != 0.0 && std::abs(g) < static_cast<double>(kSmallestNormal)) {
            const auto flushed = backward_reference(0.0, u, d);
            dgate_ok = dgate_ok || matches(got_dgate[i], flushed.dgate);
            dup_ok = dup_ok || matches(got_dup[i], flushed.dup);
        }
        if (!(dgate_ok && dup_ok) && mismatches++ < 8U) {
            first_mismatches << "\n  gate " << g << ", dL/dh " << d << ", up " << u << ": dgate " << got_dgate[i]
                             << " (expected " << expected.dgate << "), dup " << got_dup[i] << " (expected "
                             << expected.dup << ")";
        }
    }
    EXPECT_EQ(mismatches, 0U) << "gradients beyond " << kMaxUlp << " bf16 ULP or of the wrong class"
                              << first_mismatches.str();
}

// ============================================================================
// Section 2: program-cache hits, and what must not share a program
// ============================================================================
// Each test clears the cache so that its first launch is the miss. Launch seeds are 10 apart because make_inputs
// draws gate, up and dL/dh from seed, seed + 1 and seed + 2.

TEST_F(SwigluOaiOpTest, Forward_CacheHitReadsFreshBuffers_TwoCoreGroups) {
    using namespace ttml;
    auto& device = device_with_empty_program_cache();
    const auto shape = two_core_group_rows_shape(64U);
    const Constants c;

    const auto a = make_inputs(shape, 1U);
    const auto entries_before_miss = device.num_program_cache_entries();
    const auto a_h = metal::swigluoai_elemwise_fw(a.gate, a.up, c.alpha, c.limit);
    ASSERT_GT(device.num_program_cache_entries(), entries_before_miss) << "the first launch must compile a program";
    expect_forward(a_h, a, "launch A");
    const auto a_h_result = core::to_xtensor(a_h);

    // Same specs, new values, launch A's tensors still alive.
    const auto b = make_inputs(shape, 11U);
    const auto entries_before_hit = device.num_program_cache_entries();
    const auto b_h = metal::swigluoai_elemwise_fw(b.gate, b.up, c.alpha, c.limit);
    EXPECT_EQ(device.num_program_cache_entries(), entries_before_hit) << "launch B must reuse launch A's program";
    expect_new_buffers({a.gate, a.up, a_h}, {b.gate, b.up, b_h}, "launch B");
    expect_forward(b_h, b, "launch B (cache hit)");

    expect_unchanged(a.gate, a.gate_stored, "launch A gate");
    expect_unchanged(a_h, a_h_result, "launch A h");
}

// alpha and limit are compiled into the kernel, so other values need a program of their own.
TEST_F(SwigluOaiOpTest, Forward_OtherConstantsCompileTheirOwnProgram) {
    using namespace ttml;
    auto& device = device_with_empty_program_cache();
    const std::vector<uint32_t> shape = {1U, 1U, 64U, 64U};
    const Constants model;
    const Constants other{.alpha = 1.0F, .limit = 10.0F};

    const auto a = make_inputs(shape, 21U);
    const auto a_h = metal::swigluoai_elemwise_fw(a.gate, a.up, model.alpha, model.limit);
    expect_forward(a_h, a, "the model's constants");

    const auto b = make_inputs(shape, 31U);
    const auto entries = device.num_program_cache_entries();
    const auto b_h = metal::swigluoai_elemwise_fw(b.gate, b.up, other.alpha, other.limit);
    EXPECT_GT(device.num_program_cache_entries(), entries) << "other constants must not reuse the program";
    expect_forward(b_h, b, "alpha 1, limit 10", other);
}

// SiLU and swigluoai are two kernels of one op: neither may run on the other's cached program.
TEST_F(SwigluOaiOpTest, Backward_SiluAndSwigluOaiKeepSeparatePrograms_TwoCoreGroups) {
    using namespace ttml;
    auto& device = device_with_empty_program_cache();
    const auto shape = two_core_group_rows_shape(64U);

    const auto a = make_inputs(shape, 41U);
    auto entries = device.num_program_cache_entries();
    const auto a_grads = metal::swiglu_elemwise_bw(a.gate, a.up, a.dh);
    ASSERT_GT(device.num_program_cache_entries(), entries) << "the first launch must compile a program";
    expect_silu_backward(a_grads, a, "SiLU");

    const auto b = make_inputs(shape, 51U);
    entries = device.num_program_cache_entries();
    const auto b_grads = metal::swiglu_elemwise_bw(b.gate, b.up, b.dh, swigluoai());
    EXPECT_GT(device.num_program_cache_entries(), entries) << "swigluoai must not reuse SiLU's program";
    expect_backward(b_grads, b, "swigluoai");

    // Same specs as launch B, new values, every earlier tensor still alive.
    const auto c = make_inputs(shape, 61U);
    entries = device.num_program_cache_entries();
    const auto c_grads = metal::swiglu_elemwise_bw(c.gate, c.up, c.dh, swigluoai());
    EXPECT_EQ(device.num_program_cache_entries(), entries) << "launch C must reuse launch B's program";
    expect_new_buffers(
        {b.gate, b.up, b.dh, b_grads.dL_dlinear1, b_grads.dL_dgate},
        {c.gate, c.up, c.dh, c_grads.dL_dlinear1, c_grads.dL_dgate},
        "launch C");
    expect_backward(c_grads, c, "swigluoai (cache hit)");

    // SiLU reads neither constant, so a SiLU launch with other values runs on launch A's program too.
    const auto d = make_inputs(shape, 71U);
    entries = device.num_program_cache_entries();
    const metal::GluActivation silu_with_other_constants{
        .kind = metal::GluActivationKind::Silu, .alpha = 3.0F, .limit = 2.0F};
    const auto d_grads = metal::swiglu_elemwise_bw(d.gate, d.up, d.dh, silu_with_other_constants);
    EXPECT_EQ(device.num_program_cache_entries(), entries) << "launch D must reuse launch A's program";
    expect_silu_backward(d_grads, d, "SiLU (cache hit)");
}

TEST_F(SwigluOaiOpTest, Backward_OtherConstantsCompileTheirOwnProgram) {
    using namespace ttml;
    auto& device = device_with_empty_program_cache();
    const std::vector<uint32_t> shape = {1U, 1U, 64U, 64U};
    const Constants other{.alpha = 0.5F, .limit = 3.0F};

    const auto a = make_inputs(shape, 81U);
    const auto a_grads = metal::swiglu_elemwise_bw(a.gate, a.up, a.dh, swigluoai());
    expect_backward(a_grads, a, "the model's constants");

    const auto b = make_inputs(shape, 91U);
    const auto entries = device.num_program_cache_entries();
    const auto b_grads = metal::swiglu_elemwise_bw(b.gate, b.up, b.dh, swigluoai(other));
    EXPECT_GT(device.num_program_cache_entries(), entries) << "other constants must not reuse the program";
    expect_backward(b_grads, b, "alpha 0.5, limit 3", other);
}

// ============================================================================
// Section 3: where the results are written
// ============================================================================

TEST_F(SwigluOaiOpTest, Forward_WritesIntoAPreallocatedOutputAndOverAnInput) {
    using namespace ttml;
    const std::vector<uint32_t> shape = {1U, 1U, 64U, 96U};
    const Constants c;
    const auto in = make_inputs(shape, 101U);

    const auto preallocated = zeros_on_device(shape);
    const auto h = metal::swigluoai_elemwise_fw(in.gate, in.up, c.alpha, c.limit, preallocated);
    EXPECT_EQ(h.buffer()->address(), preallocated.buffer()->address());
    expect_forward(preallocated, in, "preallocated output");

    const auto h_over_gate = metal::swigluoai_elemwise_fw(in.gate, in.up, c.alpha, c.limit, in.gate);
    EXPECT_EQ(h_over_gate.buffer()->address(), in.gate.buffer()->address());
    expect_forward(in.gate, in, "over gate");
    expect_unchanged(in.up, in.up_stored, "up");

    const auto other = make_inputs(shape, 121U);
    const auto h_over_up = metal::swigluoai_elemwise_fw(other.gate, other.up, c.alpha, c.limit, other.up);
    EXPECT_EQ(h_over_up.buffer()->address(), other.up.buffer()->address());
    expect_forward(other.up, other, "over up");
    expect_unchanged(other.gate, other.gate_stored, "gate");
}

// How the expert op calls it: the gate gradient replaces gate.
TEST_F(SwigluOaiOpTest, Backward_WritesTheGateGradientOverGate) {
    using namespace ttml;
    const auto in = make_inputs({1U, 1U, 64U, 96U}, 111U);
    const auto grads = metal::swiglu_elemwise_bw(in.gate, in.up, in.dh, swigluoai(), in.gate);
    EXPECT_EQ(grads.dL_dlinear1.buffer()->address(), in.gate.buffer()->address());
    expect_backward(grads, in, "over gate");
    expect_unchanged(in.up, in.up_stored, "up");
    expect_unchanged(in.dh, in.dh_stored, "dL/dh");
}

// Each gradient replaces the input it is taken over.
TEST_F(SwigluOaiOpTest, Backward_WritesBothGradientsOverTheirInputs) {
    using namespace ttml;
    const auto in = make_inputs({1U, 1U, 64U, 96U}, 131U);
    const auto grads = metal::swiglu_elemwise_bw(in.gate, in.up, in.dh, swigluoai(), in.gate, in.up);
    EXPECT_EQ(grads.dL_dlinear1.buffer()->address(), in.gate.buffer()->address());
    EXPECT_EQ(grads.dL_dgate.buffer()->address(), in.up.buffer()->address());
    expect_backward(grads, in, "over gate and up");
    expect_unchanged(in.dh, in.dh_stored, "dL/dh");
}

// ============================================================================
// Section 4: validation
// ============================================================================

TEST_F(SwigluOaiOpTest, ForwardRejectsAnUpOfAnotherShape) {
    const auto gate = zeros_on_device({1U, 1U, 32U, 64U});
    const auto up = zeros_on_device({1U, 1U, 32U, 32U});
    EXPECT_THAT(
        [&] { (void)ttml::metal::swigluoai_elemwise_fw(gate, up, 1.702F, 7.0F); },
        ThrowsMessage<std::runtime_error>(HasSubstr("up shape")));
}

// alpha outside [kSwigluOaiMinAlpha, kSwigluOaiMaxAlpha] would run past what the SFPU routines are built for; a NaN
// is outside every range.
TEST_F(SwigluOaiOpTest, RejectsConstantsOutsideTheirRange) {
    const auto tensor = zeros_on_device({1U, 1U, 32U, 32U});
    const std::vector<float> bad_alphas = {
        0.0F,
        -1.702F,
        std::nextafter(ttml::metal::kSwigluOaiMinAlpha, 0.0F),
        std::nextafter(ttml::metal::kSwigluOaiMaxAlpha, kFloatInf),
        65.0F,
        kFloatInf,
        kFloatNaN};
    for (const float alpha : bad_alphas) {
        EXPECT_THAT(
            [&] { (void)ttml::metal::swigluoai_elemwise_fw(tensor, tensor, alpha, 7.0F); },
            ThrowsMessage<std::runtime_error>(HasSubstr("alpha must be in")))
            << "forward, alpha " << alpha;
        EXPECT_THAT(
            [&] { (void)ttml::metal::swiglu_elemwise_bw(tensor, tensor, tensor, swigluoai({.alpha = alpha})); },
            ThrowsMessage<std::runtime_error>(HasSubstr("alpha must be in")))
            << "backward, alpha " << alpha;
    }
    const std::vector<float> bad_limits = {
        0.0F, -1.0F, std::nextafter(ttml::metal::kSwigluOaiMaxLimit, kFloatInf), 8192.0F, kFloatInf, kFloatNaN};
    for (const float limit : bad_limits) {
        EXPECT_THAT(
            [&] { (void)ttml::metal::swigluoai_elemwise_fw(tensor, tensor, 1.702F, limit); },
            ThrowsMessage<std::runtime_error>(HasSubstr("limit must be positive")))
            << "forward, limit " << limit;
        EXPECT_THAT(
            [&] { (void)ttml::metal::swiglu_elemwise_bw(tensor, tensor, tensor, swigluoai({.limit = limit})); },
            ThrowsMessage<std::runtime_error>(HasSubstr("limit must be positive")))
            << "backward, limit " << limit;
    }
}

// Both ends of the alpha range, and a limit that is not a bf16 value, stay within the tolerance. At alpha 8 the
// routines switch to their 2^64-scaled products at gate -8, inside the random gates, and results reach below the
// smallest normal, where zero is accepted (see matches()).
TEST_F(SwigluOaiOpTest, NIGHTLY_AlphaRangeEndsAndALimitThatIsNotBf16) {
    using namespace ttml;
    const std::vector<uint32_t> shape = {1U, 1U, 32U, 64U};
    const std::vector<Constants> constants = {
        {.alpha = metal::kSwigluOaiMinAlpha}, {.alpha = metal::kSwigluOaiMaxAlpha}, {.limit = 7.3F}};
    for (const auto& c : constants) {
        const auto in = make_inputs(shape, 141U);
        const auto h = core::to_vector(metal::swigluoai_elemwise_fw(in.gate, in.up, c.alpha, c.limit));
        const auto grads = metal::swiglu_elemwise_bw(in.gate, in.up, in.dh, swigluoai(c));
        const auto dgate = core::to_vector(grads.dL_dlinear1);
        const auto dup = core::to_vector(grads.dL_dgate);
        ASSERT_EQ(h.size(), in.gate_stored.size());

        size_t mismatches = 0;
        std::ostringstream first_mismatches;
        for (size_t i = 0; i < h.size(); ++i) {
            const double g = in.gate_stored.data()[i];
            const double u = in.up_stored.data()[i];
            const double d = in.dh_stored.data()[i];
            const double expected_h = forward_reference(g, u, c);
            const auto expected = backward_reference(g, u, d, c);
            const bool ok =
                matches(h[i], expected_h) && matches(dgate[i], expected.dgate) && matches(dup[i], expected.dup);
            if (!ok && mismatches++ < 8U) {
                first_mismatches << "\n  gate " << g << ", up " << u << ", dL/dh " << d << ": h " << h[i]
                                 << " (expected " << expected_h << "), dgate " << dgate[i] << " (expected "
                                 << expected.dgate << "), dup " << dup[i] << " (expected " << expected.dup << ")";
            }
        }
        EXPECT_EQ(mismatches, 0U) << "alpha " << c.alpha << ", limit " << c.limit << ": results beyond " << kMaxUlp
                                  << " bf16 ULP or of the wrong class" << first_mismatches.str();
    }
}

// The largest limit next to the largest dL/dh, at the alpha whose switch to the 2^64-scaled products comes earliest
// (just above 64 / 9, at gate -8): the scaled gradient is closest to the top of fp32 here and must not overflow.
// gate runs across the switch, up sits at and inside both limits.
TEST_F(SwigluOaiOpTest, LargestLimitWithTheLargestGradient) {
    using namespace ttml;
    const Constants c{.alpha = 7.125F, .limit = metal::kSwigluOaiMaxLimit};
    const std::vector<float> gates = {-7.5F, -7.9375F, -8.0F, -8.5F, -9.0F, -12.0F, -16.0F, 2.0F};
    const std::vector<float> ups = {c.limit, 1020.0F, -c.limit, 1.0F};
    const std::vector<float> dhs = {kBf16Max, -kBf16Max, 1.0F, kSmallestNormal};
    const std::vector<std::size_t> shape = {1U, 1U, 32U, 32U};
    xt::xarray<float> gate = xt::zeros<float>(shape);
    xt::xarray<float> up = xt::zeros<float>(shape);
    xt::xarray<float> dh = xt::zeros<float>(shape);
    for (size_t i = 0; i < gate.size(); ++i) {
        gate.data()[i] = gates[i % gates.size()];
        up.data()[i] = ups[(i / gates.size()) % ups.size()];
        dh.data()[i] = dhs[(i / (gates.size() * ups.size())) % dhs.size()];
    }
    auto* device = &autograd::ctx().get_device();
    const auto gate_tt = core::from_xtensor(gate, device);
    const auto up_tt = core::from_xtensor(up, device);
    const auto dh_tt = core::from_xtensor(dh, device);
    ASSERT_TRUE(core::to_xtensor(gate_tt) == gate) << "the gates must be bf16 values";
    ASSERT_TRUE(core::to_xtensor(up_tt) == up) << "the up values must be bf16 values";

    const auto h = core::to_vector(metal::swigluoai_elemwise_fw(gate_tt, up_tt, c.alpha, c.limit));
    const auto grads = metal::swiglu_elemwise_bw(gate_tt, up_tt, dh_tt, swigluoai(c));
    const auto dgate = core::to_vector(grads.dL_dlinear1);
    const auto dup = core::to_vector(grads.dL_dgate);
    const auto dh_stored = core::to_vector(dh_tt);
    ASSERT_EQ(h.size(), gate.size());

    size_t mismatches = 0;
    size_t large = 0;
    std::ostringstream first_mismatches;
    for (size_t i = 0; i < h.size(); ++i) {
        const double g = gate.data()[i];
        const double u = up.data()[i];
        const double d = dh_stored[i];
        const double expected_h = forward_reference(g, u, c);
        const auto expected = backward_reference(g, u, d, c);
        large += std::isfinite(expected.dgate) && std::abs(expected.dgate) > 1.0e18 ? 1U : 0U;
        const bool ok = matches(h[i], expected_h) && matches(dgate[i], expected.dgate) && matches(dup[i], expected.dup);
        if (!ok && mismatches++ < 8U) {
            first_mismatches << "\n  gate " << g << ", up " << u << ", dL/dh " << d << ": h " << h[i] << " (expected "
                             << expected_h << "), dgate " << dgate[i] << " (expected " << expected.dgate << "), dup "
                             << dup[i] << " (expected " << expected.dup << ")";
        }
    }
    EXPECT_GT(large, 0U) << "the case must reach a large finite gate gradient";
    EXPECT_EQ(mismatches, 0U) << "results beyond " << kMaxUlp << " bf16 ULP or of the wrong class"
                              << first_mismatches.str();
}

// A tensor in 16x32 tiles has the padded shape of one in 32x32 tiles and twice the tile rows: the factories count
// rows in the tensor's own tiles and everything else in 32x32 ones.
TEST_F(SwigluOaiOpTest, RejectsTilesOtherThan32x32) {
    const std::vector<uint32_t> shape = {1U, 1U, 32U, 32U};
    const auto narrow = filled_on_device_in_tiles(shape, 0.5F, {16U, 32U});
    const auto regular = zeros_on_device(shape);
    const auto throws = [](const std::string& name) {
        return ThrowsMessage<std::runtime_error>(HasSubstr(name + " tiles must be 32x32, got 16x32"));
    };
    EXPECT_THAT([&] { (void)ttml::metal::swigluoai_elemwise_fw(narrow, regular); }, throws("gate"));
    EXPECT_THAT([&] { (void)ttml::metal::swigluoai_elemwise_fw(regular, narrow); }, throws("up"));
    EXPECT_THAT(
        [&] { (void)ttml::metal::swigluoai_elemwise_fw(regular, regular, 1.702F, 7.0F, narrow); },
        throws("preallocated_output"));
    EXPECT_THAT([&] { (void)ttml::metal::swiglu_elemwise_bw(narrow, regular, regular); }, throws("linear1"));
    EXPECT_THAT([&] { (void)ttml::metal::swiglu_elemwise_bw(regular, narrow, regular); }, throws("gate"));
    EXPECT_THAT([&] { (void)ttml::metal::swiglu_elemwise_bw(regular, regular, narrow); }, throws("dL_dprod"));
    EXPECT_THAT(
        [&] { (void)ttml::metal::swiglu_elemwise_bw(regular, regular, regular, {}, narrow); },
        throws("preallocated_dL_dlinear1"));
    EXPECT_THAT(
        [&] { (void)ttml::metal::swiglu_elemwise_bw(regular, regular, regular, {}, std::nullopt, narrow); },
        throws("preallocated_dL_dgate"));
}

// The gradient op makes its outputs from linear1's logical shape and its kernels walk linear1's padded shape: with
// one tile row of extra padding on all three inputs the writer would walk two tile rows of one-row outputs.
TEST_F(SwigluOaiOpTest, BackwardRejectsALinear1PaddedPastWholeTiles) {
    const std::vector<uint32_t> shape = {1U, 1U, 32U, 32U};
    const auto padded = on_device_padded_to(shape, {1U, 1U, 64U, 32U});
    ASSERT_EQ(padded.logical_shape(), ttnn::Shape(shape));
    ASSERT_EQ(padded.padded_shape(), ttnn::Shape({1U, 1U, 64U, 32U}));
    const auto throws = ThrowsMessage<std::runtime_error>(
        AllOf(HasSubstr("SwigluElemwiseBw: linear1 padded shape"), HasSubstr("rounded up to whole tiles")));
    EXPECT_THAT([&] { (void)ttml::metal::swiglu_elemwise_bw(padded, padded, padded); }, throws);
    EXPECT_THAT([&] { (void)ttml::metal::swiglu_elemwise_bw(padded, padded, padded, swigluoai()); }, throws);
}

// The kernels are handed raw buffer addresses, so gate and dL/dh must live on linear1's device. A second mesh object
// over the same chip is another device to the check.
TEST_F(SwigluOaiOpTest, BackwardRejectsInputsOnAnotherDevice) {
    auto& device = ttml::autograd::ctx().get_device();
    const auto regular = zeros_on_device({1U, 1U, 32U, 32U});
    const auto other_mesh = device.create_submesh(device.shape());
    const auto elsewhere = ttnn::create_device_tensor(regular.tensor_spec(), other_mesh.get());
    const auto throws = [](const std::string& name) {
        return ThrowsMessage<std::runtime_error>(
            HasSubstr("SwigluElemwiseBw: " + name + " must be on the same device as linear1"));
    };
    EXPECT_THAT([&] { (void)ttml::metal::swiglu_elemwise_bw(regular, elsewhere, regular); }, throws("gate"));
    EXPECT_THAT([&] { (void)ttml::metal::swiglu_elemwise_bw(regular, regular, elsewhere); }, throws("dL_dprod"));
}

TEST(GluActivationTest, FromNameTakesTheConstantsForSwigluOaiOnly) {
    using namespace ttml::metal;
    const auto silu = glu_activation_from_name("silu", 3.0F, 2.0F);
    EXPECT_EQ(silu.kind, GluActivationKind::Silu);
    EXPECT_EQ(silu.alpha, kSwigluOaiDefaultAlpha);
    EXPECT_EQ(silu.limit, kSwigluOaiDefaultLimit);

    const auto swigluoai = glu_activation_from_name("swigluoai", 3.0F, 2.0F);
    EXPECT_EQ(swigluoai.kind, GluActivationKind::SwigluOai);
    EXPECT_EQ(swigluoai.alpha, 3.0F);
    EXPECT_EQ(swigluoai.limit, 2.0F);

    EXPECT_THAT(
        [] { (void)glu_activation_from_name("gelu", 1.702F, 7.0F); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("Unknown activation 'gelu'")));
}
