// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <core/xtensor_utils.hpp>
#include <limits>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/ring_sdpa_bw/ring_sdpa_bw.hpp"
#include "metal/ops/ring_sdpa_fw/ring_sdpa_fw.hpp"
#include "ring_sdpa_test_utils.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"
#include "ttnn/operations/creation/creation.hpp"

namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using tt::constants::TILE_WIDTH;
using ttml::metal::AttentionMaskType;
using ttml::metal::ops::get_ring_step_work;
using ttml::metal::ops::RingLoadBalancing;
using ttml::test_utils::CacheExpectation;
using ttml::test_utils::expect_cache;
using ttml::test_utils::relative_l2;
using ttml::test_utils::ring_sdpa::sdpa_backward;
using ttml::test_utils::ring_sdpa::sdpa_forward;
using ttml::test_utils::ring_sdpa::SdpaForward;
using ttml::test_utils::ring_sdpa::SdpaGrads;
using ttml::ttnn_fixed::distributed::RingShiftDirection;

constexpr float kSentinel = 7.0F;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr size_t kB = 1, kH = 4, kG = 2, kC = 128, kD = 64;
constexpr float kQScale = 3.0F;
constexpr double kForwardRelTol = 2e-2;
constexpr double kBackwardRelTol = 5e-2;
// A relative norm can hide an additive LSE offset that scales every probability recomputed in backward.
constexpr float kLseAbsTol = 2e-2F;

uint32_t ring_axis_of(const tt::tt_metal::distributed::MeshShape& shape) {
    uint32_t axis = 0;
    for (uint32_t i = 1; i < shape.dims(); ++i) {
        if (shape[i] > shape[axis]) {
            axis = i;
        }
    }
    return axis;
}

class SystemMeshRingSDPAChunkTest : public ttml::test_utils::SystemMeshSuiteFixture {};

xt::xarray<float> uniform(const std::array<size_t, 4>& shape, float bound, uint32_t seed) {
    return ttml::test_utils::round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(shape, -bound, bound, seed));
}

struct SubRangeData {
    xt::xarray<float> q, k, v, o, d_o;
    SdpaForward fw_full;
    SdpaGrads bw_full;
    // ZigZag chunk 0: Q[0:S) x K/V[0:half), chunk 1: Q[half:S) x K/V[0:S).
    SdpaForward fw_c0, fw_c1;
    SdpaGrads bw_c0, bw_c1;
};

SubRangeData make_data(uint32_t seed) {
    SubRangeData d;
    d.q = uniform({kB, kH, kC, kD}, kQScale, seed);
    d.k = uniform({kB, kG, kC, kD}, 1.0F, seed + 1);
    d.v = uniform({kB, kG, kC, kD}, 1.0F, seed + 2);
    d.o = uniform({kB, kH, kC, kD}, 1.0F, seed + 3);
    d.d_o = uniform({kB, kH, kC, kD}, 1.0F, seed + 4);

    d.fw_full = sdpa_forward(d.q, d.k, d.v);
    d.bw_full = sdpa_backward(d.q, d.k, d.v, d.o, d.fw_full.probabilities, d.d_o);

    constexpr size_t half = kC / 2;
    const xt::xarray<float> k_first = xt::view(d.k, xt::all(), xt::all(), xt::range(0, half), xt::all());
    const xt::xarray<float> v_first = xt::view(d.v, xt::all(), xt::all(), xt::range(0, half), xt::all());
    d.fw_c0 = sdpa_forward(d.q, k_first, v_first);
    // Both backward ranges read the same global LSE, so restrict the full probabilities without renormalizing.
    const xt::xarray<float> p_first =
        xt::view(d.fw_full.probabilities, xt::all(), xt::all(), xt::all(), xt::range(0, half));
    d.bw_c0 = sdpa_backward(d.q, k_first, v_first, d.o, p_first, d.d_o);

    const xt::xarray<float> q_second = xt::view(d.q, xt::all(), xt::all(), xt::range(half, kC), xt::all());
    const xt::xarray<float> o_second = xt::view(d.o, xt::all(), xt::all(), xt::range(half, kC), xt::all());
    const xt::xarray<float> do_second = xt::view(d.d_o, xt::all(), xt::all(), xt::range(half, kC), xt::all());
    d.fw_c1 = sdpa_forward(q_second, d.k, d.v);
    const xt::xarray<float> p_second =
        xt::view(d.fw_full.probabilities, xt::all(), xt::all(), xt::range(half, kC), xt::all());
    d.bw_c1 = sdpa_backward(q_second, d.k, d.v, o_second, p_second, do_second);
    return d;
}

xt::xarray<float> lse_to_intermediates(const xt::xarray<float>& lse) {
    const size_t B = lse.shape()[0], H = lse.shape()[1], S = lse.shape()[2];
    xt::xarray<float> out = xt::zeros<float>({B, H, S, size_t{TILE_WIDTH}});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            for (size_t s = 0; s < S; ++s) {
                out(b, h, s, 0) = lse(b, h, s);
            }
        }
    }
    return out;
}

xt::xarray<float> lse_column(const xt::xarray<float>& intermediates) {
    return xt::view(intermediates, xt::all(), xt::all(), xt::all(), 0);
}

ttnn::Tensor to_device_bf16(const xt::xarray<float>& x) {
    return ttml::core::from_xtensor<float, ttnn::DataType::BFLOAT16>(
        x, &ttml::autograd::ctx().get_device(), ttnn::Layout::TILE);
}

ttnn::Tensor to_device_fp32(const xt::xarray<float>& x) {
    return ttml::core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        x, &ttml::autograd::ctx().get_device(), ttnn::Layout::TILE);
}

std::vector<xt::xarray<float>> per_device(const ttnn::Tensor& tensor) {
    return ttml::core::to_xtensor<float>(tensor, ttml::core::IdentityComposer{});
}

uint32_t ring_id_of(uint32_t device_index, const tt::tt_metal::distributed::MeshShape& shape, uint32_t ring_axis) {
    return (device_index / shape.get_stride(ring_axis)) % shape[ring_axis];
}

float max_abs_diff(const xt::xarray<float>& a, const xt::xarray<float>& b) {
    return xt::amax(xt::abs(a - b))();
}

::testing::AssertionResult lse_close(const xt::xarray<float>& lse, const xt::xarray<float>& reference) {
    // xt::amax can skip NaNs, so use it only for diagnostics and let allclose decide.
    if (xt::allclose(lse, reference, /*rtol=*/0.0, /*atol=*/kLseAbsTol)) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << "LSE max abs error " << max_abs_diff(lse, reference) << " > " << kLseAbsTol
                                         << " or not finite";
}

bool all_equal(const xt::xarray<float>& x, float value) {
    return std::all_of(x.begin(), x.end(), [value](float v) { return v == value; });
}

struct RingSetup {
    tt::tt_metal::distributed::MeshShape mesh_shape;
    uint32_t ring_axis;
    uint32_t ring_size;
    uint32_t num_devices;
};

RingSetup ring_setup() {
    const auto mesh_shape = ttml::autograd::ctx().get_device().shape();
    const uint32_t ring_axis = ring_axis_of(mesh_shape);
    return RingSetup{mesh_shape, ring_axis, mesh_shape[ring_axis], static_cast<uint32_t>(mesh_shape.mesh_size())};
}

struct CheckedLaunch {
    CacheExpectation expectation;

    template <typename Op>
    void operator()(Op&& op) const {
        const auto entries_before = ttml::autograd::ctx().get_device().num_program_cache_entries();
        std::forward<Op>(op)();
        expect_cache(entries_before, expectation, "ring SDPA");
    }
};

template <typename Launch>
void for_each_direction_step_and_pass(const RingSetup& ring, Launch&& launch) {
    ttml::autograd::ctx().get_device().clear_program_cache();
    for (auto direction : {RingShiftDirection::Backward, RingShiftDirection::Forward}) {
        for (uint32_t step = 1; step < ring.ring_size; ++step) {
            std::vector<ttnn::Tensor> keep_alive;
            for (uint32_t pass = 0; pass < 2; ++pass) {
                SCOPED_TRACE(fmt::format(
                    "direction {} step {} pass {}",
                    direction == RingShiftDirection::Backward ? "Backward" : "Forward",
                    step,
                    pass));
                launch(
                    direction,
                    step,
                    /*seed=*/1000U * step + 10U * pass + (direction == RingShiftDirection::Forward ? 5U : 0U),
                    keep_alive,
                    CheckedLaunch{pass == 0 ? CacheExpectation::Miss : CacheExpectation::Hit});
            }
        }
    }
}

ttml::metal::RingSDPAFwInputs upload_fw(const SubRangeData& d) {
    auto* device = &ttml::autograd::ctx().get_device();
    return {
        .query = to_device_bf16(d.q),
        .key = to_device_bf16(d.k),
        .value = to_device_bf16(d.v),
        .output = ttml::core::full(ttnn::Shape{kB, kH, kC, kD}, kSentinel, device),
        .intermediates =
            ttml::core::full(ttnn::Shape{kB, kH, kC, TILE_WIDTH}, kNegInf, device, ttnn::DataType::FLOAT32)};
}

ttml::metal::RingSDPABwInputs upload_bw(const SubRangeData& d, const xt::xarray<float>& lse) {
    auto* device = &ttml::autograd::ctx().get_device();
    return {
        .grad_output = to_device_bf16(d.d_o),
        .attn_output = to_device_bf16(d.o),
        .query = to_device_bf16(d.q),
        .key = to_device_bf16(d.k),
        .value = to_device_bf16(d.v),
        .intermediates = to_device_fp32(lse_to_intermediates(lse)),
        .grad_query = ttml::core::full(ttnn::Shape{kB, kH, kC, kD}, kSentinel, device),
        .grad_key = ttml::core::full(ttnn::Shape{kB, kG, kC, kD}, kSentinel, device),
        .grad_value = ttml::core::full(ttnn::Shape{kB, kG, kC, kD}, kSentinel, device)};
}

void keep(std::vector<ttnn::Tensor>& keep_alive, const ttml::metal::RingSDPAFwInputs& c) {
    keep_alive.insert(keep_alive.end(), {c.query, c.key, c.value, c.output, c.intermediates});
}

void keep(std::vector<ttnn::Tensor>& keep_alive, const ttml::metal::RingSDPABwInputs& c) {
    keep_alive.insert(keep_alive.end(), {c.grad_output, c.attn_output, c.query, c.key, c.value});
    keep_alive.insert(keep_alive.end(), {c.intermediates, c.grad_query, c.grad_key, c.grad_value});
}

ttml::metal::ops::ring_sdpa_bw::q::RingSDPABwQInputs query_inputs(const ttml::metal::RingSDPABwInputs& c) {
    return {c.grad_output, c.attn_output, c.query, c.key, c.value, c.intermediates, c.grad_query};
}

ttml::metal::ops::ring_sdpa_bw::kv::RingSDPABwKVInputs kv_inputs(
    const ttml::metal::RingSDPABwInputs& c, const ttnn::Tensor& u_scaler) {
    return {c.grad_output, c.query, c.key, c.value, c.intermediates, c.grad_key, c.grad_value, u_scaler};
}

}  // namespace

TEST_F(SystemMeshRingSDPAChunkTest, ZigZagForwardWritesAssignedSubRangePerDevice) {
    const auto ring = ring_setup();
    constexpr size_t half = kC / 2;
    for_each_direction_step_and_pass(
        ring,
        [&](RingShiftDirection direction,
            uint32_t step,
            uint32_t seed,
            std::vector<ttnn::Tensor>& keep_alive,
            const CheckedLaunch& run_op) {
            const auto d = make_data(seed);
            const auto fw = upload_fw(d);
            keep(keep_alive, fw);

            run_op([&] {
                ttml::metal::ring_sdpa_fw(
                    fw,
                    ring.ring_size,
                    ring.ring_axis,
                    step,
                    AttentionMaskType::Causal,
                    direction,
                    RingLoadBalancing::ZigZag);
            });

            const auto out_host = per_device(fw.output);
            const auto inter_host = per_device(fw.intermediates);
            for (uint32_t dev = 0; dev < ring.num_devices; ++dev) {
                const uint32_t ring_id = ring_id_of(dev, ring.mesh_shape, ring.ring_axis);
                const auto work = get_ring_step_work(
                    ring_id, step, ring.ring_size, AttentionMaskType::Causal, direction, RingLoadBalancing::ZigZag);
                SCOPED_TRACE(fmt::format("device {} (ring id {}) chunk {}", dev, ring_id, work.chunk));
                if (work.chunk == 0U) {
                    EXPECT_LT(relative_l2(out_host[dev], d.fw_c0.output), kForwardRelTol);
                    EXPECT_TRUE(lse_close(lse_column(inter_host[dev]), d.fw_c0.lse));
                } else {
                    const xt::xarray<float> out_first =
                        xt::view(out_host[dev], xt::all(), xt::all(), xt::range(0, half), xt::all());
                    const xt::xarray<float> out_second =
                        xt::view(out_host[dev], xt::all(), xt::all(), xt::range(half, kC), xt::all());
                    const xt::xarray<float> inter_first =
                        xt::view(inter_host[dev], xt::all(), xt::all(), xt::range(0, half), xt::all());
                    const xt::xarray<float> lse_second =
                        xt::view(lse_column(inter_host[dev]), xt::all(), xt::all(), xt::range(half, kC));
                    EXPECT_TRUE(all_equal(out_first, kSentinel)) << "chunk 1 overwrote [0, half) output";
                    EXPECT_TRUE(all_equal(inter_first, kNegInf)) << "chunk 1 overwrote [0, half) intermediates";
                    EXPECT_LT(relative_l2(out_second, d.fw_c1.output), kForwardRelTol);
                    EXPECT_TRUE(lse_close(lse_second, d.fw_c1.lse));
                }
            }
        });
}

TEST_F(SystemMeshRingSDPAChunkTest, ZigZagBackwardWritesAssignedSubRangePerDevice) {
    const auto ring = ring_setup();
    constexpr size_t half = kC / 2;
    for_each_direction_step_and_pass(
        ring,
        [&](RingShiftDirection direction,
            uint32_t step,
            uint32_t seed,
            std::vector<ttnn::Tensor>& keep_alive,
            const CheckedLaunch& run_op) {
            const auto d = make_data(seed);
            const auto bw = upload_bw(d, d.fw_full.lse);
            keep(keep_alive, bw);
            run_op([&] {
                ttml::metal::ring_sdpa_bw(
                    bw,
                    ring.ring_size,
                    ring.ring_axis,
                    step,
                    AttentionMaskType::Causal,
                    direction,
                    RingLoadBalancing::ZigZag);
            });
            const auto dq_host = per_device(bw.grad_query);
            const auto dk_host = per_device(bw.grad_key);
            const auto dv_host = per_device(bw.grad_value);
            for (uint32_t dev = 0; dev < ring.num_devices; ++dev) {
                const uint32_t ring_id = ring_id_of(dev, ring.mesh_shape, ring.ring_axis);
                const auto work = get_ring_step_work(
                    ring_id, step, ring.ring_size, AttentionMaskType::Causal, direction, RingLoadBalancing::ZigZag);
                SCOPED_TRACE(fmt::format("device {} (ring id {}) chunk {}", dev, ring_id, work.chunk));
                if (work.chunk == 0U) {
                    const xt::xarray<float> dk_first =
                        xt::view(dk_host[dev], xt::all(), xt::all(), xt::range(0, half), xt::all());
                    const xt::xarray<float> dk_second =
                        xt::view(dk_host[dev], xt::all(), xt::all(), xt::range(half, kC), xt::all());
                    const xt::xarray<float> dv_first =
                        xt::view(dv_host[dev], xt::all(), xt::all(), xt::range(0, half), xt::all());
                    const xt::xarray<float> dv_second =
                        xt::view(dv_host[dev], xt::all(), xt::all(), xt::range(half, kC), xt::all());
                    EXPECT_LT(relative_l2(dq_host[dev], d.bw_c0.dq), kBackwardRelTol);
                    EXPECT_LT(relative_l2(dk_first, d.bw_c0.dk), kBackwardRelTol);
                    EXPECT_LT(relative_l2(dv_first, d.bw_c0.dv), kBackwardRelTol);
                    EXPECT_TRUE(all_equal(dk_second, kSentinel)) << "chunk 0 overwrote [half, S) dK";
                    EXPECT_TRUE(all_equal(dv_second, kSentinel)) << "chunk 0 overwrote [half, S) dV";
                } else {
                    const xt::xarray<float> dq_first =
                        xt::view(dq_host[dev], xt::all(), xt::all(), xt::range(0, half), xt::all());
                    const xt::xarray<float> dq_second =
                        xt::view(dq_host[dev], xt::all(), xt::all(), xt::range(half, kC), xt::all());
                    EXPECT_TRUE(all_equal(dq_first, kSentinel)) << "chunk 1 overwrote [0, half) dQ";
                    EXPECT_LT(relative_l2(dq_second, d.bw_c1.dq), kBackwardRelTol);
                    EXPECT_LT(relative_l2(dk_host[dev], d.bw_c1.dk), kBackwardRelTol);
                    EXPECT_LT(relative_l2(dv_host[dev], d.bw_c1.dv), kBackwardRelTol);
                }
            }
        });
}

TEST_F(SystemMeshRingSDPAChunkTest, ContiguousCausalSkippedDevicesKeepCallerOutputsAndGrads) {
    const auto ring = ring_setup();
    for_each_direction_step_and_pass(
        ring,
        [&](RingShiftDirection direction,
            uint32_t step,
            uint32_t seed,
            std::vector<ttnn::Tensor>& keep_alive,
            const CheckedLaunch& run_op) {
            const auto d = make_data(seed);
            const auto fw = upload_fw(d);
            const auto bw = upload_bw(d, d.fw_full.lse);
            keep(keep_alive, fw);
            keep(keep_alive, bw);

            run_op([&] {
                ttml::metal::ring_sdpa_fw(
                    fw, ring.ring_size, ring.ring_axis, step, AttentionMaskType::Causal, direction);
                ttml::metal::ring_sdpa_bw(
                    bw, ring.ring_size, ring.ring_axis, step, AttentionMaskType::Causal, direction);
            });

            const auto out_host = per_device(fw.output);
            const auto inter_host = per_device(fw.intermediates);
            const auto dq_host = per_device(bw.grad_query);
            const auto dk_host = per_device(bw.grad_key);
            const auto dv_host = per_device(bw.grad_value);
            for (uint32_t dev = 0; dev < ring.num_devices; ++dev) {
                const uint32_t ring_id = ring_id_of(dev, ring.mesh_shape, ring.ring_axis);
                const auto work = get_ring_step_work(
                    ring_id, step, ring.ring_size, AttentionMaskType::Causal, direction, RingLoadBalancing::None);
                if (work.execute) {
                    EXPECT_LT(relative_l2(out_host[dev], d.fw_full.output), kForwardRelTol);
                    EXPECT_TRUE(lse_close(lse_column(inter_host[dev]), d.fw_full.lse));
                    EXPECT_LT(relative_l2(dq_host[dev], d.bw_full.dq), kBackwardRelTol);
                    EXPECT_LT(relative_l2(dk_host[dev], d.bw_full.dk), kBackwardRelTol);
                    EXPECT_LT(relative_l2(dv_host[dev], d.bw_full.dv), kBackwardRelTol);
                } else {
                    EXPECT_TRUE(all_equal(out_host[dev], kSentinel));
                    EXPECT_TRUE(all_equal(inter_host[dev], kNegInf));
                    EXPECT_TRUE(all_equal(dq_host[dev], kSentinel));
                    EXPECT_TRUE(all_equal(dk_host[dev], kSentinel));
                    EXPECT_TRUE(all_equal(dv_host[dev], kSentinel));
                }
            }
        });
}

TEST_F(SystemMeshRingSDPAChunkTest, ValidationRejectsUnsupportedZigZagCalls) {
    const auto ring = ring_setup();
    const auto d = make_data(4242U);
    const auto fw = upload_fw(d);
    const auto bw = upload_bw(d, d.fw_full.lse);

    EXPECT_THAT(
        [&] {
            ttml::metal::ring_sdpa_fw(
                fw,
                ring.ring_size,
                ring.ring_axis,
                0U,
                AttentionMaskType::Causal,
                RingShiftDirection::Backward,
                RingLoadBalancing::ZigZag);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("not defined for step 0")));
    EXPECT_THAT(
        [&] {
            ttml::metal::ring_sdpa_bw(
                bw,
                ring.ring_size,
                ring.ring_axis,
                1U,
                AttentionMaskType::None,
                RingShiftDirection::Backward,
                RingLoadBalancing::ZigZag);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("requires a causal mask")));

    // Three tiles form a valid full sequence but cannot split into two tile-aligned halves.
    auto* device = &ttml::autograd::ctx().get_device();
    constexpr uint32_t rows = 96;
    const ttnn::Shape q_shape{kB, kH, rows, kD};
    const ttnn::Shape kv_shape{kB, kG, rows, kD};
    const ttml::metal::RingSDPAFwInputs odd_tiles{
        .query = ttml::core::zeros(q_shape, device),
        .key = ttml::core::zeros(kv_shape, device),
        .value = ttml::core::zeros(kv_shape, device),
        .output = ttml::core::zeros(q_shape, device),
        .intermediates = ttml::core::zeros(ttnn::Shape{kB, kH, rows, TILE_WIDTH}, device, ttnn::DataType::FLOAT32)};
    EXPECT_THAT(
        [&] {
            ttml::metal::ring_sdpa_fw(
                odd_tiles,
                ring.ring_size,
                ring.ring_axis,
                1U,
                AttentionMaskType::Causal,
                RingShiftDirection::Backward,
                RingLoadBalancing::ZigZag);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("two tile-aligned halves")));
}

TEST_F(SystemMeshRingSDPAChunkTest, RejectsUnequalLengthsAndShortScaler) {
    const auto ring = ring_setup();
    const auto data = make_data(4243U);
    auto fw = upload_fw(data);
    auto bw = upload_bw(data, data.fw_full.lse);
    auto* device = &ttml::autograd::ctx().get_device();
    const auto scaler = [&](uint32_t rows) {
        constexpr uint32_t heads = kB * kH;
        return ttml::core::zeros(ttnn::Shape{1, 1, heads * rows, TILE_WIDTH}, device, ttnn::DataType::FLOAT32);
    };
    const auto short_scaler = scaler(kC / 2);
    constexpr auto causal = AttentionMaskType::Causal;
    EXPECT_THAT(
        [&] {
            ttnn::prim::ttml_ring_sdpa_bw_kv(
                kv_inputs(bw, short_scaler),
                ring.ring_size,
                ring.ring_axis,
                1U,
                causal,
                RingShiftDirection::Backward,
                RingLoadBalancing::ZigZag);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("U scaler shape")));

    const auto full_scaler = scaler(kC);
    const auto mismatch = ThrowsMessage<std::runtime_error>(HasSubstr("must agree on batch, sequence length"));
    constexpr auto direction = RingShiftDirection::Backward;
    const auto expect_mismatch = [&](uint32_t step, AttentionMaskType mask, RingLoadBalancing mode) {
        SCOPED_TRACE(step);
        EXPECT_THAT(
            [&] { ttml::metal::ring_sdpa_fw(fw, ring.ring_size, ring.ring_axis, step, mask, direction, mode); },
            mismatch);
        EXPECT_THAT(
            [&] {
                ttnn::prim::ttml_ring_sdpa_bw_q(
                    query_inputs(bw), ring.ring_size, ring.ring_axis, step, mask, direction, mode);
            },
            mismatch);
        EXPECT_THAT(
            [&] {
                ttnn::prim::ttml_ring_sdpa_bw_kv(
                    kv_inputs(bw, full_scaler), ring.ring_size, ring.ring_axis, step, mask, direction, mode);
            },
            mismatch);
    };
    // kC - 1 pads to the same number of tiles as Q. An unmasked softmax would count the extra key.
    for (const auto rows : {kC / 2, kC - 1}) {
        SCOPED_TRACE(rows);
        const ttnn::Shape short_shape{kB, kG, static_cast<uint32_t>(rows), kD};
        fw.key = ttml::core::zeros(short_shape, device);
        fw.value = ttml::core::zeros(short_shape, device);
        bw.key = fw.key;
        bw.value = fw.value;
        bw.grad_key = ttml::core::zeros(short_shape, device);
        bw.grad_value = ttml::core::zeros(short_shape, device);
        expect_mismatch(0U, AttentionMaskType::None, RingLoadBalancing::None);
        expect_mismatch(0U, causal, RingLoadBalancing::None);
        expect_mismatch(1U, causal, RingLoadBalancing::None);
        expect_mismatch(1U, causal, RingLoadBalancing::ZigZag);
    }
}

TEST_F(SystemMeshRingSDPAChunkTest, CallerBuffersKeepTheirTopologyOnCacheMissAndHit) {
    using tt::tt_metal::distributed::MeshMapperConfig;
    const auto ring = ring_setup();
    ttsl::SmallVector<MeshMapperConfig::Placement> placements(ring.mesh_shape.dims(), MeshMapperConfig::Replicate{});
    placements[ring.ring_axis] = MeshMapperConfig::Shard{2};
    ttml::autograd::ctx().get_device().clear_program_cache();
    std::vector<ttnn::Tensor> keep_alive;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        SCOPED_TRACE(pass);
        const CheckedLaunch run_op{pass == 0 ? CacheExpectation::Miss : CacheExpectation::Hit};
        const auto data = make_data(500U + pass);
        auto fw = upload_fw(data);
        auto bw = upload_bw(data, data.fw_full.lse);
        keep(keep_alive, fw);
        keep(keep_alive, bw);

        // Inputs are sequence-sharded, but the caller's preallocated outputs are replicated.
        const auto sharded =
            tt::tt_metal::TensorTopology(ring.mesh_shape, placements, fw.query.tensor_topology().mesh_coords());
        for (auto* input :
             {&fw.query,
              &fw.key,
              &fw.value,
              &bw.grad_output,
              &bw.attn_output,
              &bw.query,
              &bw.key,
              &bw.value,
              &bw.intermediates}) {
            input->update_tensor_topology(sharded);
        }
        const auto replicated = fw.output.tensor_topology();
        ASSERT_NE(replicated, sharded);
        constexpr auto mask = AttentionMaskType::Causal;
        constexpr auto direction = RingShiftDirection::Backward;
        constexpr auto mode = RingLoadBalancing::ZigZag;
        run_op([&] { ttml::metal::ring_sdpa_fw(fw, ring.ring_size, ring.ring_axis, 1U, mask, direction, mode); });
        ttnn::Tensor scaler;
        run_op([&] {
            scaler = ttnn::prim::ttml_ring_sdpa_bw_q(
                         query_inputs(bw), ring.ring_size, ring.ring_axis, 1U, mask, direction, mode)
                         .u_scaler;
        });
        keep_alive.push_back(scaler);
        run_op([&] {
            ttnn::prim::ttml_ring_sdpa_bw_kv(
                kv_inputs(bw, scaler), ring.ring_size, ring.ring_axis, 1U, mask, direction, mode);
        });
        EXPECT_EQ(scaler.tensor_topology(), sharded);
        EXPECT_EQ(fw.output.tensor_topology(), replicated);
        EXPECT_EQ(fw.intermediates.tensor_topology(), replicated);
        EXPECT_EQ(bw.grad_query.tensor_topology(), replicated);
        EXPECT_EQ(bw.grad_key.tensor_topology(), replicated);
        EXPECT_EQ(bw.grad_value.tensor_topology(), replicated);
    }
}
