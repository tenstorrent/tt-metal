// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Verifies per-shard concat and slice forward/backward behavior on a 1x2 device mesh, including that
// slice backward preserves the upstream gradient's tensor topology on both the ttnn::pad (start == 0)
// and zeros_like_layout + concat (start > 0, TILE) paths.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/views/xstrided_view.hpp>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ops/concat_slice_op.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"

namespace ttml::ops::tests {

namespace {

constexpr uint32_t kNumDevices = 2U;

void expect_equal(const xt::xarray<float>& got, const xt::xarray<float>& want, const std::string& what) {
    ASSERT_EQ(got.shape(), want.shape()) << what;
    EXPECT_TRUE(xt::all(xt::equal(got, want))) << what << ": max |diff| " << xt::amax(xt::abs(got - want))();
}

xt::xarray<float> slice_ref(const xt::xarray<float>& x, std::size_t dim, std::size_t start, std::size_t end) {
    xt::xstrided_slice_vector sv(x.dimension(), xt::all());
    sv[dim] = xt::range(start, end);
    return xt::strided_view(x, sv);
}

class ConcatSliceMeshTest : public ttml::test_utils::Mesh1x2SuiteFixture {
protected:
    void TearDown() override {
        if (ttml::test_utils::system_supports_mesh(mesh_shape())) {
            autograd::ctx().reset_graph();
        }
    }
};

}  // namespace

TEST_F(ConcatSliceMeshTest, ConcatPerShardMatchesSingleDeviceAndKeepsTopology) {
    auto& device = autograd::ctx().get_device();
    ASSERT_EQ(device.num_devices(), kNumDevices);

    // Shard along dim 0 across the 1x2 mesh, and concat along dim 3 (unaligned widths {16, 48}).
    const auto shard_dim0 = ttnn::distributed::shard_tensor_to_mesh_mapper(device, /*dim=*/0);
    using Shape4 = std::array<std::size_t, 4>;
    const auto x0_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 16U}, -1.0F, 1.0F, 11U);
    const auto x1_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 48U}, -1.0F, 1.0F, 12U);

    auto a = autograd::create_tensor(core::from_xtensor(x0_host, &device, ttnn::Layout::TILE, shard_dim0.get()), true);
    auto b = autograd::create_tensor(core::from_xtensor(x1_host, &device, ttnn::Layout::TILE, shard_dim0.get()), true);
    const auto ref_a = core::to_xtensor(a->get_value(), core::IdentityComposer{});
    const auto ref_b = core::to_xtensor(b->get_value(), core::IdentityComposer{});
    ASSERT_EQ(ref_a.size(), kNumDevices);
    ASSERT_EQ(ref_b.size(), kNumDevices);

    auto out = concat({a, b}, /*dim=*/3);
    const auto out_shards = core::to_xtensor(out->get_value(), core::IdentityComposer{});
    ASSERT_EQ(out_shards.size(), kNumDevices);
    for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
        const xt::xarray<float> want = xt::concatenate(xt::xtuple(ref_a[dev], ref_b[dev]), 3U);
        expect_equal(out_shards[dev], want, "concat forward dev " + std::to_string(dev));
    }

    const auto upstream_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 64U}, -1.0F, 1.0F, 97U);
    const auto upstream = core::from_xtensor(upstream_host, &device, ttnn::Layout::TILE, shard_dim0.get());
    const auto ref_upstream = core::to_xtensor(upstream, core::IdentityComposer{});
    out->set_grad(upstream);
    out->backward();

    ASSERT_TRUE(a->is_grad_initialized());
    ASSERT_TRUE(b->is_grad_initialized());
    EXPECT_EQ(a->get_grad().tensor_topology(), upstream.tensor_topology());
    EXPECT_EQ(b->get_grad().tensor_topology(), upstream.tensor_topology());

    const auto grad_a = core::to_xtensor(a->get_grad(), core::IdentityComposer{});
    const auto grad_b = core::to_xtensor(b->get_grad(), core::IdentityComposer{});
    for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
        expect_equal(grad_a[dev], slice_ref(ref_upstream[dev], 3U, 0U, 16U), "grad a dev " + std::to_string(dev));
        expect_equal(grad_b[dev], slice_ref(ref_upstream[dev], 3U, 16U, 64U), "grad b dev " + std::to_string(dev));
    }
}

TEST_F(ConcatSliceMeshTest, SlicePerShardMatchesSingleDeviceAndKeepsTopology) {
    auto& device = autograd::ctx().get_device();
    ASSERT_EQ(device.num_devices(), kNumDevices);

    // Shard along dim 0 across the 1x2 mesh, and slice along dim 3:
    //   [0, 17) exercises ttnn::pad; [5, 37) exercises zeros_like_layout + ttnn::concat (including
    //   update_tensor_topology).
    const auto shard_dim0 = ttnn::distributed::shard_tensor_to_mesh_mapper(device, /*dim=*/0);

    using Shape4 = std::array<std::size_t, 4>;
    for (const auto& [start, end] : std::vector<std::pair<int32_t, int32_t>>{{0, 17}, {5, 37}}) {
        const auto x_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 64U}, -1.0F, 1.0F, 21U);
        auto x =
            autograd::create_tensor(core::from_xtensor(x_host, &device, ttnn::Layout::TILE, shard_dim0.get()), true);
        const auto ref_x = core::to_xtensor(x->get_value(), core::IdentityComposer{});
        ASSERT_EQ(ref_x.size(), kNumDevices);

        auto out = slice(x, /*dim=*/3, start, end);
        const auto out_shards = core::to_xtensor(out->get_value(), core::IdentityComposer{});
        ASSERT_EQ(out_shards.size(), kNumDevices);
        for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
            expect_equal(
                out_shards[dev],
                slice_ref(ref_x[dev], 3U, static_cast<std::size_t>(start), static_cast<std::size_t>(end)),
                "slice forward dev " + std::to_string(dev));
        }

        const auto width = static_cast<std::size_t>(end - start);
        const auto upstream_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, width}, -1.0F, 1.0F, 33U);
        const auto upstream = core::from_xtensor(upstream_host, &device, ttnn::Layout::TILE, shard_dim0.get());
        const auto ref_upstream = core::to_xtensor(upstream, core::IdentityComposer{});
        out->set_grad(upstream);
        out->backward();

        ASSERT_TRUE(x->is_grad_initialized());
        EXPECT_EQ(x->get_grad().tensor_topology(), upstream.tensor_topology());
        const auto grad_shards = core::to_xtensor(x->get_grad(), core::IdentityComposer{});
        ASSERT_EQ(grad_shards.size(), kNumDevices);
        for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
            xt::xarray<float> want_grad = xt::zeros<float>({1U, 1U, 32U, 64U});
            xt::xstrided_slice_vector sv(4, xt::all());
            sv[3] = xt::range(static_cast<std::size_t>(start), static_cast<std::size_t>(end));
            xt::strided_view(want_grad, sv) = ref_upstream[dev];
            expect_equal(grad_shards[dev], want_grad, "slice grad dev " + std::to_string(dev));
        }
        autograd::ctx().reset_graph();
    }
}

}  // namespace ttml::ops::tests
