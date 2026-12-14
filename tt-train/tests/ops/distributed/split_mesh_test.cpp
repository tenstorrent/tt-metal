// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Verifies per-shard split forward and backward behavior on a 1x2 device mesh, including both full-chunk
// concatenation and partial-chunk zero-fill (preserving the upstream gradient's tensor topology).

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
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

class Mesh1x2SplitTest : public ttml::test_utils::Mesh1x2SuiteFixture {
protected:
    void TearDown() override {
        if (ttml::test_utils::system_supports_mesh(mesh_shape())) {
            autograd::ctx().reset_graph();
        }
    }
};

}  // namespace

TEST_F(Mesh1x2SplitTest, FullAndPartialSplitPerShardMatchSingleDeviceAndKeepTopology) {
    auto& device = autograd::ctx().get_device();
    ASSERT_EQ(device.num_devices(), kNumDevices);

    using Shape4 = std::array<std::size_t, 4>;
    const auto shard_dim0 = ttnn::distributed::shard_tensor_to_mesh_mapper(device, /*dim=*/0);
    const auto x_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 64U}, -1.0F, 1.0F, 11U);

    // Full-chunk backward (both chunks active, unaligned widths {16, 48}).
    {
        auto x =
            autograd::create_tensor(core::from_xtensor(x_host, &device, ttnn::Layout::TILE, shard_dim0.get()), true);
        const auto ref_x = core::to_xtensor(x->get_value(), core::IdentityComposer{});
        ASSERT_EQ(ref_x.size(), kNumDevices);

        auto outs = split(x, {16, 48}, /*dim=*/3);
        ASSERT_EQ(outs.size(), 2U);
        const auto out0 = core::to_xtensor(outs[0]->get_value(), core::IdentityComposer{});
        const auto out1 = core::to_xtensor(outs[1]->get_value(), core::IdentityComposer{});
        for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
            expect_equal(out0[dev], slice_ref(ref_x[dev], 3U, 0U, 16U), "split fwd chunk 0 dev " + std::to_string(dev));
            expect_equal(
                out1[dev], slice_ref(ref_x[dev], 3U, 16U, 64U), "split fwd chunk 1 dev " + std::to_string(dev));
        }

        const auto up0_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 16U}, -1.0F, 1.0F, 21U);
        const auto up1_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 48U}, -1.0F, 1.0F, 22U);
        const auto up0 = core::from_xtensor(up0_host, &device, ttnn::Layout::TILE, shard_dim0.get());
        const auto up1 = core::from_xtensor(up1_host, &device, ttnn::Layout::TILE, shard_dim0.get());
        const auto ref_up0 = core::to_xtensor(up0, core::IdentityComposer{});
        const auto ref_up1 = core::to_xtensor(up1, core::IdentityComposer{});

        outs[0]->set_grad(up0);
        outs[1]->set_grad(up1);
        outs[1]->backward();

        ASSERT_TRUE(x->is_grad_initialized());
        EXPECT_EQ(x->get_grad().tensor_topology(), up0.tensor_topology());
        const auto grad_shards = core::to_xtensor(x->get_grad(), core::IdentityComposer{});
        for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
            const xt::xarray<float> want = xt::concatenate(xt::xtuple(ref_up0[dev], ref_up1[dev]), 3U);
            expect_equal(grad_shards[dev], want, "split bwd full dev " + std::to_string(dev));
        }
        autograd::ctx().reset_graph();
    }

    // Partial-chunk backward (only chunk 1 active -> exercises zeros_like_layout + update_tensor_topology).
    {
        auto x =
            autograd::create_tensor(core::from_xtensor(x_host, &device, ttnn::Layout::TILE, shard_dim0.get()), true);
        auto outs = split(x, {16, 48}, /*dim=*/3);

        const auto up1_host = test_utils::make_uniform_xarray<float>(Shape4{2U, 1U, 32U, 48U}, -1.0F, 1.0F, 33U);
        const auto up1 = core::from_xtensor(up1_host, &device, ttnn::Layout::TILE, shard_dim0.get());
        const auto ref_up1 = core::to_xtensor(up1, core::IdentityComposer{});

        outs[1]->set_grad(up1);
        outs[1]->backward();

        ASSERT_TRUE(x->is_grad_initialized());
        EXPECT_EQ(x->get_grad().tensor_topology(), up1.tensor_topology());
        const auto grad_shards = core::to_xtensor(x->get_grad(), core::IdentityComposer{});
        for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
            xt::xarray<float> want = xt::zeros<float>({1U, 1U, 32U, 64U});
            xt::view(want, xt::all(), xt::all(), xt::all(), xt::range(16, 64)) = ref_up1[dev];
            expect_equal(grad_shards[dev], want, "split bwd partial dev " + std::to_string(dev));
        }
        autograd::ctx().reset_graph();
    }
}

}  // namespace ttml::ops::tests
