// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Verifies per-shard concat and slice forward/backward behavior on a 1x2 device mesh, against xtensor references built
// from each device's own shard: slice backward preserves the upstream gradient's tensor topology on both the ttnn::pad
// (start == 0) and zeros_like_layout + concat (start > 0, TILE) paths, and a concat along the sharded dim keeps its
// Shard(d) label while its gathered result is the per-shard interleaving. Split keeps the input's topology on every
// chunk, and its backward keeps the upstream gradient's topology, also when it fills a chunk without a gradient with
// zeros.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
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

class Mesh1x2ConcatSliceTest : public ttml::test_utils::Mesh1x2SuiteFixture {
protected:
    void TearDown() override {
        if (ttml::test_utils::system_supports_mesh(mesh_shape())) {
            autograd::ctx().reset_graph();
        }
    }
};

}  // namespace

TEST_F(Mesh1x2ConcatSliceTest, ConcatMatchesPerShardReferenceAndKeepsTopology) {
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

TEST_F(Mesh1x2ConcatSliceTest, SliceMatchesPerShardReferenceAndKeepsTopology) {
    auto& device = autograd::ctx().get_device();
    ASSERT_EQ(device.num_devices(), kNumDevices);

    // Slice along dim 3: [0, 17) exercises ttnn::pad; [5, 37) exercises zeros_like_layout + ttnn::concat. With a dim-0
    // sharded upstream ttnn takes the concat's topology from the sharded pieces alone, so only the replicated upstream
    // catches a dropped update_tensor_topology on the zeros.
    const auto shard_dim0 = ttnn::distributed::shard_tensor_to_mesh_mapper(device, /*dim=*/0);
    const auto replicate = ttnn::distributed::replicate_tensor_to_mesh_mapper(device);

    struct Case {
        int32_t start;
        int32_t end;
        bool replicated;
    };
    using Shape4 = std::array<std::size_t, 4>;
    for (const auto& [start, end, replicated] : std::vector<Case>{{0, 17, false}, {5, 37, false}, {5, 37, true}}) {
        const auto* mapper = replicated ? replicate.get() : shard_dim0.get();
        const std::size_t batch = replicated ? 1U : 2U;  // global dim 0; one row per device either way
        const auto x_host = test_utils::make_uniform_xarray<float>(Shape4{batch, 1U, 32U, 64U}, -1.0F, 1.0F, 21U);
        auto x = autograd::create_tensor(core::from_xtensor(x_host, &device, ttnn::Layout::TILE, mapper), true);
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
        const auto upstream_host =
            test_utils::make_uniform_xarray<float>(Shape4{batch, 1U, 32U, width}, -1.0F, 1.0F, 33U);
        const auto upstream = core::from_xtensor(upstream_host, &device, ttnn::Layout::TILE, mapper);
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
            expect_equal(
                grad_shards[dev],
                want_grad,
                std::string(replicated ? "replicated" : "sharded") + " slice grad dev " + std::to_string(dev));
        }
        autograd::ctx().reset_graph();
    }
}

// A concat along the sharded dim runs per shard: the result keeps its Shard(d) label, but gathered it is the per-shard
// interleaving [a_0 | b_0 | a_1 | b_1], not the global concat [a | b].
TEST_F(Mesh1x2ConcatSliceTest, ConcatAlongShardedDimIsPerShardInterleaving) {
    auto& device = autograd::ctx().get_device();
    ASSERT_EQ(device.num_devices(), kNumDevices);

    using Shape4 = std::array<std::size_t, 4>;
    for (const std::size_t d : {0U, 3U}) {
        const auto shard = ttnn::distributed::shard_tensor_to_mesh_mapper(device, static_cast<int>(d));
        // Global extents along d: a has 2 rows/tiles per device, b has 1; dim 3 widths stay tile multiples per shard.
        const std::size_t unit = d == 0U ? 1U : 32U;
        Shape4 a_shape{2U, 1U, 32U, 64U};
        Shape4 b_shape{2U, 1U, 32U, 64U};
        a_shape[d] = 2U * kNumDevices * unit;
        b_shape[d] = kNumDevices * unit;
        const auto a_host = test_utils::make_uniform_xarray<float>(a_shape, -1.0F, 1.0F, 41U);
        const auto b_host = test_utils::make_uniform_xarray<float>(b_shape, -1.0F, 1.0F, 42U);
        auto a = autograd::create_tensor(core::from_xtensor(a_host, &device, ttnn::Layout::TILE, shard.get()), true);
        auto b = autograd::create_tensor(core::from_xtensor(b_host, &device, ttnn::Layout::TILE, shard.get()), true);
        const auto a_shards = core::to_xtensor(a->get_value(), core::IdentityComposer{});
        const auto b_shards = core::to_xtensor(b->get_value(), core::IdentityComposer{});

        auto out = concat({a, b}, static_cast<int32_t>(d));
        const std::string what = "concat along sharded dim " + std::to_string(d);
        EXPECT_EQ(out->get_value().tensor_topology(), a->get_value().tensor_topology()) << what;

        // Gathered along d: each device's [a_i | b_i] in device order, built from the bf16 shards the devices hold.
        const auto out_shards = core::to_xtensor(out->get_value(), core::IdentityComposer{});
        ASSERT_EQ(out_shards.size(), kNumDevices);
        ASSERT_EQ(a_shards[0].shape()[d], 2U * unit) << what;
        ASSERT_EQ(b_shards[0].shape()[d], unit) << what;
        xt::xarray<float> gathered = xt::concatenate(xt::xtuple(out_shards[0], out_shards[1]), d);
        xt::xarray<float> want = xt::concatenate(xt::xtuple(a_shards[0], b_shards[0], a_shards[1], b_shards[1]), d);
        expect_equal(gathered, want, what + " (gathered)");

        // Backward hands each device's input its own piece of that device's upstream shard, keeping the label.
        Shape4 g_shape = a_shape;
        g_shape[d] = a_shape[d] + b_shape[d];
        const auto upstream_host = test_utils::make_uniform_xarray<float>(g_shape, -1.0F, 1.0F, 43U);
        const auto upstream = core::from_xtensor(upstream_host, &device, ttnn::Layout::TILE, shard.get());
        const auto ref_upstream = core::to_xtensor(upstream, core::IdentityComposer{});
        out->set_grad(upstream);
        out->backward();

        ASSERT_TRUE(a->is_grad_initialized());
        ASSERT_TRUE(b->is_grad_initialized());
        EXPECT_EQ(a->get_grad().tensor_topology(), upstream.tensor_topology()) << what;
        EXPECT_EQ(b->get_grad().tensor_topology(), upstream.tensor_topology()) << what;
        const auto grad_a = core::to_xtensor(a->get_grad(), core::IdentityComposer{});
        const auto grad_b = core::to_xtensor(b->get_grad(), core::IdentityComposer{});
        for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
            const auto a_len = a_shards[dev].shape()[d];
            const auto b_len = b_shards[dev].shape()[d];
            expect_equal(
                grad_a[dev], slice_ref(ref_upstream[dev], d, 0U, a_len), what + " grad a dev " + std::to_string(dev));
            expect_equal(
                grad_b[dev],
                slice_ref(ref_upstream[dev], d, a_len, a_len + b_len),
                what + " grad b dev " + std::to_string(dev));
        }
        autograd::ctx().reset_graph();
    }
}

// Split runs per shard and keeps the input's topology on every chunk; backward concatenates each device's chunk
// gradients (zeros for a chunk without one) and keeps the upstream gradient's topology. Covers a dim-0 sharded input, a
// replicated input and a split along the sharded dim. With a sharded upstream ttnn takes the concat's topology from the
// sharded pieces alone, so only the replicated partial case catches zeros built with the wrong topology.
TEST_F(Mesh1x2ConcatSliceTest, SplitMatchesPerShardReferenceAndKeepsTopology) {
    auto& device = autograd::ctx().get_device();
    ASSERT_EQ(device.num_devices(), kNumDevices);

    const auto replicate = ttnn::distributed::replicate_tensor_to_mesh_mapper(device);
    const auto shard_dim0 = ttnn::distributed::shard_tensor_to_mesh_mapper(device, /*dim=*/0);
    const auto shard_dim3 = ttnn::distributed::shard_tensor_to_mesh_mapper(device, /*dim=*/3);
    struct Placement {
        std::string name;
        decltype(replicate.get()) mapper;
        std::optional<std::size_t> shard_dim;
    };
    const std::vector<Placement> placements = {
        {"shard dim 0", shard_dim0.get(), 0U},
        {"replicate", replicate.get(), std::nullopt},
        {"shard dim 3 (split dim)", shard_dim3.get(), 3U},
    };

    // Each device holds [1, 1, 32, 64] and splits it along dim 3 into unaligned widths {16, 48}.
    using Shape4 = std::array<std::size_t, 4>;
    const std::vector<int32_t> sizes = {16, 48};
    auto global_shape = [](const Placement& p, std::size_t width) {
        Shape4 shape{1U, 1U, 32U, width};
        if (p.shard_dim.has_value()) {
            shape[*p.shard_dim] *= kNumDevices;
        }
        return shape;
    };

    for (const auto& p : placements) {
        for (const bool partial : {false, true}) {
            const std::string what = p.name + (partial ? ", chunk 1 only" : ", both chunks");
            const auto x_host = test_utils::make_uniform_xarray<float>(global_shape(p, 64U), -1.0F, 1.0F, 11U);
            auto x = autograd::create_tensor(core::from_xtensor(x_host, &device, ttnn::Layout::TILE, p.mapper), true);
            const auto ref_x = core::to_xtensor(x->get_value(), core::IdentityComposer{});
            ASSERT_EQ(ref_x.size(), kNumDevices) << what;

            auto outs = split(x, sizes, /*dim=*/3);
            ASSERT_EQ(outs.size(), sizes.size()) << what;
            std::size_t offset = 0U;
            for (std::size_t i = 0; i < outs.size(); ++i) {
                EXPECT_EQ(outs[i]->get_value().tensor_topology(), x->get_value().tensor_topology())
                    << what << " chunk " << i;
                const auto len = static_cast<std::size_t>(sizes[i]);
                const auto out_shards = core::to_xtensor(outs[i]->get_value(), core::IdentityComposer{});
                for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
                    expect_equal(
                        out_shards[dev],
                        slice_ref(ref_x[dev], 3U, offset, offset + len),
                        what + " forward chunk " + std::to_string(i) + " dev " + std::to_string(dev));
                }
                offset += len;
            }

            std::vector<ttnn::Tensor> ups;
            std::vector<std::vector<xt::xarray<float>>> ref_ups;
            for (std::size_t i = partial ? 1U : 0U; i < outs.size(); ++i) {
                const auto len = static_cast<std::size_t>(sizes[i]);
                const auto up_host = test_utils::make_uniform_xarray<float>(
                    global_shape(p, len), -1.0F, 1.0F, static_cast<uint32_t>(21U + i));
                ups.push_back(core::from_xtensor(up_host, &device, ttnn::Layout::TILE, p.mapper));
                ref_ups.push_back(core::to_xtensor(ups.back(), core::IdentityComposer{}));
                outs[i]->set_grad(ups.back());
            }
            outs[1]->backward();

            ASSERT_TRUE(x->is_grad_initialized()) << what;
            EXPECT_EQ(x->get_grad().tensor_topology(), ups.front().tensor_topology()) << what;
            const auto grad_shards = core::to_xtensor(x->get_grad(), core::IdentityComposer{});
            for (uint32_t dev = 0; dev < kNumDevices; ++dev) {
                const xt::xarray<float> chunk0 =
                    partial ? xt::xarray<float>(xt::zeros<float>({1U, 1U, 32U, 16U})) : ref_ups.front()[dev];
                const xt::xarray<float> want = xt::concatenate(xt::xtuple(chunk0, ref_ups.back()[dev]), 3U);
                expect_equal(grad_shards[dev], want, what + " grad dev " + std::to_string(dev));
            }
            autograd::ctx().reset_graph();
        }
    }
}

}  // namespace ttml::ops::tests
