// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ops/linear_op.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"

namespace {

constexpr uint32_t kClusterAxis = 0;
constexpr uint32_t kRingSize = 4;
constexpr int kWeightRank = 4;
constexpr int kWeightRowsDim = 2;
constexpr int kWeightColumnsDim = 3;

class Mesh4x1ShardedWeightLinearTest : public ttml::test_utils::Mesh4x1RingFixture {};

struct Layer {
    uint32_t rows;
    uint32_t in_features;
    uint32_t out_features;
    bool has_bias;
};

struct Tensors {
    ttml::autograd::TensorPtr x;
    ttml::autograd::TensorPtr weight;
    ttml::autograd::TensorPtr bias;
};

// A tensor that holds other numbers on every device of the axis: the devices of an FSDP axis see different batches.
ttnn::Tensor per_device_tensor(const uint32_t rows, const uint32_t features, const uint32_t seed) {
    auto* device = &ttml::autograd::ctx().get_device();
    const auto data = ttml::test_utils::make_uniform_vector<float>(
        static_cast<size_t>(kRingSize) * rows * features, -1.0F, 1.0F, seed);
    const auto per_device = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, /* dim */ 0, kClusterAxis);
    return ttml::core::from_vector(
        data, ttnn::Shape({kRingSize, 1, rows, features}), device, ttnn::Layout::TILE, per_device.get());
}

// The same numbers for both layers: the weight is whole on every device, or one stripe of it along `shard_dim` per
// device. The activation differs from device to device.
Tensors make_tensors(const Layer& layer, std::optional<int> shard_dim, const uint32_t seed = 42) {
    auto* device = &ttml::autograd::ctx().get_device();
    const auto w = ttml::test_utils::make_uniform_vector<float>(
        static_cast<size_t>(layer.out_features) * layer.in_features, -1.0F, 1.0F, seed + 1U);
    const auto b = ttml::test_utils::make_uniform_vector<float>(layer.out_features, -1.0F, 1.0F, seed + 2U);

    Tensors t;
    t.x =
        ttml::autograd::create_tensor(per_device_tensor(layer.rows, layer.in_features, seed), /* requires_grad */ true);
    const ttnn::Shape w_shape({1, 1, layer.out_features, layer.in_features});
    if (shard_dim.has_value()) {
        const auto shard = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, shard_dim.value(), kClusterAxis);
        t.weight = ttml::autograd::create_tensor(
            ttml::core::from_vector(w, w_shape, device, ttnn::Layout::TILE, shard.get()), /* requires_grad */ true);
    } else {
        t.weight = ttml::autograd::create_tensor(ttml::core::from_vector(w, w_shape, device), /* requires_grad */ true);
    }
    if (layer.has_bias) {
        t.bias = ttml::autograd::create_tensor(
            ttml::core::from_vector(b, ttnn::Shape({1, 1, 1, layer.out_features}), device), /* requires_grad */ true);
    }
    return t;
}

void expect_close_on_every_device(const ttnn::Tensor& out, const ttnn::Tensor& ref) {
    const auto outs = ttnn::distributed::get_device_tensors(out);
    const auto refs = ttnn::distributed::get_device_tensors(ref);
    ASSERT_EQ(outs.size(), refs.size());
    for (size_t d = 0; d < outs.size(); ++d) {
        SCOPED_TRACE(testing::Message() << "device " << d);
        const xt::xarray<float> o = ttml::core::to_xtensor(outs[d]);
        const xt::xarray<float> r = ttml::core::to_xtensor(refs[d]);
        ASSERT_EQ(o.shape(), r.shape());
        EXPECT_LT(ttml::test_utils::relative_l2(o, r), 1e-2);
    }
}

// Every device of `out` holds the mean over the devices of `ref`.
void expect_mean_of_the_devices_on_every_device(const ttnn::Tensor& out, const ttnn::Tensor& ref) {
    const auto refs = ttnn::distributed::get_device_tensors(ref);
    xt::xarray<float> mean = ttml::core::to_xtensor(refs.front());
    for (size_t d = 1; d < refs.size(); ++d) {
        const xt::xarray<float> r = ttml::core::to_xtensor(refs[d]);
        // The devices must differ, or a backward without the reduction would pass as well.
        EXPECT_GT(ttml::test_utils::relative_l2(r, ttml::core::to_xtensor(refs.front())), 0.1);
        mean += r;
    }
    mean /= static_cast<float>(refs.size());
    const auto outs = ttnn::distributed::get_device_tensors(out);
    ASSERT_EQ(outs.size(), refs.size());
    for (size_t d = 0; d < outs.size(); ++d) {
        SCOPED_TRACE(testing::Message() << "device " << d);
        const xt::xarray<float> o = ttml::core::to_xtensor(outs[d]);
        ASSERT_EQ(o.shape(), mean.shape());
        EXPECT_LT(ttml::test_utils::relative_l2(o, mean), 1e-2);
    }
}

void run_layer(const Layer& layer, int shard_dim = kWeightRowsDim, uint32_t seed = 42) {
    SCOPED_TRACE(
        testing::Message() << "rows=" << layer.rows << " in=" << layer.in_features << " out=" << layer.out_features
                           << " bias=" << layer.has_bias << " shard_dim=" << shard_dim << " seed=" << seed);
    const uint32_t scattered = shard_dim == kWeightRowsDim ? layer.out_features : layer.in_features;
    const uint32_t other = shard_dim == kWeightRowsDim ? layer.in_features : layer.out_features;
    ASSERT_TRUE(ttml::ttnn_fixed::distributed::supports_matmul_reduce_scatter(scattered, other, kClusterAxis));

    const Tensors ref = make_tensors(layer, /* shard_dim */ std::nullopt, seed);
    const auto y_ref = ttml::ops::linear_op(ref.x, ref.weight, ref.bias);
    y_ref->set_grad(per_device_tensor(layer.rows, layer.out_features, seed + 3U));
    y_ref->backward();

    const Tensors t = make_tensors(layer, shard_dim, seed);
    const auto y = ttml::ops::sharded_weight_linear_op(t.x, t.weight, t.bias, kClusterAxis, shard_dim - kWeightRank);
    ASSERT_EQ(y->get_value().logical_shape(), y_ref->get_value().logical_shape());
    expect_close_on_every_device(y->get_value(), y_ref->get_value());

    // The backward runs on the stripes too. Every device has another activation and output grad, so the stripes of
    // the weight grad have to be those of the mean of the devices' whole weight grads.
    y->set_grad(per_device_tensor(layer.rows, layer.out_features, seed + 3U));
    y->backward();

    expect_close_on_every_device(t.x->get_grad(), ref.x->get_grad());
    ASSERT_EQ(t.weight->get_grad().logical_shape(), t.weight->get_value().logical_shape());
    expect_mean_of_the_devices_on_every_device(
        ttml::ttnn_fixed::distributed::all_gather(t.weight->get_grad(), shard_dim, kClusterAxis),
        ref.weight->get_grad());
    if (layer.has_bias) {
        expect_close_on_every_device(t.bias->get_grad(), ref.bias->get_grad());
    }
    ttml::autograd::ctx().reset_graph();
}

TEST_F(Mesh4x1ShardedWeightLinearTest, MatchesLinearOnTheWholeWeight) {
    for (const Layer& layer :
         {Layer{64, 128, 256, true},
          Layer{256, 512, 1024, false},
          Layer{128, 1024, 256, true},
          Layer{48, 1280, 1280, true}}) {
        run_layer(layer);
    }
}

TEST_F(Mesh4x1ShardedWeightLinearTest, MatchesLinearOnTheWholeWeightShardedAlongItsInputFeatures) {
    for (const Layer& layer :
         {Layer{64, 128, 256, true},
          Layer{256, 512, 1024, false},
          Layer{128, 1024, 256, true},
          Layer{48, 1280, 1280, true}}) {
        run_layer(layer, kWeightColumnsDim);
    }
}

TEST_F(Mesh4x1ShardedWeightLinearTest, BackToBackCallsOfOneShape) {
    const Layer layer{128, 256, 512, false};
    for (const int shard_dim : {kWeightRowsDim, kWeightColumnsDim}) {
        std::vector<Tensors> kept_refs;
        std::vector<Tensors> kept_shards;
        for (uint32_t call = 0; call < 4; ++call) {
            const uint32_t seed = 200U + 10U * call;
            SCOPED_TRACE(testing::Message() << "shard_dim=" << shard_dim << " call=" << call);
            kept_refs.push_back(make_tensors(layer, /* shard_dim */ std::nullopt, seed));
            const Tensors& ref = kept_refs.back();
            const auto y_ref = ttml::ops::linear_op(ref.x, ref.weight, ref.bias);
            y_ref->set_grad(per_device_tensor(layer.rows, layer.out_features, seed + 3U));
            y_ref->backward();

            kept_shards.push_back(make_tensors(layer, shard_dim, seed));
            const Tensors& t = kept_shards.back();
            const auto y =
                ttml::ops::sharded_weight_linear_op(t.x, t.weight, t.bias, kClusterAxis, shard_dim - kWeightRank);
            expect_close_on_every_device(y->get_value(), y_ref->get_value());
            y->set_grad(per_device_tensor(layer.rows, layer.out_features, seed + 3U));
            y->backward();

            expect_close_on_every_device(t.x->get_grad(), ref.x->get_grad());
            expect_mean_of_the_devices_on_every_device(
                ttml::ttnn_fixed::distributed::all_gather(t.weight->get_grad(), shard_dim, kClusterAxis),
                ref.weight->get_grad());
            ttml::autograd::ctx().reset_graph();
        }
    }
}

// Forwards only, with no host read between them: the devices run the calls back to back, each with a new gather
// buffer. Every call has a weight and an activation of its own, so a call that wrote into memory another one still
// used would show.
TEST_F(Mesh4x1ShardedWeightLinearTest, ForwardsWithoutAHostReadBetweenThem) {
    const Layer layer{128, 256, 512, false};
    constexpr uint32_t kCalls = 6;
    const auto shard_dim_of = [](const uint32_t call) { return call % 3U != 0U ? kWeightColumnsDim : kWeightRowsDim; };
    std::vector<Tensors> whole;
    std::vector<Tensors> shards;
    for (uint32_t call = 0; call < kCalls; ++call) {
        const uint32_t seed = 100U + 10U * call;
        whole.push_back(make_tensors(layer, /* shard_dim */ std::nullopt, seed));
        shards.push_back(make_tensors(layer, shard_dim_of(call), seed));
    }
    std::vector<ttml::autograd::TensorPtr> outs;
    for (uint32_t call = 0; call < kCalls; ++call) {
        const Tensors& t = shards[call];
        outs.push_back(
            ttml::ops::sharded_weight_linear_op(t.x, t.weight, t.bias, kClusterAxis, shard_dim_of(call) - kWeightRank));
    }
    for (uint32_t call = 0; call < kCalls; ++call) {
        SCOPED_TRACE(testing::Message() << "call " << call);
        const auto y_ref = ttml::ops::linear_op(whole[call].x, whole[call].weight, whole[call].bias);
        expect_close_on_every_device(outs[call]->get_value(), y_ref->get_value());
    }
    ttml::autograd::ctx().reset_graph();
}

TEST_F(Mesh4x1ShardedWeightLinearTest, BackwardOnAGatheredWeightIsThePlainOne) {
    const Layer layer{64, 128, 256, false};
    auto* device = &ttml::autograd::ctx().get_device();
    const ttnn::Shape out_shape({1, 1, layer.rows, layer.out_features});
    for (const int shard_dim : {kWeightRowsDim, kWeightColumnsDim}) {
        SCOPED_TRACE(testing::Message() << "shard_dim " << shard_dim);
        const Tensors ref = make_tensors(layer, /* shard_dim */ std::nullopt);
        const auto y_ref = ttml::ops::linear_op(ref.x, ref.weight, ref.bias);
        y_ref->set_grad(ttml::core::ones(out_shape, device));
        y_ref->backward();

        const Tensors t = make_tensors(layer, shard_dim);
        const auto y =
            ttml::ops::sharded_weight_linear_op(t.x, t.weight, t.bias, kClusterAxis, shard_dim - kWeightRank);
        t.weight->set_value(ttml::ttnn_fixed::distributed::all_gather(t.weight->get_value(), shard_dim, kClusterAxis));
        y->set_grad(ttml::core::ones(out_shape, device));
        y->backward();

        expect_close_on_every_device(t.x->get_grad(), ref.x->get_grad());
        expect_close_on_every_device(t.weight->get_grad(), ref.weight->get_grad());
        ttml::autograd::ctx().reset_graph();
    }
}

}  // namespace
