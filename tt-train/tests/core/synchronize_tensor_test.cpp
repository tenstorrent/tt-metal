// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <core/xtensor_utils.hpp>
#include <cstdint>
#include <random>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <utility>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/distributed/distributed.hpp"
#include "core/parameter_dtype.hpp"
#include "core/tt_tensor_utils.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/program_cache.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"
#include "utils/memory_utils.hpp"

using namespace ttml;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

namespace {

constexpr uint32_t kDdpAxis = 1U;  // the 1x2 mesh's axis with two devices

// Round to the nearest bf16 (ties to even), which is what from_xtensor does on upload.
float round_to_bf16(float value) {
    return static_cast<float>(bfloat16(value));
}

// Two devices' bf16 gradients for one [1, 1, height, width] tensor, stacked on dim 0. Each element scatters around a
// per-element mean with a spread as large as the mean, so the two values often cancel partly, which is where a bf16
// sum loses bits.
xt::xarray<float> make_gradients(uint32_t height, uint32_t width, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> exponent(-3.0F, 0.0F);
    std::bernoulli_distribution sign;
    std::normal_distribution<float> noise;
    xt::xarray<float> values = xt::zeros<float>(std::array<std::size_t, 4>{2U, 1U, height, width});
    for (uint32_t r = 0; r < height; ++r) {
        for (uint32_t c = 0; c < width; ++c) {
            const float mean = (sign(rng) ? 1.0F : -1.0F) * std::pow(10.0F, exponent(rng));
            for (uint32_t device = 0; device < 2U; ++device) {
                values(device, 0, r, c) = round_to_bf16(mean + std::abs(mean) * noise(rng));
            }
        }
    }
    return values;
}

// bf16 of the exact mean of the two devices' values: what a perfect reduction returns.
xt::xarray<float> exact_mean(const xt::xarray<float>& values) {
    xt::xarray<float> mean = xt::zeros<float>(std::array<std::size_t, 4>{1U, 1U, values.shape(2), values.shape(3)});
    for (size_t i = 0; i < mean.size(); ++i) {
        const double sum = static_cast<double>(values.flat(i)) + static_cast<double>(values.flat(mean.size() + i));
        mean.flat(i) = round_to_bf16(static_cast<float>(sum / 2.0));
    }
    return mean;
}

double share_equal(const xt::xarray<float>& result, const xt::xarray<float>& expected) {
    const auto equal = xt::sum(xt::cast<std::int64_t>(xt::equal(result, expected)))();
    return static_cast<double>(equal) / static_cast<double>(expected.size());
}

class Mesh1x2SynchronizeTensorTest : public test_utils::Mesh1x2Fixture {
protected:
    Mesh1x2SynchronizeTensorTest() : Mesh1x2Fixture(/*seed=*/42) {
    }

    // One [1, 1, height, width] gradient per device: device i holds values[i].
    ttnn::Tensor upload(const xt::xarray<float>& values) {
        auto* device = &autograd::ctx().get_device();
        const auto mapper = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, 0);
        return core::from_xtensor<float, ttnn::DataType::BFLOAT16>(values, device, ttnn::Layout::TILE, mapper.get());
    }

    static std::vector<xt::xarray<float>> per_device(const ttnn::Tensor& tensor) {
        return core::to_xtensor<float>(tensor, core::IdentityComposer{});
    }

    // An fp32 all-reduce written out with public ops, to check the helper's routes against.
    static ttnn::Tensor fp32_all_reduce_mean(const ttnn::Tensor& tensor) {
        const auto sum = ttnn_fixed::distributed::all_reduce(ttnn::typecast(tensor, ttnn::DataType::FLOAT32), kDdpAxis);
        return ttnn::typecast(ttnn::multiply(sum, 0.5F), ttnn::DataType::BFLOAT16);
    }

    static void expect_same_on_every_device(const ttnn::Tensor& actual, const ttnn::Tensor& expected) {
        const auto actual_values = per_device(actual);
        const auto expected_values = per_device(expected);
        ASSERT_EQ(actual_values.size(), expected_values.size());
        for (size_t device = 0; device < actual_values.size(); ++device) {
            EXPECT_EQ(test_utils::count_bit_mismatches(expected_values[device], actual_values[device]), 0U)
                << "device " << device;
        }
    }

    // A data-parallel parameter holding `gradients`: its value is replicated, as such a parameter's is, and only its
    // gradient differs per device.
    static autograd::TensorPtr ddp_parameter(const ttnn::Tensor& gradients) {
        auto parameter = autograd::create_tensor(
            core::zeros(gradients.logical_shape(), &autograd::ctx().get_device()), /* requires_grad */ true);
        parameter->set_grad(gradients);
        return parameter;
    }
};

}  // namespace

TEST_F(Mesh1x2SynchronizeTensorTest, UnsetAndBf16ReduceDtypeSumAsBefore) {
    const auto gradients = upload(make_gradients(64, 128, 1));
    const auto before = ttnn::multiply(ttnn_fixed::distributed::all_reduce(gradients, kDdpAxis), 0.5F);

    expect_same_on_every_device(core::distributed::synchronize_tensor(gradients, {kDdpAxis}), before);
    expect_same_on_every_device(
        core::distributed::synchronize_tensor(gradients, {kDdpAxis}, ttnn::DataType::BFLOAT16), before);
}

// With two devices and this spread, the fp32 sum gets about 99.5% of the elements exact and the bf16 sum about 86%.
TEST_F(Mesh1x2SynchronizeTensorTest, Fp32SumIsCloserToTheExactMean) {
    const auto values = make_gradients(64, 128, 2);
    const auto expected = exact_mean(values);
    const auto gradients = upload(values);

    const auto fp32 = core::distributed::synchronize_tensor(gradients, {kDdpAxis}, ttnn::DataType::FLOAT32);
    const auto bf16 = core::distributed::synchronize_tensor(gradients, {kDdpAxis});

    EXPECT_EQ(fp32.dtype(), ttnn::DataType::BFLOAT16);
    const auto fp32_values = per_device(fp32);
    EXPECT_TRUE(fp32_values[0] == fp32_values[1]);
    const double fp32_share = share_equal(fp32_values[0], expected);
    const double bf16_share = share_equal(per_device(bf16)[0], expected);
    EXPECT_GE(fp32_share, 0.99);
    EXPECT_GT(fp32_share, bf16_share);
}

// 512 x 1024 bf16 values per device is the size from which the reduce-scatter route is used; the result is the fp32
// all-reduce's either way (which route runs is checked below).
TEST_F(Mesh1x2SynchronizeTensorTest, LargeFp32SumEqualsTheFp32AllReduce) {
    const auto values = make_gradients(512, 1024, 3);
    const auto gradients = upload(values);

    const auto fp32 = core::distributed::synchronize_tensor(gradients, {kDdpAxis}, ttnn::DataType::FLOAT32);

    expect_same_on_every_device(fp32, fp32_all_reduce_mean(gradients));
    EXPECT_GE(share_equal(per_device(fp32)[0], exact_mean(values)), 0.99);
}

// 544 and 992 are whole tiles but not two whole tiles per device, so neither dim can be split for two devices.
TEST_F(Mesh1x2SynchronizeTensorTest, LargeFp32SumWithoutWholeTileSlicesEqualsTheFp32AllReduce) {
    const auto gradients = upload(make_gradients(544, 992, 4));

    const auto fp32 = core::distributed::synchronize_tensor(gradients, {kDdpAxis}, ttnn::DataType::FLOAT32);

    expect_same_on_every_device(fp32, fp32_all_reduce_mean(gradients));
}

TEST_F(Mesh1x2SynchronizeTensorTest, AxisWithOneDeviceLeavesTheTensorUnchanged) {
    const auto gradients = upload(make_gradients(32, 64, 5));

    const auto result = core::distributed::synchronize_tensor(gradients, {0U}, ttnn::DataType::FLOAT32);

    EXPECT_EQ(result.dtype(), ttnn::DataType::BFLOAT16);
    expect_same_on_every_device(result, gradients);
}

TEST_F(Mesh1x2SynchronizeTensorTest, RejectsReduceDtypesOtherThanBf16AndFp32) {
    const auto gradients = upload(make_gradients(32, 64, 6));
    EXPECT_THAT(
        [&] { (void)core::distributed::synchronize_tensor(gradients, {kDdpAxis}, ttnn::DataType::UINT32); },
        ThrowsMessage<std::invalid_argument>(HasSubstr("reduce_dtype must be BFLOAT16, FLOAT32 or unset")));
}

// The C++ runners call this overload, which takes the DDP axis from the parallelism context.
TEST_F(Mesh1x2SynchronizeTensorTest, SynchronizeGradientsOverTheDdpAxisUsesTheReduceDtype) {
    autograd::ctx().initialize_parallelism_context({.enable_ddp = true});
    const auto gradients = upload(make_gradients(64, 128, 8));
    const auto fp32 = core::distributed::synchronize_tensor(gradients, {kDdpAxis}, ttnn::DataType::FLOAT32);
    auto parameter = ddp_parameter(gradients);

    core::distributed::synchronize_gradients({{"parameter", parameter}}, ttnn::DataType::FLOAT32);
    expect_same_on_every_device(parameter->get_grad(), fp32);

    // The C++ runner calls it without a dtype, after apply_precision_config has stored precision.reduce_dtype. The
    // gradient is reset first: averaging the averaged values again gives the same bits in either dtype.
    parameter->set_grad(gradients);
    (void)core::apply_precision_config(YAML::Load("precision: {reduce_dtype: float32}"), {});
    core::distributed::synchronize_gradients({{"parameter", parameter}});
    expect_same_on_every_device(parameter->get_grad(), fp32);
}

// The runners set the default from precision.reduce_dtype; a dtype the call passes wins over it, both ways.
TEST_F(Mesh1x2SynchronizeTensorTest, SynchronizeGradientsTakesTheConfiguredReduceDtypeUnlessTheCallPassesOne) {
    const auto gradients = upload(make_gradients(64, 128, 9));
    const auto fp32 = core::distributed::synchronize_tensor(gradients, {kDdpAxis}, ttnn::DataType::FLOAT32);
    const auto bf16 = core::distributed::synchronize_tensor(gradients, {kDdpAxis});
    ASSERT_FALSE(per_device(fp32)[0] == per_device(bf16)[0]);
    const auto synchronize = [&](std::optional<ttnn::DataType> reduce_dtype) {
        auto parameter = ddp_parameter(gradients);
        core::distributed::synchronize_gradients({{"parameter", parameter}}, {kDdpAxis}, reduce_dtype);
        return parameter->get_grad();
    };

    expect_same_on_every_device(synchronize(std::nullopt), bf16);
    (void)core::apply_precision_config(YAML::Load("precision: {reduce_dtype: float32}"), {});
    expect_same_on_every_device(synchronize(std::nullopt), fp32);
    expect_same_on_every_device(synchronize(ttnn::DataType::BFLOAT16), bf16);

    autograd::ctx().set_gradient_reduce_dtype(ttnn::DataType::BFLOAT16);
    expect_same_on_every_device(synchronize(std::nullopt), bf16);
    expect_same_on_every_device(synchronize(ttnn::DataType::FLOAT32), fp32);
}

// An explicit BFLOAT16 never narrows: an fp32 tensor (a gradient accumulated in fp32) is summed in fp32 and stays fp32,
// the same bits as with no reduce dtype or FLOAT32, both through synchronize_tensor and synchronize_gradients.
TEST_F(Mesh1x2SynchronizeTensorTest, Bf16ReduceDtypeLeavesAnFp32TensorInFp32) {
    const auto values = make_gradients(64U, 128U, /*seed=*/21U);
    const auto fp32 = ttnn::typecast(upload(values), ttnn::DataType::FLOAT32);
    const auto unset = core::distributed::synchronize_tensor(fp32, {kDdpAxis});
    ASSERT_EQ(unset.dtype(), ttnn::DataType::FLOAT32);
    for (const auto reduce_dtype : {ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32}) {
        const auto result = core::distributed::synchronize_tensor(fp32, {kDdpAxis}, reduce_dtype);
        EXPECT_EQ(result.dtype(), ttnn::DataType::FLOAT32);
        expect_same_on_every_device(result, unset);
    }

    auto parameter = ddp_parameter(fp32);
    core::distributed::synchronize_gradients(
        serialization::NamedParameters{{"parameter", parameter}},
        std::vector<uint32_t>{kDdpAxis},
        ttnn::DataType::BFLOAT16);
    EXPECT_EQ(parameter->get_grad().dtype(), ttnn::DataType::FLOAT32);
    expect_same_on_every_device(parameter->get_grad(), unset);
}

// Which route each sum takes: only an fp32 sum of a large bf16 tensor that splits into whole-tile slices takes the
// reduce-scatter route, scattering its last dim here; an fp32 tensor needs no cast and gains nothing from it, and a sum
// over two axes keeps one all-reduce per axis.
TEST_F(Mesh1x2SynchronizeTensorTest, OnlyALargeNarrowerTensorTakesTheReduceScatterRoute) {
    const auto large = upload(make_gradients(512, 1024, 3));
    const auto small = upload(make_gradients(64, 128, 1));
    const auto no_whole_tile_slices = upload(make_gradients(544, 992, 4));
    const auto large_fp32 = ttnn::typecast(large, ttnn::DataType::FLOAT32);
    const auto route = [](const ttnn::Tensor& tensor, std::optional<ttnn::DataType> reduce_dtype) {
        return core::distributed::reduce_scatter_route_dim(tensor, {kDdpAxis}, reduce_dtype);
    };

    EXPECT_EQ(route(large, ttnn::DataType::FLOAT32), 3);
    EXPECT_EQ(route(small, ttnn::DataType::FLOAT32), std::nullopt);
    EXPECT_EQ(route(no_whole_tile_slices, ttnn::DataType::FLOAT32), std::nullopt);
    EXPECT_EQ(route(large_fp32, ttnn::DataType::FLOAT32), std::nullopt);
    EXPECT_EQ(route(large, std::nullopt), std::nullopt);
    EXPECT_EQ(route(large, ttnn::DataType::BFLOAT16), std::nullopt);
    EXPECT_EQ(
        core::distributed::reduce_scatter_route_dim(large, {0U, kDdpAxis}, ttnn::DataType::FLOAT32), std::nullopt);
    // A host tensor is on no mesh to choose a route for.
    EXPECT_THAT(
        [&] { (void)route(large.cpu(), ttnn::DataType::FLOAT32); },
        ThrowsMessage<std::runtime_error>(HasSubstr("not allocated on a device mesh")));
}

// The sync reads each parameter's topology label off the stored tensor. Read through the default bf16 view, an fp32
// parameter would be cast to a bf16 copy for it, and the copy would stay allocated. So the sync allocates the same for
// an fp32 parameter as for a bf16 one.
TEST_F(Mesh1x2SynchronizeTensorTest, SynchronizeGradientsMakesNoBf16CopyOfAnFp32Parameter) {
    const auto gradients = upload(make_gradients(64, 128, 10));
    const auto allocated_by_the_sync = [&](ttnn::DataType value_dtype) {
        auto parameter = autograd::create_tensor(
            core::zeros(gradients.logical_shape(), &autograd::ctx().get_device(), value_dtype),
            /* requires_grad */ true);
        parameter->set_grad(gradients);
        utils::MemoryUsageTracker::clear();
        long long allocated = 0;
        {
            const auto guard = utils::MemoryUsageTracker::begin_capture();
            core::distributed::synchronize_gradients({{"parameter", parameter}}, {kDdpAxis});
            utils::MemoryUsageTracker::end_capture("sync");
            // The guard clears the stored traces when it is destroyed, so read them before the block ends.
            allocated = utils::MemoryUsageTracker::get_dram_usage("sync").total_allocations;
        }
        return allocated;
    };
    (void)allocated_by_the_sync(ttnn::DataType::BFLOAT16);  // compiles the sync's programs
    const auto for_a_bf16_parameter = allocated_by_the_sync(ttnn::DataType::BFLOAT16);
    EXPECT_GT(for_a_bf16_parameter, 0);
    EXPECT_EQ(allocated_by_the_sync(ttnn::DataType::FLOAT32), for_a_bf16_parameter);
}

namespace {

// One device: its [1, 1] mesh takes the line-topology branch of the parallelism context with DDP enabled, so the merge
// gate's single-chip runners run these too.
class ParallelismContextTest : public test_utils::DeviceSuiteTest {};

}  // namespace

// The parallelism context describes the mesh it was made for, so closing the device drops it and the next device
// initializes its own.
TEST_F(ParallelismContextTest, CloseDeviceDropsIt) {
    autograd::ctx().initialize_parallelism_context({.enable_ddp = true});
    autograd::ctx().close_device();
    EXPECT_FALSE(autograd::ctx().is_parallelism_context_initialized());

    autograd::ctx().open_device();
    EXPECT_NO_THROW(autograd::ctx().initialize_parallelism_context({.enable_ddp = true}));
}
