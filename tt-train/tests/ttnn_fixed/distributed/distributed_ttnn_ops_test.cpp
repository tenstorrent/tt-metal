// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/views/xview.hpp>

#include "autograd/auto_context.hpp"
#include "core/compute_kernel_config.hpp"
#include "core/device.hpp"
#include "core/distributed/ccl_resources.hpp"
#include "core/system_utils.hpp"
#include "core/tt_tensor_utils.hpp"
#include "test_utils/mesh_utils.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"

namespace {

class Mesh1x2TrivialTnnFixedTest : public ttml::test_utils::Mesh1x2Fixture {};

}  // namespace

TEST_F(Mesh1x2TrivialTnnFixedTest, TestCustomScatterDim0) {
    // Test failing with watcher enabled, github issue #29556
    SKIP_FOR_WATCHER();

    auto* device = &ttml::autograd::ctx().get_device();

    uint32_t size = 64U;
    std::vector<float> data(size);
    std::iota(data.begin(), data.end(), 0);
    auto shape = ttnn::Shape({size, 1, 1, 1});
    auto tensor = ttml::core::from_vector(data, shape, device);

    auto scattered_tensor = ttml::ttnn_fixed::distributed::reduce_scatter(tensor, /* dim */ 0);

    auto xtensors_back = ttml::core::to_xtensor(scattered_tensor, ttml::core::IdentityComposer{});

    auto tensor_0 = xtensors_back[0];
    auto tensor_1 = xtensors_back[1];

    auto num_devices = ttml::autograd::ctx().get_device().num_devices();

    EXPECT_EQ(tensor_0.shape()[0], size / 2);
    EXPECT_EQ(tensor_1.shape()[0], size / 2);
    for (int i = 0; i < size / 2; ++i) {
        EXPECT_EQ(tensor_0(i, 0, 0, 0), num_devices * i);
        EXPECT_EQ(tensor_1(i, 0, 0, 0), num_devices * (i + size / 2));
    }
}

TEST_F(Mesh1x2TrivialTnnFixedTest, TestCustomScatterDim1) {
    // Test failing with watcher enabled, github issue #29556
    SKIP_FOR_WATCHER();

    auto* device = &ttml::autograd::ctx().get_device();

    uint32_t size = 64U;
    std::vector<float> data(size);
    std::iota(data.begin(), data.end(), 0);
    auto shape = ttnn::Shape({1, size, 1, 1});
    auto tensor = ttml::core::from_vector(data, shape, device);

    auto scattered_tensor = ttml::ttnn_fixed::distributed::reduce_scatter(tensor, /* dim */ 1);

    auto xtensors_back = ttml::core::to_xtensor(scattered_tensor, ttml::core::IdentityComposer{});

    auto tensor_0 = xtensors_back[0];
    auto tensor_1 = xtensors_back[1];

    auto num_devices = ttml::autograd::ctx().get_device().num_devices();

    EXPECT_EQ(tensor_0.shape()[1], size / 2);
    EXPECT_EQ(tensor_1.shape()[1], size / 2);
    for (int i = 0; i < size / 2; ++i) {
        EXPECT_EQ(tensor_0(0, i, 0, 0), num_devices * i);
        EXPECT_EQ(tensor_1(0, i, 0, 0), num_devices * (i + size / 2));
    }
}

TEST_F(Mesh1x2TrivialTnnFixedTest, TestCustomScatterDim2) {
    // Test failing with watcher enabled, github issue #29556
    SKIP_FOR_WATCHER();

    auto* device = &ttml::autograd::ctx().get_device();

    uint32_t size = 64U;
    std::vector<float> data(size);
    std::iota(data.begin(), data.end(), 0);
    auto shape = ttnn::Shape({1, 1, size, 1});
    auto tensor = ttml::core::from_vector(data, shape, device);

    auto scattered_tensor = ttml::ttnn_fixed::distributed::reduce_scatter(tensor, /* dim */ 2);

    auto xtensors_back = ttml::core::to_xtensor(scattered_tensor, ttml::core::IdentityComposer{});

    auto tensor_0 = xtensors_back[0];
    auto tensor_1 = xtensors_back[1];

    auto num_devices = ttml::autograd::ctx().get_device().num_devices();

    EXPECT_EQ(tensor_0.shape()[2], size / 2);
    EXPECT_EQ(tensor_1.shape()[2], size / 2);
    for (int i = 0; i < size / 2; ++i) {
        EXPECT_EQ(tensor_0(0, 0, i, 0), num_devices * i);
        EXPECT_EQ(tensor_1(0, 0, i, 0), num_devices * (i + size / 2));
    }
}

TEST_F(Mesh1x2TrivialTnnFixedTest, TestCustomScatterDim3) {
    auto* device = &ttml::autograd::ctx().get_device();

    uint32_t size = 64U;
    std::vector<float> data(size);
    std::iota(data.begin(), data.end(), 0);
    auto shape = ttnn::Shape({1, 1, 1, size});
    auto tensor = ttml::core::from_vector(data, shape, device);

    auto scattered_tensor = ttml::ttnn_fixed::distributed::reduce_scatter(tensor, /* dim */ 3);

    auto xtensors_back = ttml::core::to_xtensor(scattered_tensor, ttml::core::IdentityComposer{});

    auto tensor_0 = xtensors_back[0];
    auto tensor_1 = xtensors_back[1];

    auto num_devices = ttml::autograd::ctx().get_device().num_devices();

    EXPECT_EQ(tensor_0.shape()[3], size / 2);
    EXPECT_EQ(tensor_1.shape()[3], size / 2);
    for (int i = 0; i < size / 2; ++i) {
        EXPECT_EQ(tensor_0(0, 0, 0, i), num_devices * i);
        EXPECT_EQ(tensor_1(0, 0, 0, i), num_devices * (i + size / 2));
    }
}

namespace {

// Data parallelism on mesh axis 0 and tensor parallelism on axis 1.
constexpr uint32_t kDpAxis = 0U;
constexpr uint32_t kTpAxis = 1U;

class Mesh2x2CclResourcesTest : public ttml::test_utils::MeshFixture {
protected:
    Mesh2x2CclResourcesTest() : MeshFixture(tt::tt_metal::distributed::MeshShape(2, 2)) {
    }
};

// Spins one data movement core for runtime arg 0 cycles.
constexpr const char* kDelayKernelSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "risc_common.h"

void kernel_main() {
    riscv_wait(get_arg_val<uint32_t>(0));
}
)";

// Holds up every device of mesh row `row` for `cycles` cycles, so the other row runs ahead through the collectives
// enqueued after it.
void delay_row(uint32_t row, uint32_t cycles) {
    auto& device = ttml::autograd::ctx().get_device();
    const tt::tt_metal::CoreCoord core{0, 0};
    auto program = tt::tt_metal::CreateProgram();
    const auto kernel = tt::tt_metal::CreateKernelFromString(
        program,
        kDelayKernelSource,
        core,
        tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default});
    tt::tt_metal::SetRuntimeArgs(program, kernel, core, {cycles});
    tt::tt_metal::distributed::MeshWorkload workload;
    workload.add_program(
        tt::tt_metal::distributed::MeshCoordinateRange(
            tt::tt_metal::distributed::MeshCoordinate(row, 0),
            tt::tt_metal::distributed::MeshCoordinate(row, device.shape()[1] - 1U)),
        std::move(program));
    tt::tt_metal::distributed::EnqueueMeshWorkload(
        device.mesh_command_queue(uint8_t{0}), workload, /* blocking */ false);
}

std::set<tt::tt_metal::DeviceAddr> semaphore_addresses(
    ttml::core::distributed::CCLResources& ccl_resources, std::optional<uint32_t> cluster_axis) {
    std::set<tt::tt_metal::DeviceAddr> addresses;
    auto add = [&addresses](const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores) {
        for (const auto& semaphore : semaphores) {
            addresses.insert(semaphore.address());
        }
    };
    // Two calls of each getter walk its whole rotation.
    for (int call = 0; call < 2; ++call) {
        addresses.insert(ccl_resources.get_barrier_semaphore(cluster_axis).address());
        add(ccl_resources.get_all_gather_semaphore(cluster_axis));
        add(ccl_resources.get_reduce_scatter_semaphores(cluster_axis));
        add(ccl_resources.get_all_reduce_barrier_semaphores(cluster_axis));
    }
    return addresses;
}

}  // namespace

TEST_F(Mesh2x2CclResourcesTest, EachClusterAxisHasItsOwnSemaphores) {
    auto& ccl_resources = ttml::autograd::ctx().get_ccl_resources();
    const auto dp = semaphore_addresses(ccl_resources, kDpAxis);
    const auto tp = semaphore_addresses(ccl_resources, kTpAxis);

    EXPECT_EQ(dp.size(), 16U);
    EXPECT_EQ(tp.size(), 16U);
    auto all = dp;
    all.insert(tp.begin(), tp.end());
    EXPECT_EQ(all.size(), 32U);

    EXPECT_THROW(ccl_resources.get_barrier_semaphore(), std::invalid_argument);
    EXPECT_THROW(ccl_resources.get_barrier_semaphore(2U), std::out_of_range);
    EXPECT_THROW(ccl_resources.get_barrier_semaphore(std::numeric_limits<uint32_t>::max()), std::out_of_range);
}

// A training step runs tp collectives (axis 1) and then the dp gradient all-reduce (axis 0), with nothing syncing the
// rows in between. Row 1 is held back before each step, so row 0 finishes its tp all-reduces and starts the dp
// all-reduce, which signals row 1's semaphores while row 1 has yet to run its tp all-reduces. Three all-reduces per
// step means the dp all-reduce and the first tp all-reduce take the same slot of a rotating pool; if both axes shared
// one pool, the tp all-reduce would consume the dp signal and the dp all-reduce would hang.
TEST_F(Mesh2x2CclResourcesTest, TpAndDpAllReducesWithALaggingRow) {
    using Shard = ttnn::distributed::MeshMapperConfig::Shard;
    constexpr uint32_t kSteps = 16U;
    constexpr uint32_t kDelayCycles = 50'000'000U;
    auto& device = ttml::autograd::ctx().get_device();

    // Device (r, c) holds 2r + c + 1 everywhere.
    xt::xarray<float> values = xt::zeros<float>({2U, 2U, 32U, 64U});
    for (size_t r = 0; r < 2U; ++r) {
        for (size_t c = 0; c < 2U; ++c) {
            xt::view(values, r, c) = static_cast<float>(2U * r + c + 1U);
        }
    }
    const auto mapper = ttnn::distributed::create_mesh_mapper(
        device, ttnn::distributed::MeshMapperConfig{.placements = {Shard{0}, Shard{1}}});
    const auto input = ttml::core::from_xtensor(values, &device, ttnn::Layout::TILE, mapper.get());

    for (uint32_t step = 0; step < kSteps; ++step) {
        delay_row(/* row */ 1U, kDelayCycles);
        const auto tp_first = ttml::ttnn_fixed::distributed::all_reduce(input, kTpAxis);
        const auto tp_second = ttml::ttnn_fixed::distributed::all_reduce(input, kTpAxis);
        const auto dp = ttml::ttnn_fixed::distributed::all_reduce(input, kDpAxis);

        const auto tp_first_pieces = ttml::core::to_xtensor(tp_first, ttml::core::IdentityComposer{});
        const auto tp_second_pieces = ttml::core::to_xtensor(tp_second, ttml::core::IdentityComposer{});
        const auto dp_pieces = ttml::core::to_xtensor(dp, ttml::core::IdentityComposer{});
        for (size_t r = 0; r < 2U; ++r) {
            for (size_t c = 0; c < 2U; ++c) {
                const size_t device_index = 2U * r + c;
                const float tp_sum = static_cast<float>(4U * r + 3U);  // (2r + 1) + (2r + 2)
                const float dp_sum = static_cast<float>(2U * c + 4U);  // (c + 1) + (c + 3)
                EXPECT_TRUE(xt::all(xt::equal(tp_first_pieces[device_index], tp_sum)))
                    << "step " << step << ", device (" << r << ", " << c << ")";
                EXPECT_TRUE(xt::all(xt::equal(tp_second_pieces[device_index], tp_sum)))
                    << "step " << step << ", device (" << r << ", " << c << ")";
                EXPECT_TRUE(xt::all(xt::equal(dp_pieces[device_index], dp_sum)))
                    << "step " << step << ", device (" << r << ", " << c << ")";
            }
        }
    }
}
