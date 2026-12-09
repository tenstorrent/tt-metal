// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/sub_devices.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ttnn/command_list.hpp"
#include "ttnn/core.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/trace.hpp"

using namespace ttml;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::SubDeviceId;

namespace {

constexpr uint32_t kCollectiveColumns = 2U;

// The message of what `fn` throws, or "" when it doesn't throw.
std::string thrown_message(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

ttnn::Tensor add_on(const ttnn::Tensor& a, const ttnn::Tensor& b, const std::optional<CoreRangeSet>& cores) {
    constexpr ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> none{};
    return ttnn::add(a, b, std::nullopt, std::nullopt, std::nullopt, none, none, none, std::nullopt, cores);
}

// core::from_vector, tilized on this thread's sub-device.
ttnn::Tensor placed_from_vector(
    const std::vector<float>& values, const ttnn::Shape& shape, ttnn::distributed::MeshDevice* device) {
    const auto row_major = core::from_vector(values, shape, device, ttnn::Layout::ROW_MAJOR);
    return ttnn::tilize_with_zero_padding(
        row_major, std::nullopt, std::nullopt, /* use_multicore */ true, core::sub_core_grids());
}

// Small whole numbers, exact in bfloat16 through the sums below.
std::vector<float> counting(uint32_t size) {
    std::vector<float> values(size);
    for (uint32_t i = 0; i < size; ++i) {
        values[i] = static_cast<float>(i % 8U);
    }
    return values;
}

}  // namespace

TEST(SubDeviceScopeTest, NoSplitMeansNoPlacement) {
    EXPECT_EQ(core::sub_device_id(), std::nullopt);
    EXPECT_EQ(core::sub_core_grids(), std::nullopt);
    EXPECT_THAT(thrown_message([] { core::SubDeviceScope scope(SubDeviceId{1}); }), ::testing::HasSubstr("split"));
}

TEST(SubDeviceScopeTest, OriginGridNeedsARectangleAtTheOrigin) {
    using tt::tt_metal::CoreRange;
    EXPECT_EQ(core::origin_grid(CoreRangeSet(CoreRange({0, 0}, {8, 9}))), tt::tt_metal::CoreCoord(9, 10));
    EXPECT_FALSE(thrown_message([] { (void)core::origin_grid(CoreRangeSet(CoreRange({9, 0}, {10, 9}))); }).empty());
}

class SubDeviceSplitTest : public ::testing::Test {
protected:
    void SetUp() override {
        autograd::ctx().open_device();
        auto& device = autograd::ctx().get_device();
        m_cores = core::split_last_columns(device, kCollectiveColumns);
        autograd::ctx().load_sub_devices(m_cores);
    }

    void TearDown() override {
        autograd::ctx().close_device();
    }

    std::vector<CoreRangeSet> m_cores;
};

TEST_F(SubDeviceSplitTest, SplitLastColumnsTilesTheGrid) {
    const auto grid = autograd::ctx().get_device().compute_with_storage_grid_size();
    ASSERT_EQ(m_cores.size(), 2U);
    EXPECT_FALSE(m_cores[0].intersects(m_cores[1]));
    EXPECT_EQ(m_cores[0].num_cores() + m_cores[1].num_cores(), grid.x * grid.y);
    EXPECT_EQ(m_cores[1].num_cores(), kCollectiveColumns * grid.y);
}

TEST_F(SubDeviceSplitTest, ScopesSetThisThreadsPlacement) {
    auto& device = autograd::ctx().get_device();
    EXPECT_EQ(core::sub_device_id(), SubDeviceId{0});
    EXPECT_EQ(core::sub_core_grids(), m_cores[0]);
    EXPECT_EQ(core::compute_grid(device), core::origin_grid(m_cores[0]));
    {
        core::SubDeviceScope collectives(SubDeviceId{1});
        EXPECT_EQ(core::sub_device_id(), SubDeviceId{1});
        EXPECT_EQ(core::sub_core_grids(), m_cores[1]);
        // The last columns are not a rectangle at the origin.
        EXPECT_FALSE(thrown_message([&] { (void)core::compute_grid(device); }).empty());
        {
            core::SubDeviceScope compute(SubDeviceId{0});
            EXPECT_EQ(core::sub_core_grids(), m_cores[0]);
        }
        EXPECT_EQ(core::sub_core_grids(), m_cores[1]);
        EXPECT_THAT(thrown_message([] { autograd::ctx().unload_sub_devices(); }), ::testing::HasSubstr("scopes"));
    }
    EXPECT_EQ(core::sub_device_id(), SubDeviceId{0});
    EXPECT_FALSE(thrown_message([] { core::SubDeviceScope scope(SubDeviceId{2}); }).empty());
}

TEST_F(SubDeviceSplitTest, PlacedOpsRunOnTheirSubDevice) {
    auto* device = &autograd::ctx().get_device();
    const ttnn::Shape shape({1, 1, 256, 256});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, device);

    const auto on_compute = add_on(a, a, core::sub_core_grids());
    ttnn::Tensor on_collectives;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_collectives = add_on(a, a, core::sub_core_grids());
    }
    std::vector<float> expected(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        expected[i] = 2.0F * values[i];
    }
    EXPECT_EQ(core::to_vector(on_compute), expected);
    EXPECT_EQ(core::to_vector(on_collectives), expected);
}

TEST_F(SubDeviceSplitTest, AnOpOnAnotherSubDeviceIsRefused) {
    auto* device = &autograd::ctx().get_device();
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, device);
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        // Without cores, binary ops run on the manager's first sub-device: right shape, wrong place.
        EXPECT_THAT(thrown_message([&] { (void)ttnn::add(a, a); }), ::testing::HasSubstr("outside sub-device 1"));
    }
    // The device keeps working after a refusal.
    std::vector<float> expected(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        expected[i] = 2.0F * values[i];
    }
    EXPECT_EQ(core::to_vector(add_on(a, a, core::sub_core_grids())), expected);
}

TEST_F(SubDeviceSplitTest, AnOpOnTheWholeGridIsRefused) {
    auto* device = &autograd::ctx().get_device();
    // More tiles than sub-device 0 has cores, so an unplaced typecast spreads over the whole grid.
    const ttnn::Shape shape({1, 1, 1024, 1024});
    const auto a = placed_from_vector(counting(shape.volume()), shape, device);
    EXPECT_THAT(
        thrown_message([&] { (void)ttnn::typecast(a, ttnn::DataType::FLOAT32); }),
        ::testing::AllOf(::testing::HasSubstr("Typecast"), ::testing::HasSubstr("outside sub-device 0")));
    const auto placed = ttnn::typecast(a, ttnn::DataType::FLOAT32, std::nullopt, std::nullopt, core::sub_core_grids());
    EXPECT_EQ(placed.dtype(), ttnn::DataType::FLOAT32);
}

TEST_F(SubDeviceSplitTest, ChangingScopeOrdersWorkAcrossSubDevices) {
    // A chain of adds on the two collective columns, then a read of its result on compute. The compute op is
    // enqueued while the chain still runs; only the order kept on scope change makes it see the final values.
    auto* device = &autograd::ctx().get_device();
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    const auto x = placed_from_vector(values, shape, device);
    const auto one = placed_from_vector(std::vector<float>(shape.volume(), 1.0F), shape, device);
    constexpr int kSteps = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
        ttnn::Tensor y = x;
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            for (int step = 0; step < kSteps; ++step) {
                y = add_on(y, one, core::sub_core_grids());
            }
        }
        const auto z = add_on(y, y, core::sub_core_grids());
        const auto result = core::to_vector(z);
        for (size_t i = 0; i < values.size(); ++i) {
            ASSERT_EQ(result[i], 2.0F * (values[i] + kSteps)) << "attempt " << attempt << ", element " << i;
        }
    }
}

TEST_F(SubDeviceSplitTest, ChangingScopeOrdersWorkIntoTheCollectiveSubDevice) {
    // The mirror case: a chain on compute, then a read of its result on the two collective columns.
    auto* device = &autograd::ctx().get_device();
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    const auto x = placed_from_vector(values, shape, device);
    const auto one = placed_from_vector(std::vector<float>(shape.volume(), 1.0F), shape, device);
    constexpr int kSteps = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
        ttnn::Tensor y = x;
        for (int step = 0; step < kSteps; ++step) {
            y = add_on(y, one, core::sub_core_grids());
        }
        ttnn::Tensor z;
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            z = add_on(y, y, core::sub_core_grids());
        }
        const auto result = core::to_vector(z);
        for (size_t i = 0; i < values.size(); ++i) {
            ASSERT_EQ(result[i], 2.0F * (values[i] + kSteps)) << "attempt " << attempt << ", element " << i;
        }
    }
}

TEST_F(SubDeviceSplitTest, OnlyTheLoadingThreadUsesTheSplit) {
    auto& device = autograd::ctx().get_device();
    std::vector<std::string> messages;
    std::thread other([&] {
        messages.push_back(thrown_message([] { core::SubDeviceScope scope(SubDeviceId{1}); }));
        messages.push_back(thrown_message([] { (void)core::sub_core_grids(); }));
        messages.push_back(thrown_message([] { (void)core::sub_device_id(); }));
        messages.push_back(thrown_message([&] { (void)core::compute_grid(device); }));
        messages.push_back(thrown_message([] { autograd::ctx().unload_sub_devices(); }));
    });
    other.join();
    for (const auto& message : messages) {
        EXPECT_THAT(message, ::testing::HasSubstr("thread that loaded it"));
    }
    EXPECT_NE(autograd::ctx().get_sub_device_split(), nullptr);
}

TEST_F(SubDeviceSplitTest, CapturingIntoATraceOrCommandListIsRefused) {
    // Replays don't pass the checker, so nothing would order them against the other sub-device.
    auto* device = &autograd::ctx().get_device();
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, device);
    {
        ttnn::command_list::CommandListBuilder builder(*device);
        const auto recording = builder.record_scope();
        EXPECT_THAT(
            thrown_message([&] { (void)add_on(a, a, core::sub_core_grids()); }),
            ::testing::HasSubstr("trace or command list"));
    }
    const auto trace = ttnn::operations::trace::begin_trace_capture(device, ttnn::QueueId(0));
    EXPECT_THAT(
        thrown_message([&] { (void)add_on(a, a, core::sub_core_grids()); }),
        ::testing::HasSubstr("trace or command list"));
    ttnn::operations::trace::end_trace_capture(device, trace, ttnn::QueueId(0));
    ttnn::operations::trace::release_trace(device, trace);
}

TEST_F(SubDeviceSplitTest, ClosingTheDeviceUnloadsTheSplitWithAScopeOpen) {
    auto scope = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    autograd::ctx().close_device();
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_EQ(core::sub_core_grids(), std::nullopt);
    scope.reset();
}

TEST_F(SubDeviceSplitTest, UnloadGivesTheWholeGridBack) {
    auto* device = &autograd::ctx().get_device();
    autograd::ctx().unload_sub_devices();
    EXPECT_EQ(core::sub_core_grids(), std::nullopt);
    EXPECT_EQ(device->num_sub_devices(), 1U);
    const ttnn::Shape shape({1, 1, 1024, 1024});
    const auto a = core::from_vector(counting(shape.volume()), shape, device);
    EXPECT_EQ(ttnn::typecast(a, ttnn::DataType::FLOAT32).dtype(), ttnn::DataType::FLOAT32);
}

class SubDeviceSplitTwoQueuesTest : public ::testing::Test {
protected:
    void SetUp() override {
        autograd::ctx().open_device(tt::tt_metal::distributed::MeshShape(1, 1), {}, /* num_command_queues */ 2);
        auto& device = autograd::ctx().get_device();
        autograd::ctx().load_sub_devices(core::split_last_columns(device, kCollectiveColumns));
    }

    void TearDown() override {
        autograd::ctx().close_device();
    }
};

TEST_F(SubDeviceSplitTwoQueuesTest, WorkOnAnotherQueueIsRefused) {
    auto* device = &autograd::ctx().get_device();
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, device);
    const auto message = thrown_message([&] {
        auto queue = ttnn::with_command_queue_id(ttnn::QueueId(1));
        (void)add_on(a, a, core::sub_core_grids());
    });
    EXPECT_THAT(message, ::testing::HasSubstr("command queue"));
}
