// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/sub_devices.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "models/llama.hpp"
#include "ops/losses.hpp"
#include "optimizers/adamw.hpp"
#include "ttnn/command_list.hpp"
#include "ttnn/core.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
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
    const auto a = core::from_vector(values, shape, device);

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
    const auto a = core::from_vector(values, shape, device);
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
    const auto a = core::from_vector(counting(shape.volume()), shape, device);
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
    const auto x = core::from_vector(values, shape, device);
    const auto one = core::from_vector(std::vector<float>(shape.volume(), 1.0F), shape, device);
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
    const auto x = core::from_vector(values, shape, device);
    const auto one = core::from_vector(std::vector<float>(shape.volume(), 1.0F), shape, device);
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
    const auto a = core::from_vector(counting(shape.volume()), shape, device);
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
    const auto a = core::from_vector(counting(shape.volume()), shape, device);
    const auto message = thrown_message([&] {
        auto queue = ttnn::with_command_queue_id(ttnn::QueueId(1));
        (void)add_on(a, a, core::sub_core_grids());
    });
    EXPECT_THAT(message, ::testing::HasSubstr("command queue"));
}

namespace {

struct StepResult {
    std::vector<float> losses;
    std::map<std::string, std::vector<float>> grads;
    std::map<std::string, std::vector<float>> params;
};

// Two training steps of a two-block Llama: forward, cross-entropy, backward, AdamW. 4096 tokens make every op use
// more cores than sub-device 0 holds, so an op that ignored ttml's placement would be refused by the checker. The
// second block and the second step launch every program again from the program cache.
StepResult llama_steps(bool split) {
    auto* device = &autograd::ctx().get_device();
    if (split) {
        autograd::ctx().load_sub_devices(core::split_last_columns(*device, kCollectiveColumns));
    }
    autograd::ctx().set_seed(42);
    models::llama::LlamaConfig config;
    config.num_heads = 8U;
    config.num_groups = 2U;
    config.embedding_dim = 512U;
    config.num_blocks = 2U;
    config.vocab_size = 1024U;
    config.max_sequence_length = 512U;
    config.weight_tying = models::llama::WeightTyingType::Disabled;
    auto model = models::llama::create(config);
    optimizers::AdamW optimizer(model->parameters(), optimizers::AdamWConfig{});

    constexpr uint32_t kBatch = 8U;
    constexpr uint32_t kSequence = 512U;
    std::vector<uint32_t> tokens(kBatch * kSequence);
    std::vector<uint32_t> targets(kBatch * kSequence);
    std::mt19937 rng(7);
    std::uniform_int_distribution<uint32_t> token(0U, config.vocab_size - 1U);
    std::generate(tokens.begin(), tokens.end(), [&] { return token(rng); });
    std::generate(targets.begin(), targets.end(), [&] { return token(rng); });
    auto x = autograd::create_tensor(core::from_vector<uint32_t, ttnn::DataType::UINT32>(
        tokens, ttnn::Shape({kBatch, 1, 1, kSequence}), device, ttnn::Layout::ROW_MAJOR));
    auto y = autograd::create_tensor(core::from_vector<uint32_t, ttnn::DataType::UINT32>(
        targets, ttnn::Shape({kBatch, kSequence}), device, ttnn::Layout::ROW_MAJOR));

    StepResult result;
    for (int step = 0; step < 2; ++step) {
        optimizer.zero_grad();
        auto loss = ops::cross_entropy_loss((*model)(x, std::nullopt), y);
        result.losses.push_back(core::to_vector(loss->get_value()).front());
        loss->backward();
        if (step == 1) {
            for (const auto& [name, parameter] : model->parameters()) {
                result.grads[name] = core::to_vector(parameter->get_grad());
            }
        }
        optimizer.step();
        autograd::ctx().reset_graph();
    }
    for (const auto& [name, parameter] : model->parameters()) {
        result.params[name] = core::to_vector(parameter->get_value());
    }
    if (split) {
        autograd::ctx().unload_sub_devices();
    }
    return result;
}

}  // namespace

class SubDeviceLlamaTest : public ::testing::Test {
protected:
    void SetUp() override {
        autograd::ctx().open_device();
    }

    void TearDown() override {
        autograd::ctx().close_device();
    }
};

namespace {

// Each tensor of `actual` is within `tolerance` of the largest magnitude in the same tensor of `expected`.
void expect_close(
    const std::map<std::string, std::vector<float>>& expected,
    const std::map<std::string, std::vector<float>>& actual,
    float tolerance) {
    ASSERT_EQ(actual.size(), expected.size());
    for (const auto& [name, values] : expected) {
        const auto& other = actual.at(name);
        ASSERT_EQ(other.size(), values.size()) << name;
        float scale = 0.0F;
        float diff = 0.0F;
        for (size_t i = 0; i < values.size(); ++i) {
            scale = std::max(scale, std::abs(values[i]));
            diff = std::max(diff, std::abs(values[i] - other[i]));
        }
        EXPECT_LE(diff, tolerance * scale + 1e-6F) << name << ": max difference " << diff << " of max " << scale;
    }
}

}  // namespace

TEST_F(SubDeviceLlamaTest, TrainingStepsOnTheComputeSubDeviceMatchTheWholeGrid) {
    const auto whole = llama_steps(/* split */ false);
    const auto split = llama_steps(/* split */ true);
    // Fewer cores can change how some reductions split their work, so allow bf16 rounding, not garbage.
    ASSERT_EQ(split.losses.size(), whole.losses.size());
    for (size_t step = 0; step < whole.losses.size(); ++step) {
        EXPECT_NEAR(split.losses[step], whole.losses[step], 1e-2F * std::abs(whole.losses[step])) << "step " << step;
    }
    expect_close(whole.grads, split.grads, 0.03F);
    expect_close(whole.params, split.params, 0.01F);
}
