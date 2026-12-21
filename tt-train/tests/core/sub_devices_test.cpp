// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/sub_devices.hpp"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <any>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/kernel_cores.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <type_traits>
#include <utility>
#include <vector>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/views/xview.hpp>

#include "autograd/auto_context.hpp"
#include "core/device_footprint.hpp"
#include "core/tt_tensor_utils.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/command_list.hpp"
#include "ttnn/core.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/events.hpp"
#include "ttnn/graph/graph_processor.hpp"
#include "ttnn/operations/ccl/all_gather/all_gather.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/trace.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace ttml;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::SubDeviceId;

namespace {

// The tests split off the last two Tensix columns as sub-device 1. Sub-device 0 has the rest, starting at core (0, 0),
// so current_grid_size works on it.
constexpr uint32_t kLastColumns = 2U;

// The cores of sub-devices 0 and 1 in a split of kLastColumns.
std::vector<CoreRangeSet> split_off_last_columns(const ttnn::distributed::MeshDevice& device) {
    const CoreCoord grid = device.compute_with_storage_grid_size();
    const std::size_t first = grid.x - kLastColumns;
    return {
        CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {first - 1, grid.y - 1})),
        CoreRangeSet(tt::tt_metal::CoreRange({first, 0}, {grid.x - 1, grid.y - 1}))};
}

// The message `fn` throws, or "" if it doesn't throw. For errors on other threads and in TearDown.
std::string thrown_message(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

// Matches a callable that throws a std::runtime_error, as TT_FATAL does, with `text` in its message.
auto throws_with(const std::string& text) {
    return ThrowsMessage<std::runtime_error>(HasSubstr(text));
}

// placed_* ops run on the calling thread's sub-device.
ttnn::Tensor placed_add(const ttnn::Tensor& a, const ttnn::Tensor& b) {
    return ttnn::add(
        a, b, std::nullopt, std::nullopt, std::nullopt, {}, {}, {}, std::nullopt, core::current_cores(*a.device()));
}

ttnn::Tensor placed_add_into(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& output) {
    return ttnn::add(
        a, b, std::nullopt, std::nullopt, output, {}, {}, {}, std::nullopt, core::current_cores(*a.device()));
}

// The result is in interleaved L1, which spans every Tensix core.
ttnn::Tensor placed_add_to_l1(const ttnn::Tensor& a, const ttnn::Tensor& b) {
    return ttnn::add(
        a,
        b,
        std::nullopt,
        ttnn::L1_MEMORY_CONFIG,
        std::nullopt,
        {},
        {},
        {},
        std::nullopt,
        core::current_cores(*a.device()));
}

// The sub-device must be a rectangle starting at core (0, 0).
ttnn::Tensor placed_matmul(const ttnn::Tensor& a, const ttnn::Tensor& b) {
    const CoreCoord grid = core::current_grid_size(*a.device());
    return ttnn::matmul(
        a,
        b,
        /* transpose_a */ false,
        /* transpose_b */ false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        ttnn::CoreGrid(grid.x, grid.y));
}

// Both devices' pieces of `x` on a 1x2 mesh, joined along the last dimension.
ttnn::Tensor placed_gather(const ttnn::Tensor& x) {
    const auto& device = *x.device();
    return ttnn::all_gather(
        x,
        3,
        /* cluster_axis */ 1U,
        std::nullopt,
        std::nullopt,
        core::current_sub_device(device),
        core::current_cores(device));
}

// Each device's piece of `tensor`.
std::vector<xt::xarray<float>> pieces(const ttnn::Tensor& tensor) {
    return core::to_xtensor<float>(tensor, core::IdentityComposer{});
}

uint32_t address(const ttnn::Tensor& tensor) {
    return tensor.buffer()->address();
}

std::size_t split_waits() {
    return autograd::ctx().get_sub_device_split()->waits();
}

// Unlike add, relu can be recorded into a command list.
ttnn::Tensor placed_relu(const ttnn::Tensor& a) {
    return ttnn::relu(a, std::nullopt, std::nullopt, core::current_cores(*a.device()));
}

// core::from_vector, tilized on the calling thread's sub-device. from_vector's own tilize takes no cores, and the
// ROW_MAJOR upload runs no program.
ttnn::Tensor placed_from_vector(
    const std::vector<float>& values, const ttnn::Shape& shape, ttnn::distributed::MeshDevice* device) {
    const auto row_major = core::from_vector(values, shape, device, ttnn::Layout::ROW_MAJOR);
    return ttnn::tilize_with_zero_padding(
        row_major, std::nullopt, std::nullopt, /* use_multicore */ true, core::current_cores(*device));
}

// Small whole numbers, which the sums below keep exact in bfloat16.
std::vector<float> counting(std::size_t size) {
    std::vector<float> values(size);
    for (std::size_t i = 0; i < size; ++i) {
        values[i] = static_cast<float>(i % 8U);
    }
    return values;
}

std::vector<float> scaled(const std::vector<float>& values, float factor) {
    std::vector<float> result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = factor * values[i];
    }
    return result;
}

// 2 * (values + steps): a chain of `steps` additions of one, then the result added to itself.
std::vector<float> chained(const std::vector<float>& values, int steps) {
    std::vector<float> result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = 2.0F * (values[i] + static_cast<float>(steps));
    }
    return result;
}

// `start` plus `steps` additions of `addend`, each a placed_add on `sub_device`. The chain keeps that sub-device busy
// for a while after it is enqueued.
ttnn::Tensor add_chain(SubDeviceId sub_device, const ttnn::Tensor& start, const ttnn::Tensor& addend, int steps) {
    core::SubDeviceScope scope(sub_device);
    ttnn::Tensor sum = start;
    for (int step = 0; step < steps; ++step) {
        sum = placed_add(sum, addend);
    }
    return sum;
}

// Keeps a `Processor` on this thread's graph processors while the recorder lives.
template <typename Processor>
class Recorder {
public:
    Recorder() {
        tt::tt_metal::GraphTracker::instance().push_processor(m_processor);
    }
    ~Recorder() {
        tt::tt_metal::GraphTracker::instance().pop_processor();
    }
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;
    Recorder(Recorder&&) = delete;
    Recorder& operator=(Recorder&&) = delete;

    const Processor* operator->() const {
        return m_processor.get();
    }

private:
    std::shared_ptr<Processor> m_processor = std::make_shared<Processor>();
};

// Each device operation's name and its tensors' addresses, in the order TTNN lists them.
struct OperationTensors final : tt::tt_metal::IGraphProcessor {
    bool is_capture_processor() const override {
        return false;
    }
    void track_function_start(std::string_view name, std::span<tt::tt_metal::TrackedArgument> arguments) override {
        using Tensors = std::vector<std::reference_wrapper<const ttnn::Tensor>>;
        const auto* tensors =
            arguments.size() == 2U ? std::any_cast<std::reference_wrapper<Tensors>>(&arguments[1].value) : nullptr;
        if (tensors == nullptr) {
            return;
        }
        std::vector<uint32_t> operation;
        for (const auto& tensor : tensors->get()) {
            operation.push_back(tensor.get().buffer()->address());
        }
        addresses.push_back(std::move(operation));
        names.emplace_back(name);
    }
    std::vector<std::vector<uint32_t>> addresses;
    std::vector<std::string> names;
};

// The kernel cores of each program TTNN launches.
struct KernelCores final : tt::tt_metal::IGraphProcessor {
    bool is_capture_processor() const override {
        return false;
    }
    void track_program(tt::tt_metal::Program* program, const tt::tt_metal::IDevice* /*device*/) override {
        cores.push_back(tt::tt_metal::experimental::GetKernelCores(*program));
    }
    std::vector<CoreRangeSet> cores;
};

}  // namespace

TEST(SubDeviceScopeTest, ScopesNeedASplitAndSplitsNeedADevice) {
    autograd::ctx().close_device();
    EXPECT_THAT([] { core::SubDeviceScope scope(SubDeviceId{1}); }, throws_with("needs a loaded split"));
    EXPECT_THAT([] { autograd::ctx().load_sub_devices({}); }, throws_with("load_sub_devices needs an open device"));
}

// A suite's tests share one device with `CommandQueues` command queues. Unloading the split gives the device back
// whole, so each test ends by unloading it. A test that leaves the device split fails, and the next test gets a fresh
// device.
template <std::size_t CommandQueues>
class SharedDeviceTest : public test_utils::BasicDeviceSuiteTest<CommandQueues> {
protected:
    using Suite = test_utils::BasicDeviceSuiteTest<CommandQueues>;

    void SetUp() override {
        m_device = &autograd::ctx().get_device();
        m_cores = split_off_last_columns(*m_device);
    }

    void TearDown() override {
        std::string left = thrown_message([] { autograd::ctx().unload_sub_devices(); });
        // Not m_device: the test may have closed it and opened another.
        const auto& device = autograd::ctx().get_device();
        if (left.empty() && device.get_active_sub_device_manager_id() != device.get_default_sub_device_manager_id()) {
            left = "another sub-device manager is loaded";
        }
        if (!left.empty()) {
            ADD_FAILURE() << "The test left the device split, so the next test gets a fresh device: " << left;
            autograd::ctx().close_device();
            Suite::open_device();
        }
    }

    ttnn::distributed::MeshDevice* m_device = nullptr;
    std::vector<CoreRangeSet> m_cores;
};

class SubDeviceSplitTest : public SharedDeviceTest<1> {
protected:
    void SetUp() override {
        SharedDeviceTest::SetUp();
        autograd::ctx().load_sub_devices(m_cores);
    }
};

TEST_F(SubDeviceSplitTest, ScopesChooseThisThreadsSubDevice) {
    const CoreCoord grid = m_device->compute_with_storage_grid_size();
    EXPECT_EQ(core::current_sub_device(*m_device), SubDeviceId{0});
    EXPECT_EQ(core::current_cores(*m_device), m_cores[0]);
    EXPECT_EQ(core::current_grid_size(*m_device), CoreCoord(grid.x - kLastColumns, grid.y));
    {
        core::SubDeviceScope last_columns(SubDeviceId{1});
        EXPECT_EQ(core::current_sub_device(*m_device), SubDeviceId{1});
        EXPECT_EQ(core::current_cores(*m_device), m_cores[1]);
        // The last columns don't start at core (0, 0).
        EXPECT_THAT(
            [&] { (void)core::current_grid_size(*m_device); }, throws_with("a rectangle starting at core (0, 0)"));
        {
            core::SubDeviceScope first_columns(SubDeviceId{0});
            EXPECT_EQ(core::current_cores(*m_device), m_cores[0]);
        }
        EXPECT_EQ(core::current_cores(*m_device), m_cores[1]);
    }
    EXPECT_EQ(core::current_sub_device(*m_device), SubDeviceId{0});
    EXPECT_THAT([] { core::SubDeviceScope scope(SubDeviceId{2}); }, throws_with("The split has no sub-device 2"));
}

TEST_F(SubDeviceSplitTest, ScopesCloseInnermostFirst) {
    const ttnn::Shape shape({1, 1, 32, 32});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    auto outer = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    auto inner = std::make_unique<core::SubDeviceScope>(SubDeviceId{0});
    EXPECT_THAT(
        [&] { outer->close(); },
        throws_with("a scope for sub-device 1 closed while a scope for sub-device 0, opened after it, was still open"));
    // The split refuses work and new scopes until it is unloaded.
    EXPECT_THAT([&] { (void)placed_add(a, a); }, throws_with("The sub-device split failed"));
    EXPECT_THAT([] { core::SubDeviceScope scope(SubDeviceId{1}); }, throws_with("The sub-device split failed"));
    inner.reset();
    outer.reset();
    autograd::ctx().unload_sub_devices();
    autograd::ctx().load_sub_devices(m_cores);
    EXPECT_NO_THROW((void)placed_add(a, a));
}

TEST_F(SubDeviceSplitTest, AScopeDestroyedOutOfOrderFailsTheSplitWithoutThrowing) {
    auto outer = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    auto inner = std::make_unique<core::SubDeviceScope>(SubDeviceId{0});
    EXPECT_NO_THROW(outer.reset());
    EXPECT_THAT(
        [] { core::SubDeviceScope scope(SubDeviceId{1}); },
        throws_with("a scope for sub-device 1 closed while a scope for sub-device 0"));
    inner.reset();
}

TEST_F(SubDeviceSplitTest, AnOpOffItsSubDeviceIsRefused) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        // Given no cores, binary ops run on the first sub-device, not this one.
        EXPECT_THAT(
            [&] { (void)ttnn::add(a, a); },
            ThrowsMessage<std::runtime_error>(
                ::testing::AllOf(HasSubstr("BinaryNg"), HasSubstr("outside sub-device 1"))));
    }
    // A refused program is never enqueued, so the device keeps working.
    EXPECT_EQ(core::to_vector(placed_add(a, a)), scaled(values, 2.0F));
}

TEST_F(SubDeviceSplitTest, AnOpOnTheWholeGridIsRefused) {
    // With more tiles than sub-device 0 has cores, a typecast given no cores spreads over the whole grid.
    const ttnn::Shape shape({1, 1, 1024, 1024});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    EXPECT_THAT(
        [&] { (void)ttnn::typecast(a, ttnn::DataType::FLOAT32); },
        ThrowsMessage<std::runtime_error>(::testing::AllOf(HasSubstr("Typecast"), HasSubstr("outside sub-device 0"))));
    const auto placed =
        ttnn::typecast(a, ttnn::DataType::FLOAT32, std::nullopt, std::nullopt, core::current_cores(*m_device));
    EXPECT_EQ(placed.dtype(), ttnn::DataType::FLOAT32);
}

TEST_F(SubDeviceSplitTest, AGraphCaptureThatBlocksDispatchStillChecks) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    core::SubDeviceScope scope(SubDeviceId{1});
    ttnn::graph::ScopedGraphCapture capture(ttnn::graph::GraphProcessor::RunMode::NO_DISPATCH);
    EXPECT_THAT([&] { (void)ttnn::add(a, a); }, throws_with("outside sub-device 1"));
    EXPECT_NO_THROW((void)placed_add(a, a));
}

// The split tells inputs from outputs by their place in the list TTNN tracks: inputs first, absent ones left out.
TEST_F(SubDeviceSplitTest, OperationsListTheirTensorsInputsFirst) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    const auto b = placed_from_vector(counting(shape.volume()), shape, m_device);
    const auto bias = placed_from_vector(counting(64), ttnn::Shape({1, 1, 1, 64}), m_device);
    const auto out = placed_add(a, b);
    const auto product = placed_matmul(a, b);
    const CoreCoord grid = core::current_grid_size(*m_device);
    const auto placed_linear = [&](const std::optional<const ttnn::Tensor>& bias, const ttnn::Tensor& output) {
        return ttnn::linear(
            a,
            b,
            bias,
            /* transpose_a */ false,
            /* transpose_b */ false,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            ttnn::CoreGrid(grid.x, grid.y),
            std::nullopt,
            output);
    };
    Recorder<OperationTensors> recorder;
    (void)placed_add(a, b);
    (void)placed_add_into(a, b, out);
    (void)ttnn::add(a, 2.0F, std::nullopt, std::nullopt, std::nullopt, {}, {}, {}, std::nullopt, m_cores[0]);
    (void)placed_matmul(a, b);
    (void)placed_linear(std::nullopt, product);
    (void)placed_linear(bias, product);
    const std::vector<std::vector<uint32_t>> expected{
        {address(a), address(b)},
        {address(a), address(b), address(out)},
        {address(a)},
        {address(a), address(b)},
        {address(a), address(b), address(product)},
        {address(a), address(b), address(bias), address(product)},
    };
    EXPECT_EQ(recorder->addresses, expected);
    ASSERT_EQ(recorder->names.size(), expected.size());
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_THAT(recorder->names[i], HasSubstr("BinaryNg")) << "operation " << i;
    }
    for (std::size_t i = 3; i < expected.size(); ++i) {
        EXPECT_THAT(recorder->names[i], HasSubstr("Matmul")) << "operation " << i;
    }
}

// Counts the split's waits for a few patterns of work. Each test starts with nothing pending.
class SubDeviceOrderTest : public SubDeviceSplitTest {
protected:
    void SetUp() override {
        SubDeviceSplitTest::SetUp();
        m_x = placed_from_vector(counting(m_shape.volume()), m_shape, m_device);
        m_y = placed_from_vector(scaled(counting(m_shape.volume()), 2.0F), m_shape, m_device);
        // Warm the program cache. A program's first launch uploads its binary with a host transfer, which waits for
        // every sub-device.
        (void)placed_add(m_x, m_y);
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            (void)placed_add(m_x, m_y);
        }
        autograd::ctx().get_sub_device_split()->synchronize();
        m_waits = split_waits();
    }

    // The waits since the test started.
    [[nodiscard]] std::size_t waits() const {
        return split_waits() - m_waits;
    }

    ttnn::Shape m_shape{1, 1, 64, 64};
    ttnn::Tensor m_x;
    ttnn::Tensor m_y;
    std::size_t m_waits = 0;
};

TEST_F(SubDeviceOrderTest, IndependentWorkDoesntWait) {
    std::vector<ttnn::Tensor> outputs;
    for (int step = 0; step < 3; ++step) {
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            outputs.push_back(placed_add(m_x, m_x));
        }
        outputs.push_back(placed_add(m_y, m_y));
    }
    EXPECT_EQ(waits(), 0U);
}

TEST_F(SubDeviceOrderTest, BothSubDevicesMayReadATensorAtOnce) {
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_add(m_x, m_y);
    }
    const auto on_first_columns = placed_add(m_x, m_x);
    EXPECT_EQ(waits(), 0U);
}

TEST_F(SubDeviceOrderTest, AReadOfWhatTheOtherSubDeviceWritesWaits) {
    ttnn::Tensor written;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        written = placed_add(m_x, m_y);
    }
    const auto read = placed_add(written, m_y);
    EXPECT_EQ(waits(), 1U);
    EXPECT_EQ(core::to_vector(read), scaled(counting(m_shape.volume()), 5.0F));
}

TEST_F(SubDeviceOrderTest, AWriteToWhatTheOtherSubDeviceReadsWaits) {
    const auto target = placed_add(m_x, m_y);
    autograd::ctx().get_sub_device_split()->synchronize();
    const auto base = split_waits();
    ttnn::Tensor read;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        read = placed_add(target, m_y);
    }
    (void)placed_add_into(m_x, m_x, target);
    EXPECT_EQ(split_waits() - base, 1U);
    EXPECT_EQ(core::to_vector(read), scaled(counting(m_shape.volume()), 5.0F));
    EXPECT_EQ(core::to_vector(target), scaled(counting(m_shape.volume()), 2.0F));
}

TEST_F(SubDeviceOrderTest, AWriteToWhatTheOtherSubDeviceWritesWaits) {
    const auto target = placed_add(m_x, m_y);
    autograd::ctx().get_sub_device_split()->synchronize();
    const auto base = split_waits();
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        (void)placed_add_into(m_y, m_y, target);
    }
    (void)placed_add_into(m_x, m_x, target);
    EXPECT_EQ(split_waits() - base, 1U);
    EXPECT_EQ(core::to_vector(target), scaled(counting(m_shape.volume()), 2.0F));
}

TEST_F(SubDeviceOrderTest, MemoryFreedWhileTheOtherSubDeviceReadsItWaits) {
    auto read = placed_add(m_x, m_y);
    autograd::ctx().get_sub_device_split()->synchronize();
    const auto base = split_waits();
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_add(read, m_x);
    }
    const auto address = read.mesh_buffer().address();
    read.deallocate();
    // The allocator hands the freed memory out again at once, while the last columns may still be reading it.
    const auto reused = placed_add(m_x, m_x);
    ASSERT_EQ(reused.mesh_buffer().address(), address) << "The allocator didn't hand the freed memory out again.";
    EXPECT_EQ(split_waits() - base, 1U);
}

TEST_F(SubDeviceOrderTest, AnOpWithoutAKnownFootprintWaitsBothWays) {
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_add(m_x, m_x);
    }
    const auto cast =
        ttnn::typecast(m_y, ttnn::DataType::FLOAT32, std::nullopt, std::nullopt, core::current_cores(*m_device));
    EXPECT_EQ(waits(), 1U);
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_add(m_x, m_x);
    }
    EXPECT_EQ(waits(), 2U);
}

TEST_F(SubDeviceOrderTest, AnL1TensorReachesEverySubDevice) {
    // Interleaved L1 spans every core, the other sub-device's included.
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_add(m_x, m_x);
    }
    const auto in_l1 = placed_add_to_l1(m_y, m_y);
    EXPECT_EQ(waits(), 1U);
}

TEST_F(SubDeviceOrderTest, ARefusedOpLeavesTheOrderAlone) {
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_add(m_x, m_x);
        // Given no cores, add runs on the first sub-device. If the split had recorded this refused read of m_y, the
        // write to m_y below would wait.
        EXPECT_THAT([&] { (void)ttnn::add(m_y, m_y); }, throws_with("outside sub-device 1"));
    }
    (void)placed_add_into(m_x, m_x, m_y);
    EXPECT_EQ(waits(), 0U);
}

TEST_F(SubDeviceOrderTest, WhereWithAScalarReadsBothTensors) {
    // Unlike other binary ops given a scalar, `where` reads two tensors.
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        using ttnn::operations::binary::BinaryOpType;
        on_last_columns = ttnn::operations::binary::where_operation_with_scalar<BinaryOpType::WHERE_TST>(
            m_x, m_y, 1.0F, std::nullopt, std::nullopt, core::current_cores(*m_device), std::nullopt);
    }
    const auto on_first_columns = placed_add(m_y, m_y);
    EXPECT_EQ(waits(), 0U);
}

// Any core sets make a split, and a program waits only for the sub-devices it conflicts with. Here three sub-devices
// are rows of the grid.
TEST_F(SubDeviceSplitTest, ASplitOfRowsWaitsOnlyForTheSubDevicesAnOpConflictsWith) {
    autograd::ctx().unload_sub_devices();
    const CoreCoord grid = m_device->compute_with_storage_grid_size();
    const auto rows = [&](std::size_t first, std::size_t last) {
        return CoreRangeSet(tt::tt_metal::CoreRange({0, first}, {grid.x - 1, last}));
    };
    autograd::ctx().load_sub_devices({rows(0, grid.y - 3), rows(grid.y - 2, grid.y - 2), rows(grid.y - 1, grid.y - 1)});
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    constexpr int kSteps = 8;
    std::size_t waits = 0;
    // Only the second run counts its waits: a program's first launch waits for every sub-device.
    for (int run = 0; run < 2; ++run) {
        const auto x = placed_from_vector(values, shape, m_device);
        const auto one = placed_from_vector(std::vector<float>(values.size(), 1.0F), shape, m_device);
        autograd::ctx().get_sub_device_split()->synchronize();
        const std::size_t before = split_waits();
        ttnn::Tensor doubled;
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            doubled = placed_add(x, x);
        }
        const ttnn::Tensor chain = add_chain(SubDeviceId{2}, one, one, kSteps);
        // Reads what sub-device 2 wrote, so it waits for sub-device 2 but not for sub-device 1.
        const auto read = placed_add(chain, one);
        // Writes what sub-device 1 reads, so it waits for sub-device 1.
        (void)placed_add_into(one, one, x);
        waits = split_waits() - before;
        EXPECT_EQ(core::to_vector(doubled), scaled(values, 2.0F));
        EXPECT_EQ(core::to_vector(read), std::vector<float>(values.size(), static_cast<float>(kSteps + 2)));
    }
    EXPECT_EQ(waits, 2U);
}

// Read after write: an op on one sub-device reads the result of a chain of adds on the other, enqueued while the chain
// still runs. Only the split's wait makes it see the final values. The first attempt doesn't count: first launches
// wait for every sub-device anyway.
TEST_F(SubDeviceSplitTest, AnOpReadsWhatTheOtherSubDeviceWrote) {
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    const auto x = placed_from_vector(values, shape, m_device);
    const auto one = placed_from_vector(std::vector<float>(shape.volume(), 1.0F), shape, m_device);
    constexpr int kSteps = 6;
    for (const SubDeviceId writer : {SubDeviceId{1}, SubDeviceId{0}}) {
        const SubDeviceId reader{static_cast<uint8_t>(1U - *writer)};
        for (int attempt = 0; attempt < 3; ++attempt) {
            const ttnn::Tensor y = add_chain(writer, x, one, kSteps);
            core::SubDeviceScope scope(reader);
            const auto waits_before = split_waits();
            const auto read = placed_add(y, y);
            EXPECT_EQ(split_waits() - waits_before, 1U);
            ASSERT_EQ(core::to_vector(read), chained(values, kSteps))
                << "written on sub-device " << *writer << ", attempt " << attempt;
        }
    }
}

// Write after read: a chain on the last columns reads `b`, which is freed as soon as the chain is enqueued. The
// allocator hands b's memory to the next output, so the op writing it must wait for the chain. As above, the first
// attempt doesn't count.
TEST_F(SubDeviceSplitTest, MemoryIsReusedOnlyAfterTheOtherSubDeviceReadIt) {
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    constexpr int kSteps = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
        auto b = placed_from_vector(values, shape, m_device);
        // placed_from_vector freed b's ROW_MAJOR copy, which sat below b. Filling that hole makes b's memory the first
        // free block once b is freed.
        const auto plug = core::from_vector(values, shape, m_device, ttnn::Layout::ROW_MAJOR);
        const auto x = placed_from_vector(values, shape, m_device);
        const ttnn::Tensor c = add_chain(SubDeviceId{1}, x, b, kSteps);
        const auto b_address = b.mesh_buffer().address();
        b.deallocate();
        const auto waits_before = split_waits();
        const auto d = placed_add(x, x);
        ASSERT_EQ(d.mesh_buffer().address(), b_address) << "The allocator didn't hand b's memory out again.";
        EXPECT_EQ(split_waits() - waits_before, 1U);
        ASSERT_EQ(core::to_vector(c), scaled(values, kSteps + 1.0F)) << "attempt " << attempt;
        ASSERT_EQ(core::to_vector(d), scaled(values, 2.0F)) << "attempt " << attempt;
    }
}

TEST_F(SubDeviceSplitTest, AStallGroupNarrowedToOneSubDeviceIsRefused) {
    // Host transfers would no longer wait for the other sub-device.
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);
    for (const std::vector<SubDeviceId>& narrowed :
         {std::vector{SubDeviceId{0}}, std::vector{SubDeviceId{0}, SubDeviceId{0}}}) {
        m_device->set_sub_device_stall_group(narrowed);
        EXPECT_THAT([&] { (void)placed_add(a, a); }, throws_with("stall group"));
        m_device->reset_sub_device_stall_group();
    }
    EXPECT_EQ(core::to_vector(placed_add(a, a)), scaled(values, 2.0F));
}

// With the stall group narrowed, a plain Synchronize would skip the last columns, and the split would forget their
// chain while it still reads b.
TEST_F(SubDeviceSplitTest, SynchronizeWaitsForEverySubDevice) {
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    constexpr int kSteps = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const auto b = placed_from_vector(values, shape, m_device);
        const auto x = placed_from_vector(values, shape, m_device);
        const ttnn::Tensor c = add_chain(SubDeviceId{1}, x, b, kSteps);
        m_device->set_sub_device_stall_group(std::vector{SubDeviceId{0}});
        autograd::ctx().get_sub_device_split()->synchronize();
        m_device->reset_sub_device_stall_group();
        (void)placed_add_into(x, x, b);
        ASSERT_EQ(core::to_vector(c), scaled(values, kSteps + 1.0F)) << "attempt " << attempt;
    }
}

TEST_F(SubDeviceSplitTest, LosingTheGraphProcessorIsReported) {
    // GraphTracker::clear removes the split's processor, which is at the bottom, along with the rest. The next split
    // puts it back.
    auto& tracker = tt::tt_metal::GraphTracker::instance();
    const std::vector<std::shared_ptr<tt::tt_metal::IGraphProcessor>> others(
        std::next(tracker.get_processors().begin()), tracker.get_processors().end());
    tracker.clear();
    for (const auto& processor : others) {
        tracker.push_processor(processor);
    }
    EXPECT_THAT([&] { (void)core::current_cores(*m_device); }, throws_with("graph processor is gone"));
    EXPECT_THAT([] { core::SubDeviceScope scope(SubDeviceId{1}); }, throws_with("graph processor is gone"));
}

TEST_F(SubDeviceSplitTest, APopAfterTheLoadLeavesTheSplitsProcessor) {
    // A processor stays on a thread once its first split installs it, so only a thread's first load can fall inside
    // someone else's push and pop. The processor goes below theirs, so their pop takes off their own.
    autograd::ctx().unload_sub_devices();
    std::string message;
    std::thread first_load([&] {
        message = thrown_message([&] {
            struct Passive final : tt::tt_metal::IGraphProcessor {
                bool is_capture_processor() const override {
                    return false;
                }
            };
            auto& tracker = tt::tt_metal::GraphTracker::instance();
            tracker.push_processor(std::make_shared<Passive>());
            autograd::ctx().load_sub_devices(m_cores);
            tracker.pop_processor();
            const std::string after_pop = thrown_message([&] { (void)core::current_cores(*m_device); });
            autograd::ctx().unload_sub_devices();
            if (!after_pop.empty()) {
                throw std::runtime_error(after_pop);
            }
        });
    });
    first_load.join();
    EXPECT_EQ(message, "");
}

TEST_F(SubDeviceSplitTest, OnlyTheLoadingThreadUsesTheSplit) {
    std::vector<std::string> messages;
    std::thread other([&] {
        messages.push_back(thrown_message([] { core::SubDeviceScope scope(SubDeviceId{1}); }));
        messages.push_back(thrown_message([&] { (void)core::current_cores(*m_device); }));
        messages.push_back(thrown_message([&] { (void)core::current_sub_device(*m_device); }));
        messages.push_back(thrown_message([&] { (void)core::current_grid_size(*m_device); }));
    });
    other.join();
    for (const auto& message : messages) {
        EXPECT_THAT(message, HasSubstr("Only the thread that loaded"));
    }
}

TEST_F(SubDeviceSplitTest, ASplitLoadedByAnotherThreadLeavesThisThreadsWorkAlone) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);
    autograd::ctx().unload_sub_devices();
    std::thread([&] { autograd::ctx().load_sub_devices(m_cores); }).join();
    // The new split belongs to the other thread, so this thread's work isn't checked, and an add given no cores runs.
    EXPECT_EQ(core::to_vector(ttnn::add(a, a)), scaled(values, 2.0F));
    EXPECT_THAT([&] { (void)core::current_cores(*m_device); }, throws_with("Only the thread that loaded"));
    // New threads can't use the split either, even when they get the exited loader's thread id.
    for (int i = 0; i < 4; ++i) {
        std::string message;
        std::thread([&] { message = thrown_message([&] { (void)core::current_cores(*m_device); }); }).join();
        EXPECT_THAT(message, HasSubstr("Only the thread that loaded")) << "thread " << i;
    }
    autograd::ctx().unload_sub_devices();
}

TEST_F(SubDeviceSplitTest, CapturesAreRefused) {
    // Replays aren't checked, so nothing would order them.
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    {
        ttnn::command_list::CommandListBuilder builder(*m_device);
        const auto recording = builder.record_scope();
        EXPECT_THAT([&] { (void)placed_relu(a); }, throws_with("trace or command list"));
    }
    const auto trace = ttnn::operations::trace::begin_trace_capture(m_device, ttnn::QueueId(0));
    EXPECT_THAT([&] { (void)placed_relu(a); }, throws_with("trace or command list"));
    ttnn::operations::trace::end_trace_capture(m_device, trace, ttnn::QueueId(0));
    ttnn::operations::trace::release_trace(m_device, trace);
}

TEST_F(SubDeviceSplitTest, ASplitOfOneSubDeviceCanBeCaptured) {
    // With a single sub-device, Metal keeps replays in order itself.
    autograd::ctx().unload_sub_devices();
    autograd::ctx().load_sub_devices({m_cores[0]});
    const ttnn::Shape shape({1, 1, 64, 64});
    std::vector<float> values = counting(shape.volume());
    for (auto& value : values) {
        value -= 4.0F;
    }
    const auto a = placed_from_vector(values, shape, m_device);
    ttnn::command_list::CommandListBuilder builder(*m_device);
    ttnn::Tensor output;
    {
        const auto recording = builder.record_scope();
        output = placed_relu(a);
    }
    builder.build(ttnn::QueueId(0)).enqueue(/* blocking */ true);
    std::vector<float> expected(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        expected[i] = std::max(values[i], 0.0F);
    }
    EXPECT_EQ(core::to_vector(output), expected);
}

TEST_F(SubDeviceSplitTest, LoadingAndUnloadingClearTheProgramCache) {
    // Some ops read the loaded sub-devices without putting them in their program cache keys.
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    (void)placed_add(a, a);
    EXPECT_GT(m_device->get_program_cache().num_entries(), 0U);
    autograd::ctx().unload_sub_devices();
    EXPECT_EQ(m_device->get_program_cache().num_entries(), 0U);
    (void)ttnn::add(a, a);
    EXPECT_GT(m_device->get_program_cache().num_entries(), 0U);
    autograd::ctx().load_sub_devices(m_cores);
    EXPECT_EQ(m_device->get_program_cache().num_entries(), 0U);
}

TEST_F(SubDeviceSplitTest, UnloadGivesTheWholeGridBack) {
    const ttnn::Shape shape({1, 1, 1024, 1024});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);
    (void)ttnn::add(a, a);  // on the first sub-device's cores
    autograd::ctx().unload_sub_devices();
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_EQ(core::current_cores(*m_device), std::nullopt);
    EXPECT_EQ(core::current_sub_device(*m_device), std::nullopt);
    EXPECT_EQ(core::current_grid_size(*m_device), m_device->compute_with_storage_grid_size());
    EXPECT_EQ(m_device->num_sub_devices(), 1U);
    Recorder<KernelCores> recorder;
    EXPECT_EQ(core::to_vector(ttnn::add(a, a)), scaled(values, 2.0F));
    ASSERT_EQ(recorder->cores.size(), 1U);
    EXPECT_TRUE(recorder->cores[0].intersects(m_cores[1])) << recorder->cores[0].str();
}

TEST_F(SubDeviceSplitTest, ScopesCloseBeforeTheSplitUnloads) {
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        EXPECT_THAT([] { autograd::ctx().unload_sub_devices(); }, throws_with("scopes that are still open"));
        EXPECT_EQ(core::current_sub_device(*m_device), SubDeviceId{1});
    }
    autograd::ctx().unload_sub_devices();
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
}

TEST_F(SubDeviceSplitTest, ClosingTheDeviceEndsTheSplitWithAScopeOpen) {
    auto scope = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    autograd::ctx().close_device();
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    // The scope outlived its split. It has no effect on the next split, and closing it leaves that split alone.
    autograd::ctx().open_device();
    auto& device = autograd::ctx().get_device();
    autograd::ctx().load_sub_devices(split_off_last_columns(device));
    EXPECT_EQ(core::current_sub_device(device), SubDeviceId{0});
    scope.reset();
    {
        core::SubDeviceScope fresh(SubDeviceId{1});
        EXPECT_EQ(core::current_sub_device(device), SubDeviceId{1});
    }
    autograd::ctx().unload_sub_devices();
}

TEST_F(SubDeviceSplitTest, AFailedLoadLeavesNoSplit) {
    EXPECT_THAT([] { autograd::ctx().load_sub_devices({}); }, throws_with("already loaded"));
    autograd::ctx().unload_sub_devices();
    EXPECT_THAT([] { autograd::ctx().load_sub_devices({}); }, throws_with("at least one sub-device"));
    EXPECT_THAT(
        [&] { autograd::ctx().load_sub_devices({m_cores[0], CoreRangeSet()}); },
        throws_with("Sub-device 1 of the split has no cores"));
    const CoreCoord grid = m_device->compute_with_storage_grid_size();
    const CoreRangeSet whole_grid(tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = core::from_vector(counting(shape.volume()), shape, m_device);
    (void)ttnn::add(a, a);
    // Metal refuses sub-devices that share cores. The load clears the program cache only once it has succeeded.
    EXPECT_THAT([&] { autograd::ctx().load_sub_devices({whole_grid, m_cores[1]}); }, throws_with("intersect"));
    EXPECT_GT(m_device->get_program_cache().num_entries(), 0U);
    // Several sub-devices must cover every core. Here the second-to-last column is in neither.
    const CoreRangeSet last_column(tt::tt_metal::CoreRange({grid.x - 1, 0}, {grid.x - 1, grid.y - 1}));
    EXPECT_THAT(
        [&] { autograd::ctx().load_sub_devices({m_cores[0], last_column}); }, throws_with("are in none of them"));
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_EQ(m_device->num_sub_devices(), 1U);
    // A single sub-device may leave cores out: Metal keeps its programs in order itself.
    autograd::ctx().load_sub_devices({m_cores[0]});
    autograd::ctx().unload_sub_devices();
    autograd::ctx().load_sub_devices(m_cores);
    EXPECT_EQ(m_device->num_sub_devices(), 2U);
}

// A split replaces the device's sub-device manager, so it loads only over the default one.
TEST_F(SubDeviceSplitTest, ASplitLoadsOnlyOverTheDefaultManager) {
    autograd::ctx().unload_sub_devices();
    const auto own = m_device->create_sub_device_manager({tt::tt_metal::SubDevice(std::array{m_cores[0]})}, 0);
    m_device->load_sub_device_manager(own);
    EXPECT_THAT([&] { autograd::ctx().load_sub_devices(m_cores); }, throws_with("Clear it before loading a split"));
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_EQ(m_device->get_active_sub_device_manager_id(), own);
    m_device->clear_loaded_sub_device_manager();
    m_device->remove_sub_device_manager(own);
}

// Only AutoContext makes and unloads splits, so none can outlive the device or end behind AutoContext's back.
static_assert(
    !std::is_constructible_v<core::SubDeviceSplit, ttnn::distributed::MeshDevice&, std::vector<CoreRangeSet>>);
template <typename Split>
constexpr bool can_unload = requires(Split& split) { split.unload(); };
static_assert(!can_unload<core::SubDeviceSplit>);

TEST_F(SubDeviceSplitTest, AManagerLoadedOverTheSplitsIsRefused) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    const auto other = m_device->create_sub_device_manager({tt::tt_metal::SubDevice(std::array{m_cores[0]})}, 0);
    m_device->load_sub_device_manager(other);
    // The split's sub-device ids now name the other manager's sub-devices.
    EXPECT_THAT(
        [&] { (void)ttnn::add(a, a, std::nullopt, std::nullopt, std::nullopt, {}, {}, {}, std::nullopt, m_cores[0]); },
        throws_with("loaded over the split's"));
    EXPECT_THAT([&] { (void)core::current_cores(*m_device); }, throws_with("loaded over the split's"));
    // Unloading the split leaves the other manager loaded: it isn't the split's.
    autograd::ctx().unload_sub_devices();
    EXPECT_EQ(m_device->get_active_sub_device_manager_id(), other);
    m_device->clear_loaded_sub_device_manager();
    m_device->remove_sub_device_manager(other);
}

TEST_F(SubDeviceSplitTest, AFailedUnloadKeepsTheSplit) {
    {
        // Metal doesn't change sub-device managers while a command list is being built.
        ttnn::command_list::CommandListBuilder builder(*m_device);
        EXPECT_THAT([] { autograd::ctx().unload_sub_devices(); }, throws_with("CommandListBuilder"));
        // Metal still has the split's sub-devices, so ttml keeps the split and its checks.
        EXPECT_NE(autograd::ctx().get_sub_device_split(), nullptr);
        EXPECT_EQ(core::current_sub_device(*m_device), SubDeviceId{0});
        EXPECT_EQ(m_device->num_sub_devices(), 2U);
    }
    autograd::ctx().unload_sub_devices();
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_EQ(m_device->num_sub_devices(), 1U);
}

TEST_F(SubDeviceSplitTest, AFailedSplitUnloadsWithScopesOpen) {
    auto outer = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    auto inner = std::make_unique<core::SubDeviceScope>(SubDeviceId{0});
    EXPECT_THROW(outer->close(), std::runtime_error);
    // The inner scope may never close, as when its owner is lost. The failed split runs no work, so it can go.
    autograd::ctx().unload_sub_devices();
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    autograd::ctx().load_sub_devices(m_cores);
    inner.reset();
    EXPECT_EQ(core::current_sub_device(*m_device), SubDeviceId{0});
}

TEST_F(SubDeviceSplitTest, TracesKeepASplitFromLoading) {
    // Loading clears the program cache, which frees the kernels a trace replays.
    autograd::ctx().unload_sub_devices();
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = core::from_vector(counting(shape.volume()), shape, m_device);
    (void)ttnn::relu(a);
    const auto trace = ttnn::operations::trace::begin_trace_capture(m_device, ttnn::QueueId(0));
    const auto traced = ttnn::relu(a);
    ttnn::operations::trace::end_trace_capture(m_device, trace, ttnn::QueueId(0));
    EXPECT_THAT([&] { autograd::ctx().load_sub_devices(m_cores); }, throws_with("traces or command lists"));
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_GT(m_device->get_program_cache().num_entries(), 0U);
    ttnn::operations::trace::release_trace(m_device, trace);
    autograd::ctx().load_sub_devices(m_cores);
    EXPECT_EQ(m_device->num_sub_devices(), 2U);
}

TEST_F(SubDeviceSplitTest, ASubmeshOfTheSplitDeviceIsRefused) {
    // Metal hands the chips' command queues between a mesh and its submeshes only when the mesh quiesces, which it
    // refuses while sub-devices are loaded. So the submesh's tensor is made before the split loads, and nothing may
    // reach the submesh until the split unloads.
    autograd::ctx().unload_sub_devices();
    const auto submesh = m_device->create_submesh(tt::tt_metal::distributed::MeshShape(1, 1));
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = core::from_vector(counting(shape.volume()), shape, submesh.get());
    m_device->quiesce_devices();
    // Metal can't quiesce under any loaded sub-device manager, so a split of one sub-device refuses it too.
    for (const auto& cores : {m_cores, std::vector{m_cores[0]}}) {
        autograd::ctx().load_sub_devices(cores);
        EXPECT_THAT([&] { (void)ttnn::add(a, a); }, throws_with("shares chips with the sub-device split's"))
            << cores.size() << " sub-devices";
        autograd::ctx().unload_sub_devices();
    }
    m_device->quiesce_devices();
}

TEST_F(SubDeviceSplitTest, AScopeClosedOnAnotherThreadFailsTheSplit) {
    // Only the loading thread can touch the split's scopes, so the scope stays open. The split fails, as when a scope
    // closes out of order, rather than running this thread's work where the scope said until the device closes.
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    auto scope = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    std::thread([&] { scope.reset(); }).join();
    EXPECT_THAT(
        [&] { (void)placed_add(a, a); }, throws_with("closed on a thread other than the one that loaded the split"));
    EXPECT_THAT([] { core::SubDeviceScope scope(SubDeviceId{1}); }, throws_with("closed on a thread other than"));
    autograd::ctx().unload_sub_devices();
    autograd::ctx().load_sub_devices(m_cores);
    EXPECT_EQ(core::current_sub_device(*m_device), SubDeviceId{0});
    EXPECT_NO_THROW((void)placed_add(a, a));
    // close(), unlike the destructor, throws.
    scope = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    std::string message;
    std::thread([&] { message = thrown_message([&] { scope->close(); }); }).join();
    EXPECT_THAT(message, HasSubstr("closed on a thread other than"));
}

TEST_F(SubDeviceSplitTest, ABufferCoversItsMemory) {
    const auto& grid = autograd::ctx().get_sub_device_split()->grid();
    const auto resources = [&](const ttnn::Tensor& tensor) {
        core::DeviceResources result;
        result.add_buffer(*tensor.buffer(), grid);
        return result;
    };
    const auto l1 = [](const CoreRangeSet& cores) {
        core::DeviceResources result;
        result.add_l1(cores);
        return result;
    };
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto spec = [&](const ttnn::MemoryConfig& memory) {
        return tt::tt_metal::TensorSpec(
            shape, tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, memory));
    };

    const auto in_dram = ttnn::create_device_tensor(spec(ttnn::DRAM_MEMORY_CONFIG), m_device);
    const auto also_in_dram = ttnn::create_device_tensor(spec(ttnn::DRAM_MEMORY_CONFIG), m_device);
    EXPECT_TRUE(resources(in_dram).intersects(resources(in_dram)));
    EXPECT_FALSE(resources(in_dram).intersects(resources(also_in_dram)));
    EXPECT_FALSE(resources(in_dram).intersects(l1(grid)));

    // Interleaved L1 spans every core.
    const auto interleaved = ttnn::create_device_tensor(spec(ttnn::L1_MEMORY_CONFIG), m_device);
    EXPECT_TRUE(resources(interleaved).intersects(l1(m_cores[0])));
    EXPECT_TRUE(resources(interleaved).intersects(l1(m_cores[1])));

    // Sharded L1 covers its shard grid, here two cores of sub-device 0.
    const CoreRangeSet two_cores(tt::tt_metal::CoreRange({0, 0}, {0, 1}));
    const ttnn::MemoryConfig height_sharded(
        ttnn::TensorMemoryLayout::HEIGHT_SHARDED, ttnn::BufferType::L1, tt::tt_metal::ShardSpec(two_cores, {32, 64}));
    const auto sharded = ttnn::create_device_tensor(spec(height_sharded), m_device);
    EXPECT_TRUE(resources(sharded).intersects(l1(two_cores)));
    EXPECT_FALSE(resources(sharded).intersects(l1(m_cores[1])));
}

// Each test loads its own split, on the queue it tests.
class SubDeviceSplitTwoQueuesTest : public SharedDeviceTest<2> {};

TEST_F(SubDeviceSplitTwoQueuesTest, ProgramsOnAnotherQueueAreRefused) {
    // Metal hands a sub-device from one queue to another only after an event or a finish. With several sub-devices,
    // that doesn't order programs on different ones.
    autograd::ctx().load_sub_devices(m_cores);
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);
    tt::tt_metal::distributed::Finish(m_device->mesh_command_queue(0));
    {
        const auto queue = ttnn::with_command_queue_id(ttnn::QueueId(1));
        EXPECT_THAT([&] { (void)placed_add(a, a); }, throws_with("runs on command queue 1"));
        // A capture without dispatch enqueues nothing to order.
        {
            ttnn::graph::ScopedGraphCapture capture(ttnn::graph::GraphProcessor::RunMode::NO_DISPATCH);
            EXPECT_NO_THROW((void)placed_add(a, a));
        }
        // Host transfers aren't programs, so other queues can still read. Ordering them is up to the caller.
        EXPECT_EQ(core::to_vector(a), values);
    }
    EXPECT_EQ(core::to_vector(placed_add(a, a)), scaled(values, 2.0F));
}

// AnOpReadsWhatTheOtherSubDeviceWrote, with the split loaded on the second queue.
TEST_F(SubDeviceSplitTwoQueuesTest, ASplitOrdersTheQueueItWasLoadedOn) {
    const auto queue = ttnn::with_command_queue_id(ttnn::QueueId(1));
    autograd::ctx().load_sub_devices(m_cores);
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    const auto x = placed_from_vector(values, shape, m_device);
    const auto one = placed_from_vector(std::vector<float>(shape.volume(), 1.0F), shape, m_device);
    constexpr int kSteps = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const ttnn::Tensor y = add_chain(SubDeviceId{1}, x, one, kSteps);
        ASSERT_EQ(core::to_vector(placed_add(y, y)), chained(values, kSteps)) << "attempt " << attempt;
    }
    {
        const auto first_queue = ttnn::with_command_queue_id(ttnn::QueueId(0));
        EXPECT_THAT([&] { (void)placed_add(x, x); }, throws_with("runs on command queue 0"));
    }
}

// Unoptimized and sanitized builds can't keep the device busy enough for the overlap timings. Sanitized builds define
// NDEBUG, so they're checked separately.
#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if !defined(NDEBUG) || defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
constexpr bool kTimingsHold = false;
#else
constexpr bool kTimingsHold = true;
#endif

// Collectives beside compute on a 1x2 mesh: on each chip, the last two columns gather across the fabric while the rest
// multiply matrices. The suite keeps one mesh open, and each test loads its own split.
class Mesh1x2SubDeviceOverlapTest : public test_utils::Mesh1x2SuiteFixture {
protected:
    void SetUp() override {
        Mesh1x2SuiteFixture::SetUp();
        if (IsSkipped()) {
            return;
        }
        m_device = &autograd::ctx().get_device();
        // Made before the split is loaded, so the device may tilize them on its whole grid.
        const auto replicate = ttnn::distributed::replicate_tensor_to_mesh_mapper(*m_device);
        const auto shard = ttnn::distributed::shard_tensor_to_mesh_mapper(*m_device, 3, /* cluster_axis */ 1);
        const auto uniform = [](std::size_t rows, std::size_t columns, float bound, uint32_t seed) {
            return test_utils::make_uniform_xarray<float>(std::array{1UL, 1UL, rows, columns}, -bound, bound, seed);
        };
        m_a = core::from_xtensor(uniform(1024, 2048, 1.0F, 1), m_device, ttnn::Layout::TILE, replicate.get());
        // Small, so a long chain of products by it doesn't grow.
        m_b = core::from_xtensor(uniform(2048, 2048, 0.038F, 2), m_device, ttnn::Layout::TILE, replicate.get());
        m_x = core::from_xtensor(uniform(2048, 4096, 1.0F, 3), m_device, ttnn::Layout::TILE, shard.get());
        load();
    }

    void load() {
        autograd::ctx().load_sub_devices(split_off_last_columns(*m_device));
        m_split = autograd::ctx().get_sub_device_split();
    }

    // A scope on the last columns, or none without a split.
    [[nodiscard]] std::unique_ptr<core::SubDeviceScope> on_last_columns() const {
        return m_split == nullptr ? nullptr : std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    }

    void synchronize() {
        if (m_split != nullptr) {
            m_split->synchronize();
        } else {
            tt::tt_metal::distributed::Synchronize(*m_device, std::nullopt);
        }
    }

    void TearDown() override {
        if (autograd::ctx().get_sub_device_split() != nullptr) {
            autograd::ctx().unload_sub_devices();
        }
    }

    // Makes the queue wait for all the work issued so far on `sub_device`, as a split that knows no footprints would
    // at every switch of sub-device.
    void wait_for(SubDeviceId sub_device) {
        (void)ttnn::events::record_mesh_event(m_device, ttnn::QueueId(0), {sub_device});
    }

    // Median wall time of `work` until the device finishes it, after a warm-up run.
    double median_milliseconds(const std::function<std::vector<ttnn::Tensor>()>& work) {
        (void)work();
        synchronize();
        std::vector<double> times;
        for (int run = 0; run < 7; ++run) {
            const auto start = std::chrono::steady_clock::now();
            const auto outputs = work();
            synchronize();
            times.push_back(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    }

    // `work`'s result with the split unloaded, where ops given no cores run on the whole grid.
    template <typename Work>
    auto without_split(const Work& work) {
        autograd::ctx().unload_sub_devices();
        m_split = nullptr;
        auto result = work();
        load();
        return result;
    }

    // The outputs of `work`, read back, and the waits the split added.
    std::pair<std::vector<std::vector<xt::xarray<float>>>, std::size_t> results(
        const std::function<std::vector<ttnn::Tensor>()>& work) {
        m_split->synchronize();
        const std::size_t waits_before = m_split->waits();
        const auto outputs = work();
        const std::size_t waits = m_split->waits() - waits_before;
        std::vector<std::vector<xt::xarray<float>>> values;
        values.reserve(outputs.size());
        for (const auto& output : outputs) {
            values.push_back(pieces(output));
        }
        return {values, waits};
    }

    // Overlap is checked against the same split with a wait at each switch, since that's what the split decides. The
    // whole-grid time depends on how many cores the split takes from the matmuls, so it's only printed.
    static void expect_faster(double milliseconds, double bound) {
        if constexpr (kTimingsHold) {
            EXPECT_LT(milliseconds, bound);
        }
    }

    // x gathered: both devices' pieces of x, joined along the last dimension.
    [[nodiscard]] xt::xarray<float> x_gathered() const {
        const auto x = pieces(m_x);
        return xt::concatenate(xt::xtuple(x[0], x[1]), 3);
    }

    ttnn::distributed::MeshDevice* m_device = nullptr;
    core::SubDeviceSplit* m_split = nullptr;
    ttnn::Tensor m_a;
    ttnn::Tensor m_b;
    ttnn::Tensor m_x;
};

// The gathers touch nothing the matmuls do, so the queue never waits. With a wait at each switch, the same work takes
// longer.
TEST_F(Mesh1x2SubDeviceOverlapTest, GathersOverlapMatmuls) {
    constexpr int kGathers = 8;
    constexpr int kMatmulsPerGather = 2;
    const auto work = [&](bool wait_at_each_switch) {
        std::vector<ttnn::Tensor> outputs;
        for (int gather = 0; gather < kGathers; ++gather) {
            {
                const auto scope = on_last_columns();
                outputs.push_back(placed_gather(m_x));
            }
            if (wait_at_each_switch) {
                wait_for(SubDeviceId{1});
            }
            for (int matmul = 0; matmul < kMatmulsPerGather; ++matmul) {
                outputs.push_back(placed_matmul(m_a, m_b));
            }
            if (wait_at_each_switch) {
                wait_for(SubDeviceId{0});
            }
        }
        return outputs;
    };
    const auto [outputs, waits] = results([&] { return work(false); });
    EXPECT_EQ(waits, 0U);
    // The same matmul on the same cores, without a split.
    const CoreCoord grid = core::current_grid_size(*m_device);
    const auto product = without_split([&] {
        return pieces(ttnn::matmul(
            m_a,
            m_b,
            /* transpose_a */ false,
            /* transpose_b */ false,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            ttnn::CoreGrid(grid.x, grid.y)));
    });
    const auto gathered = x_gathered();
    constexpr std::size_t kOutputsPerGather = 1U + kMatmulsPerGather;
    ASSERT_EQ(outputs.size(), kGathers * kOutputsPerGather);
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (i % kOutputsPerGather == 0U) {
            for (const auto& piece : outputs[i]) {
                EXPECT_TRUE(piece == gathered) << "output " << i;
            }
        } else {
            EXPECT_TRUE(outputs[i] == product) << "output " << i;
        }
    }

    const double overlapped_ms = median_milliseconds([&] { return work(false); });
    const double serialized_ms = median_milliseconds([&] { return work(true); });
    const double whole_grid_ms = without_split([&] { return median_milliseconds([&] { return work(false); }); });
    fmt::println(
        "Gathers beside matmuls: {:.2f} ms overlapped, {:.2f} ms with a wait at each switch, {:.2f} ms without a "
        "split.",
        overlapped_ms,
        serialized_ms,
        whole_grid_ms);
    expect_faster(overlapped_ms, 0.85 * serialized_ms);
}

// A chain of matmuls whose outputs are gathered as they appear. Each gather reads what the matmul before it wrote, so
// the queue waits for that matmul, but the next matmul runs while the gather does.
TEST_F(Mesh1x2SubDeviceOverlapTest, AChainOverlapsTheGathersOfItsOutputs) {
    constexpr int kSteps = 16;
    const auto work = [&](bool wait_at_each_switch) {
        std::vector<ttnn::Tensor> outputs;
        ttnn::Tensor y = m_a;
        for (int step = 0; step < kSteps; ++step) {
            y = placed_matmul(y, m_b);
            outputs.push_back(y);
            {
                const auto scope = on_last_columns();
                outputs.push_back(placed_gather(y));
            }
            if (wait_at_each_switch) {
                wait_for(SubDeviceId{1});
            }
        }
        return outputs;
    };
    const auto [overlapped, waits] = results([&] { return work(false); });
    EXPECT_EQ(waits, static_cast<std::size_t>(kSteps));
    const auto [serialized, serialized_waits] = results([&] { return work(true); });
    ASSERT_EQ(overlapped.size(), serialized.size());
    for (std::size_t i = 0; i < overlapped.size(); ++i) {
        EXPECT_TRUE(overlapped[i] == serialized[i]) << "output " << i;
    }
    // Each gather joins the output of the matmul before it on both devices.
    for (std::size_t step = 0; step < static_cast<std::size_t>(kSteps); ++step) {
        const auto& product = overlapped[2 * step];
        const xt::xarray<float> joined = xt::concatenate(xt::xtuple(product[0], product[1]), 3);
        for (const auto& piece : overlapped[2 * step + 1]) {
            EXPECT_TRUE(piece == joined) << "step " << step;
        }
    }

    const double overlapped_ms = median_milliseconds([&] { return work(false); });
    const double serialized_ms = median_milliseconds([&] { return work(true); });
    const double whole_grid_ms = without_split([&] { return median_milliseconds([&] { return work(false); }); });
    fmt::println(
        "A chain with its outputs gathered: {:.2f} ms overlapped, {:.2f} ms with a wait at each switch, {:.2f} ms "
        "without a split.",
        overlapped_ms,
        serialized_ms,
        whole_grid_ms);
    expect_faster(overlapped_ms, 0.9 * serialized_ms);
}

// As OperationsListTheirTensorsInputsFirst, for all_gather.
TEST_F(Mesh1x2SubDeviceOverlapTest, GathersListTheirTensorsInputsFirst) {
    core::SubDeviceScope scope(SubDeviceId{1});
    const auto output = placed_gather(m_x);
    Recorder<OperationTensors> recorder;
    (void)placed_gather(m_x);
    (void)ttnn::all_gather(
        m_x,
        3,
        /* cluster_axis */ 1U,
        std::nullopt,
        output,
        core::current_sub_device(*m_device),
        core::current_cores(*m_device));
    const std::vector<std::vector<uint32_t>> expected{{address(m_x)}, {address(m_x), address(output)}};
    EXPECT_EQ(recorder->addresses, expected);
    ASSERT_EQ(recorder->names.size(), expected.size());
    for (const auto& name : recorder->names) {
        EXPECT_THAT(name, HasSubstr("AllGather"));
    }
}

// Collectives on different sub-devices would share the fabric, so the second waits for the first.
TEST_F(Mesh1x2SubDeviceOverlapTest, CollectivesTakeTurns) {
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_gather(m_x);
    }
    const std::size_t waits_before = m_split->waits();
    const auto on_first_columns = placed_gather(m_x);
    EXPECT_EQ(m_split->waits() - waits_before, 1U);
    const auto expected = x_gathered();
    for (const auto& gathered : {on_last_columns, on_first_columns}) {
        for (const auto& piece : pieces(gathered)) {
            EXPECT_TRUE(piece == expected);
        }
    }
}
