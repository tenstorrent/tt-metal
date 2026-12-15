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
#include <string>
#include <thread>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/kernel_cores.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <utility>
#include <vector>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/views/xview.hpp>

#include "autograd/auto_context.hpp"
#include "core/device_footprint.hpp"
#include "core/tt_tensor_utils.hpp"
#include "test_utils/mesh_utils.hpp"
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
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::SubDeviceId;

namespace {

// The tests split off the last two Tensix columns as sub-device 1. Sub-device 0 has the rest.
constexpr uint32_t kLastColumns = 2U;

// The message `fn` throws, or "" if it doesn't throw.
std::string thrown_message(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

// a + b on the calling thread's sub-device.
ttnn::Tensor placed_add(const ttnn::Tensor& a, const ttnn::Tensor& b) {
    return ttnn::add(
        a, b, std::nullopt, std::nullopt, std::nullopt, {}, {}, {}, std::nullopt, core::sub_core_grids(*a.device()));
}

// a + b on the calling thread's sub-device, written into `output`.
ttnn::Tensor placed_add_into(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& output) {
    return ttnn::add(
        a, b, std::nullopt, std::nullopt, output, {}, {}, {}, std::nullopt, core::sub_core_grids(*a.device()));
}

// a + b on the calling thread's sub-device, with the result in L1, interleaved over every Tensix core.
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
        core::sub_core_grids(*a.device()));
}

// a @ b on the calling thread's sub-device, which must be a rectangle starting at core (0, 0).
ttnn::Tensor placed_matmul(const ttnn::Tensor& a, const ttnn::Tensor& b) {
    const CoreCoord grid = core::compute_grid(*a.device());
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

// The pieces of `x` on a 1x2 mesh, joined along the last dimension on both devices, on the calling thread's sub-device.
ttnn::Tensor placed_gather(const ttnn::Tensor& x) {
    const auto& device = *x.device();
    return ttnn::all_gather(
        x,
        3,
        /* cluster_axis */ 1U,
        std::nullopt,
        std::nullopt,
        core::sub_device_id(device),
        core::sub_core_grids(device));
}

// Each device's piece of `tensor`.
std::vector<xt::xarray<float>> pieces(const ttnn::Tensor& tensor) {
    return core::to_xtensor<float>(tensor, core::IdentityComposer{});
}

uint32_t address(const ttnn::Tensor& tensor) {
    return tensor.buffer()->address();
}

// How many times the loaded split has made the queue wait for other sub-devices.
std::size_t split_waits() {
    return autograd::ctx().get_sub_device_split()->waits();
}

// relu(a) on the calling thread's sub-device. Unlike add, relu can be recorded into a command list.
ttnn::Tensor placed_relu(const ttnn::Tensor& a) {
    return ttnn::relu(a, std::nullopt, std::nullopt, core::sub_core_grids(*a.device()));
}

// Like core::from_vector, but tilizes on the calling thread's sub-device: from_vector's own tilize can't be given
// cores. The ROW_MAJOR upload is a host write and runs no program.
ttnn::Tensor placed_from_vector(
    const std::vector<float>& values, const ttnn::Shape& shape, ttnn::distributed::MeshDevice* device) {
    const auto row_major = core::from_vector(values, shape, device, ttnn::Layout::ROW_MAJOR);
    return ttnn::tilize_with_zero_padding(
        row_major, std::nullopt, std::nullopt, /* use_multicore */ true, core::sub_core_grids(*device));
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

// Records each device operation's name and the buffer addresses of its tensors, as TTNN lists them when it launches
// the operation, on the calling thread while the recorder lives.
class OperationTensorsRecorder {
public:
    OperationTensorsRecorder() {
        tt::tt_metal::GraphTracker::instance().push_processor(m_processor);
    }
    ~OperationTensorsRecorder() {
        tt::tt_metal::GraphTracker::instance().pop_processor();
    }
    OperationTensorsRecorder(const OperationTensorsRecorder&) = delete;
    OperationTensorsRecorder& operator=(const OperationTensorsRecorder&) = delete;
    OperationTensorsRecorder(OperationTensorsRecorder&&) = delete;
    OperationTensorsRecorder& operator=(OperationTensorsRecorder&&) = delete;

    [[nodiscard]] const std::vector<std::vector<uint32_t>>& addresses() const {
        return m_processor->addresses;
    }
    [[nodiscard]] const std::vector<std::string>& names() const {
        return m_processor->names;
    }

private:
    struct Processor final : tt::tt_metal::IGraphProcessor {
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
    std::shared_ptr<Processor> m_processor = std::make_shared<Processor>();
};

// Records the Tensix cores of each program TTNN launches on the calling thread while the recorder lives.
class KernelCoresRecorder {
public:
    KernelCoresRecorder() {
        tt::tt_metal::GraphTracker::instance().push_processor(m_processor);
    }
    ~KernelCoresRecorder() {
        tt::tt_metal::GraphTracker::instance().pop_processor();
    }
    KernelCoresRecorder(const KernelCoresRecorder&) = delete;
    KernelCoresRecorder& operator=(const KernelCoresRecorder&) = delete;
    KernelCoresRecorder(KernelCoresRecorder&&) = delete;
    KernelCoresRecorder& operator=(KernelCoresRecorder&&) = delete;

    [[nodiscard]] const std::vector<CoreRangeSet>& cores() const {
        return m_processor->cores;
    }

private:
    struct Processor final : tt::tt_metal::IGraphProcessor {
        bool is_capture_processor() const override {
            return false;
        }
        void track_program(tt::tt_metal::Program* program, const tt::tt_metal::IDevice* /*device*/) override {
            cores.push_back(tt::tt_metal::experimental::GetKernelCores(*program));
        }
        std::vector<CoreRangeSet> cores;
    };
    std::shared_ptr<Processor> m_processor = std::make_shared<Processor>();
};

}  // namespace

TEST(SubDeviceScopeTest, ScopesNeedASplitAndSplitsNeedADevice) {
    autograd::ctx().close_device();
    EXPECT_THAT(thrown_message([] { core::SubDeviceScope scope(SubDeviceId{1}); }), HasSubstr("needs a loaded split"));
    EXPECT_THAT(
        thrown_message([] { autograd::ctx().load_sub_devices({}); }),
        HasSubstr("load_sub_devices needs an open device"));
}

class SubDeviceSplitTest : public ::testing::Test {
protected:
    void SetUp() override {
        autograd::ctx().open_device();
        m_device = &autograd::ctx().get_device();
        m_cores = core::split_last_columns(*m_device, kLastColumns);
        autograd::ctx().load_sub_devices(m_cores);
    }

    void TearDown() override {
        autograd::ctx().close_device();
    }

    ttnn::distributed::MeshDevice* m_device = nullptr;
    std::vector<CoreRangeSet> m_cores;
};

TEST_F(SubDeviceSplitTest, SplitLastColumnsTilesTheGrid) {
    const CoreCoord grid = m_device->compute_with_storage_grid_size();
    ASSERT_EQ(m_cores.size(), 2U);
    EXPECT_FALSE(m_cores[0].intersects(m_cores[1]));
    EXPECT_EQ(m_cores[0].num_cores() + m_cores[1].num_cores(), grid.x * grid.y);
    EXPECT_EQ(m_cores[1].num_cores(), kLastColumns * grid.y);
    EXPECT_THAT(
        thrown_message([&] { (void)core::split_last_columns(*m_device, grid.x); }),
        HasSubstr("Can't split off the last"));
}

TEST_F(SubDeviceSplitTest, ScopesSetThisThreadsPlacement) {
    const CoreCoord grid = m_device->compute_with_storage_grid_size();
    EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{0});
    EXPECT_EQ(core::sub_core_grids(*m_device), m_cores[0]);
    EXPECT_EQ(core::compute_grid(*m_device), CoreCoord(grid.x - kLastColumns, grid.y));
    {
        core::SubDeviceScope last_columns(SubDeviceId{1});
        EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{1});
        EXPECT_EQ(core::sub_core_grids(*m_device), m_cores[1]);
        // The last columns don't start at core (0, 0).
        EXPECT_THAT(
            thrown_message([&] { (void)core::compute_grid(*m_device); }),
            HasSubstr("a rectangle starting at core (0, 0)"));
        {
            core::SubDeviceScope first_columns(SubDeviceId{0});
            EXPECT_EQ(core::sub_core_grids(*m_device), m_cores[0]);
        }
        EXPECT_EQ(core::sub_core_grids(*m_device), m_cores[1]);
    }
    EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{0});
    EXPECT_THAT(
        thrown_message([] { core::SubDeviceScope scope(SubDeviceId{2}); }), HasSubstr("The split has no sub-device 2"));
}

TEST_F(SubDeviceSplitTest, ScopesMayCloseInAnyOrder) {
    // Python's can. The innermost scope still open wins.
    auto outer = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    auto middle = std::make_unique<core::SubDeviceScope>(SubDeviceId{0});
    auto inner = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    middle.reset();
    EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{1});
    inner.reset();
    EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{1});
    outer.reset();
    EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{0});
}

TEST_F(SubDeviceSplitTest, PlacedOpsRunOnTheirSubDevice) {
    const ttnn::Shape shape({1, 1, 256, 256});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);

    std::vector<ttnn::Tensor> outputs;
    for (const SubDeviceId sub_device : {SubDeviceId{0}, SubDeviceId{1}}) {
        core::SubDeviceScope scope(sub_device);
        KernelCoresRecorder recorder;
        outputs.push_back(placed_add(a, a));
        ASSERT_EQ(recorder.cores().size(), 1U);
        EXPECT_TRUE(m_cores[*sub_device].contains(recorder.cores()[0]))
            << "sub-device " << *sub_device << " ran on " << recorder.cores()[0].str();
    }
    for (const auto& output : outputs) {
        EXPECT_EQ(core::to_vector(output), scaled(values, 2.0F));
    }
}

TEST_F(SubDeviceSplitTest, AnOpOffItsSubDeviceIsRefused) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        // Given no cores, binary ops run on the first sub-device, not this one.
        EXPECT_THAT(
            thrown_message([&] { (void)ttnn::add(a, a); }),
            ::testing::AllOf(HasSubstr("BinaryNg"), HasSubstr("outside sub-device 1")));
    }
    // A refused program is never enqueued, so the device keeps working.
    EXPECT_EQ(core::to_vector(placed_add(a, a)), scaled(values, 2.0F));
}

TEST_F(SubDeviceSplitTest, AnOpOnTheWholeGridIsRefused) {
    // With more tiles than sub-device 0 has cores, a typecast given no cores spreads over the whole grid.
    const ttnn::Shape shape({1, 1, 1024, 1024});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    EXPECT_THAT(
        thrown_message([&] { (void)ttnn::typecast(a, ttnn::DataType::FLOAT32); }),
        ::testing::AllOf(HasSubstr("Typecast"), HasSubstr("outside sub-device 0")));
    const auto placed =
        ttnn::typecast(a, ttnn::DataType::FLOAT32, std::nullopt, std::nullopt, core::sub_core_grids(*m_device));
    EXPECT_EQ(placed.dtype(), ttnn::DataType::FLOAT32);
}

TEST_F(SubDeviceSplitTest, AGraphCaptureThatBlocksDispatchStillChecks) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    core::SubDeviceScope scope(SubDeviceId{1});
    ttnn::graph::ScopedGraphCapture capture(ttnn::graph::GraphProcessor::RunMode::NO_DISPATCH);
    EXPECT_THAT(thrown_message([&] { (void)ttnn::add(a, a); }), HasSubstr("outside sub-device 1"));
    EXPECT_EQ(thrown_message([&] { (void)placed_add(a, a); }), "");
}

// The split tells the tensors a device operation only reads by their place: TTNN lists an operation's tensors inputs
// first, outputs last, leaving out absent ones. These are the layouts the split relies on.
TEST_F(SubDeviceSplitTest, OperationsListTheirTensorsInputsFirst) {
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    const auto b = placed_from_vector(counting(shape.volume()), shape, m_device);
    const auto bias = placed_from_vector(counting(64), ttnn::Shape({1, 1, 1, 64}), m_device);
    const auto out = placed_add(a, b);
    const auto product = placed_matmul(a, b);
    const CoreCoord grid = core::compute_grid(*m_device);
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
    OperationTensorsRecorder recorder;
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
    EXPECT_EQ(recorder.addresses(), expected);
    ASSERT_EQ(recorder.names().size(), expected.size());
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_THAT(recorder.names()[i], HasSubstr("BinaryNg")) << "operation " << i;
    }
    for (std::size_t i = 3; i < expected.size(); ++i) {
        EXPECT_THAT(recorder.names()[i], HasSubstr("Matmul")) << "operation " << i;
    }
}

// Counts the waits for a few patterns of work. Each test starts with no work pending: the fixture's inputs are made by
// ops whose footprints the split doesn't know, and then synchronized away.
class SubDeviceOrderTest : public SubDeviceSplitTest {
protected:
    void SetUp() override {
        SubDeviceSplitTest::SetUp();
        m_x = placed_from_vector(counting(m_shape.volume()), m_shape, m_device);
        m_y = placed_from_vector(scaled(counting(m_shape.volume()), 2.0F), m_shape, m_device);
        // Warm the program cache, so the tests' results rely on the split's waits alone: a program's first launch
        // uploads its binary with a host transfer, which waits for every sub-device.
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
        ttnn::typecast(m_y, ttnn::DataType::FLOAT32, std::nullopt, std::nullopt, core::sub_core_grids(*m_device));
    EXPECT_EQ(waits(), 1U);
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        on_last_columns = placed_add(m_x, m_x);
    }
    EXPECT_EQ(waits(), 2U);
}

TEST_F(SubDeviceOrderTest, AnL1TensorReachesEverySubDevice) {
    // Interleaved L1 spans every core, so it shares memory with whatever runs on the other sub-device.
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
        // Given no cores, add runs on the first sub-device's cores. Had the split recorded the refused op's read of
        // m_y, the write to m_y below would wait.
        EXPECT_THAT(thrown_message([&] { (void)ttnn::add(m_y, m_y); }), HasSubstr("outside sub-device 1"));
    }
    (void)placed_add_into(m_x, m_x, m_y);
    EXPECT_EQ(waits(), 0U);
}

TEST_F(SubDeviceOrderTest, WhereWithAScalarReadsBothTensors) {
    // where(condition, scalar, tensor) is a binary op with a scalar, which usually takes a single tensor.
    ttnn::Tensor on_last_columns;
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        using ttnn::operations::binary::BinaryOpType;
        on_last_columns = ttnn::operations::binary::where_operation_with_scalar<BinaryOpType::WHERE_TST>(
            m_x, m_y, 1.0F, std::nullopt, std::nullopt, core::sub_core_grids(*m_device), std::nullopt);
    }
    const auto on_first_columns = placed_add(m_y, m_y);
    EXPECT_EQ(waits(), 0U);
}

// Read after write: a chain of adds runs on one sub-device, and an op on the other reads its result. The reader is
// enqueued while the chain is still running, so it sees the final values only if the queue waits for the chain. The
// first attempt launches each program for the first time, which waits for every sub-device anyway; the later attempts
// rely on the split's wait alone.
TEST_F(SubDeviceSplitTest, AnOpReadsWhatTheOtherSubDeviceWrote) {
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    const auto x = placed_from_vector(values, shape, m_device);
    const auto one = placed_from_vector(std::vector<float>(shape.volume(), 1.0F), shape, m_device);
    constexpr int kSteps = 6;
    for (const SubDeviceId writer : {SubDeviceId{1}, SubDeviceId{0}}) {
        const SubDeviceId reader{static_cast<uint8_t>(1U - *writer)};
        for (int attempt = 0; attempt < 3; ++attempt) {
            ttnn::Tensor y = x;
            {
                core::SubDeviceScope scope(writer);
                for (int step = 0; step < kSteps; ++step) {
                    y = placed_add(y, one);
                }
            }
            core::SubDeviceScope scope(reader);
            const auto waits_before = split_waits();
            const auto read = placed_add(y, y);
            EXPECT_EQ(split_waits() - waits_before, 1U);
            ASSERT_EQ(core::to_vector(read), chained(values, kSteps))
                << "written on sub-device " << *writer << ", attempt " << attempt;
        }
    }
}

// Write after read: a chain on the last columns reads `b` at every step, and `b` is freed as soon as the chain is
// enqueued. The allocator gives b's memory straight to the next tensor, so the op on the first columns that writes it
// must wait for the chain to finish. As above, only the later attempts rely on the split's wait alone.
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
        ttnn::Tensor c = x;
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            for (int step = 0; step < kSteps; ++step) {
                c = placed_add(c, b);
            }
        }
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
        EXPECT_THAT(thrown_message([&] { (void)placed_add(a, a); }), HasSubstr("stall group"));
        m_device->reset_sub_device_stall_group();
    }
    EXPECT_EQ(core::to_vector(placed_add(a, a)), scaled(values, 2.0F));
}

// Synchronize waits only for the stall group unless told which sub-devices to wait for. If the split's synchronize did
// so, it would forget the chain on the last columns while the chain still reads b, and the write to b would not wait.
TEST_F(SubDeviceSplitTest, SynchronizeWaitsForEverySubDevice) {
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    constexpr int kSteps = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const auto b = placed_from_vector(values, shape, m_device);
        const auto x = placed_from_vector(values, shape, m_device);
        ttnn::Tensor c = x;
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            for (int step = 0; step < kSteps; ++step) {
                c = placed_add(c, b);
            }
        }
        m_device->set_sub_device_stall_group(std::vector{SubDeviceId{0}});
        autograd::ctx().get_sub_device_split()->synchronize();
        m_device->reset_sub_device_stall_group();
        (void)placed_add_into(x, x, b);
        ASSERT_EQ(core::to_vector(c), scaled(values, kSteps + 1.0F)) << "attempt " << attempt;
    }
}

TEST_F(SubDeviceSplitTest, LosingTheGraphProcessorIsReported) {
    // An unmatched pop_processor removes the split's processor, after which nothing would check or order this thread's
    // work. The next split puts it back.
    tt::tt_metal::GraphTracker::instance().pop_processor();
    EXPECT_THAT(thrown_message([&] { (void)core::sub_core_grids(*m_device); }), HasSubstr("graph processor is gone"));
    EXPECT_THAT(
        thrown_message([] { core::SubDeviceScope scope(SubDeviceId{1}); }), HasSubstr("graph processor is gone"));
}

TEST_F(SubDeviceSplitTest, OnlyTheLoadingThreadUsesTheSplit) {
    std::vector<std::string> messages;
    std::thread other([&] {
        messages.push_back(thrown_message([] { core::SubDeviceScope scope(SubDeviceId{1}); }));
        messages.push_back(thrown_message([&] { (void)core::sub_core_grids(*m_device); }));
        messages.push_back(thrown_message([&] { (void)core::sub_device_id(*m_device); }));
        messages.push_back(thrown_message([&] { (void)core::compute_grid(*m_device); }));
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
    // This thread still has the launch guard from loading the fixture's split, but the new split belongs to the other
    // thread. This thread's work is neither checked nor ordered, so an add given no cores runs on the first sub-device,
    // as Metal allows.
    EXPECT_EQ(core::to_vector(ttnn::add(a, a)), scaled(values, 2.0F));
    EXPECT_THAT(
        thrown_message([&] { (void)core::sub_core_grids(*m_device); }), HasSubstr("Only the thread that loaded"));
    // New threads can't use the split either, even when they get the exited loader's thread id.
    for (int i = 0; i < 4; ++i) {
        std::string message;
        std::thread([&] { message = thrown_message([&] { (void)core::sub_core_grids(*m_device); }); }).join();
        EXPECT_THAT(message, HasSubstr("Only the thread that loaded")) << "thread " << i;
    }
    autograd::ctx().unload_sub_devices();
}

TEST_F(SubDeviceSplitTest, CapturesAreRefused) {
    // Replays aren't checked, so nothing would keep them in order with the other sub-device.
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto a = placed_from_vector(counting(shape.volume()), shape, m_device);
    {
        ttnn::command_list::CommandListBuilder builder(*m_device);
        const auto recording = builder.record_scope();
        EXPECT_THAT(thrown_message([&] { (void)placed_relu(a); }), HasSubstr("trace or command list"));
    }
    const auto trace = ttnn::operations::trace::begin_trace_capture(m_device, ttnn::QueueId(0));
    EXPECT_THAT(thrown_message([&] { (void)placed_relu(a); }), HasSubstr("trace or command list"));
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
    // TTNN's program cache keys leave out the loaded sub-devices. Ops like add, whose keys include the cores they are
    // given, are safe anyway, but an op that reads the loaded sub-devices could reuse a program built for other cores.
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
    EXPECT_EQ(core::sub_core_grids(*m_device), std::nullopt);
    EXPECT_EQ(core::sub_device_id(*m_device), std::nullopt);
    EXPECT_EQ(core::compute_grid(*m_device), m_device->compute_with_storage_grid_size());
    EXPECT_EQ(m_device->num_sub_devices(), 1U);
    KernelCoresRecorder recorder;
    EXPECT_EQ(core::to_vector(ttnn::add(a, a)), scaled(values, 2.0F));
    ASSERT_EQ(recorder.cores().size(), 1U);
    EXPECT_TRUE(recorder.cores()[0].intersects(m_cores[1])) << recorder.cores()[0].str();
}

TEST_F(SubDeviceSplitTest, ScopesCloseBeforeTheSplitUnloads) {
    {
        core::SubDeviceScope scope(SubDeviceId{1});
        EXPECT_THAT(
            thrown_message([] { autograd::ctx().unload_sub_devices(); }), HasSubstr("scopes that are still open"));
        EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{1});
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
    autograd::ctx().load_sub_devices(core::split_last_columns(device, kLastColumns));
    EXPECT_EQ(core::sub_device_id(device), SubDeviceId{0});
    scope.reset();
    {
        core::SubDeviceScope fresh(SubDeviceId{1});
        EXPECT_EQ(core::sub_device_id(device), SubDeviceId{1});
    }
    autograd::ctx().unload_sub_devices();
}

TEST_F(SubDeviceSplitTest, AFailedLoadLeavesNoSplit) {
    EXPECT_THAT(thrown_message([] { autograd::ctx().load_sub_devices({}); }), HasSubstr("already loaded"));
    autograd::ctx().unload_sub_devices();
    EXPECT_THAT(thrown_message([] { autograd::ctx().load_sub_devices({}); }), HasSubstr("at least one sub-device"));
    EXPECT_THAT(
        thrown_message([&] { autograd::ctx().load_sub_devices({m_cores[0], CoreRangeSet()}); }),
        HasSubstr("Sub-device 1 of the split has no cores"));
    const CoreCoord grid = m_device->compute_with_storage_grid_size();
    const CoreRangeSet whole_grid(tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    // Metal refuses sub-devices that share cores.
    EXPECT_THAT(
        thrown_message([&] { autograd::ctx().load_sub_devices({whole_grid, m_cores[1]}); }), HasSubstr("intersect"));
    // Several sub-devices must hold every core between them. Here the second-to-last column is in neither.
    const CoreRangeSet last_column(tt::tt_metal::CoreRange({grid.x - 1, 0}, {grid.x - 1, grid.y - 1}));
    EXPECT_THAT(
        thrown_message([&] { autograd::ctx().load_sub_devices({m_cores[0], last_column}); }),
        HasSubstr("are in none of them"));
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_EQ(m_device->num_sub_devices(), 1U);
    // A single sub-device may leave cores out: Metal keeps its programs in order itself.
    autograd::ctx().load_sub_devices({m_cores[0]});
    autograd::ctx().unload_sub_devices();
    autograd::ctx().load_sub_devices(m_cores);
    EXPECT_EQ(m_device->num_sub_devices(), 2U);
}

// A split takes the whole device: a second split, even one made directly, or a sub-device manager of the device's own
// would lose its sub-devices to it.
TEST_F(SubDeviceSplitTest, ASplitLoadsOnlyOverTheDefaultManager) {
    EXPECT_THAT(thrown_message([&] { core::SubDeviceSplit second(*m_device, m_cores); }), HasSubstr("already loaded"));
    EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{0});
    autograd::ctx().unload_sub_devices();
    const auto own = m_device->create_sub_device_manager({tt::tt_metal::SubDevice(std::array{m_cores[0]})}, 0);
    m_device->load_sub_device_manager(own);
    EXPECT_THAT(
        thrown_message([&] { autograd::ctx().load_sub_devices(m_cores); }), HasSubstr("clear that manager first"));
    EXPECT_EQ(autograd::ctx().get_sub_device_split(), nullptr);
    EXPECT_EQ(m_device->get_active_sub_device_manager_id(), own);
    m_device->clear_loaded_sub_device_manager();
    m_device->remove_sub_device_manager(own);
}

TEST_F(SubDeviceSplitTest, AnUnloadedSplitServesNoThread) {
    autograd::ctx().unload_sub_devices();
    core::SubDeviceSplit split(*m_device, m_cores);
    EXPECT_TRUE(split.serves_calling_thread());
    split.unload();
    EXPECT_FALSE(split.serves_calling_thread());
    EXPECT_THAT(thrown_message([&] { split.synchronize(); }), HasSubstr("is unloaded"));
    EXPECT_THAT(thrown_message([&] { (void)split.active_sub_device(); }), HasSubstr("is unloaded"));
}

TEST_F(SubDeviceSplitTest, AScopeClosedOnAnotherThreadStaysOpen) {
    // Only the loading thread can touch the split, so the scope stays open, and the split can't be unloaded.
    auto scope = std::make_unique<core::SubDeviceScope>(SubDeviceId{1});
    std::thread([&] { scope.reset(); }).join();
    EXPECT_EQ(core::sub_device_id(*m_device), SubDeviceId{1});
    EXPECT_THAT(thrown_message([] { autograd::ctx().unload_sub_devices(); }), HasSubstr("scopes that are still open"));
}

// A buffer's footprint, as the split records it for the tensors and allocations of an op.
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

class SubDeviceSplitTwoQueuesTest : public ::testing::Test {
protected:
    void SetUp() override {
        autograd::ctx().open_device(tt::tt_metal::distributed::MeshShape(1, 1), {}, /* num_command_queues */ 2);
        m_device = &autograd::ctx().get_device();
        m_cores = core::split_last_columns(*m_device, kLastColumns);
    }

    void TearDown() override {
        autograd::ctx().close_device();
    }

    ttnn::distributed::MeshDevice* m_device = nullptr;
    std::vector<CoreRangeSet> m_cores;
};

TEST_F(SubDeviceSplitTwoQueuesTest, ProgramsOnAnotherQueueAreRefused) {
    // Metal passes a sub-device between queues only after an event or a finish, which keeps programs in order. With a
    // single sub-device, that covers every program. With several, programs on two queues could run out of order.
    autograd::ctx().load_sub_devices(m_cores);
    const ttnn::Shape shape({1, 1, 64, 64});
    const auto values = counting(shape.volume());
    const auto a = placed_from_vector(values, shape, m_device);
    tt::tt_metal::distributed::Finish(m_device->mesh_command_queue(0));
    {
        const auto queue = ttnn::with_command_queue_id(ttnn::QueueId(1));
        EXPECT_THAT(thrown_message([&] { (void)placed_add(a, a); }), HasSubstr("runs on command queue 1"));
        // A graph capture that blocks dispatch enqueues nothing, so there is nothing to keep in order.
        {
            ttnn::graph::ScopedGraphCapture capture(ttnn::graph::GraphProcessor::RunMode::NO_DISPATCH);
            EXPECT_EQ(thrown_message([&] { (void)placed_add(a, a); }), "");
        }
        // Host transfers aren't programs, so other queues can still read. Ordering them is up to the caller.
        EXPECT_EQ(core::to_vector(a), values);
    }
    EXPECT_EQ(core::to_vector(placed_add(a, a)), scaled(values, 2.0F));
}

// The read-after-write test with the split loaded on the second queue, which it then keeps in order.
TEST_F(SubDeviceSplitTwoQueuesTest, ASplitOrdersTheQueueItWasLoadedOn) {
    const auto queue = ttnn::with_command_queue_id(ttnn::QueueId(1));
    autograd::ctx().load_sub_devices(m_cores);
    const ttnn::Shape shape({1, 1, 2048, 2048});
    const auto values = counting(shape.volume());
    const auto x = placed_from_vector(values, shape, m_device);
    const auto one = placed_from_vector(std::vector<float>(shape.volume(), 1.0F), shape, m_device);
    constexpr int kSteps = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
        ttnn::Tensor y = x;
        {
            core::SubDeviceScope scope(SubDeviceId{1});
            for (int step = 0; step < kSteps; ++step) {
                y = placed_add(y, one);
            }
        }
        ASSERT_EQ(core::to_vector(placed_add(y, y)), chained(values, kSteps)) << "attempt " << attempt;
    }
    {
        const auto first_queue = ttnn::with_command_queue_id(ttnn::QueueId(0));
        EXPECT_THAT(thrown_message([&] { (void)placed_add(x, x); }), HasSubstr("runs on command queue 0"));
    }
}

// Whether the build can keep the device busy enough for the overlap tests' timings to hold. Unoptimized builds can't,
// nor can sanitized ones, which start from RelWithDebInfo's flags, NDEBUG included.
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
        // Small enough that a long chain of products by it stays near the size of its first factor.
        m_b = core::from_xtensor(uniform(2048, 2048, 0.038F, 2), m_device, ttnn::Layout::TILE, replicate.get());
        m_x = core::from_xtensor(uniform(2048, 4096, 1.0F, 3), m_device, ttnn::Layout::TILE, shard.get());
        load();
    }

    void load() {
        autograd::ctx().load_sub_devices(core::split_last_columns(*m_device, kLastColumns));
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

    // The median time over a few runs from enqueuing `work` until the device has finished it. The program cache is
    // warmed first.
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

    // median_milliseconds without a split, where each op runs on the whole grid.
    double whole_grid_milliseconds(const std::function<std::vector<ttnn::Tensor>()>& work) {
        autograd::ctx().unload_sub_devices();
        m_split = nullptr;
        const double milliseconds = median_milliseconds(work);
        load();
        return milliseconds;
    }

    // The outputs of `work`, read back once the device has finished it, and how many waits the split added for it.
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

    // Overlap is timed against the same work, on the same split, with a wait at each switch of sub-device: that is
    // what the split decides. How it compares with the whole grid depends on how many cores the split takes from the
    // matmuls, so the tests only print that. Where the timings can't hold, they print both.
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

// The gathers read and write nothing the matmuls touch, so the queue never waits and the two overlap. The same work
// with a wait at each switch of sub-device gives the same results, more slowly. So does the same work without a split.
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
    const auto [overlapped, waits] = results([&] { return work(false); });
    EXPECT_EQ(waits, 0U);
    const auto [serialized, serialized_waits] = results([&] { return work(true); });
    ASSERT_EQ(overlapped.size(), serialized.size());
    for (std::size_t i = 0; i < overlapped.size(); ++i) {
        EXPECT_TRUE(overlapped[i] == serialized[i]) << "output " << i;
    }
    const auto gathered = x_gathered();
    for (const auto& piece : overlapped[0]) {
        EXPECT_TRUE(piece == gathered);
    }

    const double overlapped_ms = median_milliseconds([&] { return work(false); });
    const double serialized_ms = median_milliseconds([&] { return work(true); });
    const double whole_grid_ms = whole_grid_milliseconds([&] { return work(false); });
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
    const double whole_grid_ms = whole_grid_milliseconds([&] { return work(false); });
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
    OperationTensorsRecorder recorder;
    (void)placed_gather(m_x);
    (void)ttnn::all_gather(
        m_x,
        3,
        /* cluster_axis */ 1U,
        std::nullopt,
        output,
        core::sub_device_id(*m_device),
        core::sub_core_grids(*m_device));
    const std::vector<std::vector<uint32_t>> expected{{address(m_x)}, {address(m_x), address(output)}};
    EXPECT_EQ(recorder.addresses(), expected);
    ASSERT_EQ(recorder.names().size(), expected.size());
    for (const auto& name : recorder.names()) {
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
