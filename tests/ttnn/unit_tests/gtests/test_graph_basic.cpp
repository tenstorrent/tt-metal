// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unistd.h>
#include <vector>

#include <tt-metalium/observability/capture_hooks.hpp>
#include "gtest/gtest.h"
#include <tt-metalium/vocabulary/shape.hpp>
#include "ttnn/graph/graph_consts.hpp"
#include "ttnn/graph/graph_processor.hpp"
#include "ttnn/graph/graph_trace_utils.hpp"
#include "ttnn/operations/eltwise/ternary/ternary.hpp"
#include "ttnn/operations/eltwise/unary/unary_composite.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/tensor/layout/page_config.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/to_string.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::graph::test {

struct BufferTestParam {
    ttnn::Shape shape_a;
    ttnn::Shape shape_b;
};

class BufferTestFixture
    : public TTNNFixtureWithSuiteDevice<BufferTestFixture>,
      public testing::WithParamInterface<std::tuple<BufferTestParam, tt::tt_metal::IGraphProcessor::RunMode>> {};

TEST_P(BufferTestFixture, BufferTest) {
    auto param_combination = GetParam();
    auto params = std::get<0>(param_combination);
    auto run_mode = std::get<1>(param_combination);

    tt::tt_metal::distributed::MeshDevice* device = device_;
    {
        ttnn::graph::GraphProcessor::begin_graph_capture(run_mode);
        {
            const auto input_a = tt::tt_metal::TensorSpec(
                params.shape_a,
                tt::tt_metal::TensorLayout(
                    tt::tt_metal::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    ttnn::L1_MEMORY_CONFIG));
            const auto input_tensor_a = ttnn::create_device_tensor(input_a, device);
        }
        {
            const auto input_a = tt::tt_metal::TensorSpec(
                params.shape_a,
                tt::tt_metal::TensorLayout(
                    tt::tt_metal::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    ttnn::L1_MEMORY_CONFIG));
            const auto input_tensor_a = ttnn::create_device_tensor(input_a, device);

            const auto input_b = tt::tt_metal::TensorSpec(
                params.shape_b,
                tt::tt_metal::TensorLayout(
                    tt::tt_metal::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    ttnn::L1_MEMORY_CONFIG));

            const auto input_tensor_b = ttnn::create_device_tensor(input_b, device);
        }
        auto trace = ttnn::graph::GraphProcessor::end_graph_capture();

        auto find_nodes_by_type = [](const auto& trace, const std::string& type) {
            std::vector<nlohmann::json> nodes;
            for (const auto& node : trace) {
                if (node.at(kNodeType) == type) {
                    nodes.push_back(node);
                }
            }
            return nodes;
        };

        // Check if there are two buffer_allocate_nodes, and if each is connected to only one different buffer
        auto buffer_allocate_nodes = find_nodes_by_type(trace, kNodeBufferAllocate);
        EXPECT_EQ(buffer_allocate_nodes.size(), 3);
        for (const auto& node : buffer_allocate_nodes) {
            EXPECT_EQ(node.at(kConnections).size(), 1);
        }
        auto connection_a = buffer_allocate_nodes[0].at(kConnections)[0].get<int>();
        auto connection_a2 = buffer_allocate_nodes[1].at(kConnections)[0].get<int>();
        auto connection_c = buffer_allocate_nodes[2].at(kConnections)[0].get<int>();
        EXPECT_NE(connection_a, connection_a2);
        EXPECT_NE(connection_a, connection_c);
        EXPECT_NE(connection_a2, connection_c);

        // Check if there are two buffer nodes and they have correct sizes
        auto buffer_nodes = find_nodes_by_type(trace, kNodeBuffer);
        EXPECT_EQ(buffer_nodes.size(), 3);
        auto size_a = buffer_nodes[0].at(kParams).at(kSize).get<int64_t>();
        EXPECT_EQ(params.shape_a.volume() * 2, size_a);
        auto size_a2 = buffer_nodes[1].at(kParams).at(kSize).get<int64_t>();
        EXPECT_EQ(params.shape_a.volume() * 2, size_a2);
        auto size_b = buffer_nodes[2].at(kParams).at(kSize).get<int64_t>();
        EXPECT_EQ(params.shape_b.volume() * 2, size_b);

        // Print the trace for reference
        std::cout << trace << std::endl;
    }
}

INSTANTIATE_TEST_SUITE_P(
    BufferTest,
    BufferTestFixture,
    ::testing::Combine(
        ::testing::Values(BufferTestParam{
            .shape_a = ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}), .shape_b = ttnn::Shape(ttnn::Array4D{32, 1, 32, 32})}),
        ::testing::Values(
            tt::tt_metal::IGraphProcessor::RunMode::NO_DISPATCH, tt::tt_metal::IGraphProcessor::RunMode::NORMAL)),
    [](const testing::TestParamInfo<std::tuple<BufferTestParam, tt::tt_metal::IGraphProcessor::RunMode>>& info) {
        std::stringstream ss;

        static uint32_t uid = 0;
        ss << uid++;

        const auto& run_mode = std::get<1>(info.param);
        switch (run_mode) {
            case tt::tt_metal::IGraphProcessor::RunMode::NO_DISPATCH: ss << "_NO_DISPATCH"; break;
            case tt::tt_metal::IGraphProcessor::RunMode::NORMAL: ss << "_NORMAL"; break;
            default: break;
        }
        return ss.str();
    });
}  // namespace ttnn::graph::test

class TestScopedGraphCapture : public ttnn::TTNNFixtureWithDevice {};
TEST_F(TestScopedGraphCapture, ScopedGraphCapture) {
    tt::tt_metal::distributed::MeshDevice* device = device_;

    auto operation = [&device](tt::tt_metal::DataType datatype) {
        const auto input_a = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 4, 512, 512}),
            tt::tt_metal::TensorLayout(
                datatype, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor_a = ttnn::create_device_tensor(input_a, device);
        const auto output_tensor = ttnn::softmax(input_tensor_a, -1);
    };

    // build reference
    std::vector<std::string> ref_calltrace;
    nlohmann::json ref_json_trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        operation(tt::tt_metal::DataType::BFLOAT16);
        ref_json_trace = capture.end_graph_capture();
        ref_calltrace = ttnn::graph::extract_calltrace(ref_json_trace);
    }
    for (const auto& call : ref_calltrace) {
        std::cout << call << std::endl;
    }

    // with manual exception in the nested loop
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        try {
            [[maybe_unused]] auto nested_capture =
                ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
            operation(tt::tt_metal::DataType::BFLOAT16);
            throw std::runtime_error("Expected");
        } catch (const std::exception& e) {
            EXPECT_EQ(std::string(e.what()), "Expected");
        }
        auto json_trace = capture.end_graph_capture();
        EXPECT_EQ(ttnn::graph::extract_calltrace(json_trace), ref_calltrace);
    }

    // with exception in the operation #2
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        try {
            auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
            operation(tt::tt_metal::DataType::UINT8);  // fails in the softmax::validate (not supported data type)
        } catch (const std::exception& e) {
            EXPECT_TRUE(std::string(e.what()).find("FATAL") != std::string::npos);
        }
        auto json_trace = capture.end_graph_capture();

        EXPECT_EQ(
            ttnn::graph::extract_calltrace(json_trace),
            std::vector<std::string>(
                {"tt::tt_metal::create_device_tensor",
                 "SoftmaxDeviceOperation",
                 "tt::tt_metal::create_device_tensor",
                 "Tensor::deallocate",
                 "Tensor::deallocate"}));
    }

    // check original again to ensure it's not affected by the thrown exceptions
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        operation(tt::tt_metal::DataType::BFLOAT16);
        auto json_trace = capture.end_graph_capture();
        // std::cout << json_trace.dump(4);
        EXPECT_EQ(ttnn::graph::extract_calltrace(json_trace), ref_calltrace);

        EXPECT_EQ(json_trace.size(), ref_json_trace.size());
        // tensor ids can be different, therfore checking if general structure is the same
        for (size_t i = 0; i < json_trace.size(); i++) {
            const auto& v = json_trace[i];
            const auto& ref_v = ref_json_trace[i];
            EXPECT_EQ(v[ttnn::graph::kCounter], ref_v[ttnn::graph::kCounter]);
            EXPECT_EQ(v[ttnn::graph::kConnections], ref_v[ttnn::graph::kConnections]);
            EXPECT_EQ(v[ttnn::graph::kNodeType], ref_v[ttnn::graph::kNodeType]);
        }
    }
}

TEST_F(TestScopedGraphCapture, OrderOfArgsTest) {
    tt::tt_metal::distributed::MeshDevice* device = device_;

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array2D{32, 64}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto tensor_a = ttnn::create_device_tensor(tensor_spec, device);
    const auto tensor_b = ttnn::create_device_tensor(tensor_spec, device);
    auto operation = [](const auto& a, const auto& b) {
        const auto output_tensor_1 = ttnn::subtract(a, b);
        const auto output_tensor_2 = ttnn::subtract(b, a);
    };

    // build reference
    nlohmann::json ref_json_trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        operation(tensor_a, tensor_b);
        ref_json_trace = capture.end_graph_capture();
    }

    // Note: High-level function tracing (ttnn::subtract) was removed from decorators.hpp
    // Now only device operations are captured. This test is disabled as it tests a removed feature.
    // Find the two BinaryNgDeviceOperation operations (device-level operations for subtract)
    std::vector<nlohmann::json> subtract_ops;
    for (const auto& node : ref_json_trace) {
        if (node["node_type"] == "function_start" &&
            node["params"]["name"].get<std::string>().find("BinaryNgDeviceOperation") != std::string::npos) {
            subtract_ops.push_back(node);
        }
    }

    // Since high-level function tracing was removed, we can't test argument order at that level
    // The test is effectively disabled - device operations don't preserve the same argument order semantics
    GTEST_SKIP()
        << "High-level function tracing was removed - argument order testing at function level is no longer available";

    // Both operations should have input_tensors field
    ASSERT_TRUE(subtract_ops[0].contains("input_tensors"));
    ASSERT_TRUE(subtract_ops[1].contains("input_tensors"));

    // Get the tensor counters for a and b
    int tensor_a_counter = -1, tensor_b_counter = -1;
    for (const auto& node : ref_json_trace) {
        if (node["node_type"] == "tensor" && node["params"].contains("tensor_id")) {
            if (tensor_a_counter == -1) {
                tensor_a_counter = node["counter"];
            } else if (tensor_b_counter == -1) {
                tensor_b_counter = node["counter"];
                break;
            }
        }
    }
    ASSERT_NE(tensor_a_counter, -1);
    ASSERT_NE(tensor_b_counter, -1);

    // First subtract(a, b) should have input_tensors = [tensor_a_counter, tensor_b_counter]
    auto first_input_tensors = subtract_ops[0]["input_tensors"];
    ASSERT_EQ(first_input_tensors.size(), 2);
    EXPECT_EQ(first_input_tensors[0].get<int>(), tensor_a_counter);
    EXPECT_EQ(first_input_tensors[1].get<int>(), tensor_b_counter);

    // Second subtract(b, a) should have input_tensors = [tensor_b_counter, tensor_a_counter]
    auto second_input_tensors = subtract_ops[1]["input_tensors"];
    ASSERT_EQ(second_input_tensors.size(), 2);
    EXPECT_EQ(second_input_tensors[0].get<int>(), tensor_b_counter);
    EXPECT_EQ(second_input_tensors[1].get<int>(), tensor_a_counter);

    // Verify that the orders are different
    EXPECT_NE(first_input_tensors, second_input_tensors);
}

TEST_F(TestScopedGraphCapture, SameTensorMultipleTimesTest) {
    tt::tt_metal::distributed::MeshDevice* device = device_;

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array2D{32, 64}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto tensor_a = ttnn::create_device_tensor(tensor_spec, device);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        // Test add(a, a) - same tensor used twice
        const auto output = ttnn::add(tensor_a, tensor_a, std::nullopt, std::nullopt);
        trace = capture.end_graph_capture();
    }

    // Note: High-level function tracing (ttnn::add) was removed from decorators.hpp
    // This test is disabled as it tests a removed feature
    GTEST_SKIP()
        << "High-level function tracing was removed - argument order testing at function level is no longer available";

    // Find the add operation (code below is unreachable but kept for reference)
    nlohmann::json add_op;
    for (const auto& node : trace) {
        if (node["node_type"] == "function_start" &&
            node["params"]["name"].get<std::string>().find("add") != std::string::npos) {
            add_op = node;
            break;
        }
    }

    ASSERT_FALSE(add_op.is_null());
    ASSERT_TRUE(add_op.contains("input_tensors"));

    auto input_tensors = add_op["input_tensors"];
    ASSERT_EQ(input_tensors.size(), 2);

    // Both inputs should refer to the same tensor counter
    EXPECT_EQ(input_tensors[0].get<int>(), input_tensors[1].get<int>());
}

TEST_F(TestScopedGraphCapture, TernaryOpDifferentOrderTest) {
    // Note: High-level function tracing (ttnn::addcmul) was removed from decorators.hpp
    // This test is disabled as it tests a removed feature
    GTEST_SKIP()
        << "High-level function tracing was removed - argument order testing at function level is no longer available";

    tt::tt_metal::distributed::MeshDevice* device = device_;

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array2D{32, 64}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto tensor_a = ttnn::create_device_tensor(tensor_spec, device);
    const auto tensor_b = ttnn::create_device_tensor(tensor_spec, device);
    const auto tensor_c = ttnn::create_device_tensor(tensor_spec, device);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        const auto output1 = ttnn::addcmul(tensor_a, tensor_b, tensor_c);
        const auto output2 = ttnn::addcmul(tensor_c, tensor_b, tensor_a);
        trace = capture.end_graph_capture();
    }

    // Find the addcmul operations (code below is unreachable but kept for reference)
    std::vector<nlohmann::json> addcmul_ops;
    for (const auto& node : trace) {
        if (node["node_type"] == "function_start" &&
            node["params"]["name"].get<std::string>().find("addcmul") != std::string::npos) {
            addcmul_ops.push_back(node);
        }
    }

    ASSERT_EQ(addcmul_ops.size(), 2);
    ASSERT_TRUE(addcmul_ops[0].contains("input_tensors"));
    ASSERT_TRUE(addcmul_ops[1].contains("input_tensors"));

    // Get tensor counters
    int tensor_a_counter = -1, tensor_b_counter = -1, tensor_c_counter = -1;
    for (const auto& node : trace) {
        if (node["node_type"] == "tensor" && node["params"].contains("tensor_id")) {
            if (tensor_a_counter == -1) {
                tensor_a_counter = node["counter"];
            } else if (tensor_b_counter == -1) {
                tensor_b_counter = node["counter"];
            } else if (tensor_c_counter == -1) {
                tensor_c_counter = node["counter"];
                break;
            }
        }
    }

    ASSERT_NE(tensor_a_counter, -1);
    ASSERT_NE(tensor_b_counter, -1);
    ASSERT_NE(tensor_c_counter, -1);

    // First addcmul(a, b, c) should have input_tensors = [a, b, c]
    auto first_input_tensors = addcmul_ops[0]["input_tensors"];
    ASSERT_EQ(first_input_tensors.size(), 3);
    EXPECT_EQ(first_input_tensors[0].get<int>(), tensor_a_counter);
    EXPECT_EQ(first_input_tensors[1].get<int>(), tensor_b_counter);
    EXPECT_EQ(first_input_tensors[2].get<int>(), tensor_c_counter);

    // Second addcmul(c, b, a) should have input_tensors = [c, b, a]
    auto second_input_tensors = addcmul_ops[1]["input_tensors"];
    ASSERT_EQ(second_input_tensors.size(), 3);
    EXPECT_EQ(second_input_tensors[0].get<int>(), tensor_c_counter);
    EXPECT_EQ(second_input_tensors[1].get<int>(), tensor_b_counter);
    EXPECT_EQ(second_input_tensors[2].get<int>(), tensor_a_counter);

    EXPECT_NE(first_input_tensors, second_input_tensors);
}

TEST_F(TestScopedGraphCapture, TernaryOpRepeatedTensorsTest) {
    // Note: High-level function tracing (ttnn::addcmul) was removed from decorators.hpp
    // This test is disabled as it tests a removed feature
    GTEST_SKIP()
        << "High-level function tracing was removed - argument order testing at function level is no longer available";

    tt::tt_metal::distributed::MeshDevice* device = device_;

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array2D{32, 64}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto tensor_a = ttnn::create_device_tensor(tensor_spec, device);
    const auto tensor_b = ttnn::create_device_tensor(tensor_spec, device);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        const auto output1 = ttnn::addcmul(tensor_a, tensor_b, tensor_a);
        const auto output2 = ttnn::addcmul(tensor_b, tensor_a, tensor_a);
        trace = capture.end_graph_capture();
    }

    // Find the addcmul operations (code below is unreachable but kept for reference)
    std::vector<nlohmann::json> addcmul_ops;
    for (const auto& node : trace) {
        if (node["node_type"] == "function_start" &&
            node["params"]["name"].get<std::string>().find("addcmul") != std::string::npos) {
            addcmul_ops.push_back(node);
        }
    }

    ASSERT_EQ(addcmul_ops.size(), 2);

    // Get tensor counters
    int tensor_a_counter = -1, tensor_b_counter = -1;
    for (const auto& node : trace) {
        if (node["node_type"] == "tensor" && node["params"].contains("tensor_id")) {
            if (tensor_a_counter == -1) {
                tensor_a_counter = node["counter"];
            } else if (tensor_b_counter == -1) {
                tensor_b_counter = node["counter"];
                break;
            }
        }
    }

    ASSERT_NE(tensor_a_counter, -1);
    ASSERT_NE(tensor_b_counter, -1);

    // First addcmul(a, b, a) should have input_tensors = [a, b, a]
    auto first_input_tensors = addcmul_ops[0]["input_tensors"];
    ASSERT_EQ(first_input_tensors.size(), 3);
    EXPECT_EQ(first_input_tensors[0].get<int>(), tensor_a_counter);
    EXPECT_EQ(first_input_tensors[1].get<int>(), tensor_b_counter);
    EXPECT_EQ(first_input_tensors[2].get<int>(), tensor_a_counter);

    // Second addcmul(b, a, a) should have input_tensors = [b, a, a]
    auto second_input_tensors = addcmul_ops[1]["input_tensors"];
    ASSERT_EQ(second_input_tensors.size(), 3);
    EXPECT_EQ(second_input_tensors[0].get<int>(), tensor_b_counter);
    EXPECT_EQ(second_input_tensors[1].get<int>(), tensor_a_counter);
    EXPECT_EQ(second_input_tensors[2].get<int>(), tensor_a_counter);

    EXPECT_NE(first_input_tensors, second_input_tensors);
}

TEST_F(TestScopedGraphCapture, MatmulDifferentOrdersTest) {
    // Note: High-level function tracing (ttnn::matmul) was removed from decorators.hpp
    // This test is disabled as it tests a removed feature
    GTEST_SKIP()
        << "High-level function tracing was removed - argument order testing at function level is no longer available";

    tt::tt_metal::distributed::MeshDevice* device = device_;

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array2D{64, 64}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto tensor_a = ttnn::create_device_tensor(tensor_spec, device);
    const auto tensor_b = ttnn::create_device_tensor(tensor_spec, device);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        const auto output1 = ttnn::matmul(tensor_a, tensor_b);
        const auto output2 = ttnn::matmul(tensor_b, tensor_a);
        const auto output3 = ttnn::matmul(tensor_a, tensor_a);
        trace = capture.end_graph_capture();
    }

    // Find the matmul operations (code below is unreachable but kept for reference)
    std::vector<nlohmann::json> matmul_ops;
    for (const auto& node : trace) {
        if (node["node_type"] == "function_start" &&
            node["params"]["name"].get<std::string>().find("ttnn::matmul") != std::string::npos) {
            matmul_ops.push_back(node);
        }
    }

    ASSERT_EQ(matmul_ops.size(), 3);
    ASSERT_TRUE(matmul_ops[0].contains("input_tensors"));
    ASSERT_TRUE(matmul_ops[1].contains("input_tensors"));
    ASSERT_TRUE(matmul_ops[2].contains("input_tensors"));

    // Get tensor counters
    int tensor_a_counter = -1, tensor_b_counter = -1;
    for (const auto& node : trace) {
        if (node["node_type"] == "tensor" && node["params"].contains("tensor_id")) {
            if (tensor_a_counter == -1) {
                tensor_a_counter = node["counter"];
            } else if (tensor_b_counter == -1) {
                tensor_b_counter = node["counter"];
                break;
            }
        }
    }

    ASSERT_NE(tensor_a_counter, -1);
    ASSERT_NE(tensor_b_counter, -1);

    // First matmul(a, b) should have input_tensors = [a, b]
    auto first_input_tensors = matmul_ops[0]["input_tensors"];
    ASSERT_EQ(first_input_tensors.size(), 2);
    EXPECT_EQ(first_input_tensors[0].get<int>(), tensor_a_counter);
    EXPECT_EQ(first_input_tensors[1].get<int>(), tensor_b_counter);

    // Second matmul(b, a) should have input_tensors = [b, a]
    auto second_input_tensors = matmul_ops[1]["input_tensors"];
    ASSERT_EQ(second_input_tensors.size(), 2);
    EXPECT_EQ(second_input_tensors[0].get<int>(), tensor_b_counter);
    EXPECT_EQ(second_input_tensors[1].get<int>(), tensor_a_counter);

    // Third matmul(a, a) should have input_tensors = [a, a]
    auto third_input_tensors = matmul_ops[2]["input_tensors"];
    ASSERT_EQ(third_input_tensors.size(), 2);
    EXPECT_EQ(third_input_tensors[0].get<int>(), tensor_a_counter);
    EXPECT_EQ(third_input_tensors[1].get<int>(), tensor_a_counter);

    // Verify all three have different patterns
    EXPECT_NE(first_input_tensors, second_input_tensors);
    EXPECT_NE(first_input_tensors, third_input_tensors);
    EXPECT_NE(second_input_tensors, third_input_tensors);
}

TEST_F(TestScopedGraphCapture, SubtractArgumentOrderWithCapturedTensorsTest) {
    // This test verifies that when tensors are created within the capture,
    // the graph correctly tracks the argument order for non-commutative operations like subtract.
    // We test subtract(a, b) vs subtract(b, a) to ensure the order is preserved.

    tt::tt_metal::distributed::MeshDevice* device = device_;

    auto operation = [&device]() {
        // Create tensors INSIDE the capture
        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array2D{32, 64}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));

        const auto tensor_a = ttnn::create_device_tensor(tensor_spec, device);
        const auto tensor_b = ttnn::create_device_tensor(tensor_spec, device);

        // Perform subtract operations in different orders
        const auto output_tensor_1 = ttnn::subtract(tensor_a, tensor_b, std::nullopt, std::nullopt);
        const auto output_tensor_2 = ttnn::subtract(tensor_b, tensor_a, std::nullopt, std::nullopt);
    };

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        operation();
        trace = capture.end_graph_capture();
    }

    // Note: High-level function tracing (ttnn::subtract) was removed from decorators.hpp
    // This test is disabled as it tests a removed feature
    GTEST_SKIP()
        << "High-level function tracing was removed - argument order testing at function level is no longer available";

    // Find all subtract operations in the trace (code below is unreachable but kept for reference)
    std::vector<nlohmann::json> subtract_ops;
    for (const auto& node : trace) {
        if (node["node_type"] == "function_start" &&
            node["params"]["name"].get<std::string>().find("subtract") != std::string::npos) {
            subtract_ops.push_back(node);
        }
    }

    ASSERT_EQ(subtract_ops.size(), 2);
    ASSERT_TRUE(subtract_ops[0].contains("input_tensors"));
    ASSERT_TRUE(subtract_ops[1].contains("input_tensors"));

    // Get tensor counters for tensor_a and tensor_b
    int tensor_a_counter = -1, tensor_b_counter = -1;
    for (const auto& node : trace) {
        if (node["node_type"] == "tensor" && node["params"].contains("tensor_id")) {
            if (tensor_a_counter == -1) {
                tensor_a_counter = node["counter"];
            } else if (tensor_b_counter == -1) {
                tensor_b_counter = node["counter"];
                break;
            }
        }
    }

    ASSERT_NE(tensor_a_counter, -1);
    ASSERT_NE(tensor_b_counter, -1);

    // First subtract(a, b) should have input_tensors = [a, b]
    auto first_input_tensors = subtract_ops[0]["input_tensors"];
    ASSERT_EQ(first_input_tensors.size(), 2);
    EXPECT_EQ(first_input_tensors[0].get<int>(), tensor_a_counter);
    EXPECT_EQ(first_input_tensors[1].get<int>(), tensor_b_counter);

    // Second subtract(b, a) should have input_tensors = [b, a]
    auto second_input_tensors = subtract_ops[1]["input_tensors"];
    ASSERT_EQ(second_input_tensors.size(), 2);
    EXPECT_EQ(second_input_tensors[0].get<int>(), tensor_b_counter);
    EXPECT_EQ(second_input_tensors[1].get<int>(), tensor_a_counter);

    // Verify the two subtract operations have different input patterns (argument order matters!)
    EXPECT_NE(first_input_tensors, second_input_tensors);

    // Verify that subtract(a, b) has reversed order compared to subtract(b, a)
    EXPECT_EQ(first_input_tensors[0], second_input_tensors[1]);
    EXPECT_EQ(first_input_tensors[1], second_input_tensors[0]);
}

class DurationTrackingTest : public ttnn::TTNNFixtureWithDevice,
                             public testing::WithParamInterface<tt::tt_metal::IGraphProcessor::RunMode> {};

TEST_P(DurationTrackingTest, DurationTracking) {
    auto run_mode = GetParam();

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(run_mode);

        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 4, 512, 512}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);
        const auto output_tensor = ttnn::softmax(input_tensor, -1);

        trace = capture.end_graph_capture();
    }

    // Find function_start and function_end nodes
    bool found_function_start = false;
    bool found_end_with_duration = false;
    bool found_capture_end_with_duration = false;

    for (const auto& node : trace) {
        if (node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeFunctionStart) {
            found_function_start = true;
        }
        if (node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeFunctionEnd) {
            if (node.contains(ttnn::graph::kDurationNs)) {
                auto duration = node.at(ttnn::graph::kDurationNs).get<uint64_t>();
                EXPECT_GE(duration, 0u);
                found_end_with_duration = true;
            }
        }
        if (node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeCaptureEnd) {
            if (node.contains(ttnn::graph::kDurationNs)) {
                auto total_duration = node.at(ttnn::graph::kDurationNs).get<uint64_t>();
                EXPECT_GE(total_duration, 0u);
                found_capture_end_with_duration = true;
            }
        }
    }

    EXPECT_TRUE(found_function_start);
    EXPECT_TRUE(found_end_with_duration);
    EXPECT_TRUE(found_capture_end_with_duration);

    ASSERT_FALSE(trace.empty());
    EXPECT_EQ(trace[0].at(ttnn::graph::kNodeType), ttnn::graph::kNodeCaptureStart);
}

INSTANTIATE_TEST_SUITE_P(
    DurationTracking,
    DurationTrackingTest,
    ::testing::Values(
        tt::tt_metal::IGraphProcessor::RunMode::NO_DISPATCH, tt::tt_metal::IGraphProcessor::RunMode::NORMAL),
    [](const testing::TestParamInfo<tt::tt_metal::IGraphProcessor::RunMode>& info) {
        switch (info.param) {
            case tt::tt_metal::IGraphProcessor::RunMode::NO_DISPATCH: return "NO_DISPATCH";
            case tt::tt_metal::IGraphProcessor::RunMode::NORMAL: return "NORMAL";
            default: return "UNKNOWN";
        }
    });

// Test full tensor info capture (dtype, layout, memory_config, device_id, address, buffer_type)
class TensorInfoTest : public ttnn::TTNNFixtureWithDevice,
                       public testing::WithParamInterface<tt::tt_metal::IGraphProcessor::RunMode> {};

TEST_P(TensorInfoTest, FullTensorInfoCaptured) {
    auto run_mode = GetParam();

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(run_mode);

        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

        trace = capture.end_graph_capture();
    }

    // Find tensor nodes and verify they have full info
    bool found_tensor_with_full_info = false;
    for (const auto& node : trace) {
        if (node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeTensor) {
            const auto& params = node.at(ttnn::graph::kParams);

            // Required fields
            ASSERT_TRUE(params.contains(ttnn::graph::kShape));
            ASSERT_TRUE(params.contains(ttnn::graph::kTensorId));

            // Device tensors record a buffer type even without a backing buffer; host tensors record none
            ASSERT_TRUE(params.contains(ttnn::graph::kStorageType));
            const auto storage_type = params.at(ttnn::graph::kStorageType).get<std::string>();
            if (storage_type == "DEVICE") {
                EXPECT_TRUE(params.contains(ttnn::graph::kBufferType));
                EXPECT_TRUE(params.contains(ttnn::graph::kMemoryConfig));
            } else {
                EXPECT_EQ(storage_type, "HOST");
                EXPECT_FALSE(params.contains(ttnn::graph::kBufferType));
            }

            // Check for extended tensor info
            if (params.contains(ttnn::graph::kDtype)) {
                found_tensor_with_full_info = true;

                // dtype should be a string like "DataType::BFLOAT16"
                EXPECT_TRUE(params.at(ttnn::graph::kDtype).is_string());
                std::string dtype = params.at(ttnn::graph::kDtype).get<std::string>();
                EXPECT_FALSE(dtype.empty());

                // layout should be present
                ASSERT_TRUE(params.contains(ttnn::graph::kLayout));
                EXPECT_TRUE(params.at(ttnn::graph::kLayout).is_string());

                // For device tensors, these fields should be present
                if (params.contains(ttnn::graph::kDeviceId)) {
                    EXPECT_TRUE(params.at(ttnn::graph::kDeviceId).is_number());

                    ASSERT_TRUE(params.contains(ttnn::graph::kAddress));
                    EXPECT_TRUE(params.at(ttnn::graph::kAddress).is_number());

                    ASSERT_TRUE(params.contains(ttnn::graph::kBufferType));
                    EXPECT_TRUE(params.at(ttnn::graph::kBufferType).is_number());

                    ASSERT_TRUE(params.contains(ttnn::graph::kMemoryConfig));
                    EXPECT_TRUE(params.at(ttnn::graph::kMemoryConfig).is_string());
                }
            }
        }
    }

    EXPECT_TRUE(found_tensor_with_full_info)
        << "Expected at least one tensor node with full info (dtype, layout, etc.)";
}

// A device tensor without a backing buffer still records the buffer type its memory config declares
TEST_P(TensorInfoTest, DeallocatedDeviceTensorKeepsBufferType) {
    auto run_mode = GetParam();

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    auto tensor = ttnn::create_device_tensor(tensor_spec, device_);
    tensor.deallocate(/*force=*/true);
    ASSERT_FALSE(tensor.is_allocated());

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(run_mode);
        // Report the tensor as an input the way operations do; no operation accepts a deallocated tensor
        const auto& deallocated = tensor;
        tt::tt_metal::GraphTracker::instance().track_function_start("probe", deallocated);
        tt::tt_metal::GraphTracker::instance().track_function_end();
        trace = capture.end_graph_capture();
    }

    const auto node = std::find_if(trace.begin(), trace.end(), [&](const nlohmann::json& n) {
        return n.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeTensor &&
               n.at(ttnn::graph::kParams).at(ttnn::graph::kTensorId).get<std::uint64_t>() == tensor.tensor_id;
    });
    ASSERT_NE(node, trace.end()) << "Expected a tensor node for the deallocated tensor";

    const auto& params = node->at(ttnn::graph::kParams);
    EXPECT_EQ(params.at(ttnn::graph::kStorageType), "DEVICE");
    EXPECT_TRUE(params.contains(ttnn::graph::kMemoryConfig));
    EXPECT_FALSE(params.contains(ttnn::graph::kAddress));
    EXPECT_EQ(params.at(ttnn::graph::kBufferType).get<int>(), static_cast<int>(tt::tt_metal::BufferType::L1));
}

INSTANTIATE_TEST_SUITE_P(
    TensorInfoTest,
    TensorInfoTest,
    ::testing::Values(
        tt::tt_metal::IGraphProcessor::RunMode::NO_DISPATCH, tt::tt_metal::IGraphProcessor::RunMode::NORMAL),
    [](const testing::TestParamInfo<tt::tt_metal::IGraphProcessor::RunMode>& info) {
        switch (info.param) {
            case tt::tt_metal::IGraphProcessor::RunMode::NO_DISPATCH: return "NO_DISPATCH";
            case tt::tt_metal::IGraphProcessor::RunMode::NORMAL: return "NORMAL";
            default: return "UNKNOWN";
        }
    });

// Every ttnn::to_string call must close its function scope, whatever kind of tensor it prints
TEST_F(TestScopedGraphCapture, ToStringFunctionScopesAreBalanced) {
    ASSERT_EQ(device_->num_devices(), 1);

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 2, 2}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::FLOAT32,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
            ttnn::DRAM_MEMORY_CONFIG));
    const std::vector<float> data = {1.0F, 2.0F, 3.0F, 4.0F};

    const auto host_tensor = ttnn::Tensor::from_vector(data, tensor_spec);
    const auto device_tensor = ttnn::Tensor::from_vector(data, tensor_spec, device_);
    auto deallocated_tensor = ttnn::Tensor::from_vector(data, tensor_spec, device_);
    deallocated_tensor.deallocate(/*force=*/true);
    ASSERT_FALSE(deallocated_tensor.is_allocated());

    constexpr std::string_view kToStringName = "ttnn::to_string";
    std::string device_tensor_string;
    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NORMAL);
        device_tensor_string = ttnn::to_string(device_tensor);
        ttnn::to_string(deallocated_tensor);
        ttnn::to_string(host_tensor);
        trace = capture.end_graph_capture();
    }

    const auto count_named = [&](const char* node_type) {
        return std::count_if(trace.begin(), trace.end(), [&](const nlohmann::json& node) {
            return node.at(ttnn::graph::kNodeType) == node_type &&
                   node.at(ttnn::graph::kParams).at(ttnn::graph::kName).get<std::string>() == kToStringName;
        });
    };
    EXPECT_EQ(count_named(ttnn::graph::kNodeFunctionStart), 3);
    EXPECT_EQ(count_named(ttnn::graph::kNodeFunctionEnd), 3);

    // Single-device meshes print without the per-shard device_id header used for multi-device meshes
    EXPECT_TRUE(device_tensor_string.starts_with("ttnn.Tensor(")) << device_tensor_string;
    EXPECT_EQ(device_tensor_string.find("device_id:"), std::string::npos) << device_tensor_string;
}

// Test report contains cluster_descriptor when devices are present
TEST_F(TestScopedGraphCapture, ReportContainsClusterDescriptor) {
    auto report_path = std::filesystem::temp_directory_path() / "test_cluster_desc_report.json";
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);

        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

        capture.end_graph_capture_to_file(report_path);
    }

    std::ifstream file(report_path);
    ASSERT_TRUE(file.is_open()) << "Failed to open report file";
    nlohmann::json report = nlohmann::json::parse(file);
    std::filesystem::remove(report_path);

    // Check that the report has devices
    ASSERT_TRUE(report.contains(ttnn::graph::kReportDevices));
    const auto& devices = report.at(ttnn::graph::kReportDevices);
    EXPECT_GT(devices.size(), 0u) << "Expected at least one device to be captured";

    if (report.contains("cluster_descriptor")) {
        EXPECT_TRUE(report.at("cluster_descriptor").is_string());
    }
}

TEST_F(TestScopedGraphCapture, ExactBufferTypeAndMaxSizePerBankTest) {
    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);

        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

        trace = capture.end_graph_capture();
    }

    bool found_buffer_allocate = false;
    for (const auto& node : trace) {
        if (node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeBufferAllocate) {
            found_buffer_allocate = true;
            const auto& params = node.at(ttnn::graph::kParams);

            ASSERT_TRUE(params.contains(ttnn::graph::kBufferType)) << "buffer_allocate should contain buffer_type";
            EXPECT_TRUE(params.at(ttnn::graph::kBufferType).is_number_integer());

            ASSERT_TRUE(params.contains(ttnn::graph::kMaxSizePerBank))
                << "buffer_allocate should contain max_size_per_bank";
            auto max_size = params.at(ttnn::graph::kMaxSizePerBank).get<uint64_t>();
            EXPECT_GT(max_size, 0u);
        }
    }
    EXPECT_TRUE(found_buffer_allocate) << "Expected at least one buffer_allocate node";
}

TEST_F(TestScopedGraphCapture, PerOperationBuffersInReportTest) {
    auto report_path = std::filesystem::temp_directory_path() / "test_per_op_buffers_report.json";
    {
        ttnn::graph::GraphProcessor::enable_detailed_buffer_tracing();
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NORMAL);

        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);
        const auto output_tensor = ttnn::softmax(input_tensor, -1);

        capture.end_graph_capture_to_file(report_path);
        ttnn::graph::GraphProcessor::disable_detailed_buffer_tracing();
    }

    std::ifstream file(report_path);
    ASSERT_TRUE(file.is_open()) << "Failed to open report file";
    nlohmann::json report = nlohmann::json::parse(file);
    std::filesystem::remove(report_path);

    ASSERT_TRUE(report.contains("per_operation_buffers"))
        << "Report should contain per_operation_buffers when detailed tracing is enabled";
    const auto& per_op = report.at("per_operation_buffers");
    EXPECT_TRUE(per_op.is_object());
    EXPECT_GT(per_op.size(), 0u) << "Expected at least one operation's buffer snapshot";

    for (const auto& [op_counter, bufs] : per_op.items()) {
        EXPECT_TRUE(bufs.is_array());
        for (const auto& buf : bufs) {
            EXPECT_TRUE(buf.contains("device_id"));
            EXPECT_TRUE(buf.contains("address"));
            EXPECT_TRUE(buf.contains("max_size_per_bank"));
            EXPECT_TRUE(buf.contains("buffer_type"));
            EXPECT_TRUE(buf.contains("buffer_layout"));
        }
    }
}

TEST_F(TestScopedGraphCapture, DeallocateContainsBufferTypeTest) {
    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NORMAL);

        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);
        const auto output_tensor = ttnn::softmax(input_tensor, -1);

        trace = capture.end_graph_capture();
    }

    for (const auto& node : trace) {
        if (node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeBufferDeallocate) {
            const auto& params = node.at(ttnn::graph::kParams);
            EXPECT_TRUE(params.contains(ttnn::graph::kBufferType)) << "buffer_deallocate should contain buffer_type";
            if (params.contains(ttnn::graph::kBufferType)) {
                EXPECT_TRUE(params.at(ttnn::graph::kBufferType).is_number_integer());
            }
            EXPECT_TRUE(params.contains(ttnn::graph::kAddress)) << "buffer_deallocate should contain address";
        }
    }

    // Verify buffer_allocate events also carry buffer_type (stronger check)
    bool found_alloc = false;
    for (const auto& node : trace) {
        if (node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeBufferAllocate) {
            found_alloc = true;
            const auto& params = node.at(ttnn::graph::kParams);
            ASSERT_TRUE(params.contains(ttnn::graph::kBufferType));
            ASSERT_TRUE(params.contains(ttnn::graph::kAddress));
        }
    }
    EXPECT_TRUE(found_alloc) << "Expected at least one buffer_allocate node";
}

namespace {

std::vector<nlohmann::json> function_starts_with_factory(const nlohmann::json& trace) {
    std::vector<nlohmann::json> nodes;
    std::copy_if(trace.begin(), trace.end(), std::back_inserter(nodes), [](const auto& node) {
        return node.at(ttnn::graph::kNodeType) == ttnn::graph::kNodeFunctionStart &&
               node.at(ttnn::graph::kParams).contains(ttnn::graph::kProgramFactoryType);
    });
    return nodes;
}

std::vector<nlohmann::json> function_starts_named(const std::vector<nlohmann::json>& nodes, std::string_view needle) {
    std::vector<nlohmann::json> filtered;
    std::copy_if(nodes.begin(), nodes.end(), std::back_inserter(filtered), [needle](const auto& node) {
        const auto name = node.at(ttnn::graph::kParams).at(ttnn::graph::kName).template get<std::string>();
        return name.find(needle) != std::string::npos;
    });
    return filtered;
}

bool looks_like_hex(const std::string& value) {
    return !value.empty() && std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isxdigit(c); });
}

class CustomCaptureProcessor : public tt::tt_metal::IGraphProcessor {};

struct ScopedCustomCaptureProcessor {
    explicit ScopedCustomCaptureProcessor(std::shared_ptr<tt::tt_metal::IGraphProcessor> processor) :
        processor_(std::move(processor)) {
        tt::tt_metal::GraphTracker::instance().push_processor(processor_);
    }
    ~ScopedCustomCaptureProcessor() { tt::tt_metal::GraphTracker::instance().pop_processor(); }

    ScopedCustomCaptureProcessor(const ScopedCustomCaptureProcessor&) = delete;
    ScopedCustomCaptureProcessor& operator=(const ScopedCustomCaptureProcessor&) = delete;
    ScopedCustomCaptureProcessor(ScopedCustomCaptureProcessor&&) = delete;
    ScopedCustomCaptureProcessor& operator=(ScopedCustomCaptureProcessor&&) = delete;

private:
    std::shared_ptr<tt::tt_metal::IGraphProcessor> processor_;
};

}  // namespace

TEST_F(TestScopedGraphCapture, ProgramFactoryTypeOnDeviceOp) {
    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        [[maybe_unused]] const auto output_tensor = ttnn::softmax(input_tensor, -1);
        trace = capture.end_graph_capture();
    }

    auto factory_nodes = function_starts_with_factory(trace);
    ASSERT_FALSE(factory_nodes.empty()) << "Expected a device-op function_start with program_factory_type";
    for (const auto& node : factory_nodes) {
        const auto& params = node.at(ttnn::graph::kParams);
        const auto factory_type = params.at(ttnn::graph::kProgramFactoryType).get<std::string>();
        EXPECT_FALSE(factory_type.empty());
        EXPECT_NE(factory_type.find("::"), std::string::npos) << factory_type;
        ASSERT_TRUE(params.contains(ttnn::graph::kProgramFactoryIndex));
        EXPECT_TRUE(params.at(ttnn::graph::kProgramFactoryIndex).is_number_integer());
        ASSERT_TRUE(params.contains(ttnn::graph::kProgramCacheHit));
        EXPECT_TRUE(params.at(ttnn::graph::kProgramCacheHit).is_boolean());
    }
}

TEST_F(TestScopedGraphCapture, ProgramFactoryIndexDiffersAcrossPadVariants) {
    const auto tile_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto rm_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
            ttnn::L1_MEMORY_CONFIG));
    const auto tile_input = ttnn::create_device_tensor(tile_spec, device_);
    const auto rm_input = ttnn::create_device_tensor(rm_spec, device_);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        [[maybe_unused]] const auto tiled =
            ttnn::pad(tile_input, ttnn::Array4D{1, 1, 64, 64}, ttnn::Array4D{0, 0, 0, 0}, 0.0f, true);
        [[maybe_unused]] const auto row_major =
            ttnn::pad(rm_input, ttnn::Array4D{1, 1, 32, 40}, ttnn::Array4D{0, 0, 0, 0}, 0.0f, true);
        trace = capture.end_graph_capture();
    }

    auto factory_nodes = function_starts_with_factory(trace);
    auto pad_nodes = function_starts_named(factory_nodes, "Pad");
    ASSERT_GE(pad_nodes.size(), 2u);
    std::string type_a = pad_nodes[0].at(ttnn::graph::kParams).at(ttnn::graph::kProgramFactoryType).get<std::string>();
    std::string type_b = pad_nodes[1].at(ttnn::graph::kParams).at(ttnn::graph::kProgramFactoryType).get<std::string>();
    auto index_a = pad_nodes[0].at(ttnn::graph::kParams).at(ttnn::graph::kProgramFactoryIndex).get<int64_t>();
    auto index_b = pad_nodes[1].at(ttnn::graph::kParams).at(ttnn::graph::kProgramFactoryIndex).get<int64_t>();
    EXPECT_NE(type_a, type_b) << type_a << " vs " << type_b;
    EXPECT_NE(index_a, index_b);
    EXPECT_NE(type_a.find("Pad"), std::string::npos) << type_a;
    EXPECT_NE(type_b.find("Pad"), std::string::npos) << type_b;
}

TEST_F(TestScopedGraphCapture, ProgramCacheHitFalseThenTrueInNormalMode) {
    device_->clear_program_cache();
    device_->enable_program_cache();

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NORMAL);
        [[maybe_unused]] const auto first = ttnn::softmax(input_tensor, -1);
        [[maybe_unused]] const auto second = ttnn::softmax(input_tensor, -1);
        trace = capture.end_graph_capture();
    }

    auto factory_nodes = function_starts_with_factory(trace);
    auto softmax_nodes = function_starts_named(factory_nodes, "Softmax");
    ASSERT_GE(softmax_nodes.size(), 2u);
    EXPECT_FALSE(softmax_nodes[0].at(ttnn::graph::kParams).at(ttnn::graph::kProgramCacheHit).get<bool>());
    EXPECT_TRUE(softmax_nodes[1].at(ttnn::graph::kParams).at(ttnn::graph::kProgramCacheHit).get<bool>());
}

TEST_F(TestScopedGraphCapture, ProgramCacheHitStaysFalseInNoDispatch) {
    device_->clear_program_cache();
    device_->enable_program_cache();

    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        [[maybe_unused]] const auto first = ttnn::softmax(input_tensor, -1);
        [[maybe_unused]] const auto second = ttnn::softmax(input_tensor, -1);
        trace = capture.end_graph_capture();
    }

    auto factory_nodes = function_starts_with_factory(trace);
    auto softmax_nodes = function_starts_named(factory_nodes, "Softmax");
    ASSERT_GE(softmax_nodes.size(), 2u);
    EXPECT_FALSE(softmax_nodes[0].at(ttnn::graph::kParams).at(ttnn::graph::kProgramCacheHit).get<bool>());
    EXPECT_FALSE(softmax_nodes[1].at(ttnn::graph::kParams).at(ttnn::graph::kProgramCacheHit).get<bool>());
}

TEST_F(TestScopedGraphCapture, NestedCapturesShareProgramFactoryIdentity) {
    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

    nlohmann::json inner_trace;
    nlohmann::json outer_trace;
    {
        auto outer = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        {
            auto inner = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
            [[maybe_unused]] const auto output_tensor = ttnn::softmax(input_tensor, -1);
            inner_trace = inner.end_graph_capture();
        }
        outer_trace = outer.end_graph_capture();
    }

    auto inner_nodes = function_starts_with_factory(inner_trace);
    auto outer_nodes = function_starts_with_factory(outer_trace);
    ASSERT_FALSE(inner_nodes.empty());
    ASSERT_FALSE(outer_nodes.empty());
    const auto& inner_params = inner_nodes[0].at(ttnn::graph::kParams);
    const auto& outer_params = outer_nodes[0].at(ttnn::graph::kParams);
    EXPECT_EQ(inner_params.at(ttnn::graph::kProgramFactoryType), outer_params.at(ttnn::graph::kProgramFactoryType));
    EXPECT_EQ(inner_params.at(ttnn::graph::kProgramFactoryIndex), outer_params.at(ttnn::graph::kProgramFactoryIndex));
    EXPECT_EQ(inner_params.at(ttnn::graph::kProgramCacheHit), outer_params.at(ttnn::graph::kProgramCacheHit));

    nlohmann::json leak_trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        [[maybe_unused]] const auto unused = ttnn::create_device_tensor(tensor_spec, device_);
        leak_trace = capture.end_graph_capture();
    }
    EXPECT_TRUE(function_starts_with_factory(leak_trace).empty());
}

TEST_F(TestScopedGraphCapture, CustomCaptureProcessorDoesNotLeakProgramFactory) {
    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

    {
        ScopedCustomCaptureProcessor custom(std::make_shared<CustomCaptureProcessor>());
        [[maybe_unused]] const auto output_tensor = ttnn::softmax(input_tensor, -1);
    }

    nlohmann::json leak_trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        [[maybe_unused]] const auto unused = ttnn::create_device_tensor(tensor_spec, device_);
        leak_trace = capture.end_graph_capture();
    }
    EXPECT_TRUE(function_starts_with_factory(leak_trace).empty());
}

TEST_F(TestScopedGraphCapture, CustomCaptureProcessorWithGraphProcessorStillRecordsFactory) {
    const auto tensor_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::L1_MEMORY_CONFIG));
    const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);

    ScopedCustomCaptureProcessor custom(std::make_shared<CustomCaptureProcessor>());
    nlohmann::json trace;
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        [[maybe_unused]] const auto output_tensor = ttnn::softmax(input_tensor, -1);
        trace = capture.end_graph_capture();
    }
    EXPECT_FALSE(function_starts_with_factory(trace).empty());
}

TEST_F(TestScopedGraphCapture, ReportMetadataContainsCaptureTimeGitIdentity) {
    auto report_path = std::filesystem::temp_directory_path() / "test_git_identity_report.json";
    {
        auto capture = ttnn::graph::ScopedGraphCapture(IGraphProcessor::RunMode::NO_DISPATCH);
        const auto tensor_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 1, 32, 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::L1_MEMORY_CONFIG));
        const auto input_tensor = ttnn::create_device_tensor(tensor_spec, device_);
        capture.end_graph_capture_to_file(report_path);
    }

    std::ifstream file(report_path);
    ASSERT_TRUE(file.is_open());
    nlohmann::json report = nlohmann::json::parse(file);
    std::filesystem::remove(report_path);

    ASSERT_TRUE(report.contains(ttnn::graph::kReportMetadata));
    const auto& metadata = report.at(ttnn::graph::kReportMetadata);
    ASSERT_TRUE(metadata.contains(ttnn::graph::kReportGitSha));
    ASSERT_TRUE(metadata.contains(ttnn::graph::kReportGitShaShort));
    ASSERT_TRUE(metadata.contains(ttnn::graph::kReportGitVersion));
    ASSERT_TRUE(metadata.contains(ttnn::graph::kReportBuildType));
    ASSERT_TRUE(metadata.contains(ttnn::graph::kReportGitDirty));
    const auto git_sha = metadata.at(ttnn::graph::kReportGitSha).get<std::string>();
    const auto git_sha_short = metadata.at(ttnn::graph::kReportGitShaShort).get<std::string>();
    EXPECT_TRUE(looks_like_hex(git_sha));
    EXPECT_TRUE(looks_like_hex(git_sha_short));
    EXPECT_GT(git_sha.size(), git_sha_short.size());
    EXPECT_GE(git_sha.size(), 40u);
    EXPECT_FALSE(metadata.at(ttnn::graph::kReportGitVersion).get<std::string>().empty());
    EXPECT_FALSE(metadata.at(ttnn::graph::kReportBuildType).get<std::string>().empty());
    EXPECT_NE(metadata.at(ttnn::graph::kReportBuildType).get<std::string>(), "Unknown");
    EXPECT_TRUE(metadata.at(ttnn::graph::kReportGitDirty).is_boolean());
}

namespace {

// A capture whose end_capture() throws, as finalizing a capture can.
class ThrowingGraphProcessor : public ttnn::graph::GraphProcessor {
public:
    using ttnn::graph::GraphProcessor::GraphProcessor;
    nlohmann::json end_capture() override { throw std::runtime_error("end_capture failed"); }
};

// Not a capture, like the memory tracker that the first device open in a process leaves on the stack.
class NonCaptureProcessor : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override { return false; }
};

template <typename Function>
void expect_throw_containing(Function&& function, const std::string& expected) {
    try {
        function();
        ADD_FAILURE() << "expected an exception containing: " << expected;
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
    }
}

bool partial_report_left(const std::filesystem::path& report_path) {
    const auto prefix = report_path.filename().string() + ".partial";
    for (const auto& entry : std::filesystem::directory_iterator(report_path.parent_path())) {
        if (entry.path().filename().string().starts_with(prefix)) {
            return true;
        }
    }
    return false;
}

// The tracker's processor stack is per thread and shared by every test in the process: each test starts with no capture
// active and leaves the stack at the depth it found, whatever it popped or failed to pop.
class GraphCaptureEnd : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_FALSE(tracker().is_enabled());
        depth_ = tracker().get_processors().size();
        report_dir_ =
            std::filesystem::temp_directory_path() / ("graph_capture_end_test_" + std::to_string(::getpid()) + "_" +
                                                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::remove_all(report_dir_);
        std::filesystem::create_directories(report_dir_);
    }

    void TearDown() override {
        while (tracker().get_processors().size() > depth_) {
            tracker().pop_processor();
        }
        std::filesystem::remove_all(report_dir_);
    }

    static tt::tt_metal::GraphTracker& tracker() { return tt::tt_metal::GraphTracker::instance(); }

    std::size_t depth_ = 0;
    std::filesystem::path report_dir_;
};

TEST_F(GraphCaptureEnd, EndingWithNoActiveCaptureThrowsAndPopsNothing) {
    auto bystander = std::make_shared<NonCaptureProcessor>();
    tracker().push_processor(bystander);

    expect_throw_containing([] { ttnn::graph::GraphProcessor::end_graph_capture(); }, "no graph capture is active");
    expect_throw_containing(
        [this] { ttnn::graph::GraphProcessor::end_graph_capture_to_file(report_dir_ / "report.json"); },
        "no graph capture is active");

    EXPECT_EQ(tracker().get_processors().size(), depth_ + 1);
    EXPECT_EQ(tracker().get_processors().back(), bystander);
    EXPECT_FALSE(std::filesystem::exists(report_dir_ / "report.json"));
}

TEST_F(GraphCaptureEnd, CaptureEndsWhenFinalizingItThrows) {
    tracker().push_processor(std::make_shared<ThrowingGraphProcessor>(tt::tt_metal::IGraphProcessor::RunMode::NORMAL));

    expect_throw_containing([] { ttnn::graph::GraphProcessor::end_graph_capture(); }, "end_capture failed");

    EXPECT_EQ(tracker().get_processors().size(), depth_);
    EXPECT_FALSE(tracker().is_enabled());
}

TEST_F(GraphCaptureEnd, CaptureEndsWhenTheReportCannotBeWritten) {
    const auto report_path = report_dir_ / "report.json";
    std::filesystem::create_directories(report_path);  // A directory where the report should go: the rename fails.
    ttnn::graph::GraphProcessor::begin_graph_capture(tt::tt_metal::IGraphProcessor::RunMode::NORMAL);

    expect_throw_containing(
        [&] { ttnn::graph::GraphProcessor::end_graph_capture_to_file(report_path); },
        "Failed to move graph report into place");

    EXPECT_EQ(tracker().get_processors().size(), depth_);
    EXPECT_FALSE(tracker().is_enabled());
    EXPECT_FALSE(partial_report_left(report_path));
}

TEST_F(GraphCaptureEnd, CaptureEndsAndNoPartialReportIsLeftWhenTheReportCannotBeSerialized) {
    const auto report_path = report_dir_ / "report.json";
    ttnn::graph::GraphProcessor::begin_graph_capture(tt::tt_metal::IGraphProcessor::RunMode::NORMAL);
    // Not valid UTF-8, so dumping the report throws partway through writing it.
    tracker().track_function_start("op_\xff_name");
    tracker().track_function_end();

    EXPECT_THROW(ttnn::graph::GraphProcessor::end_graph_capture_to_file(report_path), std::exception);

    EXPECT_EQ(tracker().get_processors().size(), depth_);
    EXPECT_FALSE(tracker().is_enabled());
    EXPECT_FALSE(std::filesystem::exists(report_path));
    EXPECT_FALSE(partial_report_left(report_path));
}

// A device opened after begin_graph_capture (tt-train's MemoryUsageTracker begins its capture before tt-train opens
// the device) leaves its memory tracker above the capture. Ending the capture ends that capture and keeps the tracker.
TEST_F(GraphCaptureEnd, CaptureUnderAnotherProcessorIsEndedAndTheProcessorAboveIsKept) {
    const auto report_path = report_dir_ / "report.json";
    auto below = std::make_shared<NonCaptureProcessor>();
    tracker().push_processor(below);
    ttnn::graph::GraphProcessor::begin_graph_capture(tt::tt_metal::IGraphProcessor::RunMode::NORMAL);
    ttnn::graph::GraphProcessor::begin_graph_capture(tt::tt_metal::IGraphProcessor::RunMode::NORMAL);
    auto above = std::make_shared<NonCaptureProcessor>();
    tracker().push_processor(above);
    auto top = std::make_shared<NonCaptureProcessor>();
    tracker().push_processor(top);

    // The inner capture first, then the outer one, each from under the two processors pushed after it.
    EXPECT_TRUE(ttnn::graph::GraphProcessor::end_graph_capture().is_array());
    EXPECT_TRUE(tracker().is_enabled());
    ttnn::graph::GraphProcessor::end_graph_capture_to_file(report_path);

    EXPECT_FALSE(tracker().is_enabled());
    EXPECT_TRUE(std::filesystem::exists(report_path));
    const std::vector<std::shared_ptr<tt::tt_metal::IGraphProcessor>> expected = {below, above, top};
    const auto& processors = tracker().get_processors();
    ASSERT_EQ(processors.size(), depth_ + expected.size());
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), processors.end() - expected.size()));
}

TEST_F(GraphCaptureEnd, CaptureUnderAnotherProcessorEndsWhenTheReportCannotBeWritten) {
    const auto report_path = report_dir_ / "report.json";
    std::filesystem::create_directories(report_path);  // A directory where the report should go: the rename fails.
    ttnn::graph::GraphProcessor::begin_graph_capture(tt::tt_metal::IGraphProcessor::RunMode::NORMAL);
    auto above = std::make_shared<NonCaptureProcessor>();
    tracker().push_processor(above);

    expect_throw_containing(
        [&] { ttnn::graph::GraphProcessor::end_graph_capture_to_file(report_path); },
        "Failed to move graph report into place");

    EXPECT_FALSE(tracker().is_enabled());
    EXPECT_EQ(tracker().get_processors().size(), depth_ + 1);
    EXPECT_EQ(tracker().get_processors().back(), above);
}

}  // namespace
