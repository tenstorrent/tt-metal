// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/graph/graph_trace_utils.hpp"

#include <cstdint>
#include <cstdlib>  // std::strtoul
#include <string>
#include <unordered_map>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "ttnn/graph/graph_consts.hpp"
#include "ttnn/graph/graph_processor.hpp"
#include "ttnn/graph/levelized_graph.hpp"
#include <tt_stl/assert.hpp>

namespace ttnn::graph {

namespace {

int64_t json_to_int(const nlohmann::json& v) {
    if (v.is_number()) {
        return v.get<int64_t>();
    }
    return std::stoll(v.get<std::string>());
}

ttnn::Shape parse_shape(std::string_view shape_string) {
    // Extract shape values from string like "ttnn.Shape([1, 3, 32, 32])"
    auto start = shape_string.find('[') + 1;
    auto end = shape_string.find(']');
    std::string_view shape_values = shape_string.substr(start, end - start);

    // Vector to hold the parsed shape values
    ttsl::SmallVector<uint32_t> shape;
    const char* str = shape_values.data();
    const char* end_str = str + shape_values.size();

    while (str < end_str) {
        char* next;
        uint32_t value = std::strtoul(str, &next, 10);
        if (str == next) {
            break;  // no conversion happened
        }
        shape.push_back(value);
        str = next;
        if (*str == ',') {
            ++str;  // skip the comma
        }
        if (*str == ' ') {
            ++str;  // skip spaces, assume a single space
        }
    }

    return ttnn::Shape(std::move(shape));
}
}  // namespace

uint32_t extract_peak_L1_memory_usage(const nlohmann::json& trace) {
    // Circular buffers, dataflow buffers and scratchpads: one program-scope L1 running total.
    uint32_t total_cb = 0;
    uint32_t total_buffer = 0;
    uint32_t peak_memory_usage = 0;
    std::vector<std::string> current_op;
    // Buffer nodes whose bytes are part of total_buffer, with the number of counted allocations
    // still live on each. A per-core L1 tensor on a mesh records one allocation per device on the
    // same buffer node, so each free must release its own device's bytes. A captured trace can also
    // free a buffer that it never allocated (allocated before the capture started, or allocated
    // inside an op whose allocation node the leading scan does not reach), and subtracting those
    // bytes from an unsigned running total wrapped the reported peak to roughly 4 GiB.
    std::unordered_map<int, int> counted_buffer_nodes;

    for (size_t i = 0; i < trace.size(); ++i) {
        const auto& v = trace[i];

        if (v[kNodeType] == kNodeFunctionStart) {
            if (current_op.empty()) {
                while (++i < trace.size()) {
                    const auto& inner_v = trace[i];
                    if (inner_v[kNodeType] == "buffer" && inner_v[kParams][kType] == "L1") {
                        total_buffer += json_to_int(inner_v[kParams][kSize]);
                        ++counted_buffer_nodes[static_cast<int>(i)];
                    } else if (inner_v[kNodeType] == kNodeTensor) {
                        continue;
                    } else {
                        break;
                    }
                }
                --i;  // adjust for loop increment
            }
            current_op.push_back(v[kParams][kName]);
        } else if (v[kNodeType] == kNodeCBAllocate || v[kNodeType] == kNodeScratchpadAllocate) {
            total_cb += json_to_int(v[kParams][kSize]);
        } else if (v[kNodeType] == kNodeDataflowBufferAllocate) {
            // Same program-scope L1 as a CB for a single peak figure; a borrowed buffer's bytes
            // belong to a tensor that is counted in total_buffer.
            if (json_to_int(v[kParams][kBorrowsMemory]) != 1) {
                total_cb += json_to_int(v[kParams][kSize]);
            }
        } else if (v[kNodeType] == kNodeCBDeallocateAll) {
            total_cb = 0;
        } else if (v[kNodeType] == kNodeBufferAllocate && v[kParams][kType] == "L1") {
            total_buffer += json_to_int(v[kParams][kSize]);
            // A live capture records the buffer node as this node's only connection, and a
            // deallocate names that same buffer node.
            if (v.contains(kConnections) && !v[kConnections].empty()) {
                ++counted_buffer_nodes[v[kConnections][0].get<int>()];
            }
        } else if (v[kNodeType] == kNodeBufferDeallocate) {
            auto connection = v[kConnections][0].get<int>();
            auto buffer = trace[connection];
            if (buffer[kParams][kType] == "L1") {
                auto it = counted_buffer_nodes.find(connection);
                if (it != counted_buffer_nodes.end()) {
                    total_buffer -= json_to_int(buffer[kParams][kSize]);
                    if (--it->second == 0) {
                        counted_buffer_nodes.erase(it);
                    }
                }
            }
        } else if (v[kNodeType] == kNodeFunctionEnd) {
            current_op.pop_back();
        }

        peak_memory_usage = std::max(peak_memory_usage, total_cb + total_buffer);
    }

    return peak_memory_usage;
}

std::pair<uint32_t, uint32_t> count_intermediate_and_output_tensors(const nlohmann::json& trace) {
    bool first_begin_found = false;

    std::unordered_set<int> intermediate_tensors;
    std::unordered_set<int> output_tensors;

    // Walk backwards to find the last function_end whose connections include
    // at least one tensor node.  Python wrapper and deallocate function_end
    // nodes connect to non-tensor nodes (other functions or capture_end).
    int last_end_index = -1;
    for (int i = static_cast<int>(trace.size()) - 1; i >= 0; --i) {
        const auto& v = trace[i];
        if (v[kNodeType] != kNodeFunctionEnd) {
            continue;
        }
        for (const auto& conn : v[kConnections]) {
            auto idx = conn.get<int>();
            if (trace[idx][kNodeType] == kNodeTensor) {
                last_end_index = i;
                break;
            }
        }
        if (last_end_index != -1) {
            break;
        }
    }

    for (const auto& v : trace) {
        if (v[kNodeType] == kNodeFunctionStart && !first_begin_found) {
            first_begin_found = true;
        } else if (v[kNodeType] == kNodeFunctionEnd) {
            if (v[kParams][kName] == "create_device_tensor") {
                auto id = v[kConnections][0].get<int>();
                intermediate_tensors.insert(id);
            }
        }
    }

    TT_ASSERT(first_begin_found);
    TT_ASSERT(last_end_index != -1, "No function_end node with tensor connections found");

    auto connections = trace[last_end_index][kConnections].get<std::unordered_set<uint32_t>>();
    for (auto index : connections) {
        if (trace[index][kNodeType] == kNodeTensor) {
            output_tensors.insert(index);
        }
    }

    for (int index : output_tensors) {
        intermediate_tensors.erase(index);
    }

    // Return the counts of intermediate and output tensors
    return {intermediate_tensors.size(), output_tensors.size()};
}

std::vector<std::string> extract_calltrace(const nlohmann::json& trace) {
    std::vector<std::string> op_calls;
    op_calls.reserve(trace.size());
    size_t i = 0;

    while (i < trace.size()) {
        const auto& v = trace[i];
        i++;

        if (v[kNodeType] == kNodeFunctionStart) {
            op_calls.push_back(v[kParams][kName]);
        }
    }

    return op_calls;
}

nlohmann::json extract_levelized_graph(const nlohmann::json& trace, size_t max_level) {
    LevelizedGraph levelized_graph(trace, max_level);
    return levelized_graph.to_json();
}

std::vector<OperationInfo> extract_arguments(const nlohmann::json& trace) {
    std::vector<OperationInfo> operations;
    operations.reserve(trace.size());
    size_t i = 0;
    while (i < trace.size()) {
        const auto& v = trace[i];
        i++;
        OperationInfo info;
        if (!v[kArguments].empty()) {
            info.operation_name = v[kParams][kName];
            info.arguments = v[kArguments];
            operations.push_back(std::move(info));
        }
    }

    return operations;
}

std::unordered_set<uint32_t> extract_output_tensors(const nlohmann::json& trace) {
    // Find the last function_end node whose connections include a tensor node.
    // Python wrapper and deallocate function_end nodes connect to non-tensor
    // nodes (other functions or capture_end).
    auto find_function_end_node = [](const auto& trace) -> const nlohmann::json& {
        for (int i = trace.size() - 1; i >= 0; --i) {
            const auto& v = trace[i];
            if (v[kNodeType] != kNodeFunctionEnd) {
                continue;
            }
            for (const auto& conn : v[kConnections]) {
                if (trace[conn.template get<int>()][kNodeType] == kNodeTensor) {
                    return v;
                }
            }
        }
        TT_THROW("No function_end node with tensor connections found in the trace");
    };

    const auto& function_end_node = find_function_end_node(trace);

    // Lambda to extract output tensors from the 'function_end' node
    auto extract_output_tensors = [&trace](const nlohmann::json& function_end_node) {
        std::unordered_set<uint32_t> output;
        auto connections = function_end_node[kConnections].get<std::unordered_set<uint32_t>>();
        for (const auto& output_id : connections) {
            const auto& output_node = trace[output_id];
            if (output_node[kNodeType] == kNodeTensor) {
                output.insert(output_id);
            }
        }
        return output;
    };

    const auto output_tensors = extract_output_tensors(function_end_node);
    return output_tensors;
}

std::vector<TensorInfo> extract_output_info(const nlohmann::json& trace) {
    std::vector<TensorInfo> output;
    auto output_tensors = extract_output_tensors(trace);
    output.reserve(output_tensors.size());

    for (const auto& node : trace) {
        if (node[kNodeType] != kNodeBuffer) {
            continue;
        }

        auto connections = node[kConnections].get<std::unordered_set<uint32_t>>();
        for (const auto& tensor_id : connections) {
            if (!output_tensors.contains(tensor_id)) {
                continue;
            }

            const auto type =
                node[kParams][kType] == "L1" ? tt::tt_metal::BufferType::L1 : tt::tt_metal::BufferType::DRAM;
            const auto size = json_to_int(node[kParams][kSize]);

            const auto& tensor = trace[tensor_id];
            const std::string shape_string = tensor[kParams][kShape];
            const auto shape = parse_shape(shape_string);

            output.emplace_back(TensorInfo{.shape = shape, .size = size, .type = type});
        }
    }

    return output;
}

uint32_t extract_l1_output_buffer_allocation_size_per_core(const Tensor& output_tensor) {
    tt::tt_metal::Buffer* buffer = output_tensor.buffer();
    if (buffer->is_dram()) {
        TT_THROW("No L1 allocation. Tensor is in DRAM");
    }

    // aligned_size_per_bank() returns the actual padded per-bank allocation,
    // matching what the runtime allocator reserves. buffer->size() is the
    // unpadded logical tensor size, which underestimates sharded buffers whose
    // shard rows are padded to tile boundaries.
    return buffer->aligned_size_per_bank();
}

uint32_t extract_l1_buffer_allocation_peak_size_per_core(const nlohmann::json& trace) {
    return extract_resource_usage_per_core(trace).peak_l1;
}

uint32_t extract_circular_buffers_peak_size_per_core(const nlohmann::json& trace) {
    return extract_resource_usage_per_core(trace).peak_cb;
}

// calculate the size of buffer allocated/deallocated on each core
static uint32_t calculate_buffer_allocation_size(const nlohmann::json& node) {
    return json_to_int(node.at(kParams).at(kMaxSizePerBank));
}

uint32_t extract_peak_memory_usage(const nlohmann::json& trace) {
    return extract_resource_usage_per_core(trace).peak_total;
}

PeakMemoryUsagePerCore extract_resource_usage_per_core(const nlohmann::json& trace) {
    size_t current_cb = 0, peak_cb = 0;
    size_t current_l1 = 0, peak_l1 = 0;
    // Program-scope L1 of a Metal 2.0 program, tracked per kind. Released together with the CBs.
    size_t current_dfb = 0, peak_dfb = 0;
    size_t current_scratchpad = 0, peak_scratchpad = 0;
    size_t current_total = 0, peak_total = 0;

    size_t counter_expected = 0;
    for (const auto& node : trace) {
        // expect a trace to be sorted by counter (execution order)
        if (node.at(kCounter).get<size_t>() == counter_expected) {
            counter_expected++;
        } else {
            TT_THROW("Graph trace counter/execution out of order");
        }

        if (node.at(kNodeType) == kNodeCBAllocate) {
            bool is_globally_allocated = json_to_int(node.at(kParams).at(kGloballyAllocated)) == 1;
            if (!is_globally_allocated) {
                uint32_t alloc_size = json_to_int(node.at(kParams).at(kSize));
                current_cb += alloc_size;
                peak_cb = std::max(peak_cb, current_cb);
                current_total += alloc_size;
                peak_total = std::max(peak_total, current_total);
            }
        } else if (node.at(kNodeType) == kNodeDataflowBufferAllocate) {
            // A borrowed buffer is a view onto a tensor's L1, which the tensor already reports.
            bool borrows_memory = json_to_int(node.at(kParams).at(kBorrowsMemory)) == 1;
            if (!borrows_memory) {
                uint32_t alloc_size = json_to_int(node.at(kParams).at(kSize));
                current_dfb += alloc_size;
                peak_dfb = std::max(peak_dfb, current_dfb);
                current_total += alloc_size;
                peak_total = std::max(peak_total, current_total);
            }
        } else if (node.at(kNodeType) == kNodeScratchpadAllocate) {
            uint32_t alloc_size = json_to_int(node.at(kParams).at(kSize));
            current_scratchpad += alloc_size;
            peak_scratchpad = std::max(peak_scratchpad, current_scratchpad);
            current_total += alloc_size;
            peak_total = std::max(peak_total, current_total);
        } else if (node.at(kNodeType) == kNodeCBDeallocateAll) {
            current_total -= current_cb + current_dfb + current_scratchpad;
            current_cb = 0;
            current_dfb = 0;
            current_scratchpad = 0;
        } else if (node.at(kNodeType) == kNodeBufferAllocate || node.at(kNodeType) == kNodeBufferDeallocate) {
            if (node.at(kParams).at(kType) == "DRAM") {
                continue;
            }
            size_t alloc_size = calculate_buffer_allocation_size(node);
            if (node.at(kNodeType) == kNodeBufferAllocate) {
                current_l1 += alloc_size;
                peak_l1 = std::max(peak_l1, current_l1);
                current_total += alloc_size;
                peak_total = std::max(peak_total, current_total);
            } else {  // kNodeBufferDeallocate
                current_l1 -= alloc_size;
                current_total -= alloc_size;
            }
        }
    }
    return PeakMemoryUsagePerCore{
        .peak_cb = peak_cb,
        .peak_l1 = peak_l1,
        .peak_dataflow_buffer = peak_dfb,
        .peak_scratchpad = peak_scratchpad,
        .peak_total = peak_total};
}

DRAMUsage extract_dram_usage(const nlohmann::json& trace) {
    DRAMUsage result;
    long long current_buffer = 0;

    for (size_t i = 0; i < trace.size(); ++i) {
        const auto& v = trace[i];

        if (v[kNodeType] == kNodeBufferAllocate && v[kParams][kType] == "DRAM") {
            size_t buffer_size = json_to_int(v[kParams][kSize]);
            current_buffer += buffer_size;
            result.total_allocations += buffer_size;
        } else if (v[kNodeType] == kNodeBufferDeallocate) {
            auto connection = v[kConnections][0].get<int>();
            auto buffer = trace[connection];
            if (buffer[kParams][kType] == "DRAM") {
                size_t buffer_size = json_to_int(buffer[kParams][kSize]);
                current_buffer -= buffer_size;
                result.total_deallocations += buffer_size;
            }
        }

        // Track peak
        result.peak = std::max(result.peak, current_buffer);
    }

    return result;
}

}  // namespace ttnn::graph
