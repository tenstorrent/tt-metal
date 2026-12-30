// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/ccl/all_broadcast/device/all_broadcast_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn::prim {
void AllBroadcastDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const Tensor& input) {
    const auto& input_tensor = input;

    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "Operands to all_broadcast need to be on device! Storage type: {}",
        static_cast<int>(input_tensor.storage_type()));
    TT_FATAL(input_tensor.is_allocated(), "Operands to all_broadcast need to be allocated in buffers on device!");

    TT_FATAL(
        operation_attributes.num_links > 0,
        "Error, num_links should be more than 0 but has {}",
        operation_attributes.num_links);
    TT_FATAL(
        operation_attributes.num_links <= input_tensor.device()->compute_with_storage_grid_size().y,
        "Worker cores used by links are parallelized over rows");

    TT_FATAL(
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED ||
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED ||
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED ||
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED,
        "Unsupported memory layout {}.",
        input_tensor.memory_config().memory_layout());

    // The writer walks the output with the input's page geometry: the page size and, for row-major
    // width/block-sharded tensors, the pages per row. Reject an output whose pages differ.
    const auto& output_mem_config = operation_attributes.output_mem_config;
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        const auto splits_rows = [](TensorMemoryLayout layout) {
            return layout == TensorMemoryLayout::WIDTH_SHARDED || layout == TensorMemoryLayout::BLOCK_SHARDED;
        };
        TT_FATAL(
            !(splits_rows(input_tensor.memory_config().memory_layout()) ||
              splits_rows(output_mem_config.memory_layout())) ||
                output_mem_config == input_tensor.memory_config(),
            "all_broadcast: a row-major width- or block-sharded input or output needs the output memory config to "
            "match the input's. Input: {}, output: {}",
            input_tensor.memory_config(),
            output_mem_config);
    }
    const auto output_page_size = compute_output_specs(operation_attributes, input).front().compute_page_size_bytes();
    const auto output_aligned_page_size =
        tt::align(output_page_size, input_tensor.device()->allocator()->get_alignment(output_mem_config.buffer_type()));
    TT_FATAL(
        output_aligned_page_size == input_tensor.buffer()->aligned_page_size(),
        "all_broadcast: the output's aligned page size ({} B) must match the input's ({} B). Input: {}, output: {}",
        output_aligned_page_size,
        input_tensor.buffer()->aligned_page_size(),
        input_tensor.memory_config(),
        output_mem_config);
}

ttsl::hash::hash_t AllBroadcastDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const Tensor& input) {
    if (all_broadcast_program_is_row_free(operation_attributes, input)) {
        return tt::tt_metal::operation::hash_operation<AllBroadcastDeviceOperation>(
            operation_attributes, ttnn::operations::common::hash_spec_without_rows(input));
    }
    return tt::tt_metal::operation::hash_operation<AllBroadcastDeviceOperation>(operation_attributes, input);
}

std::vector<tt::tt_metal::TensorSpec> AllBroadcastDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const Tensor& input) {
    const auto& input_tensor = input;
    const auto& shape = input_tensor.logical_shape();
    const uint32_t ring_size = operation_attributes.ring_size;
    std::vector<tt::tt_metal::TensorSpec> output_specs;
    output_specs.reserve(ring_size);
    for (uint32_t i = 0; i < ring_size; ++i) {
        output_specs.push_back(tt::tt_metal::TensorSpec(
            shape,
            tt::tt_metal::TensorLayout(
                input_tensor.dtype(),
                input_tensor.tensor_spec().page_config(),
                operation_attributes.output_mem_config)));
    }
    return output_specs;
}

std::vector<Tensor> AllBroadcastDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const Tensor& input) {
    auto specs = compute_output_specs(operation_attributes, input);
    std::vector<Tensor> outputs;
    outputs.reserve(specs.size());
    for (const auto& spec : specs) {
        outputs.push_back(create_device_tensor(spec, input.device()));
    }
    return outputs;
}

std::vector<tt::tt_metal::TensorTopology> AllBroadcastDeviceOperation::compute_output_topologies(
    const operation_attributes_t& operation_attributes, const Tensor& input) {
    // all_broadcast produces `ring_size` tensors, each carrying the full data of one source device on
    // `cluster_axis` and replicated across the remaining devices on that axis. Every output is therefore
    // Replicate on `cluster_axis` with the other mesh axes inherited from the input. Nothing is concatenated, so
    // the helper's contiguity requirement does not apply (it is the all_reduce / all_broadcast label). No honest
    // label (nullopt, already reported): every output keeps the input's label.
    const auto output_topology =
        ttnn::operations::ccl::common::all_broadcast_output_topology(input, operation_attributes.cluster_axis);
    return std::vector<tt::tt_metal::TensorTopology>(
        operation_attributes.ring_size, output_topology.value_or(input.tensor_topology()));
}

std::vector<ttnn::Tensor> all_broadcast(
    const ttnn::Tensor& input_tensor,
    std::optional<uint32_t> cluster_axis,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    const ttnn::MemoryConfig& output_mem_config,
    uint32_t num_links,
    tt::tt_fabric::Topology topology,
    bool use_l1_small_for_semaphores,
    bool runtime_rows) {
    const auto& tensor_topology = input_tensor.tensor_topology();
    const auto& tensor_topology_shape = tensor_topology.distribution_shape();

    if (!cluster_axis.has_value()) {
        TT_FATAL(
            tensor_topology_shape.is_line_topology(),
            "all_broadcast op is only supported for a linear tensor topology shape");
    }

    uint32_t num_devices = ::ttnn::ccl::get_topological_dimension(input_tensor, cluster_axis);

    TT_FATAL(
        num_devices > 1,
        "all_broadcast op will only work for num_devices > 1, but has {}, shape: {}",
        num_devices,
        tensor_topology_shape);

    log_debug(tt::LogOp, "DEBUG: creating line_fabric with num devices: {}, num links: {}", num_devices, num_links);
    log_debug(tt::LogOp, "DEBUG: line_fabric is created");

    return ttnn::device_operation::launch<AllBroadcastDeviceOperation>(
        AllBroadcastParams{
            .num_links = num_links,
            .ring_size = num_devices,
            .output_mem_config = output_mem_config,
            .cluster_axis = cluster_axis,
            .sub_device_id = sub_device_id,
            .topology = topology,
            .use_l1_small_for_semaphores = use_l1_small_for_semaphores,
            .runtime_rows = runtime_rows},
        input_tensor);
}
}  // namespace ttnn::prim
