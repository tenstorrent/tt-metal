// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_device_operation_types.hpp"
#include "move_bank_split_program_factory.hpp"

#include <algorithm>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;

uint32_t move_l1_cb_limit(const Tensor& input, const Tensor& output) {
    const auto* device = output.device();
    // Covers the output and every other live L1 buffer; the deallocated input has to be added on its own.
    auto cb_limit =
        static_cast<uint32_t>(device->lowest_occupied_compute_l1_address().value_or(device->l1_size_per_core()));
    if (input.buffer()->buffer_type() == BufferType::L1) {
        cb_limit = std::min(cb_limit, static_cast<uint32_t>(input.mesh_buffer().address()));
    }
    return cb_limit;
}

uint32_t move_bank_split_staging_page_size(const Tensor& input, const Tensor& output) {
    const uint32_t l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*output.device()).node_local_mem_alignment();
    return tt::align(
        input.mesh_buffer().page_size(),
        std::max({l1_alignment, input.buffer()->alignment(), output.buffer()->alignment()}));
}

uint32_t move_bank_split_pages_per_batch(const Tensor& input, const Tensor& output) {
    // Larger batches no longer speed up DRAM moves and start to slow down L1 ones.
    constexpr uint32_t max_pages_per_batch = 4;
    constexpr uint32_t max_batch_bytes = 64 * 1024;
    const uint32_t l1_base_addr = output.device()->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t cb_limit = move_l1_cb_limit(input, output);
    const uint32_t free_bytes = std::min(cb_limit > l1_base_addr ? cb_limit - l1_base_addr : 0, max_batch_bytes);
    return std::clamp(free_bytes / move_bank_split_staging_page_size(input, output), 1u, max_pages_per_batch);
}

void validate_move_bank_split_staging(const Tensor& input, const Tensor& output, uint32_t pages_per_batch) {
    const uint32_t l1_base_addr = output.device()->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t staging_size = pages_per_batch * move_bank_split_staging_page_size(input, output);
    const uint32_t cb_limit = move_l1_cb_limit(input, output);
    TT_FATAL(
        l1_base_addr + staging_size <= cb_limit,
        "ttnn.move: no free L1 below the input and other L1 buffers for a {} B staging CB (L1 base {}, lowest buffer "
        "at {}). The input has already been deallocated.",
        staging_size,
        l1_base_addr,
        cb_limit);
}

ProgramDescriptor MoveBankSplitProgramFactory::create_descriptor(
    const MoveOperationAttributes& operation_attributes,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input_tensor;
    const Tensor& output = tensor_return_value;

    Buffer* src_buffer = input.buffer();
    Buffer* dst_buffer = output.buffer();

    const tt::tt_metal::distributed::MeshDevice* device = output.device();
    const CoreCoord compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;

    // An overlapping destination page only ever covers source pages in its own bank, so a core that owns whole banks
    // needs no synchronization with other cores.
    const uint32_t num_banks = device->allocator()->get_num_banks(dst_buffer->buffer_type());
    const uint32_t num_pages = dst_buffer->num_pages();
    const uint32_t num_grid_cores = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;
    const uint32_t num_cores = std::max(1u, std::min({num_banks, num_pages, num_grid_cores}));

    const uint32_t page_size = input.mesh_buffer().page_size();
    const uint32_t aligned_page_size = move_bank_split_staging_page_size(input, output);
    const uint32_t pages_per_batch = operation_attributes.bank_split_pages_per_batch;
    validate_move_bank_split_staging(input, output, pages_per_batch);

    const CoreRangeSet all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, compute_with_storage_grid_size);

    ProgramDescriptor desc;

    const uint32_t cb_index = 0;
    desc.cbs.push_back(CBDescriptor{
        .total_size = pages_per_batch * aligned_page_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_index),
            .data_format = datatype_to_dataformat_converter(input.dtype()),
            .page_size = aligned_page_size,
        }}},
    });

    std::vector<uint32_t> compile_time_args = {
        cb_index,
        page_size,
        num_banks,
        static_cast<uint32_t>(operation_attributes.backwards),
        pages_per_batch,
        aligned_page_size};
    TensorAccessorArgs(*src_buffer).append_to(compile_time_args);
    TensorAccessorArgs(*dst_buffer).append_to(compile_time_args);

    KernelDescriptor kernel_desc;
    kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/data_movement/move/device/kernels/dataflow/move_interleaved_bank_split.cpp";
    kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kernel_desc.core_ranges = all_cores;
    kernel_desc.compile_time_args = std::move(compile_time_args);
    kernel_desc.config = DataMovementConfigDescriptor{};

    for (uint32_t i = 0; i < num_cores; i++) {
        const CoreCoord core = {i / num_cores_y, i % num_cores_y};
        // Buffer* entries register BufferBindings for src/dst addresses (positions 0/1);
        // the framework patches them on cache hits without rebuilding the descriptor.
        KernelDescriptor::RTArgList runtime_args;
        runtime_args.reserve(5);
        runtime_args.push_back(src_buffer);
        runtime_args.push_back(dst_buffer);
        runtime_args.push_back(i);          // first bank
        runtime_args.push_back(num_cores);  // bank stride
        runtime_args.push_back(num_pages);
        kernel_desc.emplace_runtime_args(core, runtime_args);
    }

    desc.kernels.push_back(std::move(kernel_desc));

    return desc;
}

void MoveBankSplitProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const MoveOperationAttributes& /*operation_attributes*/,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Single kernel, src/dst declared at slots 0/1.
    const uint32_t src_addr = tensor_args.input_tensor.mesh_buffer().address();
    const uint32_t dst_addr = tensor_return_value.mesh_buffer().address();
    for (auto& col : tt::tt_metal::GetRuntimeArgs(program, 0)) {
        for (auto& a : col) {
            if (a.size() < 2) {
                continue;
            }
            a[0] = src_addr;
            a[1] = dst_addr;
        }
    }
}

}  // namespace ttnn::prim
