// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_sharded_program_factory.hpp"
#include "ttnn/operations/data_movement/move/device/move_device_operation.hpp"

#include <cmath>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/experimental/program_descriptor_patching.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;

ProgramDescriptor MoveShardedProgramFactory::create_descriptor(
    const MoveOperationAttributes& /*operation_attributes*/,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value) {
    using namespace tt::constants;
    const Tensor& input = tensor_args.input_tensor;
    Tensor& output = tensor_return_value;

    const tt::DataFormat cb_data_format = datatype_to_dataformat_converter(input.dtype());
    const auto shard_spec = input.shard_spec().value();
    const auto shard_shape = shard_spec.shape;
    const auto shard_grid = shard_spec.grid;
    const auto& input_shape = input.logical_shape();
    const DataType input_dtype = input.dtype();
    const Layout input_layout = input.layout();
    TT_FATAL(
        input_layout == output.layout() && input_dtype == output.dtype() &&
            shard_shape == output.shard_spec().value().shape && input_shape == output.logical_shape(),
        "Error");
    const uint32_t src_cb_sharded = tt::CBIndex::c_0;
    const uint32_t dst_cb_sharded = tt::CBIndex::c_1;

    const uint32_t total_size_bytes = input.mesh_buffer().aligned_size_per_bank();
    const uint32_t page_size_bytes = input.mesh_buffer().aligned_page_size();

    const auto& src_tensor = input.mesh_tensor();
    const auto& dst_tensor = output.mesh_tensor();

    const uint32_t input_buffer_address = src_tensor.address();
    const uint32_t output_buffer_address = dst_tensor.address();

    const uint32_t move_chunk_size_bytes = output_buffer_address - input_buffer_address;
    TT_FATAL(
        src_tensor.mesh_buffer().alignment() == dst_tensor.mesh_buffer().alignment(),
        "Expected input buffer alignment ({} B) and output buffer alignment ({} B) to be equal",
        src_tensor.mesh_buffer().alignment(),
        dst_tensor.mesh_buffer().alignment());
    TT_FATAL(
        move_chunk_size_bytes % src_tensor.mesh_buffer().alignment() == 0,
        "Expected chunk size bytes to move to be {} byte aligned.",
        src_tensor.mesh_buffer().alignment());
    const uint32_t num_chunks = total_size_bytes / move_chunk_size_bytes;
    const uint32_t remainder_chunk_size_bytes = total_size_bytes % move_chunk_size_bytes;

    ProgramDescriptor desc;

    // Sharded src CB: dynamic globally-allocated; framework rebinds on cache hit.
    desc.cbs.push_back(CBDescriptor{
        .total_size = total_size_bytes,
        .core_ranges = shard_grid,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(src_cb_sharded),
            .data_format = cb_data_format,
            .page_size = page_size_bytes,
        }}},
        .tensor = &src_tensor,
    });

    // Sharded dst CB: dynamic globally-allocated; framework rebinds on cache hit.
    desc.cbs.push_back(CBDescriptor{
        .total_size = total_size_bytes,
        .core_ranges = shard_grid,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(dst_cb_sharded),
            .data_format = cb_data_format,
            .page_size = page_size_bytes,
        }}},
        .tensor = &dst_tensor,
    });

    std::vector<uint32_t> reader_compile_time_args = {src_cb_sharded, dst_cb_sharded};

    KernelDescriptor reader_desc;
    reader_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/data_movement/move/device/kernels/dataflow/reader_unary_local_l1_copy_backwards.cpp";
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = shard_grid;
    reader_desc.compile_time_args = std::move(reader_compile_time_args);
    reader_desc.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};

    // Reader args derive from the address arithmetic (output_addr - input_addr), so
    // override_runtime_arguments re-derives all four in place on every cache hit (#48928).
    const auto cores = corerange_to_cores(shard_grid, std::nullopt, true);
    for (const auto& core : cores) {
        reader_desc.emplace_runtime_args(
            core,
            {total_size_bytes,
             num_chunks,
             move_chunk_size_bytes,  // smuggled-rta-ok: dst-src address delta, no Buffer binding expresses it
             remainder_chunk_size_bytes});
    }

    desc.kernels.push_back(std::move(reader_desc));

    return desc;
}

// move has no custom compute_program_hash, so the shapes and therefore every work-split arg are keyed:
// only the buffer addresses, and the chunk arithmetic derived from them, move between cache hits.
void MoveShardedProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const MoveOperationAttributes& /*operation_attributes*/,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    const auto& src_tensor = tensor_args.input_tensor.mesh_tensor();
    const auto& dst_tensor = tensor_return_value.mesh_tensor();

    // Same derivation as create_descriptor: the copy is expressed as chunks of the
    // dst-minus-src address delta, so all four reader args follow the addresses.
    const uint32_t total_size_bytes = src_tensor.mesh_buffer().aligned_size_per_bank();
    const uint32_t move_chunk_size_bytes = dst_tensor.address() - src_tensor.address();
    TT_FATAL(
        move_chunk_size_bytes % src_tensor.mesh_buffer().alignment() == 0,
        "Expected chunk size bytes to move to be {} byte aligned.",
        src_tensor.mesh_buffer().alignment());
    const uint32_t num_chunks = total_size_bytes / move_chunk_size_bytes;
    const uint32_t remainder_chunk_size_bytes = total_size_bytes % move_chunk_size_bytes;
    for (auto& col : tt::tt_metal::GetRuntimeArgs(program, 0)) {
        for (auto& a : col) {
            if (a.size() < 4) {
                continue;
            }
            a[0] = total_size_bytes;
            a[1] = num_chunks;
            a[2] = move_chunk_size_bytes;
            a[3] = remainder_chunk_size_bytes;
        }
    }

    // Both CBs are tensor-backed; create_descriptor pushes src then dst.
    tt::tt_metal::ProgramDescriptor cb_addr_only;
    cb_addr_only.cbs.push_back(tt::tt_metal::CBDescriptor{.tensor = &src_tensor});
    cb_addr_only.cbs.push_back(tt::tt_metal::CBDescriptor{.tensor = &dst_tensor});
    tt::tt_metal::apply_descriptor_runtime_args(program, cb_addr_only);  // override-rebuild-ok: cb-addr-only
}

}  // namespace ttnn::prim
