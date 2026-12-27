// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "swigluoai_elemwise_fw_program_factory.hpp"

#include <bit>
#include <cstdint>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "metal/common/program_utils.hpp"
#include "swigluoai_elemwise_fw_device_operation.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/swigluoai_elemwise_fw/device/kernels/dataflow/"
    "reader_swigluoai_elemwise_fw_interleaved.cpp";
constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/swigluoai_elemwise_fw/device/kernels/dataflow/"
    "writer_swigluoai_elemwise_fw_interleaved.cpp";
constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/swigluoai_elemwise_fw/device/kernels/compute/swigluoai_elemwise_fw_kernel.cpp";

// Kernel handles are the push order into ProgramDescriptor::kernels: reader, writer, compute group 1, then compute
// group 2 when it has cores.
constexpr uint32_t kReaderKernelIdx = 0U;
constexpr uint32_t kWriterKernelIdx = 1U;

// Runtime-arg slots of the buffer addresses, set by create_descriptor() and re-applied by the override.
constexpr uint32_t kGateBufferIdx = 0;
constexpr uint32_t kUpBufferIdx = 1U;
constexpr uint32_t kOutputBufferIdx = 0;

constexpr auto kGateCbIndex = tt::CBIndex::c_0;
constexpr auto kUpCbIndex = tt::CBIndex::c_1;
constexpr auto kOutputCbIndex = tt::CBIndex::c_2;

}  // namespace

namespace ttml::metal::ops::swigluoai_elemwise_fw::device {

tt::tt_metal::ProgramDescriptor SwigluoaiElemwiseFwProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    const auto& gate = tensor_args.gate;
    const auto& up = tensor_args.up;

    auto* const device = gate.device();
    tt::tt_metal::ProgramDescriptor program;

    const tt::DataFormat data_format = datatype_to_dataformat_converter(gate.dtype());
    const uint32_t tile_size_bytes = tt::tile_size(data_format);

    const auto padded_shape = gate.padded_shape();
    TT_FATAL(padded_shape.rank() == 4U, "Input tensors must be 4D");
    const uint32_t Wt = padded_shape[-1] / tt::constants::TILE_WIDTH;
    const uint32_t total_rows = num_tile_rows(gate);

    const auto grid_size = device->compute_with_storage_grid_size();
    // One block is one pass through a BF16 DEST: gate and up of four tiles (see swigluoai_fw_compute.hpp).
    constexpr uint32_t block_size = 4U;

    const auto [num_cores, all_cores, core_group_1, core_group_2, num_rows_g1, num_rows_g2] =
        tt::tt_metal::split_work_to_cores(grid_size, total_rows);
    const auto split = compute_tile_row_work_split(gate);

    const uint32_t twice_block = 2U * block_size;
    program.cbs.push_back(make_cb_descriptor(all_cores, kGateCbIndex, data_format, tile_size_bytes, twice_block));
    program.cbs.push_back(make_cb_descriptor(all_cores, kUpCbIndex, data_format, tile_size_bytes, twice_block));
    program.cbs.push_back(make_cb_descriptor(all_cores, kOutputCbIndex, data_format, tile_size_bytes, twice_block));

    const auto& gate_tensor = gate.mesh_tensor();
    const auto& up_tensor = up.mesh_tensor();
    const auto& output_tensor = output.mesh_tensor();

    std::vector<uint32_t> reader_ct_args{block_size, Wt};
    tt::tt_metal::TensorAccessorArgs(gate_tensor).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(up_tensor).append_to(reader_ct_args);
    program.kernels.push_back(  // kReaderKernelIdx
        make_reader_kernel_descriptor(all_cores, reader_ct_args, {}, kReaderKernelPath));

    std::vector<uint32_t> writer_ct_args{block_size, Wt};
    tt::tt_metal::TensorAccessorArgs(output_tensor).append_to(writer_ct_args);
    program.kernels.push_back(  // kWriterKernelIdx
        make_writer_kernel_descriptor(all_cores, writer_ct_args, {}, kWriterKernelPath));

    // alpha and limit reach the compute kernel as the bit patterns of two fp32 values.
    const uint32_t alpha_bits = std::bit_cast<uint32_t>(args.alpha);
    const uint32_t limit_bits = std::bit_cast<uint32_t>(args.limit);

    std::vector<uint32_t> compute_g1_args = {num_rows_g1, block_size, Wt, alpha_bits, limit_bits};
    // BF16 DEST: swigluoai_fw_block's swigluoai_fw_tile evaluates a BF16 DEST (see swigluoai_fw_compute.hpp).
    program.kernels.push_back(make_compute_kernel_descriptor(
        core_group_1, compute_g1_args, {}, kComputeKernelPath, /*fp32_dest_acc_en=*/false));

    if (!core_group_2.ranges().empty()) {
        std::vector<uint32_t> compute_g2_args = {num_rows_g2, block_size, Wt, alpha_bits, limit_bits};
        program.kernels.push_back(make_compute_kernel_descriptor(
            core_group_2, compute_g2_args, {}, kComputeKernelPath, /*fp32_dest_acc_en=*/false));
    }

    // The tensors are bound as tensors, never as raw addresses; on a cache hit override_runtime_arguments() rewrites
    // these address slots. Row counts and start rows follow from the hashed shape.
    auto& reader = program.kernels[kReaderKernelIdx];
    auto& writer = program.kernels[kWriterKernelIdx];
    for_each_core_with_work(split, [&](const CoreWork& work) {
        const auto& [core, core_index, num_rows, start_row, in_group_1] = work;
        reader.emplace_runtime_args(core, {gate_tensor, up_tensor, num_rows, start_row});
        writer.emplace_runtime_args(core, {output_tensor, num_rows, start_row});
    });

    return program;
}

void SwigluoaiElemwiseFwProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t&,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>&) {
    // Only the buffer addresses change between hits. The output comes from the return value, which is right for an
    // in-place call (the output is gate or up), a distinct preallocated output and a newly allocated one alike.
    const uint32_t gate_addr = tensor_args.gate.mesh_buffer().address();
    const uint32_t up_addr = tensor_args.up.mesh_buffer().address();
    const uint32_t output_addr = output.mesh_buffer().address();

    const auto split = compute_tile_row_work_split(tensor_args.gate);

    auto& reader_rt = tt::tt_metal::GetRuntimeArgs(program, kReaderKernelIdx);
    auto& writer_rt = tt::tt_metal::GetRuntimeArgs(program, kWriterKernelIdx);
    for_each_core_with_work(split, [&](const CoreWork& work) {
        auto& reader_args = reader_rt[work.core.x][work.core.y];
        reader_args[kGateBufferIdx] = gate_addr;
        reader_args[kUpBufferIdx] = up_addr;

        auto& writer_args = writer_rt[work.core.x][work.core.y];
        writer_args[kOutputBufferIdx] = output_addr;
    });
}

TTML_ASSERT_DESCRIPTOR_OVERRIDE(SwigluoaiElemwiseFwDeviceOperation, SwigluoaiElemwiseFwProgramFactory);

}  // namespace ttml::metal::ops::swigluoai_elemwise_fw::device
