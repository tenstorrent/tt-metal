// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "grad_pow_sum_program_factory.hpp"

#include <bit>
#include <cstdint>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <vector>

#include "clip_grad_norm_common.hpp"
#include "grad_pow_sum_device_operation.hpp"
#include "metal/common/program_utils.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/kernels/dataflow/reader_grad_pow_sum.cpp";
constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/kernels/dataflow/writer_grad_pow_sum.cpp";
constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/kernels/compute/grad_pow_sum.cpp";

constexpr auto kCbGrad = tt::CBIndex::c_0;
constexpr auto kCbChunk = tt::CBIndex::c_1;
constexpr auto kCbCoreSum = tt::CBIndex::c_2;
constexpr auto kCbPartial = tt::CBIndex::c_3;
constexpr auto kCbGather = tt::CBIndex::c_4;
constexpr auto kCbOut = tt::CBIndex::c_5;

constexpr uint32_t kGatherSemId = 0U;

// Kernel handles: the push order of ProgramDescriptor::kernels.
constexpr uint32_t kReaderKernel = 0U;
constexpr uint32_t kWriterKernel = 1U;

// Runtime arg slots that override_runtime_arguments() rewrites besides the segment addresses.
constexpr uint32_t kReaderSegmentsIdx = 0U;
constexpr uint32_t kWriterOutAddrIdx = 0U;

}  // namespace

namespace ttml::metal::ops::clip_grad_norm::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(GradPowSumDeviceOperation, GradPowSumProgramFactory);

tt::tt_metal::ProgramDescriptor GradPowSumProgramFactory::create_descriptor(
    const GradPowSumAttributes& args, const GradPowSumTensorArgs& tensor_args, GradPowSumTensorReturn& output) {
    const auto& grads = tensor_args.grads;
    auto* device = grads.front().device();
    const auto grid = device->compute_with_storage_grid_size();
    const GradSplit split = split_grads(grads, grid);
    const auto cores = tt::tt_metal::num_cores_to_corerangeset(num_running_cores(split), grid, /*row_wise=*/false);

    const tt::DataFormat grad_format = tt::tt_metal::datatype_to_dataformat_converter(grads.front().dtype());
    const uint32_t grad_tile_bytes = tt::tile_size(grad_format);
    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);

    tt::tt_metal::ProgramDescriptor desc;
    desc.cbs.push_back(make_cb_descriptor(cores, kCbGrad, grad_format, grad_tile_bytes, 2U * kBlockTiles));
    for (const auto cb : {kCbChunk, kCbCoreSum, kCbPartial, kCbGather, kCbOut}) {
        desc.cbs.push_back(make_cb_descriptor(cores, cb, tt::DataFormat::Float32, fp32_tile_bytes, 1U));
    }
    desc.semaphores.push_back(make_semaphore_descriptor(kGatherSemId, cores, 0U));

    std::vector<uint32_t> reader_ct_args;
    tt::tt_metal::TensorAccessorArgs(*grads.front().buffer()).append_to(reader_ct_args);
    auto reader = make_reader_kernel_descriptor(cores, reader_ct_args, {}, kReaderKernelPath);

    const auto origin = device->worker_core_from_logical_core(tt::tt_metal::CoreCoord{0, 0});
    std::vector<uint32_t> writer_ct_args{
        static_cast<uint32_t>(origin.x), static_cast<uint32_t>(origin.y), kGatherSemId};
    tt::tt_metal::TensorAccessorArgs(*output.buffer()).append_to(writer_ct_args);
    auto writer = make_writer_kernel_descriptor(cores, writer_ct_args, {}, kWriterKernelPath);

    // The compute kernel uses no FPU math, so everything it copies into DEST is unpacked there in fp32, never through
    // the TF32 source registers.
    auto compute = make_compute_kernel_descriptor(
        cores,
        {std::bit_cast<uint32_t>(args.p)},
        pow_defines(args.p),
        kComputeKernelPath,
        /*fp32_dest_acc_en=*/true,
        std::vector<tt::tt_metal::UnpackToDestMode>(
            NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::UnpackToDestFp32));

    for_each_core_segments(split, [&](const CoreWork& work, const std::vector<GradSegment>& segments) {
        check_runtime_args("grad_pow_sum", work.core, segments, segment_words(segments));
        tt::tt_metal::KernelDescriptor::RTArgList reader_args;
        append_segments(reader_args, split, grads, segments);
        reader.emplace_runtime_args(work.core, reader_args);
        writer.emplace_runtime_args(work.core, {output.buffer(), work.index, num_running_cores(split)});
        compute.emplace_runtime_args(work.core, {work.num_units, static_cast<uint32_t>(work.index == 0U)});
    });

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void GradPowSumProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const GradPowSumAttributes& /*args*/,
    const GradPowSumTensorArgs& tensor_args,
    GradPowSumTensorReturn& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    const auto& grads = tensor_args.grads;
    const GradSplit split = split_grads(grads, grads.front().device()->compute_with_storage_grid_size());
    auto& reader_rt = tt::tt_metal::GetRuntimeArgs(program, kReaderKernel);
    auto& writer_rt = tt::tt_metal::GetRuntimeArgs(program, kWriterKernel);
    const uint32_t out_address = output.buffer()->address();
    for_each_core_segments(split, [&](const CoreWork& work, const std::vector<GradSegment>& segments) {
        const auto& core = work.core;
        rewrite_segment_addresses(reader_rt[core.x][core.y], kReaderSegmentsIdx, grads, segments);
        writer_rt[core.x][core.y][kWriterOutAddrIdx] = out_address;
    });
}

}  // namespace ttml::metal::ops::clip_grad_norm::device
