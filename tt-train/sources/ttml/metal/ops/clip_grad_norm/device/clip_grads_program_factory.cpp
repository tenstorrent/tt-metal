// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "clip_grads_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <vector>

#include "clip_grad_norm_common.hpp"
#include "clip_grads_device_operation.hpp"
#include "metal/common/program_utils.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/kernels/dataflow/reader_clip_grads.cpp";
constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/kernels/dataflow/writer_clip_grads.cpp";
constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/kernels/compute/clip_grads.cpp";

constexpr auto kCbGrad = tt::CBIndex::c_0;
constexpr auto kCbSums = tt::CBIndex::c_1;
constexpr auto kCbSumTile = tt::CBIndex::c_2;
constexpr auto kCbNorm = tt::CBIndex::c_4;
constexpr auto kCbCoef = tt::CBIndex::c_5;
constexpr auto kCbOut = tt::CBIndex::c_6;

// Kernel handles: the push order of ProgramDescriptor::kernels.
constexpr uint32_t kReaderKernel = 0U;
constexpr uint32_t kWriterKernel = 1U;
constexpr uint32_t kComputeKernel = 2U;

// Runtime arg slots that override_runtime_arguments() rewrites besides the segment addresses.
constexpr uint32_t kReaderFirstSumAddrIdx = 1U;  // then (address, tiles) per partial-sum tensor
constexpr uint32_t kWriterNormAddrIdx = 1U;
constexpr uint32_t kWriterSegmentsIdx = 3U;
constexpr uint32_t kComputeMaxNormIdx = 2U;

}  // namespace

namespace ttml::metal::ops::clip_grad_norm::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(ClipGradsDeviceOperation, ClipGradsProgramFactory);

namespace {

// for_each_core_segments, except that with no gradient tiles core 0 still runs: it computes the norm.
template <typename Fn>
void for_each_clip_core(const GradSplit& split, Fn&& fn) {
    if (split.work.num_cores == 0U) {
        fn(CoreWork{.core = {0, 0}, .index = 0U, .num_units = 0U, .start = 0U, .in_group_1 = true},
           std::vector<GradSegment>{});
        return;
    }
    for_each_core_segments(split, fn);
}

uint32_t reader_segments_idx(const ClipGradsTensorArgs& tensor_args) {
    return kReaderFirstSumAddrIdx + 2U * static_cast<uint32_t>(tensor_args.pow_sums.size());
}

}  // namespace

tt::tt_metal::ProgramDescriptor ClipGradsProgramFactory::create_descriptor(
    const ClipGradsAttributes& args, const ClipGradsTensorArgs& tensor_args, ClipGradsTensorReturn& norm) {
    const auto& grads = tensor_args.grads;
    const auto& pow_sums = tensor_args.pow_sums;
    auto* device = pow_sums.front().device();
    const auto grid = device->compute_with_storage_grid_size();
    const GradSplit split = split_grads(grads, grid);
    const auto cores =
        tt::tt_metal::num_cores_to_corerangeset(std::max(split.work.num_cores, 1U), grid, /*row_wise=*/false);

    uint32_t num_partials = 0U;
    for (const auto& pow_sum : pow_sums) {
        num_partials += static_cast<uint32_t>(pow_sum.physical_volume() / tt::constants::TILE_HW);
    }
    const uint32_t num_sum_tiles = tt::div_up(num_partials, kPartialsPerSumTile);

    // With no gradients the gradient CBs and accessor args are never used; they take the norm's.
    const auto& grad_reference = grads.empty() ? norm : grads.front();
    const tt::DataFormat grad_format = tt::tt_metal::datatype_to_dataformat_converter(grad_reference.dtype());
    const uint32_t grad_tile_bytes = tt::tile_size(grad_format);
    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);

    tt::tt_metal::ProgramDescriptor desc;
    desc.cbs.push_back(make_cb_descriptor(cores, kCbGrad, grad_format, grad_tile_bytes, 2U * kBlockTiles));
    desc.cbs.push_back(make_cb_descriptor(cores, kCbSums, tt::DataFormat::Float32, fp32_tile_bytes, 2U));
    for (const auto cb : {kCbSumTile, kCbNorm, kCbCoef}) {
        desc.cbs.push_back(make_cb_descriptor(cores, cb, tt::DataFormat::Float32, fp32_tile_bytes, 1U));
    }
    desc.cbs.push_back(make_cb_descriptor(cores, kCbOut, grad_format, grad_tile_bytes, 2U * kBlockTiles));

    std::vector<uint32_t> reader_ct_args;
    tt::tt_metal::TensorAccessorArgs(*pow_sums.front().buffer()).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(*grad_reference.buffer()).append_to(reader_ct_args);
    auto reader = make_reader_kernel_descriptor(cores, reader_ct_args, {}, kReaderKernelPath);

    std::vector<uint32_t> writer_ct_args;
    tt::tt_metal::TensorAccessorArgs(*norm.buffer()).append_to(writer_ct_args);
    tt::tt_metal::TensorAccessorArgs(*grad_reference.buffer()).append_to(writer_ct_args);
    auto writer = make_writer_kernel_descriptor(cores, writer_ct_args, {}, kWriterKernelPath);

    // The compute kernel uses no FPU math, so everything it copies into DEST is unpacked there in fp32, never through
    // the TF32 source registers.
    auto compute = make_compute_kernel_descriptor(
        cores,
        {std::bit_cast<uint32_t>(1.0F / args.p)},
        pow_defines(args.p),
        kComputeKernelPath,
        /*fp32_dest_acc_en=*/true,
        std::vector<tt::tt_metal::UnpackToDestMode>(
            NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::UnpackToDestFp32));

    const uint32_t max_norm_bits = std::bit_cast<uint32_t>(args.max_norm);
    for_each_clip_core(split, [&](const CoreWork& work, const std::vector<GradSegment>& segments) {
        // The reader and the writer each carry the segments; their words are checked together.
        check_runtime_args(
            "clip_grads",
            work.core,
            segments,
            reader_segments_idx(tensor_args) + kWriterSegmentsIdx + 2U * segment_words(segments));

        tt::tt_metal::KernelDescriptor::RTArgList reader_args;
        reader_args.push_back(static_cast<uint32_t>(pow_sums.size()));
        for (const auto& pow_sum : pow_sums) {
            reader_args.push_back(pow_sum.buffer());
            reader_args.push_back(static_cast<uint32_t>(pow_sum.physical_volume() / tt::constants::TILE_HW));
        }
        append_segments(reader_args, split, grads, segments);
        reader.emplace_runtime_args(work.core, reader_args);

        tt::tt_metal::KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(static_cast<uint32_t>(work.index == 0U));
        writer_args.push_back(norm.buffer());
        writer_args.push_back(work.num_units);
        append_segments(writer_args, split, grads, segments);
        writer.emplace_runtime_args(work.core, writer_args);

        compute.emplace_runtime_args(work.core, {num_sum_tiles, work.num_units, max_norm_bits});
    });

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void ClipGradsProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const ClipGradsAttributes& args,
    const ClipGradsTensorArgs& tensor_args,
    ClipGradsTensorReturn& norm,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    const auto& grads = tensor_args.grads;
    const auto& pow_sums = tensor_args.pow_sums;
    const GradSplit split = split_grads(grads, pow_sums.front().device()->compute_with_storage_grid_size());
    auto& reader_rt = tt::tt_metal::GetRuntimeArgs(program, kReaderKernel);
    auto& writer_rt = tt::tt_metal::GetRuntimeArgs(program, kWriterKernel);
    auto& compute_rt = tt::tt_metal::GetRuntimeArgs(program, kComputeKernel);
    const uint32_t norm_address = norm.buffer()->address();
    const uint32_t max_norm_bits = std::bit_cast<uint32_t>(args.max_norm);
    for_each_clip_core(split, [&](const CoreWork& work, const std::vector<GradSegment>& segments) {
        const auto& core = work.core;
        auto& reader_args = reader_rt[core.x][core.y];
        for (uint32_t i = 0; i < pow_sums.size(); ++i) {
            reader_args[kReaderFirstSumAddrIdx + 2U * i] = pow_sums[i].buffer()->address();
        }
        rewrite_segment_addresses(reader_args, reader_segments_idx(tensor_args), grads, segments);
        auto& writer_args = writer_rt[core.x][core.y];
        writer_args[kWriterNormAddrIdx] = norm_address;
        rewrite_segment_addresses(writer_args, kWriterSegmentsIdx, grads, segments);
        compute_rt[core.x][core.y][kComputeMaxNormIdx] = max_norm_bits;
    });
}

}  // namespace ttml::metal::ops::clip_grad_norm::device
