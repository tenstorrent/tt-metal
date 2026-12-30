// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "grouped_dynamic_conv_program_factory.hpp"

#include <algorithm>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "grouped_dynamic_conv_layout.hpp"
#include "metal/common/program_utils.hpp"

namespace ttml::metal::ops::grouped_dynamic_conv::device {

namespace {

constexpr auto kReaderPath =
    "tt-train/sources/ttml/metal/ops/grouped_dynamic_conv/device/kernels/dataflow/reader_grouped_dynamic_conv.cpp";
constexpr auto kWriterPath =
    "tt-train/sources/ttml/metal/ops/grouped_dynamic_conv/device/kernels/dataflow/writer_grouped_dynamic_conv.cpp";
constexpr auto kComputePath =
    "tt-train/sources/ttml/metal/ops/grouped_dynamic_conv/device/kernels/compute/grouped_dynamic_conv_kernel.cpp";

// Circular buffers (kept in sync with the kernels).
constexpr uint32_t kConstCb = tt::CBIndex::c_0;
constexpr uint32_t kInputCb = tt::CBIndex::c_1;
constexpr uint32_t kDynamicCb = tt::CBIndex::c_2;
constexpr uint32_t kBaseCb = tt::CBIndex::c_3;
constexpr uint32_t kGradCb = tt::CBIndex::c_4;
constexpr uint32_t kKernelCb = tt::CBIndex::c_5;
constexpr uint32_t kShiftedCb = tt::CBIndex::c_6;
constexpr uint32_t kTermCb = tt::CBIndex::c_7;
constexpr uint32_t kProductCb = tt::CBIndex::c_8;
constexpr uint32_t kOutCb = tt::CBIndex::c_16;

constexpr uint32_t kTile = tt::constants::TILE_HEIGHT;

}  // namespace

std::vector<CbSpec> cb_plan(GroupedDynamicConvMode mode, uint32_t kernel_size, uint32_t group_size) {
    const auto bf16 = tt::DataFormat::Float16_b;
    const uint32_t shifted = std::max(kernel_size - 1U, 1U);
    std::vector<CbSpec> cbs{{kConstCb, bf16, ConstantsLayout{kernel_size, group_size}.count()}};
    switch (mode) {
        case GroupedDynamicConvMode::Forward:
        case GroupedDynamicConvMode::GradInput:
            cbs.push_back({mode == GroupedDynamicConvMode::Forward ? kInputCb : kGradCb, bf16, 2U});
            cbs.push_back({kDynamicCb, bf16, 2U * kernel_size});
            cbs.push_back({kBaseCb, bf16, 2U});
            cbs.push_back({kKernelCb, bf16, kernel_size});
            // Forward keeps S_o x for o >= 1; d input keeps k_o * g for o >= 1 (o = 0 stays in DST).
            cbs.push_back({mode == GroupedDynamicConvMode::Forward ? kShiftedCb : kTermCb, bf16, shifted});
            cbs.push_back({kOutCb, bf16, 2U});
            break;
        case GroupedDynamicConvMode::GradDynamic:
        case GroupedDynamicConvMode::GradBase: {
            const bool dynamic = mode == GroupedDynamicConvMode::GradDynamic;
            cbs.push_back({kInputCb, bf16, 2U});
            cbs.push_back({kGradCb, bf16, 2U});
            cbs.push_back({kShiftedCb, bf16, shifted});
            // d dynamic multiplies a whole group tile's products by E_j^T; d base consumes one row tile's at a time.
            cbs.push_back({kProductCb, bf16, dynamic ? kernel_size * group_size : kernel_size});
            // d base accumulates its fp32 partial in place in L1.
            cbs.push_back(
                dynamic ? CbSpec{kOutCb, bf16, 2U * kernel_size} : CbSpec{kOutCb, tt::DataFormat::Float32, 1U});
            break;
        }
    }
    return cbs;
}

uint64_t cb_bytes(GroupedDynamicConvMode mode, uint32_t kernel_size, uint32_t group_size) {
    uint64_t bytes = 0U;
    for (const auto& cb : cb_plan(mode, kernel_size, group_size)) {
        bytes += static_cast<uint64_t>(cb.tiles) * tt::tile_size(cb.format);
    }
    return bytes;
}

tt::tt_metal::ProgramDescriptor GroupedDynamicConvProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& t, tensor_return_value_t& output) {
    const auto x = t.input.padded_shape();
    const uint32_t row_tiles = x[0] * x[1] * x[2] / kTile;
    const uint32_t channel_tiles = x[3] / kTile;
    const uint32_t kernel_size = t.base_kernel.logical_shape()[2];
    const uint32_t group = args.group_size;
    // Group tiles per offset in the dynamic kernel's width (32 groups x `group` channel tiles each).
    const uint32_t group_tiles = t.dynamic_kernel.padded_shape()[3] / kTile / kernel_size;
    const ConstantsLayout layout{kernel_size, group};
    const uint32_t mode = static_cast<uint32_t>(args.mode);

    const uint32_t units = [&] {
        switch (args.mode) {
            case GroupedDynamicConvMode::GradDynamic: return row_tiles * group_tiles;
            case GroupedDynamicConvMode::GradBase: return channel_tiles * args.row_splits;
            default: return row_tiles * channel_tiles;
        }
    }();
    auto* device = t.input.device();
    const WorkSplit split = compute_work_split(device->compute_with_storage_grid_size(), units);
    tt::tt_metal::CoreRangeSet cores;
    {
        std::vector<tt::tt_metal::CoreRange> ranges;
        for_each_core_with_work(split, [&](const CoreWork& w) { ranges.emplace_back(w.core, w.core); });
        cores = tt::tt_metal::CoreRangeSet(ranges).merge_ranges();
    }

    tt::tt_metal::ProgramDescriptor program;
    for (const auto& cb : cb_plan(args.mode, kernel_size, group)) {
        program.cbs.push_back(make_cb_descriptor(cores, cb.index, cb.format, tt::tile_size(cb.format), cb.tiles));
    }

    auto* x_buf = t.input.buffer();
    auto* dyn_buf = t.dynamic_kernel.buffer();
    auto* base_buf = t.base_kernel.buffer();
    auto* grad_buf = t.grad_output.has_value() ? t.grad_output->buffer() : x_buf;  // unread outside gradient modes
    auto* out_buf = output.buffer();

    const std::vector<uint32_t> shape_args = {
        mode,
        row_tiles,
        channel_tiles,
        group_tiles,
        kernel_size,
        group,
        args.block_size,
        layout.count(),
        args.row_splits};
    std::vector<uint32_t> reader_ct = shape_args;
    tt::tt_metal::TensorAccessorArgs(x_buf).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(dyn_buf).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(base_buf).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(grad_buf).append_to(reader_ct);
    std::vector<uint32_t> writer_ct = shape_args;
    tt::tt_metal::TensorAccessorArgs(out_buf).append_to(writer_ct);

    program.kernels.push_back(make_reader_kernel_descriptor(cores, reader_ct, {}, kReaderPath));
    program.kernels.push_back(make_writer_kernel_descriptor(cores, writer_ct, {}, kWriterPath));
    program.kernels.push_back(
        make_compute_kernel_descriptor(cores, shape_args, {}, kComputePath, /*fp32_dest_acc_en=*/true));

    auto& reader = program.kernels[0];
    auto& writer = program.kernels[1];
    auto& compute = program.kernels[2];
    for_each_core_with_work(split, [&](const CoreWork& w) {
        reader.emplace_runtime_args(w.core, {x_buf, dyn_buf, base_buf, grad_buf, w.num_units, w.start});
        writer.emplace_runtime_args(w.core, {out_buf, w.num_units, w.start});
        compute.emplace_runtime_args(w.core, {w.num_units, w.start});
    });
    return program;
}

}  // namespace ttml::metal::ops::grouped_dynamic_conv::device
