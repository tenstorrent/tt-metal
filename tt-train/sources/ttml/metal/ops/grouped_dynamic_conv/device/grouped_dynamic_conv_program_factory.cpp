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
constexpr uint32_t kAccCb = tt::CBIndex::c_9;
constexpr uint32_t kOutCb = tt::CBIndex::c_16;

constexpr uint32_t kTile = tt::constants::TILE_HEIGHT;

}  // namespace

tt::tt_metal::ProgramDescriptor GroupedDynamicConvProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& t, tensor_return_value_t& output) {
    const auto x = t.input.padded_shape();
    const uint32_t row_tiles = x[0] * x[1] * x[2] / kTile;
    const uint32_t channel_tiles = x[3] / kTile;
    const uint32_t kernel_size = t.base_kernel.logical_shape()[2];
    const uint32_t group = args.group_size;
    // Group tiles per offset in the dynamic kernel's width, and channel tiles per group tile (32 groups x G channels).
    const uint32_t group_tiles = t.dynamic_kernel.padded_shape()[3] / kTile / kernel_size;
    const uint32_t channel_tiles_per_group_tile = group;
    const ConstantsLayout layout{kernel_size, group};
    const uint32_t mode = static_cast<uint32_t>(args.mode);

    const uint32_t units = [&] {
        switch (args.mode) {
            case GroupedDynamicConvMode::GradDynamic: return row_tiles * group_tiles;
            case GroupedDynamicConvMode::GradBase: return channel_tiles;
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
    const auto bf16 = tt::DataFormat::Float16_b;
    const uint32_t bf16_tile = tt::tile_size(bf16);
    const uint32_t fp32_tile = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t products =
        args.mode == GroupedDynamicConvMode::GradDynamic ? kernel_size * channel_tiles_per_group_tile : kernel_size;
    const uint32_t out_tiles = args.mode == GroupedDynamicConvMode::GradDynamic ? 2U * kernel_size : 2U;
    program.cbs.push_back(make_cb_descriptor(cores, kConstCb, bf16, bf16_tile, layout.count()));
    program.cbs.push_back(make_cb_descriptor(cores, kInputCb, bf16, bf16_tile, 2U));
    program.cbs.push_back(make_cb_descriptor(cores, kDynamicCb, bf16, bf16_tile, 2U * kernel_size));
    program.cbs.push_back(make_cb_descriptor(cores, kBaseCb, bf16, bf16_tile, 2U));
    program.cbs.push_back(make_cb_descriptor(cores, kGradCb, bf16, bf16_tile, 2U));
    program.cbs.push_back(make_cb_descriptor(cores, kKernelCb, bf16, bf16_tile, kernel_size));
    program.cbs.push_back(make_cb_descriptor(cores, kShiftedCb, bf16, bf16_tile, std::max(kernel_size - 1U, 1U)));
    program.cbs.push_back(make_cb_descriptor(cores, kTermCb, bf16, bf16_tile, kernel_size));
    program.cbs.push_back(make_cb_descriptor(cores, kProductCb, bf16, bf16_tile, products));
    program.cbs.push_back(make_cb_descriptor(cores, kAccCb, tt::DataFormat::Float32, fp32_tile, 1U));
    program.cbs.push_back(make_cb_descriptor(cores, kOutCb, bf16, bf16_tile, out_tiles));

    auto* const_buf = t.constants.buffer();
    auto* x_buf = t.input.buffer();
    auto* dyn_buf = t.dynamic_kernel.buffer();
    auto* base_buf = t.base_kernel.buffer();
    auto* grad_buf = t.grad_output.has_value() ? t.grad_output->buffer() : x_buf;  // unread outside gradient modes
    auto* out_buf = output.buffer();

    const std::vector<uint32_t> shape_args = {
        mode, row_tiles, channel_tiles, group_tiles, kernel_size, group, args.block_size, layout.count()};
    std::vector<uint32_t> reader_ct = shape_args;
    tt::tt_metal::TensorAccessorArgs(const_buf).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(x_buf).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(dyn_buf).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(base_buf).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(grad_buf).append_to(reader_ct);
    std::vector<uint32_t> writer_ct = shape_args;
    tt::tt_metal::TensorAccessorArgs(out_buf).append_to(writer_ct);

    program.kernels.push_back(make_reader_kernel_descriptor(cores, reader_ct, {}, kReaderPath));
    program.kernels.push_back(make_writer_kernel_descriptor(cores, writer_ct, {}, kWriterPath));
    // d base's running sum stays fp32 from DST through its CB and back.
    std::vector<tt::tt_metal::UnpackToDestMode> unpack(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    unpack[kAccCb] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    program.kernels.push_back(
        make_compute_kernel_descriptor(cores, shape_args, {}, kComputePath, /*fp32_dest_acc_en=*/true, unpack));

    auto& reader = program.kernels[0];
    auto& writer = program.kernels[1];
    auto& compute = program.kernels[2];
    for_each_core_with_work(split, [&](const CoreWork& w) {
        reader.emplace_runtime_args(w.core, {const_buf, x_buf, dyn_buf, base_buf, grad_buf, w.num_units, w.start});
        writer.emplace_runtime_args(w.core, {out_buf, w.num_units, w.start});
        compute.emplace_runtime_args(w.core, {w.num_units, w.start});
    });
    return program;
}

}  // namespace ttml::metal::ops::grouped_dynamic_conv::device
