// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fold_channels_first_device_op.hpp"

#include <algorithm>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::data_movement {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t kTileBytes = 2048;  // bfloat16 32 x 32
constexpr uint32_t kRingSlots = 8;     // output face pairs built per RISC before their writes are flushed

struct FoldCfDims {
    uint32_t N, C, H, W, rows, tiles;
};

FoldCfDims fold_cf_dims(const Tensor& input, uint32_t stride) {
    const auto& s = input.logical_shape();
    const uint32_t N = s[0], C = s[1], H = s[2], W = s[3];
    const uint32_t rows = N * (H / stride) * (W / stride);
    return {N, C, H, W, rows, rows / tt::constants::TILE_HEIGHT};
}

}  // namespace

void FoldChannelsFirst::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const Tensor& input = tensor_args.input_tensor;
    TT_FATAL(input.storage_type() == StorageType::DEVICE && input.buffer() != nullptr,
             "fold(channels_first): the input must be allocated on the device.");
    TT_FATAL(input.logical_shape().rank() == 4, "fold(channels_first): the input must be 4-D [N, C, H, W].");
    TT_FATAL(input.layout() == Layout::TILE, "fold(channels_first): the input must be in TILE layout.");
    TT_FATAL(input.dtype() == DataType::BFLOAT16, "fold(channels_first): the input must be bfloat16.");
    TT_FATAL(!input.is_sharded(), "fold(channels_first): the input must be interleaved (DRAM or L1).");
    TT_FATAL(attrs.stride == 2, "fold(channels_first): only stride 2 is supported (got {}).", attrs.stride);
    const auto d = fold_cf_dims(input, attrs.stride);
    TT_FATAL(d.H % 32 == 0 && d.W % 32 == 0,
             "fold(channels_first): H ({}) and W ({}) must be whole tiles (multiples of 32).", d.H, d.W);
    TT_FATAL(d.C >= 1 && d.C * attrs.stride * attrs.stride <= 16,
             "fold(channels_first): C * stride^2 ({}) must be at most 16.", d.C * attrs.stride * attrs.stride);
    const auto& mc = attrs.output_memory_config;
    if (mc.is_sharded()) {
        TT_FATAL(mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && mc.buffer_type() == BufferType::L1,
                 "fold(channels_first): a sharded output must be height-sharded in L1.");
        TT_FATAL(mc.shard_spec().has_value(), "fold(channels_first): a sharded output needs its shard spec.");
        const auto& spec = mc.shard_spec().value();
        TT_FATAL(spec.orientation == ShardOrientation::ROW_MAJOR,
                 "fold(channels_first): the output shards must be in ROW_MAJOR orientation.");
        TT_FATAL(spec.shape[0] % 32 == 0 && spec.shape[1] == 32,
                 "fold(channels_first): the output shard shape must be [k * 32, 32] (got [{}, {}]).",
                 spec.shape[0], spec.shape[1]);
        TT_FATAL(static_cast<uint64_t>(spec.shape[0]) * spec.grid.num_cores() >= d.rows,
                 "fold(channels_first): {} shards of {} rows do not cover the {} output rows.",
                 spec.grid.num_cores(), spec.shape[0], d.rows);
    }
}

FoldChannelsFirst::spec_return_value_t FoldChannelsFirst::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto d = fold_cf_dims(tensor_args.input_tensor, attrs.stride);
    return TensorSpec(
        ttnn::Shape({1, 1, d.rows, d.C * attrs.stride * attrs.stride}),
        TensorLayout(tensor_args.input_tensor.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

FoldChannelsFirst::tensor_return_value_t FoldChannelsFirst::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.input_tensor.device());
}

ProgramDescriptor FoldChannelsFirst::create_descriptor(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    const Tensor& input = tensor_args.input_tensor;
    const auto d = fold_cf_dims(input, attrs.stride);
    const uint32_t Ht = d.H / 32, Wt = d.W / 32;
    // Work units: one input tile column of one band, (n, th, j); contiguous ranges over both data-movement RISCs of
    // every core of the compute grid (the output faces go wherever the output's tiles live).
    const uint32_t units = d.N * Ht * Wt;
    const auto grid = output.device()->compute_with_storage_grid_size();
    const uint32_t num_cores = std::min<uint32_t>(grid.x * grid.y, (units + 1) / 2);
    const auto cores = grid_to_cores(num_cores, grid.x, grid.y, true);
    const CoreRangeSet core_set(cores);
    const uint32_t risc_count = 2 * num_cores;

    ProgramDescriptor desc;
    constexpr uint32_t stage_cb = tt::CBIndex::c_0;
    constexpr uint32_t ring_cb = tt::CBIndex::c_1;
    const auto fmt = datatype_to_dataformat_converter(input.dtype());
    // staging: two buffers of a unit's C tiles per RISC, plus 64 bytes to align them
    desc.cbs.push_back(CBDescriptor{
        .total_size = 2 * 2 * d.C * kTileBytes + 64,
        .core_ranges = core_set,
        .format_descriptors = {{CBFormatDescriptor{.buffer_index = stage_cb, .data_format = fmt, .page_size = 64}}},
    });
    // output slots: a face pair (1 KB) each, kRingSlots per RISC
    desc.cbs.push_back(CBDescriptor{
        .total_size = 2 * kRingSlots * kTileBytes / 2,
        .core_ranges = core_set,
        .format_descriptors = {
            {CBFormatDescriptor{.buffer_index = ring_cb, .data_format = fmt, .page_size = kTileBytes / 2}}},
    });

    std::vector<uint32_t> cta = {d.C, Ht, Wt, stage_cb, ring_cb, kRingSlots};
    TensorAccessorArgs(*input.buffer()).append_to(cta);
    TensorAccessorArgs(*output.buffer()).append_to(cta);

    constexpr const char* kKernel =
        "ttnn/cpp/ttnn/operations/data_movement/fold/device/kernels/dataflow/fold_channels_first_tiled.cpp";
    KernelDescriptor brisc;
    brisc.kernel_source = kKernel;
    brisc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    brisc.core_ranges = core_set;
    brisc.compile_time_args = cta;
    brisc.config = WriterConfigDescriptor{};
    brisc.opt_level = KernelBuildOptLevel::O2;
    KernelDescriptor ncrisc = brisc;
    ncrisc.config = ReaderConfigDescriptor{};

    auto unit_range = [&](uint32_t r) {
        const uint32_t u0 = static_cast<uint32_t>(static_cast<uint64_t>(units) * r / risc_count);
        const uint32_t u1 = static_cast<uint32_t>(static_cast<uint64_t>(units) * (r + 1) / risc_count);
        return std::pair<uint32_t, uint32_t>{u0, u1 - u0};
    };
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto [b0, bn] = unit_range(2 * i);
        const auto [n0, nn] = unit_range(2 * i + 1);
        brisc.emplace_runtime_args(cores[i], {input.buffer(), output.buffer(), b0, bn, 0u});
        ncrisc.emplace_runtime_args(cores[i], {input.buffer(), output.buffer(), n0, nn, 1u});
    }
    desc.kernels.push_back(std::move(brisc));
    desc.kernels.push_back(std::move(ncrisc));
    return desc;
}

}  // namespace ttnn::operations::data_movement

namespace ttnn::prim {
Tensor fold_channels_first(
    const Tensor& input_tensor, uint32_t stride, const std::optional<tt::tt_metal::MemoryConfig>& memory_config) {
    using Op = ttnn::operations::data_movement::FoldChannelsFirst;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .stride = stride, .output_memory_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG)},
        Op::tensor_args_t{.input_tensor = input_tensor});
}
}  // namespace ttnn::prim
