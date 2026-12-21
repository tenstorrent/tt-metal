// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_supported.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/observability/memory_reporter.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>
#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>

#include "ttnn/device_operation_detail.hpp"
#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/core/to_dtype/to_dtype_op.hpp"
#include "ttnn/operations/sliding_window/sliding_window.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_device_operation.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_ksplit.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_columns.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_lanes.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_padgrid.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_planes.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_spans.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::conv {
// Defined in conv2d_utils.cpp without a declaration in its header: the shards the native op gives the call's input
// (the input's own where it keeps them).
std::tuple<ttnn::Shape, ttnn::MemoryConfig, bool> get_conv_padded_input_shape_and_mem_config(
    tt::tt_metal::distributed::MeshDevice* device,
    const ttnn::Tensor& input_tensor_,
    const Conv2dConfig& conv_config,
    std::uint32_t batch_size,
    std::uint32_t height,
    std::uint32_t width,
    std::uint32_t in_channels,
    std::uint32_t out_channels,
    bool is_mm_conv);
}  // namespace ttnn::operations::conv

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::TensorMemoryLayout;

i64 route_ceil_div(i64 a, i64 b) { return (a + b - 1) / b; }
i64 route_ceil32(i64 a) { return route_ceil_div(a, kTile) * kTile; }

bool on_host(const Tensor& tensor) { return tensor.storage_type() == ttnn::StorageType::HOST; }

// The output's (H_out, W_out), rounded down; zero where the window does not fit the padded image.
std::pair<i64, i64> output_hw(const Conv2dCall& c) {
    // span: the last offset a window can start at. Integer division truncates toward zero, so a window wider than the
    // padded image (a negative span) is told apart before the division.
    const auto out = [](i64 size, i64 pads, i64 dilation, i64 kernel, i64 stride) -> i64 {
        const i64 span = size + pads - dilation * (kernel - 1) - 1;
        return span < 0 ? 0 : span / stride + 1;
    };
    return {
        out(c.input_height, i64{c.padding[0]} + c.padding[1], c.dilation[0], c.kernel[0], c.stride[0]),
        out(c.input_width, i64{c.padding[2]} + c.padding[3], c.dilation[1], c.kernel[1], c.stride[1])};
}

// A tensor in row-major layout, or of 32x32 tiles: the only tiles the planner and the kernels read.
bool tiles_32x32(const Tensor& t) {
    if (t.layout() != Layout::TILE) {
        return true;
    }
    const auto tile = t.tensor_spec().tile();
    return tile.get_height() == kTile && tile.get_width() == kTile;
}

// A 1x1 window at stride 1, no padding, no dilation, not width-sharded: one matrix product.
bool call_is_matmul(const Conv2dCall& c) {
    const bool width = c.conv_config && c.conv_config->shard_layout == TensorMemoryLayout::WIDTH_SHARDED;
    return c.kernel == std::array<std::uint32_t, 2>{1, 1} && c.stride == std::array<std::uint32_t, 2>{1, 1} &&
           c.padding == std::array<std::uint32_t, 4>{0, 0, 0, 0} && c.dilation == std::array<std::uint32_t, 2>{1, 1} &&
           !width;
}

bool input_in_l1(const Conv2dCall& c) {
    return !on_host(c.input) && c.input.memory_config().buffer_type() == BufferType::L1;
}

DataType weight_dtype_of(const Conv2dCall& c) {
    if (c.conv_config && c.conv_config->weights_dtype) {
        return *c.conv_config->weights_dtype;
    }
    return c.weight.dtype();
}

i64 element_bytes(DataType dtype) {
    return static_cast<i64>(tt::datum_size(tt::tt_metal::datatype_to_dataformat_converter(dtype)));
}

i64 tile_bytes_of(DataType dtype) {
    return static_cast<i64>(tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(dtype)));
}

// The rows a weight prepared for the call has in each of the window's forms: tap-major dense, and every tap padded
// to whole tiles (TAPS). TAPS with spans has both, the dense rows first.
std::pair<i64, i64> prepared_rows(const Conv2dCall& c) {
    const i64 taps = static_cast<i64>(c.kernel[0]) * c.kernel[1];
    return {route_ceil32(taps * c.in_channels), taps * route_ceil32(c.in_channels)};
}

// Whether `rows` is the row count of a weight prepared for the call in one of the window's forms (plan_of tells
// whether the call's window has the form).
bool is_prepared_rows(const Conv2dCall& c, i64 rows) {
    const auto [dense_rows, tap_rows] = prepared_rows(c);
    return rows == dense_rows || rows == tap_rows || rows == dense_rows + tap_rows;
}

bool device_tensor_in_dram_interleaved(const Tensor& t) {
    return !on_host(t) && t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

// The call's Geometry, with a host input where `host_upload` puts it.
Geometry geometry_of(const Conv2dCall& c, HostUpload host_upload, bool fp32_dest_acc_en) {
    const auto [h_out, w_out] = output_hw(c);
    const Tensor& input = c.input;
    const i64 elem = element_bytes(input.dtype());
    const bool tiled = input.layout() == Layout::TILE;
    const i64 c_in_t = route_ceil_div(c.in_channels, kTile);
    const auto& shape = input.logical_shape();
    // Sticks from one image row to the next: an [N, H, W, C] tensor in tile layout pads W to whole tiles.
    const bool nhwc = shape.rank() == 4 && shape[0] == c.batch_size && shape[1] == c.input_height &&
                      !(c.batch_size == 1 && c.input_height == 1);
    const i64 w_stride = tiled && nhwc ? route_ceil32(c.input_width) : static_cast<i64>(c.input_width);
    const i64 rows = static_cast<i64>(c.batch_size) * c.input_height * w_stride;
    auto* device = call_device(c);
    const auto properties = tt::tt_metal::experimental::get_device_properties(*device);

    Geometry geo;
    Source source = Source::Dram;
    std::optional<tt::tt_metal::ShardSpec> shard;
    i64 pitch = 0;
    HostUpload upload = HostUpload::None;
    if (on_host(input)) {
        upload = host_upload;
        source = upload == HostUpload::L1Shards ? Source::Shard : Source::Dram;
        const i64 align =
            upload == HostUpload::L1Shards ? properties.node_local_mem_alignment() : properties.dram_alignment();
        pitch = route_ceil_div(static_cast<i64>(c.in_channels) * elem, align) * align;
    } else {
        const auto& config = input.memory_config();
        if (config.is_sharded()) {
            shard = config.shard_spec();
        }
        source = shard ? Source::Shard : (config.buffer_type() == BufferType::L1 ? Source::L1 : Source::Dram);
        pitch = tiled ? 0 : static_cast<i64>(input.mesh_buffer().aligned_page_size());
    }
    if (tiled) {  // the band's pitch: a stick untilized is a row of c_in_t tiles
        pitch = c_in_t * kTile * elem;
    }
    const i64 tile_bytes = tile_bytes_of(input.dtype());
    const i64 page_bytes = tiled ? tile_bytes : pitch;
    const i64 pages = tiled ? route_ceil_div(rows, kTile) * c_in_t : rows;
    const i64 shard_rows = shard ? static_cast<i64>(shard->shape[0]) : (upload == HostUpload::L1Shards ? rows : 1);
    i64 in_shard_bytes = 0;
    if (shard) {
        in_shard_bytes = shard_rows * static_cast<i64>(shard->shape[1]) * elem;
        for (const auto& core : tt::tt_metal::corerange_to_cores(
                 shard->grid, std::nullopt, shard->orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR)) {
            geo.in_shard_cores.emplace_back(core.x, core.y);
        }
    } else if (source == Source::L1) {  // interleaved in L1: pages dealt round-robin over the cores' banks
        const auto grid = device->compute_with_storage_grid_size();
        in_shard_bytes = route_ceil_div(pages, static_cast<i64>(grid.x * grid.y)) * page_bytes;
    }
    geo.n = c.batch_size;
    geo.h = c.input_height;
    geo.w = c.input_width;
    geo.c_in = c.in_channels;
    geo.c_out = c.out_channels;
    geo.kh = c.kernel[0];
    geo.kw = c.kernel[1];
    geo.sh = c.stride[0];
    geo.sw = c.stride[1];
    geo.pt = c.padding[0];
    geo.pb = c.padding[1];
    geo.pl = c.padding[2];
    geo.pr = c.padding[3];
    geo.dh = c.dilation[0];
    geo.dw = c.dilation[1];
    geo.h_out = h_out;
    geo.w_out = w_out;
    geo.tile_bytes = tile_bytes;
    geo.elem_bytes = elem;
    geo.in_shard_rows = std::min(shard_rows, rows);
    geo.in_shard_bytes = in_shard_bytes;
    geo.fp32_dest_acc_en = fp32_dest_acc_en;
    geo.has_bias = c.bias.has_value();
    geo.source = source;
    geo.in_pitch = pitch;
    geo.tiled = tiled;
    geo.in_w_stride = w_stride;
    geo.host_upload = upload;
    geo.in_shards_by_plan = upload == HostUpload::L1Shards;
    // A host input headed for L1 is one shard of all its rows here; the rule sizes the shards for each plan.
    return host_shards_for(geo, geo.m());
}

// The L1 budget of the op, and of a plan that puts the op's copy of a host input in L1: what a core's L1 has for
// a call's tensors and for the program below them, less the reserve. That is the allocator's bank where it is less
// than the unreserved region: the run holds a plan against what the allocator has left (fits_below_l1_tensors,
// l1_has_a_free_block_of), so a budget above the bank would give a call a plan that its own run then leaves.
std::pair<i64, i64> l1_budgets(tt::tt_metal::distributed::MeshDevice* device) {
    const auto properties = tt::tt_metal::experimental::get_device_properties(*device);
    const i64 unreserved = static_cast<i64>(properties.max_worker_node_local_mem_unreserved_size());
    const i64 bank = static_cast<i64>(tt::tt_metal::detail::GetMemoryView(device, BufferType::L1).total_bytes_per_bank);
    const i64 budget = std::min(unreserved, bank) - kL1ReserveBytes;
    return {budget, budget};
}

// The cores of a shard grid, in the shards' order.
std::vector<tt::tt_metal::CoreCoord> shard_cores(const tt::tt_metal::ShardSpec& spec) {
    return tt::tt_metal::corerange_to_cores(
        spec.grid, std::nullopt, spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
}

// Whether two memory configs put the same shards of a tensor of `rows` rows on the same cores in the same order.
// They may still differ as objects: a core set can be written as other ranges, and a grid may go on past the shards
// that hold rows (a trailing shard without rows is on no core's way: nothing is packed into it and nothing read).
bool same_shards(const tt::tt_metal::MemoryConfig& a, const tt::tt_metal::MemoryConfig& b, i64 rows) {
    if (a.memory_layout() != b.memory_layout() || a.buffer_type() != b.buffer_type() || !a.shard_spec().has_value() ||
        !b.shard_spec().has_value()) {
        return false;
    }
    const auto& x = *a.shard_spec();
    const auto& y = *b.shard_spec();
    if (x.shape != y.shape || x.orientation != y.orientation || x.shape[0] == 0) {
        return false;
    }
    const auto x_cores = shard_cores(x);
    const auto y_cores = shard_cores(y);
    if (a.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        return x_cores == y_cores;
    }
    const auto with_rows = static_cast<std::size_t>(route_ceil_div(rows, static_cast<i64>(x.shape[0])));
    return x_cores.size() >= with_rows && y_cores.size() >= with_rows &&
           std::equal(x_cores.begin(), x_cores.begin() + with_rows, y_cores.begin());
}

// The rows of the call's output as a tensor in tile layout holds them: whole tiles.
i64 output_rows(const Conv2dCall& c) {
    const auto [h_out, w_out] = output_hw(c);
    return route_ceil32(static_cast<i64>(c.batch_size) * h_out * w_out);
}

// The memory config of the shards that the plan's clusters pack the output into.
tt::tt_metal::MemoryConfig plan_output_memory_config(const Plan& plan, const tt::tt_metal::CoreCoord& grid) {
    switch (plan.kind) {
        case PlanKind::Pad: return padgrid_output_memory_config(plan, grid);
        case PlanKind::Ksplit: return ksplit_output_memory_config(plan);
        case PlanKind::Lanes: return lanes_output_memory_config(plan);
        case PlanKind::Spans: return spans_output_memory_config(plan);
        case PlanKind::Columns: return columns_output_memory_config(plan);
        case PlanKind::Base:
        case PlanKind::NeoChannels:
        case PlanKind::Planes: break;
    }
    return output_memory_config(plan, grid);
}

// The memory config the native op returns the call's output in, where both paths shard the output in L1: the input is
// height-sharded in L1, or the call is one matrix product from outside L1 that asks for height shards or for block
// shards. It is conv2d_L1's computation, by the helpers conv2d_L1 calls: the input's grid (or, with
// reshard_if_not_optimal, the grid of the output's tile-rows), and shards of ceil(tile-rows / shards) tile-rows; for
// a block request, the grid conv2d_L1 shards the input over, which the product's output keeps. A matrix product on an
// input height-sharded in L1 has its output on the first cores of that grid that its rows need: the native op runs it
// as a matmul, which sizes its output's grid from its rows and the shard height, so a trailing shard of the input's
// grid that holds no rows has none in the output. nullopt for every other output, for a window that is its own
// stride, which the native op folds into the channels first, and for a call the native op refuses for its block
// height (act_block_h_override not whole tiles), which this path does not read.
std::optional<tt::tt_metal::MemoryConfig> native_output_memory_config_of(const Conv2dCall& c) {
    namespace conv = ttnn::operations::conv;
    using ttnn::operations::sliding_window::ParallelConfig;
    if (c.kernel == c.stride && c.stride[0] > 1) {
        return std::nullopt;
    }
    const ttnn::prim::Conv2dConfig config = c.conv_config.value_or(ttnn::prim::Conv2dConfig{});
    if (config.act_block_h_override % kTile != 0) {
        return std::nullopt;
    }
    const bool height_asked = config.shard_layout == TensorMemoryLayout::HEIGHT_SHARDED;
    const bool block_asked = config.shard_layout == TensorMemoryLayout::BLOCK_SHARDED;
    auto* device = call_device(c);
    const auto grid = device->compute_with_storage_grid_size();
    const bool matmul = conv::use_matmul_for_1x1_conv(c.kernel, c.stride, c.padding, c.dilation, c.groups, config);
    const auto [h_out, w_out] = output_hw(c);
    const auto out_height = static_cast<std::uint32_t>(h_out);
    const auto out_width = static_cast<std::uint32_t>(w_out);
    ParallelConfig parallel;
    const bool shards_in_l1 =
        !on_host(c.input) && c.input.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
    if (shards_in_l1) {
        if (config.reshard_if_not_optimal && !height_asked) {
            return std::nullopt;
        }
        const tt::tt_metal::MemoryConfig memory = std::get<1>(conv::get_conv_padded_input_shape_and_mem_config(
            device, c.input, config, c.batch_size, out_height, out_width, c.in_channels, c.out_channels, matmul));
        if (memory.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED || !memory.shard_spec().has_value()) {
            return std::nullopt;
        }
        parallel = ParallelConfig{
            .grid = memory.shard_spec()->grid,
            .shard_scheme = memory.memory_layout(),
            .shard_orientation = memory.shard_spec()->orientation};
    } else if (matmul && height_asked && !input_in_l1(c)) {
        // The channels' alignment is not read for height shards.
        parallel = conv::determine_parallel_config(
            TensorMemoryLayout::HEIGHT_SHARDED,
            c.batch_size,
            c.in_channels,
            out_height,
            out_width,
            c.out_channels,
            static_cast<std::uint32_t>(kTile),
            grid,
            tt::tt_metal::ShardOrientation::ROW_MAJOR,
            false,
            true,
            true,
            config.act_block_h_override);
    } else if (matmul && block_asked && !input_in_l1(c)) {
        // conv2d_L1 shards such an input in blocks over the grid this helper gives it, and the product keeps the grid.
        const tt::tt_metal::MemoryConfig memory = std::get<1>(conv::get_conv_padded_input_shape_and_mem_config(
            device, c.input, config, c.batch_size, out_height, out_width, c.in_channels, c.out_channels, matmul));
        if (memory.memory_layout() != TensorMemoryLayout::BLOCK_SHARDED || !memory.shard_spec().has_value()) {
            return std::nullopt;
        }
        parallel = ParallelConfig{
            .grid = memory.shard_spec()->grid,
            .shard_scheme = memory.memory_layout(),
            .shard_orientation = memory.shard_spec()->orientation};
    } else {
        return std::nullopt;
    }
    const ParallelConfig output_parallel = conv::determine_output_parallel_config(
        parallel,
        conv::get_output_compute_grid_size(grid, config, parallel),
        c.out_channels,
        parallel.shard_orientation,
        matmul);
    tt::tt_metal::MemoryConfig memory = conv::create_sharded_memory_config_from_parallel_config(
        ttnn::Shape(
            {1, 1, c.batch_size * out_height * out_width, static_cast<std::uint32_t>(route_ceil32(c.out_channels))}),
        output_parallel,
        static_cast<std::uint32_t>(kTile));
    if (!matmul || !shards_in_l1 || !memory.shard_spec().has_value()) {
        return memory;
    }
    // The matmul's output (MatmulMultiCoreReuseMultiCast1DProgramConfig: compute_output_specs): as many shards of
    // the conv's shard height as the tile-rows of its first operand need, on the first cores, row by row, of the
    // bounding box of the conv's grid. The operand is the input as the native op flattens it to [1, 1, rows, C], with
    // its padded rows: a tensor that is flat already keeps them (a conv2d output can hold more than its rows need),
    // and one that keeps the image's shape in tile layout with a W that is not whole tiles is laid out again, in the
    // tile-rows its N H W rows need.
    const auto& shard = *memory.shard_spec();
    const auto& logical = c.input.logical_shape();
    const auto& padded = c.input.padded_shape();
    const bool image_rows_padded =
        logical.rank() == 4 && (logical[0] != 1 || logical[1] != 1) && padded[-2] != logical[-2];
    const i64 tile_rows = image_rows_padded ? output_rows(c) / kTile
                                            : route_ceil_div(static_cast<i64>(padded.volume() / padded[-1]), kTile);
    const i64 shard_tile_rows = route_ceil_div(static_cast<i64>(shard.shape[0]), kTile);
    const auto cores = static_cast<std::uint32_t>(route_ceil_div(tile_rows, shard_tile_rows));
    return tt::tt_metal::MemoryConfig{
        memory.memory_layout(),
        memory.buffer_type(),
        tt::tt_metal::ShardSpec(
            tt::tt_metal::num_cores_to_corerangeset(cores, shard.grid.bounding_box().grid_size(), true),
            shard.shape,
            tt::tt_metal::ShardOrientation::ROW_MAJOR)};
}

// A host weight's or bias's values in bfloat16: its own, or a float32 tensor's converted as the native op converts
// what it prepares (ttnn::to_dtype).
std::vector<bfloat16> host_bfloat16(const Tensor& tensor) {
    return (tensor.dtype() == DataType::BFLOAT16 ? tensor : ttnn::to_dtype(tensor, DataType::BFLOAT16))
        .to_vector<bfloat16>();
}

// The weight prepared: [C_out, C_in, kH, kW] on the host -> [1, 1, K_pad, C_out_pad] in tile layout, interleaved
// in DRAM, row (a * kW + b) * C_in + c holding weight[:, c, a, b] (with every tap padded to ceil32(C_in) rows for
// TAPS), zeros in the padding. TAPS with spans (`span_rows`, the plan's dense K tiles' rows): those rows unpadded
// first, then the padded taps.
Tensor prepare_weight(
    const Conv2dCall& c, bool padded_taps, i64 span_rows, tt::tt_metal::distributed::MeshDevice* device) {
    const std::vector<bfloat16> w = host_bfloat16(c.weight);
    const i64 c_out = c.out_channels, c_in = c.in_channels, kh = c.kernel[0], kw = c.kernel[1];
    const i64 tap_rows = padded_taps ? route_ceil32(c_in) : c_in;
    TT_FATAL(
        span_rows == 0 || (padded_taps && span_rows == kh * kw * c_in && span_rows % kTile == 0),
        "conv2d: the spans' weight rows are {}, the window's {} unpadded rows in whole tiles",
        span_rows,
        kh * kw * c_in);
    const i64 k_pad = route_ceil32(span_rows + kh * kw * tap_rows);
    const i64 c_pad = route_ceil32(c_out);
    std::vector<bfloat16> matrix(static_cast<std::size_t>(k_pad * c_pad), bfloat16(0.0f));
    for (i64 a = 0; a < kh; ++a) {
        for (i64 b = 0; b < kw; ++b) {
            for (i64 ci = 0; ci < c_in; ++ci) {
                const i64 row = span_rows + (a * kw + b) * tap_rows + ci;
                const i64 span_row = (a * kw + b) * c_in + ci;
                for (i64 o = 0; o < c_out; ++o) {
                    const bfloat16 value = w[((o * c_in + ci) * kh + a) * kw + b];
                    matrix[row * c_pad + o] = value;
                    if (span_rows != 0) {
                        matrix[span_row * c_pad + o] = value;
                    }
                }
            }
        }
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(k_pad), static_cast<std::uint32_t>(c_pad)}),
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    return Tensor::from_vector(std::move(matrix), spec, device);
}

// The bias prepared: [1, 1, 1, C_out] on the host -> [1, 1, 1, C_out_pad] in tile layout, interleaved in DRAM.
Tensor prepare_bias(const Tensor& bias, i64 c_out, tt::tt_metal::distributed::MeshDevice* device) {
    std::vector<bfloat16> values = host_bfloat16(bias);
    values.resize(static_cast<std::size_t>(route_ceil32(c_out)), bfloat16(0.0f));
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, 1, static_cast<std::uint32_t>(route_ceil32(c_out))}),
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    return Tensor::from_vector(std::move(values), spec, device);
}

}  // namespace

Conv2dCall make_call(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    tt::tt_metal::distributed::MeshDevice* device,
    std::uint32_t in_channels,
    std::uint32_t out_channels,
    std::uint32_t batch_size,
    std::uint32_t input_height,
    std::uint32_t input_width,
    std::array<std::uint32_t, 2> kernel_size,
    std::array<std::uint32_t, 2> stride,
    const std::variant<std::array<std::uint32_t, 2>, std::array<std::uint32_t, 4>>& padding,
    std::array<std::uint32_t, 2> dilation,
    std::uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const ttnn::prim::Conv2dConfig>& conv_config,
    const std::optional<const DeviceComputeKernelConfig>& compute_config,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const ttnn::prim::Conv2dSliceConfig>& slice_config) {
    Conv2dCall call{
        .input = input_tensor,
        .weight = weight_tensor,
        .device = device,
        .in_channels = in_channels,
        .out_channels = out_channels,
        .batch_size = batch_size,
        .input_height = input_height,
        .input_width = input_width,
        .kernel = kernel_size,
        .stride = stride,
        .padding = ttnn::operations::sliding_window::get_pair_n4_padding(padding),
        .dilation = dilation,
        .groups = groups,
    };
    if (dtype.has_value()) {
        call.dtype = *dtype;
    }
    if (bias_tensor.has_value()) {
        call.bias = *bias_tensor;
    }
    if (conv_config.has_value()) {
        call.conv_config = *conv_config;
    }
    if (compute_config.has_value()) {
        call.compute_config = *compute_config;
    }
    if (memory_config.has_value()) {
        call.memory_config = *memory_config;
    }
    if (slice_config.has_value()) {
        call.slice_config = *slice_config;
    }
    return call;
}

tt::tt_metal::distributed::MeshDevice* call_device(const Conv2dCall& call) {
    return on_host(call.input) ? call.device : call.input.device();
}

bool supported_execution_controls(const Conv2dCall& call) {
    if (call.slice_config.has_value()) {
        return false;
    }
    if (call.conv_config) {
        const auto& cfg = *call.conv_config;
        if (cfg.override_sharding_config || cfg.override_output_sharding_config || cfg.core_grid.has_value() ||
            cfg.transpose_shards) {
            return false;
        }
    }
    return true;
}

namespace {

// Whether the native op refuses the call for its input's grid. A call that is not a matrix product goes through the
// native op's halo, which addresses shard i of a height-sharded input by the row walk from the origin and refuses any
// other grid (validate_sliding_window_shard_grid). The grid is the one the native op gives the call: the input's own
// where it keeps the input's shards, its own (a row walk) where it reshards.
bool native_refuses_input_grid(const Conv2dCall& c) {
    namespace conv = ttnn::operations::conv;
    if (on_host(c.input) || c.input.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED ||
        !c.input.memory_config().shard_spec().has_value() || (c.kernel == c.stride && c.stride[0] > 1)) {
        return false;
    }
    const ttnn::prim::Conv2dConfig config = c.conv_config.value_or(ttnn::prim::Conv2dConfig{});
    // (a block height that is not whole tiles: the native op refuses the call for that, and its helper below with it;
    // the codegen path does not read the field)
    if (config.act_block_h_override % kTile != 0 ||
        conv::use_matmul_for_1x1_conv(c.kernel, c.stride, c.padding, c.dilation, c.groups, config)) {
        return false;
    }
    const auto [h_out, w_out] = output_hw(c);
    const tt::tt_metal::MemoryConfig memory = std::get<1>(conv::get_conv_padded_input_shape_and_mem_config(
        call_device(c),
        c.input,
        config,
        c.batch_size,
        static_cast<std::uint32_t>(h_out),
        static_cast<std::uint32_t>(w_out),
        c.in_channels,
        c.out_channels,
        false));
    if (memory.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED || !memory.shard_spec().has_value()) {
        return false;
    }
    const auto cores = shard_cores(*memory.shard_spec());
    const std::uint32_t width =
        ttnn::operations::sliding_window::sliding_window_shard_row_width(memory.shard_spec()->grid, false);
    for (std::uint32_t i = 0; i < cores.size(); ++i) {
        if (cores[i] != tt::tt_metal::CoreCoord(i % width, i / width)) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::string scope_refusal(const Conv2dCall& c) {
    // The malformed calls: the native op reports them.
    for (std::uint32_t v : {c.in_channels, c.out_channels, c.batch_size, c.input_height, c.input_width, c.groups}) {
        if (v < 1) {
            return "a dimension or groups below 1";
        }
    }
    if (std::min({c.kernel[0], c.kernel[1], c.stride[0], c.stride[1], c.dilation[0], c.dilation[1]}) < 1) {
        return "a kernel, stride or dilation below 1";
    }
    const auto& shape = c.input.logical_shape();
    const bool flattened = shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 &&
                           shape[2] == c.batch_size * c.input_height * c.input_width && shape[3] == c.in_channels;
    const bool nhwc = shape.rank() == 4 && shape[0] == c.batch_size && shape[1] == c.input_height &&
                      shape[2] == c.input_width && shape[3] == c.in_channels;
    if (!flattened && !nhwc) {
        return "input_shape: neither flattened nor nhwc";
    }
    const auto [h_out, w_out] = output_hw(c);
    if (h_out < 1 || w_out < 1) {
        return "the window does not fit the padded image";
    }
    auto* device = call_device(c);
    if (device == nullptr) {
        return "a host input without a device";
    }
    // The program runs on the input's device and binds the other operands by their buffers' addresses there.
    if ((!on_host(c.weight) && c.weight.device() != device) ||
        (c.bias.has_value() && !on_host(*c.bias) && c.bias->device() != device)) {
        return "device: a weight or bias on another device";
    }
    // The input: dtype, layout and placement.
    if (c.input.dtype() != DataType::BFLOAT16) {
        return "dtype: not bfloat16";
    }
    if (!tiles_32x32(c.input)) {
        return "tile: not 32x32";
    }
    // The kernels step through an input by the call's channels: stick by stick of a row-major one, and over the tiles
    // that the channels fill of a tile-row of a tiled one. An input laid out with more padded channels than that lies
    // at another pitch.
    const std::uint32_t laid_channels =
        c.input.layout() == Layout::TILE ? static_cast<std::uint32_t>(route_ceil32(c.in_channels)) : c.in_channels;
    if (c.input.padded_shape()[-1] != laid_channels) {
        return "input_shape: channels padded past the call's";
    }
    if (!on_host(c.input)) {
        const auto& config = c.input.memory_config();
        const auto layout = config.memory_layout();
        if (layout != TensorMemoryLayout::INTERLEAVED && layout != TensorMemoryLayout::HEIGHT_SHARDED) {
            return "sharding: neither height nor interleaved";
        }
        if (layout == TensorMemoryLayout::HEIGHT_SHARDED &&
            (config.buffer_type() != BufferType::L1 || !config.shard_spec().has_value())) {
            return "sharding: a height-sharded input outside L1";
        }
        if (native_refuses_input_grid(c)) {
            return "sharding: a window call on shards that are not the row walk from the origin";
        }
    }
    // The window.
    if (c.kernel[0] != c.kernel[1]) {
        return "window: a rectangular kernel";
    }
    if (c.stride != std::array<std::uint32_t, 2>{1, 1} && c.stride != std::array<std::uint32_t, 2>{2, 2}) {
        return "window: a stride other than 1 or 2";
    }
    const auto [top, bottom, left, right] = c.padding;
    if (top != bottom || left != right) {
        return "pad: asymmetric";
    }
    const bool same = 2 * top == c.dilation[0] * (c.kernel[0] - 1) && 2 * left == c.dilation[1] * (c.kernel[1] - 1);
    if (!same && (top != 0 || left != 0)) {
        return "pad: symmetric";
    }
    if (c.dilation != std::array<std::uint32_t, 2>{1, 1}) {
        return "dilate: dilated";
    }
    if (c.groups != 1) {
        return "groups_mode: not single";
    }
    if (c.dtype.has_value() && *c.dtype != c.input.dtype()) {
        return "dtype_argument: not the input's";
    }
    // The conv_config fields that are properties of the call.
    if (c.conv_config) {
        const auto& cfg = *c.conv_config;
        if (cfg.activation.has_value() &&
            (cfg.activation->type() != ttnn::operations::unary::UnaryOpType::RELU || cfg.activation->has_parameter())) {
            return "activation: not none or relu";
        }
        // A block-sharded output is that of a matrix product from the host (KSPLIT).
        const bool block =
            cfg.shard_layout == TensorMemoryLayout::BLOCK_SHARDED && on_host(c.input) && call_is_matmul(c);
        if (cfg.shard_layout.has_value() && *cfg.shard_layout != TensorMemoryLayout::HEIGHT_SHARDED && !block) {
            return "shard_layout: not none, height, or block for a matrix product from the host";
        }
        if (cfg.output_layout != Layout::TILE) {
            return "output_layout: not tile";
        }
        if (cfg.padding_mode != ttnn::operations::sliding_window::PaddingMode::Zeros) {
            return "pad_mode: not zeros";
        }
    }
    if (c.memory_config.has_value()) {
        return "output_memory: a memory_config";
    }
    if (c.slice_config.has_value()) {
        return "slice_config: a slice configuration";
    }
    // The weight: a host tensor in row-major layout, [C_out, C_in, kH, kW], prepared in bfloat16; or one this route
    // prepared. A host weight is bfloat16 or float32: the route converts a float32 one as the native op does while it
    // prepares it, and takes it only where what it then returns is the native op's prepared weight itself (the window's
    // dense rows and the output's channels in whole tiles). The caller keeps what the call returns, and a later call
    // that has to run on the native op must find a weight it reads. Any other dtype of a host weight would be converted
    // by the native op in a way this route does not repeat.
    if (weight_dtype_of(c) != DataType::BFLOAT16) {
        return "weight_dtype: not bfloat16";
    }
    const auto& w_shape = c.weight.logical_shape();
    if (on_host(c.weight)) {
        if (c.weight.layout() != Layout::ROW_MAJOR) {
            return "weight_form: a host weight in tile layout";
        }
        const bool whole_tiles = (static_cast<i64>(c.in_channels) * c.kernel[0] * c.kernel[1]) % kTile == 0 &&
                                 static_cast<i64>(c.out_channels) % kTile == 0;
        if (c.weight.dtype() != DataType::BFLOAT16 && !(c.weight.dtype() == DataType::FLOAT32 && whole_tiles)) {
            return "weight_form: converted";
        }
        if (w_shape.rank() != 4 || w_shape[0] != c.out_channels || w_shape[1] != c.in_channels ||
            w_shape[2] != c.kernel[0] || w_shape[3] != c.kernel[1]) {
            return "weight_form: not [C_out, C_in, kH, kW]";
        }
    } else {
        // This route's layout (prepare_weight): [1, 1, K, W] with K and W whole tiles, its logical shape its padded
        // one. The native op's prepared weight keeps C_in * kH * kW rows and C_out columns as its logical shape
        // and may pad the rows further, so a native weight whose rows or columns are not whole tiles, or that
        // carries padding, is told apart here and stays native. Where its shape is this route's, the two cannot be
        // told apart by shape, layout or dtype; the native op's weight then holds the rows tap-major, row
        // (a * kW + b) * C_in + c, which is this route's DENSE layout, and the call takes it as such (plan_of reads
        // the form from the rows). A native layout with the same shape and another row
        // order would be read wrongly.
        if (c.weight.layout() != Layout::TILE || !tiles_32x32(c.weight) || c.weight.dtype() != DataType::BFLOAT16 ||
            !device_tensor_in_dram_interleaved(c.weight) || w_shape.rank() != 4 || w_shape[0] != 1 || w_shape[1] != 1 ||
            !is_prepared_rows(c, static_cast<i64>(w_shape[2])) || w_shape[3] != route_ceil32(c.out_channels) ||
            c.weight.padded_shape() != w_shape) {
            return "weight_form: a device weight not prepared by this route";
        }
    }
    // The bias: required; a host [1, 1, 1, C_out] row-major tensor in bfloat16 or float32 (prepared in bfloat16 as
    // the weight is), or one this route prepared.
    if (!c.bias.has_value()) {
        return "bias: none";
    }
    const auto& b_shape = c.bias->logical_shape();
    if (on_host(*c.bias)) {
        if (b_shape.rank() != 4 || b_shape[0] != 1 || b_shape[1] != 1 || b_shape[2] != 1 ||
            b_shape[3] != c.out_channels || c.bias->layout() != Layout::ROW_MAJOR) {
            return "bias: not a [1, 1, 1, C_out] row-major tensor";
        }
        if (c.bias->dtype() != DataType::BFLOAT16 && c.bias->dtype() != DataType::FLOAT32) {
            return "bias: not bfloat16 or float32";
        }
    } else if (
        c.bias->layout() != Layout::TILE || !tiles_32x32(*c.bias) || c.bias->dtype() != DataType::BFLOAT16 ||
        !device_tensor_in_dram_interleaved(*c.bias) || b_shape.rank() != 4 || b_shape[0] != 1 || b_shape[1] != 1 ||
        b_shape[2] != 1 || b_shape[3] != route_ceil32(c.out_channels)) {
        return "bias: a device bias not prepared by this route";
    }
    return {};
}

DeviceComputeKernelConfig resolved_compute_config(const Conv2dCall& call) {
    if (call.compute_config.has_value()) {
        return *call.compute_config;
    }
    return ttnn::operations::conv::get_conv_default_compute_kernel_config(
        call_device(call), call.input.dtype(), weight_dtype_of(call));
}

namespace {

// What the rule needs of the call: the geometries of the places its input may be in, the output's place and the
// route's L1 budgets (l1_budgets).
PlanInputs plan_inputs_of(const Conv2dCall& c) {
    auto* device = call_device(c);
    const bool fp32 = resolved_compute_config(c).fp32_dest_acc_en;
    PlanInputs inputs;
    inputs.host = on_host(c.input);
    if (inputs.host) {
        inputs.geos = {geometry_of(c, HostUpload::L1Shards, fp32), geometry_of(c, HostUpload::Dram, fp32)};
    } else {
        inputs.geos = {geometry_of(c, HostUpload::None, fp32)};
    }
    if (!on_host(c.weight)) {
        inputs.weight_rows = static_cast<i64>(c.weight.logical_shape()[2]);
    } else if (c.weight.dtype() == DataType::FLOAT32) {
        // A float32 host weight is prepared in the native op's layout, the window's dense rows (scope_refusal): the
        // plan is chosen as for that prepared weight.
        inputs.weight_rows = static_cast<i64>(c.in_channels) * c.kernel[0] * c.kernel[1];
    }
    inputs.is_matmul = call_is_matmul(c);
    if (c.conv_config && c.conv_config->shard_layout.has_value()) {
        inputs.request = *c.conv_config->shard_layout == TensorMemoryLayout::BLOCK_SHARDED ? OutputRequest::Block
                                                                                           : OutputRequest::Height;
    }
    // The output goes to DRAM, interleaved, where the native op's does: the input is not in L1, and the call is not
    // one matrix product that asks for a shard layout.
    inputs.out_dram = !input_in_l1(c) && (!inputs.is_matmul || inputs.request == OutputRequest::None);
    const auto grid = device->compute_with_storage_grid_size();
    inputs.grid_x = static_cast<i64>(grid.x);
    inputs.grid_y = static_cast<i64>(grid.y);
    std::tie(inputs.l1_budget, inputs.host_l1_budget) = l1_budgets(device);
    inputs.weight_bf16 = weight_dtype_of(c) == DataType::BFLOAT16;
    inputs.l1_alignment =
        static_cast<i64>(tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment());
    // What PADGRID's row pass asks: the call gives its input up.
    inputs.input_freed = c.conv_config && c.conv_config->deallocate_activation && input_in_l1(c);
    const std::optional<tt::tt_metal::MemoryConfig> native = native_output_memory_config_of(c);
    const bool native_shards = native.has_value() && native->shard_spec().has_value();
    // SPANS in place and the LanesPlan at stride 2 pack the output into the native op's shards: their cores and
    // tile-rows (no tile-rows where the shards are not whole ones).
    if (!inputs.host && input_in_l1(c) && native_shards) {
        for (const auto& core : shard_cores(*native->shard_spec())) {
            inputs.native_out_cores.emplace_back(static_cast<i64>(core.x), static_cast<i64>(core.y));
        }
        const i64 shard_rows = static_cast<i64>(native->shard_spec()->shape[0]);
        inputs.native_out_rows = shard_rows % kTile == 0 ? shard_rows / kTile : 0;
    }
    // The native op's shards as every geometry of the call states them (Geometry::native_out_rows): height shards of
    // whole tile-rows in L1 on the grid's first cores, row by row.
    if (native_shards && native->memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
        native->buffer_type() == BufferType::L1) {
        const auto& shard = *native->shard_spec();
        const auto cores = shard_cores(shard);
        bool row_walk = shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR && shard.shape[0] % kTile == 0;
        for (std::size_t i = 0; i < cores.size() && row_walk; ++i) {
            row_walk = cores[i] == tt::tt_metal::CoreCoord(i % grid.x, i / grid.x);
        }
        if (row_walk) {
            for (auto& geo : inputs.geos) {
                geo.native_out_rows = static_cast<i64>(shard.shape[0]) / kTile;
                geo.native_out_cores = static_cast<i64>(cores.size());
            }
        }
    }
    return inputs;
}

// The L1 between the start of the unreserved region, where tt-metal lays a program's rings and scratchpads, and the
// lowest tensor that L1 holds now.
i64 l1_below_tensors(tt::tt_metal::distributed::MeshDevice* device) {
    return static_cast<i64>(ttnn::operations::core::available_program_l1_capacity(device));
}

// Whether the plan's program fits below the tensors that L1 holds now. tt-metal refuses a program whose rings reach a
// tensor when it lays the program out.
bool fits_below_l1_tensors(const Plan& plan, tt::tt_metal::distributed::MeshDevice* device) {
    return plan.static_bytes() <= l1_below_tensors(device);
}

// Whether every core's L1 has a free block of `bytes` now: a tensor of that size a core can be allocated.
bool l1_has_a_free_block_of(i64 bytes, tt::tt_metal::distributed::MeshDevice* device) {
    const auto view = tt::tt_metal::detail::GetMemoryView(device, BufferType::L1);
    return bytes <= static_cast<i64>(view.largest_contiguous_bytes_free_per_bank);
}

// Why a plan does not run in L1 as it is now, for the log and for a message: its program against the L1 below the
// tensors, and its store of `bytes` against the largest free block.
std::string no_room_below_l1_tensors(const Plan& plan, tt::tt_metal::distributed::MeshDevice* device) {
    return fmt::format(
        "its program takes {} B of L1 below the tensors, where {} B are free",
        plan.static_bytes(),
        l1_below_tensors(device));
}
std::string no_free_block_of(i64 bytes, tt::tt_metal::distributed::MeshDevice* device) {
    return fmt::format(
        "its store takes a free block of {} B on every core, and the largest free block of L1 is {} B",
        bytes,
        tt::tt_metal::detail::GetMemoryView(device, BufferType::L1).largest_contiguous_bytes_free_per_bank);
}

// A plan is the call's only where its clusters pack the output into the shards the native op returns it in (the
// same shards on the same cores in the same order: same_shards), or the native op returns it in no shards of L1. A
// plan that packs other shards is no plan of the call: the choice then has none, and its refusal says why. The call
// is the native op's.
constexpr const char* kOutputNotNative = "the plan's output shards are not the native op's";
PlanChoice with_the_native_output(const Conv2dCall& c, PlanChoice choice) {
    if (!choice.plan.has_value()) {
        return choice;
    }
    const std::optional<tt::tt_metal::MemoryConfig> native = native_output_memory_config_of(c);
    const auto grid = call_device(c)->compute_with_storage_grid_size();
    if (native.has_value() && !same_shards(plan_output_memory_config(*choice.plan, grid), *native, output_rows(c))) {
        return {std::nullopt, kOutputNotNative};
    }
    return choice;
}

// Whether what the device launches now is recorded to be launched again: a trace is being captured on one of the
// device's command queues, or a command list is being recorded on this thread. A replay launches the recorded
// commands as they are, so every kernel gets the runtime arguments of the recording again.
bool launch_is_recorded(tt::tt_metal::distributed::MeshDevice& device) {
    if (ttnn::device_operation::detail::is_recording_command_list()) {
        return true;
    }
    for (std::uint8_t cq = 0; cq < device.num_hw_cqs(); ++cq) {
        if (device.mesh_command_queue(cq).trace_id().has_value()) {
            return true;
        }
    }
    return false;
}

// A plan whose kernels tell a launch's words in L1 from an earlier launch's by the launch's nonce: the marks of a
// stream and the ready words and counts beside it (LANES, SPANS, COLUMNS), and the ready words of PADGRID's row pass.
bool carries_launch_nonce(const Plan& plan) {
    return plan.kind == PlanKind::Lanes || plan.kind == PlanKind::Spans || plan.kind == PlanKind::Columns ||
           (plan.kind == PlanKind::Pad && plan.geo.in_untilize);
}

// Such a plan is no plan of a launch that is recorded: the host renews the nonce at every launch it makes, and a
// replay is none of its own. The words that one replay left in L1 would pass for the next one's: a ready word ahead
// of the rows it stands for, a mark ahead of its tiles. The call is the native op's.
constexpr const char* kLaunchRecorded =
    "the plan tells its launches apart by a nonce the host renews, and this launch is recorded for replay";
PlanChoice for_this_launch(const Conv2dCall& c, PlanChoice choice) {
    if (choice.plan.has_value() && carries_launch_nonce(*choice.plan) && launch_is_recorded(*call_device(c))) {
        return {std::nullopt, kLaunchRecorded};
    }
    return choice;
}

// The plan the rule gives the call for the L1 that is free below the tensors L1 holds now, before the op puts its own
// there, among the plans of a smaller footprint than `route_plan`: the rule's footprint counts the op's own tensors,
// so such a plan's program ends below them wherever the allocator puts them.
PlanChoice plan_below_l1_tensors(const Conv2dCall& c, const Plan& route_plan) {
    PlanInputs inputs = plan_inputs_of(c);
    // The footprint counts the shard of an input that is in L1 already, which is one of the tensors above the free L1.
    const i64 input_bytes = inputs.host ? 0 : inputs.geos.front().in_shard_bytes;
    const i64 budget = std::min(l1_below_tensors(call_device(c)) + input_bytes, route_plan.footprint_bytes() - 1);
    inputs.l1_budget = std::min(inputs.l1_budget, budget);
    inputs.host_l1_budget = std::min(inputs.host_l1_budget, budget);
    return for_this_launch(c, with_the_native_output(c, plan_of(inputs)));
}

}  // namespace

PlanChoice plan_of_call(const Conv2dCall& c) {
    return for_this_launch(c, with_the_native_output(c, plan_of(plan_inputs_of(c))));
}

bool supported_by_codegen(const Conv2dCall& call) {
    if (!scope_refusal(call).empty()) {
        return false;
    }
    const PlanChoice choice = plan_of_call(call);
    return choice.plan.has_value();
}

PadRegimes pad_regimes_of_call(const Conv2dCall& call, const Plan& plan) {
    auto* device = call_device(call);
    return PadRegimes{.head_wave = padgrid_head_wave(plan, *device)};
}

bool is_demoted(const Conv2dCall& /*call*/) { return false; }

std::optional<tt::tt_metal::MemoryConfig> native_output_memory_config(const Conv2dCall& c) {
    return native_output_memory_config_of(c);
}

bool weight_in_codegen_layout_only(const Conv2dCall& c) {
    if (on_host(c.weight) || c.weight.layout() != Layout::TILE || !tiles_32x32(c.weight) ||
        c.weight.dtype() != DataType::BFLOAT16 || !device_tensor_in_dram_interleaved(c.weight)) {
        return false;
    }
    const auto& shape = c.weight.logical_shape();
    if (shape.rank() != 4 || shape[0] != 1 || shape[1] != 1 || !is_prepared_rows(c, static_cast<i64>(shape[2])) ||
        shape[3] != route_ceil32(c.out_channels) || c.weight.padded_shape() != shape) {
        return false;
    }
    // The native op's prepared weight has the logical shape [1, 1, C_in * kH * kW, C_out]; where this route's matches
    // it, the two are one tap-major matrix (see scope_refusal).
    const i64 native_rows = static_cast<i64>(c.kernel[0]) * c.kernel[1] * c.in_channels;
    return shape[2] != native_rows || shape[3] != c.out_channels;
}

bool supported_arch(const Conv2dCall& call) {
    const auto* device = call_device(call);
    return device != nullptr && device->arch() == tt::ARCH::QUASAR;
}

bool routes_to_codegen(const Conv2dCall& call) {
    return supported_arch(call) && supported_execution_controls(call) && supported_by_codegen(call) &&
           !is_demoted(call);
}

namespace {

// The call with `plan`: the output, the op's copy of a host input, the prepared weight and bias and one dispatch.
// nullopt, with nothing of the op's left allocated and the reason in `no_room`, where the plan's program does not fit
// below the tensors in L1 once the op's own are there, or where L1 has no room for the store of a plan that has one.
std::optional<Conv2dCodegenResult> run_plan(const Conv2dCall& c, const Plan& plan, std::string& no_room) {
    // regime PLANES: a host input uploaded as tap planes
    const bool planes = plan.kind == PlanKind::Planes;
    // regime KSPLIT: a host input and the output block-sharded over the plan's g_m x g_k clusters
    const bool ksplit = plan.kind == PlanKind::Ksplit;
    // regime LANES: a tiled input on the device, the output on its shards
    const bool lanes = plan.kind == PlanKind::Lanes;
    // regime SPANS in place: a row-major input on the device, the output on its shards' cores
    const bool spans = plan.kind == PlanKind::Spans;
    // regime COLUMNS: a tiled input on the device, the output on its shards
    const bool columns = plan.kind == PlanKind::Columns;

    auto* device = call_device(c);
    const auto grid = device->compute_with_storage_grid_size();
    const bool host = on_host(c.input);
    const auto [h_out, w_out] = output_hw(c);
    // The plan's clusters pack the output into the plan's shards, which are the native op's wherever the native op
    // returns the output in shards of L1 (the same shards on the same cores in the same order: the route gives a call
    // no other plan, plan_of_call). The output then takes the native op's memory config, which may write the core set
    // as other ranges, or have a grid that stops, or goes on, where the shards with rows end.
    const std::optional<tt::tt_metal::MemoryConfig> native_memory = native_output_memory_config_of(c);
    tt::tt_metal::MemoryConfig out_memory = plan_output_memory_config(plan, grid);
    if (native_memory.has_value()) {
        TT_FATAL(
            same_shards(out_memory, *native_memory, output_rows(c)),
            "conv2d codegen: the plan packs the output into other shards than the native op returns it in");
        out_memory = *native_memory;
    }
    // The output before the op's own copy of a host input: it lies in L1 where it would without that copy, which is
    // freed after the dispatch and leaves no hole under it.
    const tt::tt_metal::TensorSpec out_spec(
        ttnn::Shape(
            {1,
             1,
             static_cast<std::uint32_t>(static_cast<i64>(c.batch_size) * h_out * w_out),
             static_cast<std::uint32_t>(c.out_channels)}),
        tt::tt_metal::TensorLayout(c.input.dtype(), tt::tt_metal::PageConfig(Layout::TILE), out_memory));
    Tensor output = ttnn::create_device_tensor(out_spec, device);
    // A LanesPlan's, a SpansPlan's or a ColumnsPlan's store, for the call: allocated after the output, freed after
    // the dispatch, it leaves no hole. It is a tensor on every core, so it needs a free block of its size beside what
    // L1 holds with the output there; where L1 has none, or a SpansPlan's input and store lie too low for the
    // unpackers' descriptors, the plan cannot run.
    std::optional<Tensor> store;
    if (lanes) {
        if (!l1_has_a_free_block_of(plan.lanes_store_tiles() * plan.geo.tile_bytes, device)) {
            no_room = no_free_block_of(plan.lanes_store_tiles() * plan.geo.tile_bytes, device);
            output.deallocate(true);
            return std::nullopt;
        }
        store = ttnn::create_device_tensor(lanes_store_spec(plan, grid, c.input.dtype()), device);
    }
    if (spans) {
        if (!l1_has_a_free_block_of(plan.spans_store_tiles() * plan.geo.tile_bytes, device)) {
            no_room = no_free_block_of(plan.spans_store_tiles() * plan.geo.tile_bytes, device);
            output.deallocate(true);
            return std::nullopt;
        }
        store = ttnn::create_device_tensor(spans_store_spec(plan, grid, c.input.dtype()), device);
        if (!spans_bases_fit(plan, c.input.mesh_buffer().address(), store->mesh_buffer().address())) {
            no_room = fmt::format(
                "its input at {} or its store at {} lies too low in L1 for the unpackers' descriptors",
                c.input.mesh_buffer().address(),
                store->mesh_buffer().address());
            store->deallocate(true);
            output.deallocate(true);
            return std::nullopt;
        }
    }
    if (columns) {
        if (!l1_has_a_free_block_of(plan.columns_store_tiles() * plan.geo.tile_bytes, device)) {
            no_room = no_free_block_of(plan.columns_store_tiles() * plan.geo.tile_bytes, device);
            output.deallocate(true);
            return std::nullopt;
        }
        store = ttnn::create_device_tensor(columns_store_spec(plan, grid, c.input.dtype()), device);
    }
    // The plan's program must end below the lowest tensor in L1 as L1 is at the dispatch: with the output there (and
    // a LanesPlan's, a SpansPlan's or a ColumnsPlan's store), and then with the op's copy of a host input.
    if (!fits_below_l1_tensors(plan, device)) {
        no_room = no_room_below_l1_tensors(plan, device);
        if (store) {
            store->deallocate(true);
        }
        output.deallocate(true);
        return std::nullopt;
    }

    // A host input goes where the plan's host_upload says: height-sharded into the L1 of the plan's own clusters, or
    // interleaved in DRAM; for a PlanesPlan, as the plan's tap planes into its clusters' L1; for a KsplitPlan,
    // block-sharded into its clusters' L1.
    std::optional<Tensor> staged;
    Tensor input = c.input;
    if (host) {
        staged = planes ? planes_upload(c.input, plan, device)
                        : c.input.to_device(
                              device, ksplit ? ksplit_input_memory_config(plan) : host_input_memory_config(plan, grid));
        input = *staged;
        if (plan.geo.host_upload == HostUpload::L1Shards && !plan.geo.tiled) {
            const i64 pitch = static_cast<i64>(staged->mesh_buffer().aligned_page_size());
            TT_FATAL(
                pitch == plan.geo.in_pitch,
                "conv2d: the input's L1 pages are {} B apart, the plan was sized for {} B",
                pitch,
                plan.geo.in_pitch);
        }
        if (!fits_below_l1_tensors(plan, device)) {
            no_room = no_room_below_l1_tensors(plan, device);
            staged->deallocate(true);
            output.deallocate(true);
            return std::nullopt;
        }
    }
    const Tensor weight =
        on_host(c.weight) ? prepare_weight(c, plan.geo.taps_regime, plan.geo.span_tiles() * kTile, device) : c.weight;
    const Tensor bias = on_host(*c.bias) ? prepare_bias(*c.bias, c.out_channels, device) : *c.bias;

    const DeviceComputeKernelConfig config = resolved_compute_config(c);
    const bool relu = c.conv_config && c.conv_config->activation.has_value();
    const ttnn::prim::Conv2dCodegenParams params{
        .plan = plan,
        .activation = relu ? ttnn::prim::Conv2dCodegenActivation::Relu : ttnn::prim::Conv2dCodegenActivation::None,
        .math_fidelity = config.math_fidelity == tt::tt_metal::MathFidelity::Invalid ? tt::tt_metal::MathFidelity::HiFi4
                                                                                     : config.math_fidelity,
        .math_approx_mode = config.math_approx_mode,
        .fp32_dest_acc_en = config.fp32_dest_acc_en,
    };
    output = ttnn::prim::conv2d_codegen(
        params,
        ttnn::prim::Conv2dCodegenInputs{
            .input = input, .weight = weight, .bias = bias, .output = output, .store = store});
    if (store) {
        store->deallocate(true);
    }
    if (staged) {
        staged->deallocate(true);
    }
    // conv_config.deallocate_activation: the caller gave up an input on the device that is not in DRAM.
    if (c.conv_config && c.conv_config->deallocate_activation && !host && !c.input.memory_config().is_dram()) {
        Tensor given = c.input;
        given.deallocate(true);
    }
    return Conv2dCodegenResult{
        output,
        static_cast<std::uint32_t>(h_out),
        static_cast<std::uint32_t>(w_out),
        weight,
        std::optional<Tensor>(bias)};
}

}  // namespace

std::optional<Conv2dCodegenResult> run(const Conv2dCall& c, std::string* no_room) {
    const std::string refusal = scope_refusal(c);
    TT_FATAL(refusal.empty(), "conv2d: the codegen path does not take this call: {}", refusal);
    const PlanChoice choice = plan_of_call(c);
    TT_FATAL(choice.plan.has_value(), "conv2d: the codegen path has no plan for this call: {}", choice.refusal);
    std::string why;
    if (auto result = run_plan(c, *choice.plan, why)) {
        return result;
    }
    // L1 holds tensors that the route's plan would reach, or that leave a LanesPlan's store no room (the route's
    // budget is that of an L1 holding the call's tensors alone): the plan the rule gives for the L1 below them, if it
    // has one.
    const PlanChoice below = plan_below_l1_tensors(c, *choice.plan);
    std::string why_below = "the rule has none";
    if (below.plan.has_value()) {
        if (auto result = run_plan(c, *below.plan, why_below)) {
            log_debug(
                tt::LogOp,
                "conv2d codegen: the route's plan does not run in L1 as it is ({}): the call ran the plan that the "
                "rule gives for the L1 below the tensors",
                why);
            return result;
        }
    }
    // No plan of this path runs in L1 as it is: the call is its caller's again (the op's entry gives it to the native
    // op).
    const std::string text =
        fmt::format("the route's plan: {}; the plan for the L1 below the tensors: {}", why, why_below);
    log_debug(tt::LogOp, "conv2d codegen: no plan runs in L1 as it is ({}): the call leaves the codegen path", text);
    if (no_room != nullptr) {
        *no_room = text;
    }
    return std::nullopt;
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
