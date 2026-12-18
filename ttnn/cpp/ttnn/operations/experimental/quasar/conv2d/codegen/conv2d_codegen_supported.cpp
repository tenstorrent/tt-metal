// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_supported.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/observability/memory_reporter.hpp>
#include <tt_stl/assert.hpp>
#include <fmt/format.h>

#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/operations/core/to_dtype/to_dtype_op.hpp"
#include "ttnn/operations/sliding_window/sliding_window.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_device_operation.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_ksplit.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_padgrid.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_planes.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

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

// The L1 budget of the op, and of a plan that puts the op's copy of a host input in L1.
std::pair<i64, i64> l1_budgets(tt::tt_metal::distributed::MeshDevice* device) {
    const auto properties = tt::tt_metal::experimental::get_device_properties(*device);
    const i64 budget = static_cast<i64>(properties.max_worker_node_local_mem_unreserved_size()) - kL1ReserveBytes;
    const i64 bank = static_cast<i64>(tt::tt_metal::detail::GetMemoryView(device, BufferType::L1).total_bytes_per_bank);
    return {budget, std::min(budget, bank - kL1ReserveBytes)};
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

PlanChoice plan_of_call(const Conv2dCall& c) {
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
    return plan_of(inputs);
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

Conv2dCodegenResult run(const Conv2dCall& c) {
    const std::string refusal = scope_refusal(c);
    TT_FATAL(refusal.empty(), "conv2d: the codegen path does not take this call: {}", refusal);
    const PlanChoice choice = plan_of_call(c);
    TT_FATAL(choice.plan.has_value(), "conv2d: the codegen path has no plan for this call: {}", choice.refusal);
    const Plan& plan = *choice.plan;
    const bool padgrid = plan.kind == PlanKind::Pad;  // split PADGRID: an input on the device
    // regime PLANES: a host input uploaded as tap planes
    const bool planes = plan.kind == PlanKind::Planes;
    // regime KSPLIT: a host input and the output block-sharded over the plan's g_m x g_k clusters
    const bool ksplit = plan.kind == PlanKind::Ksplit;

    auto* device = call_device(c);
    const auto grid = device->compute_with_storage_grid_size();
    const bool host = on_host(c.input);
    const auto [h_out, w_out] = output_hw(c);
    // The output before the op's own copy of a host input: it lies in L1 where it would without that copy, which is
    // freed after the dispatch and leaves no hole under it.
    const tt::tt_metal::TensorSpec out_spec(
        ttnn::Shape(
            {1,
             1,
             static_cast<std::uint32_t>(static_cast<i64>(c.batch_size) * h_out * w_out),
             static_cast<std::uint32_t>(c.out_channels)}),
        tt::tt_metal::TensorLayout(
            c.input.dtype(),
            tt::tt_metal::PageConfig(Layout::TILE),
            padgrid  ? padgrid_output_memory_config(plan, grid)
            : ksplit ? ksplit_output_memory_config(plan)
                     : output_memory_config(plan, grid)));
    Tensor output = ttnn::create_device_tensor(out_spec, device);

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
        params, ttnn::prim::Conv2dCodegenInputs{.input = input, .weight = weight, .bias = bias, .output = output});
    if (staged) {
        staged->deallocate(true);
    }
    // conv_config.deallocate_activation: the caller gave up an input on the device that is not in DRAM.
    if (c.conv_config && c.conv_config->deallocate_activation && !host && !c.input.memory_config().is_dram()) {
        Tensor given = c.input;
        given.deallocate(true);
    }
    return {
        output,
        static_cast<std::uint32_t>(h_out),
        static_cast<std::uint32_t>(w_out),
        weight,
        std::optional<Tensor>(bias)};
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
