// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_device_operation.hpp"

#include <string_view>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

using namespace tt::tt_metal;

namespace {

void refuse_axis(std::string_view axis, std::string_view value, std::string_view allowed) {
    throw UnsupportedAxisValue(fmt::format("matmul_reduce_scatter: {}={} not in SUPPORTED [{}]", axis, value, allowed));
}

BufferType out_buffer_type(const MatmulReduceScatterParams& attrs) { return attrs.output_memory_config.buffer_type(); }

uint32_t group_size(const MatmulReduceScatterParams& attrs, const Tensor& input_tensor) {
    return input_tensor.device()->shape()[attrs.cluster_axis];
}

// Shares memory: same device, same buffer type, overlapping per-bank ranges.
bool shares_memory(const Tensor& a, const Tensor& b) {
    if (a.device() != b.device() || a.buffer()->buffer_type() != b.buffer()->buffer_type()) {
        return false;
    }
    const uint64_t a0 = a.buffer()->address();  // smuggled-rta-ok: compared, not passed
    const uint64_t b0 = b.buffer()->address();  // smuggled-rta-ok: compared, not passed
    return a0 < b0 + b.buffer()->aligned_size_per_bank() && b0 < a0 + a.buffer()->aligned_size_per_bank();
}

}  // namespace

void check_support(const MatmulReduceScatterParams& attrs, const Tensor& input_tensor, const Tensor& weight) {
    const auto& a_shape = input_tensor.logical_shape();
    const auto& w_shape = weight.logical_shape();
    TT_FATAL(a_shape.rank() >= 2, "matmul_reduce_scatter: input_tensor must have rank >= 2, got {}", a_shape);
    // SUPPORTED, in its order. Each operand is checked on its own.
    const DataType a_dtype = input_tensor.dtype();
    if (a_dtype != DataType::BFLOAT16 && a_dtype != DataType::BFLOAT8_B) {
        refuse_axis("dtype", fmt::format("{}", a_dtype), "BFLOAT16, BFLOAT8_B");
    }
    if (weight.dtype() != DataType::BFLOAT8_B) {
        refuse_axis("weight_dtype", fmt::format("{}", weight.dtype()), "BFLOAT8_B");
    }
    if (input_tensor.layout() != Layout::TILE) {
        refuse_axis("layout", fmt::format("{}", input_tensor.layout()), "TILE");
    }
    if (weight.layout() != Layout::TILE) {
        refuse_axis("layout", fmt::format("{}", weight.layout()), "TILE");
    }
    const uint32_t m = a_shape[-2];
    const uint32_t k = a_shape[-1];
    const uint32_t n = w_shape[-1];
    constexpr uint32_t tile = tt::constants::TILE_WIDTH;
    if (m % tile != 0 || k % tile != 0 || n % tile != 0) {
        refuse_axis("alignment", "non_aligned", "tile_aligned");
    }
    if (attrs.cluster_axis != 1) {
        refuse_axis("cluster_axis", std::to_string(attrs.cluster_axis), "1");
    }
    if (attrs.scatter_dim != -1 && attrs.scatter_dim != -2) {
        refuse_axis("scatter_dim", std::to_string(attrs.scatter_dim), "-1, -2");
    }
    if (attrs.topology != tt::tt_fabric::Topology::Linear && attrs.topology != tt::tt_fabric::Topology::Ring) {
        refuse_axis("topology", std::to_string(static_cast<int>(attrs.topology)), "Linear, Ring");
    }
    if (attrs.num_links != 2) {
        refuse_axis("num_links", std::to_string(attrs.num_links), "2");
    }
    const BufferType bt = out_buffer_type(attrs);
    if (bt != BufferType::DRAM && bt != BufferType::L1) {
        refuse_axis("output_buffer_type", fmt::format("{}", bt), "DRAM, L1");
    }
    if (attrs.split_width.has_value()) {
        const BufferType sbt = attrs.split_memory_config.has_value() ? attrs.split_memory_config->buffer_type() : bt;
        if (sbt != BufferType::DRAM && sbt != BufferType::L1) {
            refuse_axis("split_buffer_type", fmt::format("{}", sbt), "DRAM, L1, none");
        }
    }
}

void check_output_tensors(const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t) {
    if (t.output_tensors.empty()) {
        return;
    }
    const auto specs = MatmulReduceScatterDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        t.output_tensors.size() == specs.size(),
        "matmul_reduce_scatter: output_tensor: {} given, the call returns {}",
        t.output_tensors.size(),
        specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        if (!t.output_tensors[i].has_value()) {
            continue;
        }
        const Tensor& out = *t.output_tensors[i];
        const TensorSpec& spec = specs[i];
        TT_FATAL(out.device() == t.input_tensor.device(), "matmul_reduce_scatter: output_tensor {} device differs", i);
        TT_FATAL(
            out.logical_shape() == spec.logical_shape(),
            "matmul_reduce_scatter: output_tensor {} shape {} != {}",
            i,
            out.logical_shape(),
            spec.logical_shape());
        TT_FATAL(
            out.dtype() == spec.data_type(),
            "matmul_reduce_scatter: output_tensor {} dtype {} != {}",
            i,
            out.dtype(),
            spec.data_type());
        TT_FATAL(
            out.layout() == spec.layout(),
            "matmul_reduce_scatter: output_tensor {} layout {} != {}",
            i,
            out.layout(),
            spec.layout());
        TT_FATAL(
            out.memory_config() == spec.memory_config(),
            "matmul_reduce_scatter: output_tensor {} memory_config {} != {}",
            i,
            out.memory_config(),
            spec.memory_config());
        TT_FATAL(out.tensor_spec() == spec, "matmul_reduce_scatter: output_tensor {} spec (tile) differs", i);
        // In place is refused: every core reads A / W windows many times (multicast, re-reads per piece) while other
        // cores store finished output tiles, so an output sharing an input's memory would be read after written.
        TT_FATAL(
            !shares_memory(out, t.input_tensor) && !shares_memory(out, t.weight),
            "matmul_reduce_scatter: output_tensor {} shares memory with an input (in place is not supported)",
            i);
    }
}

std::shared_ptr<const planner::StripPlan> strip_path_plan(
    const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t) {
    return planner::strip_eligible(attrs, t.input_tensor, t.weight) ? strip_plan_of(attrs, t) : nullptr;
}

bool uses_strip_path(const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t) {
    return strip_path_plan(attrs, t) != nullptr;
}

MatmulReduceScatterDeviceOperation::program_factory_t MatmulReduceScatterDeviceOperation::select_program_factory(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (uses_strip_path(attrs, t)) {
        return StripMeshWorkloadFactory{};
    }
    return PieceMeshWorkloadFactory{};
}

void MatmulReduceScatterDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_support(attrs, t.input_tensor, t.weight);
    const auto& a_shape = t.input_tensor.logical_shape();
    const auto& w_shape = t.weight.logical_shape();
    TT_FATAL(t.weight.device() == t.input_tensor.device(), "matmul_reduce_scatter: weight must be on A's mesh");
    const uint32_t G = group_size(attrs, t.input_tensor);
    TT_FATAL(G >= 2, "matmul_reduce_scatter: cluster_axis={} has size {}; nothing to reduce", attrs.cluster_axis, G);
    bool leading_ones = true;
    for (int32_t i = 0; i + 2 < static_cast<int32_t>(a_shape.rank()); ++i) {
        leading_ones = leading_ones && a_shape[i] == 1;
    }
    TT_FATAL(
        a_shape.rank() >= 2 && a_shape.rank() <= 4 && leading_ones,
        "matmul_reduce_scatter: A must be rank 2-4 with every leading dim 1, got {}",
        a_shape);
    TT_FATAL(
        w_shape.rank() == 2 && w_shape[0] == a_shape[-1],
        "matmul_reduce_scatter: W must be (K, N) with K = A's K, got A {}, W {}",
        a_shape,
        w_shape);
    for (const Tensor* tensor : {&t.input_tensor, &t.weight}) {
        const auto& mc = tensor->memory_config();
        TT_FATAL(
            mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "matmul_reduce_scatter: input_tensor and weight must be DRAM interleaved");
    }
    TT_FATAL(
        attrs.output_memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "matmul_reduce_scatter: the output must be DRAM or L1 interleaved (sharded placement)");
    TT_FATAL(
        !attrs.split_memory_config.has_value() ||
            attrs.split_memory_config->memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "matmul_reduce_scatter: the second output must be DRAM or L1 interleaved (sharded placement)");
    const uint32_t extent = attrs.scatter_dim == -2 ? a_shape[-2] : w_shape[-1];
    TT_FATAL(
        extent % (tt::constants::TILE_HEIGHT * G) == 0,
        "matmul_reduce_scatter: the scattered dim ({}) does not split into {} tile-aligned blocks",
        extent,
        G);
    if (attrs.split_width.has_value()) {
        const uint32_t width = attrs.scatter_dim == -2 ? w_shape[-1] : w_shape[-1] / G;
        const uint32_t sw = *attrs.split_width;
        TT_FATAL(
            sw > 0 && sw % tt::constants::TILE_WIDTH == 0 && sw < width,
            "matmul_reduce_scatter: split_width={} must be a positive multiple of 32 strictly inside {}",
            sw,
            width);
    }
    TT_FATAL(attrs.num_links > 0, "matmul_reduce_scatter: num_links must be positive");
    check_output_tensors(attrs, t);
}

void MatmulReduceScatterDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(t.weight.device() == t.input_tensor.device(), "matmul_reduce_scatter: weight must be on A's mesh");
    check_output_tensors(attrs, t);
}

ttsl::hash::hash_t MatmulReduceScatterDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // Every attribute is structural and is hashed whole, with the input specs. Left out: the preallocated outputs,
    // whose specs must equal the computed ones (check_output_tensors), so only their addresses vary, and the factories'
    // override_runtime_arguments re-applies those. The plan follows from these values and from the mesh, which a
    // program cache never changes (same-shape reshape with another device placement is assumed not to happen
    // without clearing the program cache).
    return tt::tt_metal::operation::hash_operation<MatmulReduceScatterDeviceOperation>(
        attrs, t.input_tensor.tensor_spec(), t.weight.tensor_spec());
}

MatmulReduceScatterDeviceOperation::spec_return_value_t MatmulReduceScatterDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& a_shape = t.input_tensor.logical_shape();
    const uint32_t G = group_size(attrs, t.input_tensor);
    ttsl::SmallVector<uint32_t> dims(a_shape.cbegin(), a_shape.cend());
    dims.back() = t.weight.logical_shape()[-1];
    const size_t sd = dims.size() - static_cast<size_t>(-attrs.scatter_dim);
    dims[sd] /= G;
    auto spec = [](ttsl::SmallVector<uint32_t> shape, const MemoryConfig& mc) {
        return TensorSpec(
            ttnn::Shape(std::move(shape)), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc));
    };
    if (!attrs.split_width.has_value()) {
        return {spec(dims, attrs.output_memory_config)};
    }
    auto lo = dims;
    auto hi = dims;
    lo.back() = *attrs.split_width;
    hi.back() = dims.back() - *attrs.split_width;
    return {
        spec(lo, attrs.output_memory_config), spec(hi, attrs.split_memory_config.value_or(attrs.output_memory_config))};
}

MatmulReduceScatterDeviceOperation::tensor_return_value_t MatmulReduceScatterDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto specs = compute_output_specs(attrs, t);
    tensor_return_value_t outputs;
    outputs.reserve(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        if (i < t.output_tensors.size() && t.output_tensors[i].has_value()) {
            outputs.push_back(*t.output_tensors[i]);
        } else {
            outputs.push_back(create_device_tensor(specs[i], t.input_tensor.device()));
        }
    }
    return outputs;
}

}  // namespace ttnn::operations::matmul_reduce_scatter

namespace ttnn::prim {

std::vector<Tensor> matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    const std::vector<std::optional<Tensor>>& output_tensors,
    const std::optional<Tensor>& landing,
    const ttnn::operations::matmul_reduce_scatter::MatmulReduceScatterParams& params) {
    using OperationType = ttnn::operations::matmul_reduce_scatter::MatmulReduceScatterDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{
            .input_tensor = input_tensor, .weight = weight, .output_tensors = output_tensors, .landing = landing});
}

}  // namespace ttnn::prim
