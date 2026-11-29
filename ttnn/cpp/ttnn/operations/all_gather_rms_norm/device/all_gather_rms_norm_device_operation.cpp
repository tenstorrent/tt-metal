// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_rms_norm_device_operation.hpp"

#include <tt-metalium/utils/math.hpp>
#include <cmath>
#include <stdexcept>
#include <string>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "all_gather_rms_norm_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::all_gather_rms_norm {

using namespace tt::tt_metal;

namespace {

bool is_sharded_layout(TensorMemoryLayout layout) {
    return layout == TensorMemoryLayout::HEIGHT_SHARDED || layout == TensorMemoryLayout::WIDTH_SHARDED;
}

std::vector<uint32_t> shape_vector(const ttnn::Shape& shape) {
    std::vector<uint32_t> v;
    v.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        v.push_back(shape[static_cast<int32_t>(i)]);
    }
    return v;
}

void check_weight(const char* name, const Tensor& w, uint32_t W) {
    std::vector<uint32_t> want;
    if (w.layout() == Layout::TILE) {
        want = {1, 1, 1, W};
    } else if (w.layout() == Layout::ROW_MAJOR) {
        want = {1, 1, tt::div_up(W, tt::constants::TILE_WIDTH), tt::constants::TILE_WIDTH};
    } else {
        throw std::invalid_argument(
            fmt::format("all_gather_rms_norm: {} layout {} is neither TILE nor ROW_MAJOR", name, w.layout()));
    }
    const auto got = shape_vector(w.logical_shape());
    if (got != want) {
        throw std::invalid_argument(
            fmt::format("all_gather_rms_norm: {} shape {} != {} for W={} ({})", name, got, want, W, w.layout()));
    }
}

void refuse(const std::string& message) { throw UnsupportedAxisValue(message); }

uint32_t group_size(const Tensor& input, uint32_t cluster_axis) {
    const auto& shape = input.device()->shape();
    TT_FATAL(cluster_axis < shape.dims(), "all_gather_rms_norm: cluster_axis {} past the mesh rank", cluster_axis);
    return shape[static_cast<int32_t>(cluster_axis)];
}

void check_scratch_placement(const AllGatherRmsNormInputs& t) {
    if (!t.scratch_tensor.has_value()) {
        return;
    }
    const Tensor& s = *t.scratch_tensor;
    TT_FATAL(s.device() == t.input.device(), "all_gather_rms_norm: scratch_tensor must be on the input's mesh");
    const Buffer* sb = s.buffer();
    const uint64_t s0 = sb->address();  // smuggled-rta-ok: scratch aliasing check, not a runtime arg
    const uint64_t s1 = s0 + sb->aligned_size_per_bank();
    auto overlaps = [&](const Tensor& other) {
        const Buffer* ob = other.buffer();
        if (ob->buffer_type() != sb->buffer_type()) {
            return false;
        }
        const uint64_t o0 = ob->address();  // smuggled-rta-ok: scratch aliasing check, not a runtime arg
        const uint64_t o1 = o0 + ob->aligned_size_per_bank();
        return s0 < o1 && o0 < s1;
    };
    TT_FATAL(!overlaps(t.input), "all_gather_rms_norm: scratch_tensor shares memory with the input");
    TT_FATAL(
        !t.output.has_value() || !overlaps(*t.output),
        "all_gather_rms_norm: scratch_tensor shares memory with the output");
    TT_FATAL(
        !t.gamma.has_value() || !overlaps(*t.gamma), "all_gather_rms_norm: scratch_tensor shares memory with gamma");
    TT_FATAL(!t.beta.has_value() || !overlaps(*t.beta), "all_gather_rms_norm: scratch_tensor shares memory with beta");
}

}  // namespace

std::vector<CoreCoord> excluded_port_cores(const Tensor& input) {
    const MemoryConfig& mc = input.memory_config();
    if (!mc.is_sharded() || !mc.shard_spec().has_value()) {
        return {};
    }
    return planner::ordered_shard_cores(mc.shard_spec()->grid, true);
}

uint32_t check_support(
    const Tensor& input,
    uint32_t cluster_axis,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    NormType norm_type,
    std::optional<double> epsilon,
    tt::tt_fabric::Topology topology,
    std::optional<uint32_t> num_links,
    bool fp32_dest_acc_en,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    const auto shape = shape_vector(input.logical_shape());
    const size_t rank = shape.size();
    if (rank < 2) {
        throw std::invalid_argument(fmt::format("all_gather_rms_norm: input rank must be >= 2, got {}", rank));
    }
    if (beta.has_value() && !gamma.has_value()) {
        throw std::invalid_argument("all_gather_rms_norm: beta requires gamma");
    }
    if (beta.has_value() && norm_type == NormType::RmsNorm) {
        throw std::invalid_argument("all_gather_rms_norm: beta is only valid with norm_type='layer_norm'");
    }
    if (cluster_axis != 0 && cluster_axis != 1) {
        throw std::invalid_argument(
            fmt::format("all_gather_rms_norm: cluster_axis must be 0 or 1, got {}", cluster_axis));
    }
    if (!epsilon.has_value()) {
        throw std::invalid_argument("all_gather_rms_norm: epsilon must be finite and >= 0, got None");
    }
    if (!(*epsilon >= 0.0) || std::isinf(*epsilon)) {
        throw std::invalid_argument(
            fmt::format("all_gather_rms_norm: epsilon must be finite and >= 0, got {}", *epsilon));
    }
    const uint32_t G = group_size(input, cluster_axis);
    if (G < 2) {
        throw std::invalid_argument(fmt::format("all_gather_rms_norm: cluster_axis {} has size {}", cluster_axis, G));
    }
    const uint32_t W_local = shape.back();
    const uint32_t W = G * W_local;
    if (gamma.has_value()) {
        check_weight("gamma", *gamma, W);
    }
    if (beta.has_value()) {
        check_weight("beta", *beta, W);
        if (beta->dtype() != gamma->dtype() || beta->layout() != gamma->layout()) {
            throw std::invalid_argument("all_gather_rms_norm: beta must have gamma's dtype and layout");
        }
    }

    // SUPPORTED, in the Python dict's order (axes always admitted are skipped)
    const DataType dtype = input.dtype();
    if (dtype != DataType::FLOAT32 && dtype != DataType::BFLOAT16 && dtype != DataType::BFLOAT8_B) {
        refuse(fmt::format("all_gather_rms_norm: dtype={} not in SUPPORTED [float32, bfloat16, bfloat8_b]", dtype));
    }
    if (input.layout() != Layout::TILE) {
        refuse(fmt::format("all_gather_rms_norm: layout={} not in SUPPORTED [TILE]", input.layout()));
    }
    if (rank > 4) {
        refuse(fmt::format("all_gather_rms_norm: rank={} not in SUPPORTED [2, 3, 4]", rank));
    }
    if (gamma.has_value() && gamma->dtype() != DataType::FLOAT32 && gamma->dtype() != DataType::BFLOAT16) {
        refuse(fmt::format(
            "all_gather_rms_norm: gamma_dtype={} not in SUPPORTED [float32, bfloat16, none]", gamma->dtype()));
    }
    const TensorMemoryLayout in_layout = input.memory_config().memory_layout();
    if (in_layout != TensorMemoryLayout::INTERLEAVED && !is_sharded_layout(in_layout)) {
        refuse(fmt::format(
            "all_gather_rms_norm: memory_layout={} not in SUPPORTED [INTERLEAVED, HEIGHT_SHARDED, WIDTH_SHARDED]",
            in_layout));
    }
    if (topology != tt::tt_fabric::Topology::Linear && topology != tt::tt_fabric::Topology::Ring) {
        refuse(fmt::format("all_gather_rms_norm: topology={} not in SUPPORTED [Linear, Ring]", topology));
    }
    if (num_links.has_value() && *num_links != 1 && *num_links != 2) {
        refuse(fmt::format("all_gather_rms_norm: num_links={} not in SUPPORTED [1, 2]", *num_links));
    }

    // EXCLUSIONS
    if (dtype == DataType::FLOAT32 && !fp32_dest_acc_en) {
        throw ExcludedCell(
            "all_gather_rms_norm: unsupported combination (refinement candidate): {'dtype': float32, "
            "'fp32_dest_acc_en': False}");
    }
    if (dtype == DataType::BFLOAT8_B && W_local % tt::constants::TILE_WIDTH != 0) {
        throw ExcludedCell(
            "all_gather_rms_norm: unsupported combination (refinement candidate): {'dtype': bfloat8_b, "
            "'alignment': 'w_non_aligned'}");
    }

    // placement
    const MemoryConfig& in_mc = input.memory_config();
    if (in_mc.memory_layout() == TensorMemoryLayout::INTERLEAVED) {
        if (in_mc.buffer_type() != BufferType::DRAM) {
            refuse("all_gather_rms_norm: an interleaved input must be in DRAM");
        }
    } else if (in_mc.buffer_type() != BufferType::L1) {
        refuse(fmt::format("all_gather_rms_norm: a sharded input must be L1-resident, got {}", in_mc.buffer_type()));
    }
    const std::optional<MemoryConfig> out_mc =
        output_tensor.has_value() ? std::optional<MemoryConfig>(output_tensor->memory_config()) : memory_config;
    if (out_mc.has_value()) {
        if (out_mc->memory_layout() == TensorMemoryLayout::INTERLEAVED) {
            if (out_mc->buffer_type() != BufferType::DRAM && out_mc->buffer_type() != BufferType::L1) {
                refuse(fmt::format("all_gather_rms_norm: interleaved output must be in DRAM or L1, got {}", *out_mc));
            }
        } else if (!is_sharded_layout(out_mc->memory_layout()) || out_mc->buffer_type() != BufferType::L1) {
            refuse(fmt::format("all_gather_rms_norm: output memory config {} is not supported", *out_mc));
        } else if (!out_mc->shard_spec().has_value()) {
            refuse("all_gather_rms_norm: a sharded output memory config needs a shard spec");
        }
    }
    if (gamma.has_value() && gamma->memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        refuse("all_gather_rms_norm: gamma must be interleaved");
    }
    if (beta.has_value() && beta->memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        refuse("all_gather_rms_norm: beta must be interleaved");
    }
    if (output_tensor.has_value()) {
        std::vector<uint32_t> want = shape;
        want.back() = W;
        const auto got = shape_vector(output_tensor->logical_shape());
        if (got != want || output_tensor->dtype() != dtype || output_tensor->layout() != input.layout()) {
            throw std::invalid_argument(fmt::format(
                "all_gather_rms_norm: output_tensor must be {} {} {}, got {} {} {}",
                want,
                dtype,
                input.layout(),
                got,
                output_tensor->dtype(),
                output_tensor->layout()));
        }
    }

    // live-fabric requests
    const bool ring = topology == tt::tt_fabric::Topology::Ring && G > 2;
    const std::optional<uint32_t> links = planner::usable_links(*input.device(), cluster_axis, ring);
    if (!links.has_value() || *links == 0) {
        throw std::invalid_argument(fmt::format(
            "all_gather_rms_norm: {} along cluster_axis {} needs a link on every hop", topology, cluster_axis));
    }
    if (num_links.has_value() && (*num_links < 1 || *num_links > *links)) {
        throw std::invalid_argument(
            fmt::format("all_gather_rms_norm: num_links={}, usable links per hop: {}", *num_links, *links));
    }
    return *links;
}

TensorSpec scratch_tensor_spec(const Tensor& input, uint32_t cluster_axis) {
    const uint32_t G = group_size(input, cluster_axis);
    const planner::Geometry geo = planner::derive_geometry(input.logical_shape(), G);
    return TensorSpec(
        ttnn::Shape({1, 1, G * geo.R * tt::constants::TILE_HEIGHT, geo.Wlt * tt::constants::TILE_WIDTH}),
        TensorLayout(input.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

AllGatherRmsNormDeviceOperation::program_factory_t AllGatherRmsNormDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AllGatherRmsNormMeshWorkloadFactory{};
}

void AllGatherRmsNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(t.output.has_value(), "all_gather_rms_norm: the entry passes the output tensor");
    TT_FATAL(
        t.output->tensor_spec() == compute_output_specs(attrs, t),
        "all_gather_rms_norm: output_tensor spec {} does not match {}",
        t.output->tensor_spec(),
        compute_output_specs(attrs, t));
    const bool aligned = t.input.logical_shape()[-1] % tt::constants::TILE_WIDTH == 0;
    TT_FATAL(
        aligned || t.scratch_tensor.has_value(), "all_gather_rms_norm: W_local % 32 != 0 needs a scratch_tensor");
    if (t.scratch_tensor.has_value()) {
        const TensorSpec want = scratch_tensor_spec(t.input, attrs.cluster_axis);
        TT_FATAL(
            t.scratch_tensor->tensor_spec() == want,
            "all_gather_rms_norm: scratch_tensor spec {} is not the {} all_gather_rms_norm_scratch_tensor returns",
            t.scratch_tensor->tensor_spec(),
            want);
    }
    check_scratch_placement(t);
}

void AllGatherRmsNormDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    check_scratch_placement(t);
}

ttsl::hash::hash_t AllGatherRmsNormDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    auto& mesh = *t.input.device();
    const planner::MeshPlan& mesh_plan =
        planner::mesh_plan(mesh, attrs.cluster_axis, attrs.topology, attrs.num_links, excluded_port_cores(t.input));
    TT_FATAL(t.output.has_value(), "all_gather_rms_norm: the entry passes the output tensor");
    // The static plan (split, walks, far route) is memoized by specs and attributes and built on the key's first
    // call; only the free-L1 fit is solved per call, in integers.
    const planner::StaticPlan& static_plan = planner::static_plan(attrs, t, *t.output, mesh_plan);
    const planner::PlanKey key =
        planner::plan_key(planner::solve_fit(static_plan, planner::read_plan_inputs(mesh), *t.output));
    auto spec_of = [](const std::optional<Tensor>& x) {
        return x.has_value() ? std::optional<TensorSpec>(x->tensor_spec()) : std::nullopt;
    };
    // Every attribute (epsilon included: the generic op keyed on its bits) and every tensor spec; the solved plan
    // stands in for the free-L1 state. Nothing is left out, so override_runtime_arguments re-applies only addresses.
    return tt::tt_metal::operation::hash_operation<AllGatherRmsNormDeviceOperation>(
        attrs.cluster_axis,
        attrs.norm_type,
        attrs.epsilon,
        attrs.topology,
        attrs.num_links,
        attrs.output_memory_config,
        attrs.compute_kernel_config,
        t.input.tensor_spec(),
        spec_of(t.gamma),
        spec_of(t.beta),
        spec_of(t.output),
        spec_of(t.scratch_tensor),
        key.stage_max_pages,
        key.st_direct,
        key.st_all_direct,
        key.lane_block,
        key.stage_signature);
}

AllGatherRmsNormDeviceOperation::spec_return_value_t AllGatherRmsNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const uint32_t G = group_size(t.input, attrs.cluster_axis);
    ttnn::Shape shape = t.input.logical_shape();
    shape[-1] = shape[-1] * G;
    return TensorSpec(shape, TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AllGatherRmsNormDeviceOperation::tensor_return_value_t AllGatherRmsNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.input.device());
}

}  // namespace ttnn::operations::all_gather_rms_norm

namespace ttnn::prim {

Tensor all_gather_rms_norm(
    const Tensor& input,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& scratch_tensor,
    const ttnn::operations::all_gather_rms_norm::AllGatherRmsNormParams& params) {
    using OperationType = ttnn::operations::all_gather_rms_norm::AllGatherRmsNormDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{
            .input = input, .gamma = gamma, .beta = beta, .output = output, .scratch_tensor = scratch_tensor});
}

}  // namespace ttnn::prim
