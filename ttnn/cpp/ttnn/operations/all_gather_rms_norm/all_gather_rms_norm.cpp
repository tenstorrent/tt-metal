// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_rms_norm.hpp"

#include <algorithm>
#include <stdexcept>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "device/all_gather_rms_norm_device_operation.hpp"
#include "device/all_gather_rms_norm_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn {

namespace agrn = operations::all_gather_rms_norm;

Tensor all_gather_rms_norm(
    const Tensor& input_tensor,
    uint32_t cluster_axis,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    const std::string& norm_type,
    std::optional<double> epsilon,
    tt::tt_fabric::Topology topology,
    std::optional<uint32_t> num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& scratch_tensor) {
    if (input_tensor.logical_shape().rank() < 2) {
        throw std::invalid_argument(
            fmt::format("all_gather_rms_norm: input rank must be >= 2, got {}", input_tensor.logical_shape().rank()));
    }
    agrn::NormType norm{};
    if (norm_type == "rms_norm") {
        norm = agrn::NormType::RmsNorm;
    } else if (norm_type == "layer_norm") {
        norm = agrn::NormType::LayerNorm;
    } else {
        throw std::invalid_argument(fmt::format("all_gather_rms_norm: unknown norm_type '{}'", norm_type));
    }
    auto* mesh = input_tensor.device();
    // The Python op took a ComputeConfigDescriptor and read only its math_fidelity, fp32_dest_acc_en and
    // math_approx_mode; absent, its default was HiFi4, fp32 DEST accumulation, exact math.
    const DeviceComputeKernelConfig config =
        compute_kernel_config.has_value()
            ? DeviceComputeKernelConfig{
                  .math_fidelity = compute_kernel_config->math_fidelity,
                  .math_approx_mode = compute_kernel_config->math_approx_mode,
                  .fp32_dest_acc_en = compute_kernel_config->fp32_dest_acc_en,
              }
            : DeviceComputeKernelConfig{
                  .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                  .math_approx_mode = false,
                  .fp32_dest_acc_en = true,
              };
    const bool fp32_dest_acc_en = config.fp32_dest_acc_en;

    const uint32_t links = agrn::check_support(
        input_tensor,
        cluster_axis,
        gamma,
        beta,
        norm,
        epsilon,
        topology,
        num_links,
        fp32_dest_acc_en,
        memory_config,
        output_tensor);

    agrn::AllGatherRmsNormParams params{
        .cluster_axis = cluster_axis,
        .norm_type = norm,
        .epsilon = epsilon.value(),  // check_support refused None (the Python's ValueError)
        .topology = topology,
        .num_links = num_links.has_value() ? *num_links : std::min(links, 2u),
        .output_memory_config = output_tensor.has_value() ? output_tensor->memory_config()
                                                          : memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG),
        .compute_kernel_config = config,
    };

    // Per-mesh state first (plan, persistent global semaphores), before this call allocates any L1 tensor.
    const auto& plan = agrn::planner::mesh_plan(
        *mesh, params.cluster_axis, params.topology, params.num_links, agrn::excluded_port_cores(input_tensor));
    const bool created_resources = !agrn::planner::has_mesh_resources(*mesh, plan);
    agrn::planner::mesh_resources(*mesh, plan);

    std::optional<Tensor> output = output_tensor;
    if (!output.has_value()) {
        const std::optional<Tensor> none;
        const agrn::AllGatherRmsNormInputs spec_args{
            .input = input_tensor, .gamma = gamma, .beta = beta, .output = none, .scratch_tensor = none};
        output = create_device_tensor(
            agrn::AllGatherRmsNormDeviceOperation::compute_output_specs(params, spec_args), mesh);
        // The allocated tensor's memory config is the canonical form of the requested one (a sharded config gains
        // its ND shard spec); key on it, so an allocated and a preallocated output of one spec share the program.
        params.output_memory_config = output->memory_config();
    }
    std::optional<Tensor> scratch = scratch_tensor;
    const bool aligned = input_tensor.logical_shape()[-1] % tt::constants::TILE_WIDTH == 0;
    if (!scratch.has_value() && !aligned) {
        scratch = create_device_tensor(agrn::scratch_tensor_spec(input_tensor, cluster_axis), mesh);
    }
    try {
        return ttnn::prim::all_gather_rms_norm(input_tensor, gamma, beta, output, scratch, params);
    } catch (const agrn::SupportRefusal&) {
        // A refused call dispatched nothing; drop the resources it created so it leaves no L1 buffer behind.
        if (created_resources) {
            agrn::planner::release_mesh_resources(*mesh, plan);
        }
        throw;
    }
}

Tensor all_gather_rms_norm_scratch_tensor(
    const Tensor& input_tensor,
    uint32_t cluster_axis,
    const std::optional<Tensor>& /*gamma*/,
    const std::optional<Tensor>& /*beta*/,
    const std::string& /*norm_type*/,
    std::optional<double> /*epsilon*/,
    tt::tt_fabric::Topology /*topology*/,
    std::optional<uint32_t> /*num_links*/,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& /*compute_kernel_config*/,
    const std::optional<MemoryConfig>& /*memory_config*/,
    const std::optional<Tensor>& /*output_tensor*/) {
    return create_device_tensor(agrn::scratch_tensor_spec(input_tensor, cluster_axis), input_tensor.device());
}

}  // namespace ttnn
