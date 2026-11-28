// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "a2a_wkv_b2.hpp"

#include "device/a2a_wkv_b2_device_operation.hpp"
#include "device/a2a_wkv_b2_planner.hpp"
#include "device/a2a_wkv_b2_program_factory.hpp"

namespace ttnn {

Tensor a2a_wkv_b2(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config) {
    namespace op = operations::a2a_wkv_b2;
    const op::A2aWkvB2Params params{
        .cluster_axis = cluster_axis,
        .num_links = num_links,
        .compute_config =
            compute_kernel_config.has_value() ? *compute_kernel_config : op::default_compute_kernel_config(),
    };
    // Refused before anything is allocated (the framework allocates the output before it validates).
    op::check_support(params, {.input_tensor = input_tensor, .weight = weight});

    // Per-mesh semaphores are created on the mesh's first call, before the output takes L1; later calls
    // neither size nor look them up beyond the presence check.
    auto* mesh_device = input_tensor.device();
    if (!op::has_mesh_semaphores(mesh_device)) {
        op::get_mesh_semaphores(
            mesh_device,
            op::detail::heads_per_core_upper_bound(
                mesh_device->compute_with_storage_grid_size(),
                input_tensor.logical_shape()[1],
                mesh_device->shape()[cluster_axis]));
    }
    return ttnn::prim::a2a_wkv_b2(input_tensor, weight, params);
}

}  // namespace ttnn
