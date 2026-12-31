// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/mesh_device.hpp>

#include <string>
#include <utility>

#include <tt_stl/assert.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <llrt/tt_cluster.hpp>
#include "tt_metal/distributed/mesh_command_queue_base.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/distributed/mesh_workload_impl.hpp"
#include "tt_metal/impl/context/metal_env_accessor.hpp"
#include "tt_metal/impl/context/metal_env_impl.hpp"
#include "tt_metal/impl/dispatch/dispatch_core_common.hpp"

namespace tt::tt_metal::internal {

namespace {

distributed::MeshCommandQueueBase& queue_base(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq) {
    const auto* cq_device = mesh_cq.device();
    TT_FATAL(
        cq_device == &mesh_device,
        "MeshCommandQueue {} belongs to MeshDevice {}, expected MeshDevice {}.",
        mesh_cq.id(),
        cq_device != nullptr ? std::to_string(cq_device->id()) : "null",
        mesh_device.id());
    return mesh_device.impl().mesh_command_queue_base(static_cast<uint8_t>(mesh_cq.id()));
}

}  // namespace

IDevice* get_device(const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& coord) {
    return mesh_device.impl().get_device(coord);
}

IDevice* get_device(const distributed::MeshDevice& mesh_device, ChipId physical_device_id) {
    return mesh_device.impl().get_device(physical_device_id);
}

void hold_until_complete(
    distributed::MeshDevice& mesh_device,
    distributed::MeshCommandQueue& mesh_cq,
    distributed::MeshWorkload& workload,
    program_cache::detail::CachedProgramFactory&& owner) {
    // Read before `owner`, which owns `workload`, is moved. A remote-only mesh has no sub-device manager, and a
    // workload with no programs runs on no sub-device.
    SubDeviceId sub_device_id{0};
    if (!mesh_device.impl().is_remote_only()) {
        const auto& sub_device_ids = workload.impl().determine_sub_device_ids(&mesh_device);
        if (!sub_device_ids.empty()) {
            sub_device_id = *sub_device_ids.begin();
        }
    }
    queue_base(mesh_device, mesh_cq).hold_until_complete(sub_device_id, std::move(owner));
}

void release_completed_workloads(distributed::MeshDevice& mesh_device, distributed::MeshCommandQueue& mesh_cq) {
    queue_base(mesh_device, mesh_cq).release_completed_workloads();
}

std::size_t num_held_workloads(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq) {
    return queue_base(mesh_device, mesh_cq).num_held_workloads();
}

// TEMPORARY (PR #69935, tt-metal#63377; tracked in .github/deprecations.json as
// open-mesh-device-options-dispatch-core-config).
DispatchCoreConfig resolve_board_dispatch_core_config(
    MetalEnv& env, std::optional<DispatchCoreType> requested_type, std::optional<DispatchCoreAxis> requested_axis) {
    auto& env_impl = MetalEnvAccessor(env).impl();
    const auto& cluster = env_impl.get_cluster();
    return tt::tt_metal::resolve_board_dispatch_core_config(
        cluster.arch(),
        cluster.get_cluster_type(),
        env_impl.get_fabric_settings().fabric_tensix_config,
        requested_type,
        requested_axis);
}

}  // namespace tt::tt_metal::internal
