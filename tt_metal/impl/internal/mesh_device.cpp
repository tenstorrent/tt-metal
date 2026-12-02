// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/mesh_device.hpp>

#include <utility>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/distributed/mesh_workload_impl.hpp"

namespace tt::tt_metal::internal {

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
    // Read before `owner`, which owns `workload`, is moved. A remote-only mesh has no sub-device manager.
    const SubDeviceId sub_device_id = mesh_device.impl().is_remote_only()
                                          ? SubDeviceId{0}
                                          : *workload.impl().determine_sub_device_ids(&mesh_device).begin();
    mesh_device.impl().hold_until_complete(mesh_cq, sub_device_id, std::move(owner));
}

void release_completed_workloads(distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq) {
    mesh_device.impl().release_completed_workloads(mesh_cq);
}

std::size_t num_held_workloads(distributed::MeshDevice& mesh_device, const distributed::MeshCommandQueue& mesh_cq) {
    return mesh_device.impl().num_held_workloads(mesh_cq);
}

}  // namespace tt::tt_metal::internal
