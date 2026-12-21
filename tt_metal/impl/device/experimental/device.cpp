// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include "tt_metal/impl/device/device_impl.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/buffers/idle_eth_l1_arena.hpp"

namespace tt::tt_metal::experimental::Device {

namespace {

const tt::tt_metal::Device& concrete_device(const IDevice& device) {
    if (const auto* mesh = dynamic_cast<const distributed::MeshDevice*>(&device)) {
        TT_FATAL(mesh->num_devices() == 1, "Experimental NOC geometry APIs are only supported on unit MeshDevice.");
        const auto* only_device = mesh->impl().get_devices().front();
        TT_FATAL(only_device != nullptr, "Device pointer cannot be null");
        return concrete_device(*only_device);
    }

    const auto* dev = dynamic_cast<const tt::tt_metal::Device*>(&device);
    TT_FATAL(
        dev != nullptr,
        "Experimental NOC geometry APIs are only supported on tt::tt_metal::Device or unit MeshDevice.");
    return *dev;
}

uint32_t noc_hop_distance(const CoreCoord& src, const CoreCoord& dst, const CoreCoord& grid_size, NOC noc) {
    if (noc == NOC::NOC_0) {
        // NOC0: Preferred +x -> +y
        uint32_t dist_right = src.x <= dst.x ? dst.x - src.x : grid_size.x - src.x + dst.x;
        uint32_t dist_bottom = src.y <= dst.y ? dst.y - src.y : grid_size.y - src.y + dst.y;
        return dist_right + dist_bottom;
    }  // NOC1: Preferred -y -> -x
    uint32_t dist_left = src.x >= dst.x ? src.x - dst.x : grid_size.x - dst.x + src.x;
    uint32_t dist_top = src.y >= dst.y ? src.y - dst.y : grid_size.y - dst.y + src.y;
    return dist_left + dist_top;
}

}  // namespace

uint32_t get_worker_noc_hop_distance(
    IDevice* device, const CoreCoord& logical_src, const CoreCoord& logical_dst, NOC noc) {
    TT_FATAL(device != nullptr, "Device pointer cannot be null");
    const auto& dev = concrete_device(*device);
    return noc_hop_distance(
        dev.physical_worker_core_from_logical_core(logical_src),
        dev.physical_worker_core_from_logical_core(logical_dst),
        device->grid_size(),
        noc);
}

uint32_t get_worker_noc_hop_distance(
    distributed::MeshDevice* mesh_device,
    const distributed::MeshCoordinate& mesh_coord,
    const CoreCoord& logical_src,
    const CoreCoord& logical_dst,
    NOC noc) {
    TT_FATAL(mesh_device != nullptr, "MeshDevice pointer cannot be null");
    // Resolve by coordinate rather than by linear index into get_devices(): that vector holds only
    // the devices this rank drives, so on a submesh co-owned by several ranks a linear index over
    // the full mesh shape walks off its end (coordinate (2, 1) of a 4x2 -> index 5 into 4 local
    // devices).
    IDevice* device = nullptr;
    if (mesh_device->impl().is_local(mesh_coord)) {
        device = mesh_device->impl().get_device(mesh_coord);
    } else {
        // The hop metric is a device-local physical property: logical->physical worker coordinates
        // come from that chip's SoC descriptor, so this is a best-effort approximation, exact only
        // when the mesh is homogeneously harvested. A co-owner composing a peer's coordinate -- to
        // keep mesh-level allocation sequences symmetric -- has nothing else to measure on.
        // Mirrors get_optimal_dram_bank_to_logical_worker_assignment(NOC, coord).
        const auto local_devices = mesh_device->impl().get_devices();
        TT_FATAL(
            !local_devices.empty(),
            "get_worker_noc_hop_distance: MeshCoordinate {} maps to a remote device and this mesh has no local "
            "devices to fall back to.",
            mesh_coord);
        device = local_devices.front();
    }
    return get_worker_noc_hop_distance(device, logical_src, logical_dst, noc);
}

CoreAtNocHops get_closest_worker_to_eth_core(const IDevice& device, const CoreCoord& logical_eth_core, NOC noc) {
    const auto& dev = concrete_device(device);
    const auto eth_core = dev.physical_eth_core_from_logical_core(logical_eth_core);
    const auto grid_size = device.grid_size();
    const auto worker_grid_size = device.compute_with_storage_grid_size();

    CoreAtNocHops closest{CoreCoord{0, 0}, std::numeric_limits<uint32_t>::max()};
    for (uint32_t y = 0; y < worker_grid_size.y; y++) {
        for (uint32_t x = 0; x < worker_grid_size.x; x++) {
            uint32_t hops =
                noc_hop_distance(dev.physical_worker_core_from_logical_core(CoreCoord{x, y}), eth_core, grid_size, noc);
            if (hops < closest.distance_in_noc_hops) {
                closest = CoreAtNocHops{CoreCoord{x, y}, hops};
            }
        }
    }

    return closest;
}

CoreCoord worker_core_from_logical_core(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& mesh_coord,
    const CoreCoord& logical_core) {
    const auto& mesh_device_impl = mesh_device.impl();
    TT_FATAL(
        mesh_device_impl.is_local(mesh_coord),
        "worker_core_from_logical_core: MeshCoordinate {} maps to a device this rank does not drive. The "
        "logical-to-virtual worker mapping is read from that chip's SoC descriptor, which is available only for "
        "local devices.",
        mesh_coord);
    return mesh_device_impl.get_device(mesh_coord)->worker_core_from_logical_core(logical_core);
}

std::vector<CoreCoord> get_available_idle_ethernet_cores(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& mesh_coord) {
    auto& mesh_device_impl = mesh_device.impl();
    TT_FATAL(
        mesh_device_impl.is_local(mesh_coord),
        "get_available_idle_ethernet_cores: MeshCoordinate {} maps to a device this rank does not drive",
        mesh_coord);
    const IDevice* device = mesh_device_impl.get_device(mesh_coord);
    const auto& arena = mesh_device_impl.idle_eth_l1_arena();
    std::vector<CoreCoord> cores;
    for (const CoreCoord& core : device->get_inactive_ethernet_cores()) {
        if (!arena.is_reserved({.chip = device->id(), .core = core})) {
            cores.push_back(core);
        }
    }
    std::ranges::sort(cores, {}, [](const CoreCoord& core) { return std::pair(core.y, core.x); });
    return cores;
}

uint32_t get_idle_ethernet_core_free_l1_size(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& mesh_coord,
    const CoreCoord& logical_core) {
    auto& mesh_device_impl = mesh_device.impl();
    TT_FATAL(
        mesh_device_impl.is_local(mesh_coord),
        "get_idle_ethernet_core_free_l1_size: MeshCoordinate {} maps to a device this rank does not drive",
        mesh_coord);
    const IDevice* device = mesh_device_impl.get_device(mesh_coord);
    TT_FATAL(
        device->get_inactive_ethernet_cores().contains(logical_core),
        "get_idle_ethernet_core_free_l1_size: {} is not an idle Ethernet core of device {}",
        logical_core.str(),
        device->id());
    return mesh_device_impl.idle_eth_l1_arena().largest_free_range({.chip = device->id(), .core = logical_core});
}

CoreCoord ethernet_core_from_logical_core(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& mesh_coord,
    const CoreCoord& logical_core) {
    const auto& mesh_device_impl = mesh_device.impl();
    TT_FATAL(
        mesh_device_impl.is_local(mesh_coord),
        "ethernet_core_from_logical_core: MeshCoordinate {} maps to a device this rank does not drive",
        mesh_coord);
    return mesh_device_impl.get_device(mesh_coord)->ethernet_core_from_logical_core(logical_core);
}

}  // namespace tt::tt_metal::experimental::Device
