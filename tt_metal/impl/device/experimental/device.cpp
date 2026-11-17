// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include "tt_metal/impl/device/device_impl.hpp"

#include <limits>

namespace tt::tt_metal::experimental::Device {

namespace {

// Hops from physical core src to dst on noc, wrapping around the grid.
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

    // Check if it's a MeshDevice and handle appropriately
    if (auto* mesh = dynamic_cast<distributed::MeshDevice*>(device)) {
        TT_FATAL(mesh->num_devices() == 1, "get_worker_noc_hop_distance() is only supported on unit MeshDevice.");
        // Delegate to the underlying device
        return get_worker_noc_hop_distance(mesh->get_devices().front(), logical_src, logical_dst, noc);
    }

    // Handle regular Device - cast to access internal physical_worker_core_from_logical_core
    auto* dev = dynamic_cast<tt::tt_metal::Device*>(device);
    TT_FATAL(dev != nullptr, "Device pointer must be a valid Device or MeshDevice");

    // Convert logical to physical worker coordinates
    auto src = dev->physical_worker_core_from_logical_core(logical_src);
    auto dst = dev->physical_worker_core_from_logical_core(logical_dst);
    return noc_hop_distance(src, dst, device->grid_size(), noc);
}

uint32_t get_worker_noc_hop_distance(
    distributed::MeshDevice* mesh_device,
    const distributed::MeshCoordinate& mesh_coord,
    const CoreCoord& logical_src,
    const CoreCoord& logical_dst,
    NOC noc) {
    TT_FATAL(mesh_device != nullptr, "MeshDevice pointer cannot be null");
    const auto linear_index = mesh_coord.to_linear_index(mesh_device->shape());
    return get_worker_noc_hop_distance(mesh_device->get_devices().at(linear_index), logical_src, logical_dst, noc);
}

CoreAtNocHops get_closest_worker_to_eth_core(const IDevice& device, const CoreCoord& logical_eth_core, NOC noc) {
    const auto* dev = dynamic_cast<const tt::tt_metal::Device*>(&device);
    TT_FATAL(dev != nullptr, "get_closest_worker_to_eth_core() needs a single Device, not a MeshDevice");
    const auto eth_core = dev->physical_eth_core_from_logical_core(logical_eth_core);
    const auto grid_size = device.grid_size();
    const auto worker_grid_size = device.compute_with_storage_grid_size();

    CoreAtNocHops closest{CoreCoord{0, 0}, std::numeric_limits<uint32_t>::max()};
    for (uint32_t y = 0; y < worker_grid_size.y; y++) {
        for (uint32_t x = 0; x < worker_grid_size.x; x++) {
            uint32_t hops = noc_hop_distance(
                dev->physical_worker_core_from_logical_core(CoreCoord{x, y}), eth_core, grid_size, noc);
            if (hops < closest.distance_in_noc_hops) {
                closest = CoreAtNocHops{CoreCoord{x, y}, hops};
            }
        }
    }
    return closest;
}

}  // namespace tt::tt_metal::experimental::Device
