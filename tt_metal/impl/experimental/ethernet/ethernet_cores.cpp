// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/ethernet_cores.hpp>

#include <algorithm>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt_stl/assert.hpp>

#include "context/metal_context.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::experimental::ethernet {

namespace {
IDevice* local_device(const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    TT_FATAL(mesh_device.impl().is_local(device_coord), "device {} is not local", device_coord);
    return mesh_device.impl().get_device(device_coord);
}

// The HAL of the MetalContext that owns mesh_device (not the default context, which may be another cluster).
const Hal& owning_hal(const distributed::MeshDevice& mesh_device) { return mesh_device.impl().metal_context().hal(); }
}  // namespace

std::vector<EthernetCore> get_ethernet_cores(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
    IDevice* device = local_device(mesh_device, device_coord);
    const auto& soc_desc = mesh_device.impl().metal_context().get_cluster().get_soc_desc(device->id());
    const auto active = device->get_active_ethernet_cores(true);

    std::vector<EthernetCore> cores;
    for (const auto& logical : device->ethernet_cores()) {
        cores.push_back({
            .logical = logical,
            .virtual_core = device->ethernet_core_from_logical_core(logical),
            .active = active.contains(logical),
            .channel = soc_desc.logical_eth_core_to_chan_map.at(logical),
        });
    }
    std::sort(cores.begin(), cores.end(), [](const auto& a, const auto& b) { return a.channel < b.channel; });
    return cores;
}

EthernetL1Range get_common_unreserved_l1_range(const distributed::MeshDevice& mesh_device) {
    const auto& hal = owning_hal(mesh_device);
    const auto range = [&](HalProgrammableCoreType type) {
        const auto start = hal.get_dev_addr(type, HalL1MemAddrType::UNRESERVED);
        return std::pair<uint64_t, uint64_t>{start, start + hal.get_dev_size(type, HalL1MemAddrType::UNRESERVED)};
    };
    const auto [active_start, active_end] = range(HalProgrammableCoreType::ACTIVE_ETH);
    const auto [idle_start, idle_end] = range(HalProgrammableCoreType::IDLE_ETH);
    return {
        .start = static_cast<uint32_t>(std::max(active_start, idle_start)),
        .end = static_cast<uint32_t>(std::min(active_end, idle_end)),
    };
}

EthernetRiscInfo get_risc_info(const distributed::MeshDevice& mesh_device) {
    const auto& hal = owning_hal(mesh_device);
    return {
        .active_fw_cooperative = hal.get_eth_fw_is_cooperative(),
        .active_eth_riscs = hal.get_num_risc_processors(HalProgrammableCoreType::ACTIVE_ETH),
        .idle_eth_riscs = hal.get_num_risc_processors(HalProgrammableCoreType::IDLE_ETH),
    };
}

}  // namespace tt::tt_metal::experimental::ethernet
