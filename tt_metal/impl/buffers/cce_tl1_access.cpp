// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/cce_tl1_access.hpp"

#include <tt-metalium/mesh/legacy/device.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>

namespace tt::tt_metal {

namespace {

struct DramCoreL1Address {
    CoreCoord virtual_core;
    uint64_t noc_addr;
};

// Where DRAM-logical core `dram_logical`'s own L1 on `device`, at DRISC-L1 address `local_addr`, is
// reached over NOC, wherever the sender endpoints run.
DramCoreL1Address dram_core_l1_address(
    const distributed::MeshDevice& mesh_device, IDevice* device, const CoreCoord& dram_logical, DeviceAddr local_addr) {
    return DramCoreL1Address{
        .virtual_core = device->virtual_core_from_logical_core(dram_logical, CoreType::DRAM),
        .noc_addr = mesh_device.impl().metal_env().get_hal().get_l1_noc_offset(HalProgrammableCoreType::DRAM) +
                    static_cast<uint64_t>(local_addr),
    };
}

}  // namespace

void write_dram_core_l1(
    const distributed::MeshDevice& mesh_device,
    IDevice* device,
    const CoreCoord& dram_logical,
    DeviceAddr local_addr,
    std::span<const std::byte> bytes,
    std::optional<tt::umd::IoOrdering> ordering) {
    const DramCoreL1Address target = dram_core_l1_address(mesh_device, device, dram_logical, local_addr);
    mesh_device.impl().metal_env().get_cluster().write_core(
        bytes.data(),
        static_cast<uint32_t>(bytes.size()),
        tt_cxy_pair(device->id(), target.virtual_core),
        target.noc_addr,
        ordering);
}

void read_dram_core_l1(
    const distributed::MeshDevice& mesh_device,
    IDevice* device,
    const CoreCoord& dram_logical,
    DeviceAddr local_addr,
    std::span<std::byte> bytes) {
    const DramCoreL1Address source = dram_core_l1_address(mesh_device, device, dram_logical, local_addr);
    mesh_device.impl().metal_env().get_cluster().read_core(
        bytes.data(),
        static_cast<uint32_t>(bytes.size()),
        tt_cxy_pair(device->id(), source.virtual_core),
        source.noc_addr);
}

uint32_t package_dram_core_index(const metal_SocDescriptor& soc_desc, const CoreCoord& dram_logical) {
    const CoreCoord translated = soc_desc.get_physical_dram_core_from_logical(dram_logical);
    const tt::umd::CoreCoord location = soc_desc.translate_coord_to(
        tt::umd::CoreCoord(translated.x, translated.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED),
        tt::CoordSystem::LOGICAL);
    return soc_desc.get_dram_core_index(location.x, location.y);
}

}  // namespace tt::tt_metal
