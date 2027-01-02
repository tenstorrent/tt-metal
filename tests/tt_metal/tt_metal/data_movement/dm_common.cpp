// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dm_common.hpp"
#include <algorithm>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tuple>
#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "impl/emulation/emule_live_ranges.hpp"
#include "impl/emulation/host_sanitizers.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <gtest/gtest.h>
#include <vector>

namespace tt::tt_metal::unit_tests::dm {

// Hardcoded constants for L1 memory base address and size
// constexpr uint64_t HARDCODED_L1_MEMORY_BASE_ADDRESS = 1024 * 256;  // 256 KB
// constexpr uint64_t HARDCODED_L1_MEMORY_SIZE_BYTES = 1024 * 1024;   // 1 MB

uint32_t runtime_host_id = 0;

// Static function for internal use only
static uint32_t obtain_page_size_bytes(ARCH arch) { return (arch == ARCH::BLACKHOLE) ? 64 : 32; }

L1AddressInfo get_l1_address_and_size(distributed::MeshDevice& mesh_device, const CoreCoord& core_coord) {
    // Obtaining L1 address and size for a specific core //
    CoreCoord physical_core = mesh_device.worker_core_from_logical_core(core_coord);

    const auto& hal = MetalContext::instance().hal();
    HalProgrammableCoreType core_type = mesh_device.get_programmable_core_type(physical_core);
    uint64_t core_l1_base_address = hal.get_dev_addr(core_type, HalL1MemAddrType::DEFAULT_UNRESERVED);
    uint64_t core_l1_size = hal.get_dev_size(core_type, HalL1MemAddrType::DEFAULT_UNRESERVED);

    // The DM micro-benchmarks use this unreserved-L1 extent as raw scratch (no
    // Buffer allocation, so it's invisible to LiveL1Ranges). Under emule ASAN,
    // register it as host-managed L1 so the OOB check accepts the kernels' raw
    // reads/writes — including outputs the host only reads back AFTER launch,
    // which the per-poke WriteToDeviceL1 hook can't see in time.
    if constexpr (emule::kEmuleAsanBuild) {
        if (emule::emule_asan_enabled()) {
            emule::LiveL1HostPokeRanges::add(
                mesh_device.get_device_ids().front(),
                static_cast<uint32_t>(core_l1_base_address),
                static_cast<uint32_t>(core_l1_base_address + core_l1_size));
        }
    }

    return {core_l1_base_address, core_l1_size};
}

DramAddressInfo get_dram_address_and_size() {
    // Obtaining DRAM address and size //

    auto dram_base_address = MetalContext::instance().hal().get_dev_addr(HalDramMemAddrType::UNRESERVED);
    uint32_t dram_size = MetalContext::instance().hal().get_dev_size(HalDramMemAddrType::UNRESERVED);

    return {dram_base_address, dram_size};
}

std::tuple<uint32_t, uint32_t, uint32_t> compute_physical_constraints(distributed::MeshDevice& mesh_device) {
    ARCH arch = mesh_device.arch();

    // Use core {0,0} as representative core for computing physical constraints
    CoreCoord representative_core = {0, 0};
    auto [_, max_transmittable_bytes] = get_l1_address_and_size(mesh_device, representative_core);
    uint32_t bytes_per_page = obtain_page_size_bytes(arch);
    uint32_t max_transmittable_pages = max_transmittable_bytes / bytes_per_page;

    return {bytes_per_page, static_cast<uint32_t>(max_transmittable_bytes), max_transmittable_pages};
}

bool has_pcie_core(distributed::MeshDevice& mesh_device) {
    const auto device_id = mesh_device.get_device_ids().front();
    return !MetalContext::instance().get_cluster().get_soc_desc(device_id).get_cores(CoreType::PCIE).empty();
}

CoreCoord fit_grid_size(distributed::MeshDevice& mesh_device, CoreCoord start, CoreCoord size) {
    const CoreCoord grid = mesh_device.compute_with_storage_grid_size();
    return {std::min(size.x, grid.x - start.x), std::min(size.y, grid.y - start.y)};
}

CoreCoord fit_grid_start(distributed::MeshDevice& mesh_device, CoreCoord start, CoreCoord size) {
    const CoreCoord grid = mesh_device.compute_with_storage_grid_size();
    return {std::min(start.x, grid.x - size.x), std::min(start.y, grid.y - size.y)};
}

void expect_kernel_ran_on_dm(
    distributed::MeshDevice& mesh_device, const CoreCoord& core, uint32_t marker_addr, uint32_t dm) {
    std::vector<uint32_t> marker;
    slow_dispatch::ReadFromL1(mesh_device, core, marker_addr, sizeof(uint32_t), marker);
    if (marker.at(0) == 0xFFFFFFFF) {
        ADD_FAILURE() << "kernel never ran, expected DM" << dm;
    } else {
        EXPECT_EQ(marker.at(0), dm) << "kernel ran on DM" << marker.at(0) << ", expected DM" << dm;
    }
}

}  // namespace tt::tt_metal::unit_tests::dm
