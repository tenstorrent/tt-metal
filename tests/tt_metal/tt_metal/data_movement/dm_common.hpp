// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#ifndef DM_COMMON_HPP
#define DM_COMMON_HPP

#include <cstdint>
#include <unordered_map>
// #include "device_fixture.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tuple>
#include "impl/metal2_host_api/helpers.hpp"

namespace tt::tt_metal::unit_tests::dm {

// Unique id for each test run
extern uint32_t runtime_host_id;

// Struct to hold L1 address information
struct L1AddressInfo {
    uint64_t base_address;
    uint64_t size;
};

// Function to get L1 address and size
L1AddressInfo get_l1_address_and_size(distributed::MeshDevice& mesh_device, const CoreCoord& core_coord = {0, 0});

struct DramAddressInfo {
    uint64_t base_address;
    uint32_t size;
};

// Function to get DRAM address and size
DramAddressInfo get_dram_address_and_size();

// Function to compute physical constraints
std::tuple<uint32_t, uint32_t, uint32_t> compute_physical_constraints(distributed::MeshDevice& mesh_device);

// True if the device's SoC descriptor lists a PCIe core
bool has_pcie_core(distributed::MeshDevice& mesh_device);

// `size`, shrunk where needed so a grid of it starting at `start` fits in the device's worker grid
CoreCoord fit_grid_size(distributed::MeshDevice& mesh_device, CoreCoord start, CoreCoord size);

// `start`, moved toward the origin where needed so a grid of `size` starting there fits in the device's worker grid
CoreCoord fit_grid_start(distributed::MeshDevice& mesh_device, CoreCoord start, CoreCoord size);

// DM0 and DM1 are reserved on Quasar, so user DM kernels run on DM2..DM7
constexpr uint32_t kFirstUserDm = QUASAR_RESERVED_DM_CORES_PER_NODE;
constexpr uint32_t kNumUserDms = QUASAR_USER_DM_CORES_PER_NODE;

// Fails the current test unless the marker word at `marker_addr` on `core` reads `dm` (0xFFFFFFFF: never ran)
void expect_kernel_ran_on_dm(
    distributed::MeshDevice& mesh_device, const CoreCoord& core, uint32_t marker_addr, uint32_t dm);

}  // namespace tt::tt_metal::unit_tests::dm

#endif  // DM_COMMON_HPP
