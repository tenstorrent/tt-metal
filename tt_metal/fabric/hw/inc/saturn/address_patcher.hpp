// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Translates (module, core NoC xy, L1 address) into a PCIe BAR address for DMA descriptors. Compiled for both the
// device kernel and host gtests, so this header includes only <cstdint>/<array> and uses no std::optional or device
// intrinsics. The per-core offset and the cluster lookup are pluggable policies (real UMD BAR map is not known yet).

#include <array>
#include <cstdint>

#include "router_types.hpp"

namespace tt::tt_fabric::saturn {

// Mock per-core BAR window size. A mock DMA engine inverts core_offset() exactly.
constexpr uint64_t kMockCoreWindowBytes = 4ull << 20;

struct AddressTable {
    uint64_t base[kMaxModules][kMaxClustersPerModule];
    uint64_t atomics_offset;
    uint8_t valid_module_mask;
};

// Maps a core's NoC coordinates to its cluster index within a module (supplied by host config).
using ClusterOfNoc = uint8_t (*)(uint8_t noc_x, uint8_t noc_y);

// Mock policy: per-core window index times window size.
constexpr uint64_t core_offset(uint8_t noc_x, uint8_t noc_y) {
    return ((uint64_t(noc_y) << 8) | noc_x) * kMockCoreWindowBytes;
}

// Returns false (leaving out untouched) if the module is not valid or the policy yields an out-of-range cluster.
inline bool translate(
    const AddressTable& table,
    ClusterOfNoc cluster_of_noc,
    uint8_t module,
    uint8_t noc_x,
    uint8_t noc_y,
    uint32_t l1_addr,
    bool atomic,
    uint64_t& out) {
    if (module >= kMaxModules || !((table.valid_module_mask >> module) & 1u)) {
        return false;
    }
    const uint8_t cluster = cluster_of_noc(noc_x, noc_y);
    if (cluster >= kMaxClustersPerModule) {
        return false;
    }
    out = table.base[module][cluster] + core_offset(noc_x, noc_y) + l1_addr + (atomic ? table.atomics_offset : 0);
    return true;
}

}  // namespace tt::tt_fabric::saturn
