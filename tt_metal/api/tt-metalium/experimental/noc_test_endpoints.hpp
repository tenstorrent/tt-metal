// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

// Destinations for the NOC integrity test (tests/tt_metal/tt_metal/deployment/noc) beyond Tensix, Ethernet and each
// GDDR channel's preferred NIU, shared by the C++ test and its Python port (tests/didt/test_noc_integrity.py).
namespace tt::tt_metal::experimental::noc_test {

enum class EndpointKind : uint8_t { DRAM, PCIE, ARC, L2CPU };

// How a destination kind is requested, with the values of the test settings (NOC_TEST_PCIE and so on). ON fails with
// the reason when the kind cannot be tested safely; IF_SAFE leaves it out instead and logs why.
enum class Use : uint8_t { OFF = 0, ON = 1, IF_SAFE = 2 };

struct EndpointOptions {
    bool dram = false;          // GDDR NIUs that are not their channel's preferred endpoint for a NOC
    Use pcie = Use::OFF;        // host memory through the PCIe tile
    Use arc = Use::OFF;         // ARC's telemetry table, read only
    Use l2cpu = Use::OFF;       // X280 (L2CPU) LIM
    uint32_t region_bytes = 0;  // bytes each PCIe or L2CPU endpoint must hold: sources x slice size
    uint32_t packet_bytes = 0;  // NOC write size the test uses
};

struct NocEndpoint {
    EndpointKind kind = EndpointKind::DRAM;
    CoreCoord noc0;                  // physical NOC0 coordinate
    CoreCoord xy;                    // coordinate a kernel addresses, the same on both NOCs
    std::array<bool, 2> nocs{};      // NOCs to target it on
    int index = -1;                  // GDDR channel or L2CPU tile
    int subchannel = -1;             // GDDR NIU within its channel
    uint32_t address = 0;            // PCIe: offset in the PCIe window; ARC: start of the read; L2CPU: free LIM
    std::vector<uint32_t> expected;  // ARC: the 16 words a correct read returns
};

// The endpoints enabled in options for the chip at device_coord. Blackhole only; PCIe, ARC and L2CPU only on chips with
// their own PCIe link. Fails with the reason when the dram NIUs or an ON kind cannot be tested safely.
std::vector<NocEndpoint> get_endpoints(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    const EndpointOptions& options);

}  // namespace tt::tt_metal::experimental::noc_test
