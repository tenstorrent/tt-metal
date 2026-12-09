// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device profiler on the Quasar DRAM chiplet CCE: every hart of a DRAM chiplet CCE (DRAM core) runs a kernel with
// TT_METAL_DEVICE_PROFILER=1, and the host must read back the firmware zone and the kernel zone of each hart. Run
// with TT_METAL_SLOW_DISPATCH_MODE=1; these cores are slow dispatch only.

#include <gtest/gtest.h>

#include <fmt/format.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/observability/profiler/device_profiler.hpp>

#include "common/TracyTTDeviceData.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/slow_dispatch.hpp"
#include "impl/profiler/profiler_state_manager.hpp"
#include "llrt/hal.hpp"
#include "dev_mem_map.h"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "dram_chiplet_contract.hpp"

namespace tt::tt_metal {
namespace cce_profiler_test {

using namespace dram_chiplet_contract;

bool device_profiler_requested() {
    const char* value = std::getenv("TT_METAL_DEVICE_PROFILER");
    return value != nullptr && value[0] == '1';
}

using RiscMarkers = std::map<tracy::RiscType, std::set<tracy::TTDeviceMarker>>;

// Reads the device profiler and returns what it holds for one core, by RISC.
RiscMarkers read_profiler_markers(distributed::MeshDevice& mesh, IDevice* device, const CoreCoord& virtual_core) {
    ReadMeshDeviceProfilerResults(mesh);
    const auto& profiler = MetalContext::instance().profiler_state_manager()->device_profiler_map.at(device->id());
    const auto noc0 = soc_desc_of(device).translate_coord_to(virtual_core, CoordSystem::TRANSLATED, CoordSystem::NOC0);
    const auto it = profiler.device_markers_per_core_risc_map.find(CoreCoord{noc0.x, noc0.y});
    return it == profiler.device_markers_per_core_risc_map.end() ? RiscMarkers{} : it->second;
}

struct Zone {
    uint64_t start = 0;
    uint64_t end = 0;
};

// The last closed START/END pair of the zone `name` in one hart's markers.
std::optional<Zone> last_zone(const std::set<tracy::TTDeviceMarker>& markers, const std::string& name) {
    std::vector<const tracy::TTDeviceMarker*> named;
    for (const auto& marker : markers) {
        if (marker.marker_name == name) {
            named.push_back(&marker);
        }
    }
    std::ranges::sort(named, {}, &tracy::TTDeviceMarker::timestamp);
    std::optional<uint64_t> start;
    std::optional<Zone> zone;
    for (const auto* marker : named) {
        if (marker->marker_type == tracy::TTDeviceMarkerType::ZONE_START) {
            start = marker->timestamp;
        } else if (marker->marker_type == tracy::TTDeviceMarkerType::ZONE_END && start.has_value()) {
            zone = Zone{*start, marker->timestamp};
            start.reset();
        }
    }
    return zone;
}

// Each hart reads its own cycle counter, so only timestamps of one hart are compared.
void expect_hart_zones(const RiscMarkers& markers, uint32_t hart, const std::string& fw, const std::string& kernel) {
    SCOPED_TRACE(fmt::format("hart {}", hart));
    const auto risc = static_cast<tracy::RiscType>(static_cast<uint8_t>(tracy::RiscType::QUASAR_DM0) + hart);
    const auto it = markers.find(risc);
    ASSERT_NE(it, markers.end()) << "no profiler markers";
    const auto fw_zone = last_zone(it->second, fw);
    const auto kernel_zone = last_zone(it->second, kernel);
    ASSERT_TRUE(fw_zone.has_value()) << "no " << fw << " zone";
    ASSERT_TRUE(kernel_zone.has_value()) << "no " << kernel << " zone";
    EXPECT_GT(fw_zone->start, 0u);
    EXPECT_LT(fw_zone->start, fw_zone->end);
    EXPECT_LT(kernel_zone->start, kernel_zone->end);
    EXPECT_LE(fw_zone->start, kernel_zone->start);
    EXPECT_LE(kernel_zone->end, fw_zone->end);
}

class DramChipletProfiler : public ::testing::Test {
protected:
    void SetUp() override {
        skip_unless_programmable_dram_package();
        if (!device_profiler_requested()) {
            GTEST_SKIP() << "Set TT_METAL_DEVICE_PROFILER=1 to run the device profiler tests.";
        }
    }
};

// Each of the eight harts of the first DRAM chiplet CCE writes one word; each must record DRISC-FW around DRISC-KERNEL.
TEST_F(DramChipletProfiler, AllHartsRecordZones) {
    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    IDevice* device = &slow_dispatch::physical_device_from_unit_mesh(*mesh);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);
    ASSERT_TRUE(MetalContext::instance().rtoptions().get_profiler_enabled());

    const auto& hal = MetalContext::instance().hal();
    const uint32_t num_harts = hal.get_num_risc_processors(HalProgrammableCoreType::DRAM);
    ASSERT_EQ(num_harts, 8u);
    const CoreCoord logical = logical_dram_cce_core(soc_desc_of(device), dram_cce_indices().front());
    const uint32_t result_dev_base =
        MEM_L1_UNCACHED_BASE + hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint64_t result_noc_base = hal.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);

    Program program = CreateProgram();
    std::vector<uint32_t> expected(num_harts);
    for (uint32_t hart = 0; hart < num_harts; hart++) {
        expected[hart] = 0xC0FFEF00 + hart;
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/dram_write_one_uint32.cpp",
            logical,
            DramConfig{
                .processor = static_cast<DataMovementProcessor>(hart),
                .noc = NOC::NOC_0,
                .compile_args = {result_dev_base + hart * static_cast<uint32_t>(sizeof(uint32_t)), expected[hart]}});
    }
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(), workload, /*blocking=*/true);

    std::vector<uint32_t> result(num_harts, 0);
    read_dram_cce_sram(device, logical, result_noc_base, result.data(), result.size() * sizeof(uint32_t));
    EXPECT_EQ(result, expected);

    const RiscMarkers markers =
        read_profiler_markers(*mesh, device, device->virtual_core_from_logical_core(logical, CoreType::DRAM));
    for (uint32_t hart = 0; hart < num_harts; hart++) {
        expect_hart_zones(markers, hart, "DRISC-FW", "DRISC-KERNEL");
    }
}

}  // namespace cce_profiler_test
}  // namespace tt::tt_metal
