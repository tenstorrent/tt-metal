// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <string>
#include <unordered_set>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "debug_tools_fixture.hpp"
#include "debug_tools_test_utils.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "gtest/gtest.h"
#include <tt-logger/tt-logger.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"

////////////////////////////////////////////////////////////////////////////////
// DEVICE_PRINT tests for DRAM programmable cores (DRISC/CCE). What DRISC prints is checked with every other RISC
// type by the *OnEveryRisc tests in test_print_output.cpp.
////////////////////////////////////////////////////////////////////////////////
using namespace tt;
using namespace tt::tt_metal;

class DevicePrintDramFixture : public DevicePrintFixture {};

#define DRAM_SKIP_GUARDS()                                                                                  \
    do {                                                                                                    \
        const auto& hal = tt::tt_metal::MetalContext::instance().hal();                                     \
        if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM)) {                               \
            log_info(tt::LogTest, "Skipping: DRAM programmable cores not available on this architecture."); \
            GTEST_SKIP();                                                                                   \
        }                                                                                                   \
    } while (0)

// Each DRAM view's NOC0 worker endpoint runs the syseng firmware, which sits where a DPRINT buffer would go, so the
// print server must neither poll it nor write its magic there.
TEST_F(DevicePrintDramFixture, DramPrintSkipsSysengEndpoints) {
    DRAM_SKIP_GUARDS();
    for (auto& mesh_device : this->devices_) {
        auto& context = mesh_device->impl().metal_context();
        const auto& cluster = mesh_device->impl().metal_env().get_cluster();
        for (IDevice* device : mesh_device->get_devices()) {
            const auto& soc_desc = cluster.get_soc_desc(device->id());
            std::unordered_set<CoreCoord> noc0_endpoints;
            for (int dram_view = 0; dram_view < static_cast<int>(soc_desc.get_num_dram_views()); dram_view++) {
                noc0_endpoints.insert(soc_desc.get_preferred_worker_core_for_dram_view(dram_view, /*noc=*/0));
            }

            size_t num_dram_print_cores = 0;
            for (const auto& print_core : context.dprint_server()->get_print_cores(device->id())) {
                if (print_core.type != CoreType::DRAM) {
                    continue;
                }
                num_dram_print_cores++;
                const CoreCoord virtual_core = cluster.get_virtual_coordinate_from_logical_coordinates(
                    device->id(), print_core.coord, CoreType::DRAM);
                EXPECT_FALSE(noc0_endpoints.contains(virtual_core))
                    << "Device " << device->id() << " DRAM print core " << print_core.coord.str() << " (virtual "
                    << virtual_core.str() << ") is a syseng-owned NOC0 endpoint";
            }
            EXPECT_GT(num_dram_print_cores, 0u);
        }
    }
}

// Concurrent DEVICE_PRINT from every CCE hart. Mirrors PrintConcurrentRocketRiscs: the same
// per-iteration kernel on all processors, then count "Test iteration: N" lines.
TEST_F(DevicePrintDramFixture, PrintConcurrentDriscCores) {
    DRAM_SKIP_GUARDS();
    const auto& hal = MetalContext::instance().hal();
    const uint32_t num_harts = hal.get_num_risc_processors(HalProgrammableCoreType::DRAM);
    if (num_harts < 2) {
        GTEST_SKIP() << "PrintConcurrentDriscCores requires more than one DRAM processor";
    }

    constexpr uint32_t iterations_count = 5;
    constexpr const char* kernel_path = "tests/tt_metal/tt_metal/test_kernels/device_print/print_iterations.cpp";

    size_t device_counter = 0;
    for (auto& mesh_device : this->devices_) {
        if (mesh_device->arch() != tt::ARCH::QUASAR) {
            continue;
        }
        device_counter++;

        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = Program();
        constexpr CoreCoord core = {0, 0};
        std::vector<uint32_t> runtime_args = {iterations_count};

        for (uint32_t hart = 0; hart < num_harts; hart++) {
            KernelHandle kernel_handle = CreateKernel(
                program,
                kernel_path,
                core,
                DramConfig{.processor = static_cast<DataMovementProcessor>(hart), .noc = tt_metal::NOC::NOC_0});
            SetRuntimeArgs(program, kernel_handle, core, runtime_args);
        }

        workload.add_program(device_range, std::move(program));
        DebugToolsMeshFixture::RunProgram(mesh_device, workload);
        MetalContext::instance().dprint_server()->await();

        std::fstream log_file;
        ASSERT_TRUE(OpenFile(dprint_file_name, log_file, std::fstream::in));
        std::vector<int> counts(iterations_count, 0);
        std::string line;
        for (;;) {
            if (!getline(log_file, line)) {
                break;
            }
            int iter = -1;
            if (sscanf(line.c_str(), "Test iteration: %d", &iter) == 1 && iter >= 0 &&
                iter < static_cast<int>(counts.size())) {
                counts[iter]++;
            }
        }
        const int expected_count = static_cast<int>(num_harts) * static_cast<int>(device_counter);
        for (int i = 0; i < static_cast<int>(counts.size()); i++) {
            EXPECT_EQ(counts[i], expected_count)
                << "Iteration " << i << " appeared " << counts[i] << " times (expected " << expected_count << " times)";
        }
    }
    if (device_counter == 0) {
        GTEST_SKIP() << "PrintConcurrentDriscCores is Quasar CCE-only";
    }
}

#undef DRAM_SKIP_GUARDS
