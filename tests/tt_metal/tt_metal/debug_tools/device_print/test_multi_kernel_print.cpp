// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Multi-kernel DEVICE_PRINT tests covering both the fast-dispatch DRAM
// aggregation path (dispatch_s) and the slow-dispatch L1-polling fallback.
//
// Primary motivation: regression coverage for the dispatch_s NOC_CTRL
// state-corruption fix. dispatch_s reuses NCRISC_RD_CMD_BUF for inline
// writes, leaving NOC_CTRL in write mode; the DRAM-aggregating DEVICE_PRINT
// path subsequently issues reads on that same cmd buf, which in
// DM_DEDICATED_NOC mode does not reprogram NOC_CTRL — so the read goes out
// but the NIU never marks a read response, and dispatch_s spins forever on
// the barrier. The fix in device_print_dispatch.h saves/resets/restores
// NOC_CTRL around every execute() and shutdown(). Under fast dispatch these
// tests hang without the fix and pass with it; under slow dispatch (no
// dispatch_s) they exercise the legacy per-core L1 polling path.

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include "debug_tools_fixture.hpp"
#include "debug_tools_test_utils.hpp"
#include "gtest/gtest.h"
#include <gmock/gmock.h>

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr const char* kWorkerKernel = "tests/tt_metal/tt_metal/test_kernels/device_print/print_simple_string.cpp";

const std::vector<std::string> kWorkerExpected = {"Hello world!", "First line.", "Second line."};

distributed::MeshCoordinateRange single_device_range() {
    auto zero = distributed::MeshCoordinate(0, 0);
    return distributed::MeshCoordinateRange(zero, zero);
}

// One print kernel per node, each its own KernelSpec in its own WorkUnit. These tests are about a
// program carrying several distinct kernels, so this deliberately does not collapse them into a
// single kernel fanned out over a node range.
Program make_worker_print_program(distributed::MeshDevice& mesh_device, const std::vector<NodeCoord>& nodes) {
    ProgramSpec spec{.name = "dprint_multi_kernel"};
    for (size_t i = 0; i < nodes.size(); i++) {
        const KernelSpecName name{"worker_print_" + std::to_string(i)};
        spec.kernels.push_back(KernelSpec{
            .unique_id = name,
            .source = std::filesystem::path{kWorkerKernel},
            .num_threads = 1,
            .hw_config = DevicePrintFixture::SingleThreadDmConfig(mesh_device.arch()),
        });
        spec.work_units.push_back(
            WorkUnitSpec{.name = "wu_" + std::to_string(i), .kernels = {name}, .target_nodes = nodes[i]});
    }
    return tt_metal::Program(mesh_device, spec);
}

// Checks a log written with the prefix: one RISC on each of `cores` printed, and each printed exactly `expected_lines`.
void expect_one_risc_per_core_printed(
    const std::string& file_name,
    ChipId device_id,
    const std::vector<CoreCoord>& cores,
    const std::vector<std::string>& expected_lines) {
    std::vector<std::string> expected_cores;
    expected_cores.reserve(cores.size());
    for (const auto& core : cores) {
        expected_cores.push_back(fmt::format("{}:{}", device_id, core.str()));
    }
    std::vector<std::string> cores_that_printed;
    for (const auto& [prefix, lines] : ReadLinesPerRisc(file_name)) {
        cores_that_printed.emplace_back(DevicePrintPrefixCore(prefix));
        EXPECT_THAT(lines, ::testing::ElementsAreArray(expected_lines)) << "prefix \"" << prefix << "\"";
    }
    EXPECT_THAT(cores_that_printed, ::testing::UnorderedElementsAreArray(expected_cores));
}

}  // namespace

// Single program, two BRISC kernels on two different worker cores. Their lines interleave in no defined order, so
// each core's lines are checked on their own, told apart by the prefix.
TEST_F(DevicePrintFixture, TwoWorkerKernelsSameProgram) {
    MetalContext::instance().rtoptions().set_feature_prepend_device_core_risc(
        tt::llrt::RunTimeDebugFeatureDprint, true);
    bool ran = false;
    for (auto& mesh_device : this->devices_) {
        // Kernel placement is bounds-checked against the compute grid, which is a single node on
        // some Quasar configurations.
        const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
        if (grid.x < 2) {
            log_info(tt::LogTest, "Skipping device (need a compute grid at least 2 wide, have {}x{})", grid.x, grid.y);
            continue;
        }
        ran = true;

        distributed::MeshWorkload workload;
        workload.add_program(single_device_range(), make_worker_print_program(*mesh_device, {{0, 0}, {1, 0}}));

        this->RunProgram(mesh_device, workload);
        expect_one_risc_per_core_printed(
            this->dprint_file_name, mesh_device->get_device_ids()[0], {{0, 0}, {1, 0}}, kWorkerExpected);
        MetalContext::instance().dprint_server()->clear_log_file();
    }
    if (!ran) {
        GTEST_SKIP() << "No device has a compute grid at least 2 wide";
    }
}

// Two programs run back-to-back on the same worker core / RISC.
TEST_F(DevicePrintFixture, TwoWorkerProgramsBackToBack) {
    for (auto& mesh_device : this->devices_) {
        for (int i = 0; i < 2; i++) {
            distributed::MeshWorkload workload;
            workload.add_program(single_device_range(), make_worker_print_program(*mesh_device, {{0, 0}}));
            this->RunProgram(mesh_device, workload);
        }

        // Each run prints the kernel's lines once.
        std::vector<std::string> expected = kWorkerExpected;
        expected.insert(expected.end(), kWorkerExpected.begin(), kWorkerExpected.end());
        EXPECT_TRUE(FileMatchesLines(this->dprint_file_name, expected));
        MetalContext::instance().dprint_server()->clear_log_file();
    }
}
