// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One program on one worker core, launched LAUNCHES times, whose BRISC, NCRISC and TRISC kernels each run a known
// number of NOPs, for
// test_device_profiler.py::test_riscv_pmc, which runs it with TT_METAL_PROFILE_RISCV_PMC set and checks the rows.

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/observability/profiler/device_profiler.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>

using namespace tt;
using namespace tt::tt_metal;

// Also in test_device_profiler.py::test_riscv_pmc.
constexpr const char* NOP_COUNT = "2000";
// Enough launches to fill a RISC's L1 profiler buffer twice under TT_METAL_PROFILER_ACCUMULATE.
constexpr int LAUNCHES = 60;

int main() {
    bool pass = true;
    try {
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);
        const CoreCoord core = {0, 0};
        distributed::MeshWorkload workload;
        Program program = CreateProgram(*mesh_device);
        const std::map<std::string, std::string> defines = {{"NOP_COUNT", std::string("\"") + NOP_COUNT + "\""}};
        const char* dm_kernel = "tests/tt_metal/tools/profiler/kernels/riscv_pmc_count_dm.cpp";
        CreateKernel(
            program,
            dm_kernel,
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .defines = defines});
        CreateKernel(
            program,
            dm_kernel,
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .defines = defines});
        CreateKernel(
            program,
            "tests/tt_metal/tools/profiler/kernels/riscv_pmc_count_compute.cpp",
            core,
            ComputeConfig{.defines = defines});
        workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        for (int i = 0; i < LAUNCHES; i++) {
            distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);
        }
        distributed::Finish(mesh_device->mesh_command_queue(0));
        ReadMeshDeviceProfilerResults(*mesh_device);
        pass &= mesh_device->close();
    } catch (const std::exception& e) {
        pass = false;
        fmt::print(stderr, "{}\nSystem error message: {}\n", e.what(), std::strerror(errno));
    }
    if (pass) {
        fmt::print("Test Passed\n");
    } else {
        TT_THROW("Test Failed");
    }
    return 0;
}
