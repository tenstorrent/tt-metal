// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One program on one worker core, launched LAUNCHES times, whose BRISC, NCRISC and TRISC kernels each run a known
// number of NOPs, for
// test_device_profiler.py::test_riscv_pmc, which runs it with TT_METAL_PROFILE_RISCV_PMC set and checks the rows.

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <utility>
#include <string>

#include <tt-metalium/observability/profiler/device_profiler.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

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
        const KernelSpec::CompilerOptions::Defines defines = {{"NOP_COUNT", std::string("\"") + NOP_COUNT + "\""}};
        const char* dm_kernel = "tests/tt_metal/tools/profiler/kernels/riscv_pmc_count_dm.cpp";
        auto make_kernel = [&](const char* name, const char* source, decltype(KernelSpec::hw_config) hw) {
            return KernelSpec{
                .unique_id = KernelSpecName{name},
                .source = source,
                .num_threads = 1,
                .compiler_options = {.defines = defines},
                .hw_config = std::move(hw),
            };
        };
        auto gen1_dm = [](DataMovementProcessor processor, NOC noc) {
            return DataMovementHardwareConfig{
                .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{.processor = processor, .noc = noc}};
        };
        const ProgramSpec spec{
            .name = "riscv_pmc",
            .kernels =
                {make_kernel("brisc", dm_kernel, gen1_dm(DataMovementProcessor::RISCV_0, NOC::RISCV_0_default)),
                 make_kernel("ncrisc", dm_kernel, gen1_dm(DataMovementProcessor::RISCV_1, NOC::RISCV_1_default)),
                 make_kernel(
                     "compute",
                     "tests/tt_metal/tools/profiler/kernels/riscv_pmc_count_compute.cpp",
                     ComputeHardwareConfig{})},
            .work_units = {WorkUnitSpec{
                .name = "riscv_pmc",
                .kernels = {KernelSpecName{"brisc"}, KernelSpecName{"ncrisc"}, KernelSpecName{"compute"}},
                .target_nodes = NodeCoord{0, 0},
            }},
        };
        distributed::MeshWorkload workload(*mesh_device, spec);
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
