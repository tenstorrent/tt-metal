// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DeviceZoneScopedNIf in the DRAM profiler backend: one program on every worker core whose kernels (DM0, DM1
// and compute) open two conditional zones per iteration, one active and one inactive, both decided by a kernel
// define (a constant expression). test_device_profiler.py::test_conditional_zones reads the device CSV: the
// active zone appears LOOP_COUNT times per RISC with balanced START/END, the inactive one not at all.
// LOOP_COUNT makes the active zone fill most of the ~125-instance buffer, so an inactive zone that still took
// slots would cut the active one short.

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <utility>
#include <string>
#include <vector>

#include <tt-metalium/observability/profiler/device_profiler.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt;
using namespace tt::tt_metal;

// Also in test_device_profiler.py::test_conditional_zones.
constexpr int LOOP_COUNT = 110;
constexpr int LOOP_SIZE = 50;

// A single-threaded kernel built with the shared defines.
KernelSpec MakeKernel(
    const char* name,
    const char* source,
    const KernelSpec::CompilerOptions::Defines& defines,
    decltype(KernelSpec::hw_config) hw) {
    return KernelSpec{
        .unique_id = KernelSpecName{name},
        .source = source,
        .num_threads = 1,
        .compiler_options = {.defines = defines},
        .hw_config = std::move(hw),
    };
}

DataMovementHardwareConfig Gen1DM(DataMovementProcessor processor, NOC noc) {
    return DataMovementHardwareConfig{
        .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{.processor = processor, .noc = noc}};
}

void RunConditionalZones(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    CoreCoord compute_with_storage_size = mesh_device->compute_with_storage_grid_size();
    const NodeRange all_nodes(
        NodeCoord{0, 0}, NodeCoord{compute_with_storage_size.x - 1, compute_with_storage_size.y - 1});

    const KernelSpec::CompilerOptions::Defines defines = {
        {"LOOP_COUNT", std::to_string(LOOP_COUNT)},
        {"LOOP_SIZE", std::to_string(LOOP_SIZE)},
        {"ZONE_CT_ON", "1"},
        {"ZONE_CT_OFF", "0"}};
    const char* dm_src = "tests/tt_metal/tools/profiler/kernels/conditional_zones_dm.cpp";
    const char* compute_src = "tests/tt_metal/tools/profiler/kernels/conditional_zones_compute.cpp";

    const ProgramSpec spec{
        .name = "conditional_zones",
        .kernels =
            {MakeKernel("brisc", dm_src, defines, Gen1DM(DataMovementProcessor::RISCV_0, NOC::RISCV_0_default)),
             MakeKernel("ncrisc", dm_src, defines, Gen1DM(DataMovementProcessor::RISCV_1, NOC::RISCV_1_default)),
             MakeKernel("compute", compute_src, defines, ComputeHardwareConfig{})},
        .work_units = {WorkUnitSpec{
            .name = "conditional_zones",
            .kernels = {KernelSpecName{"brisc"}, KernelSpecName{"ncrisc"}, KernelSpecName{"compute"}},
            .target_nodes = all_nodes,
        }},
    };
    distributed::MeshWorkload workload(*mesh_device, spec);
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);
}

int main() {
    bool pass = true;

    try {
        int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        RunConditionalZones(mesh_device);
        ReadMeshDeviceProfilerResults(*mesh_device);

        pass &= mesh_device->close();

    } catch (const std::exception& e) {
        pass = false;
        // Capture the exception error message
        fmt::print(stderr, "{}\n", e.what());
        // Capture system call errors that may have returned from driver/kernel
        fmt::print(stderr, "System error message: {}\n", std::strerror(errno));
    }

    if (pass) {
        fmt::print("Test Passed\n");
    } else {
        TT_THROW("Test Failed");
    }

    return 0;
}
