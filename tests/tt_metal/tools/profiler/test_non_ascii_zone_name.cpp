// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One DM kernel on one core opens a zone whose name has a non-ASCII byte, LOOP_COUNT times.
// test_device_profiler.py::test_non_ascii_zone_name checks the device CSV names that zone.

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

// Also in test_device_profiler.py::test_non_ascii_zone_name.
constexpr int LOOP_COUNT = 10;

int main() {
    bool pass = true;

    try {
        int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        distributed::MeshWorkload workload;
        distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());
        tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);
        tt_metal::CreateKernel(
            program,
            "tests/tt_metal/tools/profiler/kernels/non_ascii_zone_name.cpp",
            CoreCoord{0, 0},
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt_metal::NOC::RISCV_0_default,
                .defines = {{"LOOP_COUNT", std::to_string(LOOP_COUNT)}}});
        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);

        ReadMeshDeviceProfilerResults(*mesh_device);
        pass &= mesh_device->close();
    } catch (const std::exception& e) {
        pass = false;
        fmt::print(stderr, "{}\n", e.what());
        fmt::print(stderr, "System error message: {}\n", std::strerror(errno));
    }

    if (pass) {
        fmt::print("Test Passed\n");
    } else {
        TT_THROW("Test Failed");
    }

    return 0;
}
