// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Two launches of a timestamped-events kernel on every idle ethernet core, then a device profiler read, under slow
// dispatch. argv[1], when given, receives the idle core count. Exits with kSkipExitCode when there are none.

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <string>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/observability/profiler/device_profiler.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/kernels/kernel.hpp"

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr int kLaunches = 2;
constexpr int kSkipExitCode = 77;

}  // namespace

int main(int argc, char** argv) {
    bool pass = true;

    try {
        TT_FATAL(
            std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr,
            "Idle ethernet kernels require slow dispatch; set TT_METAL_SLOW_DISPATCH_MODE=1");

        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);
        auto* device = mesh_device->impl().get_devices()[0];

        const auto idle_cores = device->get_inactive_ethernet_cores();
        fmt::print("idle ethernet cores: {}\n", idle_cores.size());
        if (argc > 1) {
            std::ofstream(argv[1]) << idle_cores.size() << "\n";
        }
        if (idle_cores.empty()) {
            mesh_device->close();
            return kSkipExitCode;
        }

        const std::map<std::string, std::string> eth_defines = {{"LOOP_COUNT", "20"}, {"LOOP_SIZE", "200"}};

        distributed::MeshCoordinateRange device_range(mesh_device->shape());
        for (int launch = 0; launch < kLaunches; launch++) {
            Program program = CreateProgram(*mesh_device);
            for (const CoreCoord& core : idle_cores) {
                CreateKernel(
                    program,
                    "tests/tt_metal/tools/profiler/kernels/timestamped_events.cpp",
                    core,
                    EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .defines = eth_defines});
            }
            distributed::MeshWorkload workload;
            workload.add_program(device_range, std::move(program));
            distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);
            distributed::Finish(mesh_device->mesh_command_queue(0));
        }

        ReadMeshDeviceProfilerResults(*mesh_device);
        pass &= mesh_device->close();
    } catch (const std::exception& e) {
        pass = false;
        fmt::print(stderr, "{}\n", e.what());
    }

    if (!pass) {
        TT_THROW("Test Failed");
    }
    fmt::print("Test Passed\n");
    return 0;
}
