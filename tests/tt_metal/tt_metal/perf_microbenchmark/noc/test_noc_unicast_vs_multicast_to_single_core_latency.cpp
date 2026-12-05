// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <cstdint>
#include <cstdlib>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "tt_metal/test_utils/launch_program.hpp"
#include <map>
#include <string>
#include <variant>

#include <tt_stl/assert.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include "impl/profiler/tt_metal_profiler.hpp"
#include "impl/context/metal_context.hpp"
#include <impl/dispatch/dispatch_core_manager.hpp>
#include <llrt/tt_cluster.hpp>

using namespace tt;

void measure_latency(const std::string& kernel_name) {
    const int device_id = 0;
    auto mesh_device = tt_metal::distributed::MeshDevice::create_unit_mesh(device_id);

    uint16_t channel = tt::tt_metal::MetalContext::instance().get_cluster().get_assigned_channel_for_device(device_id);
    tt::tt_metal::CoreCoord producer_logical_core =
        tt_metal::MetalContext::instance().get_dispatch_core_manager().prefetcher_core(device_id, channel, 0);
    tt::tt_metal::CoreCoord consumer_logical_core =
        tt_metal::MetalContext::instance().get_dispatch_core_manager().dispatcher_core(device_id, channel, 0);

    TT_FATAL(
        producer_logical_core != consumer_logical_core,
        "Producer and consumer core are {}. They should not be the same!",
        producer_logical_core.str());

    auto first_worker_physical_core = mesh_device->worker_core_from_logical_core({0, 0});

    std::map<std::string, std::string> defines = {
        {"WORKER_NOC_X", std::to_string(first_worker_physical_core.x)},
        {"WORKER_NOC_Y", std::to_string(first_worker_physical_core.y)},
    };

    tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);
    tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/perf_microbenchmark/noc/kernels/" + kernel_name + ".cpp",
        consumer_logical_core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .defines = defines});

    tt::tt_metal::detail::SetDeviceProfilerDir(*mesh_device, kernel_name + "_microbenchmark");
    tt::tt_metal::detail::FreshProfilerDeviceLog(*mesh_device);
    tt_metal::LaunchProgram(*mesh_device, std::move(program));
}

int main() {
    if (getenv("TT_METAL_SLOW_DISPATCH_MODE") == nullptr) {
        TT_THROW("Test not supported w/ fast dispatch, exiting");
    }

    measure_latency("multicast_to_single_core");
    measure_latency("unicast_to_single_core");
}
