// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This test stresses NOC mcast by:
//  - using 1 mcast core (future work to add multiple) either tensix or eth
//  - rapidly mcast into a grid of tensix workers
//  - rapidly grid of tensix workers generates random noc traffic
//  - does not verify correct transactions, just runs til termination

#include <tt_stl/reflection.hpp>
#include "common/device_fixture.hpp"

#include <fmt/base.h>
#include <cstdlib>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "llrt/metal_soc_descriptor.hpp"
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/span.hpp>
#include "test_common.hpp"
#include "impl/context/metal_context.hpp"
#include <tt-umd/types/xy_pair.hpp>
#include <llrt/tt_cluster.hpp>
#include "impl/program/program_impl.hpp"

using namespace tt;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_stress_noc_mcast_ns {

const uint32_t DEFAULT_SECONDS = 10;
const uint32_t DEFAULT_TARGET_WIDTH = 1;
const uint32_t DEFAULT_TARGET_HEIGHT = 1;
const uint32_t N_RANDS = 512;

// Disabled because this test can hang the NoC due to hardware issues.
TEST_F(UnitMeshFixture, DISABLED_StressNocMcast) {
    // Use default test parameters
    uint32_t time_secs = DEFAULT_SECONDS;
    uint32_t tlx = 0;
    uint32_t tly = 0;
    uint32_t width = DEFAULT_TARGET_WIDTH;
    uint32_t height = DEFAULT_TARGET_HEIGHT;
    uint32_t mcast_x = 0;
    uint32_t mcast_y = 0;
    uint32_t mcast_size = 16;
    uint32_t ucast_size = 8192;
    // Using ucast only mode for simplicity in gtest (mcast code removed)
    bool rnd_delay = false;
    bool rnd_coord = true;
    tt_metal::NOC noc = tt_metal::NOC::NOC_0;
    srand(0);

    CoreRange workers_logical({tlx, tly}, {tlx + width - 1, tly + height - 1});
    CoreCoord mcast_logical(mcast_x, mcast_y);
    CoreCoord tl_core = this->device().worker_core_from_logical_core({tlx, tly});

    CoreCoord mcast_end = this->device().worker_core_from_logical_core(workers_logical.end_coord);
    bool virtualization_enabled = tt::tt_metal::MetalContext::instance().hal().is_coordinate_virtualization_enabled();
    uint32_t num_dests = workers_logical.size();
    CoreCoord virtual_offset = virtualization_enabled
                                   ? this->device().worker_core_from_logical_core({0, 0})
                                   : CoreCoord(0, 0);  // In this case pass physical coordinates as runtime args

    const uint32_t l1_base_addr =
        static_cast<uint32_t>(this->device().allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1));

    const KernelSpecName UCAST{"ucast"};
    KernelSpec ucast_spec{
        .unique_id = UCAST,
        .source = "tests/tt_metal/tt_metal/test_kernels/stress_noc_mcast.cpp",
        .num_threads = 1,
        .compile_time_args =
            {{"mcaster", false},
             {"tlx", static_cast<uint32_t>(tl_core.x)},
             {"tly", static_cast<uint32_t>(tl_core.y)},
             {"mcast_end_x", static_cast<uint32_t>(mcast_end.x)},
             {"mcast_end_y", static_cast<uint32_t>(mcast_end.y)},
             {"num_dests", num_dests},
             {"time_secs", time_secs},
             {"ucast_size", ucast_size},
             {"mcast_size", mcast_size},
             {"virtual_grid_offset_x", static_cast<uint32_t>(virtual_offset.x)},
             {"virtual_grid_offset_y", static_cast<uint32_t>(virtual_offset.y)},
             {"nrands", N_RANDS},
             {"enable_rnd_delay", rnd_delay},
             {"ucast_l1_addr", l1_base_addr},
             {"mcast_l1_addr", l1_base_addr}},
        // N_RANDS bytes of random data per core, passed as N_RANDS / 4 words.
        .runtime_arg_schema =
            {.runtime_array_args = {{.name = "rnds", .size = static_cast<uint32_t>(N_RANDS / sizeof(uint32_t))}}},
        // Wormhole/Blackhole processor and noc; Quasar ignores config_1xx.
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_0,
                        .noc = noc,
                    },
            },
    };

    WorkUnitSpec wu{.name = "workers", .kernels = {UCAST}, .target_nodes = workers_logical};
    ProgramSpec spec{
        .name = "stress_noc_mcast",
        .kernels = {ucast_spec},
        .work_units = {wu},
    };
    tt_metal::Program program = Program(this->device(), spec);

    ProgramRunArgs::KernelRunArgs ucast_run_args{.kernel = UCAST};
    for (CoreCoord coord : workers_logical) {
        std::vector<uint32_t> runtime_args;
        // Not particularly random since all cores are getting the same data
        // N_RANDS in bytes
        CoreCoord grid_size = this->device().logical_grid_size();
        for (int i = 0; i < N_RANDS / sizeof(uint32_t); i++) {
            uint32_t rnd = 0;
            for (int j = 0; j < sizeof(uint32_t); j++) {
                uint32_t x = rand() % grid_size.x;
                uint32_t y = rand() % grid_size.y;
                if (!virtualization_enabled) {
                    CoreCoord physical_coord = this->device().worker_core_from_logical_core(CoreCoord(x, y));
                    x = physical_coord.x;
                    y = physical_coord.y;
                }
                rnd = (rnd << 8) | (y << 4) | x;
            }
            runtime_args.push_back(rnd);
        }
        ucast_run_args.runtime_array_arg_values["rnds"][coord] = ArrayArgValue(runtime_args);
    }
    ProgramRunArgs params;
    params.kernel_run_args = {ucast_run_args};
    program.set_program_run_args(params);

    log_info(LogTest, "Unicast grid: {}, writing {} bytes per xfer", workers_logical.str(), ucast_size);

    if (rnd_coord) {
        log_info(tt::LogTest, "Randomizing ucast noc write destinations");
    } else {
        log_info(tt::LogTest, "Non-random ucast noc write destinations TBD");
    }

    log_info(tt::LogTest, "Using NOC {}", (noc == tt_metal::NOC::NOC_0) ? 0 : 1);

    if (rnd_delay) {
        log_info(tt::LogTest, "Randomizing delay");
    }
    log_info(LogTest, "Running for {} seconds", time_secs);

    LaunchProgram(this->device(), std::move(program));
}

}  // namespace test_stress_noc_mcast_ns
