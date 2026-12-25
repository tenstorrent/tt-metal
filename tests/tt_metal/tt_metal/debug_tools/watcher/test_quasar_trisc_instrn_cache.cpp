// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <memory>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "debug_tools_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/slow_dispatch.hpp"
#include "llrt/hal.hpp"
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"

using namespace tt;
using namespace tt::tt_metal;

namespace {

// Runs quasar_trisc_csr_cfg.cpp on every TRISC of logical core (0,0) and checks CSR_CFG bit 18 (cache off) in what
// each reports: set, or clear when the run enables gathering (TT_METAL_ENABLE_GATHERING=1).
void check_trisc_instrn_cache_off(
    MeshWatcherFixture* f, const std::shared_ptr<distributed::MeshDevice>& d, bool load_replay_at_runtime) {
    constexpr uint32_t kNumNeos = 4;
    constexpr uint32_t kTriscsPerNeo = 4;
    constexpr uint32_t kNotWritten = 0xdeadbeef;
    constexpr uint32_t kCacheDisableBit = 18;
    const CoreCoord core{0, 0};
    const NodeCoord node{core};
    const KernelSpecName kernel{"csr_cfg"};
    const uint32_t scratch = d->allocator()->get_base_allocator_addr(HalMemType::L1);

    std::vector<uint32_t> csr_cfg(kNumNeos * kTriscsPerNeo, kNotWritten);
    slow_dispatch::WriteToL1(*d, core, scratch, csr_cfg);

    ProgramSpec program_spec{
        .name = "quasar_trisc_csr_cfg",
        .kernels = {KernelSpec{
            .unique_id = kernel,
            .source = "tests/tt_metal/tt_metal/test_kernels/misc/quasar_trisc_csr_cfg.cpp",
            .num_threads = kNumNeos,
            .compiler_options =
                {.defines = load_replay_at_runtime
                                ? KernelSpec::CompilerOptions::Defines{{"LOAD_REPLAY_AT_RUNTIME", "1"}}
                                : KernelSpec::CompilerOptions::Defines{}},
            .runtime_arg_schema = {.runtime_arg_names = {"scratch"}},
            .hw_config = ComputeHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {kernel}, .target_nodes = node}},
    };
    Program program(*d, program_spec);
    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = kernel,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"scratch", scratch}}),
    }};
    program.set_program_run_args(params);

    distributed::MeshWorkload workload;
    const distributed::MeshCoordinate zero_coord(0, 0);
    workload.add_program(distributed::MeshCoordinateRange(zero_coord, zero_coord), std::move(program));
    f->RunProgram(d, workload);

    slow_dispatch::ReadFromL1(*d, core, scratch, csr_cfg.size() * sizeof(uint32_t), csr_cfg);
    const uint32_t expected_disable = MetalContext::instance().rtoptions().get_gathering_enabled() ? 0u : 1u;
    for (uint32_t i = 0; i < csr_cfg.size(); i++) {
        ASSERT_NE(csr_cfg[i], kNotWritten) << "neo " << i / kTriscsPerNeo << " trisc " << i % kTriscsPerNeo;
        EXPECT_EQ((csr_cfg[i] >> kCacheDisableBit) & 1u, expected_disable)
            << "neo " << i / kTriscsPerNeo << " trisc " << i % kTriscsPerNeo << " CSR_CFG 0x" << std::hex << csr_cfg[i];
    }
}

}  // namespace

// AIHWE-8776: the TRISC instruction cache can store a stale bundle after a dropped write and then gives Tensix the
// wrong instruction; CSR_CFG bit 18 turns the cache off.
// Checks that every TRISC kernel starts with the cache off.
TEST_F(MeshWatcherFixture, QuasarTriscInstrnCacheOffInKernelAihwe8776) {
    if (MetalContext::instance().hal().get_arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only workaround";
    }
    this->RunTestOnDevice(
        [](MeshWatcherFixture* f, const std::shared_ptr<distributed::MeshDevice>& d) {
            check_trisc_instrn_cache_off(f, d, /*load_replay_at_runtime=*/false);
        },
        this->devices_[0]);
}

// AIHWE-8776, as above. Checks that the cache is still off after a kernel loads a replay buffer with a run-time
// length, which turns the cache off for the load.
TEST_F(MeshWatcherFixture, QuasarTriscInstrnCacheOffAfterRuntimeReplayLoadAihwe8776) {
    if (MetalContext::instance().hal().get_arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only workaround";
    }
    this->RunTestOnDevice(
        [](MeshWatcherFixture* f, const std::shared_ptr<distributed::MeshDevice>& d) {
            check_trisc_instrn_cache_off(f, d, /*load_replay_at_runtime=*/true);
        },
        this->devices_[0]);
}
