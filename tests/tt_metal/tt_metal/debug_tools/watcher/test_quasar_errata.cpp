// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Checks that keep software out of Quasar hardware errata: each test runs the permitted input, then the input the
// check must stop, and expects the check's failure (a watcher assert, or a host watcher exception).

#include <gtest/gtest.h>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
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
#include <tt-logger/tt-logger.hpp>

using namespace tt;
using namespace tt::tt_metal;

namespace CMAKE_UNIQUE_NAMESPACE {

constexpr auto kErrataKernel = "tests/tt_metal/tt_metal/test_kernels/misc/watcher_quasar_errata.cpp";

bool is_quasar() { return MetalContext::instance().hal().get_arch() == tt::ARCH::QUASAR; }

// ttsim implements neither the simple command buffer's inline-write issue nor tt.rocc.nop (which the compiler puts
// for AIHWE-6506, see overlay::rocc_nop()), so those permitted inputs cannot run there.
bool on_ttsim() {
    return MetalContext::instance().rtoptions().get_simulator_path().filename().string().starts_with("libttsim");
}

// Runs watcher_quasar_errata.cpp built with `errata_define` on logical core (0,0): first with trip = 0, which must
// complete (unless run_permitted is false), then with trip = 1, which must trip a watcher assert (unless run_trip is
// false).
void run_errata_check(
    MeshWatcherFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::string& errata_define,
    bool run_permitted = true,
    bool run_trip = true) {
    const NodeCoord node{CoreCoord{0, 0}};
    const KernelSpecName kernel{"errata"};
    const uint32_t scratch = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);

    KernelSpec spec{
        .unique_id = kernel,
        .source = kErrataKernel,
        .num_threads = 1,
        .compiler_options = {.defines = {{errata_define, "1"}}},
        .runtime_arg_schema = {.runtime_arg_names = {"trip", "scratch"}},
        .hw_config = DataMovementHardwareConfig{},
    };
    ProgramSpec program_spec{
        .name = "watcher_quasar_errata",
        .kernels = {spec},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {kernel}, .target_nodes = node}},
    };
    auto set_args = [&](Program& program, uint32_t trip) {
        ProgramRunArgs params;
        params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = kernel,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"trip", trip}, {"scratch", scratch}}),
        }};
        program.set_program_run_args(params);
    };

    distributed::MeshWorkload workload;
    const distributed::MeshCoordinate zero_coord(0, 0);
    const distributed::MeshCoordinateRange device_range(zero_coord, zero_coord);
    Program program(*mesh_device, program_spec);
    set_args(program, 0);
    workload.add_program(device_range, std::move(program));
    if (run_permitted) {
        fixture->RunProgram(mesh_device, workload, true);
        EXPECT_TRUE(MetalContext::instance().watcher_server()->exception_message().empty())
            << "permitted input tripped the check: " << MetalContext::instance().watcher_server()->exception_message();
    } else {
        log_info(tt::LogTest, "{}: permitted input not run on this target", errata_define);
    }

    if (!run_trip) {
        return;
    }
    set_args(workload.get_programs().at(device_range), 1);
    fixture->RunProgramExpectingWatcherError(mesh_device, workload);

    std::string exception;
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(10)) {
        exception = MetalContext::instance().watcher_server()->exception_message();
        if (!exception.empty()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    EXPECT_NE(exception.find("tripped an assert"), std::string::npos)
        << "expected a watcher assert for " << errata_define << ", got: '" << exception << "'";
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

using namespace CMAKE_UNIQUE_NAMESPACE;

// AIHWE-6388: a byte-enabled write bypasses the security fence, which checks 64 B of the 256 B it can touch.
// Checks that a full-width inline write completes and a byte-enabled one trips a watcher assert.
TEST_F(MeshWatcherFixture, QuasarWatcherInlineWriteByteEnableAihwe6388) {
    if (!is_quasar()) {
        GTEST_SKIP() << "Quasar-only check";
    }
    this->RunTestOnDevice(
        [](MeshWatcherFixture* f, std::shared_ptr<distributed::MeshDevice> d) {
            run_errata_check(f, d, "ERRATA_AIHWE_6388_INLINE_WRITE_BYTE_ENABLE", !on_ttsim());
        },
        this->devices_[0]);
}

// AIHWE-4616, AIHWE-6502: a snooped write can be overwritten by a dirty L2 eviction, and one whose byte strobe does not
// start on a 16 B boundary gets the wrong TileLink size.
// Checks that a packet tag without snoop is accepted and one with snoop trips a watcher assert.
TEST_F(MeshWatcherFixture, QuasarWatcherSnoopPacketTagAihwe4616Aihwe6502) {
    if (!is_quasar()) {
        GTEST_SKIP() << "Quasar-only check";
    }
    this->RunTestOnDevice(
        [](MeshWatcherFixture* f, std::shared_ptr<distributed::MeshDevice> d) {
            run_errata_check(f, d, "ERRATA_AIHWE_4616_6502_SNOOP_TAG");
        },
        this->devices_[0]);
}

// AIHWE-6064: an addrgen register-file read at offset 0xC8 or above returns X, which hangs the core's TileLink
// crossbar.
// Checks that a read below the end of the register file completes and a read at its size trips a watcher assert.
TEST_F(MeshWatcherFixture, QuasarWatcherAddrgenRegRangeAihwe6064) {
    if (!is_quasar()) {
        GTEST_SKIP() << "Quasar-only check";
    }
    this->RunTestOnDevice(
        [](MeshWatcherFixture* f, std::shared_ptr<distributed::MeshDevice> d) {
            run_errata_check(f, d, "ERRATA_AIHWE_6064_ADDRGEN_REG_RANGE", !on_ttsim());
        },
        this->devices_[0]);
}
