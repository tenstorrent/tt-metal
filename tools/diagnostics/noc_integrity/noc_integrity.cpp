// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOC data integrity screens: finds NOC paths that corrupt data or hang, and names the chip, source, destination and
// NOC affected. Five cases, named for who sends, unicast or multicast, each a gtest the didt runner launches as a step
// (tests/didt/runner_configs, nd:noc-from-*):
//   NocIntegrity.FromEthUnicast       every Ethernet core to every Tensix core, Ethernet L1, DRAM bank and endpoint
//   NocIntegrity.FromTensixUnicast    every Tensix core: 20 cover senders to every destination, the others to the
//                                     Ethernet cores and the next core in their row (NOC_TEST_EVERY_TENSIX=1: all to
//                                     all)
//   NocIntegrity.FromTensixMulticast  hop chains, row, column and band sweeps, and the corners' fan-outs
//   NocIntegrity.FromEthMulticast     every Ethernet core to the whole Tensix grid
//   NocIntegrity.FromHostMulticast    the host through each chip's PCIe tile, as firmware load does
// The unicast cases run every transaction type at burst 1, then at burst 8; the kernel multicast cases one at a time,
// then back to back. Device kernel: tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp. Settings:
// NOC_TEST_* (noc_plan.cpp read_settings). The lines the runner parses (Chip map, ND summary, NOC link report, the
// timeout and wedged-chip lines) are its parsers' input: change them together (tests/didt/runner/CLAUDE.md).
//
// On the DIDT harness, as OpTestBase runs a pytest screen: --didt-workload-iterations, --determinism-check-interval and
// the V/F sweep (--didt-vf-sweep, --sweep-iterations, --enable-vdd-offsets, --vf-sweep-devices). Each pass is judged on
// its own (status and mismatch counts in every record), and every pass is judged: the records of every launch are held
// until a check reads them, and the last pass of each sweep point and of the run is a check too. When chips do not
// finish a launch, every one of them is named, then the process exits with code 3 without closing the mesh.
//
// For example (one command):
//   TT_METAL_SLOW_DISPATCH_MODE=1 ./build/tools/diagnostics/noc_integrity/noc_integrity
//     --gtest_filter=NocIntegrity.FromTensixUnicast --didt-workload-iterations=20 --determinism-check-interval=5

#include <gtest/gtest.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "didt_args.hpp"
#include "didt_report.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "noc_run.hpp"
#include "vf_sweep.hpp"

namespace tt::tt_metal {

// One mesh over the whole system mesh (8x4 on a Galaxy), opened when a case starts and closed after it
class NocIntegrity : public ::testing::Test {
protected:
    void SetUp() override { didt::plain_log_lines(); }  // before the mesh opens: every line ends as the runner reads it

    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            mesh_device_.reset();
        }
    }

    void run(noc_integrity::Case test_case);

    std::shared_ptr<distributed::MeshDevice> mesh_device_;
};

// OpTestBase.run_op_test as the NOC screens run it: every pass judges itself, the records are held until a check reads
// them, and the last pass is a check too. With --didt-vf-sweep, every (AICLK, VDD offset) point runs sweep_iterations
// passes, takes its own reference and ends with a check.
void NocIntegrity::run(noc_integrity::Case test_case) {
    using noc_integrity::Case;
    const char* slow_dispatch = std::getenv("TT_METAL_SLOW_DISPATCH_MODE");
    const bool slow = slow_dispatch != nullptr && std::string_view(slow_dispatch) == "1";
    if (!slow && noc_integrity::is_eth(test_case)) {
        GTEST_SKIP() << "Ethernet sources need TT_METAL_SLOW_DISPATCH_MODE=1 (kernels on active Ethernet cores)";
    }
    if (!slow && test_case == Case::FROM_TENSIX_MULTICAST) {
        GTEST_SKIP() << "Multicast needs TT_METAL_SLOW_DISPATCH_MODE=1: fast dispatch multicasts on VC 5 itself";
    }
    const tt::ARCH arch = MetalContext::instance().get_cluster().arch();
    if (arch != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "The NOC integrity screens run on Blackhole only";
    }
    mesh_device_ = distributed::MeshDevice::create(
        distributed::MeshDeviceConfig(MetalContext::instance().get_system_mesh().shape()));

    const didt::DidtArgs args = didt::parse_didt_args(didt::command_line_args());
    // Every pass is checked when no interval is given
    const int64_t interval = args.determinism_check_interval > 0 ? args.determinism_check_interval : 1;
    noc_integrity::NocRun test(mesh_device_, test_case);
    didt::DeterminismChecks checks(test.device_ids());
    std::optional<didt::VfSweep> sweep;
    if (!args.vf_sweep_freqs.empty()) {
        std::vector<ChipId> forced(args.vf_sweep_devices.begin(), args.vf_sweep_devices.end());
        sweep.emplace(didt::VfSweepConfig{
            args.vf_sweep_freqs,
            args.sweep_iterations,
            didt::vdd_offsets_mv(args.enable_vdd_offsets),
            forced,
            test.device_ids(),
            interval});
        test.set_vf_sweep(&*sweep);
    }
    const int64_t loop_count = sweep ? sweep->loop_count() : args.workload_iterations;
    const int64_t sweep_iterations = sweep ? sweep->sweep_iterations() : 0;
    try {
        log_debug(tt::LogTest, "Starting iterations");
        for (int64_t i = 0; i < loop_count; i++) {
            if (sweep && i % sweep_iterations == 0) {
                sweep->start_step(i);  // the chips are idle: every pass ends synchronized
                checks.reset_references();
            }
            test.run_pass();
            test.synchronize();
            if (didt::is_check_pass(i, interval, loop_count, sweep_iterations)) {
                const std::vector<std::vector<uint32_t>> outputs = test.read_outputs();
                const std::vector<bool> failed =
                    checks.check(i, outputs, test.output_failures(outputs), sweep ? sweep->at_point() : "");
                if (sweep) {
                    sweep->record_check(failed);
                }
            }
            log_debug(tt::LogTest, "Iteration = {}, done!", i);
        }
        if (sweep) {
            sweep->finish();
        }
        didt::log_nd_report(test.device_ids(), checks.checks(), checks.nd_checks());
    } catch (...) {
        if (sweep) {
            sweep->release();  // OpTestBase's stop_vf_sweep, then the link report, also when a pass fails
        }
        test.log_link_report();
        throw;
    }
    if (sweep) {
        sweep->release();
    }
    test.log_link_report();

    std::vector<std::string> failing;
    for (const auto& [device, n] : checks.nd_checks()) {
        if (n > 0) {
            failing.push_back(didt::chip_name(device));
        }
    }
    if (!failing.empty()) {
        const std::string message = fmt::format(
            "{} of {} devices non-deterministic: {}",
            failing.size(),
            test.device_ids().size(),
            fmt::join(failing, ", "));
        // Without a source location the failure's first line is this message, which the didt runner reports
        GTEST_MESSAGE_AT_(nullptr, -1, message.c_str(), ::testing::TestPartResult::kNonFatalFailure);
    }
}

TEST_F(NocIntegrity, FromEthUnicast) { run(noc_integrity::Case::FROM_ETH_UNICAST); }

TEST_F(NocIntegrity, FromTensixUnicast) { run(noc_integrity::Case::FROM_TENSIX_UNICAST); }

TEST_F(NocIntegrity, FromTensixMulticast) { run(noc_integrity::Case::FROM_TENSIX_MULTICAST); }

TEST_F(NocIntegrity, FromEthMulticast) { run(noc_integrity::Case::FROM_ETH_MULTICAST); }

TEST_F(NocIntegrity, FromHostMulticast) { run(noc_integrity::Case::FROM_HOST_MULTICAST); }

}  // namespace tt::tt_metal
