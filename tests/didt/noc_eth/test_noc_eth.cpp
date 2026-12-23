// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOC data integrity from Ethernet sources: the C++ twin of tests/didt/test_noc_integrity.py for the cases
// from_eth_unicast (every transaction type at burst 1, then at burst 8) and from_eth_multicast (one at a time, then
// back to back), run by the didt runner as gtest steps. Same device kernel
// (tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp), same NOC_TEST_* settings and the same log
// lines as the Python test, whose docstring describes the screen: both cases run two rounds, so their failure, timeout
// and wedged-chip lines name the round, and their link reports add "burst N only" or "back to back only" when every
// failing pair failed in one. One deliberate difference: when chips do not finish a launch, every one of them is named
// before the process exits (the Python test names the first such chip).

#include <gtest/gtest.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "didt_args.hpp"
#include "didt_report.hpp"
#include "multi_device_fixture.hpp"
#include "noc_run.hpp"
#include "vf_sweep.hpp"

namespace tt::tt_metal {

// One mesh over the whole system mesh (8x4 on a Galaxy), opened as the Python test's mesh_device fixture opens it
class NocFromEth : public MeshDeviceFixtureBase {
protected:
    NocFromEth() : MeshDeviceFixtureBase(Config{.arch = tt::ARCH::BLACKHOLE, .allow_slow_dispatch = true}) {}

    void SetUp() override {
        didt::plain_log_lines();  // before the mesh opens, so every line of the run ends as the Python test's
        const char* slow_dispatch = std::getenv("TT_METAL_SLOW_DISPATCH_MODE");
        if (slow_dispatch == nullptr || std::string_view(slow_dispatch) != "1") {
            GTEST_SKIP() << "Ethernet sources need TT_METAL_SLOW_DISPATCH_MODE=1 (kernels on active Ethernet cores)";
        }
        MeshDeviceFixtureBase::SetUp();
    }

    void run(noc_eth::Case test_case);
};

// OpTestBase.run_op_test as the NOC test runs it: every pass judges itself, the records are held until a check reads
// them, and the last pass is a check too. With --didt-vf-sweep, every (AICLK, VDD offset) point runs sweep_iterations
// passes, takes its own reference and ends with a check.
void NocFromEth::run(noc_eth::Case test_case) {
    const didt::DidtArgs args = didt::parse_didt_args(didt::command_line_args());
    // test_noc_integrity.py checks every pass when no interval is given
    const int64_t interval = args.determinism_check_interval > 0 ? args.determinism_check_interval : 1;
    noc_eth::NocRun test(mesh_device_, test_case);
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
            sweep->release();  // OpTestBase's stop_vf_sweep, then the NOC test's link report, also when a pass fails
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

TEST_F(NocFromEth, Unicast) { run(noc_eth::Case::UNICAST); }

TEST_F(NocFromEth, Multicast) { run(noc_eth::Case::MULTICAST); }

}  // namespace tt::tt_metal
