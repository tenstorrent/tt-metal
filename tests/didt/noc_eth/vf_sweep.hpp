// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <tt-umd/types/cluster_descriptor_types.hpp>

#include "aiclk_control.hpp"

// C++ twin of OpTestBase's VF sweep (tt_py_test_utils_common/op_test_base.py) for the C++ NOC test: one step per
// (AICLK, VDD offset) point, sweep_iterations passes each, the forces through AiclkController, ND counted per step and
// device, and the summary the didt runner reads (tests/didt/runner/checks.py sweep_points, sweep_last_step). Its lines
// are OpTestBase's, byte for byte, for a test that takes each point's reference from its first run there
// (reference_from_loop) and judges every output on its own, as the NOC test does. It has no ND core attribution (the
// NOC test has no core map), so no "failing cores".
//
// The pass loop, where OpTestBase._run_op_test runs the sweep:
//
//   std::optional<didt::VfSweep> sweep;
//   if (!args.vf_sweep_freqs.empty()) {  // right before the loop, where run_op_test starts it; forces nothing yet
//       sweep.emplace(didt::VfSweepConfig{
//           args.vf_sweep_freqs, args.sweep_iterations, didt::vdd_offsets_mv(args.enable_vdd_offsets),
//           args.vf_sweep_devices, device_ids, interval});
//   }
//   const int64_t loop_count = sweep ? sweep->loop_count() : args.workload_iterations;
//   for (int64_t i = 0; i < loop_count; i++) {
//       if (sweep && i % sweep->sweep_iterations() == 0) {
//           sweep->start_step(i);  // every chip idle (OpTestBase synchronizes the devices first)
//       }
//       ... launch pass i and wait for every chip ...
//       if (didt::is_check_pass(i, interval, loop_count, sweep ? sweep->sweep_iterations() : 0)) {
//           ... judge each device; the check's lines end in sweep->at_point() ...
//           if (sweep) {
//               sweep->record_check(failed);  // failed[o]: device_ids[o] counted as ND at this check
//           }
//       }
//   }
//   if (sweep) {
//       sweep->finish();  // after the last pass's wait, before the ND report
//   }
//   didt::log_nd_report(device_ids, checks, nd_checks);
//   if (sweep) {
//       sweep->release();  // or let the destructor do it, as it does on any exception
//   }
//
// A path that ends the process with _exit() (a wedged chip) skips the destructor, so it calls release() first, as the
// Python NOC test calls stop_vf_sweep(): the forces would otherwise hold until the boards are reset. release() takes
// the lock every other method holds while it runs, so it may run on another thread while the main thread is blocked
// outside this class (in a launch). A chip that no longer answers makes it slow (each ARC message waits up to 1 s), so
// that path bounds its wait, as the Python test does (RELEASE_S), on a thread it can leave behind: std::async's future
// would block in its destructor.
namespace tt::tt_metal::didt {

// tests/didt/conftest.py VDD_OFFSETS_MV: {0, 25, 50} mV over the firmware's VCORE with --enable-vdd-offsets, else {0}.
std::vector<int64_t> vdd_offsets_mv(bool enable_vdd_offsets);

struct VfSweepConfig {
    std::vector<uint32_t> freqs_mhz;      // --didt-vf-sweep: the clocks to force, in this order; not empty
    int64_t sweep_iterations = 0;         // --sweep-iterations: passes at each (clock, VDD offset) point
    std::vector<int64_t> vdd_offsets_mv;  // mV over the firmware's VCORE, in this order at each clock; empty: {0}
    std::vector<ChipId> forced_devices;   // --vf-sweep-devices; empty: every device
    std::vector<ChipId> device_ids;       // every device the passes run on, in the order record_check() takes them
    int64_t check_interval = 0;           // the determinism check interval the pass loop uses
};

struct SweepPoint {
    uint32_t mhz = 0;
    int64_t offset_mv = 0;
};

class VfSweep {
public:
    // OpTestBase.__init__'s VF checks (std::invalid_argument), then run_op_test's start: the AiclkController on the
    // forced devices, the "VF sweep on ..." line and every clock checked against every forced device's fmax.
    explicit VfSweep(VfSweepConfig config);
    ~VfSweep();  // release()

    VfSweep(const VfSweep&) = delete;
    VfSweep& operator=(const VfSweep&) = delete;
    VfSweep(VfSweep&&) = delete;
    VfSweep& operator=(VfSweep&&) = delete;

    int64_t loop_count() const { return loop_count_; }  // passes in all: points x sweep_iterations
    int64_t sweep_iterations() const { return sweep_iterations_; }

    // Before pass i, the first of a step (i % sweep_iterations() == 0), with every chip idle: closes the previous
    // step's telemetry, forces this step's clock and VDD, logs "VF sweep: step k/N (iterations a-b): ..." and starts
    // sampling the step's telemetry.
    void start_step(int64_t i);

    // One determinism check in the current step: failed[o] when device_ids[o] counted as ND at it (its output failed
    // its own check or differed from its reference). Every check counts, the reference run's too.
    void record_check(const std::vector<bool>& failed);

    // " (VF sweep AICLK <mhz> MHz, VDD +<offset> mV)" for the current step, which ends the pass loop's check lines;
    // "" before the first step.
    std::string at_point() const;

    // After the last pass's wait: stops the last step's sampling and logs the summary.
    void finish();

    // OpTestBase.stop_vf_sweep, once: the summary of the steps that ran if finish() did not log it ("VF sweep stopped
    // early"), then the release of AICLK and VDD on the forced devices and its line. Never throws.
    void release() noexcept;

    // For the NOC test's wedged-chip line: whether release() has run, and the step started last (k of num_steps()).
    bool released() const;
    size_t num_steps() const { return points_.size(); }
    size_t steps_started() const;
    std::optional<SweepPoint> current_point() const;

private:
    struct Step {
        SweepPoint point;
        int64_t checks = 0;
        std::vector<int64_t> nd;                      // failed checks per device, in device_ids order
        std::vector<std::optional<int64_t>> vcore;    // VCORE set per device, in device_ids order; nullopt: not forced
        std::optional<DeviceMap<StepTelemetry>> tel;  // telemetry during the step, per forced device

        const StepTelemetry* telemetry(ChipId device_id) const;
    };

    void log_sweep_summary(const ThermTrips& therm_trips) const;
    std::vector<std::string> sweep_result_lines() const;

    std::vector<uint32_t> freqs_;
    int64_t sweep_iterations_;
    std::vector<int64_t> offsets_;
    std::vector<ChipId> device_ids_;
    std::vector<ChipId> vf_devices_;  // forced, as given (OpTestBase.vf_devices)
    int64_t check_interval_;
    std::vector<SweepPoint> points_;  // every clock, then every offset within it (OpTestBase.vf_steps)
    int64_t loop_count_ = 0;

    mutable std::mutex mutex_;                // held through every call below, release() included
    std::unique_ptr<AiclkController> clock_;  // until release()
    std::vector<Step> steps_;
    bool summary_logged_ = false;
    DeviceMap<uint32_t> base_vcore_;  // the firmware's VCORE per forced device at the current clock
};

}  // namespace tt::tt_metal::didt
