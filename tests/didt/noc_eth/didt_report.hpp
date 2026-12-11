// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <tt-umd/types/cluster_descriptor_types.hpp>

// C++ twin of the OpTestBase pieces the didt runner reads (tt_py_test_utils_common/op_test_base.py): where each chip
// is, the check schedule, and the end-of-run ND report. The lines must stay byte-identical to OpTestBase's: the
// runner's parsers (tests/didt/runner/devices.py) read both.
namespace tt::tt_metal::didt {

// Drops the source location tt-logger appends to every line ("... (file.cpp:123)"), so a line ends as the Python
// test's does: the runner reads some of them to the end of the line. Every tt-logger logger shares the one sink, so
// this applies to the whole process.
void plain_log_lines();

// OpTestBase.chip_locations(): "UBB<tray> ASIC<n> /dev/tenstorrent/<N> <PCI BDF> board=0x<board id>" per chip of the
// cluster descriptor ("non-UBB" without a tray). Empty, after a warning, when the descriptor cannot be read.
const std::map<ChipId, std::string>& chip_locations();

// The NOC test's _chip: "chip <id> (UBB<tray> ASIC<n> /dev/tenstorrent/<N> <BDF>)", or "chip <id> (pci <N>)" without
// a location.
std::string chip_name(ChipId device_id);

// OpTestBase._run_op_test's schedule for a test that holds its results until a check reads them (holds_results):
// pass i (0-based) is a check at i % interval == 0, at the last pass of each VF sweep point (sweep_iterations > 0)
// and at the run's last pass, so every pass is judged, at the point it ran at.
bool is_check_pass(int64_t i, int64_t interval, int64_t loop_count, int64_t sweep_iterations);

// The end of OpTestBase._run_op_test with determinism checks, for a test without core mapping: "Chip map device N"
// for every device, "ND report: ...", "ND summary device N [...]" for each device with ND, then the per-device count
// lines. nd_checks: device -> checks it failed.
void log_nd_report(
    const std::vector<ChipId>& device_ids, int64_t num_checks, const std::map<ChipId, int64_t>& nd_checks);

// OpTestBase._run_op_test's determinism checks for a test that takes its references from the loop
// (reference_from_loop), with one activation, and judges each output itself (output_failures): a device's first check
// is its reference, a reference that failed its own check is retaken from the device's next passing output, and a
// check counts against a device whose output differs from its reference or failed its own check. Logs what OpTestBase
// logs at each check.
class DeterminismChecks {
public:
    explicit DeterminismChecks(std::vector<ChipId> device_ids);

    // One check after pass i (from 0): each device's output and whether it failed its own check, in device_ids order.
    // at ends the check's lines (VfSweep::at_point() during a VF sweep). Returns the devices it counts as ND.
    std::vector<bool> check(
        int64_t i,
        const std::vector<std::vector<uint32_t>>& outputs,
        const std::vector<bool>& bad,
        std::string_view at);
    // At each VF sweep step: every point takes its own references
    void reset_references();
    int64_t checks() const { return checks_; }
    // device -> checks it failed
    std::map<ChipId, int64_t> nd_checks() const;

private:
    std::vector<ChipId> device_ids_;
    std::vector<std::vector<uint32_t>> reference_;  // empty until the first check
    std::set<size_t> pending_;                      // devices whose reference failed its own check
    std::vector<int64_t> nd_;
    int64_t checks_ = 0;
};

}  // namespace tt::tt_metal::didt
