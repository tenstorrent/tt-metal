// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tt::tt_metal::didt {

// The DIDT options pytest gives OpTestBase tests (conftest.py), read from this gtest binary's command line instead:
// the didt runner passes a gtest step its opts the same way. "--opt=value" and "--opt value" both work.
struct DidtArgs {
    int64_t workload_iterations = 100000;     // --didt-workload-iterations, conftest's default
    int64_t determinism_check_interval = -1;  // --determinism-check-interval, -1 when not given
    std::vector<uint32_t> vf_sweep_freqs;     // --didt-vf-sweep[=MHz,...], bare: 800,1000,1200,1350; empty: no sweep
    int64_t sweep_iterations = 1000;          // --sweep-iterations, with --didt-vf-sweep
    bool enable_vdd_offsets = false;          // --enable-vdd-offsets: VDD 0, +25 and +50 mV over the firmware's VCORE
    std::vector<int> vf_sweep_devices;        // --vf-sweep-devices=a,b, with --didt-vf-sweep; empty: every device
};

// args: the command line without the program name. gtest's own flags are skipped; any other argument throws
// std::invalid_argument, as pytest rejects an unknown option.
DidtArgs parse_didt_args(const std::vector<std::string>& args);

// This process's command line without the program name, as gtest saw it before removing its own flags.
std::vector<std::string> command_line_args();

}  // namespace tt::tt_metal::didt
