// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <iostream>

namespace tt::tt_metal::triage_hang_apps {

// Call right before launching the workload that hangs. When test_triage.py starts a hang app on a simulator, it reads
// the device only after this line (its SIMULATOR_LAUNCH_MARKER: change the two together), and in attach mode whoever
// started the app waits for it. Until device init is done the Tensix tile is held in reset, and on the Quasar emulator
// a read of its debug registers never completes and stalls every later access, the app's own included.
inline void print_launch_marker() { std::cout << "[hang-app] launching the workload that hangs." << std::endl; }

}  // namespace tt::tt_metal::triage_hang_apps
