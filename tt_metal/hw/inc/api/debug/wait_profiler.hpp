// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// No-op stub of the wait profiler API (originally from an unpublished local
// tt-metal branch, llk-qwen-opt @ bc107011). The original wait accounting is
// opt-in (TT_METAL_PROFILE_PERF_COUNTERS=4096) and inactive by default, so this
// stub reproduces the default build. Never enable that mode with this stub.

#pragma once

namespace wait_prof {
enum WaitKind : unsigned {
    CB_WAIT = 0,
    CB_RESERVE = 1,
    SEM_WAIT = 2,
    NOC_READ = 3,
    NOC_WRITE = 4,
};
}  // namespace wait_prof

#define WAIT_PROF_SCOPE(x) ((void)(x))
