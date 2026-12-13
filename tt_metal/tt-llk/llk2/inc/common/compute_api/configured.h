// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Configured state between calls (spec draft A1). A kernel opts in for its whole body by defining
//   #define LLK2_KEEP_CONFIGURED 1
// before any LLK 2.0 header. Then an op whose thread still holds the configuration of the op's plan (the last
// configure on that thread was for the same plan) runs without configuring: its unpack, math and pack halves each
// decide on their own thread. Results are the same; only repeated configures (their writes and their waits for the
// unit to idle) are left out. Default (0): every call configures, as before.
//
//   llk::forget_configured_state()   after code outside LLK 2.0 wrote Tensix config on this thread (e.g. a 1.0
//                                    call): the next op configures in full. Every thread may call it.

#include "llk_lib/configured.h"

namespace llk
{

inline __attribute__((always_inline)) void forget_configured_state()
{
    llk_lib::configured::forget();
}

} // namespace llk
