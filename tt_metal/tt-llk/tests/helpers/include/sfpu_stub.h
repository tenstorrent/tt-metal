// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Stub for SFPU TRISC when test does not use the 4-TRISC SFPU pipeline.
// Include in Quasar test sources.

#pragma once

#ifdef LLK_TRISC_ISOLATE_SFPU

// build.h uses p_unpacr::UNP_A etc; bring ckernel namespace into scope
using namespace ckernel;

#include "counters.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
    (void)params;
    // Stub: SFPU TRISC not used in this test; trisc.cpp will signal completion. It still opens INIT and TILE_LOOP,
    // because every START_PERF_MEASURE zone is a four-thread rendezvous.
#ifdef LLK_PERF_HW_STARTUP_ZONE
    // A kernel that times its hw startup defines LLK_PERF_HW_STARTUP_ZONE before including this header. The SFPU thread
    // has no startup work here, so its zone is empty; it fills the SFPU column of the HW_STARTUP row with the zone's own cost.
    {
        ZONE_SCOPED("HW_STARTUP")
    }
#endif
    {
        START_PERF_MEASURE("INIT")
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
    }
#ifdef SFPU_STUB_UNINIT_ZONE
    // Opt-in for kernels with an UNINIT zone. UNINIT is a plain ZONE_SCOPED, not a rendezvous, but the
    // four-TRISC L1_TO_L1 stats need every marker paired on every thread.
    {
        ZONE_SCOPED("UNINIT")
    }
#endif
}

#endif
