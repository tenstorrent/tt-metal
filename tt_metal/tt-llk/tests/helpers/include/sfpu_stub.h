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
    // because every zone boundary is a four-thread rendezvous.
#ifdef LLK_PERF_HW_STARTUP_ZONE
    // A kernel that times its hw startup defines LLK_PERF_HW_STARTUP_ZONE before including this header. The SFPU thread
    // has no startup work here, so its zone is empty; it is there because the report pairs every zone across the threads.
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
}

#endif
