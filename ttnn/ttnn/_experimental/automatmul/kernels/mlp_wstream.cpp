// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// Fused MLP (_mlp.py), weight stream: wstream.cpp for phase A (the paired gate | up strip), then at once wstream.cpp for
// phase B (the down strip, its own cb_in1 ring): B's first blocks land while the compute finishes A and the hidden
// activation is exchanged, so the DRAM channel does not idle across the program boundary of two separate calls.
// compile args: phase A's (AMM_CT_B of them), then phase B's; runtime args: phase A's (AMM_RT_B), then phase B's.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "amm_phase.h"

#pragma push_macro("kernel_main")  // a launcher wrapper may already rename kernel_main
#undef kernel_main
#define kernel_main run
#define AMM_CT_OFF 0
#define AMM_RT_OFF 0
namespace pa {
AMM_PHASE_ARGS
#include "wstream.cpp"
}  // namespace pa
#undef AMM_CT_OFF
#undef AMM_RT_OFF
#define AMM_CT_OFF AMM_CT_B
#define AMM_RT_OFF AMM_RT_B
namespace pb {
AMM_PHASE_ARGS
#include "wstream.cpp"
}  // namespace pb
#undef kernel_main
#pragma pop_macro("kernel_main")
#undef get_arg_val  // back to tt-metal's for whatever follows (e.g. a launcher's wrapper)
#undef get_compile_time_arg_val
#define get_compile_time_arg_val(arg_idx) get_ct_arg<arg_idx>()

void kernel_main() {
    pa::run();
    pb::run();
}
