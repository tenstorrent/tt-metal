// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// Fused MLP (_mlp.py), compute: compute.cpp for phase A (gate | up with the SwiGLU epilogue: AMMA_* defines), then
// compute.cpp for phase B (down, plain: AMMB_* defines). Each phase runs its own hw startup for its CB formats.
// compile / runtime args: phase A's, then phase B's (bases AMM_CT_B / AMM_RT_B).
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"
#include "mm_fast.h"
// phase A's epilogue macros, visible to amm_act.h (included once, here, at global scope)
#ifdef AMMA_SWIGLU
#define AMM_SWIGLU AMMA_SWIGLU
#endif
#ifdef AMMA_ACT_HALF
#define AMM_ACT_HALF AMMA_ACT_HALF
#endif
#ifdef AMMA_ACT_ROWS
#define AMM_ACT_ROWS AMMA_ACT_ROWS
#endif
#ifdef AMMA_ACT_FAST
#define AMM_ACT_FAST AMMA_ACT_FAST
#endif
#if defined(AMM_SWIGLU)
#include "amm_act.h"
#endif
#include "amm_phase.h"

#pragma push_macro("kernel_main")  // a launcher wrapper may already rename kernel_main
#undef kernel_main
#define kernel_main run
#define AMM_CT_OFF 0
#define AMM_RT_OFF 0
namespace pa {
AMM_PHASE_ARGS
#include "compute.cpp"
}  // namespace pa
#undef AMM_CT_OFF
#undef AMM_RT_OFF
#undef AMM_SWIGLU
#undef AMM_OUT_STEP
#undef AMM_PACK_OUT
#undef AMM_RELU_ON
#undef AMM_RELU_OFF
#define AMM_CT_OFF AMM_CT_B
#define AMM_RT_OFF AMM_RT_B
namespace pb {
AMM_PHASE_ARGS
#include "compute.cpp"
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
