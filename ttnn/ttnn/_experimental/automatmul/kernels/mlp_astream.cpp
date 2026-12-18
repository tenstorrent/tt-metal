// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// Fused MLP (_mlp.py), activation + output: astream_out.cpp for phase A (x -> every strip core; its SwiGLU output tiles
// -> the hidden tensor, L1 interleaved), the hidden barrier, then astream_out.cpp for phase B (hidden -> every strip core;
// the down output -> the call's output). AMMB_OUT_WVC (define): phase B's astream_out with AMM_OUT_WVC (its DRAM
// output written on NoC1 with banks 4-7 on VC 3, as program5).
// Hidden barrier: every phase-A writer, once its hidden writes are acknowledged, increments semaphore AMM_MLP_SEMH on
// each phase-B activation sender (list in runtime args AMM_RT_X: [S, sender xy x 4]); a sender starts reading the hidden
// once all AMM_MLP_NW writers have counted. The phase-B weight stream (mlp_wstream.cpp) runs ahead meanwhile.
// compile args: phase A's (AMM_CT_B of them), then phase B's; runtime args: phase A's, B's from AMM_RT_B, then AMM_RT_X.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "amm_phase.h"
#ifdef AMM_RD1
#include "amm_rd1.h"  // FAB: at global scope (astream_out.cpp includes it inside pa / pb: #pragma once)
#endif

#pragma push_macro("kernel_main")  // a launcher wrapper may already rename kernel_main
#undef kernel_main
#define kernel_main run
#define AMM_CT_OFF 0
#define AMM_RT_OFF 0
#ifdef AMMA_OUT_PAIR
#define AMM_OUT_PAIR AMMA_OUT_PAIR
#endif
namespace pa {
AMM_PHASE_ARGS
#include "astream_out.cpp"
}  // namespace pa
#undef AMM_OUT_PAIR
#undef AMM_OCOL
#undef AMM_WVC
#undef AMM_CT_OFF
#undef AMM_RT_OFF
#define AMM_CT_OFF AMM_CT_B
#define AMM_RT_OFF AMM_RT_B
#ifdef AMMB_XZONE
#define AMM_XZONE 1
#endif
// BSM3: phase B's DRAM output writes split over two VCs like program5's (astream_out.cpp AMM_OUT_WVC: banks 4-7 on
// static VC 3 when written on NoC1); phase-local, so phase A's hidden (L1) writes keep NOC_UNICAST_WRITE_VC
#ifdef AMMB_OUT_WVC
#define AMM_OUT_WVC 1
#endif
#ifdef AMMB_OUT_POSTED
#define AMM_OUT_POSTED 1
#endif
#ifdef AMMB_FENCE_EARLY
#define AMM_FENCE_EARLY 1
#endif
namespace pb {
AMM_PHASE_ARGS
#include "astream_out.cpp"
}  // namespace pb
#undef AMM_OUT_WVC
#undef AMM_OUT_POSTED
#undef AMM_FENCE_EARLY
#undef AMM_WVC
#undef AMM_XZONE
#undef kernel_main
#pragma pop_macro("kernel_main")
#undef get_arg_val  // back to tt-metal's for whatever follows (e.g. a launcher's wrapper)
#undef get_compile_time_arg_val
#define get_compile_time_arg_val(arg_idx) get_ct_arg<arg_idx>()

#include "amm_icpf.h"  // ICACHE: the kernel-scoped I$ prefetcher experiment (off unless AMM_IC_PREFETCH)
void kernel_main() {
    AMM_IC_PREFETCH_SCOPE;
    pa::run();
    const uint32_t sem_h = get_semaphore(AMM_MLP_SEMH);
    if (get_arg_val<uint32_t>(0) != 0) {  // a phase-A member: its hidden tiles are written
        DeviceZoneScopedN("H_SIGNAL");
        noc_async_write_barrier();
        const uint32_t S = get_arg_val<uint32_t>(AMM_RT_X);
        for (uint32_t i = 0; i < S; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(AMM_RT_X + 1 + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, sem_h), 1);
        }
        noc_async_atomic_barrier();
    }
    if (get_arg_val<uint32_t>(AMM_RT_B) != 0 && get_arg_val<uint32_t>(AMM_RT_B + 8) < get_arg_val<uint32_t>(AMM_RT_B + 7)) {
        DeviceZoneScopedN("H_WAIT");  // a phase-B sender: wait for the whole hidden
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_h), AMM_MLP_NW);
    }
    pb::run();
}
