// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The hub core of a chip in the MLP layer program (fused/layer_mlp/program.py): the MoE piece's hub with the
// router (fused/moe/kernels/hub_router.cpp, included as it is: its kernel_main runs as a function here) between the
// layer's two cross-chip steps:
//
//   1. wait (bounded) for the layer input x in this core's x buffer: word W_X, counted by the root chip's sender
//      (fused/layer_common/transport.py); take the count off.
//   2. the MoE piece's hub: x to every core, router, union, meta page, release of the expert cores.
//      (HY4_HUB_EARLY: what of its start needs no x, the layer's bias out of the runtime arguments and its status
//      words, is done before step 1's wait: hub_router.cpp hy4_moe_hub_early)
//   3. wait (bounded) until the chip's partial output is complete in this core's output buffer: the piece's word
//      SEM_OUT has one count per working down core.
//   4. hand the partial on (hy4l::feed_reduce): to this chip's sender core, or into this chip's own reduce cores'
//      stage-1 landing when the chip heads its mesh row.
// A wait that runs out leaves its code in this core's status word and the kernel carries on with the next step, so
// the program ends and the chips downstream are not kept waiting for longer than their own bounds.
//
// Stamps (HY4L_TIMING): 0 start, 1 x arrived, 2 the expert cores released, 3 partial complete, 4 partial handed on.
//
// Runtime args: 0..5 hub_router.cpp's (0..2 hub.cpp's), then: the number of working down cores, the output buffer's
// address, then hy4l::feed_reduce's arguments. Compile-time args and defines: hub_router.cpp's, and HY4L_*.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

// HY4_MLP_GIVEN: the routing is given (the piece's hub.cpp, 3 runtime args): layer 0's dense FFN, whose slots are
// the same on every step and sit in the hub's meta buffer.
#ifdef FIN_RELAY_HUB
// (fused/moe fin_count="relay") the MoE hub goes on after the release, forwarding the finishers' activation tiles:
// stamp 2 is taken by a hook at the release instead of after its return.
static inline void hy4_mlp_released();
#define HY4_HUB_RELEASED_HOOK hy4_mlp_released();
#endif
#define kernel_main hy4_moe_hub_main
#ifdef HY4_MLP_GIVEN
#include "hub.cpp"
constexpr uint32_t hy4_mlp_base = 3;
#else
#include "hub_router.cpp"
#ifdef HY4_MLP_BASE  // (the MoE hub's runtime arguments are longer: its bias follows the six addresses)
constexpr uint32_t hy4_mlp_base = HY4_MLP_BASE;
#else
constexpr uint32_t hy4_mlp_base = 6;
#endif
#endif
#undef kernel_main

#include "layer_common.hpp"

#ifdef FIN_RELAY_HUB
static inline void hy4_mlp_released() { hy4l::stamp(2); }
#endif

void kernel_main() {
    constexpr uint32_t base = hy4_mlp_base;
    hy4l::stamp(0);
    HY4_MARK(2, 0x1000);  // waiting for x
    volatile tt_l1_ptr uint32_t* runs = hy4l::word(hy4l::W_RUNS);
    runs[0] = runs[0] + 1;
#ifdef HY4_HUB_EARLY
    // (MlpLayer(hub_early=True)) the MoE hub's bias copy and status clear while x is on its way
    hy4_moe_hub_early();
#endif
    // (HY4L_X_PARTS: 1, or 2 when the broadcast comes as two ops over the fabric's two links)
    if (hy4l::wait_word(hy4l::W_X, HY4L_X_PARTS, hy4l::ST_X)) {
        hy4l::take_word(hy4l::W_X, HY4L_X_PARTS);
    }
    hy4l::stamp(1);
    HY4_MARK(2, 0x1001);  // x arrived (or the wait ran out): the MoE hub's part
    hy4_moe_hub_main();
    HY4_MARK(2, 0x1002);  // waiting for the down cores
#ifndef FIN_RELAY_HUB
    hy4l::stamp(2);
#endif
    hy4l::wait_address(hy4moe::sem(hy4moe::SEM_OUT), get_arg_val<uint32_t>(base), hy4l::ST_OUT);
    hy4l::stamp(3);
    HY4_MARK(2, 0x1003);  // handing the partial on
    hy4l::feed_reduce(base + 2, get_arg_val<uint32_t>(base + 1));
    HY4_MARK(2, 0x10FF);  // ended
    volatile tt_l1_ptr uint32_t* fed = hy4l::word(hy4l::W_FED);
    fed[0] = fed[0] + 1;
    hy4l::stamp(4);
}
