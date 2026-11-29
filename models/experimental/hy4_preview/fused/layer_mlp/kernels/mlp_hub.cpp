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
//
// HY4L_X_STREAM = <bytes of a fabric packet of the broadcast> (MlpLayer(x_stream=True) / HY4_MLP2_XSTREAM=1; MoE
// layers): step 1 forwards x to the chip's cores WHILE it lands instead of after its count. The broadcast comes as
// HY4L_X_PARTS ops, each an equal part of x in packets of that many bytes, a part's packets in order, each one NoC
// write with its bytes in order; the root's own slot is one NoC write a part when its sender's op starts (the count
// follows when the op has ended). This kernel reads the last word of every packet's range when it starts (whatever
// is there: nothing is written into the buffer, nothing is kept between launches) and takes a range whose last
// word has changed as landed: it goes to the cores at once (the MoE hub's own multicast, one packet a range). When
// every range went that way x is complete and the count is taken at the kernel's end; when the count comes first
// (a range whose last word is the same as the one before it in the buffer, a kernel that started late) the ranges
// left go then, as in the default form. Every byte is sent once, after it landed. The MoE hub then sends no x
// (hub_router.cpp HY4_X_FORWARDED), only the cores' start word.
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
#if defined(HY4L_X_STREAM) && !defined(HY4_MLP_GIVEN)
// (x forwarded by this kernel while it landed: whether every multicast could be issued)
static bool hy4_mlp_x_forwarded = true;
#define HY4_X_FORWARDED hy4_mlp_x_forwarded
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
#if defined(HY4_HUB_EARLY) && !defined(HY4_X_FORWARDED)
    // (MlpLayer(hub_early=True)) the MoE hub's bias copy and status clear while x is on its way
    hy4_moe_hub_early();
#endif
#ifdef HY4_X_FORWARDED
    bool x_count_due = false;  // x was complete before its count: the count is taken at the end
    {
        constexpr uint32_t cb_x = get_compile_time_arg_val(0);
        constexpr uint32_t x_bytes = get_compile_time_arg_val(2);
        constexpr uint32_t mc_x0 = get_compile_time_arg_val(3);
        constexpr uint32_t mc_y0 = get_compile_time_arg_val(4);
        constexpr uint32_t mc_x1 = get_compile_time_arg_val(5);
        constexpr uint32_t mc_y1 = get_compile_time_arg_val(6);
        constexpr uint32_t mc_dests = get_compile_time_arg_val(7);
        constexpr uint32_t chunk = HY4L_X_STREAM;
        constexpr uint32_t parts = HY4L_X_PARTS;
        constexpr uint32_t part_bytes = x_bytes / parts;
        constexpr uint32_t n_ranges = (part_bytes + chunk - 1) / chunk;  // packets of a part
        static_assert(parts >= 1 && parts <= 2 && part_bytes * parts == x_bytes, "x as equal parts");
        static_assert(chunk % 16 == 0 && chunk <= NOC_MAX_BURST_SIZE && n_ranges <= 16, "a packet's range");
        const uint32_t x_src = get_arg_val<uint32_t>(0);   // where x lands on this core
        const uint32_t x_dst = get_write_ptr(cb_x);        // the x buffer of every core
        // the end of range k of part p (bytes from the part's start)
        const auto range_end = [&](uint32_t k) { return (k + 1) * chunk < part_bytes ? (k + 1) * chunk : part_bytes; };
        const auto forward = [&](uint32_t p, uint32_t from, uint32_t to) {
            const uint32_t at = p * part_bytes + from;
            return hy4moe::grid_mcast_write(x_src + at, mc_x0, mc_y0, mc_x1, mc_y1, x_dst + at, to - from, mc_dests);
        };
        hy4_mlp_x_forwarded = true;
        uint32_t before[parts][n_ranges];
        uint32_t sent[parts];
        invalidate_l1_cache();
        for (uint32_t p = 0; p < parts; ++p) {
            sent[p] = 0;
            for (uint32_t k = 0; k < n_ranges; ++k) {
                before[p][k] =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x_src + p * part_bytes + range_end(k) - 4)[0];
            }
        }
#ifdef HY4_HUB_EARLY
        // (MlpLayer(hub_early=True)) the MoE hub's bias copy and status clear while x is on its way: behind the
        // reads above, which must come before x does
        hy4_moe_hub_early();
#endif
        volatile tt_l1_ptr uint32_t* wx = hy4l::word(hy4l::W_X);
        uint32_t seen = 0;
        uint32_t left = parts * n_ranges;
        bool counted = false;
        for (uint32_t polls = 0; polls < HY4L_WAIT_LIMIT && left > 0; ++polls) {
            invalidate_l1_cache();
            bool moved = false;
            for (uint32_t p = 0; p < parts; ++p) {
                if (sent[p] < n_ranges) {
                    const uint32_t end = range_end(sent[p]);
                    if (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x_src + p * part_bytes + end - 4)[0] !=
                        before[p][sent[p]]) {
                        hy4_mlp_x_forwarded = forward(p, sent[p] * chunk, end) && hy4_mlp_x_forwarded;
                        ++sent[p];
                        --left;
                        moved = true;
                    }
                }
            }
            if (moved) {
                continue;
            }
            seen = wx[0];
            if (seen >= parts) {
                counted = true;
                break;
            }
        }
        if (counted) {
            hy4l::take_word(hy4l::W_X, parts);
        } else if (left > 0) {
            hy4l::word(hy4l::W_STATUS)[0] = hy4l::ST_X | (seen & 0xFFFFFF);  // (the wait ran out: as the default)
        } else {
            x_count_due = true;
        }
        for (uint32_t p = 0; p < parts; ++p) {  // what has not gone yet
            if (sent[p] < n_ranges) {
                hy4_mlp_x_forwarded = forward(p, sent[p] * chunk, part_bytes) && hy4_mlp_x_forwarded;
            }
        }
    }
#else
    // (HY4L_X_PARTS: 1, or 2 when the broadcast comes as two ops over the fabric's two links)
    if (hy4l::wait_word(hy4l::W_X, HY4L_X_PARTS, hy4l::ST_X)) {
        hy4l::take_word(hy4l::W_X, HY4L_X_PARTS);
    }
#endif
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
#ifdef HY4_X_FORWARDED
    // (x was complete before its count came: the count, here long since, leaves the word for the next launch)
    if (x_count_due && hy4l::wait_word(hy4l::W_X, HY4L_X_PARTS, hy4l::ST_X)) {
        hy4l::take_word(hy4l::W_X, HY4L_X_PARTS);
    }
#endif
}
