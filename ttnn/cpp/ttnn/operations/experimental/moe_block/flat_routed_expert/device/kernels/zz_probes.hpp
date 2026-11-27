// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MEASUREMENT ONLY: wait-time probes of the flat expert's kernels: on with the named compile-time arg zz_flat_probes
// (the host's FLAT_ZZ_PROBES=1) and the device profiler; otherwise compiled out. A probe sums the cycles a statement
// waits (ZZ_WAIT) into a counter; ZZ_EMIT writes a counter as profiler data at the kernel's end.
#pragma once

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/debug/kernel_profiler.hpp"

namespace zz {
inline constexpr bool on = get_named_compile_time_arg_val("zz_flat_probes") != 0;
// isolation (host FLAT_ISO; the data movement skipped, every count and semaphore kept - the results are garbage): 1
// gate/up weight reads, 2 down weight reads, 4 x DRAM reads, 8 x helper -> primary landing writes, 16 x primary ->
// snake head writes, 32 x snake forwarding, 64 h gate/up -> down chain heads, 128 h along the down chains, 256 y writes
inline constexpr uint32_t iso = get_named_compile_time_arg_val("zz_iso");
// (host FLAT_NO_MATH: 1 the gate/up matmuls skipped, 2 the down matmuls skipped - every CB and count kept; timing only)
// (host FLAT_W1_CORES="x,y;x,y..." (NOC0 coordinates): those gate/up cores read their weights on the receiver BRISC,
// NOC1 - FLAT_GU_W_NOC1 a core; bit y * 16 + x of the 6 words)
inline constexpr uint32_t w1m[6] = {
    get_named_compile_time_arg_val("zz_w1m0"),
    get_named_compile_time_arg_val("zz_w1m1"),
    get_named_compile_time_arg_val("zz_w1m2"),
    get_named_compile_time_arg_val("zz_w1m3"),
    get_named_compile_time_arg_val("zz_w1m4"),
    get_named_compile_time_arg_val("zz_w1m5")};
constexpr bool w1_any_f() {
    uint32_t a = 0;
    for (uint32_t w : w1m) {
        a |= w;
    }
    return a != 0;
}
inline constexpr bool w1_any = w1_any_f();
// (host FLAT_BANK_PACE: the gate/up weight reads of a bank's cores paced - 0 off (the arena tile only, the A/B), 1 the
// progress counter: a core issues piece n only while n < min over its bank's cores of their landed pieces + bank_lag;
// 2 the token: one token a bank goes round its cores, the holder issues up to bank_tok_t pieces, then passes it. A
// core waiting longer than bank_wd us issues anyway (counted: ZZ-PACE-BYPASS). gate_up_weight_read.hpp)
inline constexpr uint32_t bank_pace = get_named_compile_time_arg_val("zz_bank_pace");
inline constexpr uint32_t bank_lag = get_named_compile_time_arg_val("zz_bank_lag");
inline constexpr uint32_t bank_tok_t = get_named_compile_time_arg_val("zz_bank_tok_t");
inline constexpr uint32_t bank_wd = get_named_compile_time_arg_val("zz_bank_wd");
inline constexpr uint32_t bank_rep = get_named_compile_time_arg_val("zz_bank_rep");  // (report every bank_rep pieces)
inline constexpr uint32_t no_math = get_named_compile_time_arg_val("zz_no_math");
// preload emulation (host FLAT_PRE_X / FLAT_PRE_W; timing only, the data is garbage): the first pre_x x sub-blocks
// count as already in every gate/up core's x ring (not sent by the primaries, not forwarded), the first pre_w loads'
// gate/up and down weights as already landed (not read)
inline constexpr uint32_t pre_x = get_named_compile_time_arg_val("zz_pre_x");
inline constexpr uint32_t pre_w = get_named_compile_time_arg_val("zz_pre_w");
// down weight reads held back at the start (host FLAT_DN_D0 / FLAT_DN_D1, us after the reader's start): expert 0's
// blocks / expert 1's blocks (measurement)
inline constexpr uint32_t dn_d0 = get_named_compile_time_arg_val("zz_dn_d0");
inline constexpr uint32_t dn_d1 = get_named_compile_time_arg_val("zz_dn_d1");
// gate/up weight reads in flight during the first load (host FLAT_GU_RIF0, 0: the plan's; measurement)
inline constexpr uint32_t gu_rif0 = get_named_compile_time_arg_val("zz_gu_rif0");
// pseudo combine (host FLAT_PSEUDO_PORTS=P): the y writers hand rows to P pseudo ports, row % P, no row table;
// the zero gate is semaphore 0 on port 0 (kernels/zz_pseudo_port.cpp)
inline constexpr uint32_t pseudo_ports = get_named_compile_time_arg_val("zz_pseudo_ports");
// pseudo combine with tiles (host FLAT_PSEUDO_TILES=1 with FLAT_PSEUDO_PORTS=P): the down BRISC hands each row tile's
// bfp8 tiles to port row_tile % P (kernels/zz_pseudo_tile_port.cpp), its args from down_core_writer arg 17 on
inline constexpr uint32_t pseudo_tiles = get_named_compile_time_arg_val("zz_pseudo_tiles");
// row-major y written by the down BRISC (down_core_writer.cpp), not the weight-reading NCRISC (host FLAT_Y_BRISC=1)
inline constexpr uint32_t y_brisc = get_named_compile_time_arg_val("zz_y_brisc");
// row-major y on NOC0 from the down BRISC, the down kernels in dynamic NoC mode (host FLAT_Y_NOC0=1, with FLAT_Y_BRISC)
inline constexpr uint32_t x_read_skip = get_named_compile_time_arg_val("zz_x_read_skip");  // (host FLAT_X_READ_SKIP)
inline constexpr uint32_t dn_row_mop = get_named_compile_time_arg_val("zz_dn_row_mop");  // (host FLAT_DN_ROWMOP=1)
inline constexpr uint32_t y_noc0 = get_named_compile_time_arg_val("zz_y_noc0");
// (host FLAT_H_NOC0=1: the down NCRISC - NOC0, dedicated - forwards the h chain, not the BRISC)
// (host FLAT_X_HMCAST=1 with FLAT_X_MCAST=1: the helpers multicast x straight into both rectangles' x rings, no
// primaries; the gate/up cores' arrivals: helper 0's on x_arrived_sem, helper 1's on semaphore 13)
inline constexpr uint32_t x_hmcast = get_named_compile_time_arg_val("zz_x_hmcast");
inline constexpr uint32_t h_noc0 = get_named_compile_time_arg_val("zz_h_noc0");
inline constexpr uint32_t y_stagger = get_named_compile_time_arg_val("zz_y_stagger");      // (host FLAT_Y_STAGGER=1)
inline constexpr uint32_t y_cmd_buf = get_named_compile_time_arg_val("zz_y_cmd_buf");      // (host FLAT_Y_CMDBUF=1)
inline constexpr uint32_t pseudo_pull = get_named_compile_time_arg_val("zz_pseudo_pull");  // (host FLAT_PSEUDO_PULL=1)
}  // namespace zz

#define ZZ_COUNTER(name) [[maybe_unused]] uint32_t name = 0
#define ZZ_WAIT(counter, ...)                            \
    do {                                                 \
        if constexpr (zz::on) {                          \
            const uint32_t zz_t0_ = get_timestamp_32b(); \
            __VA_ARGS__;                                 \
            (counter) += get_timestamp_32b() - zz_t0_;   \
        } else {                                         \
            __VA_ARGS__;                                 \
        }                                                \
    } while (0)
#define ZZ_EMIT(name, value)                    \
    ([&]() {                                    \
        if constexpr (zz::on) {                 \
            DeviceTimestampedData(name, value); \
        }                                       \
    }())
#define ZZ_NOW() (zz::on ? get_timestamp_32b() : 0u)
