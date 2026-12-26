// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The standalone GR head's exchange core: gr_round.h's round alone (halfprog.h protocol: sequence flags on a persistent
// landing buffer, never-reset arrival counter, no barrier; line or torus by the host's route blocks).
// Compile-time args: 0 devices, 1 topology, 2 device bytes, 3 packets, 4 staged sem, 5 staged count, 6 packed sem,
//   7 ready sem, 8 ready count, 9 gathered sem, 10 staging cb, 11 gathered cb.
// Runtime args: 0 rank, 1-3 the round (landing addr, slot bytes, counter addr), 4-8 the leads' rect
// (halfprog::rect_arg),
//   9.. this RISC's route block, then its fabric connection.

#include "gr_round.h"

using namespace halfprog;

constexpr uint32_t devices = get_compile_time_arg_val(0);
constexpr uint32_t topology = get_compile_time_arg_val(1);
constexpr uint32_t device_bytes = get_compile_time_arg_val(2);
constexpr uint32_t packets = get_compile_time_arg_val(3);
constexpr uint32_t staged_sem = get_compile_time_arg_val(4);
constexpr uint32_t staged_count = get_compile_time_arg_val(5);
constexpr uint32_t packed_sem = get_compile_time_arg_val(6);
constexpr uint32_t ready_sem = get_compile_time_arg_val(7);
constexpr uint32_t ready_count = get_compile_time_arg_val(8);
constexpr uint32_t gathered_sem = get_compile_time_arg_val(9);
constexpr uint32_t staging_cb = get_compile_time_arg_val(10);
constexpr uint32_t gathered_cb = get_compile_time_arg_val(11);
static_assert(device_bytes % (packets * 16) == 0, "the slot splits into equal 16 B aligned packets");

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0);
    Round round;
    round.begin(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    constexpr uint32_t route_arg = 9;
    size_t connection_arg = route_arg + 2 + 2 * get_arg_val<uint32_t>(route_arg + 1);
    Sender<devices, topology> tx;
    tx.range = 0;
#if defined(COMPILE_FOR_BRISC)
    tx.open(rank, route_arg, connection_arg);
    Flag(packed_sem).wait(1);
    gr_head::round_send(tx, round, rank, device_bytes, packets);
    gr_head::round_wait_cast(
        round,
        devices,
        device_bytes,
        packets,
        ready_sem,
        ready_count,
        rect_arg(4),
        get_write_ptr(gathered_cb),
        gathered_sem);
#else
    gr_head::round_local(round, rank, device_bytes, get_read_ptr(staging_cb), staged_sem, staged_count, packed_sem);
    tx.open(rank, route_arg, connection_arg);
    gr_head::round_send(tx, round, rank, device_bytes, packets);
#endif
    tx.close();
    noc_async_full_barrier();
    round.end();
}
