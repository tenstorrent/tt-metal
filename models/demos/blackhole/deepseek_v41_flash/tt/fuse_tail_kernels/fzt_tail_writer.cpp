// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_FZTAIL_TAR2: MoE tail writer inside the MoE call_post program. Instead of writing the partial to DRAM
// (moe_tail_writer.cpp) and letting the all-reduce read it back, every output tile goes straight to the L1 place the
// all-reduce reads it from: the compact rows (TILEB = 512: rows 0..7 of faces 0 / 1; 1024: faces 0 / 1) of a foreign
// slice into the packet buffer (CB_PKT) of the communication core that sends it, of the own slice into the reducer's
// own-chunk buffer (CB_OWN). Both CBs span the tail cores too, so their addresses here are the consumers' addresses.
// Once its writes are acknowledged, the core adds the number of tiles it delivered to semaphore SEM of every consumer
// core (L1 destination; the consumers read their own L1). CT: cb_o, TPC, TILEB, SEM, CB_PKT, CB_OWN. RT: 4 per tile (x,
// y, cb (0 PKT, 1 OWN), byte offset), NSIG, NSIG x (x, y, tiles).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t cb_o = get_compile_time_arg_val(0);
    constexpr uint32_t TPC = get_compile_time_arg_val(1);
    constexpr uint32_t TILEB = get_compile_time_arg_val(2);
    constexpr uint32_t SEM = get_compile_time_arg_val(3);
    constexpr uint32_t CB_PKT = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OWN = get_compile_time_arg_val(5);
    constexpr uint32_t PIECE = 256;

    DeviceZoneScopedN("FZT_TW");
    const uint32_t pkt = get_write_ptr(CB_PKT);
    const uint32_t own = get_write_ptr(CB_OWN);
    for (uint32_t j = 0; j < TPC; ++j) {
        cb_wait_front(cb_o, 1);
        const uint32_t src = get_read_ptr(cb_o);
        const uint32_t x = get_arg_val<uint32_t>(4 * j);
        const uint32_t y = get_arg_val<uint32_t>(4 * j + 1);
        const uint32_t base = get_arg_val<uint32_t>(4 * j + 2) ? own : pkt;
        const uint32_t off = get_arg_val<uint32_t>(4 * j + 3);
        if constexpr (TILEB == 512) {
            noc_async_write(src, get_noc_addr(x, y, base + off), PIECE);
            noc_async_write(src + 512, get_noc_addr(x, y, base + off + PIECE), PIECE);
        } else {
            noc_async_write(src, get_noc_addr(x, y, base + off), TILEB);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_o, 1);
    }
    noc_async_write_barrier();
    const uint32_t ns = get_arg_val<uint32_t>(4 * TPC);
    const uint32_t sem = get_semaphore(SEM);
    for (uint32_t i = 0; i < ns; ++i) {
        const uint32_t b = 4 * TPC + 1 + 3 * i;
        noc_semaphore_inc(
            get_noc_addr(get_arg_val<uint32_t>(b), get_arg_val<uint32_t>(b + 1), sem), get_arg_val<uint32_t>(b + 2));
    }
    noc_async_atomic_barrier();
}
