// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul GCB (DESIGN.md 2.64): the activation gather of the global-circular-buffer (DRAM prefetcher) program.
// The activation is L1 width-sharded on the R ring cores (shard k = K block k, [MR][KB] tiles row-major); every ring core
// needs all of it. Each core reads the R shards straight out of the owners' L1 (no relay, no semaphore: the shards are
// this op's input, written before it starts and freed after every core of it has finished) into its resident in0 CB in
// K order (block k at k x shard bytes). Read order: ring core i reads shard (i + j) % R at step j, so at every step the
// R cores read R different owners (each owner serves one reader at a time); IN0_WIN blocks in flight, one transaction id
// each. A block is pushed to compute once it and every block before it in K order have landed (compute consumes K
// order, as the weight arrives from the prefetcher). L1 reads only: no DRAM traffic (the door / lock rules do not
// apply; DESIGN.md 2.41's audit lists this kernel as DRAM-free). RISCV_1 on NoC1, the GCB consumer RISCV_0 on NoC0 (K1).
// AMM_IN0_ROT (host define, GCB3 2026-12-18, DESIGN.md 2.74: tt-metal's stream_in1 ring order over a PrefetcherPipe):
// the CB holds the shards in this core's read order instead (slot j = shard (i + j) % R), each pushed as it lands, so
// compute walks K blocks i, i + 1, ... as the pipe delivers them. The same kernel serves the Metal 2.0 pipe programs
// (positional ct / rt varargs; cb_in0 = the in0 DFB's id).
// Compile-time args: 0 cb_in0, 1 R, 2 shard bytes, 3 tiles per shard (MR x KB).
// Runtime args: 0 the activation's L1 address (the same on every shard core), 1 this core's ring index i,
//               2 .. 2 + 2R: NoC x, y of ring core k (k = 0 .. R - 1), the NoC coordinates of this kernel's NoC
//               (AMM_IN0_COMMON, GCB5: those x, y are common runtime varargs 0 .. 2R - 1 instead).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

#ifndef IN0_WIN
#define IN0_WIN 8  // blocks in flight (transaction ids 1 .. IN0_WIN)
#endif

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(1);
    constexpr uint32_t shard_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t shard_tiles = get_compile_time_arg_val(3);
    static_assert(IN0_WIN >= 1 && IN0_WIN <= 15, "gcb_in0: IN0_WIN transaction ids 1..15");
    constexpr uint32_t WIN = IN0_WIN < R ? IN0_WIN : R;
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t ring = get_arg_val<uint32_t>(1);
    DeviceZoneScopedN("G_IN0");
    cb_reserve_back(cb_in0, R * shard_tiles);
    const uint32_t base = get_write_ptr(cb_in0);
    bool landed[R];
    for (uint32_t k = 0; k < R; ++k) {
        landed[k] = false;
    }
    auto issue = [&](uint32_t j) {
#if defined(AMM_IN0_KORD) && !defined(AMM_IN0_ROT)
        const uint32_t k = j;  // (GCB6 A/B hook PIPE_GKORD: every core reads shard 0 first, K order)
#else
        const uint32_t k = (ring + j) % R;
#endif
#ifdef AMM_IN0_COMMON  // GCB5 (pipe programs, Metal 2.0): the ring's NoC x / y are common runtime args
        const uint32_t x = get_common_vararg(2 * k), y = get_common_vararg(2 * k + 1);
#else
        const uint32_t x = get_arg_val<uint32_t>(2 + 2 * k), y = get_arg_val<uint32_t>(3 + 2 * k);
#endif
        noc_async_read_set_trid((j % WIN) + 1);
#ifdef AMM_IN0_ROT
        noc_async_read(get_noc_addr(x, y, a_addr), base + j * shard_bytes, shard_bytes);
#else
        noc_async_read(get_noc_addr(x, y, a_addr), base + k * shard_bytes, shard_bytes);
#endif
    };
    for (uint32_t j = 0; j < WIN; ++j) {
        issue(j);
    }
    uint32_t prefix = 0;  // blocks pushed (K order)
    for (uint32_t j = 0; j < R; ++j) {
        noc_async_read_barrier_with_trid((j % WIN) + 1);
#ifdef AMM_IN0_ROT
        if (j + WIN < R) {
            issue(j + WIN);
        }
        cb_push_back(cb_in0, shard_tiles);
        continue;
#endif
#if defined(AMM_IN0_KORD)
        landed[j] = true;
#else
        landed[(ring + j) % R] = true;
#endif
        if (j + WIN < R) {
            issue(j + WIN);
        }
        uint32_t p = prefix;
        while (p < R && landed[p]) {
            ++p;
        }
        if (p > prefix) {
            cb_push_back(cb_in0, (p - prefix) * shard_tiles);
            prefix = p;
        }
    }
    noc_async_read_set_trid(0);
}
