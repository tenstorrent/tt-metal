// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_move — per-core L1 memmove (the op's only kernel; NCRISC / NoC0).
//
// Every core of the shard grid moves its own resident shard of S bytes from the released
// input storage `src` to the newly allocated output `dst`, inside its own L1, with a
// self-aimed NoC read. No CB, no compute kernel, no writer (op_design.md: Blocking Model).
//
// Regimes (selected here from the current call's common RT args, so one cached program
// serves every d != 0; d == 0 never launches):
//   disjoint_copy  |d| >= S       : chunk = min(MAX_CHUNK_BYTES, S), no inter-chunk barrier
//   ordered_copy   0 < |d| < S    : chunk = min(MAX_CHUNK_BYTES, |d|); descending for d > 0,
//                                   ascending for d < 0; barrier after every chunk
// Safety: chunk <= |d| makes each transfer's own src/dst disjoint, and chunk k+1's
// destination only intersects source bytes of chunks <= k, retired by the barrier.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

void kernel_main() {
    // CT: spec-derived only (in the cache key).
    constexpr uint32_t shard_bytes = get_compile_time_arg_val(0);      // S
    constexpr uint32_t max_chunk_bytes = get_compile_time_arg_val(1);  // block-extent knob
    static_assert(
        max_chunk_bytes > 0 && max_chunk_bytes % L1_ALIGNMENT == 0,
        "MAX_CHUNK_BYTES must be a positive multiple of L1_ALIGNMENT");
    static_assert(shard_bytes % L1_ALIGNMENT == 0, "shard bytes must be L1-aligned");

    // Common RT: change every call.
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);

    // ---- derive_move_plan ----
    bool move_up;
    bool overlapping;
    uint32_t chunk_bytes;
    uint32_t num_chunks;
    {
        DeviceZoneScopedN("G6_MOVE_PLAN");
        move_up = dst_addr > src_addr;  // d > 0
        const uint32_t dist = move_up ? dst_addr - src_addr : src_addr - dst_addr;
        if (dist == 0) {
            return;  // host never launches at d == 0; guard anyway
        }
        ASSERT(dist % L1_ALIGNMENT == 0);
        overlapping = dist < shard_bytes;
        chunk_bytes = max_chunk_bytes < shard_bytes ? max_chunk_bytes : shard_bytes;
        if (overlapping && dist < chunk_bytes) {
            chunk_bytes = dist;
        }
        num_chunks = (shard_bytes + chunk_bytes - 1) / chunk_bytes;
    }

    Noc noc;
    const UnicastEndpoint self_ep;
    const CoreLocalMem<uint32_t> dst_mem(dst_addr);

    // ---- move_chunk / retire_chunk_if_overlapping ----
    {
        DeviceZoneScopedN("G6_MOVE_COPY");
        for (uint32_t k = 0; k < num_chunks; ++k) {
            uint32_t lo, hi;
            if (move_up) {  // descending: high -> low
                hi = shard_bytes - k * chunk_bytes;
                lo = hi > chunk_bytes ? hi - chunk_bytes : 0;
            } else {  // ascending: low -> high
                lo = k * chunk_bytes;
                hi = lo + chunk_bytes < shard_bytes ? lo + chunk_bytes : shard_bytes;
            }
            noc.async_read(
                self_ep,
                dst_mem,
                hi - lo,
                dataflow_kernel_lib::local_addr(src_addr + lo, noc.get_noc_id()),
                {.offset_bytes = lo});
            if (overlapping) {
                DeviceZoneScopedN("G6_MOVE_BARRIER");
                noc.async_read_barrier();
            }
        }
    }

    // ---- retire_all ----
    {
        DeviceZoneScopedN("G6_MOVE_RETIRE");
        noc.async_read_barrier();
    }
}
