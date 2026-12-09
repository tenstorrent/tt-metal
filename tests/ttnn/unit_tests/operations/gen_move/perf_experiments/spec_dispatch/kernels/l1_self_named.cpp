// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// spec_dispatch bench: the l1_self kernel (gen_move_reader.cpp) verbatim, except that its arguments
// are Metal 2.0 NAMED args (ProgramSpec path): CT shard_bytes / max_chunk_bytes / num_movers /
// mover_id, common RT src_addr / dst_addr. No helper bypassed; the device code is unchanged.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#define G6_ZONE(name)

void kernel_main() {
    // CT: spec-derived only (in the cache key).
    constexpr uint32_t shard_bytes = get_arg(args::shard_bytes);          // S
    constexpr uint32_t max_chunk_bytes = get_arg(args::max_chunk_bytes);  // block-extent knob
    constexpr uint32_t num_movers = get_arg(args::num_movers);            // R: DM RISCs sharing the range
    constexpr uint32_t mover_id = get_arg(args::mover_id);                // this instance, < R
    static_assert(
        max_chunk_bytes > 0 && max_chunk_bytes % L1_ALIGNMENT == 0,
        "MAX_CHUNK_BYTES must be a positive multiple of L1_ALIGNMENT");
    static_assert(shard_bytes % L1_ALIGNMENT == 0, "shard bytes must be L1-aligned");
    static_assert(num_movers == 1 || num_movers == 2, "NUM_MOVERS must be 1 or 2");
    static_assert(mover_id < num_movers, "MOVER_ID out of range");
    constexpr uint32_t align_mask = ~(uint32_t)(L1_ALIGNMENT - 1);

    // Common RT: change every call.
    const uint32_t src_addr = get_arg(args::src_addr);
    const uint32_t dst_addr = get_arg(args::dst_addr);

    // ---- derive_move_plan ----
    bool move_up;
    bool overlapping;
    uint32_t period;       // ordered: |d|; disjoint: S (one "period" = the whole range)
    uint32_t seg_off;      // this mover's segment offset inside each period
    uint32_t seg_len;      // this mover's segment length inside each period
    uint32_t chunk_bytes;  // chunk extent inside a segment
    {
        G6_ZONE("G6_MOVE_PLAN");
        move_up = dst_addr > src_addr;  // d > 0
        const uint32_t dist = move_up ? dst_addr - src_addr : src_addr - dst_addr;
        if (dist == 0) {
            return;  // host never launches at d == 0; guard anyway
        }
        ASSERT(dist % L1_ALIGNMENT == 0);
        overlapping = dist < shard_bytes;
        period = overlapping ? dist : shard_bytes;
        const uint32_t split = num_movers == 1 ? period : ((period / num_movers) & align_mask);
        seg_off = mover_id == 0 ? 0 : split;
        seg_len = mover_id == 0 ? split : period - split;
        if (seg_len == 0) {
            return;  // |d| == L1_ALIGNMENT with two movers: the other mover owns every byte
        }
        chunk_bytes = max_chunk_bytes < seg_len ? max_chunk_bytes : seg_len;
    }

    Noc noc;
    const CoreLocalMem<uint32_t> src_mem(src_addr);
    const CoreLocalMem<uint32_t> dst_mem(dst_addr);

    // ---- move_chunk / flush_chunk_if_overlapping ----
    {
        G6_ZONE("G6_MOVE_COPY");
        // y = position along the copy order: real offset S - y - len (descending) or y (ascending).
        // Flat item loop with incremental cursors: no per-item division or nested min chains.
        uint32_t seg_base = seg_off;
        uint32_t seg_end = seg_base + seg_len < shard_bytes ? seg_base + seg_len : shard_bytes;
        uint32_t y = seg_base;
        while (y < shard_bytes) {
            const uint32_t rem = seg_end - y;
            const uint32_t len = rem < chunk_bytes ? rem : chunk_bytes;
            const uint32_t lo = move_up ? shard_bytes - y - len : y;
            noc.async_write(src_mem, dst_mem, len, {.offset_bytes = lo}, {.offset_bytes = lo});
            if (overlapping) {
                G6_ZONE("G6_MOVE_FLUSH");
                noc.async_writes_flushed();  // this chunk's source has left L1
            }
            y += len;
            if (y == seg_end) {  // next period's segment of this mover
                seg_base += period;
                y = seg_base;
                seg_end = seg_base + seg_len < shard_bytes ? seg_base + seg_len : shard_bytes;
            }
        }
    }

    // ---- retire_all ----
    {
        G6_ZONE("G6_MOVE_RETIRE");
        noc.async_write_barrier();  // every write landed
    }
}
