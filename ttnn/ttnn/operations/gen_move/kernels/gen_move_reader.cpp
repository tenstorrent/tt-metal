// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — per-core L1 memmove (the l1_self kernel).
//
// Every core holding the buffer moves its own per-bank region of S bytes from the released
// input storage `src` to the newly allocated output `dst`, inside its own L1, with self-aimed
// NoC WRITES (local L1 -> this core's own L1). No CB, no compute kernel.
//
// Perf 1 (measured, perf_experiments/overlap_write_flush): self-aimed write + writes_flushed per
// overlapping chunk replaced self-aimed read + read barrier per chunk. The hazard of an
// overlapping chunk chain only needs chunk k's SOURCE to have been read out of L1 before chunk
// k + 1 (whose destination is exactly that source) is issued. `async_writes_flushed` waits for
// the issued non-posted writes to DEPART (NIU NONPOSTED_WR_REQ_SENT == issued: the data has left
// the source L1; dataflow_api.h noc_async_writes_flushed, api/dataflow/noc.h
// Noc::async_writes_flushed), not for the round trip a read barrier waits for. One
// async_write_barrier (acks) at the end: every byte has landed when the kernel exits.
// Pinned c1 (S = 8704, R = 2): d = +4352 409 -> 376 ns, d = +1088 779 -> 650 ns, d = -4352
// 430 -> 396 ns, disjoint d = +8704 flat (324 -> 330, noise). The read-only
// local_copy_helpers_dataflow helpers are not used: no typed buffer (CB/DFB) is involved here and
// the Noc API's own CoreLocalMem endpoints express a loopback write directly.
//
// Movers (NUM_MOVERS = R, CT arg 2; this instance is mover MOVER_ID, CT arg 3):
//   R = 1: NCRISC / NoC0 moves everything.
//   R = 2: the same source is built twice — mover 0 on NCRISC / NoC0, mover 1 on BRISC / NoC1 —
//          and the bytes are partitioned so that NO cross-RISC ordering is ever needed:
//            disjoint_copy : two contiguous halves of [0, S)
//            ordered_copy  : by residue modulo |d|. Byte y (counted along the copy order) is
//                            written over the source of byte y - |d|, the same residue, so
//                            every hazard chain stays inside one mover.
//
// Regimes (selected here from the current call's common RT args, so one cached program
// serves every d != 0; d == 0 never launches):
//   disjoint_copy  |d| >= S : this mover's part, chunks of min(MAX_CHUNK_BYTES, part), no
//                             inter-chunk wait.
//   ordered_copy   0 < |d| < S : along the copy order (descending for d > 0, ascending for d < 0)
//                             the range is cut into periods of |d|; this mover owns the segment
//                             [o, o + w) of every period, cut into chunks of
//                             c = min(MAX_CHUNK_BYTES, w). Chunk (j, s)'s destination is exactly
//                             the source of (j - 1, s), issued earlier on this mover, and
//                             c <= w <= |d| keeps each transfer's own src/dst disjoint; a flush
//                             after every chunk orders the chain.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "gen_move_zone.hpp"

void kernel_main() {
    // CT: spec-derived only (in the cache key).
    constexpr uint32_t shard_bytes = get_compile_time_arg_val(0);      // S
    constexpr uint32_t max_chunk_bytes = get_compile_time_arg_val(1);  // block-extent knob
    constexpr uint32_t num_movers = get_compile_time_arg_val(2);       // R: DM RISCs sharing the range
    constexpr uint32_t mover_id = get_compile_time_arg_val(3);         // this instance, < R
    static_assert(
        max_chunk_bytes > 0 && max_chunk_bytes % L1_ALIGNMENT == 0,
        "MAX_CHUNK_BYTES must be a positive multiple of L1_ALIGNMENT");
    static_assert(shard_bytes % L1_ALIGNMENT == 0, "shard bytes must be L1-aligned");
    static_assert(num_movers == 1 || num_movers == 2, "NUM_MOVERS must be 1 or 2");
    static_assert(mover_id < num_movers, "MOVER_ID out of range");
    constexpr uint32_t align_mask = ~(uint32_t)(L1_ALIGNMENT - 1);

    // Common RT: change every call.
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);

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
