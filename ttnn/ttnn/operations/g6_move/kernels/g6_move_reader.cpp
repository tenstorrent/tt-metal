// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_move — per-core L1 memmove (the op's only kernel source).
//
// Every core of the shard grid moves its own resident shard of S bytes from the released
// input storage `src` to the newly allocated output `dst`, inside its own L1, with
// self-aimed NoC reads. No CB, no compute kernel (op_design.md: Blocking Model).
//
// Movers (NUM_MOVERS = R, CT arg 3; this instance is mover MOVER_ID, CT arg 4):
//   R = 1: NCRISC / NoC0 moves everything (Phase 0).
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
//                             inter-chunk barrier.
//   ordered_copy   0 < |d| < S : along the copy order (descending for d > 0, ascending for d < 0)
//                             the range is cut into periods of |d|; this mover owns the segment
//                             [o, o + w) of every period. Each segment is cut into sub-chunks
//                             c = align_down(min(MAX_CHUNK_BYTES, w) / m, L1_ALIGNMENT), giving
//                             n_s sub-chunks per segment. Sub-chunk (j, s)'s destination is
//                             exactly the source of (j - 1, s), n_s items earlier in issue order,
//                             and c <= w <= |d| keeps each transfer's own src/dst disjoint.
//     m = 1  (INFLIGHT_DEPTH, CT arg 2): untagged reads, full barrier after every sub-chunk.
//     m > 1 : W = min(m, n_s) reads in flight, item k tagged trid (k % W) + 1; item k - W is
//             retired by its per-trid wait before item k issues (FIFO waits -> every older one
//             is retired too), and W <= n_s covers the dependency at distance n_s.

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
    constexpr uint32_t inflight_depth = get_compile_time_arg_val(2);   // m: hazard-chain depth knob
    constexpr uint32_t num_movers = get_compile_time_arg_val(3);       // R: DM RISCs sharing the range
    constexpr uint32_t mover_id = get_compile_time_arg_val(4);         // this instance, < R
    static_assert(
        max_chunk_bytes > 0 && max_chunk_bytes % L1_ALIGNMENT == 0,
        "MAX_CHUNK_BYTES must be a positive multiple of L1_ALIGNMENT");
    static_assert(shard_bytes % L1_ALIGNMENT == 0, "shard bytes must be L1-aligned");
    static_assert(
        inflight_depth >= 1 && inflight_depth <= NOC_MAX_TRANSACTION_ID,
        "INFLIGHT_DEPTH must be in [1, NOC_MAX_TRANSACTION_ID] (trids 1..m; 0 = untagged)");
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
    uint32_t chunk_bytes;  // sub-chunk extent inside a segment
    uint32_t window = 1;   // reads in flight (ordered, m > 1)
    {
        DeviceZoneScopedN("G6_MOVE_PLAN");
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
        if (overlapping && inflight_depth > 1) {
            chunk_bytes = (chunk_bytes / inflight_depth) & align_mask;
            if (chunk_bytes == 0) {
                chunk_bytes = L1_ALIGNMENT;
            }
            const uint32_t subs_per_seg = (seg_len + chunk_bytes - 1) / chunk_bytes;
            window = inflight_depth < subs_per_seg ? inflight_depth : subs_per_seg;
        }
    }

    Noc noc;
    const UnicastEndpoint self_ep;
    const CoreLocalMem<uint32_t> dst_mem(dst_addr);
    constexpr bool tagged = inflight_depth > 1;

    // ---- move_chunk / retire_chunk_if_overlapping ----
    {
        DeviceZoneScopedN("G6_MOVE_COPY");
        // y = position along the copy order: real offset S - y - len (descending) or y (ascending).
        // Flat item loop with incremental cursors: no per-item division or nested min chains.
        uint32_t seg_base = seg_off;
        uint32_t seg_end = seg_base + seg_len < shard_bytes ? seg_base + seg_len : shard_bytes;
        uint32_t y = seg_base;
        uint32_t k = 0;  // issue index (trid ring position when tagged)
        while (y < shard_bytes) {
            const uint32_t rem = seg_end - y;
            const uint32_t len = rem < chunk_bytes ? rem : chunk_bytes;
            const uint32_t lo = move_up ? shard_bytes - y - len : y;
            if constexpr (tagged) {
                if (overlapping) {
                    // retire_chunk: the item whose source this one's destination covers
                    const uint32_t trid = (k % window) + 1;  // same trid as item k - W
                    if (k >= window) {
                        DeviceZoneScopedN("G6_MOVE_TRID_BARRIER");
                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                    }
                    dataflow_kernel_lib::set_read_trid(noc, trid);
                    ++k;
                }
            }
            noc.async_read(
                self_ep,
                dst_mem,
                len,
                dataflow_kernel_lib::local_addr(src_addr + lo, noc.get_noc_id()),
                {.offset_bytes = lo});
            if constexpr (!tagged) {
                if (overlapping) {
                    DeviceZoneScopedN("G6_MOVE_BARRIER");
                    noc.async_read_barrier();
                }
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
        DeviceZoneScopedN("G6_MOVE_RETIRE");
        noc.async_read_barrier();
        if constexpr (tagged) {
            if (overlapping) {
                dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged
            }
        }
    }
}
