// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// overlap_write_flush bake-off — the l1_self memmove kernel with the per-chunk transfer + hazard
// wait swapped by VARIANT (CT arg 4). Plan / partition / walk are identical to the op's
// gen_move_reader.cpp at INFLIGHT_DEPTH = 1 (production), so the delta is the transfer kind only.
//
//   VARIANT 0  READ_BARRIER   (baseline = op today): self-aimed NoC READ src -> dst, full
//                             noc.async_read_barrier() after every ordered chunk.
//   VARIANT 1  WRITE_FLUSH    self-aimed non-posted NoC WRITE (local L1 src -> own L1 dst through
//                             loopback), noc.async_writes_flushed() after every ordered chunk,
//                             one noc.async_write_barrier() (acks) at the end.
//   VARIANT 2  POSTED_FLUSH   same with NocOptions::POSTED writes + posted writes_flushed. NO ack
//                             exists for posted writes, so completion before kernel exit is NOT
//                             guaranteed by any API (reported as an option only).
//   VARIANT 3  MIXED          mover 0 (NCRISC/NoC0) = READ_BARRIER, mover 1 (BRISC/NoC1) = WRITE_FLUSH.
//   VARIANT 4  WRITE_NOWAIT   NEGATIVE CONTROL: write with no per-chunk wait (hazard unguarded).
//   VARIANT 5  READ_NOWAIT    NEGATIVE CONTROL: read with no per-chunk barrier (hazard unguarded).
//   VARIANT 6  WRITE_STATE    WRITE_FLUSH with the NoC target programmed once (set_async_write_state),
//                             then async_write_with_state per chunk (any-len path).
//   VARIANT 7  READ_STATE     READ_BARRIER with set_async_read_state once + async_read_with_state.
//
// Hazard (ordered_copy): chunk k+1's destination is exactly chunk k's source (same mover, same
// residue). The only thing that must hold before chunk k+1 is issued is "chunk k's source bytes
// have been read out of L1". For a write that is the NIU having SENT the request with its data:
// noc_async_writes_flushed() spins on NIU_MST_NONPOSTED_WR_REQ_SENT == issued
// (dataflow_api.h: "waits for all outstanding enqueued noc_async_write calls issued on the current
// Tensix core to depart, but will not wait for them to complete"; Noc::async_writes_flushed in
// api/dataflow/noc.h: "flushed (departed, not necessarily completed)"; BH
// ncrisc_noc_nonposted_writes_sent in noc_nonblocking_api.h). Departed => the data was read
// from the source L1 into the NoC. Chunk k's own landing is not needed by chunk k+1 (their
// destinations are disjoint and chunk k+1 reads a range nobody wrote), so the ack wait is deferred
// to one noc.async_write_barrier() before exit (the move is complete when the kernel ends).
//
// Raw-ness: no CB / DataflowBuffer is involved, so the "typed buffer must be a READ destination"
// reason in kernel_lib/local_copy_helpers_dataflow.hpp does not apply; both ends are
// CoreLocalMem (api/core_local_mem.h), whose NOC-side address is this node's own L1 (loopback,
// internal/local_mem/noc_traits.h endpoint_addr). Bypasses dataflow_kernel_lib::local_addr only.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "ttnn/ttnn/operations/gen_move/kernels/gen_move_zone.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t shard_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t max_chunk_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t num_movers = get_compile_time_arg_val(2);
    constexpr uint32_t mover_id = get_compile_time_arg_val(3);
    constexpr uint32_t variant = get_compile_time_arg_val(4);
    static_assert(max_chunk_bytes > 0 && max_chunk_bytes % L1_ALIGNMENT == 0);
    static_assert(shard_bytes % L1_ALIGNMENT == 0);
    static_assert(num_movers == 1 || num_movers == 2);
    static_assert(mover_id < num_movers);
    static_assert(variant <= 7);
    constexpr bool stateful = variant == 6 || variant == 7;
    constexpr bool guard = variant != 4 && variant != 5;
    constexpr uint32_t align_mask = ~(uint32_t)(L1_ALIGNMENT - 1);
    constexpr bool use_write =
        variant == 1 || variant == 2 || variant == 4 || variant == 6 || (variant == 3 && mover_id == 1);
    constexpr bool posted = variant == 2;
    constexpr NocOptions wopts = posted ? NocOptions::POSTED : NocOptions::DEFAULT;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);

    bool move_up;
    bool overlapping;
    uint32_t period;
    uint32_t seg_off;
    uint32_t seg_len;
    uint32_t chunk_bytes;
    {
        G6_ZONE("G6_MOVE_PLAN");
        move_up = dst_addr > src_addr;
        const uint32_t dist = move_up ? dst_addr - src_addr : src_addr - dst_addr;
        if (dist == 0) {
            return;
        }
        ASSERT(dist % L1_ALIGNMENT == 0);
        overlapping = dist < shard_bytes;
        period = overlapping ? dist : shard_bytes;
        const uint32_t split = num_movers == 1 ? period : ((period / num_movers) & align_mask);
        seg_off = mover_id == 0 ? 0 : split;
        seg_len = mover_id == 0 ? split : period - split;
        if (seg_len == 0) {
            return;
        }
        chunk_bytes = max_chunk_bytes < seg_len ? max_chunk_bytes : seg_len;
    }

    Noc noc;
    const UnicastEndpoint self_ep;
    const CoreLocalMem<uint32_t> src_mem(src_addr);
    const CoreLocalMem<uint32_t> dst_mem(dst_addr);

    if constexpr (stateful) {
        if constexpr (use_write) {
            noc.set_async_write_state(dst_mem, chunk_bytes, {.offset_bytes = 0});
        } else {
            noc.set_async_read_state(self_ep, chunk_bytes, dataflow_kernel_lib::local_addr(src_addr, noc.get_noc_id()));
        }
    }
    {
        G6_ZONE("G6_MOVE_COPY");
        uint32_t seg_base = seg_off;
        uint32_t seg_end = seg_base + seg_len < shard_bytes ? seg_base + seg_len : shard_bytes;
        uint32_t y = seg_base;
        while (y < shard_bytes) {
            const uint32_t rem = seg_end - y;
            const uint32_t len = rem < chunk_bytes ? rem : chunk_bytes;
            const uint32_t lo = move_up ? shard_bytes - y - len : y;
            if constexpr (use_write) {
                if constexpr (stateful) {
                    noc.async_write_with_state(src_mem, dst_mem, len, {.offset_bytes = lo}, {.offset_bytes = lo});
                } else {
                    noc.async_write<wopts>(src_mem, dst_mem, len, {.offset_bytes = lo}, {.offset_bytes = lo});
                }
                if (guard && overlapping) {
                    G6_ZONE("G6_MOVE_FLUSH");
                    noc.async_writes_flushed<wopts>();  // chunk's source has left L1
                }
            } else {
                if constexpr (stateful) {
                    noc.async_read_with_state(
                        self_ep,
                        dst_mem,
                        len,
                        dataflow_kernel_lib::local_addr(src_addr + lo, noc.get_noc_id()),
                        {.offset_bytes = lo});
                } else {
                    noc.async_read(
                        self_ep,
                        dst_mem,
                        len,
                        dataflow_kernel_lib::local_addr(src_addr + lo, noc.get_noc_id()),
                        {.offset_bytes = lo});
                }
                if (guard && overlapping) {
                    G6_ZONE("G6_MOVE_BARRIER");
                    noc.async_read_barrier();
                }
            }
            y += len;
            if (y == seg_end) {
                seg_base += period;
                y = seg_base;
                seg_end = seg_base + seg_len < shard_bytes ? seg_base + seg_len : shard_bytes;
            }
        }
    }

    {
        G6_ZONE("G6_MOVE_RETIRE");
        if constexpr (use_write) {
            if constexpr (posted) {
                noc.async_writes_flushed<NocOptions::POSTED>();  // departed only; no ack exists
            } else {
                noc.async_write_barrier();  // every write landed
            }
        } else {
            noc.async_read_barrier();
        }
    }
}
