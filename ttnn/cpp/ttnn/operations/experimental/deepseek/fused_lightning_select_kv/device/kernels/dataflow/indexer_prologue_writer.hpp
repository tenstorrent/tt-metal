// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fused DSA indexer's writer side (FUSED_INDEXER), run before the writer's top-k work.
//
// Query tile g (head g / (D / 32), columns 32 * (g % (D / 32))) is row 0 of a finished 32x32 tile: its 64 B go into
// the same place of core 0's query shard [Hi, D] row-major. The key's tiles go into row cur_pos of the paged TILE key
// cache. Every core then counts its pieces into core 0's `ix_arrived`; core 0 waits for all of them, multicasts its
// whole query shard to every other core once (many cores multicasting small pieces at once serialize on the NoC), and
// releases every core's reader with `ix_ready` = 1.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

template <typename ScratchDfb>
FORCE_INLINE void run_indexer_prologue_writer(
    ScratchDfb& scratch_dfb,
    Noc& noc,
    uint32_t core_index,
    uint32_t num_cores,
    uint32_t coord_x,
    uint32_t coord_y,
    uint32_t mcast_x_start,
    uint32_t mcast_y_start,
    uint32_t mcast_x_end,
    uint32_t mcast_y_end,
    uint32_t num_mcast_dests) {
    constexpr uint32_t head_t = get_arg(args::ix_head_t);
    constexpr uint32_t total_q = get_arg(args::ix_total_q);
    constexpr uint32_t block_t = get_arg(args::ix_block_t);  // page block rows / 32
    constexpr uint32_t kFaceBytes = 16 * 16 * 2;
    constexpr uint32_t kHalfRow = 32;
    constexpr uint32_t kHeadBytes = head_t * 64;  // one query head's row in the shard

    const uint32_t num_q = get_arg(args::ix_num_q);
    const uint32_t q_first = get_arg(args::ix_q_first);
    const uint32_t num_k = get_arg(args::ix_num_k);
    const uint32_t k_tiles[2] = {get_arg(args::ix_k0), get_arg(args::ix_k1)};

    DataflowBuffer out(dfb::ix_out);
    const LocalTensorAccessor<uint32_t> query_shard(tensor::ix_query);
    const uint32_t q_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&query_shard[0]));
    const uint64_t core0 = get_noc_addr(coord_x, coord_y, 0);

    for (uint32_t j = 0; j < num_q; ++j) {
        const uint32_t g = q_first + j;
        const uint32_t dst = q_addr + (g / head_t) * kHeadBytes + (g % head_t) * 2 * kHalfRow;
        out.wait_front(1);
        const uint32_t src = out.get_read_ptr();
        noc_async_write(src, core0 | dst, kHalfRow);
        noc_async_write(src + kFaceBytes, core0 | (dst + kHalfRow), kHalfRow);
        noc_async_write_barrier();
        out.pop_front(1);
    }

    if (num_k > 0) {
        const auto key_cache = TensorAccessor(tensor::ix_key_cache);
        const auto page_table = TensorAccessor(tensor::ix_page_table);
        const auto cur_pos = TensorAccessor(tensor::ix_cur_pos);
        // scratch_dfb is free until the gather: the position at byte 0, a 32 B page-table chunk at byte 64
        const uint32_t pos_l1 = scratch_dfb.get_write_ptr();
        noc_async_read(cur_pos.get_noc_addr(0), pos_l1, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_l1);
        constexpr uint32_t kBlockRows = block_t * 32;
        const uint32_t entry_off = (pos / kBlockRows) * sizeof(uint32_t);
        const uint32_t chunk_l1 = pos_l1 + 64;
        noc_async_read(page_table.get_noc_addr(0, entry_off & ~31u), chunk_l1, 32);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t page =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1)[(entry_off & 31u) / sizeof(uint32_t)];
        const uint32_t in_block = pos % kBlockRows;
        const uint32_t tile_row = page * block_t + in_block / 32;
        const uint32_t r = in_block % 32;
        const uint32_t off = (r / 16) * 2 * kFaceBytes + (r % 16) * kHalfRow;
        for (uint32_t s = 0; s < num_k; ++s) {
            out.wait_front(1);
            const uint32_t src = out.get_read_ptr();
            const uint32_t t = tile_row * head_t + k_tiles[s];
            noc_async_write(src, key_cache.get_noc_addr(t, off), kHalfRow);
            noc_async_write(src + kFaceBytes, key_cache.get_noc_addr(t, off + kFaceBytes), kHalfRow);
            noc_async_write_barrier();
            out.pop_front(1);
        }
    }

    Semaphore arrived(sem::ix_arrived);
    Semaphore ready(sem::ix_ready);
    if (num_q + num_k > 0) {
        arrived.up(noc, coord_x, coord_y, num_q + num_k);
        noc.async_atomic_barrier();
    }
    if (core_index == 0) {
        arrived.wait(total_q + head_t);
        arrived.set(0);
        ready.set(1);
        if (num_mcast_dests > 0) {
            noc.async_write_multicast(
                UnicastEndpoint{},
                MulticastEndpoint{},
                total_q * 2 * kHalfRow,
                num_mcast_dests,
                {.addr = q_addr},
                {.noc_x_start = mcast_x_start,
                 .noc_y_start = mcast_y_start,
                 .noc_x_end = mcast_x_end,
                 .noc_y_end = mcast_y_end,
                 .addr = q_addr});
            noc.async_write_barrier();
            ready.set_multicast(noc, mcast_x_start, mcast_y_start, mcast_x_end, mcast_y_end, num_mcast_dests);
            noc.async_write_barrier();
        }
    }
}
