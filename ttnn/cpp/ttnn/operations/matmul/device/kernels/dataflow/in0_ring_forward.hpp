// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One hop of the Metal 2.0 gather_in0 matmul's in0 ring, shared by the ring workers' in0 reader and the
// hop cores that only forward. Every core on the ring binds the same in2 buffer, so in2 sits at one L1
// address on all of them and a shard is written to the next core at the address it was read from.

#pragma once

#include <stdint.h>

#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "ttnn/operations/matmul/device/kernels/gather_in0_shard_k.hpp"

#ifdef IN0_UNALIGNED_K
#include "api/dataflow/dataflow_api.h"
#include "ttnn/operations/kernel_helper_functions/pad_tile.hpp"

// pad_last_ktile drains stores before compute or the ring can read the shard.
template <uint32_t in0, uint32_t shard_width>
FORCE_INLINE void pad_in0_ring_shard(uint32_t addr, uint32_t ring_idx, uint32_t shard_height) {
    constexpr uint32_t last_tile = IN0_UNALIGNED_K / tt::constants::TILE_WIDTH;
    constexpr uint32_t last_w = IN0_UNALIGNED_K % tt::constants::TILE_WIDTH;
    constexpr uint32_t tile_height = get_tile_hw(in0) / tt::constants::TILE_WIDTH;
    if (ring_idx == last_tile / shard_width) {
        for (uint32_t row = 0; row < shard_height; ++row) {
            const uint32_t tile = row * shard_width + last_tile % shard_width;
            pad_last_ktile<get_dataformat(in0), last_w, tile_height>(addr + tile * get_tile_size(in0));
        }
    }
}
#endif

// Writes the shard at `addr` to the same address on the next core, unless it is empty, then signals that
// core's ring semaphore. The next core counts shards by the semaphore, so an empty shard is still
// signalled; nothing reads its slot.
FORCE_INLINE void forward_in0_shard(
    const Noc& noc,
    Semaphore<>& signal_sem,
    uint32_t src_addr,
    uint32_t dst_addr,
    uint32_t shard_size_bytes,
    uint32_t next_core_noc_x,
    uint32_t next_core_noc_y,
    bool shard_is_empty) {
    if (!shard_is_empty) {
        const UnicastEndpoint dst_ep;
        noc.async_write(
            CoreLocalMem<uint32_t>(src_addr),
            dst_ep,
            shard_size_bytes,
            {},
            {.noc_x = next_core_noc_x, .noc_y = next_core_noc_y, .addr = dst_addr});
        // Flush the write before issuing the semaphore increment. The write uses the regular write
        // command buffer while the atomic increment uses the AT command buffer; without this flush the
        // atomic can arrive at the destination before the payload, causing the receiver to read stale
        // data.
        noc.async_writes_flushed();
    }
    signal_sem.up(noc, next_core_noc_x, next_core_noc_y, 1);
}
