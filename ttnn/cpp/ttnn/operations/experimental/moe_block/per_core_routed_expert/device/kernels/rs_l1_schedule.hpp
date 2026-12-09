// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Chunk schedule of moe_routed_combine_reduce_scatter's ring reduce-scatter, whose partial sums travel through L1
// ring buffers on the next device (rs_l1_reader / rs_l1_writer / rs_l1_reduction) instead of a DRAM intermediate.
//
// The ring steps and per-chunk roles are those of reduce_scatter_minimal_async's ring kernels (same slices, same
// even / odd chunk split between the directions, same 2- and 3-way adds), so the output is bit-identical. Only the
// order differs: there a worker finishes a ring step before starting the next, so its whole share of a step is in
// flight at once (fine in DRAM, far too much for L1). Here the steps run skewed: in round r the worker handles
// chunk r - i * skew of every step i, later steps first. The receiver handles a partial in its round r + skew, so a
// stream never holds more than about (skew + 1) rounds of chunks, and a ring buffer of that many slots per stream
// keeps every device moving (see slots_needed).
//
// Streams (an L1 ring buffer each, indexed by the sending worker's direction; 1 = forward, which owns the even
// chunks in the first and last steps):
//   rx[1] on a worker of device d: partials from the forward worker of device d - 1
//   rx[0] on a worker of device d: partials from the backward worker of device d + 1
// A forward worker's middle-step partials go to the forward worker of d + 1, a backward worker's to the backward
// worker of d - 1. In the second-to-last step both senders split by parity (even chunks to the forward worker, odd
// to the backward one), and in the last step every worker adds rx[1] (as the intermediate) and rx[0] (as the
// second partial, the reduce-scatter's "output" term) to its own slice.

#pragma once

#include <cstdint>

#include "cpp/ttnn/operations/experimental/ccl/reduce_scatter_common/kernels/common.hpp"

namespace moe_rs_l1 {

constexpr uint32_t NO_STREAM = 0xFFFFFFFF;

struct Chunk {
    uint32_t step;        // ring step i (0 .. ring_size / 2)
    uint32_t unit;        // (batch, channel) unit
    uint32_t tiles_read;  // first tile of the chunk in the worker's row of the slice
    uint32_t tiles;       // tiles in the chunk
    bool even;            // chunk parity (fixed by its position in the slice)
    bool process;         // this worker handles the chunk in this step
    bool reduce;          // add a received partial to it
};

// The ring reduce-scatter's per-step roles (ring_reduce_scatter_minimal_async_reader.cpp).
template <uint32_t ring_size>
inline void chunk_roles(uint32_t i, bool direction, bool even, bool& process, bool& reduce) {
    constexpr uint32_t L = ring_size / 2;
    const bool own = even == direction;  // forward owns the even chunks in the first and last steps
    if (i == 0) {
        process = own;
        reduce = false;
    } else if (i == L) {
        process = own;
        reduce = own;
    } else if (i == 1) {
        process = true;
        reduce = own;
    } else {
        process = true;
        reduce = true;
    }
}

// Receiver side: the stream a reduced chunk's intermediate comes from, and (last step only) its second partial.
template <uint32_t ring_size>
inline uint32_t interm_stream(const Chunk& c, bool direction) {
    return c.step == ring_size / 2 ? 1u : static_cast<uint32_t>(direction);
}
template <uint32_t ring_size>
inline uint32_t interm2_stream(const Chunk& c) {
    return c.step == ring_size / 2 ? 0u : NO_STREAM;
}

// Sender side: direction of the worker (on the next device in this worker's direction) a chunk of step < L goes to.
template <uint32_t ring_size>
inline uint32_t target_worker(const Chunk& c, bool direction) {
    return c.step == ring_size / 2 - 1 ? static_cast<uint32_t>(c.even) : static_cast<uint32_t>(direction);
}

// Slots per stream that keep the skewed schedule deadlock-free: a stream takes at most ring_size / 2 chunks a round
// (one per sending step), and the receiver may be (skew + 1) rounds behind before the sender has to wait for it.
constexpr uint32_t slots_needed(uint32_t ring_size, uint32_t skew) { return (skew + 1) * (ring_size / 2); }

// Calls f(chunk) for every (step, chunk) of the worker, in the skewed order.
template <uint32_t ring_size, uint32_t tile_granularity, uint32_t skew, typename F>
inline void for_each_chunk(
    bool direction,
    uint32_t unit_start,
    uint32_t unit_end,
    uint32_t start_tiles_read,
    uint32_t end_tiles,
    F&& f) {
    constexpr uint32_t L = ring_size / 2;
    uint32_t per_unit = 0;
    for (uint32_t t = start_tiles_read; t < end_tiles;) {
        const auto [even, n] = reduce_scatter_common::chunk_ring_parity<tile_granularity>(t, end_tiles);
        t += n;
        ++per_unit;
    }
    const uint32_t num_chunks = per_unit * (unit_end - unit_start);
    if (num_chunks == 0) {
        return;
    }
    uint32_t cur_unit[L + 1];
    uint32_t cur_tiles[L + 1];
    for (uint32_t i = 0; i <= L; ++i) {
        cur_unit[i] = unit_start;
        cur_tiles[i] = start_tiles_read;
    }
    const uint32_t rounds = num_chunks + L * skew;
    for (uint32_t r = 0; r < rounds; ++r) {
        for (uint32_t s = 0; s <= L; ++s) {
            const uint32_t i = L - s;
            if (r < i * skew || r - i * skew >= num_chunks) {
                continue;
            }
            const auto [even, n] = reduce_scatter_common::chunk_ring_parity<tile_granularity>(cur_tiles[i], end_tiles);
            Chunk c{i, cur_unit[i], cur_tiles[i], n, even, false, false};
            chunk_roles<ring_size>(i, direction, even, c.process, c.reduce);
            f(c);
            cur_tiles[i] += n;
            if (cur_tiles[i] >= end_tiles) {
                cur_tiles[i] = start_tiles_read;
                ++cur_unit[i];
            }
        }
    }
}

}  // namespace moe_rs_l1
