// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#include "tile_hash_units.hpp"

namespace {

inline uint32_t rotl(uint32_t x, uint32_t r) { return (x << r) | (x >> (32 - r)); }

}  // namespace

// Folds the 32 lane hashes the compute kernel left in each packed UInt32 tile into one uint32 per input tile, and
// writes each work unit's results to its place in the output row. Lane L's hash sits at word (L / 8) * 16 + 2 * (L % 8)
// of the packed tile (sfpi vector 0: face 0, rows 0-3, even columns). The fold is MurmurHash3_x86_32 (seed 0) of the
// 32 lane hashes in lane order. Each of its steps is a bijection of the running state and of the lane hash, so a
// change in one lane always shows; being non-linear and order-dependent, it also keeps tiles whose lanes all hash
// alike (a tile of one repeated value) apart, which a xor of the lanes cannot.
void kernel_main() {
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t C = get_arg(args::C);
    constexpr uint32_t chunks_per_row = get_arg(args::chunks_per_row);
    const uint32_t start_unit = get_arg(args::start_unit);
    const uint32_t num_units = get_arg(args::num_units);

    Noc noc;
    DataflowBuffer dfb_out(dfb::out);
    // volatile, so each store reaches L1 in program order, before the NoC write that reads it.
    Scratchpad<volatile uint32_t> hashes(scratch::hashes);
    const auto dst = TensorAccessor(tensor::dst);

    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        const TileHashUnit unit = tile_hash_unit<Wt, C, chunks_per_row>(u);
        // The previous unit's write reads this scratchpad; it must have left L1 before the scratchpad is refilled.
        noc.async_writes_flushed();
        for (uint32_t t = 0; t < unit.num_tiles; ++t) {
            dfb_out.wait_front(1);
            invalidate_l1_cache();
            const CoreLocalMem<volatile uint32_t> words(dfb_out.get_read_ptr());
            uint32_t s = 0;
#pragma GCC unroll 8
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t k = rotl(words[(lane / 8) * 16 + 2 * (lane % 8)] * 0xCC9E2D51u, 15) * 0x1B873593u;
                s = rotl(s ^ k, 13) * 5 + 0xE6546B64u;
            }
            s ^= 32 * sizeof(uint32_t);  // MurmurHash3's length term: 128 bytes
            s ^= s >> 16;
            s *= 0x85EBCA6Bu;
            s ^= s >> 13;
            s *= 0xC2B2AE35u;
            s ^= s >> 16;
            hashes[t] = s;
            dfb_out.pop_front(1);
        }
        noc.async_write(
            hashes,
            dst,
            unit.num_tiles * sizeof(uint32_t),
            {.offset_bytes = 0},
            {.page_id = unit.row, .offset_bytes = unit.col0 * static_cast<uint32_t>(sizeof(uint32_t))});
    }
    noc.async_write_barrier();
}
