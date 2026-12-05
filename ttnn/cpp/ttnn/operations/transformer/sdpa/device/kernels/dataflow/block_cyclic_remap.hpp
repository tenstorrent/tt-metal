// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Inverse permutation for a cache striped block-cyclic ("slab") across SP shards. A DeepSeek/MiniMax
// chunked-prefill cache stores, per shard, `[chunk0_local, chunk1_local, ...]`; AllGather over the SP axis
// then yields a shard-major buffer, while the ops index in natural (logical) token order. This maps a
// logical index to its physical position so the gather reads the block-cyclic buffer in place — no host
// reorder. Unit-agnostic (pure index math): each op works in its own granularity — sparse_sdpa in rows,
// sparse_sdpa_msa in blocks, indexer_score in tiles — and bakes chunk_local / both stride gaps as template args.
#pragma once

#include <stdint.h>

namespace tt::block_cyclic {

// x / D for a compile-time D without divu (-mcpu=tt-bh emits it for constant divisors): a multiply-high, an add and
// two shifts, exact for every 32-bit x (Hacker's Delight 10-8, the 33-bit magic number).
template <uint32_t D>
FORCE_INLINE uint32_t div_by(uint32_t x) {
    static_assert(D > 0);
    if constexpr ((D & (D - 1)) == 0) {
        return x / D;
    } else if constexpr (D > (1u << 31)) {
        return x >= D ? 1u : 0u;  // the magic below would need a 2^64 shift
    } else {
        constexpr uint32_t L = 32 - __builtin_clz(D - 1);  // ceil(log2(D)) >= 2
        constexpr uint32_t M = static_cast<uint32_t>((uint64_t{1} << (32 + L)) / D - (uint64_t{1} << 32) + 1);
        const uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(x) * M) >> 32);
        return (t + ((x - t) >> 1)) >> (L - 1);
    }
}

// invP of the (slab, shard) transpose (see file header). The divisors are template (compile-time) args, so
// each divide is a shift or div_by's multiply-high.
template <uint32_t ChunkLocal, uint32_t Sp, uint32_t ShardStrideGap, uint32_t SlabStrideGap>
FORCE_INLINE uint32_t logical_to_chunked_physical(uint32_t n) {
    const uint32_t block_idx = div_by<ChunkLocal>(n);  // = slab*Sp + shard
    const uint32_t slab = div_by<Sp>(block_idx);
    const uint32_t shard = block_idx - slab * Sp;
    return n + shard * ShardStrideGap - slab * SlabStrideGap;
}

// Natural -> physical dispatch. BlockCyclic == false (a contiguous, natural-order cache) folds to the
// identity, so a natural-order cache emits no remap arithmetic.
template <bool BlockCyclic, uint32_t ChunkLocal, uint32_t Sp, uint32_t ShardStrideGap, uint32_t SlabStrideGap>
FORCE_INLINE uint32_t logical_to_physical_page(uint32_t page) {
    if constexpr (BlockCyclic) {
        return logical_to_chunked_physical<ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(page);
    } else {
        return page;
    }
}

}  // namespace tt::block_cyclic
