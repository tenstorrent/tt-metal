// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The Q core's wq_b stream: per K-block, this core's kb_q x C block of wq_b from DRAM (one barrier per block). Run by
// the Q reader or the Q writer (WQB_ON_WRITER): on the writer it never waits behind the qr multicast handshake.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace indexer_fused {

// col_stride 1: columns n0 .. n0 + C - 1. col_stride = the DRAM bank count: columns n0 + j * col_stride sit in one bank
// at adjacent slots, read as one C-tile request per k-row.
template <uint32_t kb_q, uint32_t C, uint32_t Nq_t, uint32_t tile_bytes, uint32_t col_stride, typename Accessor>
FORCE_INLINE void issue_wqb_block(const Accessor& wqb, uint32_t n0, uint32_t kb, uint32_t wdst) {
    for (uint32_t kk = 0; kk < kb_q; ++kk) {
        const uint32_t row = (kb * kb_q + kk) * Nq_t + n0;
        if constexpr (col_stride == 1) {
            for (uint32_t j = 0; j < C; ++j) {
                noc_async_read_tile(row + j, wqb, wdst + (kk * C + j) * tile_bytes);
            }
        } else {
            noc_async_read(wqb.get_noc_addr(row), wdst + kk * C * tile_bytes, C * tile_bytes);
        }
    }
}

// `depth` blocks in flight (the CB's slots; the CB holds exactly depth blocks): block j is read under transaction id
// j % depth + 1 into slot j % depth and pushed after its own barrier. Slot j % depth is free once compute has popped
// block j - depth, i.e. once (j - landed + 1) blocks of pages are free.
template <
    uint32_t cb_wqb_block,
    uint32_t kb_q,
    uint32_t C,
    uint32_t Nq_t,
    uint32_t num_k_blocks,
    uint32_t tile_bytes,
    uint32_t depth,
    uint32_t col_stride,
    typename Accessor>
struct WqbStream {
    static_assert(depth >= 1 && depth < 16, "one NoC transaction id per slot");
    static constexpr uint32_t block_tiles = kb_q * C;
    static constexpr uint32_t block_bytes = block_tiles * tile_bytes;

    const Accessor& wqb;
    const uint32_t n0;
    uint32_t base = 0;
    uint32_t issued = 0;
    uint32_t landed = 0;

    FORCE_INLINE WqbStream(const Accessor& wqb_, uint32_t n0_) : wqb(wqb_), n0(n0_) {}

    FORCE_INLINE void prime() {
        cb_reserve_back(cb_wqb_block, depth * block_tiles);
        base = get_write_ptr(cb_wqb_block);
        while (issued < depth && issued < num_k_blocks) {
            issue();
        }
    }

    // Issue the next block if its slot is free; blocking waits for compute to free it.
    FORCE_INLINE bool issue_next(bool blocking) {
        if (issued >= num_k_blocks || issued >= landed + depth) {
            return false;
        }
        const uint32_t pages = (issued - landed + 1) * block_tiles;
        if (blocking) {
            cb_reserve_back(cb_wqb_block, pages);
        } else if (!cb_pages_reservable_at_back(cb_wqb_block, pages)) {
            return false;
        }
        issue();
        return true;
    }

    FORCE_INLINE void refill() {
        while (issue_next(false)) {
        }
    }

    FORCE_INLINE void land(uint32_t kb) {
        while (issued <= kb) {
            issue_next(true);
        }
        noc_async_read_barrier_with_trid(kb % depth + 1);
        cb_push_back(cb_wqb_block, block_tiles);
        ++landed;
    }

    FORCE_INLINE void finish() { noc_async_read_set_trid(0); }

private:
    FORCE_INLINE void issue() {
        noc_async_read_set_trid(issued % depth + 1);
        issue_wqb_block<kb_q, C, Nq_t, tile_bytes, col_stride>(wqb, n0, issued, base + (issued % depth) * block_bytes);
        ++issued;
    }
};

template <
    uint32_t cb_wqb_block,
    uint32_t kb_q,
    uint32_t C,
    uint32_t Nq_t,
    uint32_t num_k_blocks,
    uint32_t tile_bytes,
    uint32_t depth,
    uint32_t col_stride,
    typename Accessor>
FORCE_INLINE void stream_wqb(const Accessor& wqb, uint32_t n0) {
    WqbStream<cb_wqb_block, kb_q, C, Nq_t, num_k_blocks, tile_bytes, depth, col_stride, Accessor> s(wqb, n0);
    s.prime();
    for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
        s.land(kb);
        if (kb + depth < num_k_blocks) {
            s.issue_next(true);
        }
    }
    s.finish();
}

}  // namespace indexer_fused
