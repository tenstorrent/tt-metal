// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The Q core's wq_b stream: per K-block, this core's kb_q x C block of wq_b from DRAM (one barrier per block). Run by
// the Q reader or the Q writer (WQB_ON_WRITER): on the writer it never waits behind the qr multicast handshake.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace indexer_fused {

template <uint32_t kb_q, uint32_t C, uint32_t Nq_t, uint32_t tile_bytes, typename Accessor>
FORCE_INLINE void issue_wqb_block(const Accessor& wqb, uint32_t n0, uint32_t kb, uint32_t wdst) {
    for (uint32_t kk = 0; kk < kb_q; ++kk) {
        for (uint32_t j = 0; j < C; ++j) {
            noc_async_read_tile((kb * kb_q + kk) * Nq_t + n0 + j, wqb, wdst + (kk * C + j) * tile_bytes);
        }
    }
}

// `depth` blocks in flight (the CB's slots): block kb is read under transaction id kb % depth + 1 into slot kb % depth
// and pushed after its own barrier; the slot of block kb + depth is reissued once compute has popped block kb.
template <
    uint32_t cb_wqb_block,
    uint32_t kb_q,
    uint32_t C,
    uint32_t Nq_t,
    uint32_t num_k_blocks,
    uint32_t tile_bytes,
    uint32_t depth,
    typename Accessor>
FORCE_INLINE void stream_wqb(const Accessor& wqb, uint32_t n0) {
    static_assert(depth >= 1 && depth < 16, "one NoC transaction id per slot");
    constexpr uint32_t block_tiles = kb_q * C;
    constexpr uint32_t block_bytes = block_tiles * tile_bytes;
    cb_reserve_back(cb_wqb_block, depth * block_tiles);
    const uint32_t base = get_write_ptr(cb_wqb_block);
    auto issue = [&](uint32_t kb) {
        noc_async_read_set_trid(kb % depth + 1);
        issue_wqb_block<kb_q, C, Nq_t, tile_bytes>(wqb, n0, kb, base + (kb % depth) * block_bytes);
    };
    for (uint32_t kb = 0; kb < depth && kb < num_k_blocks; ++kb) {
        issue(kb);
    }
    for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
        noc_async_read_barrier_with_trid(kb % depth + 1);
        cb_push_back(cb_wqb_block, block_tiles);
        if (kb + depth < num_k_blocks) {
            cb_reserve_back(cb_wqb_block, depth * block_tiles);
            issue(kb + depth);
        }
    }
    noc_async_read_set_trid(0);
}

}  // namespace indexer_fused
