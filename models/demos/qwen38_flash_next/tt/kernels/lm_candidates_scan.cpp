// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Sampling candidates from the LM head's logits, stage 1 of 2 (TEN-115 2A, tt/lm_head_topk.py LMCandidatesOp; its
// emulate_scan is this loop in torch). Each core (BRISC) scans a contiguous range of the logits' column tiles (fp32
// TILE [1, 1, users, part], users <= 16: rows 0 .. users - 1 of a tile are the first users * 64 bytes of faces 0 and 1)
// and keeps, per user, its K best columns by the exact fp32 order key (ties: the lower column, which comes first).
// It writes its list, per user K (column, fp32 bits) pairs, best first (empty entries: column NO_ID), as page
// `list_index` of the lists buffer; lm_candidates_merge.cpp merges the lists.
//
// compile-time args: [users, K, W (columns), tiles_per_batch, cb_scratch, list_page_bytes]
// common runtime args: [logits_addr, lists_addr]
// runtime args: [first tile, tiles, list index]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t TILE = 32, FACE = 16;
constexpr uint32_t TILE_BYTES = TILE * TILE * 4;  // fp32
constexpr uint32_t FACE_BYTES = FACE * FACE * 4;
constexpr uint32_t ROW_BYTES = FACE * 4;  // one face row
constexpr uint32_t NO_ID = 0x80000000u;

// fp32 bits -> an unsigned key with the values' order (-0 == +0)
FORCE_INLINE uint32_t order_key(uint32_t b) {
    if (b == 0x80000000u) {
        b = 0;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t W = get_compile_time_arg_val(2);
    constexpr uint32_t tiles_per_batch = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(4);
    constexpr uint32_t list_page_bytes = get_compile_time_arg_val(5);
    static_assert(users >= 1 && users <= FACE, "the users must be rows of the first faces");
    static_assert(list_page_bytes == users * K * 8, "list page: (column, bits) x K per user");
    constexpr uint32_t rows_bytes = users * ROW_BYTES;
    constexpr uint32_t span = (rows_bytes + 63) & ~63u;  // the 64-byte aligned read of rows 0 .. users - 1
    constexpr uint32_t batch_bytes = tiles_per_batch * 2 * span;

    const InterleavedAddrGen<true> s_logits = {
        .bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = TILE_BYTES};
    const InterleavedAddrGen<true> s_lists = {
        .bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = list_page_bytes};
    const uint32_t tile0 = get_arg_val<uint32_t>(0);
    const uint32_t n_tiles = get_arg_val<uint32_t>(1);
    const uint32_t list_index = get_arg_val<uint32_t>(2);

    // scratch: [batch of rows | keys (users x K) | the list page: per user K columns then K bits]
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t list_addr = scr + batch_bytes + users * K * 4;  // 64-byte aligned (K is a multiple of 16)
    volatile tt_l1_ptr uint32_t* keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + batch_bytes);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_addr);
    for (uint32_t i = 0; i < users * K; ++i) {
        keys[i] = 0;  // below every value's key
    }
    for (uint32_t u = 0; u < users; ++u) {
        for (uint32_t j = 0; j < K; ++j) {
            list[u * 2 * K + j] = NO_ID;
            list[u * 2 * K + K + j] = 0;
        }
    }

    for (uint32_t t0 = 0; t0 < n_tiles; t0 += tiles_per_batch) {
        const uint32_t nb = n_tiles - t0 < tiles_per_batch ? n_tiles - t0 : tiles_per_batch;
        for (uint32_t i = 0; i < nb; ++i) {
            const uint64_t tile = s_logits.get_noc_addr(tile0 + t0 + i);
            noc_async_read(tile, scr + 2 * i * span, span);                     // face 0: columns 0 .. 15
            noc_async_read(tile + FACE_BYTES, scr + (2 * i + 1) * span, span);  // face 1: columns 16 .. 31
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < nb; ++i) {
            const uint32_t col0 = (tile0 + t0 + i) * TILE;
            for (uint32_t u = 0; u < users; ++u) {
                volatile tt_l1_ptr uint32_t* k_ = keys + u * K;
                volatile tt_l1_ptr uint32_t* ids = list + u * 2 * K;
                volatile tt_l1_ptr uint32_t* bits = ids + K;
                for (uint32_t c = 0; c < TILE && col0 + c < W; ++c) {
                    const uint32_t f = c / FACE;
                    const uint32_t v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        scr + (2 * i + f) * span + u * ROW_BYTES)[c % FACE];
                    const uint32_t key = order_key(v);
                    if (key <= k_[K - 1]) {
                        continue;  // not above the K-th (an equal key has a lower column already)
                    }
                    uint32_t p = K - 1;
                    while (p > 0 && k_[p - 1] < key) {
                        k_[p] = k_[p - 1];
                        ids[p] = ids[p - 1];
                        bits[p] = bits[p - 1];
                        --p;
                    }
                    k_[p] = key;
                    ids[p] = col0 + c;
                    bits[p] = v;
                }
            }
        }
    }
    noc_async_write(list_addr, s_lists.get_noc_addr(list_index), list_page_bytes);
    noc_async_write_barrier();
}
