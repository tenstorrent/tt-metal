// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pick of the full-vocab Gumbel sampler (models/common/sampling/tt_gumbel.py), one core per device: for every row
// (user) the maximum order key over the candidates of every noise core of every vocab shard, ties to the lowest
// vocab id, written as that row's token (UINT32 / INT32 [1, 1, 1, 32] row-major, one page). A row without any
// candidate (key 0) gets token 0.
// Candidates: UINT32 [1, 1, slots, 64 * shards] row-major after the all-gather (shards = 1: the device's own
// candidate tensor); row s = [shard 0 words 0-63 | shard 1 ...], the (key, id) of row r from core s of shard d at
// words 64 d + 2 r, 64 d + 2 r + 1. Every device of a sampling group gathers the same rows, so they all write the
// same tokens. The rows are read `chunk` at a time into the scratch buffer (chunk rows + the 128-byte token page).
//
// compile-time args: [cb_scr, n_slots, shards, chunk, TensorAccessorArgs(cand), TensorAccessorArgs(tok)]
// runtime args: [cand_addr, tok_addr]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t cand_addr = get_arg_val<uint32_t>(0);
    const uint32_t tok_addr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_scr = get_compile_time_arg_val(0);
    constexpr uint32_t n_slots = get_compile_time_arg_val(1);
    constexpr uint32_t shards = get_compile_time_arg_val(2);
    constexpr uint32_t chunk = get_compile_time_arg_val(3);
    constexpr auto cand_args = TensorAccessorArgs<4>();
    constexpr auto tok_args = TensorAccessorArgs<cand_args.next_compile_time_args_offset()>();
    constexpr uint32_t row_words = 64 * shards;
    constexpr uint32_t row_bytes = row_words * 4;
    static_assert(chunk > 0 && n_slots % chunk == 0, "n_slots must be a multiple of chunk");
    const auto cand = TensorAccessor(cand_args, cand_addr, row_bytes);
    const auto tok = TensorAccessor(tok_args, tok_addr, 128);

    cb_reserve_back(cb_scr, 1);
    const uint32_t base = get_write_ptr(cb_scr);  // [chunk candidate rows: chunk x row_bytes | tokens 128]
    const uint32_t tok_l1 = base + chunk * row_bytes;
    volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1);

    uint32_t best_key[32];
    uint32_t best_id[32];
    for (uint32_t r = 0; r < 32; ++r) {
        best_key[r] = 0;
        best_id[r] = 0xFFFFFFFFu;
    }
    for (uint32_t s0 = 0; s0 < n_slots; s0 += chunk) {
        for (uint32_t c = 0; c < chunk; ++c) {
            noc_async_read(cand.get_noc_addr(s0 + c), base + c * row_bytes, row_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t c = 0; c < chunk; ++c) {
            for (uint32_t d = 0; d < shards; ++d) {
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t w = c * row_words + 64 * d + 2 * r;
                    const uint32_t k = g[w];
                    const uint32_t id = g[w + 1];
                    if (k > best_key[r] || (k == best_key[r] && k != 0 && id < best_id[r])) {
                        best_key[r] = k;
                        best_id[r] = id;
                    }
                }
            }
        }
    }
    for (uint32_t r = 0; r < 32; ++r) {
        out[r] = best_key[r] ? best_id[r] : 0;
    }
    noc_async_write(tok_l1, tok.get_noc_addr(0), 128);
    noc_async_write_barrier();
}
