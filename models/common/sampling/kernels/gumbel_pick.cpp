// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pick of the full-vocab Gumbel sampler (models/common/sampling/tt_gumbel.py), one core per device: for every row
// (user) the maximum order key over the candidates of every noise core of every vocab shard, ties to the lowest
// vocab id.
// - out_tile = 0 (noised candidates): written as that row's token (UINT32 / INT32 [1, 1, 1, 32] row-major, one
//   page). A row without any candidate (key 0) gets token 0.
// - out_tile = 1 (candidates of the maximum pass): the key decoded back to the row's maximum logit M, written to
//   every column of row r of an FP32 32 x 32 tile (one page), which the noise pass subtracts. A row without a
//   candidate or with a non-finite maximum gets M = 0, which leaves its scores as they were.
// Candidates: UINT32 [1, 1, slots, 64 * shards] row-major after the all-gather (shards = 1: the device's own
// candidate tensor); row s = [shard 0 words 0-63 | shard 1 ...], the (key, id) of row r from core s of shard d at
// words 64 d + 2 r, 64 d + 2 r + 1. Every device of a sampling group gathers the same rows, so they all write the
// same output. The rows are read `chunk` at a time into the scratch buffer (chunk rows + the output page).
//
// compile-time args: [cb_scr, n_slots, shards, chunk, out_tile, TensorAccessorArgs(cand), TensorAccessorArgs(out)]
// runtime args: [cand_addr, out_addr]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t cand_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_scr = get_compile_time_arg_val(0);
    constexpr uint32_t n_slots = get_compile_time_arg_val(1);
    constexpr uint32_t shards = get_compile_time_arg_val(2);
    constexpr uint32_t chunk = get_compile_time_arg_val(3);
    constexpr bool out_tile = get_compile_time_arg_val(4) == 1;
    constexpr auto cand_args = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<cand_args.next_compile_time_args_offset()>();
    constexpr uint32_t row_words = 64 * shards;
    constexpr uint32_t row_bytes = row_words * 4;
    constexpr uint32_t out_bytes = out_tile ? 4096 : 128;
    static_assert(chunk > 0 && n_slots % chunk == 0, "n_slots must be a multiple of chunk");
    const auto cand = TensorAccessor(cand_args, cand_addr, row_bytes);
    const auto dst = TensorAccessor(out_args, out_addr, out_bytes);

    cb_reserve_back(cb_scr, 1);
    const uint32_t base = get_write_ptr(cb_scr);  // [chunk candidate rows: chunk x row_bytes | output page]
    const uint32_t out_l1 = base + chunk * row_bytes;
    volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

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
    if constexpr (out_tile) {
        // 32 x 32 FP32 tile: four 16 x 16 faces, face (h, g) = rows 16h..16h+15, columns 16g..16g+15, row-major
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t bits = 0;
            if (best_key[r] != 0) {
                // unsigned key -> signed key -> float bits (the signed-key map is its own inverse)
                const int32_t k = static_cast<int32_t>(best_key[r] ^ 0x80000000u);
                const uint32_t b = static_cast<uint32_t>(k ^ ((k >> 31) & 0x7FFFFFFF));
                bits = ((b >> 23) & 0xFFu) == 0xFFu ? 0 : b;
            }
            const uint32_t row0 = (r / 16) * 512 + (r % 16) * 16;
            for (uint32_t c = 0; c < 16; ++c) {
                out[row0 + c] = bits;
                out[row0 + 256 + c] = bits;
            }
        }
    } else {
        for (uint32_t r = 0; r < 32; ++r) {
            out[r] = best_key[r] ? best_id[r] : 0;
        }
    }
    noc_async_write(out_l1, dst.get_noc_addr(0), out_bytes);
    noc_async_write_barrier();
}
