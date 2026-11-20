// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The index query's assembly in program P1 of a full-indexer layer (fused/layer_attn/program.py; PLAN.md section
// 21.3), on the idx core, the same source on both data-movement processors (compile-time arg 0: 0 on processor 0 /
// NoC 0, 1 on processor 1 / NoC 1), `users` token rows each. No circular buffer, no compute kernel.
//
// What lands on this core with Xa: every chip h's 4 row tiles of index head h's query for the pass's token rows
// (2,048 B at 8 token rows, at landing + h * that), each chip's arrival counted in word A_IDX; chip 22's pool tile,
// the head weights [token rows x 32 heads], counted in word A_IDXW.
//   processor 0: waits (bounded) for the arrivals, takes the counts off, releases processor 1 (word A_IDXGO: an
//                atomic of this core on itself; processor 1 takes it off the same way on its own NoC).
//   both:        per token row u of theirs: the 256 pieces of 32 B (chip h, tile t, half f, row u -> tile t, face
//                2 (h / 16) + f, row h % 16: attn_idx_rows.hpp, the same text the host test compiles) into the row's
//                buffer in this core's arena; the 4 tiles to user u's 4 pages of the scan's query tensor (DRAM,
//                interleaved: page 4 u + t); row u of the head-weight tile (2 x 32 B: the 32 BF16 multipliers) to
//                bytes 64..127 of user u's page of the scan's step tensor (its words 16..31; the other bytes of the
//                page are the host's). The writes are drained before the kernel ends: the scan is this chip's next
//                program and reads both tensors from DRAM at its start.
// A wait that runs out leaves its code in this core's status word and the kernel carries on with what the landing
// holds (the scan then runs on a query that is partly the step before's: wrong ids, nothing waits for ever).
// Processor 1's bound is three of processor 0's, which makes two bounded waits before it releases.
//
// Compile-time args: part (0 | 1), its first token row, its token rows, token rows of a row tile (8).
// Runtime args: chips whose index-query tiles to wait for, head-weight tiles to wait for (0 | 1), the landing's
// address, the head-weight tile's, the rows' query buffers' (8,192 B a token row), the rows' multiplier words' (64 B
// a token row), the scan's query tensor's address, its step tensor's.
// Stamps (HY4L_TIMING): processor 0: 0 start, 1 arrivals complete, 2 its rows written (drained); processor 1: 3
// released, 4 its rows written (drained).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#include "attn_common.hpp"
#include "attn_idx_rows.hpp"

constexpr uint32_t part = get_compile_time_arg_val(0);
constexpr uint32_t first_user = get_compile_time_arg_val(1);
constexpr uint32_t users = get_compile_time_arg_val(2);
constexpr uint32_t rows = get_compile_time_arg_val(3);

namespace {
constexpr uint32_t A_IDX = 0;     // chips whose index-query tiles are in the landing (Xa; counted by the fabric)
constexpr uint32_t A_IDXW = 2;    // the head-weight tile has landed (Xa)
constexpr uint32_t A_IDXGO = 10;  // processor 0 -> processor 1: the landing is complete
constexpr uint32_t ST_IDX = 0xDFu << 24;    // index-query tiles missing (low bits: the arrivals seen)
constexpr uint32_t ST_IDXW = 0xE0u << 24;   // the head-weight tile missing
constexpr uint32_t ST_IDXGO = 0xE1u << 24;  // processor 1 was not released
constexpr uint32_t TILE16 = 2048;           // a standard BF16 tile
constexpr uint32_t STEP_PAGE = 128;         // a user's page of the scan's step tensor
constexpr uint32_t MULT_BYTES = 64;         // its words 16..31

FORCE_INLINE uint64_t dram_page(uint32_t base, uint32_t page, uint32_t page_bytes, uint32_t offset) {
    return get_noc_addr_from_bank_id<true>(page % NUM_DRAM_BANKS, base + (page / NUM_DRAM_BANKS) * page_bytes + offset);
}
}  // namespace

void kernel_main() {
    const uint32_t n_idx = get_arg_val<uint32_t>(0);
    const uint32_t n_w = get_arg_val<uint32_t>(1);
    const uint32_t landing = get_arg_val<uint32_t>(2);
    const uint32_t weights = get_arg_val<uint32_t>(3);
    const uint32_t work = get_arg_val<uint32_t>(4);
    const uint32_t mult = get_arg_val<uint32_t>(5);
    const uint32_t qt_addr = get_arg_val<uint32_t>(6);
    const uint32_t step_addr = get_arg_val<uint32_t>(7);

    if constexpr (part == 0) {
        hy4l::stamp(0);
        if (hy4a::wait_word(A_IDX, n_idx, ST_IDX)) {
            hy4a::take_word(A_IDX, n_idx);
        }
        if (n_w != 0 && hy4a::wait_word(A_IDXW, n_w, ST_IDXW)) {
            hy4a::take_word(A_IDXW, n_w);
        }
        hy4l::stamp(1);
        noc_semaphore_inc(get_noc_addr(hy4a::word_addr(A_IDXGO)), 1);
        noc_async_atomic_barrier();
    } else {
        volatile tt_l1_ptr uint32_t* go = hy4a::word(A_IDXGO);
        uint32_t seen = 0;
        for (uint32_t round = 0; round < 3 && seen == 0; ++round) {
            for (uint32_t polls = 0; polls < HY4L_WAIT_LIMIT && seen == 0; ++polls) {
                invalidate_l1_cache();
                seen = go[0];
            }
        }
        if (seen != 0) {
            hy4a::take_word(A_IDXGO, 1);
        } else {
            hy4a::fail(ST_IDXGO, 0);
        }
        hy4l::stamp(3);
    }

    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landing);
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(weights);
    for (uint32_t k = 0; k < users; ++k) {
        const uint32_t u = first_user + k;
        const uint32_t query = work + u * idx_rows::QUERY_WORDS * 4;
        const uint32_t words = mult + u * MULT_BYTES;
        idx_rows::assemble(src, rows, u, reinterpret_cast<volatile tt_l1_ptr uint32_t*>(query));
        idx_rows::multipliers(w, rows, u, reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words));
        for (uint32_t t = 0; t < idx_rows::TILES; ++t) {
            noc_async_write(query + t * TILE16, dram_page(qt_addr, u * idx_rows::TILES + t, TILE16, 0), TILE16);
        }
        noc_async_write(words, dram_page(step_addr, u, STEP_PAGE, 4 * idx_rows::STEP_MULTIPLIER_WORD), MULT_BYTES);
    }
    noc_async_write_barrier();
    hy4l::stamp(part == 0 ? 2 : 4);
}
