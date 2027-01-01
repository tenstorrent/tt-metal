// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// The kernels of math_same.py. Compute: a row of INNER tiles times a matrix of INNER x COLS tiles, CALLS block products
// added up in 32-bit Dest, the same ones every round. BRISC: reads the launch's matrices from DRAM into L1 first.
// NCRISC: every result has to have the bits of the core's first one; the host compares the cores and chips.
#include <cstdint>
constexpr uint32_t A = 0, B = 1, RESULT = 16, FIRST = 24, GO = 25, COLS = 8;
constexpr uint32_t INNER = get_compile_time_arg_val(0), CALLS = get_compile_time_arg_val(1);
// the runtime arguments, as in math_same.py
enum { ARG_ROUNDS, ARG_LAUNCH, ARG_STRIDE, ARG_OUT, ARG_BANKS, ARG_SET, ARG_FROM_A, ARG_FROM_B };

#ifdef COMPILE_FOR_TRISC
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    const uint32_t rounds = get_arg_val<uint32_t>(ARG_ROUNDS), stride = get_arg_val<uint32_t>(ARG_STRIDE);
    compute_kernel_hw_startup<SrcOrder::Reverse>(A, B, RESULT);
    matmul_block_init(A, B, 0, COLS, 1, INNER);
    cb_wait_front(A, INNER);
    cb_wait_front(B, INNER * COLS);
    for (uint32_t round = 0; round < rounds; ++round) {
        cb_wait_front(GO, 1);
        cb_pop_front(GO, 1);
        tile_regs_acquire();
        for (uint32_t i = 0, a = 0, b = 0; i < CALLS; ++i) {
            matmul_block(A, B, a, b * COLS, 0, 0, COLS, 1, INNER);
            a = (a + 1) % INNER;
            b = (b + stride) % INNER;  // stride is odd and INNER a power of 2: every tile takes part
        }
        tile_regs_commit();
        cb_reserve_back(RESULT, COLS);
        tile_regs_wait();
        for (uint32_t i = 0; i < COLS; ++i) {
            pack_tile(i, RESULT);
        }
        tile_regs_release();
        cb_push_back(RESULT, COLS);
    }
}
#else
#include "api/dataflow/dataflow_api.h"

#ifdef COMPILE_FOR_BRISC
static void load(uint32_t cb, uint32_t tiles, uint32_t from) {
    const uint32_t banks = get_arg_val<uint32_t>(ARG_BANKS), bytes = get_tile_size(cb), to = get_write_ptr(cb);
    const uint32_t first = get_arg_val<uint32_t>(ARG_SET) * tiles;
    cb_reserve_back(cb, tiles);
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t page = first + i;
        noc_async_read(get_noc_addr_from_bank_id<true>(page % banks, from + page / banks * bytes), to + i * bytes, bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb, tiles);
}
void kernel_main() {
    load(A, INNER, get_arg_val<uint32_t>(ARG_FROM_A));
    load(B, INNER * COLS, get_arg_val<uint32_t>(ARG_FROM_B));
}
#else
using Words = volatile tt_l1_ptr uint32_t*;
enum { ROUNDS, HASH, BAD_ROUNDS, BAD_WORDS, ROUND, INDEX, GOT, WANT, INPUTS, LAUNCH };  // as in math_same.py

static uint32_t hash_of(Words words, uint32_t n, uint32_t hash = 0) {
    for (uint32_t i = 0; i < n; ++i) {
        hash = (hash ^ words[i]) * 0x01000193;
        hash ^= hash >> 16;  // or two flipped sign bits would cancel out
    }
    return hash;
}
void kernel_main() {
    constexpr uint32_t WORDS = COLS * 1024;
    const uint32_t rounds = get_arg_val<uint32_t>(ARG_ROUNDS);
    const Words out = reinterpret_cast<Words>(get_arg_val<uint32_t>(ARG_OUT));
    const Words first = reinterpret_cast<Words>(get_write_ptr(FIRST));
    for (uint32_t i = 0; i < 16; ++i) {
        out[i] = 0;
    }
    cb_reserve_back(GO, 2);
    cb_push_back(GO, 2);  // two rounds under way at most
    for (uint32_t round = 0; round < rounds; ++round) {
        cb_wait_front(RESULT, COLS);
        const Words result = reinterpret_cast<Words>(get_read_ptr(RESULT));
        invalidate_l1_cache();
        const uint32_t hash = hash_of(result, WORDS);
        if (round == 0) {
            for (uint32_t i = 0; i < WORDS; ++i) {
                first[i] = result[i];
            }
            out[HASH] = hash;
        } else if (hash != out[HASH]) {
            ++out[BAD_ROUNDS];
            for (uint32_t i = 0; i < WORDS; ++i) {
                if (result[i] != first[i] && !out[BAD_WORDS]++) {
                    out[ROUND] = round;
                    out[INDEX] = i;
                    out[GOT] = result[i];
                    out[WANT] = first[i];
                }
            }
        }
        cb_pop_front(RESULT, COLS);
        if (round + 2 < rounds) {
            cb_reserve_back(GO, 1);
            cb_push_back(GO, 1);
        }
        out[ROUNDS] = round + 1;
    }
    // the matrices as they are in L1 now: a core that differs here had wrong inputs, not wrong math
    const uint32_t a = hash_of(reinterpret_cast<Words>(get_write_ptr(A)), INNER * get_tile_size(A) / 4);
    out[INPUTS] = hash_of(reinterpret_cast<Words>(get_write_ptr(B)), INNER * COLS * get_tile_size(B) / 4, a);
    out[LAUNCH] = get_arg_val<uint32_t>(ARG_LAUNCH);
}
#endif
#endif
