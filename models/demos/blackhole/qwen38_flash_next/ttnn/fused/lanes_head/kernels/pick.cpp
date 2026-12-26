// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lanes_head, BRISC: hands the rows in the stage to compute, then each row's largest logit over this core's groups and
// the lowest id that holds it, to the row's core; core r < rows writes row r's page: the value's fp32 bits, the id,
// zeros. Every core runs the program before any pair is sent: gr_span's hub counted them all before it filled the
// stage. Compile-time args: 0 rows, 1 rows of a tile, 2 cores, then TensorAccessorArgs output.  Runtime args: 0 core, 1
// first column tile, 2 groups, 3 column tiles from one to the next.  Common runtime args: 0 output address, then the
// first `rows` cores' NoC (x, y).

#include "../../kernels/settle.h"
#include "api/dataflow/dataflow_api.h"
#include "lanes_head.h"

using namespace lanes_head;

// bf16 bits in the order of their values (a negative zero just below zero), and back.
FORCE_INLINE uint32_t rank_of(uint32_t bits) { return bits & 0x8000 ? 0xFFFF - bits : bits | 0x8000; }
FORCE_INLINE uint32_t bits_of(uint32_t rank) { return rank & 0x8000 ? rank ^ 0x8000 : 0xFFFF - rank; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), tile_rows = get_compile_time_arg_val(1);
    constexpr uint32_t cores = get_compile_time_arg_val(2), face = tile_rows * 16;
    const uint32_t core = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), groups = get_arg_val<uint32_t>(2);
    const uint32_t stride = get_arg_val<uint32_t>(3);
    noc_semaphore_wait_min(words(get_semaphore(SEM_STAGE)), 1);
    cb_reserve_back(CB_X, K_TILES);
    cb_push_back(CB_X, K_TILES);

    uint32_t best[rows] = {}, id[rows] = {};
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(CB_LOGITS, NC);
        invalidate_l1_cache();
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(get_read_ptr(CB_LOGITS));
        for (uint32_t half = 0; half < 2 * NC; ++half, tile += face) {
            for (uint32_t r = 0; r < rows; ++r) {
                const uint16_t* logits = tile + r * 16;
                uint32_t most = best[r];
                for (uint32_t c = 0; c < 16; ++c) {
                    if (const uint32_t rank = rank_of(logits[c]); rank > most) {
                        most = rank;
                        id[r] = (first + g * stride) * 32 + half * 16 + c;
                    }
                }
                best[r] = most;
            }
        }
        cb_pop_front(CB_LOGITS, NC);
    }

    const auto xy = [](uint32_t r, uint32_t addr) {
        return get_noc_addr(get_common_arg_val<uint32_t>(1 + 2 * r), get_common_arg_val<uint32_t>(2 + 2 * r), addr);
    };
    const uint32_t stage = get_write_ptr(CB_PAGE), land = get_write_ptr(CB_LAND);
    volatile tt_l1_ptr uint32_t* page = words(stage);
    for (uint32_t r = 0; r < rows; ++r) {
        page[4 * r] = best[r];
        page[4 * r + 1] = id[r];
    }
    settle(stage + (4 * rows - 3) * 4);
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_write(stage + r * PAIR_BYTES, xy(r, land + core * PAIR_BYTES), 8);
        noc_semaphore_inc(xy(r, get_semaphore(SEM_PAIRS)), 1);
    }
    noc_async_write_barrier();
    if (core < rows) {
        noc_semaphore_wait_min(words(get_semaphore(SEM_PAIRS)), cores);
        invalidate_l1_cache();
        const uint32_t* pairs = reinterpret_cast<const uint32_t*>(land);
        uint32_t most = 0, holder = 0;
        for (uint32_t c = 0; c < cores; ++c, pairs += PAIR_BYTES / 4) {
            if (pairs[0] > most || (pairs[0] == most && pairs[1] < holder)) {
                most = pairs[0];
                holder = pairs[1];
            }
        }
        for (uint32_t w = 2; w < ENTRY_WORDS; ++w) {
            page[w] = 0;
        }
        page[0] = bits_of(most) << 16;
        page[1] = holder;
        settle(stage + 4);
        constexpr auto out_args = TensorAccessorArgs<3>();
        noc_async_write(
            stage, TensorAccessor(out_args, get_common_arg_val<uint32_t>(0)).get_noc_addr(core), ENTRY_WORDS * 4);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
