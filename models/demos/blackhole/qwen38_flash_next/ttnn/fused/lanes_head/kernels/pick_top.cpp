// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lanes_head, BRISC, for a sampler: pick.cpp with each row's `top` largest logits in place of the largest. An entry is
// one word, the logit's rank << 16 | 0xFFFF - id, so a larger word is a larger logit and among equals the lower id.
// Every core keeps its own sorted list a row; core r < rows merges row r's lists into row r's page, `top` entries,
// descending. Compile-time args: 0 rows, 1 rows of a tile, 2 cores, 3 top, then TensorAccessorArgs output.  Runtime
// args as pick.cpp's.

#include "../../kernels/settle.h"
#include "api/dataflow/dataflow_api.h"
#include "lanes_head.h"

using namespace lanes_head;

constexpr uint32_t rows = get_compile_time_arg_val(0), tile_rows = get_compile_time_arg_val(1);
constexpr uint32_t cores = get_compile_time_arg_val(2), top = get_compile_time_arg_val(3);

FORCE_INLINE uint32_t rank_of(uint32_t bits) { return bits & 0x8000 ? 0xFFFF - bits : bits | 0x8000; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// `entry` > list[top - 1] into the descending `list`, whose last entry leaves it.
FORCE_INLINE void insert(uint32_t* list, uint32_t entry) {
    uint32_t* at = list + top - 1;
    while (at != list && at[-1] < entry) {
        at[0] = at[-1];
        --at;
    }
    *at = entry;
}

void kernel_main() {
    constexpr uint32_t face = tile_rows * 16, list_bytes = top * 4;
    const uint32_t core = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), groups = get_arg_val<uint32_t>(2);
    const uint32_t stride = get_arg_val<uint32_t>(3);
    noc_semaphore_wait_min(words(get_semaphore(SEM_STAGE)), 1);
    cb_reserve_back(CB_X, K_TILES);
    cb_push_back(CB_X, K_TILES);

    uint32_t best[rows][top] = {};
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(CB_LOGITS, NC);
        invalidate_l1_cache();
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(get_read_ptr(CB_LOGITS));
        for (uint32_t half = 0; half < 2 * NC; ++half, tile += face) {
            const uint32_t last = 0xFFFF - ((first + g * stride) * 32 + half * 16);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint16_t* logits = tile + r * 16;
                uint32_t* list = best[r];
                uint32_t least = list[top - 1];
                for (uint32_t c = 0; c < 16; ++c) {
                    if (const uint32_t entry = rank_of(logits[c]) << 16 | (last - c); entry > least) {
                        insert(list, entry);
                        least = list[top - 1];
                    }
                }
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
        for (uint32_t i = 0; i < top; ++i) {
            page[r * top + i] = best[r][i];
        }
    }
    settle(stage + rows * list_bytes - 4);
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_write(stage + r * list_bytes, xy(r, land + core * list_bytes), list_bytes);
        noc_semaphore_inc(xy(r, get_semaphore(SEM_PAIRS)), 1);
    }
    noc_async_write_barrier();
    if (core < rows) {
        noc_semaphore_wait_min(words(get_semaphore(SEM_PAIRS)), cores);
        invalidate_l1_cache();
        uint32_t* list = best[core];  // this core's own entries are in it
        for (uint32_t c = 0; c < cores; ++c) {
            const uint32_t* other = reinterpret_cast<const uint32_t*>(land + c * list_bytes);
            for (uint32_t i = 0; c != core && i < top && other[i] > list[top - 1]; ++i) {
                insert(list, other[i]);
            }
        }
        for (uint32_t i = 0; i < top; ++i) {
            page[i] = list[i];
        }
        settle(stage + list_bytes - 4);
        constexpr auto out_args = TensorAccessorArgs<4>();
        noc_async_write(
            stage, TensorAccessor(out_args, get_common_arg_val<uint32_t>(0)).get_noc_addr(core), list_bytes);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
