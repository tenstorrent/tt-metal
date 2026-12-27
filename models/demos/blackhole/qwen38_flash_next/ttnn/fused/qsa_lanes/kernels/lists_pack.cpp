// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes select, a pack core (lists.h), both data-movement RISCs: 2 PIECE entries of one row; NCRISC reads them.
// Compile-time args: 0 score row bytes, then TensorAccessorArgs scores, ids.  Runtime args: 0 scores, 1 ids addresses,
// 2 row, 3 pack core of the row, 4 row of its link, 5-6 the hub's, 7-8 the landing core's, 9-10 the first hub's NoC (x,
// y), 11 the first hub's started count, 12 the row among the landing core's.
#include "../../kernels/settle.h"
#include "api/dataflow/dataflow_api.h"
#include "lists.h"

void kernel_main() {
    constexpr uint32_t score_bytes = get_compile_time_arg_val(0), ids_bytes = 2 * PIECE * 4;
    const uint32_t row = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3) * 2 * PIECE;
#if defined(COMPILE_FOR_NCRISC)
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(10), get_arg_val<uint32_t>(11)), 1);
    constexpr auto scores_args = TensorAccessorArgs<1>();
    constexpr auto ids_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    const auto scores = TensorAccessor(scores_args, get_arg_val<uint32_t>(0));
    const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(1));
    cb_reserve_back(CB_IN, 1);
    const uint32_t in = get_write_ptr(CB_IN);
    noc_async_read(ids.get_noc_addr(row, first * 4), in, ids_bytes);
    noc_async_read(scores.get_noc_addr(row), in + ids_bytes, score_bytes);
    noc_async_read_barrier();
    cb_push_back(CB_IN, 1);
    constexpr uint32_t half = 0;
#else
    cb_wait_front(CB_IN, 1);
    const uint32_t in = get_read_ptr(CB_IN);
    constexpr uint32_t half = PIECE;
#endif
    invalidate_l1_cache();
    const uint32_t* id = reinterpret_cast<const uint32_t*>(in) + half;
    const uint16_t* score = reinterpret_cast<const uint16_t*>(in + ids_bytes);
    const uint32_t packed = get_write_ptr(CB_WORDS) + half * 4;
    uint32_t* word = reinterpret_cast<uint32_t*>(packed);
    for (uint32_t k = 0; k < PIECE; ++k) {
        const uint32_t block = id[k];
        word[k] = block == 0xFFFFFFFFu ? 0xFFFFu : ((uint32_t{score[block]} + 1) << 16) | block;
    }
    asm volatile("" ::: "memory");
    settle(packed + (PIECE - 1) * 4);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GO)), 1);
    const uint32_t hub_x = get_arg_val<uint32_t>(5), hub_y = get_arg_val<uint32_t>(6);
    const uint32_t land_x = get_arg_val<uint32_t>(7), land_y = get_arg_val<uint32_t>(8);
    const uint32_t to = get_write_ptr(CB_LAND) + (first + half) * 4;
    noc_async_write(packed, get_noc_addr(hub_x, hub_y, to + get_arg_val<uint32_t>(4) * LIST_BYTES), PIECE * 4);
    noc_async_write(packed, get_noc_addr(land_x, land_y, to + get_arg_val<uint32_t>(12) * LIST_BYTES), PIECE * 4);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(SEM_PIECES)), 1);
    noc_semaphore_inc(get_noc_addr(land_x, land_y, get_semaphore(SEM_PIECES)), 1);
    noc_async_atomic_barrier();
#if defined(COMPILE_FOR_BRISC)
    cb_pop_front(CB_IN, 1);
#endif
}
