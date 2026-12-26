// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes candidates (both data-movement RISCs, one core per row): the row's local top-512 as words
// (score key << 16) | local block, best first.  The key is the bf16 score's bits + 1 (scores are sums of relus, so
// their bits order them) and 0 with block 0xFFFF for the top-k's missing entries.  NCRISC loads the row and packs
// entries 0..255, BRISC 256..511.  Compile-time args: 0 score row bytes, then TensorAccessorArgs scores, ids, output.
// Runtime args: 0 scores, 1 ids, 2 output addresses, 3 row.
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint32_t cb_in = 0, cb_out = 1, half = 256;
    constexpr uint32_t score_bytes = get_compile_time_arg_val(0);
    constexpr auto scores_args = TensorAccessorArgs<1>();
    constexpr auto ids_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    const uint32_t row = get_arg_val<uint32_t>(3);
#if defined(COMPILE_FOR_NCRISC)
    const auto scores = TensorAccessor(scores_args, get_arg_val<uint32_t>(0));
    const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(1));
    cb_reserve_back(cb_in, 1);
    const uint32_t in = get_write_ptr(cb_in);
    noc_async_read(ids.get_noc_addr(row), in, 2 * half * 4);
    noc_async_read(scores.get_noc_addr(row), in + 2 * half * 4, score_bytes);
    noc_async_read_barrier();
    cb_push_back(cb_in, 1);
    constexpr uint32_t first = 0;
#else
    cb_wait_front(cb_in, 1);
    const uint32_t in = get_read_ptr(cb_in);
    constexpr uint32_t first = half;
#endif
    invalidate_l1_cache();
    const uint32_t* id = reinterpret_cast<const uint32_t*>(in) + first;
    const uint16_t* score = reinterpret_cast<const uint16_t*>(in + 2 * half * 4);
    const uint32_t packed = get_write_ptr(cb_out) + first * 4;
    uint32_t* word = reinterpret_cast<uint32_t*>(packed);
    for (uint32_t k = 0; k < half; ++k) {
        const uint32_t block = id[k];
        word[k] = block == 0xFFFFFFFFu ? 0xFFFFu : ((uint32_t{score[block]} + 1) << 16) | block;
    }
    asm volatile("" ::: "memory");
    settle(packed + (half - 1) * 4);
    noc_async_write(packed, out.get_noc_addr(row, first * 4), half * 4);
    noc_async_write_barrier();
#if defined(COMPILE_FOR_BRISC)
    cb_pop_front(cb_in, 1);
#endif
}
