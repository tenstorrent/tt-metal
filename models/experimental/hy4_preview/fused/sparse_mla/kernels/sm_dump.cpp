// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Test-only consumer of the converter's K tiles: writes every valid slab to a TILE tensor [USERS * TOPK, DH] BF16
// (row = user * TOPK + list position), so the host can compare the rows the reader delivers with the host unpack
// of the same storage rows. The attention program replaces this kernel with the multicast sender (sm_mcast.cpp).
// SM_DROP (stage timing): the chunks are popped and not written anywhere.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#include "sm_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
    constexpr uint32_t cb_hdr = get_named_compile_time_arg_val("cb_hdr");
    constexpr uint32_t USERS = get_named_compile_time_arg_val("users");
    constexpr uint32_t GROUPS = get_named_compile_time_arg_val("groups");
    constexpr uint32_t CHUNK = get_named_compile_time_arg_val("chunk_rows");
    constexpr uint32_t TOPK = get_named_compile_time_arg_val("topk");
    constexpr uint32_t DHt = get_named_compile_time_arg_val("dht");
    constexpr uint32_t SLABS = CHUNK / sm::TILE_ROWS;

    constexpr auto sel_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();

    const uint32_t block = get_arg_val<uint32_t>(0);
    const uint32_t sel_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    const auto sel = TensorAccessor(sel_args, sel_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_k);

    cb_reserve_back(cb_hdr, 1);
    volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hdr));
    noc_async_read(sel.get_noc_addr(0), reinterpret_cast<uint32_t>(hdr), USERS * sizeof(uint32_t));
    noc_async_read_barrier();
    uint32_t counts[sm::MAX_USERS];
    for (uint32_t u = 0; u < USERS; ++u) {
        counts[u] = hdr[u];
    }

    sm::for_each_chunk<USERS, GROUPS, CHUNK>(counts, block, [&](uint32_t u, uint32_t c, uint32_t valid) {
        cb_wait_front(cb_k, SLABS * DHt);
        const uint32_t src = get_read_ptr(cb_k);
        const uint32_t slabs = sm::ceil_div(valid, sm::TILE_ROWS);
        const uint32_t first_page = ((u * TOPK + c * CHUNK) / sm::TILE_ROWS) * DHt;
#ifndef SM_DROP
        for (uint32_t t = 0; t < slabs * DHt; ++t) {
            noc_async_write(src + t * tile_bytes, out.get_noc_addr(first_page + t), tile_bytes);
        }
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_k, SLABS * DHt);
    });
}
