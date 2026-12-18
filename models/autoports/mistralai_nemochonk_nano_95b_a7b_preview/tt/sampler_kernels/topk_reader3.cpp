// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK), reader (NCRISC), version 3 (NEMOCHONK_SAMPLER_TOPK_WRITER=3): reads as
// topk_reader.cpp, then on the 32 merge cores (core index < 32, row r = core index) helps topk_writer3.cpp:
//   select  the best K groups among the second half of the row's group keys -> mailbox MB_NC, semaphore 1 := 1
//   top-K   once the writer posts the final groups and T (MB_BR, semaphore 2 >= 1): reads groups K/2..K-1 of the
//           row from DRAM, the best K of their values with key >= T -> MB_NC, semaphore 1 := 2
// Common args: logits address, n, G. Per-core args: t0, core index.
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "topk_common.h"

using namespace tk;

void kernel_main() {
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n = get_common_arg_val<uint32_t>(1);
    const uint32_t G = get_common_arg_val<uint32_t>(2);
    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(1);

    cb_reserve_back(CB_S, 1);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_S));
    for (uint32_t i = 0; i < TILE / 4; ++i) {
        s[i] = 0x3F803F80u;
    }
    cb_push_back(CB_S, 1);

    const InterleavedAddrGen<true> g = {.bank_base_address = logits_addr, .page_size = TILE};
    {
        DeviceZoneScopedN("TK-READ");
        for (uint32_t b = 0; b < n; b += 8) {
            cb_reserve_back(CB_IN, 8);
            const uint32_t l1 = get_write_ptr(CB_IN);
            for (uint32_t j = 0; j < 8; ++j) {
                noc_async_read(g.get_noc_addr(t0 + b + j), l1 + j * TILE, TILE);
            }
            noc_async_read_barrier();
            cb_push_back(CB_IN, 8);
        }
    }
    if (me >= 32) {
        return;
    }

    const uint32_t r = me;
    volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* s2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    noc_semaphore_wait_min(s0, G);
    barrier();
    const uint32_t total = G * n;
    const uint32_t scr = get_write_ptr(CB_MSCR);
    uint32_t* mb = reinterpret_cast<uint32_t*>(scr + MB_NC);
    {
        DeviceZoneScopedN("TK-SEL2");
        uint32_t best[K];
        uint32_t cnt = 0;
        select_pairs(reinterpret_cast<const uint32_t*>(get_write_ptr(CB_LAND)), total / 4, total / 2, best, cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            mb[i] = best[i];
        }
        mb[K] = cnt;
    }
    barrier();
    *s1 = 1;

    noc_semaphore_wait_min(s2, 1);
    barrier();
    const uint32_t* posted = reinterpret_cast<const uint32_t*>(scr + MB_BR);
    uint32_t tile[K];
    for (uint32_t q = 0; q < K; ++q) {
        tile[q] = posted[q];
    }
    const uint32_t T = posted[K];
    {
        DeviceZoneScopedN("TK-TOP2");
        read_groups(g, scr, r, tile, K / 2, K);
        noc_async_read_barrier();
        barrier();
        uint32_t top[K];
        uint32_t tc = 0;
        top_runs(scr, r, tile, K / 2, K, T, top, tc);
        for (uint32_t i = 0; i < tc; ++i) {
            mb[i] = top[i];
        }
        mb[K] = tc;
    }
    barrier();
    *s1 = 2;
}
