// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK), writer + merge (BRISC), version 3 (NEMOCHONK_SAMPLER_TOPK_WRITER=3, with
// topk_reader3.cpp). As topk_writer2.cpp (same staging, exactness argument and outputs), with both merge scans split
// between the merge core's two RISCs (job topk2 zones of version 2: select 29.6 us, top-32 14.6 us, on BRISC alone):
//   select  BRISC the first half of the row's group keys, NCRISC the second (mailbox MB_NC, semaphore 1 >= 1); merge
//   top-32  BRISC posts the final 32 groups and T (MB_BR, semaphore 2 := 1); BRISC reads and scans groups 0..15,
//           NCRISC 16..31 (MB_NC, semaphore 1 >= 2); merge; outputs
// Semaphores: 0 = senders landed (G), 1 = NCRISC -> BRISC, 2 = BRISC -> NCRISC; all reset at the end.
// TK_MASK (grammar fold): the merge applies the mask words of groups 0..15 to their rows (topk_reader3.cpp masks the
// tiles the FPU reduces).
// Common args: n, G, logits address, out values address, out indices address (+ mask address with TK_MASK).
// Per-core args: core index, then the
// NoC x, y of the merge cores of rows 0..31.
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "topk_common.h"

using namespace tk;

void kernel_main() {
    const uint32_t n = get_common_arg_val<uint32_t>(0);
    const uint32_t G = get_common_arg_val<uint32_t>(1);
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_i_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(0);

    // ---- group maxima -> keys, staged per row: stage[r * n + j], as the compute pushes groups of 8 tiles
    const uint32_t land = get_write_ptr(CB_LAND);
    const uint32_t stage_addr = get_write_ptr(CB_STAGE);
    {
        DeviceZoneScopedN("TK-STAGE");
        uint16_t* stage = reinterpret_cast<uint16_t*>(stage_addr);
        for (uint32_t b = 0; b < n; b += 8) {
            cb_wait_front(CB_OUT, 8);
            barrier();
            const uint32_t outs = get_read_ptr(CB_OUT);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint16_t* t = reinterpret_cast<const uint16_t*>(outs + j * TILE);
                uint16_t* s = stage + b + j;
                for (uint32_t r = 0; r < 16; ++r) {  // column 0: face 0 rows 0..15, face 2 rows 16..31
                    s[r * n] = uint16_t(key(t[r * 16]));
                    s[(r + 16) * n] = uint16_t(key(t[512 + r * 16]));
                }
            }
            barrier();
            cb_pop_front(CB_OUT, 8);
        }
        barrier();
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t x = get_arg_val<uint32_t>(1 + 2 * r), y = get_arg_val<uint32_t>(2 + 2 * r);
            noc_async_write(stage_addr + r * n * 2, get_noc_addr(x, y, land + me * n * 2), n * 2);
        }
        noc_async_write_barrier();
    }
    const uint32_t sem = get_semaphore(0);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t x = get_arg_val<uint32_t>(1 + 2 * r), y = get_arg_val<uint32_t>(2 + 2 * r);
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    }
    if (me >= 32) {
        noc_async_atomic_barrier();
        return;
    }

    // ---- merge: row r = me
    const uint32_t r = me;
    volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* s2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    {
        DeviceZoneScopedN("TK-WAITS");
        noc_semaphore_wait_min(s0, G);
    }
    barrier();
    const uint32_t total = G * n;  // a multiple of 4
    const uint32_t scr = get_write_ptr(CB_MSCR);
    const uint32_t* mb = reinterpret_cast<const uint32_t*>(scr + MB_NC);
    uint32_t best[K];
    {
        DeviceZoneScopedN("TK-SEL");
        uint32_t mine[K];
        uint32_t cnt = 0;
        select_pairs(reinterpret_cast<const uint32_t*>(land), 0, total / 4, mine, cnt);
        noc_semaphore_wait_min(s1, 1);
        barrier();
        merge(mine, cnt, mb, mb[K], best);
    }

    // post the final groups and T to NCRISC
    uint32_t tile[K];
    for (uint32_t q = 0; q < K; ++q) {
        tile[q] = 0xFFFFu - (best[q] & 0xFFFFu);
    }
    const uint32_t T = best[K - 1] >> 16;
    uint32_t* post = reinterpret_cast<uint32_t*>(scr + MB_BR);
    for (uint32_t q = 0; q < K; ++q) {
        post[q] = tile[q];
    }
    post[K] = T;
    barrier();
    *s2 = 1;

    const InterleavedAddrGen<true> lg = {.bank_base_address = logits_addr, .page_size = TILE};
    uint32_t top[K];
    {
        DeviceZoneScopedN("TK-TOP");
        read_groups(lg, scr, r, tile, 0, K / 2);
#ifdef TK_MASK
        const InterleavedAddrGen<true> gm = {.bank_base_address = get_common_arg_val<uint32_t>(5),
                                             .page_size = G * n * 4};
        read_mask_words(gm, scr, r, tile, 0, K / 2);
#endif
        noc_async_read_barrier();
        barrier();
        uint32_t mine[K];
        uint32_t tc = 0;
#ifdef TK_MASK
        uint32_t mw[K];
        mask_words(scr, tile, 0, K / 2, mw);
        top_runs(scr, r, tile, 0, K / 2, T, mine, tc, mw);
#else
        top_runs(scr, r, tile, 0, K / 2, T, mine, tc);
#endif
        noc_semaphore_wait_min(s1, 2);
        barrier();
        merge(mine, tc, mb, mb[K], top);  // >= K values have key >= T: the merge fills K
    }

    // row r of the outputs: rank c at column c
    const uint32_t ov = scr + 2 * K * A;  // 2 halves x 32 B values, then 2 halves x 32 B indices
    volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ov);
    for (uint32_t c = 0; c < K; ++c) {
        o[c] = uint16_t(unkey(top[c] >> 16));
        o[32 + c] = uint16_t(0xFFFFu - (top[c] & 0xFFFFu));
    }
    const InterleavedAddrGen<true> gv = {.bank_base_address = out_v_addr, .page_size = TILE};
    const InterleavedAddrGen<true> gi = {.bank_base_address = out_i_addr, .page_size = TILE};
    for (uint32_t h = 0; h < 2; ++h) {
        noc_async_write(ov + h * 32, gv.get_noc_addr(0, elem_off(r, 16 * h)), 32);
#ifdef TK_PACKED  // one output bf16 [32, 64]: tile 0 values, tile 1 the indices' uint16 bits (out_i address = out_v)
        noc_async_write(ov + 64 + h * 32, gi.get_noc_addr(1, elem_off(r, 16 * h)), 32);
#else
        noc_async_write(ov + 64 + h * 32, gi.get_noc_addr(0, elem_off(r, 16 * h)), 32);
#endif
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *s0 = 0;
    *s1 = 0;
    *s2 = 0;
}
