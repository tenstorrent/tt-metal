// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// KV broadcaster, DRAM side (NCRISC, NoC0): per layer the KV blocks the chunk's tokens attend to, older blocks first,
// the chunk's own blocks last (after the KV cores have written them). The list of physical blocks is a DRAM page.
#include "dm.hpp"
void kernel_main() {
    if (DBG & (8 | 1024)) return;
    const InterleavedAddrGen<true> gl = {.bank_base_address = get_common_arg_val<uint32_t>(NL), .page_size = LIST_BYTES};
    const uint32_t list = get_write_ptr(CB_A32);  // per half-chunk 5 words: counts of sliding / global, new blocks, first ids; 15: words used
    noc_async_read(gl.get_noc_addr(0), list, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t bytes = (rd_word(list + 4 * 15) + 15) / 16 * 64;  // a multi-packet read
    noc_async_read(gl.get_noc_addr(0), list, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    constexpr uint32_t TR = 3;  // blocks in flight
    uint32_t issued = 0, landed = 0;
    const uint32_t base = get_write_ptr(CB_KV);
    Popped pop(CB_KV);
    auto land = [&](bool all) {
        // the count of a read still in the command buffer is 0: poll it only once the buffer is ready
        while (landed < issued && (all || (noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % TR)))) {
            if (all) noc_async_read_barrier_with_trid(1 + landed % TR);
            cb_reserve_back(CB_KV, 32);
            cb_push_back(CB_KV, 32);
            landed++;
        }
    };
    for (uint32_t lh = 0; lh < NL * NH; ++lh) {
        const uint32_t l = lh / NH, h = list + 20 * (lh % NH);
        const uint32_t kind = (L0 + l) % 4 == 3, kvb = get_common_arg_val<uint32_t>(l);
        const uint32_t n = rd_word(h + 4 * kind), nnew = rd_word(h + 4 * 2), first = rd_word(h + 4 * (3 + kind));
        for (uint32_t b = 0; b < n; ++b) {
            if (b + nnew == n) {
                vu32* w = sem_ptr(SEM_KVW);
                do { land(false); invalidate_l1_cache(); } while (*w < 8 * (lh + 1));
            }
            while (issued - landed >= TR || issued >= pop.get() / 32 + KV_SLOTS) land(false);
            const uint32_t p = rd_word(list + 4 * (first + b)), k = issued % KV_SLOTS, trid = 1 + issued % TR;
            const uint64_t na = get_noc_addr_from_bank_id<true>(p % 8, 0);
            const uint32_t a = kvb + (p / 8) * 34816, dst = base + k * 34816;
            noc_async_read_set_trid(trid);
            for (uint32_t o = 0; o < 34816; o += 16384) {
                const uint32_t len = 34816 - o < 16384 ? 34816 - o : 16384;
                noc_async_read_one_packet_set_state<true>(na, len, 1);
                noc_async_read_one_packet_with_state_with_trid<false, false>(na, a + o, dst + o, trid);
            }
            issued++;
        }
    }
    land(true);
    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
