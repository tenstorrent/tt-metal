// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Weight stream of one matmul core (NCRISC, NoC0), free-running over all layers. The four cores of a group consume the
// same stream (layout.py): the first reads it from DRAM group by group (24 tiles) into its CB_W ring, every core hands
// a group to its compute kernel when it lands and forwards it to the next core of the chain (same ring slot).
#include "dm.hpp"

constexpr uint32_t SLOT = 24 * 1088, NS = W_SLOTS, TRIDS = W_TRIDS, BURST = 16384;

void kernel_main() {
    if (DBG & 2) return;
    const uint32_t s = get_arg_val<uint32_t>(0);
    const bool reader = get_arg_val<uint32_t>(1), has_dn = W_FWD && get_arg_val<uint32_t>(2);
    const uint32_t up = get_arg_val<uint32_t>(3), dn = get_arg_val<uint32_t>(4);
    const uint32_t base = get_write_ptr(CB_W);
    vu32* arr = sem_ptr(SEM_WARR);
    vu32* crd = sem_ptr(SEM_WCRD);
#if PF_CTX
    const uint32_t full[2] = {3120, 1248};  // drafter's context: fc / k and v
#else
    const uint32_t full[2] = {888, 3744};  // tiles per bank region of tensor A / M
#endif
    // The order of the groups follows the activation ring: ord[j] is the K block this core sees at step j of a matmul
    // over the 26 blocks, h0 the first of the 8 blocks of o_proj (4 K-tiles each, 3 to a group: the first group comes
    // again at the end when a block starts inside it).
    uint32_t ord[26];
    for (uint32_t i = 0; i < 26; ++i) ord[i] = get_arg_val<uint32_t>(6 + i);
    const uint32_t h0 = get_arg_val<uint32_t>(5), nq = s < 24 ? 26 : 0, no = (4 * h0) % 3 ? 12 : 11;
#if PF_CTX
    const uint32_t gn[2] = {130, s < 20 ? 52u : 0u};  // 5 taps; two groups per K block of k or v
#else
    const uint32_t gn[2] = {nq + no, 156u};  // groups per half-chunk and layer
#endif
    auto group = [&](uint32_t t, uint32_t i) -> uint32_t {
        if (PF_CTX) return t == 0 ? i / 26 * 26 + ord[i % 26] : 2 * ord[i / 2] + (i & 1);
        if (t == 0) return i < nq ? ord[i] : nq + (4 * h0 / 3 + i - nq) % 11;
        if (i < 104) return (i & 2 ? 52 : 0) + 2 * ord[i / 4] + (i & 1);  // gate, up of the same block
        return 104 + 2 * ord[(i - 104) / 2] + (i & 1);
    };
    const uint32_t total = (gn[0] + gn[1]) * NH * NL;
    Popped pop(CB_W);
    uint32_t issued = 0, arrived = 0, fwd = 0, fwd_safe = 0, granted = 0, pushed = 0;
    uint32_t l = 0, t = 0, hf = 0, i = 0;  // next group to read
    while (pushed < total || fwd_safe < (has_dn ? total : 0u)) {
        uint32_t room = pop.get() / 24;
        if (has_dn) {
            if (fwd_safe != fwd && ncrisc_noc_nonposted_writes_sent(noc_index)) fwd_safe = fwd;
            if (fwd_safe < room) room = fwd_safe;
        }
        room += NS;
        if (reader) {
            if (issued < total && issued < room && issued - arrived < TRIDS) {
                const uint32_t tb = get_common_arg_val<uint32_t>(2 * NL + 2 * l + t);  // tile bytes of this tensor
                const uint32_t g = group(t, i);
                uint32_t a = get_common_arg_val<uint32_t>(2 * l + t), bank;
                if (s < 24) {
                    bank = s % 8;
                    a += ((s / 8) * full[t] + g * 24) * tb;
                } else {
                    bank = (s - 24) * 4 + g % 4;
                    a += (3 * full[t] + (g / 4) * 24) * tb;
                }
                const uint64_t na = get_noc_addr_from_bank_id<true>(bank, 0);
                const uint32_t dst = base + (issued % NS) * SLOT, trid = 1 + issued % TRIDS;
                noc_async_read_set_trid(trid);
                for (uint32_t o = 0, n = 24 * tb; o < n; o += BURST) {
                    const uint32_t len = n - o < BURST ? n - o : BURST;
                    noc_async_read_one_packet_set_state<true>(na, len, W_VC ? s & 3 : bank & 3);
                    noc_async_read_one_packet_with_state_with_trid<false, false>(na, a + o, dst + o, trid);
                }
                issued++;
                if (++i == gn[t]) {
                    i = 0;
                    if (++hf == NH) {
                        hf = 0;
                        if (++t == 2) { t = 0; l++; }
                    }
                }
            }
            // the count of a read still in the command buffer is 0: poll it only once the buffer is ready
            while (arrived < issued && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + arrived % TRIDS)) arrived++;
        } else {
            if (room > total) room = total;
            if (granted < room) {
                inc_xy(up, get_semaphore(SEM_WCRD), room - granted);
                granted = room;
            }
            invalidate_l1_cache();
            arrived = *arr;
        }
        while (pushed < arrived) {
            cb_reserve_back(CB_W, 24);
            cb_push_back(CB_W, 24);
            pushed++;
        }
        if (has_dn && fwd < arrived) {
            invalidate_l1_cache();
            if (*crd > fwd) {
                const uint32_t a = base + (fwd % NS) * SLOT;
                noc_async_write(a, at_xy(dn, a), SLOT);
                inc_xy(dn, get_semaphore(SEM_WARR));
                fwd++;
            }
        }
    }
    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
