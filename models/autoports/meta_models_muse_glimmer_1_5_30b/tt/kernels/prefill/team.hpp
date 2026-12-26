// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// What a matmul core moves within its team and to the fabric cores: shared by dm.cpp and ctx_dm.cpp.
#pragma once
constexpr uint32_t T32 = 4096, T16 = 2048, SLOT = 8 * R * T16, NONE = 0xFFFFFFFF;
uint32_t s, team, ar, sync, role;
uint32_t rect[3][5];  // NoC1 order: x1, y1, x0, y0; cores, + 0x100 if it holds this core
uint32_t xy[26];      // the team's cores by stream
uint32_t att[24];     // stream of the attention core 3 * head + share
uint32_t fab[2], bcast, rup, rdn, dn_home, client;
uint32_t norms = 0, qn = 0, mrg = 0, kx = 0, kv_half = 0;
uint32_t ts_i = 0;
bool ts_on = true;  // more than 4 layers: only the start of every layer is stamped

inline void ts(uint32_t id) {
#if PROF
    if (ts_i < 120 && ts_on) {
        vu32* p = reinterpret_cast<vu32*>(sync + 1024 + 8 * ts_i++);
        p[0] = id;
        p[1] = static_cast<uint32_t>(get_timestamp());
    }
#endif
}

// `bytes` at src, then the flag word, to the same addresses on the team's other cores. Per rectangle the data and the
// flag are one linked chain, and a chain starts only when all earlier writes of this core are acknowledged: unlinked
// multicasts in flight from one sender hang on the path reservation (cq_dispatch.cpp has the same barrier).
inline void mcast(uint32_t src, uint32_t bytes, uint32_t flag) {
    for (auto& r : rect) {
        const uint32_t n = (r[4] & 0xFF) - (r[4] >> 8);  // the sender is not a receiver
        noc_async_write_barrier();
        noc_async_write_multicast(src, get_noc_multicast_addr(r[0], r[1], r[2], r[3], src), bytes, n, true);
        noc_semaphore_set_multicast(flag, get_noc_multicast_addr(r[0], r[1], r[2], r[3], flag), n);
    }
    noc_async_write_barrier();
}

// The activations of one matmul go round the team's ring: every source core owns one block (its xn), a core sees the
// blocks in ring order starting with the nearest one upstream (its own, if it has one) and hands each to the core
// downstream, except the one that core owns. Sequence numbers, hence ring slots, agree on all cores: block i here is
// block i, or i + 1 next to an owner, downstream. A slot is free when compute has popped it and it has been passed on.
Popped* inpop;
uint32_t in, seq = 0, granted = 0, arrs = 0;
void ring(bool all, uint32_t tiles) {
    const uint32_t nb = all ? 26 : 8, bytes = tiles * T16, xn = ar + O_XN;
    const bool own = all || (role < 24 && role % 3 == 0), dn_own = all || dn_home;
    const uint32_t ntx = nb - dn_own;
    vu32* arr = sem_ptr(SEM_RARR);
    vu32* crd = sem_ptr(SEM_RCRD);
    uint32_t rx = 0, tx = 0, safe = 0;
    while (rx < nb || tx < ntx) {
        if (safe != tx && ncrisc_noc_nonposted_writes_sent(noc_index)) safe = tx;
        uint32_t freed = inpop->get() / (8 * R);
        const uint32_t passed = safe == ntx ? seq + nb : seq + safe;
        if (passed < freed) freed = passed;
        if (granted < freed) {
            inc_xy(rup, get_semaphore(SEM_RCRD), freed - granted);
            granted = freed;
        }
        invalidate_l1_cache();
        if (rx < nb) {
            bool land = false;
            if (own && rx == 0) {
                if (seq < freed + IN_SLOTS) {
                    noc_async_write(xn, get_noc_addr(in + (seq % IN_SLOTS) * SLOT), bytes);
                    noc_async_write_barrier();
                    land = true;
                }
            } else if (*arr != arrs) {
                arrs++;
                land = true;
            }
            if (land) {
                cb_reserve_back(CB_IN, 8 * R);
                cb_push_back(CB_IN, 8 * R);
                if ((DBG & 16) && seq == 0) ts(100 + rx);
                rx++;
            }
        }
        const uint32_t q = seq + tx + dn_own;
        if (tx < ntx && tx < rx && q < *crd + IN_SLOTS) {
            noc_async_write(in + ((seq + tx) % IN_SLOTS) * SLOT, at_xy(rdn, in + (q % IN_SLOTS) * SLOT), bytes);
            inc_xy(rdn, get_semaphore(SEM_RARR));
            if ((DBG & 16) && seq == 0) ts(200 + tx);
            tx++;
        }
    }
    noc_async_writes_flushed();
    seq += nb;
}

// token sums of squares of the team -> root (stream 25) -> 1 / rms
void norm() {
    tok_wait(CB_TC);
    norms++;
    noc_async_write(ar + O_U, at_xy(xy[25], ar + O_RED + s * T32), T32);
    inc_xy(xy[25], get_semaphore(SEM_RED));
    if (s == 25) {
        wait_ge(sem_ptr(SEM_RED), 26 * norms);
        tok_push(CB_TD);
        tok_wait(CB_TC);
        *sem_ptr(SEM_NF) = norms;
        mcast(ar + O_WT, T32, get_semaphore(SEM_NF));
    } else {
        wait_ge(sem_ptr(SEM_NF), norms);
    }
    tok_push(CB_TD);
}

inline vu32* word(uint32_t w) { return reinterpret_cast<vu32*>(sync + 16 * w); }
inline void raise() {
    inc_xy(fab[0], client);
    inc_xy(fab[1], client);
}
