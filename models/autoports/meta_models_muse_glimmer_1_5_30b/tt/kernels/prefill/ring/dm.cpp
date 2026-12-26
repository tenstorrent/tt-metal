// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Everything a matmul core moves except its weights (BRISC, NoC1), in the order of the compute kernel's stages:
// embedding rows, norm reductions over the team, the activation ring of the matmuls, q / k / v / gate tiles to the
// attention cores, KV blocks (write, receive), partial results of the attention, all-reduce hand-shakes.
// The program works on NH half-chunks in turn; the all-reduce of one runs under the matmuls of the other.
#include "dm.hpp"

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

// KV ring halves this core has finished with -> the broadcaster
Popped* kvpop;
inline void kv_ack() {
    while (kvpop->get() / 32 >= (kv_half + 1) * KV_HALF) {
        inc_xy(bcast, get_semaphore(SEM_KACK0 + (kv_half & 1)));
        kv_half++;
    }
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

inline void norm_weights(uint32_t l, uint32_t which) {  // 256 fp32 -> row 0 of 8 tiles
    const InterleavedAddrGen<true> g = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 0), .page_size = 1024};
    const uint64_t a = g.get_noc_addr(((L0 + l) * 2 + which) * 26 + s);
    for (uint32_t c = 0; c < 8; ++c) {
        noc_async_read(a + c * 128, ar + O_NW + c * T32, 64);
        noc_async_read(a + c * 128 + 64, ar + O_NW + c * T32 + 1024, 64);
    }
}

// All-reduce of half h in three steps. SYNC words (persistent, monotonic): arrivals of reduce-scatter and all-gather
// packets per half (0, 1 / 5, 6), consumed mirrors (2: 4 values), jobs pulled per fabric direction (7: 2 values).
uint32_t rs[2], ag[2], pulled[2], arn = 0;
constexpr uint32_t W_RS[2] = {0, 5}, W_AG[2] = {1, 6};
inline vu32* word(uint32_t w) { return reinterpret_cast<vu32*>(sync + 16 * w); }
inline void raise() {
    inc_xy(fab[0], client);
    inc_xy(fab[1], client);
}
void ar_start() {  // compute has packed the partial
    tok_wait(CB_TC);
    noc_async_read_barrier();  // norm weights
    raise();
}
void ar_sum(uint32_t h) {
    rs[h] += 3 * AR_PKTS;
    if (DBG & 4) ts(30);
    wait_ge(word(W_RS[h]), rs[h]);
    if (DBG & 4) ts(31);
    tok_push(CB_TD);
    tok_wait(CB_TC);
    raise();
}
void ar_finish(uint32_t h) {
    ag[h] += 3 * AR_PKTS;
    if (DBG & 4) ts(32);
    wait_ge(word(W_AG[h]), ag[h]);
    if (DBG & 4) ts(33);
    arn++;
    for (uint32_t d = 0; d < 2; ++d) {  // the fabric cores have read what they send for us in this all-reduce
        const uint32_t jobs = (((team * 26 + s) / 2) & 1) == d ? 3 : 2;
        wait_ge(word(7) + d, pulled[d] + jobs * arn);
    }
    if (DBG & 4) ts(34);
    word(2)[h] = rs[h];
    word(2)[2 + h] = ag[h];
    tok_push(CB_TD);
}

void scatter_qkvg(uint32_t half) {
    tok_wait(CB_TC);
    if (s < 24) {
        for (uint32_t cc = 0; cc < 3; ++cc) {
            const uint32_t col = 3 * s + cc, k = col & 3, h = (col & 31) / 4;
            const uint32_t n = col < 32 ? 3 : 1, off = (col >= 32 && col < 64 ? O_G : O_Q) + half * 4 * R * T32;
            for (uint32_t d = 0; d < n; ++d) {
                const uint32_t to = xy[col < 64 ? att[3 * h + d] : col < 68 ? 24 : 25];
                for (uint32_t i = 0; i < R; ++i) {
                    noc_async_write(ar + O_P + (i * 3 + cc) * T32, at_xy(to, ar + off + (i * 4 + k) * T32), T32);
                }
                inc_xy(to, get_semaphore(SEM_Q));
            }
        }
        noc_async_writes_flushed();
    }
    qn += (role < 24 && role % 3 == 0) ? 8 : 4;
    wait_ge(sem_ptr(SEM_Q), qn);
    tok_push(CB_TD);
}

uint32_t nblk[NH][2];
inline vu32* ctrl_of(uint32_t h) { return reinterpret_cast<vu32*>(ar + O_CTRL + h * CTRL_BYTES); }
inline vu32* block_of(uint32_t h, uint32_t row) { return ctrl_of(h) + 64 + 4 * (row / 4); }  // position / 128, physical block, segment

void attention(uint32_t l, uint32_t h, bool glob) {
    if (role < 24) {
        const uint32_t q = role % 3, n = nblk[h][glob], home = xy[att[role - q]];
        if (q == 0) {  // O_MRG lies on P, whose tiles have left
            inc_xy(xy[att[role + 1]], get_semaphore(SEM_MRDY));
            inc_xy(xy[att[role + 2]], get_semaphore(SEM_MRDY));
        }
        for (uint32_t b = 0; b < n; ++b) {
            while (*sem_ptr(SEM_KVN) < kx + 1) {
                kv_ack();
                invalidate_l1_cache();
            }
            cb_reserve_back(CB_KV, 32);
            cb_push_back(CB_KV, 32);
            kx++;
            kv_ack();
        }
        tok_wait(CB_TC);  // this core's exp-weighted sums
        kv_ack();
        mrg++;
        if (q) {
            wait_ge(sem_ptr(SEM_MRDY), mrg);
            noc_async_write(ar + O_NUM, at_xy(home, ar + O_MRG + (q - 1) * 5 * R * T32), 5 * R * T32);
            inc_xy(home, get_semaphore(SEM_MRG));
            noc_async_writes_flushed();
        } else {
            wait_ge(sem_ptr(SEM_MRG), 2 * mrg);
            tok_push(CB_TD);
            tok_wait(CB_TC);  // gated attention output in xn
        }
    } else {  // K (24) or V (25) tiles of this team's rows -> DRAM blocks
        tok_wait(CB_TC);
        const uint32_t kvb = get_common_arg_val<uint32_t>(l), src = get_write_ptr(CB_KO);
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t g = team * R + i, p = block_of(h, g)[1], j = g % 4;
            if (p == NONE) continue;
            const uint64_t a = get_noc_addr_from_bank_id<true>(p % 8, kvb + (p / 8) * 34816);
            if (role == 24) {
                for (uint32_t d = 0; d < 4; ++d) noc_async_write(src + (i * 4 + d) * 1088, a + (d * 4 + j) * 1088, 1088);
            } else {
                noc_async_write(src + i * 4 * 1088, a + (16 + j * 4) * 1088, 4 * 1088);
            }
        }
        noc_async_write_barrier();
        inc_xy(bcast, get_semaphore(SEM_KVW));
    }
}

bool pend[2] = {false, false}, summed[2] = {false, false};
void sum(uint32_t h) {
    if (pend[h] && !summed[h]) {
        ar_sum(h);
        summed[h] = true;
    }
}
void close(uint32_t h) {  // the open all-reduce of half h, then its post norm
    if (pend[h]) {
        sum(h);
        ar_finish(h);
        norm();
        pend[h] = summed[h] = false;
    }
}

void kernel_main() {
    s = get_arg_val<uint32_t>(0);
    team = get_arg_val<uint32_t>(1);
    sync = get_arg_val<uint32_t>(2);
    fab[0] = get_arg_val<uint32_t>(3);
    fab[1] = get_arg_val<uint32_t>(4);
    bcast = get_arg_val<uint32_t>(5);
    for (uint32_t i = 0; i < 15; ++i) rect[i / 5][i % 5] = get_arg_val<uint32_t>(6 + i);
    for (uint32_t i = 0; i < 26; ++i) xy[i] = get_arg_val<uint32_t>(21 + i);
    role = get_arg_val<uint32_t>(47);
    rup = get_arg_val<uint32_t>(48);
    rdn = get_arg_val<uint32_t>(49);
    dn_home = get_arg_val<uint32_t>(50);
    for (uint32_t i = 0; i < 24; ++i) att[i] = get_arg_val<uint32_t>(51 + i);
    client = sync + 16 * (8 + (team * 26 + s) / 2);
    ar = get_write_ptr(CB_A32);
    Popped kp(CB_KV);
    kvpop = &kp;
    Popped ip(CB_IN);
    inpop = &ip;
    in = get_write_ptr(CB_IN);
    for (uint32_t h = 0; h < 2; ++h) {
        rs[h] = word(2)[h];
        ag[h] = word(2)[2 + h];
        pulled[h] = word(7)[h];
    }
    ts(0);
    if (DBG & 8) {  // the weight stream alone: until compute has popped it
        Popped w(CB_W);
        while (w.get() < NL * NH * (156 + (s < 24 ? 26 : 0) + 11) * 24) {}
        ts(1);
        *word(4) = ts_i;
        return;
    }
    {  // the call's control pages and the constant tiles
        const InterleavedAddrGen<true> gc = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 1), .page_size = CTRL_BYTES};
        for (uint32_t h = 0; h < NH; ++h) noc_async_read(gc.get_noc_addr(h), ar + O_CTRL + h * CTRL_BYTES, CTRL_BYTES);
        const InterleavedAddrGen<true> gk = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 2), .page_size = T16};
        for (uint32_t i = 0; i < 12; ++i) noc_async_read(gk.get_noc_addr(i), ar + O_CST + i * T16, T16);
        vu32* z = reinterpret_cast<vu32*>(ar + O_NW);
        for (uint32_t i = 0; i < 8 * T32 / 4; ++i) z[i] = 0;
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    const uint32_t row0 = team * R;  // first tile row of this team in a half
    const InterleavedAddrGen<true> gr = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 3), .page_size = T16};
    for (uint32_t h = 0; h < NH; ++h) {
        nblk[h][0] = ctrl_of(h)[2];
        nblk[h][1] = ctrl_of(h)[3];
        for (uint32_t i = 0; i < R; ++i) {  // cos / sin tiles of this core's rows
            const uint32_t pos = block_of(h, row0 + i)[0] * 4 + (row0 + i) % 4;
            for (uint32_t k = 0; k < 4; ++k) noc_async_read(gr.get_noc_addr(pos * 4 + k), ar + O_CS + ((h * R + i) * 4 + k) * T16, T16);
        }
    }
    tok_push(CB_TD);  // control words, constants
    for (uint32_t h = 0; h < NH; ++h) {
#if IN_TENSOR
        const InterleavedAddrGen<true> gi = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 4), .page_size = T32};
        for (uint32_t i = 0; i < R; ++i)
            for (uint32_t c = 0; c < 8; ++c)
                noc_async_read(gi.get_noc_addr((h * 4 * R + row0 + i) * 208 + s * 8 + c), ar + O_X + ((h * R + i) * 8 + c) * T32, T32);
        noc_async_read_barrier();
        tok_push(CB_TD);
#else
        const InterleavedAddrGen<true> ge = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 4), .page_size = 13312};
        vu32* tok = ctrl_of(h) + 512 + row0 * 32;
        for (uint32_t i = 0; i < 32 * R; ++i) noc_async_read(ge.get_noc_addr(tok[i], s * 512), ar + O_P + i * 512, 512);
        noc_async_read_barrier();
        tok_push(CB_TD);
        norm();
        tok_wait(CB_TC);  // P is free again
#endif
    }
    ts(1);
    for (uint32_t l = 0; l < NL; ++l) {
        const bool glob = (L0 + l) % 4 == 3;
        for (uint32_t h = 0; h < NH; ++h) {
            close(h);
            norm();
            if (h == NH - 1) norm_weights(l, 0);  // the previous ones are used up: norm() waited for the sums of the new x
            ts_on = NL <= 4 || h == 0;
            ts(2);
            ts_on = NL <= 4;
            tok_wait(CB_TC);  // xn
            ring(true, 8 * R);
            ts(3);
            if (NH == 2) sum(1 - h);
            scatter_qkvg(h);
            ts(4);
            attention(l, h, glob);
            ts(5);
            ring(false, 4 * R);
            ts(6);
            ar_start();
            pend[h] = true;
            ts(7);
        }
        for (uint32_t h = 0; h < NH; ++h) {
            close(h);
            norm();
            if (h == NH - 1) norm_weights(l, 1);
            ts(8);
            tok_wait(CB_TC);
            ring(true, 8 * R);
            ts(9);
            if (NH == 2) sum(1 - h);
            if (DBG & 4) ts(35);
            tok_wait(CB_TC);  // silu(gate) * up
            if (DBG & 4) ts(36);
            ring(true, 6 * R);
            ts(10);
            ar_start();
            pend[h] = true;
            ts(11);
        }
    }
    for (uint32_t h = 0; h < NH; ++h) close(h);
    tok_wait(CB_TC);  // x is final
    ts_on = true;
    ts(12);
#if OUT_TENSOR
    const InterleavedAddrGen<true> go = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 5), .page_size = T32};
    for (uint32_t h = 0; h < NH; ++h)
        for (uint32_t i = 0; i < R; ++i)
            for (uint32_t c = 0; c < 8; ++c)
                noc_async_write(ar + O_X + ((h * R + i) * 8 + c) * T32, go.get_noc_addr((h * 4 * R + row0 + i) * 208 + s * 8 + c), T32);
#endif
    // the hidden row the call asks for (segment words 2, 3: token in the half, page) -> row-major fp32 page
    const InterleavedAddrGen<true> gl = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 6), .page_size = 26624};
    for (uint32_t h = 0; h < NH; ++h) {
        vu32* c0 = ctrl_of(h);
        for (uint32_t g = 0; g < c0[0]; ++g) {
            const uint32_t tok = c0[18 + 4 * g], page = c0[19 + 4 * g];
            if (tok == NONE || tok / (32 * R) != team) continue;
            const uint32_t i = tok / 32 % R, r = tok % 32, off = (r / 16) * 2048 + (r % 16) * 64;
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t a = ar + O_X + ((h * R + i) * 8 + c) * T32 + off;
                noc_async_write(a, gl.get_noc_addr(page, (s * 8 + c) * 128), 64);
                noc_async_write(a + 1024, gl.get_noc_addr(page, (s * 8 + c) * 128 + 64), 64);
            }
        }
    }
    ts(13);
#if PROF
    *word(4) = ts_i;
#endif
    noc_async_full_barrier();
}
