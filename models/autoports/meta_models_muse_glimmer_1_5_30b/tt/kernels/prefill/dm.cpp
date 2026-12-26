// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Everything a matmul core moves except its weights (BRISC, NoC1), in the order of the compute kernel's stages:
// embedding rows, norm reductions over the team, the activation multicasts of the five matmuls, q / k / v / gate tiles
// to the attention cores, KV blocks (write, receive), partial results of the attention, all-reduce hand-shakes.
#include "dm.hpp"

constexpr uint32_t T32 = 4096, T16 = 2048;
uint32_t s, team, ar, sync, me;
uint32_t rect[2][5];  // NoC1 order: x1, y1, x0, y0 packed; cores; holds this core
uint32_t xy[26];      // the team's cores
uint32_t fab[2], bcast;
uint32_t seq = 0, turns = 0, norms = 0, qn = 0, mrg = 0, arn = 0, kx = 0, kv_half = 0;
uint32_t ctrl;
uint32_t ts_i = 0;

inline void ts(uint32_t id) {
#if PROF
    if (ts_i < 120) {
        vu32* p = reinterpret_cast<vu32*>(sync + 1024 + 8 * ts_i++);
        p[0] = id;
        p[1] = static_cast<uint32_t>(get_timestamp());
    }
#endif
}

// `bytes` at src, then the flag word at fsrc, to the same addresses' dst / fdst on the team's cores. Per rectangle the
// data and the flag are one linked chain, and a chain starts only when all earlier writes of this core are acknowledged:
// unlinked multicasts in flight from one sender hang on the path reservation (cq_dispatch.cpp has the same barrier).
inline void mcast(uint32_t src, uint32_t dst, uint32_t bytes, uint32_t fsrc, uint32_t fdst, bool self) {
    for (auto& r : rect) {
        const uint64_t a = get_noc_multicast_addr(r[0], r[1], r[2], r[3], dst);
        const uint64_t f = get_noc_multicast_addr(r[0], r[1], r[2], r[3], fdst);
        const uint32_t n = r[4] & 0xFF, in_rect = r[4] >> 8;
        noc_async_write_barrier();
        if (self && in_rect) {
            noc_async_write_multicast_loopback_src(src, a, bytes, n, true);
            noc_semaphore_set_multicast_loopback_src(fsrc, f, n);
        } else {
            noc_async_write_multicast(src, a, bytes, n - in_rect, true);
            noc_semaphore_set_multicast(fsrc, f, n - in_rect);
        }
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

Popped* inpop;
uint32_t in, rs, ag;
// One sender per team at a time. The token sits in word 5 of the persistent tensor and moves on once the sender's writes
// are acknowledged; the first block of every stage is core 0's. No token can come before this kernel has read the start
// value: a sender needs this core's grant first.
uint32_t tokens;
bool first_send = true;  // nobody sends before block 0 of the launch
// One matmul's activations: block b comes from core own * b of the team (xn of that core), 8 R tiles per ring slot.
void summa(uint32_t nb, uint32_t own, uint32_t tiles) {
    Popped& pop = *inpop;
    const uint32_t mine = s % own == 0 && s / own < nb ? s / own : ~0u, seq0 = seq;
    uint32_t ga = 0, rx = 0;
    bool sent = mine == ~0u;
    while (rx < nb || !sent) {
        const uint32_t freed = pop.get() / (8 * R) + IN_SLOTS;  // slots ever usable
        while (ga < nb && seq0 + ga < freed) {
            if (ga != mine) inc_xy(xy[ga * own], get_semaphore(SEM_IACK));
            ga++;
        }
        invalidate_l1_cache();
        const bool my_turn = (first_send && s == 0) || rd_word(sync + 16 * 5) != tokens;
        if (!sent && my_turn && ga > mine && *sem_ptr(SEM_IACK) >= 25 * (turns + 1)) {
            const uint32_t q = seq0 + mine, slot = q % IN_SLOTS;
            vu32* w = sem_ptr(SEM_WORD);
            *w = q + 1;
            mcast(ar + O_XN, in + slot * 8 * R * T16, tiles * T16, get_semaphore(SEM_WORD), get_semaphore(SEM_IFLAG0 + slot), true);
            if (first_send && s == 0) first_send = false;
            else tokens++;
            inc_xy(xy[mine + 1 < nb ? (mine + 1) * own : 0], sync + 16 * 5);
            turns++;
            sent = true;
        }
        if (rx < nb && *sem_ptr(SEM_IFLAG0 + (seq0 + rx) % IN_SLOTS) == seq0 + rx + 1) {
            cb_reserve_back(CB_IN, 8 * R);
            cb_push_back(CB_IN, 8 * R);
            rx++;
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
        vu32* f = sem_ptr(SEM_NF);
        *f = norms;
        mcast(ar + O_WT, ar + O_WT, T32, get_semaphore(SEM_NF), get_semaphore(SEM_NF), false);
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

void all_reduce() {
    tok_wait(CB_TC);
    arn++;
    const uint32_t need = 3 * AR_PKTS;
    noc_async_read_barrier();  // norm weights
    const uint32_t cl = sync + 16 * (8 + (team * 26 + s) / 2);
    inc_xy(fab[0], cl);
    inc_xy(fab[1], cl);
    rs += need;
    wait_ge(reinterpret_cast<vu32*>(sync + 16 * 0), rs);
    tok_push(CB_TD);
    tok_wait(CB_TC);
    inc_xy(fab[0], cl);
    inc_xy(fab[1], cl);
    ag += need;
    wait_ge(reinterpret_cast<vu32*>(sync + 16 * 1), ag);
    wait_ge(sem_ptr(SEM_PULL), 5 * arn);  // the fabric cores have read what they send for us
    *reinterpret_cast<vu32*>(sync + 16 * 2) = rs;
    *reinterpret_cast<vu32*>(sync + 16 * 3) = ag;
    tok_push(CB_TD);
}

void scatter_qkvg() {
    tok_wait(CB_TC);
    if (s < 24) {
        for (uint32_t cc = 0; cc < 3; ++cc) {
            const uint32_t col = 3 * s + cc;
            uint32_t d0, n = 1, off = O_Q, k = col & 3;
            if (col < 32) { d0 = 3 * (col / 4); n = 3; }
            else if (col < 64) { d0 = 3 * ((col - 32) / 4); off = O_G; }
            else d0 = col < 68 ? 24 : 25;
            for (uint32_t d = d0; d < d0 + n; ++d) {
                for (uint32_t i = 0; i < R; ++i) {
                    noc_async_write(ar + O_P + (i * 3 + cc) * T32, at_xy(xy[d], ar + off + (i * 4 + k) * T32), T32);
                }
                inc_xy(xy[d], get_semaphore(SEM_Q));
            }
        }
        noc_async_writes_flushed();
    }
    qn += (s < 24 && s % 3 == 0) ? 8 : 4;
    wait_ge(sem_ptr(SEM_Q), qn);
    tok_push(CB_TD);
}

void kernel_main() {
    s = get_arg_val<uint32_t>(0);
    team = get_arg_val<uint32_t>(1);
    sync = get_arg_val<uint32_t>(2);
    fab[0] = get_arg_val<uint32_t>(3);
    fab[1] = get_arg_val<uint32_t>(4);
    bcast = get_arg_val<uint32_t>(5);
    for (uint32_t i = 0; i < 10; ++i) rect[i / 5][i % 5] = get_arg_val<uint32_t>(6 + i);
    for (uint32_t i = 0; i < 26; ++i) xy[i] = get_arg_val<uint32_t>(16 + i);
    ar = get_write_ptr(CB_A32);
    ctrl = ar + O_CTRL;
    Popped kp(CB_KV);
    kvpop = &kp;
    Popped ip(CB_IN);
    inpop = &ip;
    in = get_write_ptr(CB_IN);
    rs = rd_word(sync + 16 * 2);  // monotonic over launches: packets landed for this core
    ag = rd_word(sync + 16 * 3);
    tokens = rd_word(sync + 16 * 5);
    ts(0);
    {  // the call's control page and the constant tiles
        const InterleavedAddrGen<true> gc = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 1), .page_size = CTRL_BYTES};
        noc_async_read(gc.get_noc_addr(0), ctrl, CTRL_BYTES);
        const InterleavedAddrGen<true> gk = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 2), .page_size = T16};
        for (uint32_t i = 0; i < 12; ++i) noc_async_read(gk.get_noc_addr(i), ar + O_CST + i * T16, T16);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ar + O_NW);
        for (uint32_t i = 0; i < 8 * T32 / 4; ++i) z[i] = 0;
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    const uint32_t row0 = team * R;  // first tile row of this team in the chunk
    vu32* blk = reinterpret_cast<vu32*>(ctrl + 4 * 64);  // per chunk block: position / 128, physical block, segment
    {  // cos / sin tiles of this core's rows
        const InterleavedAddrGen<true> gr = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 3), .page_size = T16};
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t g = row0 + i;
            const uint32_t pos = blk[4 * (g / 4)] * 4 + g % 4;
            for (uint32_t k = 0; k < 4; ++k) noc_async_read(gr.get_noc_addr(pos * 4 + k), ar + O_CS + (i * 4 + k) * T16, T16);
        }
    }
    const uint32_t in_page0 = row0 * 208 + s * 8;
#if IN_TENSOR
    {
        const InterleavedAddrGen<true> gi = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 4), .page_size = T32};
        for (uint32_t i = 0; i < R; ++i)
            for (uint32_t c = 0; c < 8; ++c) noc_async_read(gi.get_noc_addr(in_page0 + i * 208 + c), ar + O_X + (i * 8 + c) * T32, T32);
    }
#else
    {
        const InterleavedAddrGen<true> ge = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 4), .page_size = 13312};
        vu32* tok = reinterpret_cast<vu32*>(ctrl + 4 * 512) + row0 * 32;
        for (uint32_t i = 0; i < 32 * R; ++i) noc_async_read(ge.get_noc_addr(tok[i], s * 512), ar + O_P + i * 512, 512);
    }
#endif
    noc_async_read_barrier();
    tok_push(CB_TD);  // control words, constants, x (or the embedding rows)
    const uint32_t nblk[2] = {rd_word(ctrl + 4 * 2), rd_word(ctrl + 4 * 3)};  // KV blocks streamed: sliding, global layers
#if !IN_TENSOR
    norm();
#endif
    ts(1);
    for (uint32_t l = 0; l < NL; ++l) {
        const bool glob = (L0 + l) % 4 == 3;
        norm();
        norm_weights(l, 0);  // (the previous layer's are used up: norm() waited for the sums of the new x)
        ts(2);
        tok_wait(CB_TC);  // xn
        summa(26, 1, 8 * R);
        ts(3);
        scatter_qkvg();
        ts(4);
        if (s < 24) {
            const uint32_t q = s % 3, n = nblk[glob];
            if (q == 0) {  // O_MRG lies on P, whose tiles have left
                inc_xy(xy[s + 1], get_semaphore(SEM_MRDY));
                inc_xy(xy[s + 2], get_semaphore(SEM_MRDY));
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
                noc_async_write(ar + O_NUM, at_xy(xy[s - q], ar + O_MRG + (q - 1) * 5 * R * T32), 5 * R * T32);
                inc_xy(xy[s - q], get_semaphore(SEM_MRG));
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
                const uint32_t g = row0 + i, p = blk[4 * (g / 4) + 1], j = g % 4;
                if (p == 0xFFFFFFFF) continue;
                const uint64_t a = get_noc_addr_from_bank_id<true>(p % 8, kvb + (p / 8) * 34816);
                if (s == 24) {
                    for (uint32_t d = 0; d < 4; ++d) noc_async_write(src + (i * 4 + d) * 1088, a + (d * 4 + j) * 1088, 1088);
                } else {
                    noc_async_write(src + i * 4 * 1088, a + (16 + j * 4) * 1088, 4 * 1088);
                }
            }
            noc_async_write_barrier();
            inc_xy(bcast, get_semaphore(SEM_KVW));
        }
        ts(5);
        summa(8, 3, 4 * R);
        ts(6);
        all_reduce();
        ts(7);
        norm();  // post-attention norm
        norm();  // pre-FFN norm
        norm_weights(l, 1);
        ts(8);
        tok_wait(CB_TC);
        summa(26, 1, 8 * R);
        ts(9);
        summa(26, 1, 8 * R);
        ts(10);
        tok_wait(CB_TC);
        summa(26, 1, 6 * R);
        ts(11);
        all_reduce();
        ts(12);
        norm();  // post-FFN norm
    }
    tok_wait(CB_TC);  // x is final
#if OUT_TENSOR
    {
        const InterleavedAddrGen<true> go = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 5), .page_size = T32};
        for (uint32_t i = 0; i < R; ++i)
            for (uint32_t c = 0; c < 8; ++c) noc_async_write(ar + O_X + (i * 8 + c) * T32, go.get_noc_addr(in_page0 + i * 208 + c), T32);
    }
#endif
    {  // the hidden row the call asks for (segment words 2, 3: token in the chunk, page) -> row-major fp32 page
        const InterleavedAddrGen<true> gl = {.bank_base_address = get_common_arg_val<uint32_t>(NL + 6), .page_size = 26624};
        vu32* c0 = reinterpret_cast<vu32*>(ctrl);
        for (uint32_t g = 0; g < c0[0]; ++g) {
            const uint32_t tok = c0[18 + 4 * g], page = c0[19 + 4 * g];
            if (tok == 0xFFFFFFFF || tok / (32 * R) != team) continue;
            const uint32_t i = tok / 32 % R, r = tok % 32, off = (r / 16) * 2048 + (r % 16) * 64;
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t a = ar + O_X + (i * 8 + c) * T32 + off;
                noc_async_write(a, gl.get_noc_addr(page, (s * 8 + c) * 128), 64);
                noc_async_write(a + 1024, gl.get_noc_addr(page, (s * 8 + c) * 128 + 64), 64);
            }
        }
    }
    ts(13);
#if PROF
    *reinterpret_cast<vu32*>(sync + 16 * 4) = ts_i;
#endif
    noc_async_full_barrier();
}
