// K core, data movement A (NoC 0): its part of the batches, their page table entries, their key pages; the odd batches of shared users (v_count.hpp)
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_count.hpp"
namespace vs {
static uint32_t a_ring = 0, a_out = 0;  // key pages, bucket tiles: from 0 in every launch like their CBs
void item(const Job& J) {
    constexpr uint32_t FLY = 8;
    const uint32_t me = get_arg_val<uint32_t>(0), B = arg(A_VB), chip = arg(A_CHIP), key = arg(A_KEY) + J.sub * arg(A_KEYS);
    volatile tt_l1_ptr uint32_t *st = W(B + STAMPS + (J.seq & 7) * 128), *h = W(B + SEGH);
    st[0] = clock();
    for (uint32_t u = 0, pass = 0; ; ++pass) {
        wait_eq(B + BUSY, 0);  // the pass before is through: its table is free
        uint32_t n, v = u;
        u = pass_end(J.pos, u, chip, n);
        const uint32_t lo = core_begin(n, me), hi = core_begin(n, me + 1);
        uint32_t ns = 0, ptab = B + PT;
        for (uint32_t p = 0; v < u; ++v) {
            const uint32_t pos = J.pos[v], b = batches_of(pos, chip), e = p + b < hi ? p + b : hi, a = p > lo ? p : lo;
            if (a < e) {
                volatile tt_l1_ptr uint32_t* s = W(B + SEG + ns++ * 32);
                const uint32_t b0 = a - p, off = b0 * 8, len = ((off & 63) + (e - a) * 8 + 63) & ~63u;
                uint32_t j = me, z = me;
                while (core_begin(n, j) > p) --j;
                while (core_begin(n, z + 1) < p + b) ++z;
                s[S_U] = v, s[S_B0] = b0, s[S_NB] = e - a, s[S_PT] = ptab + (off & 63), s[S_N] = groups_of(pos >> 2, chip), s[S_TWO] = shared(n, z - j + 1), s[S_REL] = n < K ? b0 : me - j;  // fewer batches than cores: one each, some cores have none
                noc_async_read(pt_at(J.slot[v], off & ~63u), ptab, len);
                ptab += len;
            }
            p += b;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* y = W(B + BUSY);
        y[0] = 1, y[3] = 0;
        h[0] = ns, h[1] = u == U;
        (void)h[1];
        h[3] = tag(J.seq, pass);
        uint32_t head = 1, tail = 1, fly = 0, s = 0, k = 0;  // segment, block in it
        // the counting: batch c of the pass, ci of user cs
        const uint32_t total = hi - lo;
        uint32_t c = 0, cs = 0, ci = 0, used = 0, before[U], todo = 0;
        bool base = false;
        Short q[U];
        while (s < ns || fly || c < total) {
            if (s < ns && fly < FLY && cb_pages_reservable_at_back(KR, fly + 1)) {
                volatile tt_l1_ptr uint32_t* g = W(B + SEG + s * 32);
                if ((g[S_B0] * 4 + k) * 16 < g[S_N]) {  // else: behind the user's last block, the scores are computed for 4 at a time
                    const uint32_t p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(g[S_PT])[k];
                    noc_async_read_set_trid(head);
                    noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(p & 7, key + (p >> 3) * KEYPAGE), B + KRING + a_ring * KEYPAGE, KEYPAGE);
                }
                a_ring = a_ring + 1 == RINGP ? 0 : a_ring + 1;
                head = head == FLY ? 1 : head + 1;
                ++fly;
                if (++k == g[S_NB] * 4) ++s, k = 0;
            } else if (fly && ncrisc_noc_read_with_transaction_id_flushed(noc_index, tail)) {
                tail = tail == FLY ? 1 : tail + 1;
                --fly;
                cb_push_back(KR, 1);
            } else if (c < total) {
                invalidate_l1_cache();
                if (!base && y[2] != tag(J.seq, pass)) continue;
                base = true;
                if (((*get_cb_tiles_received_ptr(VSB) - y[1]) & 0xFFFF) <= c) continue;
                const Mine m = mine(B, cs, c - ci);
                if (!ci) before[cs] = c, q[cs] = Short{used, 0, m.nb > SMALL && m.two, WANT2};
                if (m.two && m.odd(ci)) count(m, ci, B + ADR + a_out * 256, q[cs]);
                a_out = (a_out + 1) % ADRP;
                y[3] = ++c;
                if (++ci < m.nb) continue;
                if (m.two) {
                    send_hist(m, B + HS + 1024, m.rel * 2 + 1, tag(J.seq, 0));
                    q[cs].compact();
                    used += q[cs].n;
                    todo |= 1u << cs;
                }
                ++cs, ci = 0;
            }
        }
        noc_async_read_set_trid(0);
        st[1] = clock();
        for (s = 0; todo; s = s + 1 == ns ? 0 : s + 1) {  // lists of users whose first cut is the last one
            Cut c;
            const Mine m = mine(B, s, before[s]);
            if (!(todo >> s & 1) || !cut_here(B, m.u, tag(J.seq, 1), c, st[1])) continue;
            todo &= ~(1u << s);
            if (c.fin && !c.tie) lists(m, c, q[s], reaches(q[s], c), 1, B + LO2, m.rel * 2 + 1, tag(J.seq, m.rel * 2 + 1));
        }
        noc_async_writes_flushed();
        st[2] = clock();
        if (u == U) break;
    }
}
}  // namespace vs
