// K core, data movement A (NoC 0): its part of the batches, their page table entries, their key pages
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
static uint32_t a_ring = 0;  // from 0 in every launch like its CB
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
                uint32_t j = me;
                while (core_begin(n, j) > p) --j;
                s[S_U] = v, s[S_B0] = b0, s[S_NB] = e - a, s[S_PT] = ptab + (off & 63), s[S_N] = groups_of(pos >> 2, chip), s[S_REL] = n < K ? b0 : me - j;  // fewer batches than cores: one each, some cores have none
                noc_async_read(pt_at(J.slot[v], off & ~63u), ptab, len);
                ptab += len;
            }
            p += b;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        W(B + BUSY)[0] = 1;
        h[0] = ns, h[1] = u == U;
        h[2] = segments(J.seq, pass) | ns << 1 | (u == U);
        (void)h[2];
        h[3] = tag(J.seq, pass);
        uint32_t head = 1, tail = 1, fly = 0, s = 0, k = 0;  // segment, block in it
        while (s < ns || fly) {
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
            }
        }
        noc_async_read_set_trid(0);
        if (u == U) break;
    }
    st[1] = clock();
}
}  // namespace vs
