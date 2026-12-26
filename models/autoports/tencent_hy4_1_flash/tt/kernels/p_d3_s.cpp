// Prefill sparse attention, stage 3a, sender of latents, NCRISC (NoC 0). See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), chip = get_arg_val<uint32_t>(1);
    const Role me(get_arg_val<uint32_t>(0));
    if (!me.sends()) return;
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    const uint32_t set = me.s() / SENDERS, mine = me.s() % SENDERS;
    noc_async_read(page(carg(A_CHUNK), 4096, 0), B + CHUNK, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t start = W32(B + CHUNK)[0] + carg(A_ROW0) * 32, end = W32(B + CHUNK)[1], slot = W32(B + CHUNK)[2];
    noc_async_read(page(carg(A_PT), PTPAGE, slot), B + S_PT, PTPAGE);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile uint16_t* pt = reinterpret_cast<volatile uint16_t*>(B + S_PT);
    uint32_t* mask = reinterpret_cast<uint32_t*>(B + S_MASK);
    for (uint32_t i = 0; i < S_GROUPS; ++i) mask[i] = 0;
    for (uint32_t i = 0; i < 32; ++i) W32(B + S_ZERO)[i] = 0;
    (void)W32(B + S_ZERO)[31];
    auto rect = [&](uint32_t a, uint32_t b) {
        const uint32_t p = W32(B + XYS)[a], q = W32(B + XYS)[b];
        return get_noc_multicast_addr(p & 0xffff, p >> 16, q & 0xffff, q >> 16, 0);
    };
    const uint32_t boxes = set == 2 ? 2 : 1, dests = 32 / boxes;
    const uint64_t to[2] = {set == 2 ? rect(8 * 11, 9 * 11 + 7) : rect(set * 44, set * 44 + 33 + 7), rect(8, 7 * 11 + 9)};
    auto spread = [&](uint32_t from, uint32_t dst, uint32_t n) {
        for (uint32_t b = 0; b < boxes; ++b) noc_async_write_multicast(from, to[b] | dst, n, dests);
    };
    uint32_t ready = 0, credit[2] = {0, 0};
    for (uint32_t i = mine; i < rows_of(set); i += SENDERS) {
        const uint32_t r = set + i * SETS, p0 = start + r * 32, g0 = p0 / 4;
        const uint32_t nq = p0 >= end ? 0 : umin(end - p0, 32);
        // 1. which tokens want which group
        uint32_t hi = 0;
        if (nq) {
            for (uint32_t q = 0; q < nq; ++q) noc_async_read(page(carg(A_SEL), LISTPAGE, (carg(A_ROW0) + r) * 32 + q), B + S_LISTS + q * LISTPAGE, LISTPAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t q = 0; q < nq; ++q) {
                const uint32_t n = W32(B + S_LISTS + q * LISTPAGE)[0], bit = 1u << q;
                volatile uint16_t* l = reinterpret_cast<volatile uint16_t*>(B + S_LISTS + q * LISTPAGE + 4);
                for (uint32_t k = 0; k < n; ++k) mask[l[k]] |= bit;
            }
            hi = g0 / 4 + 2;  // one behind the row's last group on this chip: g0 is a multiple of 8, every chip has two of the row's 8
        }
        // 2. blocks of 8 groups
        uint32_t groups = 0;
        const uint32_t own0 = g0 / 4;
        auto wanted = [&](uint32_t g) { return mask[g] != 0 || (g >= own0 && (g * 4 + chip) * 4 < end); };
        for (uint32_t g = 0; g < hi; ++g) groups += wanted(g);
        const uint32_t blocks = groups ? (groups + 7) / 8 : 1, halves = (blocks + HALF - 1) / HALF;
        ready += 32;
        wait_ge(B + C_READY, ready);
        W32(B + F_SRC)[0] = i + 1;
        W32(B + F_SRC)[1] = blocks;
        spread(B + F_SRC, B + F_ROW, 16);
        uint32_t g = 0;
        for (uint32_t n = 0; n < halves; ++n) {
            const uint32_t nb = umin(HALF, blocks - n * HALF), base = B + P_RING + (n & 1) * HALF * BLOCK;
            if (n >= 2) wait_ge(B + C_CR + (n & 1) * 16, credit[n & 1] += 32);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t blk = base + b * BLOCK;
                volatile uint32_t* mt = W32(blk + 18 * T16);
                for (uint32_t s = 0; s < 8; ++s) {
                    while (g < hi && !wanted(g)) ++g;
                    const bool any = g < hi;
                    const uint32_t m = any ? mask[g] : 0, col = (s & 3) * 2, face = s >> 2, dst = blk + face * 1024 + (s & 3) * 128;
                    for (uint32_t q = 0; q < 32; ++q) {  // 4 tokens: two words of a face row
                        const uint32_t v = m >> q & 1 ? 0x3F803F80 : 0, w = ((q >> 4) * 2 + face) * 128 + (q & 15) * 8 + col;
                        mt[w] = v;
                        mt[w + 1] = v;
                    }
                    if (!any) {  // zeros: what lies there from before may be infinite
                        for (uint32_t p = 0; p < 36; ++p) noc_async_read(get_noc_addr(B + S_ZERO), dst + (p >> 1) * T16 + (p & 1) * 512, 128);
                        continue;
                    }
                    if (g >= own0) {  // tokens of the group itself: up to the token
                        const uint32_t q0 = (g * 4 + chip - g0) * 4;
                        for (uint32_t u = 0; u < 4 && q0 + u < nq; ++u) {
                            const uint32_t q = q0 + u, w = ((q >> 4) * 2 + face) * 128 + (q & 15) * 8 + col;
                            mt[w] = u ? 0x3F803F80 : 0x3F80;
                            mt[w + 1] = u == 3 ? 0x3F803F80 : u == 2 ? 0x3F80 : 0;
                        }
                    }
                    const uint64_t src = page(carg(A_LAT), GROUP, pt[g >> 4] * 16 + (g & 15));
                    for (uint32_t p = 0; p < 36; ++p) noc_async_read(src + p * 128, dst + (p >> 1) * T16 + (p & 1) * 512, 128);
                    mask[g++] = 0;
                }
                (void)mt[511];
            }
            noc_async_read_barrier();
            spread(base, base, nb * BLOCK);
            W32(B + F_SRC)[4] = (i + 1) << 8 | (n + 1);
            spread(B + F_SRC + 16, B + F_HALF, 16);
            noc_async_writes_flushed();
        }
    }
    noc_async_full_barrier();
    W32(B + STAMP_A)[1] = get_timestamp_32b();
}
