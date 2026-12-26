// Prefill sparse attention, stage 3a, sender of latents, BRISC (NoC 1): which tokens of a tile row want which group. Joins the lists of
// the 32 tokens of every fourth row and gives the wanted groups with their masks to the set's three makers of blocks. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), chip = get_arg_val<uint32_t>(1);
    const Role me(get_arg_val<uint32_t>(0));
    if (!me.sends()) return;
    const uint32_t set = me.s() / SENDERS, mine = me.s() % SENDERS, out = B + S_JOIN + 2 * JOIN;
    uint32_t credit = 0;
    Clock clock(B, 1);  // 0 start, 1 reading lists, 2 joining, 3 waiting for the place, 4 giving
    noc_async_read(page(carg(A_CHUNK), 4096, 0), B + CHUNK2, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t start = W32(B + CHUNK2)[0] + carg(A_ROW0) * 32, end = W32(B + CHUNK2)[1];
    uint32_t* mask = reinterpret_cast<uint32_t*>(B + S_MASK);
    for (uint32_t i = 0; i < S_GROUPS; ++i) mask[i] = 0;
    clock(0);
    for (uint32_t i = mine; i < rows_of(set); i += SENDERS) {
        const uint32_t r = set + i * SETS, p0 = start + r * 32, own0 = p0 / 16, nq = p0 >= end ? 0 : umin(end - p0, 32);
        uint32_t n = 0;
        if (nq) {
            for (uint32_t q = 0; q < nq; ++q) noc_async_read(page(carg(A_SEL), LISTPAGE, (carg(A_ROW0) + r) * 32 + q), B + S_LISTS + q * LISTPAGE, LISTPAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            clock(1);
            for (uint32_t q = 0; q < nq; ++q) {
                const uint32_t m = W32(B + S_LISTS + q * LISTPAGE)[0], bit = 1u << q;
                const uint16_t* l = reinterpret_cast<const uint16_t*>(B + S_LISTS + q * LISTPAGE + 4);
                uint32_t k = 0;
                for (; k + 4 <= m; k += 4) {  // a list holds a group once, so four at a time do not meet
                    uint32_t *a = mask + l[k], *b = mask + l[k + 1], *c = mask + l[k + 2], *d = mask + l[k + 3];
                    const uint32_t va = *a, vb = *b, vc = *c, vd = *d;
                    *a = va | bit, *b = vb | bit, *c = vc | bit, *d = vd | bit;
                }
                for (; k < m; ++k) mask[l[k]] |= bit;
            }
            // p0 is a multiple of 32 tokens: every chip has two of the row's 8 groups, own0 and own0 + 1
            uint32_t* jm = reinterpret_cast<uint32_t*>(out + JM);
            uint16_t* jg = reinterpret_cast<uint16_t*>(out + JG);
            for (uint32_t g = 0; g < own0 + 2; ++g) {
                const uint32_t v = mask[g];
                if (v == 0 && (g < own0 || (g * 4 + chip) * 4 >= end)) continue;
                jm[n] = v, jg[n++] = g;
                mask[g] = 0;
            }
        }
        W32(out)[0] = n;
        (void)W32(out)[0];
        (void)*reinterpret_cast<volatile uint16_t*>(out + JG + (n ? n - 1 : 0) * 2);
        W32(B + F_JSRC)[0] = i + 1;
        (void)W32(B + F_JSRC)[0];
        clock(2);
        if (i >= 2) wait_ge(B + C_JOIN, credit += MAKERS);  // all have used row i - 2
        clock(3);
        const uint32_t to = B + S_JOIN + (i & 1) * JOIN;
        for (uint32_t s = 1; s <= MAKERS; ++s) {
            const uint32_t core = sender_core(set, s);
            noc_async_write(out, at(core, to), JM + n * 4);
            if (n) noc_async_write(out + JG, at(core, to + JG), (n * 2 + 15) & ~15u);
        }
        noc_async_write_barrier();
        for (uint32_t s = 1; s <= MAKERS; ++s) noc_async_write(B + F_JSRC, at(sender_core(set, s), B + F_JOIN + (i & 1) * 16), 4);
        noc_async_write_barrier();
        clock(4);
    }
    noc_async_full_barrier();
    clock.end(4);
    W32(B + STAMP_B)[1] = get_timestamp_32b();
}
