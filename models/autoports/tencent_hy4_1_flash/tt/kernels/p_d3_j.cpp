// Prefill sparse attention, stage 3a, sender of latents, BRISC (NoC 1): which tokens of a tile row want which group. Joins the lists of
// its 32 tokens and leaves the wanted groups with their masks for the sender. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), chip = get_arg_val<uint32_t>(1);
    const Role me(get_arg_val<uint32_t>(0));
    if (!me.sends()) return;
    const uint32_t set = me.s() / SENDERS;
    noc_async_read(page(carg(A_CHUNK), 4096, 0), B + CHUNK2, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t start = W32(B + CHUNK2)[0] + carg(A_ROW0) * 32, end = W32(B + CHUNK2)[1];
    uint32_t* mask = reinterpret_cast<uint32_t*>(B + S_MASK);
    for (uint32_t i = 0; i < S_GROUPS; ++i) mask[i] = 0;
    for (uint32_t i = 0; i < rows_of(set); ++i) {
        const uint32_t r = set + i * SETS, p0 = start + r * 32, own0 = p0 / 16, nq = p0 >= end ? 0 : umin(end - p0, 32);
        cb_reserve_back(H_LIST, 1);
        uint32_t n = 0;
        if (nq) {
            for (uint32_t q = 0; q < nq; ++q) noc_async_read(page(carg(A_SEL), LISTPAGE, (carg(A_ROW0) + r) * 32 + q), B + S_LISTS + q * LISTPAGE, LISTPAGE);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t q = 0; q < nq; ++q) {
                const uint32_t m = W32(B + S_LISTS + q * LISTPAGE)[0], bit = 1u << q;
                const uint16_t* l = reinterpret_cast<const uint16_t*>(B + S_LISTS + q * LISTPAGE + 4);
                for (uint32_t k = 0; k < m; ++k) mask[l[k]] |= bit;
            }
            // p0 is a multiple of 32 tokens: every chip has two of the row's 8 groups, own0 and own0 + 1
            uint32_t* jm = reinterpret_cast<uint32_t*>(B + S_JOIN + (i & 1) * JOIN + JM);
            uint16_t* jg = reinterpret_cast<uint16_t*>(B + S_JOIN + (i & 1) * JOIN + JG);
            for (uint32_t g = 0; g < own0 + 2; ++g) {
                const uint32_t v = mask[g];
                if (v == 0 && (g < own0 || (g * 4 + chip) * 4 >= end)) continue;
                jm[n] = v, jg[n++] = g;
                mask[g] = 0;
            }
        }
        W32(B + S_JOIN + (i & 1) * JOIN)[0] = n;
        (void)W32(B + S_JOIN + (i & 1) * JOIN)[0];
        cb_push_back(H_LIST, 1);
    }
    W32(B + STAMP_B)[1] = get_timestamp_32b();
}
