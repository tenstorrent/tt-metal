// Prefill sparse attention, stage 2b, both data movement processors (half of the queries each): the best 511 of the four chips' lists,
// this chip's part of them to DRAM. See p_d2.hpp.
#include "p_d2.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), which = get_arg_val<uint32_t>(2), CH = CHUNK + which * 64;
    if (!which) W32(B + STAMP_B)[2] = get_timestamp_32b();
    if (!which)
        for (uint32_t c : {C_IQ, C_SC, C_CR, C_CHUNK}) W32(B + c)[0] = 0;  // for a further pass over the next rows
    noc_async_read(page(carg(A_CHUNK), T32, 0), B + CH, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const Me me(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), W32(B + CH)[0], W32(B + CH)[1], carg(A_ROW0));
    if (!me.on()) return;
    const Half h(me, which);
    uint32_t* a = reinterpret_cast<uint32_t*>(B + h.scratch);
    for (uint32_t q = me.q0() + h.k0; q < me.q0() + h.k1; ++q) {
        const uint32_t own = me.own(q), out = B + P_LIST + (q - me.q0()) * LISTPAGE;
        volatile uint16_t* l = reinterpret_cast<volatile uint16_t*>(out + 4);
        uint32_t n = 0;
        if (own <= PRIOR) {
            for (const uint32_t m = me.mine(own); n < m; ++n) l[n] = n;
        } else {
            auto at4 = [&](uint32_t c) { return B + P_EX + (c * PERQ + q - me.q0()) * XS; };
            uint32_t above = 0;
            List all[4];
            for (uint32_t c = 0; c < 4; ++c) all[c] = {reinterpret_cast<const uint32_t*>(at4(c) + XY), W32(at4(c))[0]};
            const uint32_t th = cut(all, 4, PRIOR, a, above);
            // equal scores at the cut: the lowest groups g = 4 local + chip. The lists ascend, so a merge finds the last one taken
            uint32_t pos[4] = {0, 0, 0, 0}, last = 0;
            for (uint32_t left = PRIOR - above; left; --left) {
                uint32_t best = ~0u, bc = 0;
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t *y = all[c].y, m = all[c].n;
                    while (pos[c] < m && y[pos[c]] != th) ++pos[c];
                    if (pos[c] == m) continue;
                    const uint32_t g = reinterpret_cast<volatile uint16_t*>(at4(c) + XG)[pos[c]] * 4 + c;
                    if (g < best) best = g, bc = c;
                }
                ++pos[bc];
                last = best;
            }
            const uint32_t m = all[me.chip].n, *y = all[me.chip].y;
            const uint16_t* gs = reinterpret_cast<const uint16_t*>(at4(me.chip) + XG);
            for (uint32_t i = 0; i < m; ++i)
                if (y[i] > th || (y[i] == th && above < PRIOR && gs[i] * 4 + me.chip <= last)) l[n++] = gs[i];
        }
        W32(out)[0] = n;
        (void)W32(out)[0];
        noc_async_write(out, page(carg(A_SEL), LISTPAGE, (carg(A_ROW0) + me.r) * 32 + q), LISTPAGE);
    }
    noc_async_full_barrier();
    if (!which) W32(B + STAMP_B)[3] = get_timestamp_32b();
}
