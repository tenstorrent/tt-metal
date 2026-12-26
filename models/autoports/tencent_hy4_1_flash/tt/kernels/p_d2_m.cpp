// Prefill sparse attention, stage 2b, BRISC: the best 511 of the four chips' lists, this chip's part of them to DRAM. See p_d2.hpp.
#include "p_d2.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    W32(B + STAMP_B)[2] = get_timestamp_32b();
    for (uint32_t c : {C_IQ, C_SC, C_CR, C_CHUNK}) W32(B + c)[0] = 0;  // for a further pass over the next rows
    noc_async_read(page(carg(A_CHUNK), T32, 0), B + CHUNK, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const Me me(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), chunk(B, 0), chunk(B, 1), carg(A_ROW0));
    if (!me.on()) return;
    uint32_t* a = reinterpret_cast<uint32_t*>(B + P_SORT);
    for (uint32_t q = me.q0(); q < me.q1(); ++q) {
        const uint32_t own = me.own(q), out = B + P_LIST + (q - me.q0()) * LISTPAGE;
        volatile uint16_t* l = reinterpret_cast<volatile uint16_t*>(out + 4);
        uint32_t n = 0;
        if (own <= PRIOR) {
            for (const uint32_t m = me.mine(own); n < m; ++n) l[n] = n;
        } else {
            auto at4 = [&](uint32_t c) { return B + P_EX + (c * PERQ + q - me.q0()) * XS; };
            uint32_t t = 0, above = 0;
            for (uint32_t c = 0; c < 4; ++c)
                for (uint32_t i = 0, m = W32(at4(c))[0]; i < m; ++i) a[t++] = W32(at4(c) + XY)[i];
            const uint32_t th = kth(a, t, PRIOR);
            // equal scores at the cut: the lowest groups g = 4 local + chip. The lists ascend, so a merge finds the last one taken
            uint32_t pos[4] = {0, 0, 0, 0}, last = 0;
            for (uint32_t i = 0; i < t; ++i) above += a[i] > th;
            for (uint32_t left = PRIOR - above; left; --left) {
                uint32_t best = ~0u, bc = 0;
                for (uint32_t c = 0; c < 4; ++c) {
                    volatile uint32_t* y = W32(at4(c) + XY);
                    const uint32_t m = W32(at4(c))[0];
                    while (pos[c] < m && y[pos[c]] != th) ++pos[c];
                    if (pos[c] == m) continue;
                    const uint32_t g = reinterpret_cast<volatile uint16_t*>(at4(c) + XG)[pos[c]] * 4 + c;
                    if (g < best) best = g, bc = c;
                }
                ++pos[bc];
                last = best;
            }
            const uint32_t x = at4(me.chip), m = W32(x)[0];
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t y = W32(x + XY)[i], g = reinterpret_cast<volatile uint16_t*>(x + XG)[i];
                if (y > th || (y == th && above < PRIOR && g * 4 + me.chip <= last)) l[n++] = g;
            }
        }
        W32(out)[0] = n;
        (void)W32(out)[0];
        noc_async_write(out, page(carg(A_SEL), LISTPAGE, (carg(A_ROW0) + me.r) * 32 + q), LISTPAGE);
    }
    noc_async_full_barrier();
    W32(B + STAMP_B)[3] = get_timestamp_32b();
}
