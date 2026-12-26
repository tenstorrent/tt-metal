// Prefill sparse attention, stage 2a, BRISC (NoC 1): queries and scores between the cores of a team, then the chip's best 511 groups
// of each of this core's tokens. See p_d2.hpp.
#include "p_d2.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), base = 0;
    wait_ge(B + C_CHUNK, 1);
    const Me me(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), chunk(B, 0), chunk(B, 1));
    const uint32_t team = me.r * TEAM, mine = B + P_EX + me.chip * PERQ * XS;
    if (!me.on()) return;
    if (me.scored()) {
        for (uint32_t i = 0; i < me.heads(); ++i) {
            const uint32_t a = B + P_IQ + (me.j + i * TEAM) * 4 * T16;
            pop(H_IQ);
            for (uint32_t j = 0; j < TEAM; ++j)
                if (j != me.j) noc_async_write(a, at(team + j, a), 4 * T16);
            noc_async_write_barrier();  // counts may overtake data
            for (uint32_t j = 0; j < TEAM; ++j) noc_semaphore_inc(at(team + j, B + C_IQ), 1);
        }
        const uint32_t n = me.my_tiles(), all = me.tiles();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t s = me.j + i * TEAM, from = B + P_SC + i * T32;
            pop(H_SC);
            for (uint32_t q = 0; q < 32; ++q) {
                const uint32_t to = B + P_SCIN + ((q % PERQ) * all + s) * 128, row = (q >> 4) * 2048 + (q & 15) * 64;
                noc_async_write(from + row, at(team + q / PERQ, to), 64);
                noc_async_write(from + row + 1024, at(team + q / PERQ, to + 64), 64);
            }
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j * PERQ < 32; ++j)
            if (n) noc_semaphore_inc(at(team + j, B + C_SC), n);
        if (me.q0() < me.q1()) wait_ge(B + C_SC, base + all);
        W32(B + STAMP_B)[0] = get_timestamp_32b();
        invalidate_l1_cache();
        uint32_t* a = reinterpret_cast<uint32_t*>(B + P_SORT);
        for (uint32_t q = me.q0(); q < me.q1(); ++q) {
            const uint32_t x = mine + (q - me.q0()) * XS, lim = me.mine(me.own(q));
            const uint32_t* y = reinterpret_cast<const uint32_t*>(B + P_SCIN + (q - me.q0()) * all * 128);
            volatile uint32_t* xy = W32(x + XY);
            volatile uint16_t* xg = reinterpret_cast<volatile uint16_t*>(x + XG);
            uint32_t m = 0;
            if (lim <= PRIOR) {
                for (; m < lim; ++m) xy[m] = y[m], xg[m] = m;
            } else {
                for (uint32_t g = 0; g < lim; ++g) a[g] = y[g];
                const uint32_t th = kth(a, lim, PRIOR);
                uint32_t above = 0;
                for (uint32_t g = 0; g < lim; ++g) above += y[g] > th;
                for (uint32_t g = 0, ties = PRIOR - above; g < lim; ++g) {
                    if (y[g] < th) continue;
                    if (y[g] == th) {
                        if (!ties) continue;
                        --ties;
                    }
                    xy[m] = y[g], xg[m++] = g;
                }
            }
            W32(x)[0] = m;
            (void)W32(x)[0];
        }
    }
    W32(B + STAMP_B)[1] = get_timestamp_32b();
    noc_async_full_barrier();
}
