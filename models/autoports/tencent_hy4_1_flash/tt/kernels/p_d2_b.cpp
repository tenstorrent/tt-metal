// Prefill sparse attention, stage 2a, BRISC (NoC 1): queries and scores between the cores of a team, then the chip's best 511 groups
// of each of this core's tokens. See p_d2.hpp.
#include "p_d2.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), base = 0;
    wait_ge(B + C_CHUNK, 1);
    const Me me(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), chunk(B, 0), chunk(B, 1), carg(A_ROW0));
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
        const uint32_t n = me.my_tiles(), all = me.tiles(), chosen = (31 / PERQ) + 1;
        const bool selects = me.q0() < me.q1();
        uint32_t* a = reinterpret_cast<uint32_t*>(B + P_SORT);                          // scores, reordered
        uint32_t* ty = a + PRIOR + PORT * 32;                                           // scores and groups of the candidates, ascending groups
        uint16_t* tg = reinterpret_cast<uint16_t*>(ty + PRIOR + PORT * 32);
        uint32_t count[PERQ] = {}, floor[PERQ] = {};
        for (uint32_t p = 0, i = 0; p * PORT < all; ++p) {
            const uint32_t first = p * PORT, stop = umin(first + PORT, all), i0 = i;
            wait_ge(B + C_CR, base + p * chosen);  // all have taken the portion before
            for (; i < n && me.j + i * TEAM < stop; ++i) {
                const uint32_t s = me.j + i * TEAM - first, from = B + P_SC + i % SCR * T32;
                cb_wait_front(H_SC, 1);
                for (uint32_t q = 0; q < 32; ++q) {
                    const uint32_t to = B + P_SCIN + (q % PERQ * PORT + s) * 128, row = (q >> 4) * 2048 + (q & 15) * 64;
                    noc_async_write(from + row, at(team + q / PERQ, to), 64);
                    noc_async_write(from + row + 1024, at(team + q / PERQ, to + 64), 64);
                }
                noc_async_write_barrier();
                cb_pop_front(H_SC, 1);
            }
            if (i > i0)
                for (uint32_t j = 0; j < chosen; ++j) noc_semaphore_inc(at(team + j, B + C_SC), i - i0);
            if (!selects) continue;
            wait_ge(B + C_SC, base + stop);
            W32(B + STAMP_B)[0] = get_timestamp_32b();
            invalidate_l1_cache();
            for (uint32_t k = 0; k < me.q1() - me.q0(); ++k) {
                const uint32_t x = mine + k * XS, lim = umin(me.mine(me.own(me.q0() + k)), stop * 32), g0 = first * 32;
                if (lim <= g0) continue;
                const uint32_t* y = reinterpret_cast<const uint32_t*>(B + P_SCIN + k * PORT * 128);
                uint32_t* xy = reinterpret_cast<uint32_t*>(x + XY);
                uint16_t* xg = reinterpret_cast<uint16_t*>(x + XG);
                count[k] = keep_best(y, g0, lim - g0, xy, xg, count[k], floor[k], a, ty, tg);
            }
            for (uint32_t j = 0; j < TEAM; ++j) noc_semaphore_inc(at(team + j, B + C_CR), 1);
        }
        for (uint32_t k = 0; k < me.q1() - me.q0(); ++k) {
            W32(mine + k * XS)[0] = count[k];
            (void)W32(mine + k * XS)[0];
        }
    }
    W32(B + STAMP_B)[1] = get_timestamp_32b();
    noc_async_full_barrier();
}
