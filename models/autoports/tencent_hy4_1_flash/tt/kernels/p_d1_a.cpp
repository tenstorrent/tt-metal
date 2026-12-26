// Prefill sparse attention, stage 1, NCRISC (NoC 0): constants, raw tiles to the owners of their rows. See p_d.hpp.
#include "p_d.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), base = 0;
    const Me me(get_arg_val<uint32_t>(0));
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    noc_async_read(page(carg(A_CHUNK), T32, 0), B + CHUNK, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    W32(B + C_CHUNK)[0] = 1;
    if (me.q() || me.k())
        for (uint32_t i = 0; i < CPAGES; ++i) noc_async_read(page(carg(A_CONST), T32, i), B + P_CONST + i * T32, T32);
    if (me.k()) {
        noc_async_read(page(carg(A_ROPE), KRPAGE, me.k_row()), B + P_ROPE, KRPAGE);
        noc_async_read(page(carg(A_ROPEK), KRPAGE, me.k_row()), B + P_ROPEK, KRPAGE);
    }
    for (uint32_t r = 0; r < me.rows(); ++r) {
        const uint32_t oq = r * 11 + me.x, ok = (4 + r) * 11 + me.x;
        uint32_t nq = 0, nk = 0;
        for (uint32_t c = 0; c < PD_COLS; ++c) {
            const uint32_t t = W32(B + TILECOLS)[c], src = B + P_IN + (r * PD_COLS + c) * T32;
            if (t >> 8 == 1) noc_async_write(src, at(oq, B + P_QRAW + (t & 255) * T32), T32), ++nq;
            if (t >> 8 == 2) noc_async_write(src, at(ok, B + P_KRAW + (t & 255) * T32), T32), ++nk;
        }
        noc_async_write_barrier();  // counts may overtake data
        if (nq) noc_semaphore_inc(at(oq, B + C_RAWQ), nq);
        if (nk) noc_semaphore_inc(at(ok, B + C_RAWK), nk);
    }
    noc_async_read_barrier();
    if (me.k()) wait_ge(B + C_RAWK, base + KT), push(H_TASKK);
    if (me.q()) wait_ge(B + C_RAWQ, base + 32), push(H_TASKQ);
    W32(B + STAMP_A)[1] = get_timestamp_32b();
    noc_async_full_barrier();
}
