// Prefill sparse attention, stage 3b, owner of a head, NCRISC: the gate's tiles and exp(sink). See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    W32(B + STAMP_A)[2] = get_timestamp_32b();
    const uint32_t counters[] = {C_W, C_CR, F_ROW, F_ROW + 16, F_HALF, F_HALF + 16, F_JOIN, F_JOIN + 16, C_JOIN};
    for (uint32_t c : counters) W32(B + c)[0] = 0;  // for a further pass over the next rows
    const Rows w(me.x, carg(A_ROW0));
    if (me.y >= 8 || w.lo >= w.hi) return;
    noc_async_read(page(carg(A_SINK), 64, 0), B + CHUNK2, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    W32(B + SINK)[0] = W32(B + CHUNK2)[me.y];
    (void)W32(B + SINK)[0];
    for (uint32_t r = w.lo; r < w.hi; ++r) {
        cb_reserve_back(H_G, 1);
        for (uint32_t j = 0; j < 8; ++j) noc_async_read(page(carg(A_GATE), T16, r * 64 + me.y * 8 + j), B + P_GATE + ((r - w.lo) & 1) * 8 * T16 + j * T16, T16);
        noc_async_read_barrier();
        cb_push_back(H_G, 1);
    }
}
