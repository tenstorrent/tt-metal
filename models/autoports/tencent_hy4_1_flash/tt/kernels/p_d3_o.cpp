// Prefill sparse attention, stage 3b, owner of a head, NCRISC: the gate's tiles and exp(sink). See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    W32(B + STAMP_A)[2] = get_timestamp_32b();
    const uint32_t r0 = me.x * PER, r1 = umin(r0 + PER, R);
    if (me.y >= 8 || r0 >= R) return;
    noc_async_read(page(carg(A_SINK), 64, 0), B + CHUNK2, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    W32(B + SINK)[0] = W32(B + CHUNK2)[me.y];
    (void)W32(B + SINK)[0];
    for (uint32_t r = r0; r < r1; ++r) {
        cb_reserve_back(H_G, 1);
        for (uint32_t j = 0; j < 8; ++j) noc_async_read(page(carg(A_GATE), T16, (carg(A_ROW0) + r) * 64 + me.y * 8 + j), B + P_GATE + ((r - r0) & 1) * 8 * T16 + j * T16, T16);
        noc_async_read_barrier();
        cb_push_back(H_G, 1);
    }
}
