// Prefill sparse attention, stage 3a, head core, BRISC (NoC 1): weights of the head, queries' inputs. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    if (!rows_of(me.set())) return;
    for (uint32_t i = 0; i < WP; ++i) noc_async_read(page(carg(A_W), WPAGE, me.h() * WP + i), B + P_W + i * WPAGE, WPAGE);
    volatile uint32_t* o = W32(B + P_ONES);
    for (uint32_t i = 0; i < T16 / 4; ++i) o[i] = 0x3F803F80;
    noc_async_read_barrier();
    push(H_W);
    W32(B + STAMP_B)[0] = get_timestamp_32b();
    for (uint32_t i = 0; i < rows_of(me.set()); ++i) {
        const uint32_t r = me.set() + i * SETS;
        cb_reserve_back(H_Q, 1);
        noc_async_read(page(carg(A_QA), QPAGE, r), B + P_QN, QPAGE);
        noc_async_read(page(carg(A_ROPE), KRPAGE, r), B + P_ROPE, KRPAGE);
        noc_async_read_barrier();
        cb_push_back(H_Q, 1);
    }
}
