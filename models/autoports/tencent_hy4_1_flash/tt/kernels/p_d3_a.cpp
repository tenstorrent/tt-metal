// Prefill sparse attention, stage 3a, head core, NCRISC (NoC 0): the stream of latents. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    for (uint32_t i = 0; i < rows_of(me.set()); ++i) {
        const uint32_t s = sender_core(me.set(), i % SENDERS);
        cb_reserve_back(H_HALF, 2);  // the row before is done
        noc_semaphore_inc(at(s, B + C_READY), 1);
        wait_ge(B + F_ROW, i + 1);
        const uint32_t halves = (W32(B + F_ROW)[1] + HALF - 1) / HALF;
        for (uint32_t n = 0; n < halves; ++n) {
            cb_reserve_back(H_HALF, 1);  // half n - 2 is done
            if (n >= 2) noc_semaphore_inc(at(s, B + C_CR + (n & 1) * 16), 1);
            wait_ge(B + F_HALF, (i + 1) << 8 | (n + 1));
            cb_push_back(H_HALF, 1);
        }
    }
    noc_async_full_barrier();
    W32(B + STAMP_A)[1] = get_timestamp_32b();
}
