// Prefill sparse attention, stage 3a, head core, NCRISC (NoC 0): the stream of latents. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    uint32_t N = 0;
    auto room = [&] {  // for half N: half N - 2 is done
        cb_reserve_back(H_HALF, 1);
        if (N >= 2) noc_semaphore_inc(at(sender_core(me.set(), N % SENDERS), B + C_CR), 1);
    };
    for (uint32_t i = 0; i < rows_of(me.set()); ++i) {
        room();
        wait_ge(B + F_ROW + (i & 1) * 16, i + 1);
        const uint32_t halves = (W32(B + F_ROW + (i & 1) * 16)[1] + HALF - 1) / HALF;
        for (uint32_t n = 0; n < halves; ++n) {
            if (n) room();
            wait_ge(B + F_HALF + (N & 1) * 16, N + 1);
            cb_push_back(H_HALF, 1);
            ++N;
        }
    }
    noc_async_full_barrier();
    W32(B + STAMP_A)[1] = get_timestamp_32b();
}
