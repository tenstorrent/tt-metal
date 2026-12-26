// Prefill sparse attention, stage 3a, head core, NCRISC (NoC 0): the stream of latents. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    uint32_t N = 0, blocks = 0;
    Clock clock(B, 0);  // 0 waiting for compute (room), 1 for the row's first block, 2 for further ones, 3 own work
    auto room = [&] {  // for half N: half N - 2 is done
        clock(3);
        cb_reserve_back(H_HALF, 1);
        clock(0);
        if (N >= 2) noc_semaphore_inc(at(sender_core(me.set(), N % SENDERS), B + C_CR), 1);
    };
    for (uint32_t i = 0; i < rows_of(me.set()); ++i) {
        room();
        clock(3);
        wait_ge(B + F_ROW + (i & 1) * 16, i + 1);
        clock(1);
        const uint32_t nb = W32(B + F_ROW + (i & 1) * 16)[1], halves = (nb + HALF - 1) / HALF;
        blocks += nb;
        for (uint32_t n = 0; n < halves; ++n) {
            if (n) room();
            clock(3);
            wait_ge(B + F_HALF + (N & 1) * 16, N + 1);
            clock(2);
            cb_push_back(H_HALF, 1);
            ++N;
        }
    }
    noc_async_full_barrier();
    clock.end(3);
#ifdef P_CNT
    W32(B + P_CNT)[1001] = blocks, W32(B + P_CNT)[1002] = rows_of(me.set());
#endif
    W32(B + STAMP_A)[1] = get_timestamp_32b();
}
