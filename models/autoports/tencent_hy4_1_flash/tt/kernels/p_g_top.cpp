// Prefill, glue, every core: scores and keys of its tokens from the cores of their tile rows (16 fp32 tiles each), results to the
// index cores. On the bank-side cores also the zeros behind the inbox (128 words at the second common argument). G_SHARED: they lie
// among the scores and keys that this core may hold for others, and wait until the row's 32 tokens have been fetched.
#include "p_g_top.hpp"
void kernel_main() {
    const uint32_t X = get_common_arg_val<uint32_t>(0), key = get_common_arg_val<uint32_t>(2), score = get_common_arg_val<uint32_t>(3), me = get_arg_val<uint32_t>(0);
    constexpr uint32_t N = PT / PNI;
    const uint32_t n = top_tokens(me);
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t t = me + j * NHOME, i = t % 32, row = X + (i >> 4) * 2048 + (i & 15) * 64;
        uint32_t to = X + G_TOP + j * TOP_SLOT;
        noc_async_read_one_packet_set_state(at(X, t / 32, 0), 64);
        for (uint32_t k = 0; k < 2; ++k) {
            uint32_t from = row + (k ? key : score);
            for (uint32_t e = 0; e < 16; ++e, from += 4096, to += 128) {
                noc_async_read_one_packet_with_state(from, to);
                noc_async_read_one_packet_with_state(from + 1024, to + 64);
            }
        }
        if (j % 3 == 2 || j + 1 == n) {
            noc_async_read_barrier();
            W32(X + TOP_READY)[0] = j + 1;
#ifdef G_SHARED
            for (uint32_t k = j / 3 * 3; k <= j; ++k) noc_semaphore_inc(at(X, (me + k * NHOME) / 32, X + TOP_READ), 1);
#endif
        }
    }
    for (uint32_t j = 0; j < n; ++j) {
        volatile uint32_t* done = W32(X + TOP_DONE + j % 3 * 16);
        while (*done <= j / 3) invalidate_l1_cache();
        const uint32_t t = me + j * NHOME, from = X + G_TOP + j * TOP_SLOT;
        noc_async_write(from + TOP_IDS, at(X, WK + t / N, X + IDS + t % N * TOPK * 2), TOPK * 2);
        noc_async_write(from + TOP_WTS, at(X, WK + t / N, X + WTS + t % N * TOPK * 4), TOPK * 4);
    }
    noc_async_write_barrier();
    if (get_arg_val<uint32_t>(1)) {
#ifdef G_SHARED
        while (me < PT / 32 && *W32(X + TOP_READ) < 32) invalidate_l1_cache();
#endif
        volatile uint32_t* z = W32(X + get_common_arg_val<uint32_t>(1));
        for (uint32_t i = 0; i < 128; ++i) z[i] = 0;
        (void)z[127];
    }
    noc_async_atomic_barrier();
}
