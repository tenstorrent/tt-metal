// Worker core, second data movement: sends the rows of finished tasks into the inboxes of their tokens' adders.
#include "p_x.hpp"

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t RMO = 7;
    uint32_t head[NR];
    for (uint32_t i = 0; i < NR; ++i) head[i] = 0;
    uint32_t busy = 0;
    for (uint32_t t = 0;; ++t) {
        volatile uint32_t* h = hdr(B, t);
        wait_eq((uint32_t)h, t + 1);
        if (h[1] == 0) break;
        const uint32_t n = h[2];
        volatile uint16_t* tok = W16((uint32_t)h + H_T);
        for (uint32_t r = 0; r < n; r += 32) {
            cb_wait_front(RMO, 48);
            const uint32_t t0 = get_timestamp_32b(), m = n - r < 32 ? n - r : 32, from = get_read_ptr(RMO);
            for (uint32_t i = 0; i < m; ++i) fetch_add(at(B, RD + tok[r + i] % NR, B + C_TICKET), B + BRET + 16 * i);
            // With INBOX places and all workers sending, the count known from a visit before is nearly always too old: ask all adders at
            // once, while the tickets are on their way. One after the other these answers were most of the time spent here
            uint32_t left = (uint32_t)((1ull << m) - 1);
            auto ask = [&] {
                for (uint32_t i = 0; i < m; ++i)
                    if (left >> i & 1) noc_async_read(at(B, RD + tok[r + i] % NR, B + C_HEAD), B + HLAND + 16 * i, 4);
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t i = 0; i < m; ++i) {
                    if (!(left >> i & 1)) continue;
                    uint32_t& h = head[tok[r + i] % NR];
                    const uint32_t v = *W32(B + HLAND + 16 * i);
                    if ((int32_t)(v - h) > 0) h = v;
                }
            };
            ask();
            noc_async_atomic_barrier();
            invalidate_l1_cache();
            // a row waits only for room at its own adder, others go ahead: no circular wait
            while (true) {
                for (uint32_t i = 0; i < m; ++i) {
                    if (!(left >> i & 1)) continue;
                    const uint32_t k = tok[r + i], d = k % NR, ticket = *W32(B + BRET + 16 * i);
                    if ((int32_t)(ticket - head[d]) >= (int32_t)INBOX) continue;
                    volatile uint32_t* tr = W32(B + BTRL + 16 * i);
                    tr[0] = k / NR;
                    tr[1] = ticket + 1;
                    (void)tr[1];
                    noc_async_write(from + i * ROWB, at(B, RD + d, B + PINB + (ticket % INBOX) * ROWB), ROWB);
                    noc_async_write((uint32_t)tr, at(B, RD + d, B + PTRL + (ticket % INBOX) * 16), 16);
                    left &= ~(1u << i);
                }
                if (!left) break;
                ask();
            }
            noc_async_writes_flushed();
            cb_pop_front(RMO, 48);
            busy += get_timestamp_32b() - t0;
        }
    }
    fetch_add_end();
    noc_async_write_barrier();
    W32(B + STAMPS)[8] = get_timestamp_32b();
    W32(B + STAMPS)[9] = busy;
}
