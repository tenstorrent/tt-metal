// 2D matmul, weights: every core of a grid row reads its share of a step's chunks from DRAM and multicasts them along the row, one chunk at
// a time: chunk c of the row (counted over all steps) comes from column c % 11, and the token goes on to the next column.
#include "p_m.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(0), y = get_arg_val<uint32_t>(1), me = get_arg_val<uint32_t>(2);
    const auto xs = [](uint32_t c) { return get_arg_val<uint32_t>(3 + c); };
    constexpr uint32_t IN1 = 1;
    const volatile uint32_t* t = W32(B + TAB);
    const uint32_t n = t[0];
    const uint64_t row = get_noc_multicast_addr(xs(0), y, xs(GX - 1), y, 0);
    t += 4;
    uint32_t i = 0, firsts = 0, turns = 0;
    W32(B + STAMPS)[0] = get_timestamp_32b();
    for (uint32_t s = 0; s < M_STEPS; ++s) {
        cb_reserve_back(IN1, 1);
        const uint32_t to = get_write_ptr(IN1), first = s * nc % GX;
        if (me != first) noc_semaphore_inc(get_noc_addr(xs(first), y, B + C_RDY1), 1);
        uint32_t j = i;
        for (; j < n && t[4 * j] == s; ++j) noc_async_read(get_noc_addr_from_bank_id<true>(t[4 * j + 1] & 7, base + (t[4 * j + 1] >> 3 << 6)), to + t[4 * j + 3], t[4 * j + 2]);
        noc_async_read_barrier();
        for (uint32_t c = s * nc + (me + GX - first) % GX; i < j; ++i, c += GX) {
            if (c == s * nc) wait_ge(B + C_RDY1, (GX - 1) * ++firsts);
            if (c) wait_ge(B + C_TURN1, ++turns);  // the chunk before is here and everywhere
            W32(B + C_ARR1)[0] = c + 1;
            (void)W32(B + C_ARR1)[0];
            train();
            noc_async_write_multicast(to + t[4 * i + 3], row | (to + t[4 * i + 3]), t[4 * i + 2], GX - 1, true);
            noc_async_write_multicast(B + C_ARR1, row | (B + C_ARR1), 4, GX - 1, false);
            noc_async_write_barrier();
            if (c + 1 < M_STEPS * nc) noc_semaphore_inc(get_noc_addr(xs((me + 1) % GX), y, B + C_TURN1), 1);
        }
        wait_ge(B + C_ARR1, (s + 1) * nc);
        cb_push_back(IN1, 1);
    }
    noc_async_atomic_barrier();
    W32(B + STAMPS)[1] = get_timestamp_32b();
}
