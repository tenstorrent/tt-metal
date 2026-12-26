// 2D matmul, weights: every core of a grid row reads its share of a step's chunks from DRAM and multicasts them along the row.
// M_STAGE: the core asks for its shares of all steps at once, into L1 at this offset. For matrices whose steps lie in one DRAM bank
// each (o_proj: decode's layout): step by step only an eighth of the DRAM would work. A core starts with its t[1]-th read, so that the
// first reads of all cores go to all banks: requests to a bank that is busy hold up those behind them to other banks.
#include "p_m.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(0), x0 = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2), x1 = get_arg_val<uint32_t>(3);
    constexpr uint32_t IN1 = 1;
    const volatile uint32_t* t = W32(B + TAB);
    const uint32_t n = t[0];
    const uint64_t row = get_noc_multicast_addr(x0, y, x1, y, 0);
    [[maybe_unused]] const uint32_t begin = t[1];
    t += 4;
#ifdef M_STAGE
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    uint32_t from = B + M_STAGE;
    const auto ask = [&](uint32_t k0, uint32_t k1) {
        uint32_t a = from;
        for (uint32_t k = 0; k < k1; a += t[4 * k + 2], ++k) {
            if (k < k0) continue;
            noc_async_read_set_trid(1 + k);
            noc_async_read(get_noc_addr_from_bank_id<true>(t[4 * k + 1] & 7, base + (t[4 * k + 1] >> 3 << 6)), a, t[4 * k + 2]);
        }
    };
    ask(begin, n);
    ask(0, begin);
    noc_async_read_set_trid(0);
#endif
    uint32_t i = 0, others = 0;
    W32(B + STAMPS)[0] = get_timestamp_32b();
    for (uint32_t s = 0; s < M_STEPS; ++s) {
        cb_reserve_back(IN1, 1);
        const uint32_t to = get_write_ptr(IN1);
        noc_semaphore_inc_multicast(row | (B + C_RDY1), 1, GX - 1);
        uint32_t j = i;
#ifdef M_STAGE
        for (; j < n && t[4 * j] == s; ++j) noc_async_read_barrier_with_trid(1 + j);
#else
        for (; j < n && t[4 * j] == s; ++j) noc_async_read(get_noc_addr_from_bank_id<true>(t[4 * j + 1] & 7, base + (t[4 * j + 1] >> 3 << 6)), to + t[4 * j + 3], t[4 * j + 2]);
        noc_async_read_barrier();
#endif
        if (j > i) {
            wait_ge(B + C_RDY1, (GX - 1) * (s + 1));
#ifdef M_STAGE
            for (uint32_t k = i; k < j; from += t[4 * k + 2], ++k) noc_async_write_multicast_loopback_src(from, row | (to + t[4 * k + 3]), t[4 * k + 2], GX);
#else
            for (uint32_t k = i; k < j; ++k) noc_async_write_multicast(to + t[4 * k + 3], row | (to + t[4 * k + 3]), t[4 * k + 2], GX - 1);
#endif
            noc_async_write_barrier();  // an atomic may overtake the data written before it
            noc_semaphore_inc_multicast(row | (B + C_ARR1), j - i, GX - 1);
        }
        others += nc - (j - i);
        i = j;
        wait_ge(B + C_ARR1, others);
        cb_push_back(IN1, 1);
    }
    noc_async_atomic_barrier();
    W32(B + STAMPS)[1] = get_timestamp_32b();
}
