// b_read with a check: every burst's first / middle / last word against the expected pattern (word = its index in the
// bank, u32), poisoned before the slot is reused; REPS passes over the range so that host time can confirm the clock
#include "dram_stream.hpp"
constexpr uint32_t BURST = get_compile_time_arg_val(0), SLOTS = get_compile_time_arg_val(1);
void kernel_main() {
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    const uint32_t bank = get_arg_val<uint32_t>(1), addr = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3);
    const uint32_t ring = get_arg_val<uint32_t>(4), vc = get_arg_val<uint32_t>(5), first = get_arg_val<uint32_t>(6);
    const uint32_t reps = get_arg_val<uint32_t>(7);
    DramStream<BURST, SLOTS> s;
    uint32_t bad = 0;
    s.begin(bank, addr, ring, vc);
    constexpr uint32_t WN = BURST / 4;
    const uint32_t t0 = (uint32_t)get_timestamp();
    for (uint32_t r = 0; r < reps; r++) {
        s.src = 0;
        uint32_t rd = 0, exp = first;
        auto check = [&] {
            s.land();
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + rd);
            invalidate_l1_cache();
            bad += (p[0] != exp) + (p[WN / 2] != exp + WN / 2) + (p[WN - 1] != exp + WN - 1);
            p[0] = p[WN / 2] = p[WN - 1] = 0xdeadbeef;
            exp += WN;
            rd = rd + BURST == BURST * SLOTS ? 0 : rd + BURST;
        };
        s.wr = 0;
        for (uint32_t i = 0; i < SLOTS; i++) s.issue();
        for (uint32_t i = SLOTS; i < n; i++) {
            check();
            s.issue();
        }
        for (uint32_t i = 0; i < SLOTS; i++) check();
    }
    const uint32_t t1 = (uint32_t)get_timestamp();
    s.end();
    o[0] = t0; o[1] = t1; o[2] = bad;
}
