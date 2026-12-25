#include "dram_stream.hpp"
constexpr uint32_t BURST = get_compile_time_arg_val(0), SLOTS = get_compile_time_arg_val(1);
void kernel_main() {
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    const uint32_t bank = get_arg_val<uint32_t>(1), addr = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3);
    const uint32_t ring = get_arg_val<uint32_t>(4), vc = get_arg_val<uint32_t>(5), xy = get_arg_val<uint32_t>(6);
    DramStream<BURST, SLOTS> s;
    if (xy) {
        s.begin_at(get_noc_addr(xy >> 8, xy & 0xff, addr), ring, vc);  // an explicit DRAM port
    } else {
        s.begin(bank, addr, ring, vc);
    }
    const uint32_t t0 = (uint32_t)get_timestamp();
    const uint32_t w = n < SLOTS ? n : SLOTS;
    for (uint32_t i = 0; i < w; i++) s.issue();
    for (uint32_t i = w; i < n; i++) {
        s.land();
        s.issue();
    }
    for (uint32_t i = 0; i < w; i++) s.land();
    const uint32_t t1 = (uint32_t)get_timestamp();
    s.end();
    o[0] = t0; o[1] = t1;
}
