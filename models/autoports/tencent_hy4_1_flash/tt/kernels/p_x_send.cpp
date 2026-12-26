// Bank-side core, sends: forwards the slices to the workers' slots, then the slot's flag.
#include "p_x.hpp"

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t RB = 0;
    uint32_t busy = 0;
    for (uint32_t k = 0;; ++k) {
        cb_wait_front(RB, 1);
        invalidate_l1_cache();
        volatile uint32_t* d = W32(B + HDR + (k & 15) * 16);
        if (d[0] == STOP) break;
        const uint32_t w = WK + d[0], to = d[1], slot = d[2] & 0xff, flag = d[2] >> 8;
        for (uint32_t p = 0; p < XB; ++p) {
            cb_wait_front(RB, 1);
            const uint32_t t0 = get_timestamp_32b();
            noc_async_write(get_read_ptr(RB), at(B, w, to + p * BURST), p == XB - 1 ? LAST : BURST);
            noc_async_writes_flushed();
            busy += get_timestamp_32b() - t0;
            cb_pop_front(RB, 1);
        }
        *W32(B + STAGE) = flag;
        (void)*W32(B + STAGE);
        noc_async_write(B + STAGE, at(B, w, B + FLAGS + slot * 16), 4);
        noc_async_writes_flushed();
    }
    cb_pop_front(RB, 1);
    noc_async_write_barrier();
    W32(B + STAMPS)[24] = busy;
}
