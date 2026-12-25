// chained all-gather of S bytes per chip: iteration i+1 starts when the peers' iteration i has landed.
// MODE 0: all-gather (right range R, left range 3 - R); 1: ring shift by one hop; 2: to the opposite chip (2 hops)
#include "fab_ring.hpp"
constexpr uint32_t MODE = get_compile_time_arg_val(0), PKT = get_compile_time_arg_val(1);
constexpr uint32_t SIG = get_compile_time_arg_val(2);  // 1: every packet counts, 0: the last packet of each path only
void kernel_main() {
    size_t a = 0;
    const uint32_t sync = get_arg_val<uint32_t>(a++), slots = get_arg_val<uint32_t>(a++), S = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++), R = get_arg_val<uint32_t>(a++), iters = get_arg_val<uint32_t>(a++);
    const uint32_t base = get_arg_val<uint32_t>(a++);
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    const uint32_t x = my_x[0], y = my_y[0];
    const uint32_t np = (S + PKT - 1) / PKT;
    uint32_t t0 = 0;
    for (uint32_t it = 0; it < iters; it++) {
        if (it == 20) t0 = (uint32_t)get_timestamp();
        const uint32_t src = slots + me * S * 2 + (it & 1) * S;  // two generations per slot
        for (uint32_t p = 0; p < np; p++) {
            const uint32_t o = p * PKT, n = p + 1 < np ? PKT : S - o;
            if constexpr (MODE == 0) {
                fr::to_all(r, l, src + o, n, x, y, sync + 16 * me, (R == 2) != (p & 1), SIG || p + 2 >= np);
            } else if constexpr (MODE == 1) {
                r.send(src + o, n, x, y, src + o, sync + 16 * me, 1, 1, SIG || p + 2 >= np);
            } else {
                r.send(src + o, n, x, y, src + o, sync + 16 * me, 1, 2);
            }
        }
        const uint32_t want = base + (it + 1) * (SIG || np < 2 ? np : 2);
        for (uint32_t q = 0; q < 4; q++) {
            if (q != me && (MODE == 0 || (MODE == 1 && q == ((me + 3) & 3)) || (MODE == 2 && q == ((me + 2) & 3)))) {
                fr::wait_ge(sync + 16 * q, want);
            }
        }
    }
    const uint32_t t1 = (uint32_t)get_timestamp();
    fr::W(sync + 128)[0] = t1 - t0;
    noc_async_writes_flushed();
    r.close();
    l.close();
    noc_async_full_barrier();
}
