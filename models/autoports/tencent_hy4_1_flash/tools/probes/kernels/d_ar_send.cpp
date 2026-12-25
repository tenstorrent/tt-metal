// all-reduce lane, BRISC: sends this chip's part (CB_RES: written by TRISC, or the initial data) to the 3 peers; the
// next iteration's part is this iteration's result (a chain, so time / iterations = latency)
#include "fab_ring.hpp"
constexpr uint32_t PKT = get_compile_time_arg_val(0), NP = get_compile_time_arg_val(1), PT = get_compile_time_arg_val(2);
constexpr uint32_t K = get_compile_time_arg_val(3);  // packets per counter bump on each of the two paths
constexpr uint32_t CB_RES = 8, CB_OWN = 9;
void kernel_main() {
    size_t a = 0;
    const uint32_t sync = get_arg_val<uint32_t>(a++), slot = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++), R = get_arg_val<uint32_t>(a++), iters = get_arg_val<uint32_t>(a++);
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    const uint32_t x = my_x[0], y = my_y[0];
    uint32_t t0 = 0, ts = 0, te = 0;
    for (uint32_t it = 0; it < iters; it++) {
        cb_wait_front(CB_RES, NP * PT);  // generation 0 (written by the host) was pushed by TRISC
        ts = (uint32_t)get_timestamp();
        if (it == 20) t0 = ts;
        cb_push_back(CB_OWN, NP * PT);
        const uint32_t src = slot + (it & 1) * NP * PKT;
        for (uint32_t p = 0; p < NP; p++) {
            // even / odd packets go round the ring opposite ways: a counter per way (no order between them)
            fr::to_all(r, l, src + p * PKT, PKT, x, y, sync + 16 * (me + 4 * (p & 1)), (R == 2) != (p & 1), (p / 2) % K == K - 1 || NP == 1);
        }
        te = (uint32_t)get_timestamp();
        noc_async_writes_flushed();
        cb_pop_front(CB_RES, NP * PT);
    }
    cb_wait_front(CB_RES, NP * PT);
    const uint32_t t1 = (uint32_t)get_timestamp();
    fr::W(sync + 160)[0] = t1 - t0;
    fr::W(sync + 160)[1] = ts;
    fr::W(sync + 160)[2] = te;
    fr::W(sync + 160)[3] = t1;
    cb_pop_front(CB_RES, NP * PT);
    noc_async_writes_flushed();
    r.close();
    l.close();
    noc_async_full_barrier();
}
