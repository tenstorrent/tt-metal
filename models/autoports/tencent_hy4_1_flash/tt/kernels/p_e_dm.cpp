// Prefill, engram layer, messages: sums to the root of the tile row, gates back (as p_b_dm.cpp, one round, the same counters)
#include "api/dataflow/dataflow_api.h"
#include "p_e.hpp"
inline void signal(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void await(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), C = B + B_CTL, me = get_arg_val<uint32_t>(0);
    uint32_t got = W32(C + BC_GOT)[1], done = W32(C + BC_DONE)[1];
    auto xy = [&](uint32_t i) { return get_arg_val<uint32_t>(1 + i); };
    await(H_MSG);
    const uint32_t root = xy(0);
    noc_async_write(B + E_MSG, get_noc_addr(root & 0xff, root >> 8, B + E_SLOTS + me * EMSG), EMSG);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(root & 0xff, root >> 8, C + BC_GOT), 1);
#ifdef ROOT
    wait_ge(C + BC_GOT, got += BM);
    signal(H_GO);
    await(H_RED);
    for (uint32_t i = 0; i < BM; ++i) noc_async_write(B + E_RES, get_noc_addr(xy(i) & 0xff, xy(i) >> 8, B + E_RET), ERET);
    noc_async_write_barrier();
    for (uint32_t i = 0; i < BM; ++i) noc_semaphore_inc(get_noc_addr(xy(i) & 0xff, xy(i) >> 8, C + BC_DONE), 1);
#endif
    wait_ge(C + BC_DONE, ++done);
    signal(H_RET);
    noc_async_atomic_barrier();
    W32(C + BC_GOT)[1] = got;
    W32(C + BC_DONE)[1] = done;
}
