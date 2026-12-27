// Prefill, layer boundary, messages: this core's sums to the root of its tile row, the root's results back to all.
#include "api/dataflow/dataflow_api.h"
#include "p_b.hpp"
#ifdef FUSED
#include "p_side.hpp"
constexpr uint32_t A0 = 1;  // the first argument is p_side.hpp's word
#else
constexpr uint32_t A0 = 0;
#endif
inline void signal(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void await(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), C = B + B_CTL, me = get_arg_val<uint32_t>(A0);
    // counts are relative to what the counters held at the end of the last boundary, kept behind them
    uint32_t got = W32(C + BC_GOT)[1], done = W32(C + BC_DONE)[1];
    auto xy = [&](uint32_t i) { return get_arg_val<uint32_t>(A0 + 1 + i); };  // members, the root first
#ifdef FUSED
    // norms and F while the first exchange runs; the parked residual too, if it comes back here
    side_consts(B, get_arg_val<uint32_t>(0));
#if defined(SIDE_PARK) && SIDE_PARK == 2
    side_park(B, get_arg_val<uint32_t>(0));
#endif
    noc_async_read_barrier();
    signal(H_PAR);
#endif
    for (uint32_t s = 0; s < 3; ++s) {
        await(H_MSG);
        const uint32_t root = xy(0);
        noc_async_write(B + S_MSG, get_noc_addr(root & 0xff, root >> 8, B + S_SLOTS + me * MSG_BYTES[s]), MSG_BYTES[s]);
        noc_async_write_barrier();  // an atomic may overtake the data written before it
        noc_semaphore_inc(get_noc_addr(root & 0xff, root >> 8, C + BC_GOT), 1);
#ifdef ROOT
        wait_ge(C + BC_GOT, got += BM);
        signal(H_GO);
        await(H_RED);
        for (uint32_t i = 0; i < BM; ++i) {
            const uint32_t c = xy(i);
            noc_async_write(B + S_RES, get_noc_addr(c & 0xff, c >> 8, B + RET_AT[s]), RET_BYTES[s]);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < BM; ++i) {
            const uint32_t c = xy(i);
            noc_semaphore_inc(get_noc_addr(c & 0xff, c >> 8, C + BC_DONE), 1);
        }
#endif
        wait_ge(C + BC_DONE, ++done);
        signal(H_RET);
    }
    noc_async_atomic_barrier();
#if defined(FUSED) && defined(SIDE_PARK) && SIDE_PARK == 1
    side_park(B, get_arg_val<uint32_t>(0));  // the streams were final before the last reduction
#endif
    W32(C + BC_GOT)[1] = got;
    W32(C + BC_DONE)[1] = done;
}
