// Chunked GDP prefill, phase 2 writer: S^T_c column vt of every chunk to the Sc tensor (item tiles kt*2+vt), then the
// final state to rec (tile base s1 + kt*2 + vt). Args: sc, rec addresses, h, vt, nch, s1.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> sc{get_arg_val<uint32_t>(0), FP};
    const InterleavedAddrGen<true> rec{get_arg_val<uint32_t>(1), FP};
    const uint32_t h = get_arg_val<uint32_t>(2), vt = get_arg_val<uint32_t>(3), nch = get_arg_val<uint32_t>(4);
    const uint32_t s1 = get_arg_val<uint32_t>(5);
    for (uint32_t c = 0; c <= nch; ++c) {
        // split_hi_lo emits one tile per pass: wait them one at a time
        for (uint32_t kt = 0; kt < 4; ++kt) {
            cb_wait_front(cb_so, 1);
            const uint32_t l1 = get_read_ptr(cb_so);
            if (c < nch) {
                noc_async_write_page((h * nch + c) * SC_TILES + kt * 2 + vt, sc, l1);
            } else {
                noc_async_write_page(s1 + kt * 2 + vt, rec, l1);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_so, 1);
        }
    }
}
