// Chunked GDP prefill, phase 2 writer: S^T_c column vt of every chunk as its hi part (fp32, Sc) and lo part (bf16,
// Scl), item tiles kt*2+vt, then the final state to rec (tile base s1 + kt*2 + vt). Common args: sc, rec addresses,
// the slot's tile base in rec, scl address; per
// core: h, vt, nch.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> sc{get_common_arg_val<uint32_t>(0), FP};
    const InterleavedAddrGen<true> rec{get_common_arg_val<uint32_t>(1), FP};
    const uint32_t h = get_arg_val<uint32_t>(0), vt = get_arg_val<uint32_t>(1), nch = get_arg_val<uint32_t>(2);
    const uint32_t s1 = get_common_arg_val<uint32_t>(2) + h * 8;
#ifdef GC_LO_BF16
    const InterleavedAddrGen<true> scl{get_common_arg_val<uint32_t>(3), BF};
    for (uint32_t c = 0; c < nch; ++c) {  // S^T_c as hi (4 fp32 tiles, Sc) and lo (4 bf16 tiles, Scl)
        cb_wait_front(cb_so, 4);
        cb_wait_front(cb_sol, 4);
        const uint32_t l1 = get_read_ptr(cb_so), l1l = get_read_ptr(cb_sol);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            noc_async_write_page((h * nch + c) * SC_TILES + kt * 2 + vt, sc, l1 + kt * FP);
            noc_async_write_page((h * nch + c) * SC_TILES + kt * 2 + vt, scl, l1l + kt * BF);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_so, 4);
        cb_pop_front(cb_sol, 4);
    }
#else
    for (uint32_t c = 0; c < nch; ++c) {  // S^T_c as hi (4 tiles) then lo (4 tiles)
        cb_wait_front(cb_so, 8);
        const uint32_t l1 = get_read_ptr(cb_so);
        for (uint32_t i = 0; i < 8; ++i) {
            noc_async_write_page((h * nch + c) * SC_TILES + (i >> 2) * 8 + (i & 3) * 2 + vt, sc, l1 + i * FP);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_so, 8);
    }
#endif
    cb_wait_front(cb_so, 4);  // the final state
    const uint32_t l1 = get_read_ptr(cb_so);
    for (uint32_t kt = 0; kt < 4; ++kt) {
        noc_async_write_page(s1 + kt * 2 + vt, rec, l1 + kt * FP);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_so, 4);
}
