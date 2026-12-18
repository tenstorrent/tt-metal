// Chunked GDP prefill, phase 1 reader. Args: k, v, g, beta, const addresses, nch, first item, items.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    uint32_t a = 0;
    const InterleavedAddrGen<true> k{get_arg_val<uint32_t>(a++), BF};
    const InterleavedAddrGen<true> v{get_arg_val<uint32_t>(a++), BF};
    const InterleavedAddrGen<true> g{get_arg_val<uint32_t>(a++), FP};
    const InterleavedAddrGen<true> b{get_arg_val<uint32_t>(a++), FP};
    const InterleavedAddrGen<true> cst{get_arg_val<uint32_t>(a++), FP};
    const uint32_t nch = get_arg_val<uint32_t>(a++), first = get_arg_val<uint32_t>(a++);
    const uint32_t items = get_arg_val<uint32_t>(a++);
    read_tiles(cst, cb_c, 0, 5, FP);
    cb_reserve_back(cb_ga, 2);
    for (uint32_t it = first; it < first + items; ++it) {
        const uint32_t h = it / nch, c = it % nch;
        const uint32_t raw = get_write_ptr(cb_ga);  // scratch (never pushed)
        noc_async_read_page(c, g, raw);
        noc_async_read_page(c, b, raw + FP);
        noc_async_read_barrier();
        cb_reserve_back(cb_gx, 3);
        gate_tiles(raw, h, get_write_ptr(cb_gx));
        cb_push_back(cb_gx, 3);
        cb_reserve_back(cb_b, 3);
        beta_tiles(raw + FP, h, get_write_ptr(cb_b));
        cb_push_back(cb_b, 3);
        read_k(k, h, c);
        cb_reserve_back(cb_v, 6);
        const uint32_t l1 = get_write_ptr(cb_v);
        for (uint32_t j = 0; j < 3; ++j) {
            for (uint32_t vt = 0; vt < 2; ++vt) {
                noc_async_read_page(c * V_TILES_ROW + (6 * j + h) * 2 + vt, v, l1 + (j * 2 + vt) * BF);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_v, 6);
    }
}
