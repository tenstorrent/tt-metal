// Chunked GDP prefill, phase 1 reader. Args: k, v, g, beta, const addresses, nch, first item, items.
// Per item: exact gate tiles and the beta broadcast (computed here, chunk_dm.h), then K and V rows t-major.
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
    read_tiles(cst, cb_c, 0, gc_n_const, FP);
    cb_reserve_back(cb_ga, 2);
    cb_reserve_back(cb_kraw, 12);
    const uint32_t raw = get_write_ptr(cb_ga), kraw = get_write_ptr(cb_kraw);  // scratch (never pushed)
    for (uint32_t it = first; it < first + items; ++it) {
        const uint32_t h = it / nch, c = it % nch;
        noc_async_read_page(c, g, raw);
        noc_async_read_page(c, b, raw + FP);
        noc_async_read_barrier();
        cb_reserve_back(cb_gx, GX_P1);
        gate_tiles_p1(raw, h, get_write_ptr(cb_gx));
        cb_push_back(cb_gx, GX_P1);
        cb_reserve_back(cb_b, 3);
        beta_tiles(raw + FP, h, get_write_ptr(cb_b));
        cb_push_back(cb_b, 3);
        read_rows_t(k, K_TILES_ROW, 4, h, c, kraw, cb_k);
        read_rows_t(v, V_TILES_ROW, 2, h, c, kraw, cb_v);
    }
}
