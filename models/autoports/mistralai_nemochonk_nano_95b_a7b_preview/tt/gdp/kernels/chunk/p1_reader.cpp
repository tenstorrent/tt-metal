// Chunked GDP prefill, phase 1 reader. Args: k, v, const addresses, nch, first item, items.
// Per item: K and V rows t-major (the writer builds the gate tiles).
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    uint32_t a = 0;
    const InterleavedAddrGen<true> k{get_arg_val<uint32_t>(a++), BF};
    const InterleavedAddrGen<true> v{get_arg_val<uint32_t>(a++), BF};
    const InterleavedAddrGen<true> cst{get_arg_val<uint32_t>(a++), FP};
    const uint32_t nch = get_arg_val<uint32_t>(a++), first = get_arg_val<uint32_t>(a++);
    const uint32_t items = get_arg_val<uint32_t>(a++);
    read_tiles(cst, cb_c, 0, gc_n_const, FP);
    cb_reserve_back(cb_kraw, 12);
    const uint32_t kraw = get_write_ptr(cb_kraw);  // scratch (never pushed)
    for (uint32_t it = first; it < first + items; ++it) {
        const uint32_t h = it / nch, c = it % nch;
        read_rows_t(k, K_TILES_ROW, 4, h, c, kraw, cb_k);
        read_rows_t(v, V_TILES_ROW, 2, h, c, kraw, cb_v);
    }
}
