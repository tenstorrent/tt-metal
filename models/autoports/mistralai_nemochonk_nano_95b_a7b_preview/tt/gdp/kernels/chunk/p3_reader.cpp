// Chunked GDP prefill, phase 3 reader. Args: k, q, g, sel, const, wy, sc addresses, nch, first, items.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    uint32_t a = 0;
    const InterleavedAddrGen<true> k{get_arg_val<uint32_t>(a++), BF};
    const InterleavedAddrGen<true> q{get_arg_val<uint32_t>(a++), BF};
    const InterleavedAddrGen<true> g{get_arg_val<uint32_t>(a++), FP};
    const InterleavedAddrGen<true> sel{get_arg_val<uint32_t>(a++), FP};
    const InterleavedAddrGen<true> cst{get_arg_val<uint32_t>(a++), FP};
    const InterleavedAddrGen<true> wy{get_arg_val<uint32_t>(a++), FP};
    const InterleavedAddrGen<true> sc{get_arg_val<uint32_t>(a++), FP};
    const uint32_t nch = get_arg_val<uint32_t>(a++), first = get_arg_val<uint32_t>(a++);
    const uint32_t items = get_arg_val<uint32_t>(a++);
    read_tiles(cst, cb_c, 0, 5, FP);
    for (uint32_t it = first; it < first + items; ++it) {
        const uint32_t h = it / nch, c = it % nch;
        read_tiles(g, cb_ga, c, 1, FP);
        read_tiles(sel, cb_sel, h, 1, FP);
        read_k(k, h, c);
        read_tiles(q, cb_q, c * Q_TILES_ROW + h * 4, 4, BF);
        read_tiles(sc, cb_sc, it * SC_TILES, 8, FP);
        read_tiles(wy, cb_w, it * WY_TILES + WY_W, 12, FP);
        read_tiles(wy, cb_u, it * WY_TILES + WY_U, 6, FP);
    }
}
