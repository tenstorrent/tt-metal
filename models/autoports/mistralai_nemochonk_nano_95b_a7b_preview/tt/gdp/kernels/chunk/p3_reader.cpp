// Chunked GDP prefill, phase 3 reader. Common args: k, q, const, wy, sc addresses; per core: nch, first, items.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> k{get_common_arg_val<uint32_t>(0), BF};
    const InterleavedAddrGen<true> q{get_common_arg_val<uint32_t>(1), BF};
    const InterleavedAddrGen<true> cst{get_common_arg_val<uint32_t>(2), FP};
    const InterleavedAddrGen<true> wy{get_common_arg_val<uint32_t>(3), FP};
    const InterleavedAddrGen<true> sc{get_common_arg_val<uint32_t>(4), FP};
    const uint32_t nch = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), items = get_arg_val<uint32_t>(2);
    read_tiles(cst, cb_c, 0, gc_n_const, FP);
    cb_reserve_back(cb_kraw, 12);
    const uint32_t kraw = get_write_ptr(cb_kraw);  // scratch (never pushed)
    for (uint32_t it = first; it < first + items; ++it) {
        const uint32_t h = it / nch, c = it % nch;
        read_rows_t(k, K_TILES_ROW, 4, h, c, kraw, cb_k);
        read_tiles(q, cb_q, c * Q_TILES_ROW + h * 4, 4, BF);
        read_tiles(sc, cb_sc, it * SC_TILES, 8, FP);
        read_tiles(wy, cb_w, it * WY_TILES + WY_W, 12, FP);
        read_tiles(wy, cb_u, it * WY_TILES + WY_U, 6, FP);
    }
}
