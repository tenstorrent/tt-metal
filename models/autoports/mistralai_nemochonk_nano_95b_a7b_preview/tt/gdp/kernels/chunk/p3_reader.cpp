// Chunked GDP prefill, phase 3 reader. Common args: k, q, const, wy, sc, scl addresses; per core: nch, first, items.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> k{get_common_arg_val<uint32_t>(0), BF};
    const InterleavedAddrGen<true> q{get_common_arg_val<uint32_t>(1), BF};
    const InterleavedAddrGen<true> cst{get_common_arg_val<uint32_t>(2), FP};
    const InterleavedAddrGen<true> wy{get_common_arg_val<uint32_t>(3), FP};
    const InterleavedAddrGen<true> sc{get_common_arg_val<uint32_t>(4), FP};
    const InterleavedAddrGen<true> scl{get_common_arg_val<uint32_t>(5), BF};
    const uint32_t nch = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), items = get_arg_val<uint32_t>(2);
#ifdef GDP_FUSE_NORM
    // common 6..9: proj address, its tiles per tile row, z's first column tile, o_norm tiles (h*2+vt) address
    const InterleavedAddrGen<true> proj{get_common_arg_val<uint32_t>(6), BF};
    const uint32_t proj_row = get_common_arg_val<uint32_t>(7), z0 = get_common_arg_val<uint32_t>(8);
    const InterleavedAddrGen<true> onorm{get_common_arg_val<uint32_t>(9), FP};
#endif
    read_tiles(cst, cb_c, 0, gc_n_const, FP);
    cb_reserve_back(cb_kraw, 12);
    const uint32_t kraw = get_write_ptr(cb_kraw);  // scratch (never pushed)
    for (uint32_t it = first; it < first + items; ++it) {
        GC_ZONE("c3-rd");
        const uint32_t h = it / nch, c = it % nch;
        read_rows_t(k, K_TILES_ROW, 4, h, c, kraw, cb_k);
        read_tiles(q, cb_q, c * Q_TILES_ROW + h * 4, 4, BF);
#if GC_EXPT == 3  // timing experiment: no S reads
        cb_reserve_back(cb_n, 8);
        cb_push_back(cb_n, 8);
        cb_reserve_back(cb_inv, 8);
        cb_push_back(cb_inv, 8);
#else
        read_tiles(sc, cb_n, it * SC_TILES, 8, FP);     // S^T_c hi (compute: cb_hi8)
#ifdef GC_LO_BF16
        read_tiles(scl, cb_inv, it * SC_TILES, 8, BF);  // lo, bf16 (cb_lo8)
#else
        (void)scl;
        read_tiles(sc, cb_inv, it * SC_TILES + 8, 8, FP);  // lo (cb_lo8)
#endif
#endif
        read_tiles(wy, cb_w, it * WY_TILES + WY_W, 12, FP);
        read_tiles(wy, cb_u, it * WY_TILES + WY_U, 6, FP);
#ifdef GDP_FUSE_NORM
        read_tiles(proj, cb_z, c * proj_row + z0 + 2 * h, 2, BF);
        read_tiles(onorm, cb_on, 2 * h, 2, FP);
#endif
    }
}
