// Chunked GDP prefill, phase 1 writer. Common args: wy, g, beta addresses, n_valid (tokens >= n_valid: g, beta = 0); per core: nch, first item, items.
// Builds the exact gate tiles and the beta broadcast (chunk_dm.h) one item ahead of the compute, and writes each
// item's W, U0, A, B.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> wy{get_common_arg_val<uint32_t>(0), FP};
    const InterleavedAddrGen<true> g{get_common_arg_val<uint32_t>(1), FP};
    const InterleavedAddrGen<true> b{get_common_arg_val<uint32_t>(2), FP};
    const uint32_t n_valid = get_common_arg_val<uint32_t>(3);
    const uint32_t nch = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), items = get_arg_val<uint32_t>(2);
    cb_reserve_back(cb_ga, 2);
    const uint32_t raw = get_write_ptr(cb_ga);  // scratch (never pushed)
    push_gates<true>(g, b, raw, first / nch, first % nch, chunk_valid(first % nch, n_valid));
    for (uint32_t it = first; it < first + items; ++it) {
        if (it + 1 < first + items) {
            GC_ZONE("c1-wg");
            push_gates<true>(g, b, raw, (it + 1) / nch, (it + 1) % nch, chunk_valid((it + 1) % nch, n_valid));
        }
        const uint32_t base = it * WY_TILES;
        {
            GC_ZONE("c1-wwu");  // includes the wait for W / U0
            write_tiles(wy, cb_wo, base + WY_W, 12, FP);
            write_tiles(wy, cb_uo, base + WY_U, 6, FP);
        }
        {
            GC_ZONE("c1-wab");
            write_tiles(wy, cb_a, base + WY_A, 16, FP);
            write_tiles(wy, cb_bo, base + WY_B, 8, FP);
        }
    }
}
