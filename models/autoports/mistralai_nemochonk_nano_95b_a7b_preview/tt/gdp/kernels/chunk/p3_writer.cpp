// Chunked GDP prefill, phase 3 writer: O (2 tiles) of item (h, c) to o [1, 1, T, 384] fp32 (tile c*12 + 2h + vt).
// Args: o address, nch, first, items.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> o{get_arg_val<uint32_t>(0), FP};
    const uint32_t nch = get_arg_val<uint32_t>(1), first = get_arg_val<uint32_t>(2), items = get_arg_val<uint32_t>(3);
    for (uint32_t it = first; it < first + items; ++it) {
        const uint32_t h = it / nch, c = it % nch;
        write_tiles(o, cb_vb, c * 12 + 2 * h, 2, FP);
    }
}
