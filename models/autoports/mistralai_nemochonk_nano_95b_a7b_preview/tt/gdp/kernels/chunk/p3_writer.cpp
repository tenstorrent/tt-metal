// Chunked GDP prefill, phase 3 writer. Common args: o, g addresses; per core: nch, first item, items. Builds the gate tiles one item
// ahead of the compute (chunk_dm.h) and writes each item's outputs.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> o{get_common_arg_val<uint32_t>(0), FP};
    const InterleavedAddrGen<true> g{get_common_arg_val<uint32_t>(1), FP};
    const uint32_t nch = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), items = get_arg_val<uint32_t>(2);
    cb_reserve_back(cb_ga, 1);
    const uint32_t raw = get_write_ptr(cb_ga);  // scratch (never pushed)
    push_gates<false>(g, g, raw, first / nch, first % nch);
    for (uint32_t it = first; it < first + items; ++it) {
        if (it + 1 < first + items) {
            push_gates<false>(g, g, raw, (it + 1) / nch, (it + 1) % nch);
        }
        const uint32_t h = it / nch, c = it % nch;
        write_tiles(o, cb_vb, c * 12 + 2 * h, 2, FP);
    }
}
