// Chunked GDP prefill, phase 1 writer: W, U0, A, B of each item to the wy tensor. Args: wy address, first, items.
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> wy{get_arg_val<uint32_t>(0), FP};
    const uint32_t first = get_arg_val<uint32_t>(1), items = get_arg_val<uint32_t>(2);
    for (uint32_t it = first; it < first + items; ++it) {
        const uint32_t base = it * WY_TILES;
        write_tiles(wy, cb_wo, base + WY_W, 12, FP);
        write_tiles(wy, cb_uo, base + WY_U, 6, FP);
        write_tiles(wy, cb_a, base + WY_A, 16, FP);
        write_tiles(wy, cb_bo, base + WY_B, 8, FP);
    }
}
