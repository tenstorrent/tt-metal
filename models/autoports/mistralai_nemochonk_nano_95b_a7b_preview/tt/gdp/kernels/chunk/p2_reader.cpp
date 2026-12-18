// Chunked GDP prefill, phase 2 reader. Common args: wy, rec addresses, the slot's tile base in rec (0xFFFFFFFF =
// zero initial state); per core: h, vt, nch. Per chunk: A (16 tiles), B column vt (4 tiles).
#include "chunk_dm.h"
using namespace gcd;
using namespace gcb;
void kernel_main() {
    const InterleavedAddrGen<true> wy{get_common_arg_val<uint32_t>(0), FP};
    const InterleavedAddrGen<true> rec{get_common_arg_val<uint32_t>(1), FP};
    const uint32_t slot0 = get_common_arg_val<uint32_t>(2);
    const uint32_t h = get_arg_val<uint32_t>(0), vt = get_arg_val<uint32_t>(1), nch = get_arg_val<uint32_t>(2);
    const uint32_t s0 = slot0 == 0xFFFFFFFF ? slot0 : slot0 + h * 8;
    cb_reserve_back(cb_s0, 4);
    const uint32_t l1 = get_write_ptr(cb_s0);
    if (s0 == 0xFFFFFFFF) {
        const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t off = 0; off < 4 * FP; off += MEM_ZEROS_SIZE) {
            noc_async_read(z, l1 + off, MEM_ZEROS_SIZE);
        }
    } else {
        for (uint32_t kt = 0; kt < 4; ++kt) {
            noc_async_read_page(s0 + kt * 2 + vt, rec, l1 + kt * FP);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_s0, 4);
    for (uint32_t c = 0; c < nch; ++c) {
        GC_ZONE("c2-rd");
        const uint32_t base = (h * nch + c) * WY_TILES;
        {
            GC_ZONE("c2-rspace");
            cb_reserve_back(cb_ain, 16);
        }
        read_tiles(wy, cb_ain, base + WY_A, 16, FP);
        cb_reserve_back(cb_bin, 4);
        const uint32_t b = get_write_ptr(cb_bin);
        for (uint32_t m = 0; m < 4; ++m) {
            noc_async_read_page(base + WY_B + m * 2 + vt, wy, b + m * FP);
        }
        noc_async_read_barrier();
        cb_push_back(cb_bin, 4);
    }
}
