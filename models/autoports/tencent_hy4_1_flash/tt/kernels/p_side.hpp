// Prefill: DRAM work for a data movement core that has nothing to do during a shuffle or a glue program (a lane core: once it has sent everything).
//   SIDE_PARK 1: this core's residual and post weights to DRAM, 2: back (chunks whose MLP needs their place); pages PK_FROM .. PK_TO - 1 of them
//   SIDE_CONSTS: norms and F of this core's hidden tiles, the root's constants, for the boundary that follows (tt/prefill/constants.py)
// Common arguments from SIDE_ARGS on: DRAM address of the parked residual, of the constants, which boundary.
// w: the core's place among those that have a residual (0xff: none) | its first hidden tile << 8 | root << 16
#pragma once
#include "api/dataflow/dataflow_api.h"
inline uint64_t side_page(uint32_t base, uint32_t p, uint32_t o = 0) { return get_noc_addr_from_bank_id<true>(p & 7, base + (p >> 3) * 16384 + o); }
inline void side_consts([[maybe_unused]] uint32_t B, [[maybe_unused]] uint32_t w) {
#ifdef SIDE_CONSTS
    const uint32_t k0 = w >> 8 & 0xff;
    const uint32_t consts = get_common_arg_val<uint32_t>(SIDE_ARGS + 1), first = get_common_arg_val<uint32_t>(SIDE_ARGS + 2) * 32;
    for (uint32_t h = 0; h < BN; ++h) {
        const uint64_t from = side_page(consts, first + (k0 + h) / 3, (k0 + h) % 3 * 5120);
        for (uint32_t f = 0; f < 2; ++f) noc_async_read(from + f * 512, B + B_WN + h * 4096 + f * 1024, 512);
        for (uint32_t i = 0; i < 4; ++i)
            for (uint32_t f = 0; f < 2; ++f) noc_async_read(from + 1024 + (2 * i + f) * 512, B + B_F + (4 * h + i) * 2048 + f * 1024, 512);
    }
    if (w >> 16) noc_async_read(side_page(consts, first, 3 * 5120), B + B_K, 512);
#endif
}
inline void side_park([[maybe_unused]] uint32_t B, [[maybe_unused]] uint32_t w) {
#ifdef SIDE_PARK
    const uint32_t me = w & 0xff;
    const uint32_t park = get_common_arg_val<uint32_t>(SIDE_ARGS);
    for (uint32_t i = PK_FROM; i < PK_TO; ++i) {
        const uint32_t a = B + PK_AT + i * 16384, n = i + 1 < PK_PAGES ? 16384 : PK_BYTES - i * 16384;
        if (SIDE_PARK == 1) noc_async_write(a, side_page(park, me * PK_PAGES + i), n);
        else noc_async_read(side_page(park, me * PK_PAGES + i), a, n);
    }
    if (SIDE_PARK == 1) noc_async_write_barrier();
#endif
}
inline void side_work(uint32_t B, uint32_t w) {
    if ((w & 0xff) == 0xff) return;
    side_consts(B, w);
    side_park(B, w);
    noc_async_read_barrier();
}
