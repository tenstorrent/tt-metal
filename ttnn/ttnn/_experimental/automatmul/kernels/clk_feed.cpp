// SPDX-License-Identifier: Apache-2.0
// automatmul clock calibration (_clockcal.py; copy of stream/probes/fp/cp_feed.cpp): operand feeder for a resident-operand compute probe. Fills the first nslot blocks of the in0 / in1 CBs
// once from DRAM (interleaved tiles), then only reserves / pushes (the data stays in place), npass x nb blocks.
// rt: 0 active 1 npass 2 nb 3 ablk 4 wblk 5 nslot0 6 nslot1 7 a_addr 8 w_addr 9 a_ps 10 w_ps 11 a_ntiles 12 w_ntiles
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

inline void fill(uint32_t cb, uint32_t n, uint32_t base, uint32_t ps, uint32_t first, uint32_t ntiles) {
    uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t t = (first + i) % ntiles;
        noc_async_read(get_noc_addr_from_bank_id<true>(t % 8, base + (t / 8) * ps), l1 + i * ps, ps);
    }
    noc_async_read_barrier();
}

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
    const uint32_t npass = get_arg_val<uint32_t>(1), nb = get_arg_val<uint32_t>(2);
    const uint32_t ablk = get_arg_val<uint32_t>(3), wblk = get_arg_val<uint32_t>(4);
    const uint32_t nslot0 = get_arg_val<uint32_t>(5), nslot1 = get_arg_val<uint32_t>(6);
    const uint32_t a_addr = get_arg_val<uint32_t>(7), w_addr = get_arg_val<uint32_t>(8);
    const uint32_t a_ps = get_arg_val<uint32_t>(9), w_ps = get_arg_val<uint32_t>(10);
    const uint32_t a_nt = get_arg_val<uint32_t>(11), w_nt = get_arg_val<uint32_t>(12);
    uint32_t f0 = 0, f1 = 0;
    for (uint32_t p = 0; p < npass; ++p) {
        for (uint32_t b = 0; b < nb; ++b) {
            cb_reserve_back(cb_in1, wblk);
            if (f1 < nslot1) {
                fill(cb_in1, wblk, w_addr, w_ps, f1 * wblk, w_nt);
                ++f1;
            }
            cb_push_back(cb_in1, wblk);
            cb_reserve_back(cb_in0, ablk);
            if (f0 < nslot0) {
                fill(cb_in0, ablk, a_addr, a_ps, f0 * ablk, a_nt);
                ++f0;
            }
            cb_push_back(cb_in0, ablk);
        }
    }
}
