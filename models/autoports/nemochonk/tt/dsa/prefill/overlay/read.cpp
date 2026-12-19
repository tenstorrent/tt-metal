// SPDX-License-Identifier: Apache-2.0
#include "weight.hpp"

void kernel_main() {
#ifdef DSA_SPARE_ENTRY
    // CB32 shares this weight ring. Both DMs must see the last
    // normalized output DMA retire on every spare before W1 begins.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(11)), 6);
#endif
#ifdef DSA_GATE_SIX
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(DSA_GATE_SIX)), 1);
#endif
#ifndef DSA_GATE_ONLY
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    const uint32_t begin = get_write_ptr(1);
    side::read_pass<0, 288, 12>(begin);
#ifndef DSA_LOADER_DOWN
    side::read_pass<288, 128, 8>(begin);
#endif
#endif
}
