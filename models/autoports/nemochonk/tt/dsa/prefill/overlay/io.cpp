// SPDX-License-Identifier: Apache-2.0
#include "activation.hpp"
#ifdef DSA_SPARE_ENTRY
#include "prepare.hpp"
#endif

void kernel_main() {
#ifdef DSA_SPARE_ENTRY
    side::prepare(TensorAccessorArgs<0>());
#endif
#ifdef DSA_GATE_SIX
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(DSA_GATE_SIX)), 1);
#endif
    constexpr auto wide = TensorAccessorArgs<0>();
    constexpr auto projected = TensorAccessorArgs<wide.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto mixed = TensorAccessorArgs<projected.next_compile_time_args_offset()>();
    side::transfer<96, 3, 4608>(wide, projected);
#ifndef DSA_LOADER_DOWN
    side::transfer<32, 4, 6144>(mixed, wide);
#endif
}
