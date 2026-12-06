// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_OWNER_CMP_EXACT / DSV41_FUSE_KEY_CHAIN_EXACT (tt/fused_norm16.py). The ttsim bench kernel of variant
// ok_x of cases owner_cmp and key_chain, clang-formatted (the case copy is the same text).
//
// Exact rms_norm core of the ok_x variants, writer (RISC-V 0): normalized tile t goes back to source core t, into its
// lat CB (DST_CB spans every core of the program, so its write address there equals this core's get_write_ptr), then
// SEM_LAT += 1 on that core after the write is acknowledged.
// Compile-time args: 0 WT, 1 DST_CB (the source cores' lat CB index).
// Runtime args: 2t, 2t+1 = NoC x, y of source core t.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t N_O = 28;
constexpr uint32_t SEM_LAT = 2;
constexpr uint32_t T2 = 2048;
}  // namespace

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t DST_CB = get_compile_time_arg_val(1);
    const uint32_t dst = get_write_ptr(DST_CB);
    const uint32_t sem = get_semaphore(SEM_LAT);
    for (uint32_t t = 0; t < WT; ++t) {
        const uint32_t x = get_arg_val<uint32_t>(2 * t), y = get_arg_val<uint32_t>(2 * t + 1);
        cb_wait_front(N_O, 1);
        noc_async_write(get_read_ptr(N_O), get_noc_addr(x, y, dst), T2);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
        cb_pop_front(N_O, 1);
    }
    noc_async_atomic_barrier();
}
