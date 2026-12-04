// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk test stage (tests/time_mk_boundary.py): does nothing but carry PAD nops of kernel text and NRT runtime args
// (summed so they are not dead), to time the per-program launch cost against text size / args / CBs.
#pragma once

#include <cstdint>

template <class C>
FORCE_INLINE void noop() {
    if constexpr (C::SPIN > 0) {  // busy for SPIN wall-clock cycles (a program with a duration)
        const uint64_t t0 = get_timestamp();
        while (get_timestamp() - t0 < C::SPIN) {
        }
    }
#pragma GCC unroll 65534
    for (uint32_t i = 0; i < C::PAD; ++i) {
        asm volatile("nop");
    }
#if !defined(COMPILE_FOR_TRISC)
    uint32_t s = 0;
    for (uint32_t i = 0; i < C::NRT; ++i) {
        s += get_arg_val<uint32_t>(C::RT + i);
    }
    asm volatile("" ::"r"(s));
#endif
}
