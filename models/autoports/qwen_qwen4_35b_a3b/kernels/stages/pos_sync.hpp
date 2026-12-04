// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// pos_sync (tt/mk/layer.py PosSync, the step's first program): every slot's position from the head's decode state rows
// (head_stage.DecodeState, DRAM [32, 16] u32: word S_POS = 1, advanced by the head's sampler) -> the QSA position
// tensor (DRAM [1, 32] int32, QsaStage "pos", -1 = inactive) on this chip. Slots >= B: -1. One BRISC, ~2 KB read.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC)
template <class C>
FORCE_INLINE void pos_sync() {
    constexpr auto dargs = TensorAccessorArgs<C::CT>();
    constexpr auto pargs = TensorAccessorArgs<dargs.next_compile_time_args_offset()>();
    const auto dec = TensorAccessor(dargs, get_arg_val<uint32_t>(C::RT + 0), C::ROW_B);
    const auto pos = TensorAccessor(pargs, get_arg_val<uint32_t>(C::RT + 1), 128);
    const uint32_t buf = (get_write_ptr(C::SCR) + 63) & ~63u;  // 32 rows x ROW_B, then the 128-B position row
    for (uint32_t u = 0; u < C::B; ++u) {
        noc_async_read_page(u, dec, buf + u * C::ROW_B);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 32 * C::ROW_B);
    for (uint32_t u = 0; u < 32; ++u) {
        out[u] = u < C::B ? rows[u * (C::ROW_B / 4) + C::S_POS] : 0xFFFFFFFFu;
    }
    noc_async_write_page(0, pos, buf + 32 * C::ROW_B);
    noc_async_write_barrier();
}
#endif
