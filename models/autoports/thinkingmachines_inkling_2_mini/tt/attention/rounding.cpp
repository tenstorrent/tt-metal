// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "softmax.hpp"
#ifdef INK_CHECK_PROJECTION
#include "../kernels/half_pair.hpp"
#endif

void kernel_main() {
    DataflowBuffer src(0), out(16);
    src.wait_front(1);
    out.reserve_back(1);
    auto addr = src.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    using namespace ink::attn;
    auto input = reinterpret_cast<const float*>(addr);
    auto packed = reinterpret_cast<uint32_t*>(out.get_write_ptr() << 4);
    for (unsigned j = 0; j < 1024; j += lanes) {
        auto x = read(input + j);
        auto dst = reinterpret_cast<uint16_t*>(packed + j);
#ifdef INK_CHECK_PROJECTION
        ink::rv::store_pair<INK_CHECK_HIGH, INK_CHECK_LOW, INK_CHECK_PAD>(dst, x, lanes);
#elif defined(INK_CHECK_HALF)
        half_store<false>(dst, x);
        half_store<true>(dst + lanes, x);
#else
        store_context(dst, x, lanes);
#endif
        // Put a finite high word and its companion in one lane so that a
        // single tile read preserves both raw words in the same row order.
        auto high = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(dst, lanes), lanes);
        auto low = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(dst + lanes, lanes), lanes);
        auto bits = __riscv_vor_vv_u32m4(__riscv_vsll_vx_u32m4(high, 16, lanes), low, lanes);
        __riscv_vse32_v_u32m4(packed + j, bits, lanes);
    }
#endif
    out.push_back(1);
    src.pop_front(1);
}
