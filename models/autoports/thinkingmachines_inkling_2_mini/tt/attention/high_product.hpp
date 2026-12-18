// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
// Keep one nonzero in each aligned group of eight K channels. A plane
// contains the selected column and its copy eight columns later in
// every 16-channel face row. The high word encoding stays opaque here.
__attribute__((noinline)) inline void split_high(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    constexpr unsigned vl = 8;
    const auto columns = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(vl), 3, vl);
    auto mask = [&](unsigned p) {
        auto use = __riscv_vmseq_vx_u32m2_b16(columns, p / 2, vl);
        return __riscv_vmerge_vxm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), p % 2 ? 0xffff0000u : 65535u, use, vl);
    };
    const auto a = mask(0), b = mask(1), c = mask(2), d = mask(3);
    const auto e = mask(4), f = mask(5), g = mask(6), h = mask(7);
    for (unsigned i = 0; i < 512; i += vl) {
        auto x = __riscv_vle32_v_u32m2(src + i, vl);
        auto put = [&](unsigned p, vuint32m2_t m) {
            __riscv_vse32_v_u32m2(dst + i + p * 512, __riscv_vand_vv_u32m2(x, m, vl), vl);
        };
        put(0, a);
        put(1, b);
        put(2, c);
        put(3, d);
        put(4, e);
        put(5, f);
        put(6, g);
        put(7, h);
    }
}
#endif

template <unsigned A, unsigned B, bool Transpose, unsigned Columns = 4>
inline void high_product(unsigned activation, unsigned weights) {
    DataflowBuffer planes(59);
    [[maybe_unused]] auto source = DataflowBuffer(A).get_tile_address(activation);
    planes.reserve_back(8);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    split_high(reinterpret_cast<const uint32_t*>(source), reinterpret_cast<uint32_t*>(planes.get_write_ptr() << 4));
#endif
    planes.push_back(8);
    planes.wait_front(8);
    matmul_block_k(59, B, 0, weights, 0, Transpose, Columns, 1, 8, 8, 0);
    planes.pop_front(8);
}
}  // namespace ink::attn
