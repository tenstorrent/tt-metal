// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef INK_FLOAT_ATTN
#error "The direct dot-product probe requires paired scaled half words"
#endif

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
inline Vec expand_normal(const uint16_t* x) {
    auto word = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(x, lanes), lanes);
    auto sign = __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(word, 0x8000, lanes), 16, lanes);
    auto mag = __riscv_vand_vx_u32m4(word, 0x7fff, lanes);
    auto value = __riscv_vadd_vx_u32m4(__riscv_vsll_vx_u32m4(mag, 13, lanes), 112u << 23, lanes);
    value = __riscv_vmerge_vxm_u32m4(value, 0, __riscv_vmseq_vx_u32m4_b8(mag, 0, lanes), lanes);
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vor_vv_u32m4(value, sign, lanes));
}
inline Vec direct_pair(const uint16_t* high, const uint16_t* low, unsigned idx) {
    auto hi = expand_normal(high + idx);
    asm volatile("" : "+vr"(hi) : : "memory");
    auto pair = add(hi, expand_normal(low + idx));
    asm volatile("" : "+vr"(pair) : : "memory");
    return pair;
}
template <bool Transpose, unsigned Rows>
__attribute__((noinline)) void direct_mm(const uint16_t* a, const uint16_t* k, const uint16_t* low, float* out) {
    for (unsigned i = 0; i < Rows; ++i) {
        if constexpr (Transpose) {
            for (unsigned j = 0; j < 128; ++j) {
                auto acc = splat(0.f);
#pragma GCC unroll 1
                for (unsigned z = 0; z < 128; z += lanes) {
                    auto q = direct_pair(a, a + 4096, offset(i, z));
                    auto b = direct_pair(k, low, z / 32 * 4096 + j / 32 * 1024 + tile_offset(j, z / 16 % 2));
                    acc = madd(q, b, acc);
                }
                unsigned zero = 0;
                asm volatile("" : "+r"(zero));
                auto initial = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(zero, 1));
                auto total = __riscv_vfredusum_vs_f32m4_f32m1(acc, initial, lanes);
                auto word = __riscv_vmv_x_s_u32m1_u32(__riscv_vreinterpret_v_f32m1_u32m1(total));
                out[offset(i, j) + j % 16] = __builtin_bit_cast(float, word);
            }
        } else {
            for (unsigned j = 0; j < 128; j += lanes) {
                auto acc = splat(0.f);
#pragma GCC unroll 1
                for (unsigned tile = 0; tile < 128; tile += lanes) {
                    auto p = direct_pair(a, a + 4096, offset(i, tile));
#pragma GCC unroll 1
                    for (unsigned idx = 0; idx < lanes; ++idx) {
                        unsigned z = tile + idx;
                        auto v = direct_pair(k, low, z / 32 * 4096 + j / 32 * 1024 + tile_offset(z, j / 16 % 2));
                        acc = madd(lane(p, idx), v, acc);
                    }
                }
                save(out + offset(i, j), acc);
            }
        }
    }
}
#endif

// Both DMA terms must remain live until all direct reads have completed.
// The physical CB21 alias may wrap between terms at a 48-tile boundary.
template <unsigned A, unsigned B, unsigned Out, bool Transpose>
inline void vector_product() {
    DataflowBuffer lhs(A), rhs(B), output(Out), completed(59);
    rhs.wait_front(32);
    output.reserve_back(4);
    [[maybe_unused]] auto a = lhs.get_tile_address(0);
    [[maybe_unused]] auto b = rhs.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    const auto& layout = get_local_cb_interface(B);
    auto low = b + 32768;
    if (low == (layout.fifo_limit << 4)) {
        low -= layout.fifo_size << 4;
    }
    constexpr unsigned rows = (A == 18 || A == 25) ? 3 : 32;
    direct_mm<Transpose, rows>(
        reinterpret_cast<const uint16_t*>(a),
        reinterpret_cast<const uint16_t*>(b),
        reinterpret_cast<const uint16_t*>(low),
        reinterpret_cast<float*>(output.get_write_ptr() << 4));
#endif
    output.push_back(4);
    completed.reserve_back(8);
    completed.push_back(8);
    completed.wait_front(8);
    completed.pop_front(8);
    rhs.pop_front(16);
    rhs.pop_front(16);
}
}  // namespace ink::attn
