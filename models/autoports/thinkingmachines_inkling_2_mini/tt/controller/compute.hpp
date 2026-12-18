// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/residual.hpp"
#include "../kernels/gemm.hpp"

namespace ink::control {
#if defined(TRISC_PACK) && defined(__riscv_vector)
using namespace ink::rv;
// Keep vector locals out of the RISC stack. Each invocation owns one position.
static __attribute__((noinline)) void normalize_pair(uint32_t addr, uint32_t result, uint32_t blocks) {
    auto src = reinterpret_cast<float*>(addr);
    auto out = reinterpret_cast<uint16_t*>(result);
    // Input slots 0:5 block states, 5:7 previous loop states, 7:10 parameters.
    // Keep the two mixes at slots 7 and 8. The queries expire after the dot products.
    for (unsigned z = 0; z < 2; ++z) {
        auto scratch = src + (7 + z) * hidden;
        mix(src + (z ? 5 * hidden : 0), scratch, nullptr, scratch, z ? 2 : blocks, false);
        auto ss = splat(0.f);
        for (unsigned j = 0; j < hidden; j += lanes) {
            auto v = read(scratch + j);
            ss = madd(v, v, ss);
        }
        auto inv = rms_inv(sum(ss));
        for (unsigned j = 0; j < hidden; j += lanes) {
            bf16_store(out + z * hidden + j, mul(read(scratch + j), inv));
        }
    }
}
static __attribute__((noinline)) void stripe(uint32_t addr, uint32_t target, uint32_t rows) {
    auto dst = reinterpret_cast<uint16_t*>(target);
    auto src = reinterpret_cast<const uint16_t*>(addr);
    for (unsigned t = 0; t < 36; ++t) {
        for (unsigned row = 0; row < rows; ++row) {
            auto a = src + row * 1152 + t * 32;
            auto b = dst + t * 1024 + (row / 16) * 512 + (row % 16) * 16;
            __riscv_vse16_v_u16m2(b, __riscv_vle16_v_u16m2(a, 16), 16);
            __riscv_vse16_v_u16m2(b + 256, __riscv_vle16_v_u16m2(a + 16, 16), 16);
        }
    }
}
static __attribute__((noinline)) void reduce_down(uint32_t addr, uint32_t target) {
    auto src = reinterpret_cast<const float*>(addr);
    auto dst = reinterpret_cast<uint16_t*>(target);
    for (unsigned j = 0; j < 2048; j += lanes) {
        auto x = add(read(src + j), read(src + 2048 + j));
        auto y = add(read(src + 4096 + j), read(src + 6144 + j));
        bf16_store(dst + j, add(x, y));
    }
}
inline Vec soft_sign(Vec v) {
    auto e = exp_negative(mul(splat(-2), __riscv_vfabs_v_f32m4(v, lanes)));
    auto mag = mul(sub(splat(1), e), reciprocal(add(splat(1), e)));
    return __riscv_vfsgnj_vv_f32m4(mag, v, lanes);
}
static __attribute__((noinline)) void merge(uint32_t inputs, uint32_t gates, uint32_t output) {
    auto src = reinterpret_cast<const float*>(inputs) + 7 * hidden;
    auto g = reinterpret_cast<const float*>(gates);
    auto dst = reinterpret_cast<float*>(output);
    for (unsigned j = 0; j < 2 * hidden; j += lanes) {
        auto a = soft_sign(read(g + j));
        if (j < hidden) {
            save(dst + j, mul(sub(splat(1.f), a), read(src + j)));
        } else {
            save(dst + j - hidden, madd(a, read(src + j), read(dst + j - hidden)));
        }
    }
    Vec ss = splat(0);
    for (unsigned j = 0; j < hidden; j += lanes) {
        auto v = read(dst + j);
        ss = madd(v, v, ss);
    }
    auto inv = rms_inv(sum(ss));
    for (unsigned j = 0; j < hidden; j += lanes) {
        save(dst + j, mul(mul(read(dst + j), inv), read(src + 2 * hidden + j)));
    }
}
#endif

template <bool Compact = false>
inline void compute(unsigned local, unsigned rows, unsigned blocks) {
    DataflowBuffer in(6), result(7), pair(8), x(9), partials(10), out(11), gates(12), tiled(13), low(14), weights(15);
    uint32_t input = 0;
    if (local < rows) {
        in.wait_front(11);
        pair.reserve_back(1);
        input = in.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        normalize_pair(input, pair.get_write_ptr() << 4, blocks);
#endif
        pair.push_back(1);
    }
    if (local < 8) {
        x.wait_front(36);
        tiled.reserve_back(36);
        auto addr = x.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        stripe(addr, tiled.get_write_ptr() << 4, rows);
#endif
        tiled.push_back(36);
        x.pop_front(36);
        reconfig_data_format<SrcOrder::Reverse>(13, 15);
        pack_reconfig_data_format(16);
        ink::project<13, 15, 16, 36, 6>();
    }
    partials.wait_front(8);
    low.reserve_back(2);
    auto p = partials.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    reduce_down(p, low.get_write_ptr() << 4);
#endif
    low.push_back(2);
    partials.pop_front(8);
    low.wait_front(2);
    weights.wait_front(12);
    reconfig_data_format<SrcOrder::Reverse>(14, 15);
    pack_reconfig_data_format(11);
    matmul_block_init(14, 15);
    out.reserve_back(6);
    for (unsigned half = 0; half < 2; ++half) {
        tile_regs_acquire();
        for (unsigned t = 0; t < 3; ++t) {
            for (unsigned k = 0; k < 2; ++k) {
                matmul_block(14, 15, k, half * 6 + t * 2 + k, t, 0, 1, 1, 1);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (unsigned t = 0; t < 3; ++t) {
            pack_tile(t, 11);
        }
        tile_regs_release();
        out.push_back(3);
    }
    low.pop_front(2);
    weights.pop_front(12);
    if (local < rows) {
        gates.wait_front(5);
        result.reserve_back(3);
        auto g = gates.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        merge(input, g, result.get_write_ptr() << 4);
        if constexpr (Compact) {
            auto row = reinterpret_cast<float*>(result.get_write_ptr() << 4);
            for (unsigned j = 0; j < hidden; j += lanes) {
                bf16_store(reinterpret_cast<uint16_t*>(row) + j, read(row + j));
            }
        }
#endif
        result.push_back(3);
        gates.pop_front(5);
        in.pop_front(11);
    }
}
}  // namespace ink::control
