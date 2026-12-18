// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/residual.hpp"
#include "shape.hpp"

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
using namespace ink::rv;

inline Vec gate(Vec x) {
    auto z = exp_negative(__riscv_vfneg_v_f32m4(__riscv_vfabs_v_f32m4(x, lanes), lanes));
    auto numerator = __riscv_vmerge_vvm_f32m4(splat(1), z, __riscv_vmflt_vv_f32m4_b8(x, splat(0), lanes), lanes);
    return mul(numerator, reciprocal(add(splat(1), z)));
}

inline void transform(Inputs& a, Output& result, unsigned i, unsigned worker, bool full, bool contiguous) {
    const bool relative = worker >= 6 && worker < 12;
    const unsigned width = relative ? 16 : 128;
    const unsigned pos = a.positions[i];
    result.positions[i] = pos;
    result.pages[i] = (worker >= 12 && worker < 16 && pos != UINT32_MAX) ? a.pages[i][(pos / 128) % 16] : 0;
    if (worker >= 16) {
        for (unsigned j = 0; j < width; j += lanes) {
            bf16_store(result.y[i] + j, gate(read(a.x[i] + j)));
        }
        return;
    }
    Vec squares = splat(0);
    for (unsigned j = 0; j < width; j += lanes) {
        Vec x = read(a.x[i] + j);
        if (worker >= 12) {
            bf16_store(result.raw[i] + j, x);
            Vec conv = splat(0);
            // Keep one lag live at a time. Unrolling spills the vector norm accumulator to the pack stack.
#pragma GCC unroll 1
            for (unsigned lag = 0; lag < 4; ++lag) {
                Vec c = bf16_load(a.scale[lag] + j);
                if (full) {
                    c = add(c, lane(read(a.dynamic[i]), (worker % 2) * 4 + lag));
                }
                Vec h = lag == 0
                            ? x
                            : bf16_load(contiguous && lag <= i ? result.raw[i - lag] + j : a.history[i][lag - 1] + j);
                conv = madd(h, c, conv);
            }
            x = mul(conv, full ? splat(1.f / 3) : splat(0.4472135955f));
        } else {
            x = mul(x, bf16_load(a.scale[0] + j));
        }
        squares = madd(x, x, squares);
        save(a.x[i] + j, x);
    }
    auto ss = sum(squares);
    Vec gain;
    if (worker >= 14) {
        gain = rinv(madd(ss, splat(1.f / 128), splat(1.e-6f)));
    } else {
        auto ratio = mul(ss, relative ? splat(1.f / 64) : splat(1.f / 512));
        gain = rinv(__riscv_vfmax_vv_f32m4(ratio, splat(1), lanes));
        if (full && worker < 12) {
            auto tau = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(a.tau[i], lanes));
            gain = mul(gain, tau);
        }
    }
    for (unsigned j = 0; j < width; j += lanes) {
        bf16_store(result.y[i] + j, mul(read(a.x[i] + j), gain));
    }
}
#endif

inline void prologue_compute(unsigned worker, unsigned batch, bool full, bool contiguous = false) {
    if (worker >= 22) {
        return;
    }
    DataflowBuffer src(input_cb), dst(result_cb);
    src.wait_front(6);
    dst.reserve_back(5);
    uint32_t addr = src.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& a = *reinterpret_cast<Inputs*>(addr);
    auto& y = *reinterpret_cast<Output*>(dst.get_write_ptr() << 4);
    for (unsigned u = 0; u < batch; ++u) {
        transform(a, y, u, worker, full, contiguous);
    }
#endif
    dst.push_back(5);
    src.pop_front(6);
}
}  // namespace ink::attn
