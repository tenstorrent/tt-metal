// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "residual.hpp"

namespace ink {
#if defined(TRISC_PACK) && defined(__riscv_vector)
inline void mix_token(uint32_t addr, uint32_t base, uint32_t blocks, uint32_t groups) {
    using namespace ink::rv;
    const auto* states = reinterpret_cast<const float*>(addr);

    for (unsigned g = 0; g < groups; ++g) {
        auto y = reinterpret_cast<float*>(base + g * hidden * 4);
        auto query = states + (5 + g * 2) * hidden;
        auto gamma = query + hidden;
        if (blocks == 1) {
            Vec ss = splat(0);
            for (unsigned j = 0; j < hidden; j += lanes) {
                auto v = read(states + j);
                ss = madd(v, v, ss);
            }
            auto inv = rms_inv(sum(ss));
            for (unsigned j = 0; j < hidden; j += lanes) {
                save(y + j, mul(mul(read(states + j), inv), read(gamma + j)));
            }
        } else {
            mix(states, query, gamma, y, blocks, true);
        }
        for (unsigned j = 0; j < hidden; j += lanes) {
            bf16_store(reinterpret_cast<uint16_t*>(y) + j, read(y + j));
        }
    }
}
#endif

// Producer cores work on a whole token. Consume the FP32 inputs once across all queries.
// Broadcast only BF16 normalized activations into the input of the projection.
inline void channel_input(unsigned worker, unsigned rows, unsigned blocks, unsigned groups, bool split = false) {
    DataflowBuffer in(6), mixed(7), landing(2), x(0);
    if (groups && worker < rows) {
        in.wait_front(11);
        mixed.reserve_back(3);
        const uint32_t addr = in.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        mix_token(addr, mixed.get_write_ptr() << 4, blocks, groups);
#endif
        mixed.push_back(3);
        in.pop_front(11);
    }
    landing.wait_front(72);
    x.reserve_back(72);
    auto data = landing.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto in_row = reinterpret_cast<const uint16_t*>(data);
    auto out_tile = reinterpret_cast<uint16_t*>(x.get_write_ptr() << 4);
#ifdef INK_FAST_RELEASE
    if (rows == 1) {
        for (unsigned z = 0; z < 1u + split; ++z) {
#pragma GCC unroll 4
            for (unsigned col = 0; col < 72; ++col) {
                auto src = in_row + col * 32 + z * 2304;
                auto dst = out_tile + col * 1024 + z * 512;
                __riscv_vse16_v_u16m2(dst, __riscv_vle16_v_u16m2(src, 16), 16);
                __riscv_vse16_v_u16m2(dst + 256, __riscv_vle16_v_u16m2(src + 16, 16), 16);
            }
        }
    } else
#endif
        for (unsigned col = 0; col < 72; ++col) {
            for (unsigned row = 0; row < rows; ++row) {
                auto dst = out_tile + col * 1024 + (row / 16) * 512 + (row % 16) * 16;
                auto src = in_row + row * 2304 + col * 32;
                __riscv_vse16_v_u16m2(dst, __riscv_vle16_v_u16m2(src, 16), 16);
                __riscv_vse16_v_u16m2(dst + 256, __riscv_vle16_v_u16m2(src + 16, 16), 16);
#if defined(INK_MOE_LOW_X) || defined(INK_LOW_QKV)
                if (split) {
                    __riscv_vse16_v_u16m2(dst + 512, __riscv_vle16_v_u16m2(src + 2304, 16), 16);
                    __riscv_vse16_v_u16m2(dst + 768, __riscv_vle16_v_u16m2(src + 2320, 16), 16);
                }
#endif
            }
        }
#endif
    x.push_back(72);
    landing.pop_front(72);
}
}  // namespace ink
