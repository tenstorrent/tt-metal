// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "race.hpp"
#if defined(TRISC_PACK) && defined(__riscv_vector)
namespace ink::sample {
// 44 fractional bits keep the sum over vocab within a uint64_t. The discarded
// mass is below 200058 * 2^-44, relative to the largest retained token.
inline uint64_t mass(uint32_t x) {
    uint32_t e = x >> 23;
    if (e < 83) {
        return 0;
    }
    return (static_cast<uint64_t>((x & 0x7fffffu) | 0x800000u) << 21) >> (127 - e);
}
// ceil(total * p), using the FP32 mantissa and an 88-bit product.
inline uint64_t cumulative(uint64_t total, uint32_t p) {
    if (p < 0x36800000u) {
        return 1;
    }
    uint32_t shift = 150 - (p >> 23);
    uint32_t m = 0x800000u | (p & 0x7fffffu);
    uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(total)) * m;
    uint64_t hi = (total >> 32) * m + (lo >> 32);
    uint32_t low = static_cast<uint32_t>(lo);
    if (shift >= 32) {
        uint32_t s = shift - 32;
        return (hi >> s) + (low != 0 || (hi & ((1ULL << s) - 1)) != 0);
    }
    return (hi << (32 - shift)) + (low >> shift) + ((low & ((1u << shift) - 1)) != 0);
}

inline void probabilities(uint32_t* scratch, const uint32_t* data, Vec maximum, Vec inv) {
    auto x = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vle32_v_u32m4(data, lanes));
    auto value = exp_negative(mul(sub(x, maximum), inv));
    __riscv_vse32_v_u32m4(scratch, __riscv_vreinterpret_v_f32m4_u32m4(value), lanes);
}

template <bool weighted>
inline void filter(uint32_t* data, const Params& p, uint64_t* hist) {
    uint32_t prefix = 0, mask = 0;
    uint64_t remaining = p.k, at_threshold = 1;
    uint32_t scratch[lanes];
    Vec maximum = param(0xff800000u);
    if constexpr (weighted) {
        for (unsigned j = 0; j < vocab; j += lanes) {
            auto v = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vle32_v_u32m4(data + j, lanes));
            maximum = __riscv_vfmax_vv_f32m4(maximum, v, lanes);
        }
        maximum =
            broadcast(__riscv_vfredmax_vs_f32m4_f32m1(maximum, __riscv_vlmul_trunc_v_f32m4_f32m1(maximum), lanes));
    }
    auto inv = param(p.reciprocal_temperature);
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned b = 0; b < 256; ++b) {
            hist[b] = 0;
        }
        for (unsigned j = 0; j < vocab; j += lanes) {
            if constexpr (weighted) {
                probabilities(scratch, data + j, maximum, inv);
            }
            for (unsigned l = 0; l < lanes && j + l < vocab; ++l) {
                uint32_t value = key(data[j + l]);
                if ((value & mask) == prefix) {
                    uint64_t weight = weighted ? mass(scratch[l]) : 1;
                    hist[(value >> shift) & 255] += weight;
                }
            }
        }
        if constexpr (weighted) {
            if (shift == 24) {
                uint64_t total = 0;
                for (unsigned b = 0; b < 256; ++b) {
                    total += hist[b];
                }
                remaining = cumulative(total, p.p);
            }
        }
        for (int b = 255; b >= 0; --b) {
            if (remaining <= hist[b]) {
                prefix |= static_cast<uint32_t>(b) << shift;
                break;
            }
            remaining -= hist[b];
        }
        mask |= 255u << shift;
    }
    if constexpr (weighted) {
        const auto bits = (prefix >> 31) ? prefix ^ 0x80000000u : ~prefix;
        auto value = exp_negative(mul(sub(param(bits), maximum), inv));
        at_threshold = mass(__riscv_vmv_x_s_u32m4_u32(__riscv_vreinterpret_v_f32m4_u32m4(value)));
    }
    // Keep exactly the lowest token IDs needed to break a tie at the cutoff.
    for (uint32_t j = 0; j < vocab; ++j) {
        auto value = key(data[j]);
        if (value < prefix || (value == prefix && !remaining)) {
            data[j] = 0xff800000u;
        } else if (value == prefix) {
            remaining = remaining > at_threshold ? remaining - at_threshold : 0;
        }
    }
}

inline Winner filtered(uint32_t* data, const Params& p, int32_t pos, uint64_t* hist) {
    if (pos < 0) {
        return {0, inactive};
    }
    for (unsigned j = vocab; j < 4 * local; ++j) {
        data[j] = 0xff800000u;
    }
    if (p.temperature && p.k != 1) {
        if (p.k < vocab) {
            filter<false>(data, p, hist);
        }
        if (p.p < 0x3f800000u) {
            filter<true>(data, p, hist);
        }
    }
    return race(reinterpret_cast<const float*>(data), 0, vocab, p, pos);
}
}  // namespace ink::sample
#endif
