// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../index_cache.hpp"
#include "io.hpp"

namespace pf::refine {
// Convert an integer with 26 fractional bits to an ordered IEEE FP32
// key. Keep the lower bits until rounding, including the tie-to-even bit.
inline uint32_t ordered_key(int64_t value) {
    if (!value) {
        return 0x80000000u;
    }
    const uint64_t mag = value < 0 ? -value : value;
    uint64_t sig = mag;
    uint32_t exp = 127 + 23 - 26;
    while (sig < (1u << 23)) {
        sig <<= 1;
        --exp;
    }
    uint32_t shift = 0;
    while (sig >= (1u << 24)) {
        sig >>= 1;
        ++exp;
        ++shift;
    }
    if (shift) {
        const auto rest = mag - (sig << shift);
        const auto half = uint64_t(1) << (shift - 1);
        sig += rest > half || (rest == half && (sig & 1));
    }
    const auto bits = ((exp - 1) << 23) + uint32_t(sig);
    return value < 0 ? 0x7fffffffu - bits : 0x80000000u + bits;
}

template <uint32_t Elements>
inline uint32_t channel(uint32_t j) {
#ifdef TILED_INDEX_CACHE
    return j + (j / Elements) * Elements;
#else
    return j;
#endif
}

inline uint32_t score(uint32_t q, uint32_t k, uint32_t weights, uint32_t backup) {
    int64_t mixed = 0;
    for (uint32_t h = 0; h < 4; ++h) {
#ifdef FAST_REFINE
        const auto a = words(q + 256 * PITCH * h);
        const auto b = words(k);
        int64_t dot = 0;
        for (uint32_t j = 0; j < 64; ++j) {
            const uint32_t xs = a[j], ys = b[channel<8>(j)];
#pragma GCC unroll 2
            for (uint32_t lane = 0; lane < 2; ++lane) {
                const uint32_t x = xs >> (16 * lane), y = ys >> (16 * lane);
                const int shift = int((x >> 7) & 255) + int((y >> 7) & 255) - 242;
                const uint32_t prod = ((x & 127) | 128) * ((y & 127) | 128);
                const auto sign = ((x ^ y) >> 15) & 1;
                if (uint32_t(shift) <= 15) {
                    // 255^2 << 15 fits a signed word. Use unsigned shifts
                    // for negative products, then widen the signed result.
                    const uint32_t signed_prod = (prod ^ (0u - sign)) + sign;
                    dot += static_cast<int32_t>(signed_prod << shift);
                } else if (shift > 24) {
                    return backup;
                } else if (shift > -16) {
                    const int64_t mag = shift < 0 ? prod >> -shift : int64_t(prod) << shift;
                    dot += sign ? -mag : mag;
                }
            }
        }
#else
        const auto a = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(q + 256 * PITCH * h);
        const auto b = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k);
        int64_t dot = 0;
        for (uint32_t j = 0; j < 128; ++j) {
            const uint32_t x = a[j], y = b[channel<16>(j)];
            // BF16 = mantissa * 2^(biased_exponent - 127 - 7).
            // Accumulate exact mantissa products before discarding bits
            // below 2^-26. The bounds prevent signed overflow at every step.
            const int shift = int((x >> 7) & 255) + int((y >> 7) & 255) - 242;
            if (shift > 24) {
                return backup;
            }
            if (shift <= -16) {
                continue;
            }
            const uint32_t prod = ((x & 127) | 128) * ((y & 127) | 128);
            const int64_t mag = shift < 0 ? prod >> -shift : int64_t(prod) << shift;
            dot += (x ^ y) & 0x8000 ? -mag : mag;
        }
#endif
        if (dot > 0) {
            const uint32_t w = words(weights + 4 * mix_offset(PITCH * h))[0] & 65535;
            const int shift = int((w >> 7) & 255) - 134;
            if (shift > 1) {
                return backup;
            }
            if (shift <= -55) {
                continue;
            }
            const int64_t raw = dot * ((w & 127) | 128);
            const int64_t mag = shift < 0 ? raw >> -shift : raw << shift;
            mixed += w & 0x8000 ? -mag : mag;
        }
    }
    return ordered_key(mixed);
}

// Sparse decode consumes all selected IDs. Here a prefill worker sees
// several shard lists. Revisit close competitors before publishing the
// final IDs. Stop shrinking an overfull window on an exact tie.
inline void cutoff(uint32_t row, uint32_t scores, uint32_t ids, uint32_t n, uint32_t picked) {
    constexpr uint32_t block = get_compile_time_arg_val(5);
    const auto keys = words(scores);
    auto threshold = 0xffffffffu;
    for (uint32_t i = 0; i < TOP; ++i) {
        const auto v = keys[words(picked)[i]];
        threshold = threshold < v ? threshold : v;
    }
    auto close = [&](uint32_t i, uint32_t gap) {
        const auto x = keys[i];
        return (x < threshold ? threshold - x : x - threshold) <= gap;
    };
    uint32_t gap = 8192;
    for (;;) {
        uint32_t seen = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (close(i, gap) && ++seen > 96) {
                break;
            }
        }
        if (seen <= 96) {
            break;
        }
        gap >>= 1;
        if (!gap) {
            return;
        }
    }
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(5), 256);
    const auto pt = words(get_read_ptr(TEMP) + 8192);
    const auto q = get_read_ptr(IQ_RM) + 256 * row;
    const auto w = get_read_ptr(WEIGHTS) + 32 * row;
    // The reader cannot start assembling Q until IDS is published.
    const auto scratch = get_read_ptr(Q_RM) + (row % 2) * 512;
    for (uint32_t i = 0; i < n; ++i) {
        if (close(i, gap)) {
            const auto token = words(ids)[i];
            const auto slot = pt[token / block] * block + token % block;
#ifdef TILED_INDEX_CACHE
            const auto key = index_cache::read_key(ik, slot, scratch);
#else
            const auto key = scratch;
            noc_async_read(ik.get_noc_addr(slot), key, 256);
#endif
            noc_async_read_barrier();
            invalidate_l1_cache();
            keys[i] = score(q, key, w, keys[i]);
        }
    }
}
}  // namespace pf::refine
