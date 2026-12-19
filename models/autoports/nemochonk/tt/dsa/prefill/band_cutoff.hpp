// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included inside namespace pf. The four 8 KiB rows have been cleared.
// Use four independent banks while all scores fit four groups of
// positive keys. A miss, including either zero sign, rebuilds the
// complete row using the saturating signed histogram.
inline void band_histogram(uint32_t row, uint32_t input, uint32_t n) {
    if (!n) {
        return;
    }
    constexpr uint32_t first = 12256, group = 22, width = 256;
    static_assert(first - 11872 + 1024 == group * 64);
    static_assert(4 * width * 4 == FINE_BYTES);
    auto keys = words(input);
    auto bank = words(row + FINE_BYTES);
    auto code = [](uint32_t key) { return (key >> 18) - first; };
    if ((code(keys[0]) | code(keys[n / 2]) | code(keys[n - 1])) >= width) {
        packed_histogram(row, input, n);
        return;
    }
    uint32_t outside = 0;
    uint32_t j = 0;
#pragma GCC unroll 1
    for (; j + 3 < n; j += 4) {
        const auto a = keys[j], b = keys[j + 1], c = keys[j + 2], d = keys[j + 3];
        auto x = code(a), y = code(b), z = code(c), t = code(d);
        outside |= (x | y) | (z | t);
        auto p = bank + (x & 255), q = bank + 256 + (y & 255);
        auto r = bank + 512 + (z & 255), s = bank + 768 + (t & 255);
        const auto u = *p, v = *q, w = *r, h = *s;
        *p = u + 1;
        *q = v + 1;
        *r = w + 1;
        *s = h + 1;
    }
    for (; j < n; ++j) {
        const auto x = code(keys[j]);
        outside |= x;
        bank[x & 255] = bank[x & 255] + 1;
    }
    if (outside >= width) {
        packed_histogram(row, input, n);
        return;
    }
    // Collapse only the four active groups. A row has at most
    // 4096 entries. Even packed additions cannot carry.
    auto counts = words(row) + group * 32;
    for (uint32_t g = 0; g < 4; ++g) {
        uint32_t sum = 0;
#pragma GCC unroll 4
        for (uint32_t i = g * 64; i < (g + 1) * 64; i += 2) {
            const auto x = bank[i], y = bank[i + 256], z = bank[i + 512], t = bank[i + 768];
            const auto a = bank[i + 1], b = bank[i + 257], c = bank[i + 513], d = bank[i + 769];
            const auto pair = (x + y + z + t) | ((a + b + c + d) << 16);
            counts[i / 2] = pair;
            sum += pair;
        }
        // The first group has consumed the initial 64 words by now.
        if (!g) {
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 32; ++i) {
                bank[i] = 0;
            }
        }
        bank[group + g] = (sum & 65535) + (sum >> 16);
    }
}
