// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Offline host check for screen.cpp. Build at -O3 -march=native -ffp-contract=off -std=c++20.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {
float unit(uint32_t w) { return (static_cast<float>(w) + 0.5f) * 0x1p-32f; }

float log_positive(float x) {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const float e = static_cast<float>(bits >> 23) - 127.0f;
    const float m = std::bit_cast<float>((bits & 0x7fffffu) | 0x3f800000u);
    const float v = m + 1.0f;
    float r = std::bit_cast<float>(0x7ef311c3u - std::bit_cast<uint32_t>(v));
    for (int i = 0; i < 3; ++i) {
        r *= 2.0f - r * v;
    }
    const float t = (m - 1.0f) * r;
    const float z = t * t;
    float a = 1.0f / 15;
    a = std::fma(a, z, 1.0f / 13);
    a = std::fma(a, z, 1.0f / 11);
    a = std::fma(a, z, 1.0f / 9);
    a = std::fma(a, z, 1.0f / 7);
    a = std::fma(a, z, 1.0f / 5);
    a = std::fma(a, z, 1.0f / 3);
    return std::fma(e, 0.69314718056f, (t + t) * std::fma(a, z, 1.0f));
}

float noise(uint32_t w) {
    const float u = unit(w);
    float a = 1.0f / 6;
    a = std::fma(a, u, 1.0f / 5);
    a = std::fma(a, u, 1.0f / 4);
    a = std::fma(a, u, 1.0f / 3);
    a = std::fma(a, u, 1.0f / 2);
    const float small = u * std::fma(a, u, 1.0f);
    return -log_positive(w < 0x08000000u ? small : -log_positive(unit(~w)));
}
}  // namespace

int main() {
    uint64_t failures = 0;
    for (uint32_t group = 0; group < 4096; ++group) {
        uint32_t count = 0;
#pragma omp simd reduction(+ : count)
        for (uint32_t lane = 0; lane < (1u << 20); ++lane) {
            const uint32_t w = (group << 20) + lane;
            const float q = static_cast<float>(0x3f800000u - std::bit_cast<uint32_t>(unit(w))) * 0x1.62e43p-24f;
            const float g = noise(w);
            count += !(g >= q - (w >= 0x80000000u ? 4.1f : 0.6f) && g <= q + 0.05f);
        }
        failures += count;
    }
    std::printf("Screening bound violations over 2^32 words: %llu\n", static_cast<unsigned long long>(failures));
    return failures != 0;
}
