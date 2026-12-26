// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// CPU-only encoder parity check. No Metal runtime or devices are used.
#include "tt_metal/impl/data_format/bfp_simd.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

extern "C" void bfp8(float* dst, const float* src, int rows, int cols, int threads);

int main() {
    const auto encode = tt::tt_metal::bfp_simd::select_row_packer<7, float>();
    std::mt19937 gen(17083);
    // Include a partial SIMD tail in the input dimension.
    constexpr int rows = 2048, cols = 2079;
    std::vector<float> src(rows * cols), got(rows * cols);
    for (int j = 0; j < rows * cols; ++j) {
        const uint32_t value = gen() & 0x807fffffu;
        uint32_t bits = value | ((gen() % 254) << 23);
        if (j % 3 == 0) {
            bits &= 0xffff0000;
        }
        src[j] = std::bit_cast<float>(bits);
    }
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < 16; i++) {
            src[cols * i + j] = j % 2 == 0 ? (float(gen() % 256) - 128.0f) / 64.0f : 0.0f;
        }
    }
    bfp8(got.data(), src.data(), rows, cols, 2);
    for (int r = 0; r < rows; r += 16) {
        for (int c = 0; c < cols; ++c) {
            float x[16];
            uint8_t exponent;
            uint8_t packed[16];
            for (int i = 0; i < 16; ++i) {
                x[i] = src[(r + i) * cols + c];
            }
            encode(x, &exponent, packed);
            for (int i = 0; i < 16; ++i) {
                const float want =
                    std::ldexp(float(packed[i] & 127), int(exponent) - 133) * (packed[i] >> 7 ? -1.f : 1.f);
                if (std::bit_cast<uint32_t>(want) != std::bit_cast<uint32_t>(got[(r + i) * cols + c])) {
                    std::printf("Mismatch %d %d %d %g %g\n", r, c, i, want, got[(r + i) * cols + c]);
                    return 1;
                }
            }
        }
    }
    std::printf("Bit exact %d inputs %d groups\n", rows * cols, rows * cols / 16);
}
