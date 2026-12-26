// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

// HF stores [output,input]. Group along the 16 output columns that form a
// face row of the transposed, TT-ready [input,output] matrix. Adjacent
// input rows in that matrix are independent, so SIMD operates across them.
extern "C" void bfp8(float* dst, const float* src, int rows, int cols, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int base = 0; base < rows; base += 16) {
        for (int lo = 0; lo < cols; lo += 64) {
            const int n = std::min(cols - lo, 64);
            uint32_t shared[64] = {};
            for (int r = 0; r < 16; ++r) {
                const int index = (base + r) * cols + lo;
#pragma omp simd
                for (int j = 0; j < n; ++j) {
                    const uint32_t bits = std::bit_cast<uint32_t>(src[index + j]);
                    shared[j] = std::max(shared[j], (bits >> 23) & 255u);
                }
            }
            float scale[64];
            for (int j = 0; j < n; ++j) {
                scale[j] = shared[j] > 6 ? std::bit_cast<float>((shared[j] - 6) << 23)
                                         : std::ldexp(1.0f, int(shared[j]) - 133);
            }
            for (int r = 0; r < 16; ++r) {
                const int index = (base + r) * cols + lo;
#pragma omp simd
                for (int j = 0; j < n; ++j) {
                    const uint32_t bits = std::bit_cast<uint32_t>(src[index + j]);
                    const uint32_t exp = (bits >> 23) & 255u;
                    const uint32_t mant = exp == 0 ? 0 : ((bits & 0x7fffffu) | 0x800000u);
                    const uint32_t aligned = mant >> std::min(31u, shared[j] - exp);
                    const uint32_t rounded = (aligned + 0xffffu + ((aligned >> 17) & 1u)) >> 17;
                    const int q = int(std::min(127u, rounded));
                    dst[index + j] = ((bits >> 31) ? -q : q) * scale[j];
                }
            }
        }
    }
}
