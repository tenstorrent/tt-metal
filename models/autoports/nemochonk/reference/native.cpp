// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// CPU-only helpers for the two most expensive scalar loops in the fp32 reference.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void unpack(const uint8_t* packed, const uint8_t* scales, float* dst, int blocks, int threads) {
    constexpr float code[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.f, -0.5, -1, -1.5, -2, -3, -4, -6};
#pragma omp parallel for num_threads(threads)
    for (int b = 0; b < blocks; ++b) {
        float s = std::ldexp(1.f, int(scales[b]) - 127);
#pragma omp simd
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = packed[16 * b + i];
            dst[32 * b + 2 * i] = s * code[byte & 15];
            dst[32 * b + 2 * i + 1] = s * code[byte >> 4];
        }
    }
}

// Contiguous [time, head, (step), channel]. Internal state [head, key, value].
extern "C" void scan(
    const float* q,
    const float* k,
    const float* v,
    const float* decay,
    const float* beta,
    float* output,
    float* state,
    int tokens,
    int threads) {
    constexpr int H = 24, K = 128, V = 64, R = 3;
#pragma omp parallel for num_threads(threads)
    for (int h = 0; h < H; ++h) {
        auto* s = state + h * K * V;
        for (int t = 0; t < tokens; ++t) {
            int row = t * H + h;
            for (int i = 0; i < K * V; ++i) {
                s[i] *= decay[row];
            }
            for (int u = row * R; u < (row + 1) * R; ++u) {
                float pred[V] = {};
                for (int i = 0; i < K; ++i) {
#pragma omp simd
                    for (int j = 0; j < V; ++j) {
                        pred[j] += k[u * K + i] * s[i * V + j];
                    }
                }
                for (int j = 0; j < V; ++j) {
                    pred[j] = (v[u * V + j] - pred[j]) * beta[u];
                }
                for (int i = 0; i < K; ++i) {
#pragma omp simd
                    for (int j = 0; j < V; ++j) {
                        s[i * V + j] += k[u * K + i] * pred[j];
                    }
                }
            }
            float out[V] = {};
            for (int i = 0; i < K; ++i) {
#pragma omp simd
                for (int j = 0; j < V; ++j) {
                    out[j] += q[row * K + i] * s[i * V + j];
                }
            }
            std::copy_n(out, V, output + row * V);
        }
    }
}
