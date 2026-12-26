// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gptq.gptq_torch without the Python loop (AVX-512). Left-looking: feature j of every output is
// q[j] = bfp(w[j] - sum_{i<j} R[i][j] * e[i]), e = value before rounding - q. Blocks of 16 outputs are independent.
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr int J = 12, C = 128;

inline void bfp16(const float* x, float* q, float* e, int bits) {
    const __m512 v = _mm512_loadu_ps(x);
    const float top = _mm512_reduce_max_ps(_mm512_abs_ps(v));
    if (top == 0.0f) {
        _mm512_storeu_ps(q, _mm512_setzero_ps());
        _mm512_storeu_ps(e, v);
        return;
    }
    const float step = std::ldexp(1.0f, std::ilogb(top) + 1 - bits), lim = static_cast<float>((1 << bits) - 1);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(1.0f / step)), 0);  // half to even
    n = _mm512_max_ps(_mm512_min_ps(n, _mm512_set1_ps(lim)), _mm512_set1_ps(-lim));
    n = _mm512_mul_ps(n, _mm512_set1_ps(step));
    _mm512_storeu_ps(q, n);
    _mm512_storeu_ps(e, _mm512_sub_ps(v, n));
}
}  // namespace

// w, out [n features][m outputs], rt [n][n]: rt[j][i] = R[i][j], i < j
extern "C" void gptq(const float* w, const float* rt, float* out, long n, long m, int bits, int threads) {
    std::atomic<long> next{0};
    auto work = [&]() {
        float* E = static_cast<float*>(std::aligned_alloc(64, n * C * 4));
        alignas(64) float x[J][C], q[16];
        for (long c0; (c0 = C * next++) < m;) {
            const long c1 = std::min<long>(c0 + C, m);
            std::memset(E, 0, n * C * 4);
            for (long a = 0; a < n; a += J) {
                const long jn = std::min<long>(J, n - a);
                std::memset(x, 0, sizeof(x));
                for (long p = 0; p < C; p += 32) {
                    __m512 s[J][2];
                    for (auto& y : s) {
                        y[0] = y[1] = _mm512_setzero_ps();
                    }
                    const float* r0 = rt + a * n;
                    for (long i = 0; i < a; i++) {
                        const __m512 e0 = _mm512_load_ps(E + i * C + p), e1 = _mm512_load_ps(E + i * C + p + 16);
#pragma GCC unroll 12
                        for (int j = 0; j < J; j++) {
                            const __m512 r = _mm512_set1_ps(j < jn ? r0[j * n + i] : 0.0f);
                            s[j][0] = _mm512_fmadd_ps(r, e0, s[j][0]);
                            s[j][1] = _mm512_fmadd_ps(r, e1, s[j][1]);
                        }
                    }
                    for (int j = 0; j < J; j++) {
                        _mm512_store_ps(x[j] + p, s[j][0]);
                        _mm512_store_ps(x[j] + p + 16, s[j][1]);
                    }
                }
                for (long j = 0; j < jn; j++) {
                    const float* r = rt + (a + j) * n + a;
                    for (long i = 0; i < j; i++) {
                        for (long c = 0; c < C; c++) {
                            x[j][c] += r[i] * E[(a + i) * C + c];
                        }
                    }
                    for (long c = c0; c < c1; c++) {
                        x[j][c - c0] = w[(a + j) * m + c] - x[j][c - c0];
                    }
                    for (long c = c0; c < c1; c += 16) {
                        bfp16(x[j] + c - c0, q, E + (a + j) * C + c - c0, bits);
                        std::memcpy(out + (a + j) * m + c, q, 64);
                    }
                }
            }
        }
        std::free(E);
    };
    std::vector<std::thread> t;
    for (int i = 0; i < threads; i++) {
        t.emplace_back(work);
    }
    for (auto& y : t) {
        y.join();
    }
}
