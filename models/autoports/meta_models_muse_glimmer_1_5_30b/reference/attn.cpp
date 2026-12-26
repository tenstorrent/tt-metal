// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// fp32 attention for the CPU reference (AVX-512), the same math as model.attention_torch: sum of exp(q.k / sqrt(D))
// without subtracting the maximum (scores are bounded by 43.8). Threads take work from a counter, so a busy core does
// not hold up the others.
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {
constexpr int D = 128, KB = 384, R = 8, POS = 16;

inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), 0);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860682030941723212e-6f), r);
    __m512 p = _mm512_set1_ps(1.0f / 5040);
    for (float c : {1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) {
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    }
    return _mm512_scalef_ps(p, n);
}

float* alloc(size_t n) { return static_cast<float*>(std::aligned_alloc(64, (n * 4 + 63) / 64 * 64)); }
}  // namespace

// q [H, T, D] at positions q0.., k, v [G, N, D] at positions k0.., out [T, H, D]; window 0: full attention
extern "C" void attention(
    const float* q, const float* k, const float* v, float* out, long H, long T, long G, long N, long q0, long k0,
    long window, int threads) {
    const long r = H / G, blocks = (N + KB - 1) / KB, items = (T + POS - 1) / POS;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    // keys packed as [G][block][KB / 48][D][48]
    float* kp = alloc(G * blocks * KB * D);
    std::atomic<long> next{0}, packed{0};
    auto pack = [&]() {
        for (long w; (w = packed++) < G * blocks;) {
            const long g = w / blocks, b = w % blocks;
            for (long j = 0; j < KB; j++) {
                const long n = b * KB + j;
                float* dst = kp + (w * KB + j / 48 * 48) * D + j % 48;
                for (long d = 0; d < D; d++) {
                    dst[d * 48] = n < N ? k[(g * N + n) * D + d] : 0.0f;
                }
            }
        }
    };
    auto work = [&]() {
        const long rows = POS * r;
        float *Q = alloc(rows * D), *O = alloc(rows * D), *S = alloc(R * KB);
        std::vector<double> den(rows);
        for (long w; (w = next++) < items * G;) {
            const long g = w % G, a = w / G * POS, e = std::min(a + POS, T);
            const long n_rows = (e - a) * r, pad = (n_rows + R - 1) / R * R;
            std::fill(Q, Q + rows * D, 0.0f);
            std::fill(O, O + rows * D, 0.0f);
            std::fill(den.begin(), den.end(), 0.0);
            for (long i = 0; i < n_rows; i++) {
                const float* src = q + ((g * r + i % r) * T + a + i / r) * D;
                for (long d = 0; d < D; d++) {
                    Q[i * D + d] = src[d] * scale;
                }
            }
            const long hi = std::min(q0 + e - k0, N);  // keys any row may see: [lo, hi)
            const long lo = window ? std::max(0L, q0 + a - window + 1 - k0) : 0;
            for (long b = lo / KB; b * KB < hi; b++) {
                const long c = b * KB, nk = std::min<long>(KB, N - c);
                const float* K = kp + (g * blocks + b) * KB * D;
                const float* V = v + (g * N + c) * D;
                for (long i = 0; i < pad; i += R) {
                    for (long t = 0; t < KB; t += 48) {
                        __m512 s[R][3];
                        for (auto& x : s) {
                            x[0] = x[1] = x[2] = _mm512_setzero_ps();
                        }
                        const float* kt = K + t * D;
                        for (long d = 0; d < D; d++) {
                            const __m512 k0v = _mm512_load_ps(kt + d * 48), k1 = _mm512_load_ps(kt + d * 48 + 16),
                                         k2 = _mm512_load_ps(kt + d * 48 + 32);
#pragma GCC unroll 8
                            for (int j = 0; j < R; j++) {
                                const __m512 x = _mm512_set1_ps(Q[(i + j) * D + d]);
                                s[j][0] = _mm512_fmadd_ps(x, k0v, s[j][0]);
                                s[j][1] = _mm512_fmadd_ps(x, k1, s[j][1]);
                                s[j][2] = _mm512_fmadd_ps(x, k2, s[j][2]);
                            }
                        }
                        for (int j = 0; j < R; j++) {
                            for (int z = 0; z < 3; z++) {
                                _mm512_store_ps(S + j * KB + t + z * 16, exp512(s[j][z]));
                            }
                        }
                    }
                    for (int j = 0; j < R; j++) {
                        const long p = q0 + a + std::min(i + j, n_rows - 1) / r - k0;  // the row's own key index
                        const long first = window ? std::max(0L, p - window + 1 - c) : 0;
                        const long last = std::min<long>(nk, p + 1 - c);
                        float* sj = S + j * KB;
                        std::fill(sj, sj + std::min<long>(first, KB), 0.0f);
                        std::fill(sj + std::max(0L, last), sj + KB, 0.0f);
                        den[i + j] += _mm512_reduce_add_ps([&] {
                            __m512 t = _mm512_setzero_ps();
                            for (long x = 0; x < KB; x += 16) {
                                t = _mm512_add_ps(t, _mm512_load_ps(sj + x));
                            }
                            return t;
                        }());
                    }
                    for (long d = 0; d < D; d += 32) {
                        __m512 o[R][2];
                        for (int j = 0; j < R; j++) {
                            o[j][0] = o[j][1] = _mm512_setzero_ps();
                        }
                        for (long x = 0; x < nk; x++) {
                            const __m512 v0 = _mm512_loadu_ps(V + x * D + d), v1 = _mm512_loadu_ps(V + x * D + d + 16);
#pragma GCC unroll 8
                            for (int j = 0; j < R; j++) {
                                const __m512 y = _mm512_set1_ps(S[j * KB + x]);
                                o[j][0] = _mm512_fmadd_ps(y, v0, o[j][0]);
                                o[j][1] = _mm512_fmadd_ps(y, v1, o[j][1]);
                            }
                        }
                        for (int j = 0; j < R; j++) {
                            float* dst = O + (i + j) * D + d;
                            _mm512_store_ps(dst, _mm512_add_ps(_mm512_load_ps(dst), o[j][0]));
                            _mm512_store_ps(dst + 16, _mm512_add_ps(_mm512_load_ps(dst + 16), o[j][1]));
                        }
                    }
                }
            }
            for (long i = 0; i < n_rows; i++) {
                float* dst = out + ((a + i / r) * H + g * r + i % r) * D;
                const float inv = static_cast<float>(1.0 / den[i]);
                for (long d = 0; d < D; d++) {
                    dst[d] = O[i * D + d] * inv;
                }
            }
        }
        std::free(Q), std::free(O), std::free(S);
    };
    auto run = [&](auto f) {
        std::vector<std::thread> t;
        for (int i = 0; i < threads; i++) {
            t.emplace_back(f);
        }
        for (auto& x : t) {
            x.join();
        }
    };
    run(pack);
    run(work);
    std::free(kp);
}
