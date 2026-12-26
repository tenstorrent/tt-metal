// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// The device sampler's arithmetic on the host (kernels/bnd.hpp sample_best, u_math.hpp u_best): same operations, same order, fp32.
// g++ -std=c++20 -O3 -march=native -fopenmp -ffp-contract=off|fast: a multiply-add of the SFPU rounds once or twice; both are run.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <bit>

static inline uint32_t hash32(uint32_t a) {
    a = (a + 0x7ed55d16u) + (a << 12);
    a = (a ^ 0xc761c23cu) ^ (a >> 19);
    a = (a + 0x165667b1u) + (a << 5);
    a = (a + 0xd3a2646cu) ^ (a << 9);
    a = (a + 0xfd7046c5u) + (a << 3);
    return (a ^ 0xb55a4f09u) ^ (a >> 16);
}
static inline uint32_t fmix(uint32_t h) {
    h ^= h >> 16; h *= 0x85ebca6bu;
    h ^= h >> 13; h *= 0xc2b2ae35u;
    return h ^ h >> 16;
}
static inline float log32(float x) {
    int32_t b = std::bit_cast<int32_t>(x);
    int32_t e = ((b >> 23) & 255) - 127;
    b = (b & 0x807fffff) | (127 << 23);
    float m = std::bit_cast<float>(b);
    e = m >= 1.4142135f ? e + 1 : e;
    m = m >= 1.4142135f ? m * 0.5f : m;
    m = m - 1.0f;
    float y = 7.0376836292e-2f;
    y = y * m - 1.1514610310e-1f;
    y = y * m + 1.1676998740e-1f;
    y = y * m - 1.2420140846e-1f;
    y = y * m + 1.4249322787e-1f;
    y = y * m - 1.6668057665e-1f;
    y = y * m + 2.0000714765e-1f;
    y = y * m - 2.4999993993e-1f;
    y = y * m + 3.3333331174e-1f;
    float z = m * m;
    y = y * m * z - z * 0.5f + m;
    return (float)e * 0.6931471806f + y;
}
static inline float noise(uint32_t h) {  // -log(-log(1 - u))
    float u = (float)(int32_t)(h >> 1) * 4.656612873e-10f + 2.3283064e-10f;
    float w = 1.0f - u;
    w = w > 5.9604645e-8f ? w : 5.9604645e-8f;
    float a = -log32(w), b = (((u * 0.25f + 0.33333334f) * u + 0.5f) * u + 1.0f) * u;
    return -log32(u < 0.015625f ? b : a);
}
static inline double exact(uint32_t h) { return -std::log(-std::log1p(-((h >> 1) * 0x1p-31 + 0x1p-32))); }

extern "C" {
// logits [rows, n] fp32, seed 64 bit, pos [rows] = position of the sampled token. out: the device's draw; ref: the draw with exact logs
void draws(const float* z, int64_t rows, int64_t n, float inv_t, uint64_t seed, const int64_t* pos, int32_t* out, int32_t* ref, int threads) {
#pragma omp parallel num_threads(threads)
    {
        float* v = (float*)std::aligned_alloc(64, (n + 63) / 64 * 256);
#pragma omp for schedule(static)
        for (int64_t r = 0; r < rows; ++r) {
            const float* x = z + r * n;
            const uint32_t p = pos[r], s0 = fmix((uint32_t)seed ^ fmix(p)), s1 = fmix((uint32_t)(seed >> 32) ^ (s0 * 0x9E3779B9u + p));
            float best = -3.0e38f;
#pragma omp simd
            for (int32_t i = 0; i < (int32_t)n; ++i) v[i] = x[i] * inv_t + noise(hash32(hash32((uint32_t)i + s0) ^ s1));
#pragma omp simd reduction(max : best)
            for (int32_t i = 0; i < (int32_t)n; ++i) best = v[i] > best ? v[i] : best;
            int64_t first = -1, top = -1;
            double most = -1e300;
            for (int64_t i = 0; i < n; ++i)
                if (v[i] > best - 0.01f) {
                    if (first < 0 && v[i] == best) first = i;
                    const double e = (double)x[i] / (double)(1.0f / inv_t) + exact(hash32(hash32((uint32_t)i + s0) ^ s1));
                    if (e > most) most = e, top = i;
                }
            out[r] = first, ref[r] = top;
        }
        std::free(v);
    }
}
// many draws from one row of logits: per draw 1/T, seed and position. gap: the winner's lead over the second, exact logs
void draws_one(const float* x, int64_t n, int64_t count, const float* inv_t, const uint64_t* seed, const int64_t* pos, int32_t* out, int32_t* ref, double* gap, int threads) {
#pragma omp parallel num_threads(threads)
    {
        float* v = (float*)std::aligned_alloc(64, (n + 63) / 64 * 256);
#pragma omp for schedule(static)
        for (int64_t r = 0; r < count; ++r) {
            const uint32_t p = pos[r], s0 = fmix((uint32_t)seed[r] ^ fmix(p)), s1 = fmix((uint32_t)(seed[r] >> 32) ^ (s0 * 0x9E3779B9u + p));
            const float it = inv_t[r];
            float best = -3.0e38f;
#pragma omp simd
            for (int32_t i = 0; i < (int32_t)n; ++i) v[i] = x[i] * it + noise(hash32(hash32((uint32_t)i + s0) ^ s1));
#pragma omp simd reduction(max : best)
            for (int32_t i = 0; i < (int32_t)n; ++i) best = v[i] > best ? v[i] : best;
            int64_t first = -1, top = -1;
            double most = -1e300, second = -1e300;
            for (int64_t i = 0; i < n; ++i)
                if (v[i] > best - 0.01f) {
                    if (first < 0 && v[i] == best) first = i;
                    const double e = (double)x[i] * (double)it + exact(hash32(hash32((uint32_t)i + s0) ^ s1));
                    if (e > most) second = most, most = e, top = i;
                    else if (e > second) second = e;
                }
            out[r] = first, ref[r] = top, gap[r] = most - second;
        }
        std::free(v);
    }
}
// every uniform the hash can give: largest error of the noise, where, and the sums of the noise and its square by both ways
void all_noise(double* res, int threads) {
    double worst = 0, s = 0, q = 0, se = 0, qe = 0;
    int64_t at = 0;
#pragma omp parallel for num_threads(threads) reduction(+ : s, q, se, qe) schedule(static)
    for (int64_t k = 0; k < (1LL << 31); ++k) {
        const double a = noise((uint32_t)k << 1), b = exact((uint32_t)k << 1), d = std::fabs(a - b);
        s += a, q += a * a, se += b, qe += b * b;
        if (d > worst) {
#pragma omp critical
            if (d > worst) worst = d, at = k;
        }
    }
    const double n = 1LL << 31;
    res[0] = worst, res[1] = at, res[2] = s / n, res[3] = q / n, res[4] = se / n, res[5] = qe / n;
}
}
