// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// All routed experts in RAM as bfp4 (sign + 3 bits, one exponent per 16 values along the input), about 84 GB, for
// spec_gen.py. g++ -O3 -march=native -fopenmp -shared -fPIC
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static void encode(const uint16_t* s, uint8_t* nib, int8_t* ex, int64_t n) {
    const __m512 lim = _mm512_set1_ps(7.0f);
    for (int64_t i = 0; i < n; i += 16) {
        __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(s + i))), 16));
        float m = _mm512_reduce_max_ps(_mm512_abs_ps(v));
        int e = m > 0 ? std::ilogb(m) - 2 : -120;  // largest magnitude lands in [4, 8)
        __m512i q = _mm512_cvtps_epi32(_mm512_min_ps(lim, _mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), lim), _mm512_scalef_ps(v, _mm512_set1_ps(-e)))));
        alignas(64) int32_t t[16];
        _mm512_store_si512(t, q);
        for (int j = 0; j < 8; j++) nib[i / 2 + j] = (t[2 * j] + 8) | ((t[2 * j + 1] + 8) << 4);
        ex[i / 16] = e;
    }
}

static inline void decode(const uint8_t* nib, const int8_t* ex, float* out, int n) {
    const __m512 lut = _mm512_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m128i lo = _mm_set1_epi8(15);
    for (int i = 0; i < n; i += 16) {
        __m128i b = _mm_loadl_epi64((const __m128i*)(nib + i / 2));
        __m128i v = _mm_unpacklo_epi8(_mm_and_si128(b, lo), _mm_and_si128(_mm_srli_epi16(b, 4), lo));
        _mm512_storeu_ps(out + i, _mm512_scalef_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(v), lut), _mm512_set1_ps(ex[i / 16])));
    }
}

static inline float dot(const float* a, const float* b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < n; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

extern "C" int load_experts(const char* path, int64_t off, int64_t nexp, int64_t n, uint8_t* nib, int8_t* ex, int threads) {
    int fd = open(path, O_RDONLY | O_DIRECT), bad = 0;
    if (fd < 0) return 1;
#pragma omp parallel num_threads(threads)
    {
        int64_t bytes = 2 * n, cap = ((bytes + 8191) / 4096 + 1) * 4096;
        char* buf = (char*)aligned_alloc(4096, cap);
#pragma omp for schedule(dynamic, 1)
        for (int64_t e = 0; e < nexp; e++) {
            int64_t a = off + e * bytes, a0 = a / 4096 * 4096, want = a + bytes - a0, got = 0;
            while (got < want) {
                ssize_t r = pread(fd, buf + got, cap - got, a0 + got);
                if (r <= 0) break;
                got += r;
            }
            if (got < want) {
#pragma omp atomic
                bad++;
                continue;
            }
            encode((const uint16_t*)(buf + (a - a0)), nib + e * n / 2, ex + e * n / 16, n);
        }
        free(buf);
    }
    close(fd);
    return bad;
}

// y[slot] = w[slot] * down(silu(min(g, c)) * clamp(u, c)) for every (token, expert) slot; slots sorted by expert.
extern "C" void run_experts(const float* x, const int32_t* tok, const int32_t* exp_of, const float* wt, int ns, float c,
                            const uint8_t* gn, const int8_t* ge, const uint8_t* dn, const int8_t* de, float* y, int threads) {
    const int D = 1536;
    int nb = 0;
    int* st = (int*)malloc(sizeof(int) * (ns + 1));
    for (int i = 0; i < ns; i++)
        if (i == 0 || exp_of[i] != exp_of[i - 1]) st[nb++] = i;
    st[nb] = ns;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int b = 0; b < nb; b++) {
        int s = st[b], n = st[b + 1] - s;
        int64_t e = exp_of[s];
        alignas(64) float row[D];
        float* h = (float*)aligned_alloc(64, sizeof(float) * n * 2 * D);
        const uint8_t* g = gn + e * (D * D);  // 3072 * 1536 / 2 bytes per expert
        const int8_t* gx = ge + e * (2 * D * D / 16);
        for (int o = 0; o < 2 * D; o++) {
            decode(g + (int64_t)o * D / 2, gx + (int64_t)o * D / 16, row, D);
            for (int i = 0; i < n; i++) h[(int64_t)i * 2 * D + o] = dot(row, x + (int64_t)tok[s + i] * D, D);
        }
        for (int i = 0; i < n; i++) {
            float *a = h + (int64_t)i * 2 * D, *u = a + D;
            for (int k = 0; k < D; k++) {
                float v = std::fmin(a[k], c);
                a[k] = v / (1.0f + std::exp(-v)) * std::fmax(-c, std::fmin(c, u[k]));
            }
        }
        const uint8_t* d = dn + e * (D * D / 2);
        const int8_t* dx = de + e * (D * D / 16);
        for (int o = 0; o < D; o++) {
            decode(d + (int64_t)o * D / 2, dx + (int64_t)o * D / 16, row, D);
            for (int i = 0; i < n; i++) y[(int64_t)(s + i) * D + o] = wt[s + i] * dot(row, h + (int64_t)i * 2 * D, D);
        }
        free(h);
    }
    free(st);
}
