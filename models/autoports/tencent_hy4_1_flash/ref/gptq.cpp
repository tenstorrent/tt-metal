// Error-compensated rounding (GPTQ sweep) of weights to bfp4 blocks: 16 consecutive outputs of one input share an exponent.
// 128 outputs at a time per thread, one zmm = one block. Built by gptq.py (g++ -O3 -march=native -fopenmp).
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>

static inline __m512 bf16_ps(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

// Codes of one block at step s (magnitude 0-7, ties to even), returns the dequantised values.
static inline __m512 q_at(__m512 v, __m512 s, __m512i& mag) {
    const __m512 a = _mm512_abs_ps(v);
    mag = _mm512_min_epi32(_mm512_cvt_roundps_epi32(_mm512_div_ps(a, s), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                           _mm512_set1_epi32(7));
    const __m512 r = _mm512_mul_ps(_mm512_cvtepi32_ps(mag), s);
    return _mm512_or_ps(r, _mm512_and_ps(v, _mm512_castsi512_ps(_mm512_set1_epi32(0x80000000))));
}

// A block -> 9 bytes: exponent (biased, of the step * 4), then 16 nibbles (sign << 3 | magnitude, low nibble first).
static inline __m512 quant(__m512 v, int modes, uint8_t* out) {
    const float m = _mm512_reduce_max_ps(_mm512_abs_ps(v));
    uint32_t b;
    memcpy(&b, &m, 4);
    int e = int(b >> 23);
    if (e < 4) {  // all zero (or denormal)
        memset(out, 0, 9);
        return _mm512_setzero_ps();
    }
    __m512 best;
    __m512i mag;
    float err = 1e30f;
    int be = e;
    for (int k = 0; k < modes; ++k) {
        const uint32_t sb = uint32_t(e - k - 2) << 23;
        float s;
        memcpy(&s, &sb, 4);
        __m512i g;
        const __m512 q = q_at(v, _mm512_set1_ps(s), g), d = _mm512_sub_ps(v, q);
        const float x = _mm512_reduce_add_ps(_mm512_mul_ps(d, d));
        if (x < err) err = x, best = q, mag = g, be = e - k;
    }
    const __mmask16 neg = _mm512_test_epi32_mask(_mm512_castps_si512(v), _mm512_set1_epi32(0x80000000));
    const __m512i c = _mm512_mask_or_epi32(mag, _mm512_mask_test_epi32_mask(neg, mag, mag), mag, _mm512_set1_epi32(8));
    alignas(16) uint8_t n[16];
    _mm_store_si128((__m128i*)n, _mm512_cvtepi32_epi8(c));
    out[0] = uint8_t(be);
    for (int i = 0; i < 8; ++i) out[1 + i] = n[2 * i] | n[2 * i + 1] << 4;
    return best;
}

extern "C" {
// w [rows, n] bf16 (HF layout, rows % 128 == 0). order: sweep order of the inputs. nt [n, n]: nt[a][b] (b < a, sweep order)
// is what the error of the b-th input adds to the a-th (null: no compensation). modes 1: largest exponent, 2: also one less.
// codes [n, rows / 16, 9] in input order.
void gptq_sweep(const uint16_t* w, int64_t rows, int64_t n, const int32_t* order, const float* nt, int modes, uint8_t* codes, int threads) {
#pragma omp parallel num_threads(threads)
    {
        float* v = (float*)aligned_alloc(64, n * 128 * 4);
        float* er = (float*)aligned_alloc(64, n * 128 * 4);
#pragma omp for schedule(dynamic, 1)
        for (int64_t r = 0; r < rows; r += 128) {
            for (int i = 0; i < 128; ++i) {
                const uint16_t* s = w + (r + i) * n;
                for (int64_t a = 0; a < n; ++a) {
                    const uint32_t b = uint32_t(s[order[a]]) << 16;
                    memcpy(v + a * 128 + i, &b, 4);
                }
            }
            for (int64_t a = 0; a < n; ++a) {
                __m512 x[8];
                for (int z = 0; z < 8; ++z) x[z] = _mm512_load_ps(v + a * 128 + z * 16);
                if (nt) {
                    const float *c = nt + a * n, *e = er;
                    for (int64_t b = 0; b < a; ++b, e += 128) {
                        const __m512 k = _mm512_set1_ps(c[b]);
                        for (int z = 0; z < 8; ++z) x[z] = _mm512_fnmadd_ps(k, _mm512_load_ps(e + z * 16), x[z]);
                    }
                }
                uint8_t* o = codes + (order[a] * (rows / 16) + r / 16) * 9;
                for (int z = 0; z < 8; ++z) _mm512_store_ps(er + a * 128 + z * 16, _mm512_sub_ps(x[z], quant(x[z], modes, o + z * 9)));
            }
        }
        free(v), free(er);
    }
}

// codes -> bf16 [rows, n]; exact (3 significant bits)
void gptq_decode(const uint8_t* codes, int64_t rows, int64_t n, uint16_t* out, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t b = 0; b < rows / 16; ++b)
        for (int64_t j = 0; j < n; ++j) {
            const uint8_t* c = codes + (j * (rows / 16) + b) * 9;
            const uint32_t sb = c[0] ? uint32_t(c[0] - 2) << 23 : 0;
            float s;
            memcpy(&s, &sb, 4);
            for (int i = 0; i < 16; ++i) {
                const int q = c[1 + i / 2] >> (4 * (i & 1)) & 15;
                const float f = (q & 8 ? -float(q & 7) : float(q & 7)) * s;
                uint32_t u;
                memcpy(&u, &f, 4);
                out[(b * 16 + i) * n + j] = uint16_t(u >> 16);
            }
        }
}
}
