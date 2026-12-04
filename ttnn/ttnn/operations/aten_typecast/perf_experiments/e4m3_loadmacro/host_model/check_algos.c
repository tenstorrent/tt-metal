// Host-side exhaustive check of the candidate e4m3 algorithms against torch's fp8e4m3fn_from_fp32_value, using the
// bit-perfect Blackhole SFPMAD model (fma_model_bh, from the TT ISA documentation's Miscellaneous/FMA/fma.c, passed
// in at compile time with -include).
//
// build: gcc -O2 -fopenmp -include <path>/fma.c check_algos.c -o check_algos
//
// Every fp32 bit pattern with |x| <= 464 (both signs) is checked bit-for-bit as a VALUE (-0.0 == +0.0); the region
// above 464 (incl. inf / NaN) is classified (NaN / inf / finite) and reported.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float f_of(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline uint32_t u_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// torch c10::detail::fp8e4m3fn_from_fp32_value
static uint8_t torch_e4m3(float f) {
    const uint32_t fp8_max = 1087u << 20;
    const uint32_t denorm_mask = 141u << 23;
    float denorm_mask_float = f_of(denorm_mask);
    uint32_t f_bits = u_of(f);
    uint8_t result = 0;
    const uint32_t sign = f_bits & 0x80000000u;
    f_bits ^= sign;
    if (f_bits >= fp8_max) {
        result = 0x7f;
    } else {
        if (f_bits < (121u << 23)) {
            volatile float g = f_of(f_bits) + denorm_mask_float;
            f_bits = u_of(g);
            result = (uint8_t)(f_bits - denorm_mask);
        } else {
            uint8_t mant_odd = (f_bits >> 20) & 1;
            f_bits += ((uint32_t)(7 - 127) << 23) + 0x7FFFF;
            f_bits += mant_odd;
            result = (uint8_t)(f_bits >> 20);
        }
    }
    result |= (uint8_t)(sign >> 24);
    return result;
}

static float e4m3_to_float(uint8_t b) {
    int s = b >> 7, e = (b >> 3) & 0xF, m = b & 7;
    if (e == 15 && m == 7) {
        return NAN;
    }
    float v = e == 0 ? ldexpf((float)m, -9) : ldexpf((float)(8 + m), e - 7 - 3);
    return s ? -v : v;
}

#define NEG(u) ((u) ^ 0x80000000u)
static const uint32_t ONE = 0x3F800000u;

// Algorithm B ("mad3"): M = t*K + C with K = 2^20 - 32, C = 2^14; s = x + M; r = s - M.
static const uint32_t K_B = 0x497FFE00u;  // 1048544.0 = 2^20 - 32
static const uint32_t C_B = 0x46800000u;  // 16384.0 = 2^14
static uint32_t algo_b(uint32_t x) {
    uint32_t t = x & 0x7F800000u;
    uint32_t M = fma_model_bh(t, K_B, C_B);
    uint32_t s = fma_model_bh(x, ONE, M);
    uint32_t r = fma_model_bh(NEG(M), ONE, s);
    return r;
}

// Algorithm A ("max"): t = max(x & EXP, 2^-6); s = t*1.5*2^20 + x; r = -t*1.5*2^20 + s
static const uint32_t K_A = 0x49C00000u;  // 1.5 * 2^20
static uint32_t algo_a(uint32_t x) {
    uint32_t t = x & 0x7F800000u;
    if (t < 0x3C800000u) {
        t = 0x3C800000u;
    }
    uint32_t s = fma_model_bh(t, K_A, x);
    uint32_t r = fma_model_bh(NEG(t), K_A, s);
    return r;
}

// NaN tail (two more MADs): u = r * c (inf iff |r| >= 480), v = u * 0 + r (NaN iff u inf)
static const uint32_t C_NAN = 0x7B0CCCCDu;  // ~1.1 * 2^119
static uint32_t nan_tail(uint32_t r) {
    uint32_t u = fma_model_bh(r, C_NAN, 0u);
    return fma_model_bh(u, 0u, r);
}

typedef uint32_t (*algo_t)(uint32_t);

static void check(const char* name, algo_t f, int with_nan_tail) {
    long long bad = 0, n = 0;
    long long above_nan = 0, above_inf = 0, above_finite = 0;
    uint32_t first_bad = 0, first_bad_got = 0;
#pragma omp parallel for reduction(+ : bad, n, above_nan, above_inf, above_finite) schedule(dynamic, 1 << 20)
    for (long long i = 0; i <= 0xFFFFFFFFll; i++) {
        uint32_t x = (uint32_t)i;
        uint32_t r = f(x);
        if (with_nan_tail) {
            r = nan_tail(r);
        }
        uint32_t a = x & 0x7FFFFFFFu;
        if (a <= 0x43E80000u) {
            n++;
            float ref = e4m3_to_float(torch_e4m3(f_of(x)));
            float got = f_of(r);
            if (!(got == ref)) {
                bad++;
#pragma omp critical
                if (!first_bad) {
                    first_bad = x;
                    first_bad_got = r;
                }
            }
        } else {
            float got = f_of(r);
            if (isnan(got)) {
                above_nan++;
            } else if (isinf(got)) {
                above_inf++;
            } else {
                above_finite++;
            }
        }
    }
    printf("%-14s |x|<=464: %lld checked, %lld mismatches", name, n, bad);
    if (bad) {
        printf(
            " (first x=0x%08x got=0x%08x ref=%g)",
            first_bad,
            first_bad_got,
            e4m3_to_float(torch_e4m3(f_of(first_bad))));
    }
    printf(
        "\n               |x|>464 / inf / NaN inputs: %lld -> NaN, %lld -> inf, %lld -> finite\n",
        above_nan,
        above_inf,
        above_finite);
}

int main(void) {
    check("mad3", algo_b, 0);
    check("mad3+nan", algo_b, 1);
    check("max", algo_a, 0);
    return 0;
}
