// Host-side exhaustive check of the trunc_fast algorithms against torch's x.to(int32) (C truncation) on every fp32
// bit pattern whose truncation fits int32, using the bit-exact Blackhole SFPMAD model (fma_model_bh, from the TT ISA
// documentation's Miscellaneous/FMA/fma.c, passed in with -include) and the ISA functional models of SFPEXEXP,
// SFPEXMAN, SFPSHFT / SFPSHFT2 (amount & 31), SFPSETSGN, SFPCAST (mode 3: sign-magnitude <-> two's complement).
//
// build: gcc -O2 -fopenmp -include <isa>/Miscellaneous/FMA/fma.c check_trunc.c -o check_trunc
//
// Also classifies the out-of-range region (|x| >= 2^31 except -2^31, inf, NaN) for each algorithm: saturated like the
// baseline (x >= 2^31 -> INT_MAX, x <= -2^31 -> INT_MIN) or not.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float f_of(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---- ISA functional models ------------------------------------------------------------------------------------------
static inline int32_t exexp_debias(uint32_t c) { return (int32_t)((c >> 23) & 0xff) - 127; }
static inline uint32_t exman_pad8(uint32_t c) { return (1u << 23) + (c & 0x7fffff); }
static inline uint32_t shft_lreg(uint32_t v, int32_t amt) {  // SFPSHFT (logical) / SFPSHFT2 SHFT_LREG
    return amt >= 0 ? v << (amt & 31) : v >> ((-amt) & 31);
}
static inline uint32_t setsgn(uint32_t vd, uint32_t vc) { return (vd & 0x80000000u) | (vc & 0x7fffffffu); }
static inline uint32_t cast_sm_int(uint32_t c) {  // SFPCAST mod1 = 3
    uint32_t s = c & 0x80000000u;
    return s | (s ? (uint32_t)(-c) : c);
}

// ---- the baseline: calculate_typecast_fp32_to_int32 (CC-predicated), transcribed
// -------------------------------------
static uint32_t baseline(uint32_t x) {
    uint32_t result = 0;
    int32_t exp = exexp_debias(x);
    if (exp >= 0) {
        result = 0x80000000u;
        exp -= 31;
        if (exp < 0) {
            exp += 8;
            result = shft_lreg(exman_pad8(x), exp);
        }
    }
    if ((int32_t)x < 0) {
        result = (uint32_t)(0 - (int32_t)result);
    } else if ((int32_t)result < 0) {
        result -= 1;
    }
    return result;
}

// ---- ALG-F ("sm"): flush by MAD, right-only shift of M << 7, sign-magnitude + SFPCAST
// ---------------------------------
static const uint32_t C_FLUSH = 0x00800000u;  // 2^-126
static const uint32_t K_SIGN = 0x7E7FFFFFu;   // (1 - 2^-24) * 2^126  (C_FLUSH * K_SIGN = 1 - 2^-24 exactly)
static const uint32_t ZERO = 0u;

static uint32_t alg_sm(uint32_t x) {
    uint32_t y = fma_model_bh(C_FLUSH, x, ZERO);    // x * 2^-126 (+0): |x| < 1 underflows -> +0
    uint32_t u = fma_model_bh(C_FLUSH, K_SIGN, x);  // x + (1 - 2^-24): negative iff x <= -1
    int32_t k = exexp_debias(y);                    // e - 126 (|x| >= 1) or -127
    uint32_t t = exman_pad8(x) << 7;                // hidden one at bit 30
    uint32_t m = shft_lreg(t, k);                   // right by (126 - e) & 31 = 30 - e, or 31
    uint32_t s = setsgn(u, m);
    return cast_sm_int(s);
}

// ---- ALG-F' ("smf", the macro variants): ALG-F with the mantissa LSB of the flush input cleared, so that
// x = +-(1 - 2^-24) cannot round up to 2^-126 in the flush multiply (a round-to-nearest-even tie)
// -----------------------
static uint32_t alg_smf(uint32_t x) {
    uint32_t y = fma_model_bh(C_FLUSH, x & 0xFFFFFFFEu, ZERO);
    uint32_t u = fma_model_bh(C_FLUSH, K_SIGN, x);
    int32_t k = exexp_debias(y);
    uint32_t t = exman_pad8(x) << 7;
    uint32_t m = shft_lreg(t, k);
    return cast_sm_int(setsgn(u, m));
}

// ---- plain_cc: CC-predicated, no saturation (10 instructions)
// --------------------------------------------------------
static uint32_t alg_cc(uint32_t x) {
    uint32_t r = 0;
    int32_t e = exexp_debias(x);
    if (e >= 0) {  // EXEXP sets the lane flag
        r = shft_lreg(exman_pad8(x), e - 23);
        if ((int32_t)x < 0) {
            r = (uint32_t)(0 - (int32_t)r);  // SETCC refines the flag; IADD negates
        }
    }
    return r;
}

int main(void) {
    long long bad_base = 0, bad_sm = 0, checked = 0, bad_smf = 0, bad_cc = 0;
    long long sat_smf = 0, sat_cc = 0;
    long long oor = 0, sat_base = 0, sat_sm = 0;
    uint32_t first_bad_sm = 0, first_bad_base = 0;
    int have_bad_sm = 0, have_bad_base = 0;
#pragma omp parallel for reduction(                                                             \
        + : bad_base, bad_sm, checked, oor, sat_base, sat_sm, bad_smf, bad_cc, sat_smf, sat_cc) \
    schedule(static, 1 << 16)
    for (long long i = 0; i < (1LL << 32); i++) {
        uint32_t x = (uint32_t)i;
        float f = f_of(x);
        int in_range = isfinite(f) && f >= -2147483648.0f && f < 2147483648.0f;
        uint32_t b = baseline(x), s = alg_sm(x), sf = alg_smf(x), cc = alg_cc(x);
        if (in_range) {
            checked++;
            uint32_t ref = (uint32_t)(int32_t)f;  // C truncation toward zero == torch x.to(int32)
            if (b != ref) {
                bad_base++;
#pragma omp critical
                if (!have_bad_base) {
                    have_bad_base = 1;
                    first_bad_base = x;
                }
            }
            bad_smf += (sf != ref);
            bad_cc += (cc != ref);
            if (s != ref) {
                bad_sm++;
#pragma omp critical
                if (!have_bad_sm) {
                    have_bad_sm = 1;
                    first_bad_sm = x;
                }
            }
        } else {
            oor++;
            // baseline saturation semantic: non-negative sign bit -> INT_MAX, negative -> INT_MIN
            uint32_t want = (x & 0x80000000u) ? 0x80000000u : 0x7fffffffu;
            sat_base += (b == want);
            sat_sm += (s == want);
            sat_smf += (sf == want);
            sat_cc += (cc == want);
        }
    }
    printf("checked in-range fp32 patterns: %lld\n", checked);
    printf("baseline mismatches: %lld%s", bad_base, have_bad_base ? "" : "\n");
    if (have_bad_base) {
        printf("  (first x=0x%08x)\n", first_bad_base);
    }
    printf("alg_sm   mismatches: %lld%s", bad_sm, have_bad_sm ? "" : "\n");
    if (have_bad_sm) {
        printf("  (first x=0x%08x -> 0x%08x)\n", first_bad_sm, alg_sm(first_bad_sm));
    }
    printf("alg_smf  mismatches: %lld\nalg_cc   mismatches: %lld\n", bad_smf, bad_cc);
    printf("saturated out-of-range: alg_smf %lld, alg_cc %lld\n", sat_smf, sat_cc);
    printf(
        "out-of-range patterns: %lld; saturated (sign -> INT_MAX/INT_MIN): baseline %lld, alg_sm %lld\n",
        oor,
        sat_base,
        sat_sm);
    // a few out-of-range probes
    const float probes[] = {
        2147483648.0f,
        3.0e9f,
        4294967296.0f,
        1.0e10f,
        -2147483904.0f,
        -3.0e9f,
        -4294967296.0f,
        -1.0e10f,
        INFINITY,
        -INFINITY,
        NAN};
    for (unsigned i = 0; i < sizeof(probes) / sizeof(probes[0]); i++) {
        uint32_t x;
        memcpy(&x, &probes[i], 4);
        printf(
            "  x=%-14g baseline=%11d alg_smf=%11d alg_cc=%11d\n",
            probes[i],
            (int32_t)baseline(x),
            (int32_t)alg_smf(x),
            (int32_t)alg_cc(x));
    }
    return (bad_base || bad_smf || bad_cc) ? 1 : 0;
}
