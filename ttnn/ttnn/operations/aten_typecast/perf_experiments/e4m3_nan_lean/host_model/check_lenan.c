// e4m3_nan_lean host proof: the lenan5 element = mad3 rounding (round 1, e4m3_loadmacro) + a CC-free overflow mask
//   y = x << 1                      (SFPSHFT2, Round sub-unit: drops the sign bit)
//   m = (y <=sm Y) ? -1 : 0         (SFPLE SET_VD, sign-magnitude order, Y = 0x87D00002 = (bits(464) + 1) << 1)
//   v = r | m                       (SFPOR: 0xFFFFFFFF, a NaN, where m = -1)
// Checked over all 2^32 fp32 inputs with the bit-exact BH SFPMAD model (ISA documentation Miscellaneous/FMA/fma.c,
// passed with -include) and the ISA functional model of SFPLE's SignMagIsSmaller:
//   * m == -1  <=>  |x| > 464 or inf / NaN (bitwise, |x|_bits > 0x43E80000)
//   * |x| <= 464: v == torch's float8_e4m3fn value (as a value, -0.0 == +0.0) and v == the baseline (mad3nan) bits
//   * |x| > 464 / inf / NaN: v is NaN
// build: gcc -O2 -fopenmp -include <isa>/Miscellaneous/FMA/fma.c check_lenan.c -o check_lenan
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

static uint8_t torch_e4m3(float f) {  // c10::detail::fp8e4m3fn_from_fp32_value
    const uint32_t fp8_max = 1087u << 20;
    const uint32_t denorm_mask = 141u << 23;
    float denorm_mask_float = f_of(denorm_mask);
    uint32_t f_bits = u_of(f);
    uint8_t result = 0;
    const uint32_t sign = f_bits & 0x80000000u;
    f_bits ^= sign;
    if (f_bits >= fp8_max) {
        result = 0x7f;
    } else if (f_bits < (121u << 23)) {
        volatile float g = f_of(f_bits) + denorm_mask_float;
        result = (uint8_t)(u_of(g) - denorm_mask);
    } else {
        uint8_t mant_odd = (f_bits >> 20) & 1;
        f_bits += ((uint32_t)(7 - 127) << 23) + 0x7FFFF;
        f_bits += mant_odd;
        result = (uint8_t)(f_bits >> 20);
    }
    return result | (uint8_t)(sign >> 24);
}
static float e4m3_to_float(uint8_t b) {
    int s = b >> 7, e = (b >> 3) & 0xF, m = b & 7;
    if (e == 15 && m == 7) {
        return NAN;
    }
    float v = e == 0 ? ldexpf((float)m, -9) : ldexpf((float)(8 + m), e - 7 - 3);
    return s ? -v : v;
}

// SFPLE / SFPGT / SFPSWAP's comparison (ISA functional model)
static int sign_mag_is_smaller(uint32_t C, uint32_t D) {
    C ^= (uint32_t)((int32_t)C >> 30) >> 1;
    D ^= (uint32_t)((int32_t)D >> 30) >> 1;
    return (int32_t)C < (int32_t)D;
}

#define NEG(u) ((u) ^ 0x80000000u)
static const uint32_t ONE = 0x3F800000u;
static const uint32_t K = 0x497FFE00u;  // 2^20 - 32
static const uint32_t C = 0x46800000u;  // 2^14
static const uint32_t Y = 0x87D00002u;  // (0x43E80000 + 1) << 1
static const uint32_t C_NAN = 0x7B0CCCCDu;

static uint32_t mad3(uint32_t x) {
    uint32_t t = x & 0x7F800000u;
    uint32_t M = fma_model_bh(t, K, C);
    uint32_t s = fma_model_bh(M, ONE, x);  // s = M * 1 + x   (as the explicit SFPMAD(b, 1, a))
    return fma_model_bh(NEG(M), ONE, s);   // r = -M * 1 + s
}
static uint32_t baseline(uint32_t x) {  // the op's E4m3 (mad3nan): u = r * c, v = u * 0 + r
    uint32_t r = mad3(x);
    uint32_t u = fma_model_bh(r, C_NAN, 0u);
    return fma_model_bh(u, 0u, r);
}
static uint32_t lenan(uint32_t x) {
    uint32_t r = mad3(x);
    uint32_t y = x << 1;
    uint32_t m = !sign_mag_is_smaller(Y, y) ? 0xFFFFFFFFu : 0u;  // SFPLE: VB <= VC with VB = y, VC = Y
    return r | m;
}

int main(void) {
    long long n_in = 0, bad_val = 0, bad_bits = 0, bad_flag = 0, n_out = 0, out_nan = 0, out_other = 0;
#pragma omp parallel for reduction(+ : n_in, bad_val, bad_bits, bad_flag, n_out, out_nan, out_other) \
    schedule(dynamic, 1 << 20)
    for (long long i = 0; i <= 0xFFFFFFFFll; i++) {
        uint32_t x = (uint32_t)i;
        uint32_t a = x & 0x7FFFFFFFu;
        int want_flag = a > 0x43E80000u;
        uint32_t y = x << 1;
        int flag = !sign_mag_is_smaller(Y, y);
        if (flag != want_flag) {
            bad_flag++;
        }
        uint32_t v = lenan(x);
        if (!want_flag) {
            n_in++;
            float ref = e4m3_to_float(torch_e4m3(f_of(x)));
            if (!(f_of(v) == ref)) {
                bad_val++;
            }
            if (v != baseline(x)) {
                bad_bits++;
            }
        } else {
            n_out++;
            if (isnan(f_of(v))) {
                out_nan++;
            } else {
                out_other++;
            }
        }
    }
    printf("flag mismatches vs |x|_bits > 0x43E80000: %lld (of 2^32)\n", bad_flag);
    printf(
        "|x| <= 464: %lld inputs, %lld value mismatches vs torch, %lld bit differences vs the baseline (mad3nan)\n",
        n_in,
        bad_val,
        bad_bits);
    printf("|x| > 464 / inf / NaN: %lld inputs, %lld -> NaN, %lld -> not NaN\n", n_out, out_nan, out_other);
    return (bad_flag || bad_val || bad_bits || out_other) ? 1 : 0;
}
