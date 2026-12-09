// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, regime dest_rmw_reduce (R4): the combine of a reduction, element by element on a data-movement RISC-V,
// shared by the index_copy reducer (index_reduce.cpp) and the scatter owners (scatter_route_owner.hpp).
//
// Dtype-parametric (CT `elem`): an accumulator word per element of x —
//   BF16 / F32: float32 bits. A bfloat16 element widens exactly (bits << 16); the result rounds once, to nearest even.
//   I32: int32 bits, exact: sum / prod wrap mod 2^32, mean is floor(sum / terms), amax / amin signed.
// Precision (op_requirements.md R4): float32 accumulation in software — Blackhole's RISC-V has no F extension, so add /
// mul / div are IEEE binary32 with round-to-nearest-even (f32_add below, libgcc's soft-float otherwise); never a
// bfloat16 / 16-bit accumulator, never the matrix unit's 19-bit source registers. amax / amin are exact (a compare on
// the bits; a NaN term wins). include_self false starts from the identity (0, 1, -inf, +inf; the mean's sum 0), so a
// single entry gives itself exactly (0 + v, 1 * v), and every term counts once toward the mean.
//
// No kernel_lib helper applies: the terms are single elements aimed by index data, accumulated on the RISC-V (the
// eltwise / reduce helpers move whole tiles through the unpacker / packer, which rewrites the untouched elements' bits
// and has no float32 accumulator for scattered terms).

#pragma once

#include <cstdint>

namespace reduce_math {

enum Op : uint32_t { NONE = 0, SUM = 1, PROD = 2, MEAN = 3, AMAX = 4, AMIN = 5 };
enum Elem : uint32_t { BF16 = 0, F32 = 1, I32 = 2 };

inline __attribute__((always_inline)) float as_float(uint32_t b) {
    float f;
    __builtin_memcpy(&f, &b, sizeof(f));
    return f;
}
inline __attribute__((always_inline)) uint32_t as_bits(float f) {
    uint32_t b;
    __builtin_memcpy(&b, &f, sizeof(b));
    return b;
}

inline __attribute__((always_inline)) bool f32_is_nan(uint32_t b) { return (b & 0x7fffffffu) > 0x7f800000u; }

// A signed key ordered like the floats it encodes (NaN excluded): flip the magnitude bits of a negative number.
inline __attribute__((always_inline)) int32_t f32_key(uint32_t b) {
    return static_cast<int32_t>(b ^ (static_cast<uint32_t>(static_cast<int32_t>(b) >> 31) >> 1));
}

// libgcc's IEEE add (__addsf3), for the operands the fast path leaves alone. noinline: keeps the fast path's
// registers free of the call.
__attribute__((noinline)) inline uint32_t f32_add_libgcc(uint32_t a, uint32_t b) {
    return as_bits(as_float(a) + as_float(b));
}

// IEEE binary32 a + b, round to nearest even, on bits, with no data-dependent branch on the common path: an integer
// path for two normal operands with a normal result, libgcc for the rest (a zero, a subnormal, an infinity or a NaN
// operand; a subnormal result), called with the larger magnitude first.
// Perf 1, fast_f32_combine (rotated keys): k = rotl(bits, 1) = magnitude << 1 | sign, so one maxu / minu pair
// orders the operands by magnitude and carries the larger one's sign (sign = big << 31); exponent = k >> 24;
// significand = ((k & 0xfffffe) << 2) + 2^26 (Zba sh2add: 3 guard bits, the carry lands in bit 27). The smaller
// significand shifts right by min(sh, 31), its lost bits jammed into bit 0 ((ml >> sh) << sh < ml); a conditional
// negate makes one add serve add and subtract; clz normalizes every case (carry, none, cancellation) to bit 27 with one
// shift; rounding adds 7 + lsb at bit 4; the exponent field takes the rounded significand's carry (2^24 -> next
// binade, the largest finite -> inf) for free. Jamming is exact: the sticky is only set for sh > 3, where the
// normalization shift is <= 2, so every rounding boundary is an even integer of the unshifted frame.
// Bit-identical to the previous fast path + libgcc (the same libgcc calls with the same operands) on 3.4e8 pairs
// (perf_experiments/fast_f32_combine/host_check.cpp).
inline __attribute__((always_inline)) uint32_t f32_opaque(uint32_t v) {
    asm("" : "+r"(v));  // keeps GCC from rewriting (k & mask) << 2 + c as (k << 2) & mask' + c (sh2add wins)
    return v;
}
inline __attribute__((always_inline)) uint32_t f32_add(uint32_t a, uint32_t b) {
    const uint32_t ka = (a << 1) | (a >> 31);  // rori
    const uint32_t kb = (b << 1) | (b >> 31);
    const uint32_t bk = ka > kb ? ka : kb;  // maxu: the larger magnitude, its sign in bit 0
    const uint32_t sk = ka > kb ? kb : ka;  // minu
    const uint32_t eh = bk >> 24;
    const uint32_t el = sk >> 24;
    if (__builtin_expect(el == 0u, 0)) {  // a zero / subnormal operand
        return (ka >> 1) < (kb >> 1) ? f32_add_libgcc(b, a) : f32_add_libgcc(a, b);
    }
    if (__builtin_expect(eh == 0xffu, 0)) {  // an infinity / NaN operand
        return (ka >> 1) < (kb >> 1) ? f32_add_libgcc(b, a) : f32_add_libgcc(a, b);
    }
    uint32_t sh = eh - el;
    sh = sh < 31u ? sh : 31u;                                               // minu: >= 27 keeps only the sticky bit
    const uint32_t mh = (f32_opaque(bk & 0x00fffffeu) << 2) + 0x04000000u;  // implicit bit at 26
    const uint32_t ml = (f32_opaque(sk & 0x00fffffeu) << 2) + 0x04000000u;
    uint32_t mls = ml >> sh;
    mls |= static_cast<uint32_t>((mls << sh) < ml);                                 // sticky
    const uint32_t neg = static_cast<uint32_t>(static_cast<int32_t>(a ^ b) >> 31);  // all ones: a subtraction
    const uint32_t m = mh + ((mls ^ neg) - neg);
    if (__builtin_expect(m == 0u, 0)) {
        return 0u;  // exact cancellation: +0 under round to nearest even
    }
    const uint32_t shift = static_cast<uint32_t>(__builtin_clz(m)) - 4u;  // leading one to bit 27 (m < 2^28)
    const uint32_t ef = eh - shift;                                       // result exponent field - 1
    if (__builtin_expect(ef >= 254u, 0)) {                                // result exponent outside [1, 254]
        if (static_cast<int32_t>(ef) < 0) {                               // a subnormal result
            return (ka >> 1) < (kb >> 1) ? f32_add_libgcc(b, a) : f32_add_libgcc(a, b);
        }
        return (bk << 31) | 0x7f800000u;  // overflow: infinity
    }
    const uint32_t mn = m << shift;
    const uint32_t sig = (mn + 7u + ((mn >> 4) & 1u)) >> 4;  // round to nearest even at bit 4: [2^23, 2^24]
    return (bk << 31) | ((ef << 23) + sig);
}

// float32 bits -> bfloat16 bits, round to nearest even (torch's c10::BFloat16); a NaN stays a (quiet) NaN.
inline __attribute__((always_inline)) uint32_t f32_to_bf16(uint32_t b) {
    if (f32_is_nan(b)) {
        return (b >> 16) | 0x40u;
    }
    return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}

// The reduction `op` over elements of kind `elem`: identity, widen (element bits -> accumulator word), combine
// (accumulator, widened term), finish (accumulator, terms -> element bits; terms counts x's own value when included).
template <uint32_t elem, uint32_t op>
struct Reducer {
    static_assert(op >= SUM && op <= AMIN, "a reduction");
    static_assert(elem == BF16 || elem == F32 || elem == I32, "bfloat16, float32 or int32");
    static constexpr bool is_float = elem != I32;

    static inline __attribute__((always_inline)) uint32_t widen(uint32_t bits) {
        return elem == BF16 ? (bits & 0xffffu) << 16 : bits;
    }
    static constexpr uint32_t identity() {
        if constexpr (op == SUM || op == MEAN) {
            return 0u;
        } else if constexpr (op == PROD) {
            return is_float ? 0x3f800000u : 1u;
        } else if constexpr (op == AMAX) {
            return is_float ? 0xff800000u : 0x80000000u;  // -inf / INT32_MIN
        } else {
            return is_float ? 0x7f800000u : 0x7fffffffu;  // +inf / INT32_MAX
        }
    }
    static inline __attribute__((always_inline)) uint32_t combine(uint32_t a, uint32_t v) {
        if constexpr (!is_float) {
            if constexpr (op == SUM || op == MEAN) {
                return a + v;  // wraps mod 2^32
            } else if constexpr (op == PROD) {
                return a * v;  // the low 32 bits: wraps mod 2^32
            } else if constexpr (op == AMAX) {
                return static_cast<int32_t>(v) > static_cast<int32_t>(a) ? v : a;
            } else {
                return static_cast<int32_t>(v) < static_cast<int32_t>(a) ? v : a;
            }
        } else if constexpr (op == SUM || op == MEAN) {
            return f32_add(a, v);
        } else if constexpr (op == PROD) {
            return as_bits(as_float(a) * as_float(v));
        } else {  // amax / amin: a NaN term wins (the first one seen)
            if (f32_is_nan(a)) {
                return a;
            }
            if (f32_is_nan(v)) {
                return v;
            }
            if constexpr (op == AMAX) {
                return f32_key(v) > f32_key(a) ? v : a;
            } else {
                return f32_key(v) < f32_key(a) ? v : a;
            }
        }
    }
    static inline uint32_t finish(uint32_t a, uint32_t terms) {
        if constexpr (op == MEAN) {
            if constexpr (is_float) {
                a = as_bits(as_float(a) / static_cast<float>(terms));
            } else {  // floor(sum / terms), terms >= 1
                const int32_t s = static_cast<int32_t>(a);
                const int32_t t = static_cast<int32_t>(terms);
                int32_t q = s / t;
                if ((s % t) != 0 && s < 0) {
                    --q;
                }
                a = static_cast<uint32_t>(q);
            }
        }
        return elem == BF16 ? f32_to_bf16(a) : a;
    }
};

}  // namespace reduce_math
