// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../controller/compute.hpp"
#ifdef INK_HALF_QKV
#include "../kernels/half_pair.hpp"
#endif
#include "../controller/down.hpp"
#ifdef INK_LOCAL_CTRL
#include "../controller/local.hpp"
#if defined(INK_CTRL_UP_INPUT) && !defined(INK_TINY_DOWN)
#define INK_INPUT_UP
#endif
#if defined(INK_CTRL_FOLD) && defined(INK_NARROW_COMPUTE)
#include "../controller/fold.hpp"
#endif
#elif defined(INK_CTRL_PLANES)
#include "../controller/split.hpp"
#endif
#if defined(INK_STRIPE_PLANES) && defined(INK_WIDE_PIPE) && defined(INK_SHARED_COEFF) && defined(INK_STRIPE_REUSE) && \
    defined(INK_STRIPE_VECTOR)
#define INK_TILED_PRODUCTS
#include "plane.hpp"
#include "products_sfpu.hpp"
#endif

#if defined(INK_CTRL_NORM) && defined(INK_CORRECT_CTRL) && defined(INK_STRIPE_VECTOR) && defined(INK_STRIPE_REUSE) && \
    !defined(INK_TINY_DOWN)
#define INK_PAIR_SFPU
#endif
#if defined(INK_STRIPE_ACT) && defined(INK_TILED_PAIR) && defined(INK_SHARED_COEFF) && defined(INK_STRIPE_REUSE) && \
    defined(INK_STRIPE_VECTOR) && !defined(INK_TINY_DOWN)
#define INK_ACT_SFPU
#endif
#if defined(INK_PAIR_SFPU) || defined(INK_ACT_SFPU)
#include "normalize_sfpu.hpp"
#endif
#ifdef INK_CTRL_SFPU
#include "gate_sfpu.hpp"
#endif
#if defined(INK_CTRL_APPLY) && defined(INK_PAIR_SFPU) && defined(INK_CTRL_STREAM)
#define INK_APPLY_SFPU
#include "apply_sfpu.hpp"
#endif

#if defined(INK_CTRL_FACES) && defined(INK_CORRECT_CTRL) && !defined(INK_TINY_DOWN)
#include "fragments.hpp"
#endif

namespace ink::stripe {
#ifdef INK_LOCAL_CTRL
// CB60 is free before QKV and between the attention TP and expert
// phases. The down stream makes 36 groups of masks and the up stream
// makes 12. Both retire complete rings on 16 and 24 page layouts.
#if defined(INK_NARROW_COMPUTE) || defined(INK_LOCAL_CTRL_PROBE)
constexpr unsigned mask_slots = 3;
#else
constexpr unsigned mask_slots = 2;
#endif
#endif
#if defined(INK_CORRECT_CTRL) && !defined(INK_TILED_PAIR)
#error "Controller corrections require tiled inputs"
#endif
#if defined(TRISC_PACK) && defined(__riscv_vector)
using namespace ink::rv;
constexpr unsigned width = 96;
#if defined(INK_SHARED_COEFF) && (!defined(INK_STRIPE_VECTOR) || !defined(INK_STRIPE_REUSE))
#error "Shared coefficients require vector normalization in the first block"
#endif
#if defined(INK_STRIPE_REUSE) || defined(INK_STRIPE_TRIPLE)
inline void store_sum(float* out, Vec v) {
    unsigned z = 0;
    asm volatile("" : "+r"(z));
    const auto zero = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(z, 1));
    __riscv_vse32_v_f32m1(out, __riscv_vfredusum_vs_f32m4_f32m1(v, zero, lanes), 1);
}
#endif
#ifdef INK_STRIPE_REUSE
static __attribute__((noinline)) void first_rows(uint32_t input, uint32_t dest, unsigned count) {
    // With just the running residual there is no softmax. Each core
    // contributes one squared norm per row in a single 64-byte line.
    for (unsigned r = 0; r < count; ++r) {
        auto x = reinterpret_cast<const float*>(input + 3840 * r);
        auto ss = splat(0);
        for (unsigned j = 0; j < width; j += lanes) {
            auto v = read(x + j);
            ss = madd(v, v, ss);
        }
        store_sum(reinterpret_cast<float*>(dest) + r, ss);
    }
}
#endif
static __attribute__((noinline)) void products(
    uint32_t addr, uint32_t temp, unsigned blocks, bool controlled, unsigned base) {
    auto src = reinterpret_cast<const float*>(addr);
#if defined(INK_STRIPE_REUSE) || defined(INK_STRIPE_TRIPLE)
    auto row = reinterpret_cast<float*>(temp);
#else
    Vec ss = splat(0), dots = splat(0);
#endif
    for (unsigned j = 0; j < blocks + (controlled ? 2 : 0); ++j) {
        unsigned idx = j < blocks ? j : 5 + j - blocks;
        auto a = src + idx * width;
#ifdef INK_SHARED_COEFF
        // Products for all rows finish before weighted overwrites any query.
        auto b = reinterpret_cast<const float*>(base) + (j < blocks ? 7 : 8) * width;
#else
        auto b = src + (j < blocks ? 7 : 8) * width;
#endif
        auto xx = splat(0), xy = splat(0);
#pragma GCC unroll 1
        for (unsigned k = 0; k < width; k += lanes) {
            auto v = read(a + k);
            xx = madd(v, v, xx);
            xy = madd(v, read(b + k), xy);
        }
#if defined(INK_STRIPE_REUSE) || defined(INK_STRIPE_TRIPLE)
        store_sum(row + idx, xx);
        store_sum(row + idx + 8, xy);
#else
        ss = __riscv_vslideup_vx_f32m4(ss, sum(xx), idx, idx + 1);
        dots = __riscv_vslideup_vx_f32m4(dots, sum(xy), idx, idx + 1);
#endif
    }
#if !defined(INK_STRIPE_REUSE) && !defined(INK_STRIPE_TRIPLE)
    // Each participant publishes a single 64-byte line with up to seven pairs.
    auto row = reinterpret_cast<float*>(temp);
    __riscv_vse32_v_f32m4(row, ss, 8);
    __riscv_vse32_v_f32m4(row + 8, dots, 8);
#endif
}
#if defined(INK_STRIPE_PRODUCT_ROWS) && defined(INK_SHARED_COEFF) && defined(INK_STRIPE_REUSE)
#define INK_PAIRED_PRODUCTS
// Two independent RMS and query products. Read each query vector once
// and keep the original order within each 96-channel reduction.
static __attribute__((noinline)) void paired_products(
    uint32_t addr, uint32_t temp, unsigned blocks, bool controlled, unsigned base) {
    auto src = reinterpret_cast<const float*>(addr);
    auto row = reinterpret_cast<float*>(temp);
    for (unsigned j = 0; j < blocks + (controlled ? 2 : 0); ++j) {
        unsigned idx = j < blocks ? j : 5 + j - blocks;
        auto a = src + idx * width;
        auto b = reinterpret_cast<const float*>(base) + (j < blocks ? 7 : 8) * width;
        auto xx = splat(0), xy = splat(0), yy = splat(0), yq = splat(0);
#pragma GCC unroll 1
        for (unsigned k = 0; k < width; k += lanes) {
            auto v = read(a + k);
            auto q = read(b + k);
            auto w = read(a + k + 10 * width);
            xx = madd(v, v, xx);
            xy = madd(v, q, xy);
            yy = madd(w, w, yy);
            yq = madd(w, q, yq);
        }
#ifdef INK_STRIPE_DOT4
        // Finish all four reductions at VL=16. Perform the stores
        // together at VL=1 to avoid six intervening length changes.
        unsigned zero = 0;
        asm volatile("" : "+r"(zero));
        const auto init = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(zero, 1));
        auto x0 = __riscv_vfredusum_vs_f32m4_f32m1(xx, init, lanes);
        auto q0 = __riscv_vfredusum_vs_f32m4_f32m1(xy, init, lanes);
        auto x1 = __riscv_vfredusum_vs_f32m4_f32m1(yy, init, lanes);
        auto q1 = __riscv_vfredusum_vs_f32m4_f32m1(yq, init, lanes);
        asm volatile("" : "+vr"(x0), "+vr"(q0), "+vr"(x1), "+vr"(q1));
        __riscv_vse32_v_f32m1(row + idx, x0, 1);
        __riscv_vse32_v_f32m1(row + idx + 8, q0, 1);
        __riscv_vse32_v_f32m1(row + idx + 16, x1, 1);
        __riscv_vse32_v_f32m1(row + idx + 24, q1, 1);
#else
        store_sum(row + idx, xx);
        store_sum(row + idx + 8, xy);
        store_sum(row + idx + 16, yy);
        store_sum(row + idx + 24, yq);
#endif
    }
}
#endif
static inline Vec combine(uint32_t addr, unsigned count) {
    auto src = reinterpret_cast<const float*>(addr);
    auto a = splat(0), b = splat(0);
#pragma GCC unroll 1
    for (unsigned j = 0; j < 24; j += 2) {
        a = add(a, read(src + j * count * lanes));
        b = add(b, read(src + (j + 1) * count * lanes));
    }
    return add(a, b);
}
#ifdef INK_RNE_PACK
inline vuint16m2_t round_bf16(Vec value) {
    // On finite FP32 inputs an unsigned, ties-to-even narrowing shift
    // by 16 yields the BF16 encoding. The largest finite value can round
    // to infinity, but cannot saturate this integer representation.
    return __riscv_vnclipu_wx_u16m2(__riscv_vreinterpret_v_f32m4_u32m4(value), 16, __RISCV_VXRM_RNE, lanes);
}
inline void save_activation(uint16_t* ptr, Vec v, bool low, bool tile, unsigned correction = 512) {
    auto upper = round_bf16(v);
    __riscv_vse16_v_u16m2(ptr, upper, lanes);
    if (low) {
        auto hi =
            __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(upper, lanes), 16, lanes));
        __riscv_vse16_v_u16m2(ptr + (tile ? correction : width), round_bf16(sub(v, hi)), lanes);
    }
}
#else
inline void save_activation(uint16_t* ptr, Vec v, bool low, bool tile, unsigned correction = 512) {
    bf16_store(ptr, v);
#if defined(INK_MOE_LOW_X) || defined(INK_LOW_QKV) || defined(INK_CORRECT_CTRL)
    if (low) {
        // Row zero is contiguous on the single-user path. Put its
        // residual after 96 BF16 values for a second 192-byte DMA.
        bf16_store(ptr + (tile ? correction : width), sub(v, bf16_load(ptr)));
    }
#endif
}
#endif
#ifdef INK_CORRECT_CTRL
inline void save_pair(uint16_t* out, unsigned z, unsigned j, Vec value) {
#ifdef INK_TINY_DOWN
    // Two 8x16 faces. Rows 0..3 hold high terms, rows 4..7 their corrections.
    save_activation(out + z * 768 + j / 32 * 256 + (j % 32) / 16 * 128, value, true, true, 64);
#else
    save_activation(out + z * 3072 + j / 32 * 1024 + (j % 32) / 16 * 256, value, true, true);
#endif
}
#endif
inline unsigned stripe_bytes(bool low, unsigned stride) {
#if defined(INK_MOE_LOW_X) || defined(INK_LOW_QKV) || defined(INK_CORRECT_CTRL)
    if (low) {
        return 384;
    }
#endif
    return stride * 192;
}
#ifdef INK_HALF_QKV
#include "half_input.hpp"
#endif
#include "rows.hpp"
static __attribute__((noinline)) void mix(
    uint32_t input, uint32_t rows, uint32_t temp, unsigned blocks, bool controlled, unsigned count) {
    auto src = reinterpret_cast<float*>(input);
#ifdef INK_DUAL_COEFF
    if (controlled) {
        auto pair = pair_coefficients(rows, count, blocks);
        for (unsigned z = 0; z < 2; ++z) {
            unsigned base = z ? 5 : 0;
            unsigned n = z ? 2 : blocks;
            auto sq = splat(0);
#ifdef INK_STRIPE_TRIPLE
            for (unsigned j = 0; j < width; j += 3 * lanes) {
                auto a = splat(0), b = splat(0), c = splat(0);
                for (unsigned k = base; k < base + n; ++k) {
                    auto f = lane(pair, k);
                    auto v = src + k * width + j;
                    a = madd(read(v), f, a);
                    b = madd(read(v + lanes), f, b);
                    c = madd(read(v + 2 * lanes), f, c);
                }
                auto out = src + (7 + z) * width + j;
                save(out, a);
                save(out + lanes, b);
                save(out + 2 * lanes, c);
                sq = madd(a, a, sq);
                sq = madd(b, b, sq);
                sq = madd(c, c, sq);
            }
            store_sum(reinterpret_cast<float*>(temp) + z, sq);
#else
            for (unsigned j = 0; j < width; j += lanes) {
                auto y = splat(0);
                for (unsigned k = base; k < base + n; ++k) {
                    y = madd(read(src + k * width + j), lane(pair, k), y);
                }
                save(src + (7 + z) * width + j, y);
                sq = madd(y, y, sq);
            }
            __riscv_vse32_v_f32m4(reinterpret_cast<float*>(temp) + z, sum(sq), 1);
#endif
        }
        return;
    }
#endif
    for (unsigned z = 0; z < (controlled ? 2u : 1u); ++z) {
        asm volatile("" ::: "memory");
        auto total = combine(rows, count);
        auto base = z ? 5u : 0u;
        unsigned n = z ? 2 : blocks;
        auto ss = __riscv_vslidedown_vx_f32m4(total, base, lanes);
        auto dq = __riscv_vslidedown_vx_f32m4(total, base + 8, lanes);
        auto coeff = coefficients(ss, dq, n);
        auto sq = splat(0);
        for (unsigned j = 0; j < width; j += lanes) {
            auto y = splat(0);
            for (unsigned b = 0; b < n; ++b) {
                y = madd(read(src + (base + b) * width + j), lane(coeff, b), y);
            }
            save(src + (7 + z) * width + j, y);
            sq = madd(y, y, sq);
        }
        __riscv_vse32_v_f32m4(reinterpret_cast<float*>(temp) + z, sum(sq), 1);
    }
}
static __attribute__((noinline)) void normalize(
    uint32_t input,
    uint32_t rows,
    uint32_t result,
    bool controlled,
    bool first,
    unsigned count,
    bool tile = false,
    bool low = false,
    [[maybe_unused]] bool half_qkv = false) {
    auto src = reinterpret_cast<const float*>(input);
    auto dst = reinterpret_cast<uint16_t*>(result);
    auto inv = rms_inv(combine(rows, count));
    for (unsigned z = 0; z < (controlled ? 2u : 1u); ++z) {
        auto scale = lane(inv, z);
        for (unsigned j = 0; j < width; j += lanes) {
            auto y = mul(read(src + (first ? 0 : 7 + z) * width + j), scale);
            if (!controlled) {
                y = mul(y, read(src + 9 * width + j));
            }
#ifdef INK_CORRECT_CTRL
            if (controlled) {
                // Separate groups of three tiles for state and message.
                save_pair(dst, z, j, y);
                continue;
            }
#endif
            auto ptr = dst + (tile ? j / 32 * 1024 + (j % 32) / 16 * 256 + z * 512 : z * width + j);
#ifdef INK_HALF_QKV
            if (half_qkv) {
                save_projection(ptr, y, tile);
                continue;
            }
#endif
            save_activation(ptr, y, low, tile);
        }
    }
}
#if defined(INK_STRIPE_WIDE_SUM) && defined(INK_WIDE_PAIR)
#define INK_PAIRED_SUM
// Two rows of a single face are contiguous. The four contributing
// tiles still use (0+1)+(2+3) separately for each high and low half.
inline vfloat32m8_t sum_rows(const float* base) {
    auto a = __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(base, 32), __riscv_vle32_v_f32m8(base + 2048, 32), 32);
    auto b = __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(base + 4096, 32), __riscv_vle32_v_f32m8(base + 6144, 32), 32);
    return __riscv_vfadd_vv_f32m8(a, b, 32);
}
static __attribute__((noinline)) void reduce_two_rows(uint32_t input, uint32_t output) {
    auto src = reinterpret_cast<const float*>(input);
    auto dst = reinterpret_cast<uint16_t*>(output);
#pragma GCC unroll 1
    for (unsigned j = 0; j < 4; ++j) {
        unsigned k = (j / 2) * 1024 + (j % 2) * 256;
        auto value = __riscv_vfadd_vv_f32m8(sum_rows(src + k), sum_rows(src + k + 512), 32);
        save_wide_pair<false>(dst + k, value);
    }
}
#endif
#if defined(INK_CTRL_FACES) && defined(INK_CORRECT_CTRL) && !defined(INK_TINY_DOWN)
static __attribute__((noinline)) void reduce_fragment(uint32_t input, uint32_t output) {
    const auto src = reinterpret_cast<const float*>(input);
    auto dst = reinterpret_cast<uint16_t*>(output);
    constexpr unsigned size = fragment::rows * lanes;
    for (unsigned i = 0; i < size; i += lanes) {
        const auto part = [&](unsigned slot) {
            auto v = read(src + i + slot * size);
            if constexpr (control::down_workers == 16) {
                return add(v, read(src + i + (slot + 8) * size));
            }
            return v;
        };
        const auto a = add(part(0), part(2));
        const auto b = add(part(4), part(6));
        const auto c = add(part(1), part(3));
        const auto d = add(part(5), part(7));
        save_activation(dst + i, add(add(a, b), add(c, d)), true, true, size);
    }
}
#endif
static __attribute__((noinline)) void reduce_low(uint32_t input, uint32_t output) {
    auto src = reinterpret_cast<const float*>(input);
    auto dst = reinterpret_cast<uint16_t*>(output);
    for (unsigned j = 0; j < 4; ++j) {
        unsigned k = (j / 2) * 1024 + (j % 2) * 256;
#ifdef INK_TINY_DOWN
        constexpr unsigned step = 512;
        auto base = src + (j / 2) * 256 + (j % 2) * 128;
        constexpr unsigned correction = 64;
#else
        constexpr unsigned step = 2048;
        auto base = src + k;
        [[maybe_unused]] constexpr unsigned correction = 512;
#endif
        auto a = add(read(base), read(base + step));
        auto b = add(read(base + 2 * step), read(base + 3 * step));
#ifdef INK_CORRECT_CTRL
        auto hi = add(a, b);
        auto c = add(read(base + correction), read(base + step + correction));
        auto d = add(read(base + 2 * step + correction), read(base + 3 * step + correction));
        save_activation(dst + k, add(hi, add(c, d)), true, true);
#else
        bf16_store(dst + k, add(a, b));
#endif
    }
}
#ifdef INK_APPLY_SFPU
static __attribute__((noinline)) void save_gate_rows(uint32_t input, uint32_t up, uint32_t target, bool reuse) {
    auto data = reinterpret_cast<const float*>(up) + 3072;
    auto sums = reinterpret_cast<float*>(target);
#ifdef INK_TILED_PRODUCTS
    constexpr unsigned stride = plane::stride;
#else
    constexpr unsigned stride = 3840;
#endif
    for (unsigned r = 0; r < 16; ++r) {
        if (!reuse) {
            auto dst = reinterpret_cast<float*>(input + r * stride) + 7 * width;
#pragma GCC unroll 6
            for (unsigned j = 0; j < 6; ++j) {
                save(dst + j * lanes, read(data + j / 2 * 1024 + j % 2 * 256 + r * lanes));
            }
        }
        store_sum(sums + r, read(data + 512 + r * lanes));
    }
}
#endif
static __attribute__((noinline)) void apply(uint32_t input, uint32_t up, uint32_t target) {
    auto src = reinterpret_cast<float*>(input);
    auto gates = reinterpret_cast<const float*>(up);
#ifdef INK_CTRL_STREAM
#ifndef INK_CTRL_SFPU
#error "Paired controller application needs activated SFPU gates"
#endif
    // The up matrix contains three forget tiles followed by three
    // gain tiles. The SFPU wrote their activated upper halves. Apply
    // both gates to a stripe and collect its norm before going to L1.
    auto ss = splat(0);
#pragma GCC unroll 1
    for (unsigned j = 0; j < 6; ++j) {
        auto a = gates + j / 2 * 1024 + j % 2 * 256;
        auto ptr = src + 7 * width + j * lanes;
        auto carry = mul(sub(splat(1), read(a)), read(ptr));
        auto y = madd(read(a + 3 * 1024), read(ptr + width), carry);
        save(ptr, y);
        ss = madd(y, y, ss);
    }
#else
    for (unsigned j = 0; j < 12; ++j) {
        unsigned pos = j % 6 * lanes;
        auto addr = gates + (j / 2) * 1024 + (j % 2) * 256;
#ifdef INK_CTRL_SFPU
        auto v = read(addr);
#else
        auto value = read(addr);
#ifdef INK_CORRECT_CTRL
        value = add(value, read(addr + 512));
#endif
#ifdef INK_STRIPE_RATIONAL
        auto v = gate_tanh(value);
#else
        auto v = control::soft_sign(value);
#endif
#endif
        auto y = src + 7 * width + pos;
        if (j < 6) {
            save(y, mul(sub(splat(1), v), read(y)));
        } else {
            save(y, madd(v, read(y + width), read(y)));
        }
    }
    Vec ss = splat(0);
    for (unsigned j = 0; j < width; j += lanes) {
        auto y = read(src + 7 * width + j);
        ss = madd(y, y, ss);
    }
#endif
#ifdef INK_STRIPE_VECTOR
    __riscv_vse32_v_f32m4(reinterpret_cast<float*>(target), sum(ss), 1);
#else
    save(reinterpret_cast<float*>(target), sum(ss));
#endif
}
#endif

#if defined(INK_STRIPE_LINEAR) && defined(INK_NARROW_COMPUTE)
#ifndef INK_PULL_STRIPES
#error "Contiguous stripe delivery requires the single-row pull schedule"
#endif
// CB2 contains 24 complete B1 stripes in [96 high, 96 low] order.
// Move each stripe directly into the active rows of its three CB0 tiles.
static __attribute__((noinline)) void linear_input() {
    DataflowBuffer landing(2), x(0);
    landing.wait_front(72);
    x.reserve_back(72);
    [[maybe_unused]] const auto addr = landing.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto src = reinterpret_cast<const uint16_t*>(addr);
    auto dst = reinterpret_cast<uint16_t*>(x.get_write_ptr() << 4);
    for (unsigned j = 0; j < 24; ++j) {
#pragma GCC unroll 12
        for (unsigned k = 0; k < 12; ++k) {
            auto in = src + j * 192 + k * 16;
            auto out = dst + (3 * j + k % 6 / 2) * 1024 + (k / 6 * 2 + k % 2) * 256;
            __riscv_vse16_v_u16m2(out, __riscv_vle16_v_u16m2(in, 16), 16);
        }
    }
#endif
    x.push_back(72);
    landing.pop_front(72);
}
#endif

#if defined(INK_NARROW_COMPUTE) && defined(INK_MASK_QKV_FACES) && defined(TRISC_PACK) && defined(__riscv_vector)
// One source copy replaces up to 72 gathers. The first 1536 bytes of
// CB7 hold the normalized stripes. The second half of that page is
// available until publication. MLP stripes still begin at byte 4096.
static __attribute__((noinline)) void compact_faces(unsigned address) {
    static_assert(INK_COMPACT_ROWS == 2 || INK_COMPACT_ROWS == 4);
    auto src = reinterpret_cast<const uint16_t*>(address);
    auto dst = reinterpret_cast<uint16_t*>(address + 2048);
#pragma GCC unroll 1
    for (unsigned tile = 0; tile < 3; ++tile) {
#pragma GCC unroll 4
        for (unsigned face = 0; face < 4; ++face) {
#pragma GCC unroll 4
            for (unsigned r = 0; r < INK_COMPACT_ROWS; ++r) {
                const auto input = src + r * 192 + face / 2 * 96 + tile * 32 + face % 2 * 16;
                const auto output = dst + ((tile * 4 + face) * INK_COMPACT_ROWS + r) * 16;
                __riscv_vse16_v_u16m2(output, __riscv_vle16_v_u16m2(input, 16), 16);
            }
        }
    }
}
#endif

inline void pack_mark(unsigned index) {
#if defined(INK_NARROW_COMPUTE) && defined(INK_STRIPE_PROFILE) && defined(INK_STRIPE_CLOCK) && defined(TRISC_PACK)
    // The writer sets word 671 before releasing CB6. Keep 16 more words
    // per stage in the reserved range between the decoder and router marks.
    auto ticks = reinterpret_cast<volatile uint32_t*>(DataflowBuffer(42).get_write_ptr() << 4);
    ticks[ticks[671] + 36 + index] = get_timestamp_32b();
#endif
}

inline void compute(
    unsigned local,
    unsigned blocks,
    bool controlled,
    unsigned count,
    bool tile = false,
    bool low_x = false,
    unsigned result_offset = 0,
    unsigned first_row = 0,
    [[maybe_unused]] bool balanced = false,
    [[maybe_unused]] bool half_qkv = false,
    [[maybe_unused]] bool initialize = true) {
#if defined(INK_LOCAL_CTRL) && defined(INK_CTRL_REUSE)
    // Every down, up and QKV mask writer replaces the same eight rows
    // per tile. Full rotations preserve every zero row in CB60. At the
    // first up projection only the sixteen non-down owners need a fill.
    const bool fill_down = initialize;
    [[maybe_unused]] bool fill_up = initialize && local >= control::down_workers;
#if defined(INK_CTRL_FOLD) && defined(INK_NARROW_COMPUTE)
    // The folded down operands use a different zero pattern. Each
    // owner must clear its up masks before the first up product.
    fill_up |= control::use_folded(count) && local < 8;
#endif
#elif defined(INK_LOCAL_CTRL)
    [[maybe_unused]] constexpr bool fill_down = true, fill_up = true;
#endif
    DataflowBuffer in(6), result(7), scratch(8), x(9), gather(10), up(11), norms(12), tiled(13), low(14), weights(15);
#if defined(INK_STRIPE_PIPE) && defined(INK_NARROW_COMPUTE)
    // Eight 3840-byte rows fill exactly five 6144-byte CB6 pages. The
    // second cumulative wait and address mailbox rendezvous all TRISCs
    // before PACK touches the second half.
    const unsigned early = count == 16 && blocks > 1 ? 8 : 0;
    if (early) {
        in.wait_front(5);
        auto base = in.get_tile_address(0);
        scratch.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_PAIRED_PRODUCTS
        for (unsigned r = 0; r < early; r += 2) {
            paired_products(base + r * 3840, (scratch.get_write_ptr() << 4) + r * 64, blocks, controlled, base);
        }
#else
        for (unsigned r = 0; r < early; ++r) {
            products(base + r * 3840, (scratch.get_write_ptr() << 4) + r * 64, blocks, controlled, base);
        }
#endif
#endif
    }
#else
    constexpr unsigned early = 0;
#endif
    in.wait_front(11);
    auto input = in.get_tile_address(0) + first_row * 3840;
    pack_mark(0);
    if (!early) {
        scratch.reserve_back(1);
    }
#ifdef INK_TILED_PRODUCTS
    const bool planar = plane::active(count, blocks);
    if (planar) {
        tiled_products(blocks, controlled);
    } else
#endif
    {
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_STRIPE_REUSE
        if (blocks == 1 && !controlled) {
            first_rows(input, scratch.get_write_ptr() << 4, count);
        } else
#endif
        {
            unsigned r = early;
#ifdef INK_PAIRED_PRODUCTS
            for (; r + 1 < count; r += 2) {
                paired_products(input + r * 3840, (scratch.get_write_ptr() << 4) + r * 64, blocks, controlled, input);
            }
#endif
            for (; r < count; ++r) {
                products(input + r * 3840, (scratch.get_write_ptr() << 4) + r * 64, blocks, controlled, input);
            }
        }
#endif
    }
    pack_mark(1);
    scratch.push_back(1);
    gather.wait_front(8);
    [[maybe_unused]] auto rows = gather.get_tile_address(0);
    pack_mark(2);
#ifdef INK_PAIR_SFPU
    const bool staged = controlled && count == 16 && blocks > 1;
#endif
    if (blocks > 1) {
#ifdef INK_STRIPE_VECTOR
        if (count > 1) {
            if (local < count) {
                scratch.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
                owner(rows, scratch.get_write_ptr() << 4, blocks, controlled);
#endif
                scratch.push_back(1);
            }
            gather.pop_front(8);
            gather.wait_front(8);
            rows = gather.get_tile_address(0);
        }
#endif
        pack_mark(3);
        scratch.reserve_back(1);
#ifdef INK_PAIR_SFPU
        if (staged) {
            up.reserve_back(6);
        }
#endif
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_STRIPE_VECTOR
        if (count > 1) {
            weighted(input, rows, scratch.get_write_ptr() << 4, blocks, controlled, count);
        } else
#endif
            for (unsigned r = 0; r < count; ++r) {
                mix(input + r * 3840,
                    rows + r * 64,
                    (scratch.get_write_ptr() << 4) + r * 64,
                    blocks,
                    controlled,
                    count);
            }
#endif
#ifdef INK_TILED_PRODUCTS
        if (planar) {
            input = plane::mixed(input, 0);
        }
#endif
        pack_mark(4);
        scratch.push_back(1);
        gather.pop_front(8);
        norms.wait_front(6);
        rows = norms.get_tile_address(0);
    }
    if (controlled) {
#ifdef INK_CORRECT_CTRL
        // CB13 is available because each lane writes the final tile layout.
        constexpr unsigned pages = 6;
        DataflowBuffer& pair = tiled;
#else
        constexpr unsigned pages = 1;
        DataflowBuffer& pair = scratch;
#endif
        pack_mark(5);
        pair.reserve_back(pages);
#ifdef INK_PAIR_SFPU
        if (staged) {
#if defined(TRISC_PACK) && defined(__riscv_vector)
            write_scales(rows, up.get_write_ptr() << 4);
#endif
            up.push_back(6);
            up.wait_front(6);
            normalize_tiled();
            up.pop_front(6);
        } else
#endif
        {
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_TILED_PAIR
            constexpr bool pair_tile = true;
#else
            constexpr bool pair_tile = false;
#endif
#ifdef INK_STRIPE_VECTOR
            if (count > 1) {
                finish_rows(input, rows, pair.get_write_ptr() << 4, true, count, pair_tile);
            } else
#endif
                for (unsigned r = 0; r < count; ++r) {
                    normalize(
                        input + r * 3840,
                        rows + r * 64,
                        (pair.get_write_ptr() << 4) + r * (pair_tile ? 32 : 384),
                        true,
                        false,
                        count,
                        pair_tile);
                }
#endif
        }
        pack_mark(6);
        pair.push_back(pages);
        norms.pop_front(6);
        if (local < control::down_workers) {
#ifdef INK_TINY_DOWN
            reconfig_full_operand<SrcOrder::Reverse>(9, 15);
            pack_reconfig_data_format<true>(52);
#ifdef INK_CTRL_PLANES
            control::split_project<9, 15, 52, 36, 6, INK_CTRL_PLANES>();
#else
            project<9, 15, 52, 36, 6>();
#endif
#elif defined(INK_TILED_PAIR)
            reconfig_data_format<SrcOrder::Reverse>(9, 15);
            pack_reconfig_data_format(16);
#ifdef INK_LOCAL_CTRL
#if defined(INK_CTRL_FOLD) && defined(INK_NARROW_COMPUTE)
            if (control::use_folded(count)) {
                control::folded_projection<9, 15, 60, 16, 36>(count);
            } else
#endif
            {
                reconfig_data_format<SrcOrder::Reverse>(9, 60);
                if constexpr (control::down_workers == 16) {
                    control::local_projection<9, 15, 60, 16, 36, 6, 1, true, true, mask_slots, 8, true>(
                        fill_down, local < 8 ? 0 : 2);
                } else {
                    control::local_projection<9, 15, 60, 16, 36, 6, 1, true, true, mask_slots>(fill_down);
                }
            }
#elif defined(INK_CTRL_PLANES)
            control::split_project<9, 15, 16, 36, 6, INK_CTRL_PLANES>();
#else
            project<9, 15, 16, 36, 6>();
#endif
#else
            x.wait_front(36);
            tiled.reserve_back(36);
            auto src = x.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
            control::stripe(src, tiled.get_write_ptr() << 4, count);
#endif
            tiled.push_back(36);
            x.pop_front(36);
            reconfig_data_format<SrcOrder::Reverse>(13, 15);
            pack_reconfig_data_format(16);
            project<13, 15, 16, 36, 6>();
#endif
        }
#ifdef INK_CTRL_BALANCE
        if (balanced && local >= 8) {
            // The first 36 slots are staging space on the two helpers.
            weights.wait_front(36);
            weights.pop_front(36);
        }
#endif
        gather.wait_front(8);
        auto parts = gather.get_tile_address(0);
        pack_mark(7);
#ifdef INK_INPUT_UP
        // All local or remote consumers have retired the down operand
        // before this gather. CB14 shares CB9 and turns all 36 pages.
        constexpr unsigned low_pages = 36;
#else
        constexpr unsigned low_pages = 2;
#endif
        low.reserve_back(low_pages);
#if defined(INK_CTRL_FACES) && defined(INK_CORRECT_CTRL) && !defined(INK_TINY_DOWN)
        if (count == 16) {
            if (local < fragment::owners) {
                scratch.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
                reduce_fragment(parts, scratch.get_write_ptr() << 4);
#endif
                scratch.push_back(1);
            }
            gather.pop_front(8);
            gather.wait_front(8);
            const auto resolved = gather.get_tile_address(0) + fragment::result;
#if defined(TRISC_PACK) && defined(__riscv_vector)
            // PACK owns CB14 throughout, even on narrower MLP groups.
            auto source = reinterpret_cast<const uint16_t*>(resolved);
            auto dest = reinterpret_cast<uint16_t*>(low.get_write_ptr() << 4);
            for (unsigned i = 0; i < 2048; i += 32) {
                __riscv_vse16_v_u16m4(dest + i, __riscv_vle16_v_u16m4(source + i, 32), 32);
            }
#endif
        } else
#endif
        {
#if defined(TRISC_PACK) && defined(__riscv_vector)
            unsigned r = 0;
#ifdef INK_PAIRED_SUM
            for (; r + 1 < count; r += 2) {
                reduce_two_rows(parts + r * 64, (low.get_write_ptr() << 4) + r * 32);
            }
#endif
            for (; r < count; ++r) {
                reduce_low(parts + r * 64, (low.get_write_ptr() << 4) + r * 32);
            }
#endif
        }
        pack_mark(8);
#if defined(INK_INPUT_UP) && defined(TRISC_PACK) && defined(__riscv_vector)
        control::mask_up_input(low.get_write_ptr() << 4, low.get_write_ptr() << 4, count);
#endif
        low.push_back(low_pages);
        gather.pop_front(8);
        low.wait_front(low_pages);
#ifndef INK_CTRL_PLANES
        weights.wait_front(12);
#endif
#ifdef INK_TINY_DOWN
        reconfig_full_operand<SrcOrder::Reverse>(14, 15);
        pack_reconfig_data_format<true>(11);
#else
        reconfig_data_format<SrcOrder::Reverse>(14, 15);
        pack_reconfig_data_format(11);
#endif
#if defined(INK_LOCAL_CTRL) && !defined(INK_INPUT_UP)
        reconfig_data_format<SrcOrder::Reverse>(14, 60);
        constexpr unsigned gate_weights = 60;
#else
        constexpr unsigned gate_weights = 15;
#endif
        const auto init_gate = [] {
#if defined(INK_LOCAL_CTRL) && defined(INK_CTRL_UP_BLOCK)
            matmul_block_init<true>(14, gate_weights, 0, 1, 1, 8);
#else
            matmul_block_init(14, gate_weights);
#endif
        };
#if !defined(INK_CTRL_SFPU) && !defined(INK_INPUT_UP)
        init_gate();
#endif
        for (unsigned half = 0; half < 2; ++half) {
            up.reserve_back(3);
#if defined(INK_CTRL_SFPU) || defined(INK_INPUT_UP)
            // The compiler can use any of the 32 replay slots for
            // controller_tanh. Matmul depends on slots 16 through 31.
            // Restore that program before projecting the gain columns.
            init_gate();
#endif
            tile_regs_acquire();
#ifdef INK_INPUT_UP
            control::input_up_half<14, 15>(half);
#elif defined(INK_LOCAL_CTRL)
            control::masked_up_half<14, 60, mask_slots>(weights.get_tile_address(half * 6), half, fill_up);
#elif defined(INK_CTRL_PLANES)
            // Six tiles per pass fit the same weight ring as the down
            // stream. Keep all three output columns live until activation.
            for (unsigned pass = 0; pass < INK_CTRL_PLANES; ++pass) {
                weights.wait_front(6);
                for (unsigned t = 0; t < 3; ++t) {
                    for (unsigned k = 0; k < 2; ++k) {
                        matmul_block(14, 15, k, t * 2 + k, t, 0, 1, 1, 1);
                    }
                }
                weights.pop_front(6);
            }
#else
            for (unsigned t = 0; t < 3; ++t) {
                for (unsigned k = 0; k < 2; ++k) {
                    matmul_block(14, 15, k, half * 6 + t * 2 + k, t, 0, 1, 1, 1);
                }
            }
#endif
#ifdef INK_CTRL_SFPU
            binop_with_scalar_tile_init();
            for (unsigned t = 0; t < 3; ++t) {
#ifdef INK_CTRL_SHORT
                if (count <= 4) {
                    controller_tanh_row(t);
                } else
#endif
                    controller_tanh_tile(t);
            }
#endif
#ifdef INK_APPLY_SFPU
            if (staged) {
                if (half) {
                    up.wait_front(3);
                }
                apply_tiled(half);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (unsigned t = 0; t < 3; ++t) {
                pack_tile(t, 11);
            }
            tile_regs_release();
            up.push_back(3);
#ifdef INK_APPLY_SFPU
            if (staged && !half) {
                reconfig_data_format<SrcOrder::Reverse>(14, gate_weights);
            }
#endif
            pack_mark(9 + half);
        }
        low.pop_front(low_pages);
#ifndef INK_CTRL_PLANES
        weights.pop_front(12);
#endif
        up.wait_front(6);
        scratch.reserve_back(1);
        auto gates = up.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_APPLY_SFPU
        if (staged) {
#ifdef INK_ACT_SFPU
            save_gate_rows(input, gates, scratch.get_write_ptr() << 4, tile && low_x);
#else
            save_gate_rows(input, gates, scratch.get_write_ptr() << 4, false);
#endif
        } else
#endif
            for (unsigned r = 0; r < count; ++r) {
#ifdef INK_STRIPE_VECTOR
#ifdef INK_TILED_PRODUCTS
                apply(
                    input + r * (planar ? plane::stride : 3840),
                    gates + r * 64,
                    (scratch.get_write_ptr() << 4) + r * 4);
#else
                apply(input + r * 3840, gates + r * 64, (scratch.get_write_ptr() << 4) + r * 4);
#endif
#else
            apply(input + r * 3840, gates + r * 64, (scratch.get_write_ptr() << 4) + r * 64);
#endif
            }
#endif
        scratch.push_back(1);
        pack_mark(11);
        up.pop_front(6);
        norms.wait_front(6);
        rows = norms.get_tile_address(0);
    }
    pack_mark(12);
    result.reserve_back(3);
#ifdef INK_ACT_SFPU
    if (!half_qkv && count == 16 && tile && low_x && (blocks > 1 || !controlled)) {
        up.reserve_back(6);
#ifdef INK_APPLY_SFPU
        // Pages 3..5 still contain the final FP32 mixture after the
        // output-norm exchange. Put its RMS factors in the first page.
        bool reuse = staged;
#else
        constexpr bool reuse = false;
#endif
#if defined(TRISC_PACK) && defined(__riscv_vector)
        stage_activation(input, rows, up.get_write_ptr() << 4, blocks == 1, reuse);
#endif
        up.push_back(6);
        up.wait_front(6);
        normalize_tiled<true>(result_offset, reuse);
        up.pop_front(6);
    } else
#endif
    {
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_STRIPE_VECTOR
#ifdef INK_STRIPE_REUSE
        if (blocks == 1 && !controlled) {
            finish_rows(
                input, rows, (result.get_write_ptr() << 4) + result_offset, false, count, tile, low_x, true, half_qkv);
        } else
#endif
            if (count > 1 && blocks > 1) {
            finish_rows(
                input, rows, (result.get_write_ptr() << 4) + result_offset, false, count, tile, low_x, false, half_qkv);
        } else
#endif
            for (unsigned r = 0; r < count; ++r) {
                normalize(
                    input + r * 3840,
                    rows + r * 64,
                    ((result.get_write_ptr() << 4) + result_offset) + r * (tile ? 32 : stripe_bytes(low_x, 1)),
                    false,
                    blocks == 1,
                    count,
                    tile,
                    low_x,
                    half_qkv);
            }
#endif
    }
#if defined(INK_NARROW_COMPUTE) && defined(INK_MASK_QKV_FACES) && defined(TRISC_PACK) && defined(__riscv_vector)
    if (result_offset == 0) {
        compact_faces(result.get_write_ptr() << 4);
    }
#endif
    pack_mark(13);
    result.push_back(3);
    if (blocks > 1) {
        norms.pop_front(6);
    } else {
        gather.pop_front(8);
    }
    in.pop_front(11);
}
}  // namespace ink::stripe
