// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included by compute.hpp inside ink::stripe. A single owner computes
// the softmax for each row. Two disjoint parts of CB10 hold the input
// reduction and the coefficient broadcast.
#ifdef INK_DUAL_COEFF
// Current blocks occupy lanes 0..4 and the previous pass lanes 5..6.
// Both softmaxes keep their own reduction order. The RMS, exp and
// reciprocal refinements run once on both groups of lanes.
inline Vec max_block(Vec scores, unsigned n) {
    auto init = __riscv_vlmul_trunc_v_f32m4_f32m1(scores);
    return broadcast(__riscv_vfredmax_vs_f32m4_f32m1(scores, init, n));
}
inline Vec previous(Vec values) { return __riscv_vslidedown_vx_f32m4(values, 5, lanes); }
inline Vec join_blocks(Vec active, Vec prior) { return __riscv_vslideup_vx_f32m4(active, prior, 5, lanes); }
inline __attribute__((always_inline)) Vec pair_coefficients(uint32_t rows, unsigned count, unsigned blocks) {
    auto total = combine(rows, count);
    auto inv = rms_inv(total);
    auto dots = __riscv_vslidedown_vx_f32m4(total, 8, lanes);
    auto scores = mul(mul(dots, inv), splat(1.f / 48));
    auto maxes = join_blocks(max_block(scores, blocks), max_block(previous(scores), 2));
    auto values = exp_negative(sub(scores, maxes));
    auto mass = join_blocks(sum(values, blocks), sum(previous(values), 2));
    return mul(mul(values, reciprocal(mass)), inv);
}
#endif

#ifdef INK_STRIPE_VECTOR
static __attribute__((noinline)) void owner(uint32_t partial, uint32_t dst, unsigned blocks, bool controlled) {
#ifdef INK_DUAL_COEFF
    if (controlled) {
        auto pair = pair_coefficients(partial, 1, blocks);
        __riscv_vse32_v_f32m4(reinterpret_cast<float*>(dst), pair, blocks);
        __riscv_vse32_v_f32m4(reinterpret_cast<float*>(dst) + 8, previous(pair), 2);
        return;
    }
#endif
    auto v = combine(partial, 1);
    auto dot = __riscv_vslidedown_vx_f32m4(v, 8, lanes);
    auto weight = coefficients(v, dot, blocks);
    __riscv_vse32_v_f32m4(reinterpret_cast<float*>(dst), weight, blocks);
    if (controlled) {
        // Reload after exp to avoid spilling a vector on the RISC stack.
        asm volatile("" ::: "memory");
        v = combine(partial, 1);
        auto prior =
            coefficients(__riscv_vslidedown_vx_f32m4(v, 5, lanes), __riscv_vslidedown_vx_f32m4(v, 13, lanes), 2);
        __riscv_vse32_v_f32m4(reinterpret_cast<float*>(dst) + 8, prior, 2);
    }
}

#ifdef INK_ACT_SFPU
static __attribute__((noinline)) void stage_activation(
    uint32_t input, uint32_t rows, uint32_t stage, bool first, bool reuse) {
    // Input tiles occupy DST0..2. Put the shared channel multipliers in
    // their lower faces. DST3 supplies the per-row RMS factors.
    auto src = reinterpret_cast<const float*>(input);
    auto dst = reinterpret_cast<float*>(stage);
#ifdef INK_TILED_PRODUCTS
    const unsigned stride = first ? 10 * width : 3 * width;
#else
    constexpr unsigned stride = 10 * width;
#endif
    auto factors = dst + (reuse ? 0 : 3072);
    if (reuse) {
        dst += 3072;
    }
    auto inv = rms_inv(combine(rows, 1));
#pragma GCC unroll 1
    for (unsigned r = 0; r < 16; ++r) {
        auto scale = lane(inv, r);
        save(factors + r * 16, scale);
        save(factors + r * 16 + 256, scale);
    }
    for (unsigned j = 0; j < 6; ++j) {
        auto gamma = read(src + 9 * width + j * lanes);
        auto tile = dst + j / 2 * 1024 + j % 2 * 256;
#pragma GCC unroll 2
        for (unsigned r = 0; r < 16; ++r) {
            if (!reuse) {
                auto x = read(src + r * stride + (first ? 0 : 7 * width) + j * lanes);
                save(tile + r * 16, x);
            }
            save(tile + r * 16 + 512, gamma);
        }
    }
}
#endif

#ifdef INK_PAIR_SFPU
// The bottom two faces of each third tile hold one inverse RMS per row.
// DST can read it in place before replacing it with the third correction.
static __attribute__((noinline)) void write_scales(uint32_t rows, uint32_t stage) {
    for (unsigned z = 0; z < 2; ++z) {
        auto inv = rms_inv(combine(rows + 64 * z, 2));
        auto ptr = reinterpret_cast<float*>(stage) + z * 3072 + 2 * 1024 + 512;
#pragma GCC unroll 1
        for (unsigned r = 0; r < 16; ++r) {
            auto v = lane(inv, r);
            save(ptr + 16 * r, v);
            save(ptr + 16 * r + 256, v);
        }
    }
}
#endif

static __attribute__((noinline)) void weighted(
    uint32_t input, uint32_t rows, uint32_t temp, unsigned blocks, bool controlled, unsigned count) {
#ifdef INK_PAIR_SFPU
    const auto stage = controlled && count == 16 ? DataflowBuffer(11).get_write_ptr() << 4 : 0;
#endif
    auto dst = reinterpret_cast<float*>(temp);
    for (unsigned z = 0; z < (controlled ? 2u : 1u); ++z) {
        auto n = z ? 2 : blocks;
        for (unsigned r = 0; r < count; ++r) {
#ifdef INK_TILED_PRODUCTS
            auto src = reinterpret_cast<float*>(count == 16 ? plane::mixed(input, r) : input + 3840 * r);
#else
            auto src = reinterpret_cast<float*>(input + 3840 * r);
#endif
            auto weight = read(reinterpret_cast<const float*>(rows + 2048 + 64 * r));
            auto sq = splat(0);
#ifdef INK_STRIPE_REUSE
            // Keep each coefficient live for three independent FMAs.
            // Preserve the order of the sum of squares over channels.
            for (unsigned j = 0; j < width; j += 3 * lanes) {
                auto a = splat(0), b = splat(0), c = splat(0);
                for (unsigned k = 0; k < n; ++k) {
#ifdef INK_TILED_PRODUCTS
                    auto index = (z ? 5 : 0) + k;
                    auto v = count == 16 ? reinterpret_cast<float*>(input + plane::state(index, r, j / 16))
                                         : src + index * width + j;
                    auto step = count == 16 ? 256u : lanes;
                    auto f = lane(weight, (z ? 8 : 0) + k);
                    a = madd(read(v), f, a);
                    b = madd(read(v + step), f, b);
                    c = madd(read(v + 2 * step), f, c);
#else
                    auto v = src + ((z ? 5 : 0) + k) * width + j;
                    auto f = lane(weight, (z ? 8 : 0) + k);
                    a = madd(read(v), f, a);
                    b = madd(read(v + lanes), f, b);
                    c = madd(read(v + 2 * lanes), f, c);
#endif
                }
#ifdef INK_APPLY_SFPU
                if (!stage)
#endif
                {
                    auto out = src + (7 + z) * width + j;
                    save(out, a);
                    save(out + lanes, b);
                    save(out + 2 * lanes, c);
                }
#ifdef INK_PAIR_SFPU
                if (stage) {
                    // The six idle up-projection pages form two 16x96 tilesets.
                    auto tile = reinterpret_cast<float*>(stage) + z * 3072 + r * 16;
                    save(tile + (j ? 1280 : 0), a);
                    save(tile + (j ? 2048 : 256), b);
                    save(tile + (j ? 2304 : 1024), c);
                }
#endif
                sq = madd(a, a, sq);
                sq = madd(b, b, sq);
                sq = madd(c, c, sq);
            }
            store_sum(dst + z * lanes + r, sq);
#else
            for (unsigned j = 0; j < width; j += lanes) {
                auto y = splat(0);
                for (unsigned b = 0; b < n; ++b) {
                    auto v = read(src + ((z ? 5 : 0) + b) * width + j);
                    y = madd(v, lane(weight, (z ? 8 : 0) + b), y);
                }
                save(src + (7 + z) * width + j, y);
                sq = madd(y, y, sq);
            }
            __riscv_vse32_v_f32m4(dst + z * lanes + r, sum(sq), 1);
#endif
        }
    }
}

#if (defined(INK_STRIPE_WIDE_RNE) || defined(INK_STRIPE_WIDE_SUM)) && defined(INK_RNE_PACK) && \
    defined(INK_CORRECT_CTRL) && !defined(INK_TINY_DOWN)
#define INK_WIDE_PAIR
// A pair of faces from one row or two rows from one face. Both use
// exactly the same rounding steps, with different store addresses.
template <bool Split, unsigned Residual = 512>
inline void save_wide_pair(uint16_t* dst, vfloat32m8_t value) {
    auto high = __riscv_vnclipu_wx_u16m4(__riscv_vreinterpret_v_f32m8_u32m8(value), 16, __RISCV_VXRM_RNE, 32);
    const auto rounded =
        __riscv_vreinterpret_v_u32m8_f32m8(__riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(high, 32), 16, 32));
    const auto residual = __riscv_vfsub_vv_f32m8(value, rounded, 32);
    auto low = __riscv_vnclipu_wx_u16m4(__riscv_vreinterpret_v_f32m8_u32m8(residual), 16, __RISCV_VXRM_RNE, 32);
    if constexpr (Split) {
        // Finish both roundings before switching to 16-lane stores.
        asm volatile("" : "+vr"(high), "+vr"(low));
        __riscv_vse16_v_u16m2(dst, __riscv_vget_v_u16m4_u16m2(high, 0), 16);
        __riscv_vse16_v_u16m2(dst + 256, __riscv_vget_v_u16m4_u16m2(high, 1), 16);
        __riscv_vse16_v_u16m2(dst + 512, __riscv_vget_v_u16m4_u16m2(low, 0), 16);
        __riscv_vse16_v_u16m2(dst + 768, __riscv_vget_v_u16m4_u16m2(low, 1), 16);
    } else {
        __riscv_vse16_v_u16m4(dst, high, 32);
        __riscv_vse16_v_u16m4(dst + Residual, low, 32);
    }
}
#endif

static __attribute__((noinline)) void finish_rows(
    uint32_t input,
    uint32_t rows,
    uint32_t result,
    bool controlled,
    unsigned count,
    bool tile,
    bool low = false,
    bool first = false,
    [[maybe_unused]] bool half_qkv = false) {
    auto stride = controlled ? 2u : 1u;
    for (unsigned z = 0; z < stride; ++z) {
        auto inv = rms_inv(combine(rows + 64 * z, stride));
        for (unsigned r = 0; r < count; ++r) {
#ifdef INK_TILED_PRODUCTS
            auto src = reinterpret_cast<const float*>(input + (!first && count == 16 ? plane::stride : 3840) * r);
#else
            auto src = reinterpret_cast<const float*>(input + 3840 * r);
#endif
            auto out = reinterpret_cast<uint16_t*>(result + r * (tile ? 32 : stripe_bytes(low, stride)));
#if defined(INK_WIDE_PAIR) && defined(INK_STRIPE_WIDE_RNE) && defined(INK_SHARED_COEFF)
            if (!half_qkv && (controlled ? tile : low)) {
                auto one = __riscv_vslidedown_vx_f32m4(inv, r, lanes);
                auto bits = __riscv_vmv_x_s_u32m4_u32(__riscv_vreinterpret_v_f32m4_u32m4(one));
#pragma GCC unroll 1
                for (unsigned j = 0; j < width; j += 32) {
                    // Rebuild the scalar scale for every tile. Keeping the
                    // expanded scale live can spill an LMUL8 register.
                    asm volatile("" : "+r"(bits));
                    auto scale32 = __riscv_vreinterpret_v_u32m8_f32m8(__riscv_vmv_v_x_u32m8(bits, 32));
                    auto x = __riscv_vle32_v_f32m8(src + (first ? 0 : 7 + z) * width + j, 32);
                    auto y = __riscv_vfmul_vv_f32m8(x, scale32, 32);
                    if (!controlled) {
                        auto w = __riscv_vle32_v_f32m8(reinterpret_cast<const float*>(input) + 9 * width + j, 32);
                        y = __riscv_vfmul_vv_f32m8(y, w, 32);
                    }
                    if (tile) {
                        save_wide_pair<true>(out + z * 3072 + j / 32 * 1024, y);
                    } else {
                        // Wide MLP writes a contiguous stripe per term.
                        save_wide_pair<false, width>(out + j, y);
                    }
                }
                continue;
            }
#endif
            auto scale = lane(inv, r);
            for (unsigned j = 0; j < width; j += lanes) {
                auto y = mul(read(src + (first ? 0 : 7 + z) * width + j), scale);
                if (!controlled) {
#ifdef INK_SHARED_COEFF
                    y = mul(y, read(reinterpret_cast<const float*>(input) + 9 * width + j));
#else
                    y = mul(y, read(src + 9 * width + j));
#endif
                }
#ifdef INK_CORRECT_CTRL
                if (controlled) {
                    save_pair(out, z, j, y);
                    continue;
                }
#endif
                auto ptr = out + (tile ? j / 32 * 1024 + (j % 32) / 16 * 256 + z * 512 : z * width + j);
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
}
#endif

#ifdef INK_STRIPE_RATIONAL
inline Vec gate_tanh(Vec x) {
    auto u = __riscv_vfmin_vv_f32m4(__riscv_vfabs_v_f32m4(x, lanes), splat(8.5f), lanes);
    auto t = mul(u, u);
    auto p = madd(t, splat(1.4097247624454587e-08f), splat(2.1120236577313374e-05f));
    p = madd(t, p, splat(0.0035257419973683236f));
    p = madd(t, p, splat(0.13406141983129874f));
    p = madd(t, p, splat(0.9999999455052736f));
    auto q = madd(t, splat(8.072834938007485e-07f), splat(0.0003335561452293039f));
    q = madd(t, q, splat(0.025990844821325593f));
    q = madd(t, q, splat(0.46739453362641f));
    q = madd(t, q, splat(1.0f));
    auto y = mul(mul(u, p), reciprocal(q));
    return __riscv_vfsgnj_vv_f32m4(y, x, lanes);
}
#endif
