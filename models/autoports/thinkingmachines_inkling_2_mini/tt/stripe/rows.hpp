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

static __attribute__((noinline)) void weighted(
    uint32_t input, uint32_t rows, uint32_t temp, unsigned blocks, bool controlled, unsigned count) {
    auto dst = reinterpret_cast<float*>(temp);
    for (unsigned z = 0; z < (controlled ? 2u : 1u); ++z) {
        auto n = z ? 2 : blocks;
        for (unsigned r = 0; r < count; ++r) {
            auto src = reinterpret_cast<float*>(input + 3840 * r);
            auto weight = read(reinterpret_cast<const float*>(rows + 2048 + 64 * r));
            auto sq = splat(0);
#ifdef INK_STRIPE_REUSE
            // Keep each coefficient live for three independent FMAs.
            // Preserve the order of the sum of squares over channels.
            for (unsigned j = 0; j < width; j += 3 * lanes) {
                auto a = splat(0), b = splat(0), c = splat(0);
                for (unsigned k = 0; k < n; ++k) {
                    auto v = src + ((z ? 5 : 0) + k) * width + j;
                    auto f = lane(weight, (z ? 8 : 0) + k);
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

static __attribute__((noinline)) void finish_rows(
    uint32_t input,
    uint32_t rows,
    uint32_t result,
    bool controlled,
    unsigned count,
    bool tile,
    bool low = false,
    bool first = false) {
    auto stride = controlled ? 2u : 1u;
    for (unsigned z = 0; z < stride; ++z) {
        auto inv = rms_inv(combine(rows + 64 * z, stride));
        for (unsigned r = 0; r < count; ++r) {
            auto src = reinterpret_cast<const float*>(input + 3840 * r);
            auto out = reinterpret_cast<uint16_t*>(result + r * (tile ? 32 : stripe_bytes(low, stride)));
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
                    save_activation(out + z * 3072 + j / 32 * 1024 + j % 32 / 16 * 256, y, true, true);
                    continue;
                }
#endif
                save_activation(
                    out + (tile ? j / 32 * 1024 + (j % 32) / 16 * 256 + z * 512 : z * width + j), y, low, tile);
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
