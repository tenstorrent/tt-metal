// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prologue_compute.hpp"
#include "sdpa.hpp"
#ifdef INK_HALF_WO
#include "../kernels/half_pair.hpp"
#endif

#if defined(TRISC_PACK) && defined(__riscv_vector)
namespace ink::attn {

inline void clear_partial(PartialSet& state) {
    for (auto& row : state.h) {
        save(row.maximum, splat(-1.e30f));
        save(row.denominator, splat(0));
        for (unsigned c = 0; c < 128; c += lanes) {
            save(row.y + c, splat(0));
        }
    }
}

inline Vec maximum(Vec x, Vec y) { return __riscv_vfmax_vv_f32m4(x, y, lanes); }

inline Vec row_max(Vec x) {
    auto init = __riscv_vlmul_trunc_v_f32m4_f32m1(x);
    return broadcast(__riscv_vfredmax_vs_f32m4_f32m1(x, init, lanes));
}

inline unsigned offset(unsigned h, unsigned j) { return (j / 32) * 1024 + tile_offset(h, (j / 16) % 2); }

inline unsigned head_index(unsigned h, unsigned j) { return (j / 32) * head_elements + head_offset(h, (j / 16) % 2); }

#if (defined(INK_DENSE_DECODE) && defined(INKLING_FP16_KV) && !defined(INK_PAIRED_ATTN)) || \
    (defined(INK_DENSE_HEADS) && defined(INK_FLOAT_ATTN))
// All keys are visible and outside the relative bank. Max commutes with
// the positive scale. Keep the dot products untouched, avoiding one 128x3
// writeback and repeated per-face endpoint and bias tests.
inline void unmasked_heads(PartialSet& state, const float* logits, uint16_t* prob, bool fresh) {
    for (unsigned h = 0; h < 3; ++h) {
        auto& row = state.h[h];
        auto a = read(logits + head_index(h, 0));
        auto b = read(logits + head_index(h, 16));
#pragma GCC unroll 3
        for (unsigned j = 32; j < 128; j += 32) {
            a = maximum(a, read(logits + head_index(h, j)));
            b = maximum(b, read(logits + head_index(h, j + 16)));
        }
        auto m = mul(row_max(maximum(a, b)), splat(qk_scale));
        if (!fresh) {
            const auto previous = read(row.maximum);
            m = maximum(previous, m);
            save(state.rescale[h], attention_exp(sub(previous, m)));
        }
        save(row.maximum, m);
        Vec den = splat(0);
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            const auto idx = head_index(h, j);
            auto p = attention_exp(sub(mul(read(logits + idx), splat(qk_scale)), m));
            store_probability(prob + idx, p);
            den = add(den, p);
        }
        unsigned bits = 0;
        asm volatile("" : "+r"(bits));
        auto zero = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(bits, 1));
        auto mass = broadcast(__riscv_vfredusum_vs_f32m4_f32m1(den, zero, lanes));
        if (!fresh) {
            mass = madd(read(row.denominator), read(state.rescale[h]), mass);
        }
        save(row.denominator, mass);
    }
}
#endif

// One group of three query heads. Four QK tiles followed by four bias tiles
// if the page overlaps the learned relative extent.
inline void probabilities(
    PartialSet& state,
    float* logits,
    uint16_t* prob,
    unsigned begin,
    unsigned end,
    bool relative,
    unsigned first_head,
    unsigned end_head,
    bool fresh) {
#if (defined(INK_DENSE_DECODE) && defined(INKLING_FP16_KV) && !defined(INK_PAIRED_ATTN)) || \
    (defined(INK_DENSE_HEADS) && defined(INK_FLOAT_ATTN))
    if (!relative && begin == 0 && end == 128 && first_head == 0 && end_head == 3) {
        unmasked_heads(state, logits, prob, fresh);
        return;
    }
#endif
    for (unsigned h = first_head; h < end_head; ++h) {
        Partial& row = state.h[h];
        auto max_score = fresh ? splat(-1.e30f) : read(row.maximum);
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            unsigned idx = head_index(h, j);
            auto score = mul(read(logits + idx), splat(qk_scale));
            if (relative) {
                score = add(score, read(logits + 4 * head_elements + idx));
            }
            if (j < begin || j + lanes > end) {
                auto keys = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(lanes), j, lanes);
                auto inside = __riscv_vmsltu_vx_u32m4_b8(__riscv_vsub_vx_u32m4(keys, begin, lanes), end - begin, lanes);
                score = __riscv_vmerge_vvm_f32m4(splat(-1.e30f), score, inside, lanes);
            }
            save(logits + idx, score);
            max_score = maximum(max_score, score);
        }
        auto m = row_max(max_score);
        if (!fresh) {
            save(state.rescale[h], attention_exp(sub(read(row.maximum), m)));
        }
        save(row.maximum, m);
        Vec den = splat(0);
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            unsigned idx = head_index(h, j);
            auto p = attention_exp(sub(read(logits + idx), m));
            store_page_probability(prob + idx, p, j, begin, end);
            den = add(den, p);
        }
#ifdef INK_PAIRED_ATTN
        unsigned bits = 0;
        asm volatile("" : "+r"(bits));
        auto zero = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(bits, 1));
        auto mass = broadcast(__riscv_vfredusum_vs_f32m4_f32m1(den, zero, lanes));
#else
        auto mass = sum(den);
#endif
        if (!fresh) {
            mass = madd(read(row.denominator), read(state.rescale[h]), mass);
        }
        save(row.denominator, mass);
    }
}

inline void accumulate(PartialSet& state, const float* current, unsigned first_head, unsigned end_head, bool fresh) {
    for (unsigned h = first_head; h < end_head; ++h) {
        auto factor = fresh ? splat(0) : read(state.rescale[h]);
        for (unsigned j = 0; j < 128; j += lanes) {
            auto y = state.h[h].y + j;
            auto v = read(current + head_index(h, j));
            if (!fresh) {
                v = madd(read(y), factor, v);
            }
            save(y, v);
        }
    }
}

// For decode the lower two faces are free. The wide path instead uses
// another four output tiles because it already fills all 32 rows.
#ifdef INK_FLOAT_ATTN
inline Vec reconstruct_gate(Vec high, const uint16_t* low) {
    auto bottom = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(low, lanes), lanes);
    auto bits = __riscv_vor_vv_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(high), bottom, lanes);
    return __riscv_vreinterpret_v_u32m4_f32m4(bits);
}
#endif
inline void store_context(uint16_t* dst, Vec y, unsigned low_offset) {
#ifdef INK_HALF_WO
    // |V| <= sqrt(128). Sigmoid gating and convex combination
    // cannot increase the bound. Use the extra exponent range here.
    rv::store_pair<11, 18, 4>(dst, y, low_offset);
#elif defined(INK_CONTEXT_RNE)
    auto high = __riscv_vnclipu_wx_u16m2(__riscv_vreinterpret_v_f32m4_u32m4(y), 16, __RISCV_VXRM_RNE, lanes);
    __riscv_vse16_v_u16m2(dst, high, lanes);
#ifdef INKLING_LOW_WO
    auto bits = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(high, lanes), 16, lanes);
    auto low = sub(y, __riscv_vreinterpret_v_u32m4_f32m4(bits));
    __riscv_vse16_v_u16m2(
        dst + low_offset,
        __riscv_vnclipu_wx_u16m2(__riscv_vreinterpret_v_f32m4_u32m4(low), 16, __RISCV_VXRM_RNE, lanes),
        lanes);
#endif
#else
    bf16_store(dst, y);
#ifdef INKLING_LOW_WO
    bf16_store(dst + low_offset, sub(y, bf16_load(dst)));
#endif
#endif
}
inline void clear_context(uint16_t* dst) {
    auto zero = __riscv_vmv_v_x_u16m2(0, lanes);
    __riscv_vse16_v_u16m2(dst, zero, lanes);
#ifdef INKLING_LOW_WO
    __riscv_vse16_v_u16m2(dst + 512, zero, lanes);
#endif
}

inline void pad_context(uint16_t* out, unsigned batch) {
    // Zero unused rows before they enter the output GEMM.
#ifdef INKLING_LOW_WO
    constexpr unsigned end_row = 16;
#else
    constexpr unsigned end_row = 32;
#endif
    for (unsigned u = batch; u < end_row; ++u) {
        for (unsigned j = 0; j < 128; j += lanes) {
            clear_context(out + offset(u, j));
        }
    }
}

inline void combine(
    Combination& input, uint16_t* out, unsigned head, unsigned batch, unsigned first = 0, bool full = false) {
#ifdef INKLING_FIXED_SPLITS
    unsigned end = first + 1;
#else
    unsigned end = batch;
#endif
    for (unsigned u = first; u < end; ++u) {
        if (input.positions[u] == UINT32_MAX) {
            for (unsigned j = 0; j < 128; j += lanes) {
                clear_context(out + offset(u, j));
            }
            continue;
        }
#ifdef INKLING_FIXED_SPLITS
        unsigned splits = active_splits(input.positions[u], full);
        Partial* rows = input.parts;
#else
        unsigned splits = 32 / batch;
        Partial* rows = input.parts + u * splits;
#endif
        auto sink = lane(read(input.sinks[u]), head);
        auto m = sink;
        for (unsigned i = 0; i < splits; ++i) {
            m = maximum(m, read(rows[i].maximum));
        }
        // The sink has unit mass before exponentiation and a zero value. Count it once.
        auto denominator = attention_exp(sub(sink, m));
#if defined(INKLING_FAST_DECODE) && defined(INKLING_FIXED_SPLITS)
        // Vectorize expensive exponentials across stripes but retain each
        // ordered FMA in the denominator and output reductions.
        for (unsigned i = 0; i < splits; ++i) {
            input.levels[i] = rows[i].maximum[0];
        }
        for (unsigned i = splits; i % lanes; ++i) {
            input.levels[i] = 0;
        }
        for (unsigned i = 0; i < splits; i += lanes) {
            save(input.levels + i, attention_exp(sub(read(input.levels + i), m)));
        }
        for (unsigned j = 0; j < splits; ++j) {
            uint32_t bits = __builtin_bit_cast(uint32_t, input.levels[j]);
            auto factor = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(bits, lanes));
            denominator = madd(read(rows[j].denominator), factor, denominator);
            save(rows[j].maximum, factor);
        }
#else
        for (unsigned i = 0; i < splits; ++i) {
            auto factor = attention_exp(sub(read(rows[i].maximum), m));
            denominator = madd(read(rows[i].denominator), factor, denominator);
            save(rows[i].maximum, factor);
        }
#endif
        auto inv = context_inverse(denominator);
#ifdef INK_COMBINE_FOUR
        // These four independent folds see the same pages in the same order.
        // Keep their common scale live until all four FMAs have issued.
        for (unsigned j = 0; j < 128; j += 4 * lanes) {
            auto a = splat(0), b = splat(0), c = splat(0), d = splat(0);
#pragma GCC unroll 1
            for (unsigned i = 0; i < splits; ++i) {
                auto factor = read(rows[i].maximum);
                auto v = rows[i].y + j;
                a = madd(read(v), factor, a);
                b = madd(read(v + lanes), factor, b);
                c = madd(read(v + 2 * lanes), factor, c);
                d = madd(read(v + 3 * lanes), factor, d);
            }
            auto finish = [&](Vec value, unsigned k) {
                auto g = bf16_load(input.gates[u] + k);
#ifdef INK_FLOAT_ATTN
                g = reconstruct_gate(g, input.low_gate[u % gate_slots] + k);
#elif defined(INKLING_LOW_GATE)
                g = add(g, bf16_load(input.low_gate[u % gate_slots] + k));
#endif
                store_context(out + offset(u, k), mul(mul(value, inv), g), 512);
            };
            finish(a, j);
            finish(b, j + lanes);
            finish(c, j + 2 * lanes);
            finish(d, j + 3 * lanes);
        }
#else
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            Vec acc = splat(0);
            for (unsigned i = 0; i < splits; ++i) {
                acc = madd(read(rows[i].y + j), read(rows[i].maximum), acc);
            }
            auto g = bf16_load(input.gates[u] + j);
#ifdef INK_FLOAT_ATTN
            g = reconstruct_gate(g, input.low_gate[u % gate_slots] + j);
#elif defined(INKLING_LOW_GATE)
            g = add(g, bf16_load(input.low_gate[u % gate_slots] + j));
#endif
            store_context(out + offset(u, j), mul(mul(acc, inv), g), 512);
        }
#endif
    }
    if (end != batch) {
        return;
    }
#if !defined(INK_EARLY_PAD) || !defined(INKLING_TEAM_REDUCE)
    pad_context(out, batch);
#endif
}
}  // namespace ink::attn
#endif
