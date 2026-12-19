// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "softmax.hpp"
#include "wide_vector.hpp"
#include "meter.hpp"

namespace ink::attn::wide {
// Compact state for 32 independent rows, each with the same 32 logical page
// stripes as solo decode. Peaks and denominators are scalar FP32 bit patterns.
struct alignas(64) Ordered {
#if defined(INKLING_SFPU_ACCUM) || defined(INK_STORE_PLANES)
    float y[32][4096];
#else
    float y[32][32][128];
#endif
    uint32_t peak[32][32];
    uint32_t mass[32][32];
    uint32_t scale[32];
    float bias_row[160];
#ifdef INKLING_DENSE_PAGES
    uint32_t prev[32], next[32], old_mass[32], new_mass[32];
#endif
    uint16_t gates[128];
#ifdef INKLING_LOW_GATE
    uint16_t low_gate[128];
#endif
};
constexpr unsigned ordered_pages = 131;
static_assert(sizeof(Ordered) <= ordered_pages * 4096);

#ifdef INKLING_DENSE_PAGES
inline bool dense(const Parameters& p, const QueryTask& t, unsigned page) {
    unsigned first = p.start + t.offset;
#ifdef INKLING_SFPU_SHIFT
    // Once the query is 9 pages ahead, every key is outside the
    // relative bank even at the earliest offset in its query page.
    constexpr unsigned minimum = 9;
#else
    constexpr unsigned minimum = 32;
#endif
    return p.full && t.rows == 32 && first % 128 <= 96 && first / 128 >= page + minimum;
}

#endif
#if defined(TRISC_PACK) && defined(__riscv_vector)
inline float* ordered_vector(Ordered& state, unsigned i, unsigned s, unsigned j) {
#if defined(INKLING_SFPU_ACCUM) || defined(INK_STORE_PLANES)
    return state.y[s] + offset(i, j);
#else
    return state.y[i][s] + j;
#endif
}
inline Vec expand_bits(uint32_t x) { return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(x, lanes)); }
inline uint32_t scalar_bits(Vec x) { return __riscv_vmv_x_s_u32m4_u32(__riscv_vreinterpret_v_f32m4_u32m4(x)); }
#ifdef INKLING_DENSE_PAGES
// Only all-visible, bias-free pages with one shared stripe index. Max commutes
// with a positive finite scale. Scale each score just once, at exponentiation.
inline unsigned face(unsigned j) { return ((j & 1) << 8) + ((j >> 1) << 10); }
template <bool Packed>
inline uint32_t finish_row(uint16_t* dst, const float* x, [[maybe_unused]] Vec m) {
    auto sum_p = splat(0);
#pragma GCC unroll 1
    for (unsigned j = 0; j < 8; ++j) {
        unsigned offset = face(j);
        Vec pr;
        if constexpr (Packed) {
            pr = read(x + offset);
        } else {
            auto score = mul(read(x + offset), splat(qk_scale));
            pr = attention_exp(sub(score, m));
        }
        store_probability(dst + offset, pr);
        sum_p = add(sum_p, pr);
    }
    return scalar_bits(query_sum(sum_p));
}
inline void rescale_dense(Ordered& state, unsigned s) {
    // Compute page rescaling in vectors, retaining each FP32 FMA's order.
    for (unsigned i = 0; i < 32; i += lanes) {
        auto load = [](uint32_t* p) { return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vle32_v_u32m4(p, lanes)); };
        auto store = [](uint32_t* p, Vec v) { __riscv_vse32_v_u32m4(p, __riscv_vreinterpret_v_f32m4_u32m4(v), lanes); };
        auto factor = attention_exp(sub(load(state.prev + i), load(state.next + i)));
        store(state.scale + i, factor);
        store(state.new_mass + i, madd(load(state.old_mass + i), factor, load(state.new_mass + i)));
    }
    for (unsigned i = 0; i < 32; ++i) {
#ifdef INK_QUERY_MASS
        state.mass[s][i] = state.new_mass[i];
#else
        state.mass[i][s] = state.new_mass[i];
#endif
    }
}
__attribute__((noinline)) inline void dense_probabilities(
    Ordered& state, float* logits, [[maybe_unused]] uint16_t* prob, unsigned distance) {
    unsigned s = distance % 32;
#ifdef INKLING_SFPU_SHIFT
    bool fresh = distance < 32;
#else
    constexpr bool fresh = false;
#endif
    for (unsigned i = 0; i < 32; ++i) {
        unsigned base = tile_offset(i, 0);
        auto x = logits + base;
        [[maybe_unused]] auto dst = prob + base;
        auto a = read(x);
        auto b = read(x + face(1));
#pragma GCC unroll 3
        for (unsigned j = 2; j < 8; j += 2) {
            a = maximum(a, read(x + face(j)));
            b = maximum(b, read(x + face(j + 1)));
        }
        auto previous = fresh ? splat(-1.e30f) : expand_bits(state.peak[i][s]);
        auto top = mul(row_max(maximum(a, b)), splat(qk_scale));
        auto m = maximum(previous, top);
        state.prev[i] = fresh ? scalar_bits(previous) : state.peak[i][s];
        state.next[i] = scalar_bits(m);
        state.old_mass[i] = fresh ? 0 : state.mass[i][s];
        state.peak[i][s] = state.next[i];
#if defined(INKLING_SFPU_EXP) || defined(INK_FLOAT_EXP8)
#ifndef INKLING_SFPU_SHIFT
#pragma GCC unroll 8
        for (unsigned j = 0; j < 8; ++j) {
            auto ptr = x + face(j);
            save(ptr, sub(mul(read(ptr), splat(qk_scale)), m));
        }
#endif
#else
        state.new_mass[i] = finish_row<false>(dst, x, m);
#endif
    }
#if !defined(INKLING_SFPU_EXP) && !defined(INK_FLOAT_EXP8)
    rescale_dense(state, s);
#endif
}
#if defined(INKLING_SFPU_EXP) || defined(INK_FLOAT_EXP8)
__attribute__((noinline)) inline void dense_finish(Ordered& state, const float* logits, uint16_t* prob, unsigned s) {
    for (unsigned i = 0; i < 32; ++i) {
        unsigned base = tile_offset(i, 0);
#if defined(INKLING_SFPU_CAST) || defined(INK_FLOAT_CASTS)
        state.new_mass[i] = scalar_bits(query_sum(read(logits + base)));
#else
        state.new_mass[i] = finish_row<true>(prob + base, logits + base, splat(0));
#endif
    }
    rescale_dense(state, s);
}
#endif
#ifndef INKLING_SFPU_ACCUM
inline void dense_accumulate(Ordered& state, const float* current, unsigned s) {
    for (unsigned i = 0; i < 32; ++i) {
        auto scale = expand_bits(state.scale[i]);
        auto v = current + tile_offset(i, 0);
#pragma GCC unroll 8
        for (unsigned j = 0; j < 8; ++j) {
            auto ptr = ordered_vector(state, i, s, j * lanes);
            save(ptr, madd(read(ptr), scale, read(v + face(j))));
        }
    }
}
#endif
#endif
inline bool selected(const Parameters& p, const QueryTask& t, unsigned i, unsigned page) {
    unsigned pos = p.start + t.offset + i;
    return i < t.rows && pos >= page * 128 && (p.full || pos - page * 128 < 1151);
}
inline void probabilities_ordered(
    const Parameters& p,
    const QueryTask& t,
    unsigned page,
    Ordered& state,
    const float* projected,
    float* logits,
    uint16_t* prob) {
#ifdef INKLING_DENSE_PAGES
    if (dense(p, t, page)) {
        dense_probabilities(state, logits, prob, (p.start + t.offset) / 128 - page);
        return;
    }
#endif
    for (unsigned i = 0; i < 32; ++i) {
        if (!selected(p, t, i, page)) {
#if defined(INKLING_SFPU_MASKED) || defined(INK_FLOAT_EXP8)
            state.next[i] = 0;
            for (unsigned j = 0; j < 128; j += lanes) {
                save(logits + offset(i, j), splat(-1.e30f));
            }
#else
            for (unsigned j = 0; j < 128; j += lanes) {
                bf16_store(prob + offset(i, j), splat(0));
#ifdef INK_PAIRED_ATTN
                bf16_store(prob + 4096 + offset(i, j), splat(0));
#endif
            }
#endif
            continue;
        }
        unsigned gap = p.start + t.offset + i - page * 128;
        unsigned distance = gap / 128;
        unsigned s = (distance + stripe_shift(p, t, i)) % 32;
        unsigned begin = p.full || gap < 1024 ? 0 : gap - 1023;
        unsigned end = gap < 128 ? gap + 1 : 128;
        float* row = state.bias_row + 16;
        if (gap < 1151) {
            int start = 1023 - static_cast<int>(gap);
            // Include a guard on either side to permit full vector loads even for a partial face.
            if (start < 0 || start > 896) {
                for (unsigned j = 0; j < 128; j += lanes) {
                    save(row + j, splat(0));
                }
            }
            for (int j = start < 0 ? 0 : (start & ~15); j < 1024 && j < start + 128; j += 16) {
                save(row + j - start, read(projected + offset(i, j)));
            }
        }
        auto previous = distance < 32 ? splat(-1.e30f) : expand_bits(state.peak[i][s]);
        auto top = previous;
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            unsigned idx = offset(i, j);
            Vec score = mul(read(logits + idx), splat(qk_scale));
            if (gap < 1151) {
                score = add(score, read(row + j));
            }
            if (j < begin || j + lanes > end) {
                auto keys = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(lanes), j, lanes);
                auto inside = __riscv_vmsltu_vx_u32m4_b8(__riscv_vsub_vx_u32m4(keys, begin, lanes), end - begin, lanes);
                score = __riscv_vmerge_vvm_f32m4(splat(-1.e30f), score, inside, lanes);
            }
            save(logits + idx, score);
            top = maximum(top, score);
        }
        auto m = row_max(top);
#ifdef INKLING_POLY_EXP
        auto scale = distance < 32 ? splat(0) : attention_exp(sub(previous, m));
#else
        auto scale = attention_exp(sub(previous, m));
#endif
        state.scale[i] = scalar_bits(scale);
        state.peak[i][s] = scalar_bits(m);
#if defined(INKLING_SFPU_MASKED) || defined(INK_FLOAT_EXP8)
#ifdef INKLING_SFPU_SHIFT
        state.next[i] = scalar_bits(m);
#else
        for (unsigned j = 0; j < 128; j += lanes) {
            unsigned idx = offset(i, j);
            save(logits + idx, sub(read(logits + idx), m));
        }
#endif
#else
        auto den = splat(0);
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            unsigned idx = offset(i, j);
            auto pr = attention_exp(sub(read(logits + idx), m));
            store_page_probability(prob + idx, pr, j, begin, end);
            den = add(den, pr);
        }
        auto old = distance < 32 ? splat(0) : expand_bits(state.mass[i][s]);
#ifdef INK_PAIRED_ATTN
        auto correction = state.scale[i];
        asm volatile("" : "+r"(correction));
        state.mass[i][s] = scalar_bits(madd(old, expand_bits(correction), query_sum(den)));
#else
        state.mass[i][s] = scalar_bits(madd(old, scale, sum(den)));
#endif
#endif
    }
}
#if defined(INKLING_SFPU_MASKED) || defined(INK_FLOAT_EXP8)
// Masked and relative pages may cross stripe boundaries inside a query block.
// Each row owns its reduction and updates the same stripe as a single decode.
__attribute__((noinline)) inline void masked_finish(
    const Parameters& p,
    const QueryTask& t,
    unsigned page,
    Ordered& state,
    const float* exponents,
    [[maybe_unused]] uint16_t* prob) {
    for (unsigned i = 0; i < 32; ++i) {
        auto base = tile_offset(i, 0);
#if defined(INKLING_SFPU_CAST) || defined(INK_FLOAT_CASTS)
        auto den = query_sum(read(exponents + base));
#else
        auto den = expand_bits(finish_row<true>(prob + base, exponents + base, splat(0)));
#endif
        if (!selected(p, t, i, page)) {
            continue;
        }
        unsigned distance = (p.start + t.offset + i) / 128 - page;
        unsigned s = (distance + stripe_shift(p, t, i)) % 32;
        if (distance >= 32) {
            den = madd(expand_bits(state.mass[i][s]), expand_bits(state.scale[i]), den);
        }
        state.mass[i][s] = scalar_bits(den);
    }
}
#endif
inline void accumulate_ordered(
    const Parameters& p, const QueryTask& t, unsigned page, Ordered& state, const float* current) {
#if defined(INKLING_DENSE_PAGES) && !defined(INKLING_SFPU_ACCUM)
    if (dense(p, t, page) && (p.start + t.offset) / 128 >= page + 32) {
        dense_accumulate(state, current, ((p.start + t.offset) / 128 - page) % 32);
        return;
    }
#endif
    for (unsigned i = 0; i < t.rows; ++i) {
        if (!selected(p, t, i, page)) {
            continue;
        }
        unsigned distance = (p.start + t.offset + i) / 128 - page;
        auto scale = expand_bits(state.scale[i]);
        for (unsigned j = 0; j < 128; j += lanes) {
            auto y = ordered_vector(state, i, (distance + stripe_shift(p, t, i)) % 32, j);
            auto v = read(current + offset(i, j));
            save(y, distance < 32 ? v : madd(read(y), scale, v));
        }
    }
}
#ifdef INK_WIDE_FOUR
// Keep four ordered folds in flight, sharing the broadcast factor.
// Once the page loop ends the bias workspace is free for a context row.
__attribute__((noinline)) inline void fold_four(Ordered& state, unsigned row, unsigned splits, unsigned shift) {
#pragma GCC unroll 2
    for (unsigned j = 0; j < 128; j += 4 * lanes) {
        auto a = splat(0), b = splat(0), c = splat(0), d = splat(0);
#pragma GCC unroll 1
        for (unsigned s = 0; s < splits; ++s) {
#ifdef INK_QUERY_MASS
            auto factor = expand_bits(state.peak[s][row]);
#else
            auto factor = expand_bits(state.peak[row][s]);
#endif
            unsigned source = (s + shift) % 32;
            a = madd(read(ordered_vector(state, row, source, j)), factor, a);
            b = madd(read(ordered_vector(state, row, source, j + lanes)), factor, b);
            c = madd(read(ordered_vector(state, row, source, j + 2 * lanes)), factor, c);
            d = madd(read(ordered_vector(state, row, source, j + 3 * lanes)), factor, d);
        }
        save(state.bias_row + j, a);
        save(state.bias_row + j + lanes, b);
        save(state.bias_row + j + 2 * lanes, c);
        save(state.bias_row + j + 3 * lanes, d);
    }
}
#endif
#ifdef INK_QUERY_MASS
#if !defined(INK_WIDE_FOUR) || !defined(INK_DEFER_STATS) || !defined(INK_CROSS_PAGES) || !defined(INK_STORE_PLANES)
#error "Row-parallel stripe reduction requires the ordered, deferred four-vector schedule"
#endif
inline unsigned row_splits(const Parameters& p, const QueryTask& t, unsigned i) {
#ifdef INK_PACK_PROMPTS
    return active_splits(p.start + t.offset + i - segments::base(p.starts, t.offset), p.full);
#else
    return active_splits(p.start + t.offset + i, p.full);
#endif
}
// Run each lane through its own ordered page reduction. A missing last
// stripe receives the sink for its peak and zero for its denominator.
// This leaves the maximum and every FMA on a live stripe unchanged.
__attribute__((noinline)) inline void parallel_denominator(
    const Parameters& p, const QueryTask& t, Ordered& state, const QueryData& input) {
    const unsigned count = t.last - t.first < 32 ? t.last - t.first + 1 : 32;
    for (unsigned i = 0; i < 32; ++i) {
        const bool live = i < t.rows;
        const unsigned splits = live ? row_splits(p, t, i) : 0;
        auto sink = live ? __builtin_bit_cast(unsigned, input.sinks[tile_offset(i, 0) + t.head]) : 0;
        state.next[i] = sink;
        if (live && stripe_shift(p, t, i)) {
            auto peak = state.peak[0][i];
            auto mass = state.mass[0][i];
            for (unsigned s = 0; s + 1 < 32 && s < splits; ++s) {
                state.peak[s][i] = state.peak[s + 1][i];
                state.mass[s][i] = state.mass[s + 1][i];
            }
            if (splits == 32) {
                state.peak[31][i] = peak;
                state.mass[31][i] = mass;
            }
        }
        for (unsigned s = splits; s < count; ++s) {
            state.peak[s][i] = sink;
            state.mass[s][i] = 0;
        }
    }
    auto load = [](const uint32_t* src) {
        return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vle32_v_u32m4(src, lanes));
    };
    auto store = [](uint32_t* dst, Vec x) { __riscv_vse32_v_u32m4(dst, __riscv_vreinterpret_v_f32m4_u32m4(x), lanes); };
#pragma GCC unroll 1
    for (unsigned i = 0; i < 32; i += lanes) {
        auto sink = load(state.next + i);
        auto top = sink;
        for (unsigned s = 0; s < count; ++s) {
            top = maximum(top, load(state.peak[s] + i));
        }
        auto den = attention_exp(sub(sink, top));
#pragma GCC unroll 1
        for (unsigned s = 0; s < count; ++s) {
            auto factor = attention_exp(sub(load(state.peak[s] + i), top));
            den = madd(load(state.mass[s] + i), factor, den);
            store(state.peak[s] + i, factor);
        }
        store(state.scale + i, context_inverse(den));
    }
}
#endif
inline void combine_ordered(
    const Parameters& p,
    const QueryTask& t,
    Ordered& state,
    const QueryData& input,
    uint16_t* out,
    [[maybe_unused]] float* captured = nullptr) {
#ifdef INK_QUERY_MASS
    parallel_denominator(p, t, state, input);
#endif
    for (unsigned i = 0; i < 32; ++i) {
        if (i >= t.rows) {
            for (unsigned j = 0; j < 128; j += lanes) {
                store_context(out + offset(i, j), splat(0), 4096);
            }
            continue;
        }
#ifdef INK_QUERY_MASS
        auto splits = row_splits(p, t, i);
        fold_four(state, i, splits, stripe_shift(p, t, i));
        auto inv = expand_bits(state.scale[i]);
#else
#ifdef INK_PACK_PROMPTS
        unsigned splits = active_splits(p.start + t.offset + i - segments::base(p.starts, t.offset), p.full);
#else
        unsigned splits = active_splits(p.start + t.offset + i, p.full);
#endif
        unsigned shift = stripe_shift(p, t, i);
#ifdef INK_CROSS_PAGES
        if (shift) {
            // Older rows start at stripe one. Read only their live stripes.
            auto peak = state.peak[i][0];
            auto mass = state.mass[i][0];
            for (unsigned s = 0; s + 1 < 32 && s < splits; ++s) {
                state.peak[i][s] = state.peak[i][s + 1];
                state.mass[i][s] = state.mass[i][s + 1];
            }
            if (splits == 32) {
                state.peak[i][31] = peak;
                state.mass[i][31] = mass;
            }
        }
#elif defined(INK_RESIDENT_ATTN)
        if (shift) {
            // Every stripe has a valid value because t.last >= 33.
            auto peak = state.peak[i][0];
            auto mass = state.mass[i][0];
            for (unsigned s = 0; s < 31; ++s) {
                state.peak[i][s] = state.peak[i][s + 1];
                state.mass[i][s] = state.mass[i][s + 1];
            }
            state.peak[i][31] = peak;
            state.mass[i][31] = mass;
        }
#endif
        auto sink = lane(read(input.sinks + tile_offset(i, 0)), t.head);
        auto top = sink;
        for (unsigned s = 0; s < splits; ++s) {
            top = maximum(top, expand_bits(state.peak[i][s]));
        }
        auto den = attention_exp(sub(sink, top));
#ifdef INKLING_POLY_EXP
        // Compute all stripe correction factors in at most two vectors.
        for (unsigned s = splits; s % lanes; ++s) {
            state.peak[i][s] = scalar_bits(top);
        }
        for (unsigned s = 0; s < splits; s += lanes) {
            auto values = __riscv_vle32_v_u32m4(state.peak[i] + s, lanes);
            auto f = attention_exp(sub(__riscv_vreinterpret_v_u32m4_f32m4(values), top));
            __riscv_vse32_v_u32m4(state.peak[i] + s, __riscv_vreinterpret_v_f32m4_u32m4(f), lanes);
        }
        for (unsigned s = 0; s < splits; ++s) {
            den = madd(expand_bits(state.mass[i][s]), expand_bits(state.peak[i][s]), den);
        }
#else
        for (unsigned s = 0; s < splits; ++s) {
            auto f = attention_exp(sub(expand_bits(state.peak[i][s]), top));
            den = madd(expand_bits(state.mass[i][s]), f, den);
            state.peak[i][s] = scalar_bits(f);
        }
#endif
#ifdef INK_WIDE_FOUR
        auto bits = scalar_bits(den);
        asm volatile("" : "+r"(bits));
        fold_four(state, i, splits, shift);
        auto inv = context_inverse(expand_bits(bits));
#else
        auto inv = context_inverse(den);
#endif
#endif
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
#ifdef INK_WIDE_FOUR
            auto acc = read(state.bias_row + j);
#else
            Vec acc = splat(0);
            for (unsigned s = 0; s < splits; ++s) {
                acc = madd(read(ordered_vector(state, i, (s + shift) % 32, j)), expand_bits(state.peak[i][s]), acc);
            }
#endif
#ifdef INK_EARLY_GATE
            auto g = read(input.gate[j / 32] + tile_offset(i, (j % 32) / 16));
            if (i >= 4 * (t.last - t.first + 1)) {
                g = gate(g);
            }
#else
            auto g = gate(read(input.gate[j / 32] + tile_offset(i, (j % 32) / 16)));
#endif
#ifndef INK_FLOAT_ATTN
            bf16_store(state.gates + j, g);
            auto hi = bf16_load(state.gates + j);
#ifdef INKLING_LOW_GATE
            bf16_store(state.low_gate + j, sub(g, hi));
            hi = add(hi, bf16_load(state.low_gate + j));
#endif
#else
            auto hi = g;
#endif
#ifdef INK_CAPTURE_CONTEXT
            save(captured + offset(i, j), mul(acc, inv));
#endif
            store_context(out + offset(i, j), mul(mul(acc, inv), hi), 4096);
        }
    }
}
#endif
}  // namespace ink::attn::wide
