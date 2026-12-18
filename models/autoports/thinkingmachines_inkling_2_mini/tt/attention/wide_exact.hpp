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
    float y[32][32][128];
    uint32_t peak[32][32];
    uint32_t mass[32][32];
    uint32_t scale[32];
    float bias_row[160];
    uint16_t gates[128];
#ifdef INKLING_LOW_GATE
    uint16_t low_gate[128];
#endif
};
constexpr unsigned ordered_pages = 131;
static_assert(sizeof(Ordered) <= ordered_pages * 4096);

#if defined(TRISC_PACK) && defined(__riscv_vector)
inline Vec expand_bits(uint32_t x) { return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(x, lanes)); }
inline uint32_t scalar_bits(Vec x) { return __riscv_vmv_x_s_u32m4_u32(__riscv_vreinterpret_v_f32m4_u32m4(x)); }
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
    for (unsigned i = 0; i < 32; ++i) {
        if (!selected(p, t, i, page)) {
            for (unsigned j = 0; j < 128; j += lanes) {
                bf16_store(prob + offset(i, j), splat(0));
            }
            continue;
        }
        unsigned gap = p.start + t.offset + i - page * 128;
        unsigned distance = gap / 128;
        unsigned s = distance % 32;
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
            Vec score = mul(read(logits + idx), splat(0.08838834764831845f));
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
        auto den = splat(0);
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            unsigned idx = offset(i, j);
            auto pr = attention_exp(sub(read(logits + idx), m));
            bf16_store(prob + idx, pr);
            den = add(den, pr);
        }
        auto old = distance < 32 ? splat(0) : expand_bits(state.mass[i][s]);
        state.mass[i][s] = scalar_bits(madd(old, scale, sum(den)));
    }
}
inline void accumulate_ordered(
    const Parameters& p, const QueryTask& t, unsigned page, Ordered& state, const float* current) {
    for (unsigned i = 0; i < t.rows; ++i) {
        if (!selected(p, t, i, page)) {
            continue;
        }
        unsigned distance = (p.start + t.offset + i) / 128 - page;
        auto scale = expand_bits(state.scale[i]);
        for (unsigned j = 0; j < 128; j += lanes) {
            auto y = state.y[i][distance % 32] + j;
            auto v = read(current + offset(i, j));
            save(y, distance < 32 ? v : madd(read(y), scale, v));
        }
    }
}
inline void combine_ordered(
    const Parameters& p, const QueryTask& t, Ordered& state, const QueryData& input, uint16_t* out) {
    for (unsigned i = 0; i < 32; ++i) {
        if (i >= t.rows) {
            for (unsigned j = 0; j < 128; j += lanes) {
                store_context(out + offset(i, j), splat(0), 4096);
            }
            continue;
        }
        unsigned splits = active_splits(p.start + t.offset + i, p.full);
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
        auto inv = reciprocal(den);
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            Vec acc = splat(0);
            for (unsigned s = 0; s < splits; ++s) {
                acc = madd(read(state.y[i][s] + j), expand_bits(state.peak[i][s]), acc);
            }
            auto g = gate(read(input.gate[j / 32] + tile_offset(i, (j % 32) / 16)));
            bf16_store(state.gates + j, g);
            auto hi = bf16_load(state.gates + j);
#ifdef INKLING_LOW_GATE
            bf16_store(state.low_gate + j, sub(g, hi));
            hi = add(hi, bf16_load(state.low_gate + j));
#endif
            store_context(out + offset(i, j), mul(mul(acc, inv), hi), 4096);
        }
    }
}
#endif
}  // namespace ink::attn::wide
