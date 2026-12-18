// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wide.hpp"
#include "prologue_compute.hpp"

namespace ink::attn::wide {
#if defined(TRISC_PACK) && defined(__riscv_vector)
inline void cache_rows(Inputs& a, Output& y, const Parameters& p, const CacheTask& t) {
    for (unsigned i = 0; i < t.first; ++i) {
        for (unsigned j = 0; j < 128; j += lanes) {
            store_history(y.raw[i] + j, read(a.x[i] + j));
        }
    }
    for (unsigned i = t.first; i < t.last; ++i) {
        transform(a, y, i, 12 + t.head, p.full, true);
    }
}
inline Vec query_sum(Vec x) {
#ifdef INKLING_FP16_KV
    // Materialize the zero locally to avoid spilling a loop-invariant vector.
    unsigned bits = 0;
    asm volatile("" : "+r"(bits));
    auto initial = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(bits, 1));
    return broadcast(__riscv_vfredusum_vs_f32m4_f32m1(x, initial, lanes));
#else
    return sum(x);
#endif
}
inline void normalize(QueryData& a, uint16_t* q, uint16_t* rel, const QueryTask& t) {
    for (unsigned i = 0; i < 32; ++i) {
        auto tau = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(a.tau[i], lanes));
        auto r = mul(read(a.rel + tile_offset(i, t.head % 2)), bf16_load(a.rel_scale));
        auto rnorm = mul(query_sum(mul(r, r)), splat(1.f / 64));
        auto rgain = mul(tau, rinv(__riscv_vfmax_vv_f32m4(rnorm, splat(1), lanes)));
        auto y = mul(r, rgain);
        bf16_store(rel + tile_offset(i, 0), y);
#ifdef INK_LOW_REL
        bf16_store(rel + tile_offset(i, 1), sub(y, bf16_load(rel + tile_offset(i, 0))));
#else
        bf16_store(rel + tile_offset(i, 1), splat(0));
#endif
        Vec squares = splat(0);
#pragma GCC unroll 1
        for (unsigned j = 0; j < 8; ++j) {
            auto addr = a.q[j / 2] + tile_offset(i, j % 2);
            auto x = mul(read(addr), bf16_load(a.scale + j * 16));
            squares = madd(x, x, squares);
            save(addr, x);
        }
        auto norm = mul(query_sum(squares), splat(1.f / 512));
#ifdef INKLING_FIXED_SPLITS
        auto gain = mul(tau, rinv(__riscv_vfmax_vv_f32m4(norm, splat(1), lanes)));
#else
        auto gain = mul(mul(tau, splat(0.08838834764831845f)), rinv(__riscv_vfmax_vv_f32m4(norm, splat(1), lanes)));
#endif
        for (unsigned j = 0; j < 8; ++j) {
            auto idx = tile_offset(i, j % 2);
            store_query(q + (j / 2) * 1024 + idx, mul(read(a.q[j / 2] + idx), gain));
        }
    }
}
// Project the complete relative range once per 32-row query. Shift each row into the
// absolute key coordinates of its 128-key pages before adding it to the QK scores.
inline void shift(const float* projected, uint16_t* out, uint16_t* row, const Parameters& p, const QueryTask& t) {
    unsigned count = t.last + 1 - t.masked;
    unsigned first = p.start + t.offset - t.masked * 128;
    for (unsigned i = 0; i < 32; ++i) {
        unsigned aligned = first + i + 1;
        unsigned origin = aligned > 1024 ? aligned - 1024 : 0;
        unsigned off = aligned >= 1024 ? 0 : 1024 - aligned;
        auto left = __riscv_vmv_v_x_u16m2(p.full ? 0 : 0xc61c, lanes);
        auto right = __riscv_vmv_v_x_u16m2(0xc61c, lanes);
        for (unsigned j = 0; j < origin; j += lanes) {
            __riscv_vse16_v_u16m2(row + j, left, lanes);
        }
        unsigned begin = off / 16 * 16;
        for (unsigned j = begin; j < 1024; j += lanes) {
            unsigned idx = j / 32 * 1024 + tile_offset(i, (j / 16) % 2);
            // A leading guard accommodates a partial first face.
            bf16_store(row + origin + j - off, read(projected + idx));
        }
        for (unsigned j = aligned; j < count * 128; j += lanes) {
            __riscv_vse16_v_u16m2(row + j, right, lanes);
        }
        for (unsigned j = 0; j < count * 128; j += lanes) {
            auto v = __riscv_vle16_v_u16m2(row + j, lanes);
            unsigned idx = j / 32 * 1024 + tile_offset(i, (j / 16) % 2);
            __riscv_vse16_v_u16m2(out + idx, v, lanes);
        }
    }
}
inline void finish(
    const QueryData& q, const QueryTask& t, const float* acc, const float* den, const float* peak, uint16_t* y) {
    for (unsigned i = 0; i < 32; ++i) {
        if (i >= t.rows) {
            for (unsigned j = 0; j < 8; ++j) {
                bf16_store(y + (j / 2) * 1024 + tile_offset(i, j % 2), splat(0));
            }
            continue;
        }
        auto sink = lane(read(q.sinks + tile_offset(i, 0)), t.head);
        auto m = lane(read(peak + tile_offset(i, 0)), 0);
        auto top = __riscv_vfmax_vv_f32m4(m, sink, lanes);
        auto mass = sum(add(read(den + tile_offset(i, 0)), read(den + tile_offset(i, 1))));
        auto rescale = exp_negative(sub(m, top));
        auto divisor = madd(mass, rescale, exp_negative(sub(sink, top)));
        auto gain = mul(rescale, reciprocal(divisor));
#pragma GCC unroll 1
        for (unsigned j = 0; j < 8; ++j) {
            unsigned lane_id = tile_offset(i, j % 2);
            unsigned idx = (j / 2) * 1024 + lane_id;
            auto g = gate(read(q.gate[j / 2] + lane_id));
            bf16_store(y + idx, mul(mul(read(acc + idx), gain), g));
        }
    }
}
#endif
}  // namespace ink::attn::wide
