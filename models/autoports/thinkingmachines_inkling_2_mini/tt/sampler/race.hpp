// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef COMPILE_FOR_TRISC
#include "../kernels/residual.hpp"
#else
#include "../kernels/stream.hpp"
#endif

namespace ink::sample {
constexpr uint32_t vocab = 200058, local = 50016, stripe = 704, parts = 72, inactive = 0xffffffffu;
struct Params {
    uint32_t seed_lo, seed_hi, temperature, reciprocal_temperature, k, p, reserved[2];
};
struct Meta {
    Params params[16];
    int32_t positions[16];
};
constexpr uint32_t key(uint32_t bits) {
    if ((bits << 1) == 0) {
        bits = 0;
    }
    return (bits >> 31) ? ~bits : bits ^ 0x80000000u;
}
struct Winner {
    uint32_t score, id;
    void update(uint32_t value, uint32_t token) {
        if (value > score || (value == score && token < id)) {
            score = value;
            id = token;
        }
    }
};

#ifndef COMPILE_FOR_TRISC
template <typename A, typename B>
void metadata(const A& params, const B& positions) {
    DataflowBuffer meta(1);
    meta.reserve_back(1);
    const Noc noc;
    noc.async_read(params, meta, 512, {.page_id = 0}, {});
    noc.async_read(positions, meta, 64, {.page_id = 0}, {.offset_bytes = 512});
    noc.async_read_barrier();
    meta.push_back(1);
}
#endif

#if defined(TRISC_PACK) && defined(__riscv_vector)
using namespace ink::rv;
using UInt = vuint32m4_t;
inline Vec param(uint32_t x) { return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(x, lanes)); }

// Philox2x32-10. The counter references a global vocabulary entry and an
// absolute position so moving a row never consumes another stream's sample.
inline UInt random_words(uint32_t offset, uint32_t position, const Params& p) {
    UInt x = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(lanes), offset, lanes);
    UInt y = __riscv_vmv_v_x_u32m4(position ^ p.seed_hi, lanes);
    uint32_t k = p.seed_lo;
    for (unsigned round = 0; round < 10; ++round) {
        UInt hi = __riscv_vmulhu_vx_u32m4(x, 0xd256d193u, lanes);
        UInt lo = __riscv_vmul_vx_u32m4(x, 0xd256d193u, lanes);
        x = __riscv_vxor_vx_u32m4(__riscv_vxor_vv_u32m4(hi, y, lanes), k, lanes);
        y = lo;
        k += 0x9e3779b9u;
    }
    return x;
}

inline Vec log_positive(Vec x) {
    // log(2^e m) = e log(2) + 2 atanh((m-1)/(m+1)), with 1 <= m < 2.
    UInt bits = __riscv_vreinterpret_v_f32m4_u32m4(x);
    auto exp = __riscv_vsrl_vx_u32m4(bits, 23, lanes);
    Vec e = sub(__riscv_vfcvt_f_xu_v_f32m4(exp, lanes), splat(127.f));
    auto mb = __riscv_vor_vx_u32m4(__riscv_vand_vx_u32m4(bits, 0x7fffffu, lanes), 0x3f800000u, lanes);
    Vec m = __riscv_vreinterpret_v_u32m4_f32m4(mb);
    Vec t = mul(sub(m, splat(1.f)), reciprocal(add(m, splat(1.f))));
    Vec z = mul(t, t);
    Vec a = splat(1.f / 15);
    a = madd(a, z, splat(1.f / 13));
    a = madd(a, z, splat(1.f / 11));
    a = madd(a, z, splat(1.f / 9));
    a = madd(a, z, splat(1.f / 7));
    a = madd(a, z, splat(1.f / 5));
    a = madd(a, z, splat(1.f / 3));
    return madd(e, splat(0.69314718056f), mul(add(t, t), madd(a, z, splat(1.f))));
}
inline Vec unit(UInt w) { return mul(add(__riscv_vfcvt_f_xu_v_f32m4(w, lanes), splat(0.5f)), splat(0x1p-32f)); }
inline Vec gumbel(UInt words) {
    // Keep the high tail when converting to FP32 would round 1-u to one.
    Vec u = unit(words);
    Vec exp_draw = sub(splat(0), log_positive(unit(__riscv_vnot_v_u32m4(words, lanes))));
    Vec a = splat(1.f / 6);
    a = madd(a, u, splat(1.f / 5));
    a = madd(a, u, splat(1.f / 4));
    a = madd(a, u, splat(1.f / 3));
    a = madd(a, u, splat(1.f / 2));
    Vec small = mul(u, madd(a, u, splat(1.f)));
    auto mask = __riscv_vmsltu_vx_u32m4_b8(words, 0x08000000u, lanes);
    return sub(splat(0), log_positive(__riscv_vmerge_vvm_f32m4(exp_draw, small, mask, lanes)));
}
inline Winner race(const float* logits, uint32_t start, uint32_t count, const Params& p, int32_t pos) {
    Winner winner{0, inactive};
    if (pos < 0) {
        return winner;
    }
    Vec best = param(0xff800000u);
    UInt ids = __riscv_vmv_v_x_u32m4(inactive, lanes);
    UInt off = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(lanes), start, lanes);
    for (unsigned j = 0; j < count; j += lanes) {
        Vec v = read(logits + j);
        if (p.temperature && p.k != 1) {
            v = madd(param(p.temperature), gumbel(random_words(start + j, pos, p)), v);
        }
        auto valid = __riscv_vmsltu_vx_u32m4_b8(off, vocab, lanes);
        auto select = __riscv_vmand_mm_b8(valid, __riscv_vmfgt_vv_f32m4_b8(v, best, lanes), lanes);
        best = __riscv_vmerge_vvm_f32m4(best, v, select, lanes);
        ids = __riscv_vmerge_vvm_u32m4(ids, off, select, lanes);
        off = __riscv_vadd_vx_u32m4(off, lanes, lanes);
    }
    uint32_t values[lanes], indices[lanes];
    __riscv_vse32_v_u32m4(values, __riscv_vreinterpret_v_f32m4_u32m4(best), lanes);
    __riscv_vse32_v_u32m4(indices, ids, lanes);
    for (unsigned j = 0; j < lanes; ++j) {
        winner.update(key(values[j]), indices[j]);
    }
    return winner;
}
#endif
}  // namespace ink::sample
