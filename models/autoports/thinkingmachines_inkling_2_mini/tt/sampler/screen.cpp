// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Offline full-distribution variant. Keep the reader, fabric and writer unchanged.
#ifndef COMPILE_FOR_TRISC
#include "exchange.cpp"
#else
#include "race.hpp"

#if defined(TRISC_PACK) && defined(__riscv_vector)
namespace ink::sample {
inline uint32_t maximum_key(Vec v) {
    auto best = __riscv_vfredmax_vs_f32m4_f32m1(v, __riscv_vlmul_trunc_v_f32m4_f32m1(v), lanes);
    return key(__riscv_vmv_x_s_u32m1_u32(__riscv_vreinterpret_v_f32m1_u32m1(best)));
}

// Bound the noisy logit before evaluating either logarithm. A whole vector
// can be omitted if its largest upper bound is below a proven lower bound.
inline Winner screened(const float* logits, uint32_t start, uint32_t count, const Params& p, int32_t pos) {
    if (pos < 0 || !p.temperature || p.k == 1 || count != stripe) {
        return race(logits, start, count, p, pos);
    }
    uint32_t ceilings[stripe / lanes];
    Vec lower = param(0xff800000u);
    for (uint32_t j = 0; j < stripe; j += lanes) {
        const UInt w = random_words(start + j, pos, p);
        const UInt bits = __riscv_vreinterpret_v_f32m4_u32m4(unit(w));
        const UInt gap = __riscv_vrsub_vx_u32m4(bits, 0x3f800000, lanes);
        // q is the secant approximation to -log(u) on each octave.
        const Vec q = mul(__riscv_vfcvt_f_xu_v_f32m4(gap, lanes), splat(0x1.62e43p-24f));
        const auto tail = __riscv_vmsgeu_vx_u32m4_b8(w, 0x80000000u, lanes);
        const Vec slack = __riscv_vmerge_vvm_f32m4(splat(0.6f), splat(4.1f), tail, lanes);
        const Vec z = read(logits + j);
        const Vec t = param(p.temperature);
        lower = __riscv_vfmax_vv_f32m4(lower, madd(t, sub(q, slack), z), lanes);
        ceilings[j / lanes] = maximum_key(madd(t, add(q, splat(0.05f)), z));
    }
    const uint32_t threshold = maximum_key(lower);
    Vec best = param(0xff800000u);
    UInt ids = __riscv_vmv_v_x_u32m4(inactive, lanes);
    for (uint32_t j = 0; j < stripe; j += lanes) {
        if (ceilings[j / lanes] < threshold) {
            continue;
        }
        const Vec score = madd(param(p.temperature), gumbel(random_words(start + j, pos, p)), read(logits + j));
        const UInt off = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(lanes), start + j, lanes);
        const auto greater = __riscv_vmfgt_vv_f32m4_b8(score, best, lanes);
        best = __riscv_vmerge_vvm_f32m4(best, score, greater, lanes);
        ids = __riscv_vmerge_vvm_u32m4(ids, off, greater, lanes);
    }
    uint32_t values[lanes], indices[lanes];
    __riscv_vse32_v_u32m4(values, __riscv_vreinterpret_v_f32m4_u32m4(best), lanes);
    __riscv_vse32_v_u32m4(indices, ids, lanes);
    Winner result{0, inactive};
    for (unsigned j = 0; j < lanes; ++j) {
        result.update(key(values[j]), indices[j]);
    }
    return result;
}
}  // namespace ink::sample
#endif

void kernel_main() {
    using namespace ink::sample;
    DataflowBuffer x(0), meta(1), winners(16);
    meta.wait_front(1);
    x.wait_front(12);
    winners.reserve_back(1);
    auto input = x.get_tile_address(0);
    auto controls = meta.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    const auto i = get_arg_val<uint32_t>(0);
    const auto rows = get_arg_val<uint32_t>(1);
    const auto rank = get_arg_val<uint32_t>(9);
    const auto count = (i + 1 == parts) ? 32 : stripe;
    const auto* logits = reinterpret_cast<const float*>(input);
    const auto* m = reinterpret_cast<const Meta*>(controls);
    auto out = winners.get_write_ptr() << 4;
    for (uint32_t r = 0; r < rows; ++r) {
        auto* slot = reinterpret_cast<Winner*>(out + r * 128);
        *slot = screened(logits + r * stripe, rank * local + i * stripe, count, m->params[r], m->positions[r]);
    }
#endif
    winners.push_back(1);
    x.pop_front(12);
    meta.pop_front(1);
}
#endif
