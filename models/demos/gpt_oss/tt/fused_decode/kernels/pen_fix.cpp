// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DFlash lane penalties, the drafts' part (dflash/penalty.py LanePenalties.apply): the dense pass penalised every
// verify row (step i, user u) with the slot's committed history; row i's history also holds the round's drafts
// d_1 .. d_i (the verify inputs of rows 1 .. i). For each distinct draft t of row i on this device (multiplicity m),
// the logit x[row, t] (BF16 tile) is rewritten as if t's count were c + m and t seen:
//   seen before (count > 0 or in the prompt): x - A[t] + A'    (the repetition scale is already applied)
//   unseen (A[t] = 0, no scale):               (x > 0 ? x / rep : x * rep) + A'
// with A' = -(pres + freq (c + m)). One core per 32-row tile (runtime arg 0: the row tile), so the tiles a core
// rewrites are its own.
// compile-time args: [U, W, R, accessors: x, v_tokens, slot, cnt, a, prm, devoff]; common runtime args: addresses.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "pen_state.hpp"

using pen::bf2f;
using pen::f2bf;
using pen::u2f;

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(2);
    constexpr auto a_x = TensorAccessorArgs<3>();
    constexpr auto a_v = TensorAccessorArgs<a_x.next_compile_time_args_offset()>();
    constexpr auto a_slot = TensorAccessorArgs<a_v.next_compile_time_args_offset()>();
    constexpr auto a_cnt = TensorAccessorArgs<a_slot.next_compile_time_args_offset()>();
    constexpr auto a_a = TensorAccessorArgs<a_cnt.next_compile_time_args_offset()>();
    constexpr auto a_prm = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto a_off = TensorAccessorArgs<a_prm.next_compile_time_args_offset()>();
    constexpr uint32_t WT = W / 32;

    const uint32_t rt = get_arg_val<uint32_t>(0);
    uint32_t ai = 0;
    const auto s_x = TensorAccessor(a_x, get_common_arg_val<uint32_t>(ai++), 2048);
    const auto s_v = TensorAccessor(a_v, get_common_arg_val<uint32_t>(ai++), R * 4);
    const auto s_slot = TensorAccessor(a_slot, get_common_arg_val<uint32_t>(ai++), 128);
    const auto s_cnt = TensorAccessor(a_cnt, get_common_arg_val<uint32_t>(ai++), W * 4);
    const auto s_a = TensorAccessor(a_a, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto s_prm = TensorAccessor(a_prm, get_common_arg_val<uint32_t>(ai++), 64);
    const auto s_off = TensorAccessor(a_off, get_common_arg_val<uint32_t>(ai++), 64);

    // L1: [0, 128) slots, [128, 192) devoff, [192, 256) prm row, [256, 320) cnt chunk, [320, 384) a chunk,
    // [384, 448) x chunk, [448, 448 + R * 4) the verify inputs
    const uint32_t base = get_write_ptr(0);
    const uint32_t b_slot = base, b_off = base + 128, b_prm = base + 192, b_c = base + 256, b_a = base + 320;
    const uint32_t b_x = base + 384, b_v = base + 448;
    noc_async_read(s_slot.get_noc_addr(0), b_slot, 128);
    noc_async_read(s_off.get_noc_addr(0), b_off, 64);
    noc_async_read(s_v.get_noc_addr(0), b_v, R * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* slot = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b_slot);
    volatile tt_l1_ptr uint32_t* vt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_v);
    const uint32_t off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_off)[0];
    int32_t prm_s = -1;
    float pres = 0.0f, freq = 0.0f, rep = 1.0f, inv = 1.0f;
    for (uint32_t rr = 0; rr < 32; ++rr) {
        const uint32_t row = rt * 32 + rr;
        if (row >= R) {
            break;
        }
        const uint32_t i = row / U, u = row % U;
        const int32_t s = slot[u];
        if (i == 0 || s < 0) {
            continue;
        }
        if (s != prm_s) {
            noc_async_read(s_prm.get_noc_addr(s), b_prm, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr float* p = reinterpret_cast<volatile tt_l1_ptr float*>(b_prm);
            pres = p[0], freq = p[1], rep = p[2], inv = p[3];
            prm_s = s;
        }
        for (uint32_t j = 1; j <= i; ++j) {
            const uint32_t t = vt[j * U + u];
            bool dup = false;
            uint32_t m = 1;
            for (uint32_t j2 = 1; j2 <= i; ++j2) {
                if (j2 != j && vt[j2 * U + u] == t) {
                    dup = dup || j2 < j;  // (handled at its first occurrence)
                    m += 1;
                }
            }
            if (dup || t < off || t >= off + W) {
                continue;
            }
            const uint32_t tl = t - off;
            const uint32_t o4 = (tl * 4) & ~63u, o2 = (tl * 2) & ~63u;
            const uint32_t c = tl % 32;
            const uint32_t el = ((rr / 16) * 2 + c / 16) * 256 + (rr % 16) * 16 + c % 16;
            const uint32_t ox = (el * 2) & ~63u;
            const uint64_t xa = s_x.get_noc_addr(rt * WT + tl / 32, ox);
            noc_async_read(s_cnt.get_noc_addr(s, o4), b_c, 64);
            noc_async_read(s_a.get_noc_addr(s, o2), b_a, 64);
            noc_async_read(xa, b_x, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const float cv = u2f(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_c)[(tl * 4 - o4) / 4]);
            const float av = bf2f(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(b_a)[(tl * 2 - o2) / 2]);
            volatile tt_l1_ptr uint16_t* xp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(b_x) + (el * 2 - ox) / 2;
            const float x = bf2f(*xp);
            const float n = static_cast<float>(static_cast<int32_t>(cv));
            const float a2 = -(pres + freq * (n + static_cast<float>(m)));
            const float y = cv > 0.0f ? x - av + a2 : (x > 0.0f ? x * inv : x * rep) + a2;
            *xp = f2bf(y);
            noc_async_write(b_x, xa, 64);
            noc_async_write_barrier();
        }
    }
}
