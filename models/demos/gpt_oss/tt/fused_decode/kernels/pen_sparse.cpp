// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DFlash lane penalties, the dense pass (dflash/penalty.py LanePenalties.sparse): BF16 logits
// [1, 1, R, W] (TILE, DRAM interleaved, this device's vocabulary shard), in place. Row r belongs to lane user r % U,
// whose state slot is slot[u] (-1: no penalties). A column whose count is 0 for every user of the lane (an unseen
// token: SP = SN = 1, A = 0) is left as it is; only the tiles holding a seen token are read and written. For a seen
// token (count > 0: the output count, + 0.25 for a prompt token) of row r's slot:
//   y = x * (x > 0 ? SP : SN) + A,  SP = bf16(1 / rep), SN = bf16(rep), A = bf16(-(pres (n > 0) + freq n)), n =
//   (int)count
// (the tables' values, one rounding to BF16). kernels/pen_fix.cpp then corrects the drafts' part as before.
// One unit (one RISC of one core) owns tile columns c0, c0 + step, c0 + 2 step, ... < W / 32 of every row tile
// (interleaved: the seen tokens cluster in the low ids).
// runtime args: [c0, step]; common runtime args: [x, slot, cnt, prm addresses];
// compile-time args: [cb, U, W, R, SPAN (L1 bytes per user's count span, a multiple of 64), accessors (x, slot, cnt,
// prm)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "pen_state.hpp"

using pen::bf2f;
using pen::f2bf;
using pen::u2f;

void kernel_main() {
    const uint32_t c0 = get_arg_val<uint32_t>(0);
    const uint32_t step = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t U = get_compile_time_arg_val(1);
    constexpr uint32_t W = get_compile_time_arg_val(2);
    constexpr uint32_t R = get_compile_time_arg_val(3);
    constexpr uint32_t SPAN = get_compile_time_arg_val(4);
    constexpr auto a_x = TensorAccessorArgs<5>();
    constexpr auto a_slot = TensorAccessorArgs<a_x.next_compile_time_args_offset()>();
    constexpr auto a_cnt = TensorAccessorArgs<a_slot.next_compile_time_args_offset()>();
    constexpr auto a_prm = TensorAccessorArgs<a_cnt.next_compile_time_args_offset()>();
    constexpr uint32_t NT = W / 32;
    constexpr uint32_t RT = R / 32;
    if (c0 >= NT) {
        return;
    }
    const uint32_t nct = (NT - c0 + step - 1) / step;
    const auto s_x = TensorAccessor(a_x, get_common_arg_val<uint32_t>(0), 2048);
    const auto s_slot = TensorAccessor(a_slot, get_common_arg_val<uint32_t>(1), 128);
    const auto s_cnt = TensorAccessor(a_cnt, get_common_arg_val<uint32_t>(2), W * 4);
    const auto s_prm = TensorAccessor(a_prm, get_common_arg_val<uint32_t>(3), 64);

    // L1: [slots 128 | prm U x 64 | counts U x SPAN | one tile 2 KB]
    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t b_slot = base, b_prm = base + 128, b_cnt = b_prm + U * 64, b_tile = b_cnt + U * SPAN;
    noc_async_read(s_slot.get_noc_addr(0), b_slot, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* slot = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b_slot);
    int32_t sl[U];
    bool any_user = false;
    for (uint32_t u = 0; u < U; ++u) {
        sl[u] = slot[u];
        if (sl[u] >= 0) {
            any_user = true;
            noc_async_read(s_prm.get_noc_addr(static_cast<uint32_t>(sl[u])), b_prm + u * 64, 64);
            for (uint32_t j = 0; j < nct; ++j) {
                noc_async_read(
                    s_cnt.get_noc_addr(static_cast<uint32_t>(sl[u]), (c0 + j * step) * 128),
                    b_cnt + u * SPAN + j * 128,
                    128);
            }
        }
    }
    if (!any_user) {
        return;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    float pres[U], freq[U], sp[U], sn[U];
    for (uint32_t u = 0; u < U; ++u) {
        if (sl[u] < 0) {
            continue;
        }
        volatile tt_l1_ptr float* p = reinterpret_cast<volatile tt_l1_ptr float*>(b_prm + u * 64);
        pres[u] = p[0], freq[u] = p[1];
        sn[u] = bf2f(f2bf(p[2])), sp[u] = bf2f(f2bf(p[3]));
    }
    for (uint32_t j = 0; j < nct; ++j) {
        const uint32_t ct = c0 + j * step;
        const uint32_t o = j * 32;
        // the columns of this tile column some lane user has seen (bit c)
        uint32_t cols = 0;
        for (uint32_t u = 0; u < U; ++u) {
            if (sl[u] < 0) {
                continue;
            }
            volatile tt_l1_ptr uint32_t* cu = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_cnt + u * SPAN) + o;
            for (uint32_t c = 0; c < 32; ++c) {
                if (cu[c] != 0u) {
                    cols |= 1u << c;
                }
            }
        }
        if (cols == 0) {
            continue;
        }
        for (uint32_t rt = 0; rt < RT; ++rt) {
            const uint64_t xa = s_x.get_noc_addr(rt * NT + ct);
            noc_async_read(xa, b_tile, 2048);
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(b_tile);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t u = (rt * 32 + r) % U;
                if (sl[u] < 0) {
                    continue;
                }
                volatile tt_l1_ptr uint32_t* cu = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_cnt + u * SPAN) + o;
                uint32_t m = cols;
                while (m) {
                    const uint32_t c = __builtin_ctz(m);
                    m &= m - 1;
                    const uint32_t cb_ = cu[c];
                    if (cb_ == 0u) {
                        continue;
                    }
                    const float cv = u2f(cb_);
                    const float n = static_cast<float>(static_cast<int32_t>(cv));
                    const float a = bf2f(f2bf(-(pres[u] * (n > 0.0f ? 1.0f : 0.0f) + freq[u] * n)));
                    const uint32_t el = ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16;
                    const float x = bf2f(t[el]);
                    t[el] = f2bf(x * (x > 0.0f ? sp[u] : sn[u]) + a);
                }
            }
            noc_async_write(b_tile, xa, 2048);
            noc_async_write_barrier();
        }
    }
}
