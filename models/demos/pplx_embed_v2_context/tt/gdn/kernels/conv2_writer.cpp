// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN conv2, writer: unit (hb, r) -> Dt = 4 output tiles.
//   q / k (hb < 2*HBQ): head-major [B_rec * HBQ, Rr * 32, 128]: page ((b_rec * HBQ + h) * Rr + c) * Dt + i with
//                       b_rec = r / Rr, c = r % Rr (Rr = row tiles per recurrence sequence, i.e. after row folding)
//   v:                  token-major [N, HV * 128]: page r * (HV * Dt) + h * Dt + i
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t Rr = get_compile_time_arg_val(1);
    constexpr uint32_t HBQ = get_compile_time_arg_val(2);
    constexpr uint32_t HV = get_compile_time_arg_val(3);
    constexpr auto q_args = TensorAccessorArgs<4>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr uint32_t Dt = 4;
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t s0 = get_arg_val<uint32_t>(3), n0 = get_arg_val<uint32_t>(4);
    const uint32_t s1 = get_arg_val<uint32_t>(5), n1 = get_arg_val<uint32_t>(6);
    const uint32_t s2 = get_arg_val<uint32_t>(7), n2 = get_arg_val<uint32_t>(8);
    const uint32_t u_count = n0 + n1 + n2;
    auto unit_of = [&](uint32_t j) { return j < n0 ? s0 + j : (j < n0 + n1 ? s1 + (j - n0) : s2 + (j - n0 - n1)); };
    constexpr uint32_t cb_out = 16;
    const uint32_t TB = get_tile_size(cb_out);  // bf16 (2048) or bfp8_b (1088) q / k / v
    const auto q_acc = TensorAccessor(q_args, q_addr, TB);
    const auto k_acc = TensorAccessor(k_args, k_addr, TB);
    const auto v_acc = TensorAccessor(v_args, v_addr, TB);
    DataflowBuffer out(cb_out);
    for (uint32_t j = 0; j < u_count; j++) {
        const uint32_t u = unit_of(j);
        const uint32_t hb = u / R, r = u % R;
        out.wait_front(Dt);
        const uint32_t src = out.get_read_ptr();
        if (hb < 2 * HBQ) {
            const uint32_t h = hb < HBQ ? hb : hb - HBQ;
            const uint32_t page = (((r / Rr) * HBQ + h) * Rr + (r % Rr)) * Dt;
            for (uint32_t i = 0; i < Dt; i++) {
                const uint64_t dst = hb < HBQ ? q_acc.get_noc_addr(page + i) : k_acc.get_noc_addr(page + i);
                noc_async_write(src + i * TB, dst, TB);
            }
        } else {
            const uint32_t page = r * (HV * Dt) + (hb - 2 * HBQ) * Dt;
            for (uint32_t i = 0; i < Dt; i++) {
                noc_async_write(src + i * TB, v_acc.get_noc_addr(page + i), TB);
            }
        }
        noc_async_writes_flushed();
        out.pop_front(Dt);
    }
    noc_async_write_barrier();
}
