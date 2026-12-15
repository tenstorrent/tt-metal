// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer + Dual-NOC `b` Reader + Half L1 Shifter (v6) for fused GLU + DWConv1d + SiLU!
// - Prefetches `b` on NOC1 in parallel with BRISC's `a` on NOC0
// - Shifts ONLY m=3,4 on NOC1 while BRISC shifts m=1,2 on NOC0 (2x L1 shifter bandwidth!)
// - Releases cb_gl immediately on cb_out ready so TRISC overlaps strip s+1 Phase 1 with DRAM writes!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_strip = get_arg_val<uint32_t>(2);
    const uint32_t num_strips = get_arg_val<uint32_t>(3);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t Wt = get_compile_time_arg_val(2);
    constexpr uint32_t batch_t = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto b_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_b = tt::CBIndex::c_1;
    constexpr uint32_t cb_id_zero = tt::CBIndex::c_5;
    constexpr uint32_t cb_id_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_id_gl = tt::CBIndex::c_24;
    constexpr uint32_t cb_id_sh1 = tt::CBIndex::c_26;

    const uint32_t b_tile_bytes = get_tile_size(cb_id_b);
    const uint32_t out_tile_bytes = get_tile_size(cb_id_out);
    constexpr uint32_t bf16_tile_bytes = 2048;

    const auto s_out = TensorAccessor(out_args, out_addr);
    const auto s_b = TensorAccessor(b_args, b_addr);

    CircularBuffer cb_b(cb_id_b);
    CircularBuffer cb_zero(cb_id_zero);
    CircularBuffer cb_out(cb_id_out);
    CircularBuffer cb_gl(cb_id_gl);
    CircularBuffer cb_sh1(cb_id_sh1);

    // Zero 1-tile L1 buffer once for boundary shifts
    cb_zero.reserve_back(1);
    const uint32_t zero_l1 = cb_zero.get_write_ptr();
    uint32_t* zp = reinterpret_cast<uint32_t*>(zero_l1);
    for (uint32_t k = 0; k < 512; ++k) {
        zp[k] = 0;
    }

    const uint64_t my_noc_xy = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);

    auto issue_b_read = [&](uint32_t strip_id) {
        const uint32_t wt = strip_id / B;
        const uint32_t b_idx = strip_id - wt * B;
        const uint32_t ab_base = (b_idx * Ht) * Wt + wt;
        cb_b.reserve_back(Ht);
        uint32_t b_l1 = cb_b.get_write_ptr();
        for (uint32_t ti = 0; ti < Ht; ++ti) {
            noc.async_read(
                s_b, CoreLocalMem<uint32_t>(b_l1 + ti * b_tile_bytes), b_tile_bytes, {.page_id = ab_base + ti * Wt}, {});
        }
    };

    if (num_strips > 0) {
        issue_b_read(start_strip);
        noc.async_read_barrier();
        cb_b.push_back(Ht);
    }

    bool prev_out_unpopped = false;

    for (uint32_t s = 0; s < num_strips; ++s) {
        const uint32_t strip_id = start_strip + s;
        const uint32_t wt = strip_id / B;
        const uint32_t b_idx = strip_id - wt * B;
        const uint32_t out_base = (b_idx * Ht) * Wt + wt;

        // Overlap prefetch of b[s+1] on NOC1 while TRISC executes Phase 1 of strip s!
        if (s + 1 < num_strips) {
            issue_b_read(strip_id + 1);
        }

        cb_gl.wait_front(Ht);
        const uint32_t gl_base = cb_gl.get_read_ptr();

        // Shift m = 3, 4 IMMEDIATELY (without stalling TRISC on b[s+1] DRAM read!)
        for (uint32_t ti0 = 0; ti0 < Ht; ti0 += batch_t) {
            const uint32_t cnt = (ti0 + batch_t <= Ht) ? batch_t : (Ht - ti0);
            cb_sh1.reserve_back(batch_t * 4);
            const uint32_t sh_base = cb_sh1.get_write_ptr();

            for (uint32_t m = 3; m <= 4; ++m) {
                const uint32_t m_bytes = m << 5;
                const uint32_t rem_bytes = (16 - m) << 5;
                const uint32_t k_neg = 4 - m;  // m=4 -> 0 (w0), m=3 -> 1 (w1)
                const uint32_t k_pos = m - 1;  // m=3 -> 2 (w7), m=4 -> 3 (w8)

                noc_async_read_one_packet_set_state(my_noc_xy, m_bytes);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const uint32_t ti = ti0 + t;
                    const uint32_t cur = gl_base + ti * bf16_tile_bytes;
                    const uint32_t prev = (ti > 0) ? (cur - bf16_tile_bytes) : zero_l1;
                    const uint32_t next = (ti + 1 < Ht) ? (cur + bf16_tile_bytes) : zero_l1;
                    const uint32_t dn = sh_base + (t * 4 + k_neg) * bf16_tile_bytes;
                    const uint32_t dp = sh_base + (t * 4 + k_pos) * bf16_tile_bytes;
                    noc_async_read_one_packet_with_state(prev + 1024 + rem_bytes, dn);
                    noc_async_read_one_packet_with_state(prev + 1536 + rem_bytes, dn + 512);
                    noc_async_read_one_packet_with_state(cur + rem_bytes, dn + 1024);
                    noc_async_read_one_packet_with_state(cur + 512 + rem_bytes, dn + 1536);
                    noc_async_read_one_packet_with_state(cur + 1024, dp + rem_bytes);
                    noc_async_read_one_packet_with_state(cur + 1536, dp + 512 + rem_bytes);
                    noc_async_read_one_packet_with_state(next, dp + 1024 + rem_bytes);
                    noc_async_read_one_packet_with_state(next + 512, dp + 1536 + rem_bytes);
                }

                noc_async_read_one_packet_set_state(my_noc_xy, rem_bytes);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const uint32_t ti = ti0 + t;
                    const uint32_t cur = gl_base + ti * bf16_tile_bytes;
                    const uint32_t dn = sh_base + (t * 4 + k_neg) * bf16_tile_bytes;
                    const uint32_t dp = sh_base + (t * 4 + k_pos) * bf16_tile_bytes;
                    noc_async_read_one_packet_with_state(cur, dn + m_bytes);
                    noc_async_read_one_packet_with_state(cur + 512, dn + 512 + m_bytes);
                    noc_async_read_one_packet_with_state(cur + 1024, dn + 1024 + m_bytes);
                    noc_async_read_one_packet_with_state(cur + 1536, dn + 1536 + m_bytes);
                    noc_async_read_one_packet_with_state(cur + m_bytes, dp);
                    noc_async_read_one_packet_with_state(cur + 512 + m_bytes, dp + 512);
                    noc_async_read_one_packet_with_state(cur + 1024 + m_bytes, dp + 1024);
                    noc_async_read_one_packet_with_state(cur + 1536 + m_bytes, dp + 1536);
                }
            }
            noc_async_read_barrier();
            cb_sh1.push_back(batch_t * 4);
        }

        // b[s+1] DRAM read already completed during shift barrier above; push to TRISC so Phase 1 overlaps with DRAM write!
        if (s + 1 < num_strips) {
            cb_b.push_back(Ht);
        }

        // Wait for out[s] BEFORE flushing out[s-1] -> 100% overlap of out[s-1] DRAM writes with strip s shifts + TRISC!
        cb_out.wait_front((prev_out_unpopped ? 2u : 1u) * Ht);
        cb_gl.pop_front(Ht);
        if (prev_out_unpopped) {
            noc.async_writes_flushed();
            cb_out.pop_front(Ht);
            prev_out_unpopped = false;
        }

        uint32_t l1_addr = cb_out.get_read_ptr();
        for (uint32_t ti = 0; ti < Ht; ++ti) {
            noc.async_write(
                CoreLocalMem<uint32_t>(l1_addr + ti * out_tile_bytes),
                s_out,
                out_tile_bytes,
                {},
                {.page_id = out_base + ti * Wt});
        }
        prev_out_unpopped = true;
    }
    if (prev_out_unpopped) {
        noc.async_writes_flushed();
        cb_out.pop_front(Ht);
    }
    noc.async_write_barrier();
}
