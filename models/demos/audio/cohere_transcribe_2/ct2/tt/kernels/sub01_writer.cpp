// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Subsampler Stage 0 + Stage 1 Writer / L1 Ring Gatherer (BRISC)
// Maintains a rolling 3-row L1 ring of Stage 0 outputs (zero DRAM traffic for x0!), gathers 9 DW taps
// into cb_tap for TRISC, then writes Stage 1's 32 output pixels to DRAM with exact L1_out masking.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t L1_addr  = get_arg_val<uint32_t>(1);
    const uint32_t core_id  = get_arg_val<uint32_t>(2);
    const uint32_t n_cores  = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wo0   = get_compile_time_arg_val(0); // 64
    constexpr uint32_t Ho1   = get_compile_time_arg_val(1); // 896
    constexpr uint32_t Wo1   = get_compile_time_arg_val(2); // 32
    constexpr uint32_t B_VAL = get_compile_time_arg_val(3); // 10
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto L1_args  = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x0   = 4;
    constexpr uint32_t cb_tap  = 5;
    constexpr uint32_t cb_ring = 10; // 3 * 32768B + 512B zero pixel + 128B L1_pair
    constexpr uint32_t cb_out  = 16;

    constexpr uint32_t PIX_BYTES  = 512;
    constexpr uint32_t ROW0_BYTES = Wo0 * PIX_BYTES; // 32768B
    constexpr uint32_t TILE_BYTES = 2048;

    const auto out_acc = TensorAccessor(out_args, out_addr);
    const auto L1_acc  = TensorAccessor(L1_args, L1_addr);

    const uint32_t ring_base = get_write_ptr(cb_ring);
    const uint32_t ring_slot[3] = {
        ring_base,
        ring_base + ROW0_BYTES,
        ring_base + 2 * ROW0_BYTES,
    };
    const uint32_t zero_pix_l1 = ring_base + 3 * ROW0_BYTES;
    const uint32_t L_l1 = zero_pix_l1 + PIX_BYTES;

    noc_async_read_page(0, L1_acc, L_l1);
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(zero_pix_l1);
        for (uint32_t i = 0; i < PIX_BYTES / 4; ++i) z[i] = 0;
        // Zero cb_tap once so masked units can push finite values with zero NOC traffic
        uint32_t* zt = reinterpret_cast<uint32_t*>(get_write_ptr(cb_tap));
        for (uint32_t i = 0; i < (16 * TILE_BYTES) / 4; ++i) zt[i] = 0;
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr int32_t* L1_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);
    const uint64_t zero_noc_addr = get_noc_addr(zero_pix_l1);

    // Exact dynamic valid-only work partitioning across all 110 cores (<=1 row imbalance, 0 strip overhead!)
    uint32_t cum[17];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L1_ptr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho1) u_lb = Ho1;
        cum[b + 1] = cum[b] + u_lb;
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t r0 = 0, r1 = 1, r2 = 2;
    bool prev_out_pending = false;
    uint32_t b = 0;

    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t ho1 = v - cum[b];
        uint32_t u = b * Ho1 + ho1;
        bool need_prev = (v == v_start && ho1 > 0);

        // 1. Update 3-row L1 ring from cb_x0
        uint32_t row_addrs[3];
        if (ho1 == 0) {
            // Row 0 is out-of-bounds (-1): flag as 0 (will read zero_noc_addr)
            r0 = 0; r1 = 1; r2 = 2;
            row_addrs[0] = 0;
            // Pop ho0 = 0 into r1
            cb_wait_front(cb_x0, 16);
            noc_async_read(get_noc_addr(get_read_ptr(cb_x0)), ring_slot[r1], ROW0_BYTES);
            noc_async_read_barrier();
            cb_pop_front(cb_x0, 16);
            row_addrs[1] = ring_slot[r1];
            // Pop ho0 = 1 into r2
            cb_wait_front(cb_x0, 16);
            noc_async_read(get_noc_addr(get_read_ptr(cb_x0)), ring_slot[r2], ROW0_BYTES);
            noc_async_read_barrier();
            cb_pop_front(cb_x0, 16);
            row_addrs[2] = ring_slot[r2];
        } else if (need_prev) {
            r0 = 0; r1 = 1; r2 = 2;
            for (uint32_t k = 0; k < 3; ++k) {
                cb_wait_front(cb_x0, 16);
                noc_async_read(get_noc_addr(get_read_ptr(cb_x0)), ring_slot[k], ROW0_BYTES);
                noc_async_read_barrier();
                cb_pop_front(cb_x0, 16);
                row_addrs[k] = ring_slot[k];
            }
        } else {
            // Rolling reuse: previous r2 (2*(ho1-1)+1 == 2*ho1-1) becomes new r0!
            uint32_t old_r0 = r0, old_r1 = r1, old_r2 = r2;
            r0 = old_r2;
            r1 = old_r0;
            r2 = old_r1;
            row_addrs[0] = ring_slot[r0];
            // Pop ho0 = 2*ho1 into r1
            cb_wait_front(cb_x0, 16);
            noc_async_read(get_noc_addr(get_read_ptr(cb_x0)), ring_slot[r1], ROW0_BYTES);
            noc_async_read_barrier();
            cb_pop_front(cb_x0, 16);
            row_addrs[1] = ring_slot[r1];
            // Pop ho0 = 2*ho1+1 into r2
            cb_wait_front(cb_x0, 16);
            noc_async_read(get_noc_addr(get_read_ptr(cb_x0)), ring_slot[r2], ROW0_BYTES);
            noc_async_read_barrier();
            cb_pop_front(cb_x0, 16);
            row_addrs[2] = ring_slot[r2];
        }

        // 2. Gather 9 DW taps from row_addrs[0..2] into cb_tap -> TRISC
        for (uint32_t kh = 0; kh < 3; ++kh) {
            uint32_t src_row = row_addrs[kh];
            uint64_t src_row_noc = src_row ? get_noc_addr(src_row) : 0;
            for (uint32_t kw = 0; kw < 3; ++kw) {
                cb_reserve_back(cb_tap, 8);
                uint32_t tap_l1 = get_write_ptr(cb_tap);
                if (src_row == 0) {
                    for (uint32_t wo = 0; wo < Wo1; ++wo) {
                        noc_async_read(zero_noc_addr, tap_l1 + wo * PIX_BYTES, PIX_BYTES);
                    }
                } else {
                    for (uint32_t wo = 0; wo < Wo1; ++wo) {
                        uint32_t dst_addr = tap_l1 + wo * PIX_BYTES;
                        int32_t wi = (int32_t)(2 * wo) + (int32_t)kw - 1;
                        if (wi >= 0 && wi < (int32_t)Wo0) {
                            noc_async_read(src_row_noc + (uint32_t)wi * PIX_BYTES, dst_addr, PIX_BYTES);
                        } else {
                            noc_async_read(zero_noc_addr, dst_addr, PIX_BYTES);
                        }
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_tap, 8);
            }
        }

        // 3. Flush previous unit's cb_out DRAM write (overlapped!), then issue current unit's write!
        if (prev_out_pending) {
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 8);
            prev_out_pending = false;
        }
        cb_wait_front(cb_out, 8);
        uint32_t out_l1 = get_read_ptr(cb_out);
        uint32_t pix0 = u * 32;
        for (uint32_t p = 0; p < 32; ++p) {
            noc_async_write_page(pix0 + p, out_acc, out_l1 + p * PIX_BYTES);
        }
        prev_out_pending = true;
    }
    if (prev_out_pending) {
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 8);
    }
    noc_async_write_barrier();
}
