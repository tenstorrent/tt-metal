// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder QKV Head-Gather Reader (v3 - Multi-User-Per-Core U + Double-Buffered cb_x!):
// Runs on n_cores (U = B_dec / n_cores users per core). Loads q_norm_w and fills cb_ones ONCE,
// then streams U users' Q heads (H=8) from L1 TILE [1,1,B_dec,q_wt*32] into double-buffered cb_x!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);      // 8
    constexpr uint32_t hd_t = get_compile_time_arg_val(1);   // 4 (hd=128)
    constexpr uint32_t q_wt = get_compile_time_arg_val(2);   // total width tiles of q_lin (or fused qkv_lin)
    constexpr uint32_t q_off = get_compile_time_arg_val(3);  // starting tile-col offset of Q (0)
    constexpr uint32_t U = get_compile_time_arg_val(4);      // users per core (1, 2, 3, ...)

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t qn_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_start = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_id_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_id_qn = tt::CBIndex::c_1;
    constexpr uint32_t cb_id_ones = tt::CBIndex::c_2;

    const uint32_t tile_bytes = get_tile_size(cb_id_x);

    constexpr auto q_args = TensorAccessorArgs<5>();
    constexpr auto qn_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();

    const auto s_q = TensorAccessor(q_args, q_addr);
    const auto s_qn = TensorAccessor(qn_args, qn_addr);

    CircularBuffer cb_x(cb_id_x);
    CircularBuffer cb_qn(cb_id_qn);
    CircularBuffer cb_ones(cb_id_ones);

    // Issue qn read once, overlapped with user 0 Q gather + cb_ones fill!
    cb_qn.reserve_back(hd_t);
    cb_ones.reserve_back(1);
    uint32_t qn_l1 = cb_qn.get_write_ptr();
    for (uint32_t c = 0; c < hd_t; ++c) {
        noc_async_read(s_qn.get_noc_addr(c), qn_l1 + c * tile_bytes, tile_bytes);
    }

    for (uint32_t lu = 0; lu < U; ++lu) {
        const uint32_t b = b_start + lu;
        const uint32_t mt = b >> 5;
        const uint32_t r = b & 31;
        const uint32_t f_off = (r >= 16) ? 1024 : 0;
        const uint32_t f_row_off = f_off + (r & 15) * 32;

        cb_x.reserve_back(hd_t);
        const uint32_t dst_l1 = cb_x.get_write_ptr();
        const uint32_t row_tile_base = mt * q_wt + q_off;
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t h_off = h * 32;
            for (uint32_t c = 0; c < hd_t; ++c) {
                const uint32_t page_id = row_tile_base + h * hd_t + c;
                const uint32_t tile_dst = dst_l1 + c * tile_bytes;
                noc_async_read(s_q.get_noc_addr(page_id, f_row_off), tile_dst + h_off, 32);
                noc_async_read(s_q.get_noc_addr(page_id, f_row_off + 512), tile_dst + 512 + h_off, 32);
            }
        }

        if (lu == 0) {
            // Fill cb_ones while DRAM/L1 NoC reads are in flight
            volatile tt_l1_ptr uint32_t* ones_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_ones.get_write_ptr());
#pragma GCC unroll 8
            for (uint32_t k = 0; k < 512; ++k) {
                ones_u32[k] = 0x3F803F80u;
            }
        }

        noc_async_read_barrier();
        if (lu == 0) {
            cb_qn.push_back(hd_t);
            cb_ones.push_back(1);
        }
        cb_x.push_back(hd_t);
    }
}
