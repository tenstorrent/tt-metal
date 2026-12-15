// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder Concat Heads (L1 TILE -> L1 TILE, zero untilize/tilize!):
// Input:  o   [1, B_dec, H, hd] TILE BF16 in L1 (padded [1, B_dec, 32, hd], page_id = b*hd_t + c)
// Output: out [1, 1, B_dec, H*hd] TILE BF16 in L1 (padded [1, 1, Mt*32, H*hd], page_id = mt*Wt + wt)
// Each output tile (mt, wt=h*hd_t+c) gathers row h from 32 users b=mt*32..mt*32+31 directly over L1 NoC.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(3);

    constexpr uint32_t B_dec = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t hd_t = get_compile_time_arg_val(2);  // 4
    constexpr uint32_t Wt = H * hd_t;                       // 32

    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_buf = tt::CBIndex::c_0;  // 2 tiles double-buffered
    const uint32_t tile_bytes = get_tile_size(cb_id_buf);

    const auto s_in = TensorAccessor(in_args, in_addr);
    const auto s_out = TensorAccessor(out_args, out_addr);

    CircularBuffer cb_buf(cb_id_buf);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint32_t tid = start_tile + t;
        const uint32_t mt = tid / Wt;
        const uint32_t wt = tid - mt * Wt;
        const uint32_t h = wt / hd_t;
        const uint32_t c = wt - h * hd_t;

        cb_buf.reserve_back(1);
        const uint32_t l1 = cb_buf.get_write_ptr();

        const uint32_t b_base = mt * 32;
        if (b_base + 32 > B_dec) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
            for (uint32_t k = 0; k < 512; ++k) {
                p[k] = 0;
            }
        }

        const uint32_t src_off0 = h * 32;
        const uint32_t src_off1 = 512 + h * 32;
        const uint32_t r_max = (b_base + 32 <= B_dec) ? 32 : (B_dec - b_base);

        for (uint32_t r = 0; r < r_max; ++r) {
            const uint32_t in_page = (b_base + r) * hd_t + c;
            const uint32_t dst_f0 = (r < 16) ? (r * 32) : (1024 + (r - 16) * 32);
            noc_async_read(s_in.get_noc_addr(in_page, src_off0), l1 + dst_f0, 32);
            noc_async_read(s_in.get_noc_addr(in_page, src_off1), l1 + dst_f0 + 512, 32);
        }
        noc_async_read_barrier();

        noc_async_write(l1, s_out.get_noc_addr(tid), tile_bytes);
        noc_async_writes_flushed();
        cb_buf.push_back(1);
        cb_buf.wait_front(1);
        cb_buf.pop_front(1);
    }
    noc_async_write_barrier();
}
