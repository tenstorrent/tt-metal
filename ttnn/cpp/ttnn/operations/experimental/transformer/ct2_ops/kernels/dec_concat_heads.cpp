// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused decoder head concatenation (pure L1 TILE-to-TILE data movement, zero compute):
// Converts SDPA decode output o_in [1, B_dec, 32, 128] L1 TILE -> o_out [1, 1, B_pad, H*128] L1 TILE,
// zero-padding rows [B_dec .. B_pad-1].

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void zero_tile(uint32_t addr) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < 512; ++i) {
        p[i] = 0;
    }
}

void kernel_main() {
    constexpr uint32_t B_DEC = get_compile_time_arg_val(0);
    constexpr uint32_t WT_OUT = get_compile_time_arg_val(1);  // H * 4 = 32

    constexpr auto in_args  = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr    = get_arg_val<uint32_t>(0);
    const uint32_t out_addr   = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_buf = tt::CBIndex::c_0;  // 2 tiles double-buffered
    constexpr uint32_t tile_bytes = 2048;

    const auto in_acc  = TensorAccessor(in_args,  in_addr,  tile_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    cb_reserve_back(cb_buf, 2);
    const uint32_t buf_base = get_write_ptr(cb_buf);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tile_idx = start_tile + i;
        const uint32_t tr = tile_idx / WT_OUT;
        const uint32_t tc = tile_idx % WT_OUT;
        const uint32_t h = tc >> 2;
        const uint32_t k = tc & 3;
        const uint32_t src_r0 = h * 32;
        const uint32_t src_r1 = 512 + h * 32;
        const uint32_t l1_tile = buf_base + (i & 1) * tile_bytes;

        const uint32_t b_start = tr * 32;
        const uint32_t n_valid = (b_start + 32 <= B_DEC) ? 32 : (b_start < B_DEC ? (B_DEC - b_start) : 0);

        // Wait for any previous write from this ping-pong slot before overwriting it
        if (i >= 2) {
            noc_async_write_barrier();
        }
        if (n_valid < 32) {
            zero_tile(l1_tile);
        }

        for (uint32_t r = 0; r < n_valid; ++r) {
            const uint32_t b = b_start + r;
            const uint64_t src_noc = in_acc.get_noc_addr(b * 4 + k);
            const uint32_t dst_off0 = (r < 16) ? (r * 32) : (1024 + (r - 16) * 32);
            const uint32_t dst_off1 = dst_off0 + 512;
            noc_async_read(src_noc + src_r0, l1_tile + dst_off0, 32);
            noc_async_read(src_noc + src_r1, l1_tile + dst_off1, 32);
        }
        noc_async_read_barrier();
        noc_async_write_page(tile_idx, out_acc, l1_tile);
    }
    noc_async_write_barrier();
}
