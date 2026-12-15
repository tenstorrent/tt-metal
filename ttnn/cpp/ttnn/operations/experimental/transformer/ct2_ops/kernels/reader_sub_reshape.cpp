// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Dual-NOC Reader + Upper-Half (f=8..15) Writer for ct2_sub_reshape_mask:
// - Streams 16-tile chunks of y_pw [1,1,B*Tp*16,256] DRAM into double-buffered 32-tile cb_in.
// - Immediately pushes cb_in so BRISC blasts f=0..7 on NOC0 while NCRISC blasts f=8..15 on NOC1 in parallel!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t T_TILES  = get_compile_time_arg_val(0);  // Tp / 32 (12..14)
    constexpr uint32_t TV_BYTES = get_compile_time_arg_val(1);  // B * 4 (40)
    constexpr auto in_args  = TensorAccessorArgs<2>();
    constexpr auto tv_args  = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<tv_args.next_compile_time_args_offset()>();

    const uint32_t in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t tv_addr  = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t start_u  = get_arg_val<uint32_t>(3);
    const uint32_t num_u    = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_in     = tt::CBIndex::c_0;  // 32 tiles (double-buffered 2x16)
    constexpr uint32_t cb_tv     = tt::CBIndex::c_1;  // 1 page (tv_lens)
    constexpr uint32_t cb_zero_r = tt::CBIndex::c_3;  // 1 zeroed tile (private to NCRISC)
    constexpr uint32_t tile_bytes = 2048u;

    const auto in_acc  = TensorAccessor(in_args,  in_addr,  tile_bytes);
    const auto tv_acc  = TensorAccessor(tv_args,  tv_addr,  TV_BYTES);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    // Prepare 1 zeroed tile for masked rows/tiles on NCRISC
    const uint32_t zero_l1 = get_write_ptr(cb_zero_r);
    {
        uint32_t* zp = reinterpret_cast<uint32_t*>(zero_l1);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 512u; ++i) {
            zp[i] = 0u;
        }
    }

    // Read tv_lens once into cb_tv and share with writer
    cb_reserve_back(cb_tv, 1);
    const uint32_t tv_l1 = get_write_ptr(cb_tv);
    noc_async_read_page(0, tv_acc, tv_l1);
    noc_async_read_barrier();
    const volatile tt_l1_ptr int32_t* tv_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(tv_l1);
    cb_push_back(cb_tv, 1);

    const uint32_t end_u = start_u + num_u;
    for (uint32_t u = start_u; u < end_u; ++u) {
        const uint32_t tr = u >> 3;
        const uint32_t c_tile = u & 7u;
        const uint32_t b = tr / T_TILES;
        const int32_t lt0 = static_cast<int32_t>((tr - b * T_TILES) * 32u);
        const int32_t tv = tv_ptr[b];
        const uint32_t n_valid = (lt0 >= tv) ? 0u : ((lt0 + 32 <= tv) ? 32u : static_cast<uint32_t>(tv - lt0));

        cb_reserve_back(cb_in, 16);
        const uint32_t in_base = get_write_ptr(cb_in);
        if (n_valid > 0u) {
            uint32_t dst = in_base;
            uint32_t in_tile = (tr << 7) + c_tile;  // (tr * 16) * 8 + c_tile
            for (uint32_t k = 0; k < 16u; ++k) {
                noc_async_read_page(in_tile, in_acc, dst);
                in_tile += 8u;
                dst += tile_bytes;
            }
            noc_async_read_barrier();
        }
        // Wake BRISC immediately to blast f=0..7 on opposite NOC while we blast f=8..15 here!
        cb_push_back(cb_in, 16);

        const uint32_t out_tile_base = (tr << 7) + c_tile;
        if (n_valid == 0u) {
            for (uint32_t f = 8u; f < 16u; ++f) {
                noc_async_write_page(out_tile_base + (f << 3), out_acc, zero_l1);
            }
        } else if (n_valid == 32u) {
            for (uint32_t f = 8u; f < 16u; ++f) {
                const uint64_t dst_noc = out_acc.get_noc_addr(out_tile_base + (f << 3));
                const uint32_t dst_addr = static_cast<uint32_t>(dst_noc & 0xFFFFFFFFULL);
                noc_async_write_one_packet_set_state(dst_noc, 32);
                const uint32_t f_off = f << 5;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t st = in_base + (k << 11) + f_off;
                    const uint32_t d_ev = dst_addr + (k << 6);
                    const uint32_t d_od = d_ev + 32u;
                    noc_async_write_one_packet_with_state<false>(st,        d_ev);
                    noc_async_write_one_packet_with_state<false>(st + 512,  d_ev + 512);
                    noc_async_write_one_packet_with_state<false>(st + 1024, d_od);
                    noc_async_write_one_packet_with_state<false>(st + 1536, d_od + 512);
                }
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t st = in_base + ((k + 8u) << 11) + f_off;
                    const uint32_t d_ev = dst_addr + 1024u + (k << 6);
                    const uint32_t d_od = d_ev + 32u;
                    noc_async_write_one_packet_with_state<false>(st,        d_ev);
                    noc_async_write_one_packet_with_state<false>(st + 512,  d_ev + 512);
                    noc_async_write_one_packet_with_state<false>(st + 1024, d_od);
                    noc_async_write_one_packet_with_state<false>(st + 1536, d_od + 512);
                }
            }
            noc_async_writes_flushed();
        } else {
            for (uint32_t f = 8u; f < 16u; ++f) {
                const uint64_t dst_noc = out_acc.get_noc_addr(out_tile_base + (f << 3));
                const uint32_t dst_addr = static_cast<uint32_t>(dst_noc & 0xFFFFFFFFULL);
                noc_async_write_one_packet_set_state(dst_noc, 32);
                const uint32_t f_off = f << 5;
                for (uint32_t i = 0; i < n_valid; ++i) {
                    const uint32_t k = i >> 1;
                    const uint32_t odd = i & 1u;
                    const uint32_t s0 = in_base + (k << 11) + (odd ? 1024u : 0u) + f_off;
                    const uint32_t d0 = dst_addr + ((i < 16u) ? (i << 5) : (1024u + ((i - 16u) << 5)));
                    noc_async_write_one_packet_with_state<false>(s0,       d0);
                    noc_async_write_one_packet_with_state<false>(s0 + 512, d0 + 512);
                }
                for (uint32_t i = n_valid; i < 32u; ++i) {
                    const uint32_t d0 = dst_addr + ((i < 16u) ? (i << 5) : (1024u + ((i - 16u) << 5)));
                    noc_async_write_one_packet_with_state<false>(zero_l1, d0);
                    noc_async_write_one_packet_with_state<false>(zero_l1, d0 + 512);
                }
            }
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}
