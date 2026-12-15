// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Dual-NOC Lower-Half (f=0..7) Writer for ct2_sub_reshape_mask:
// Uses hardware NOC one-packet-with-state writes on NOC0 concurrently with NCRISC writing f=8..15 on NOC1!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t T_TILES = get_compile_time_arg_val(0);  // Tp / 32 (12..14)
    constexpr auto out_args = TensorAccessorArgs<1>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_u  = get_arg_val<uint32_t>(1);
    const uint32_t num_u    = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_in   = tt::CBIndex::c_0;   // 32 tiles
    constexpr uint32_t cb_tv   = tt::CBIndex::c_1;   // 1 page
    constexpr uint32_t cb_zero = tt::CBIndex::c_2;   // 1 zeroed tile
    constexpr uint32_t tile_bytes = 2048u;

    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    // Prepare 1 zeroed tile for masked rows/tiles
    cb_reserve_back(cb_zero, 1);
    const uint32_t zero_l1 = get_write_ptr(cb_zero);
    {
        uint32_t* zp = reinterpret_cast<uint32_t*>(zero_l1);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 512u; ++i) {
            zp[i] = 0u;
        }
    }

    // Wait for tv_lens from reader
    cb_wait_front(cb_tv, 1);
    const volatile tt_l1_ptr int32_t* tv_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(get_read_ptr(cb_tv));

    const uint32_t end_u = start_u + num_u;
    for (uint32_t u = start_u; u < end_u; ++u) {
        const uint32_t tr = u >> 3;
        const uint32_t c_tile = u & 7u;
        const uint32_t b = tr / T_TILES;
        const int32_t lt0 = static_cast<int32_t>((tr - b * T_TILES) * 32u);
        const int32_t tv = tv_ptr[b];
        const uint32_t n_valid = (lt0 >= tv) ? 0u : ((lt0 + 32 <= tv) ? 32u : static_cast<uint32_t>(tv - lt0));

        cb_wait_front(cb_in, 16);
        const uint32_t in_base = get_read_ptr(cb_in);
        const uint32_t out_tile_base = (tr << 7) + c_tile;  // tr * 128 + c_tile

        if (n_valid == 0u) {
            for (uint32_t f = 0; f < 8u; ++f) {
                noc_async_write_page(out_tile_base + (f << 3), out_acc, zero_l1);
            }
        } else if (n_valid == 32u) {
            for (uint32_t f = 0; f < 8u; ++f) {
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
            for (uint32_t f = 0; f < 8u; ++f) {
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
        cb_pop_front(cb_in, 16);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_tv, 1);
}
