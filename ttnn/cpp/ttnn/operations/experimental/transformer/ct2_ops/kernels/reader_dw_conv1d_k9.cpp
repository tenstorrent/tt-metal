// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Half-column reader for ct2_dw_conv1d_k9_silu:
// Splits each Ht=14 column into 2 half-units of Ht_half=7 output tiles (reading only Ht_in=8
// input tiles per half-unit), improving 110-core load balance (max 35 tiles vs 42) and
// double-buffering cb_col/cb_w/cb_b.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void zero_l1_bytes(uint32_t l1_addr, uint32_t nbytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    uint32_t nwords = nbytes >> 2;
    for (uint32_t i = 0; i < nwords; ++i) {
        p[i] = 0;
    }
}

// Zero rows [rem .. 31] inside a 32x32 BF16 TILE (4 faces of 16x16 uint16s).
static FORCE_INLINE void mask_bf16_tile_rows(uint32_t tile_addr, uint32_t rem) {
    uint32_t* p = reinterpret_cast<uint32_t*>(tile_addr);
    if (rem < 16) {
        for (uint32_t r = rem; r < 16; ++r) {
            uint32_t o0 = r * 8;
            uint32_t o1 = 128 + r * 8;
            for (uint32_t k = 0; k < 8; ++k) {
                p[o0 + k] = 0;
                p[o1 + k] = 0;
            }
        }
        for (uint32_t k = 256; k < 512; ++k) {
            p[k] = 0;
        }
    } else {
        for (uint32_t r = rem - 16; r < 16; ++r) {
            uint32_t o2 = 256 + r * 8;
            uint32_t o3 = 384 + r * 8;
            for (uint32_t k = 0; k < 8; ++k) {
                p[o2 + k] = 0;
                p[o3 + k] = 0;
            }
        }
    }
}

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_arg_val<uint32_t>(2);
    const uint32_t p_addr = get_arg_val<uint32_t>(3);
    const uint32_t tv_addr = get_arg_val<uint32_t>(4);
    const uint32_t unit_start = get_arg_val<uint32_t>(5);
    const uint32_t unit_count = get_arg_val<uint32_t>(6);

    constexpr uint32_t B       = get_compile_time_arg_val(0);
    constexpr uint32_t Ht      = get_compile_time_arg_val(1);  // 14
    constexpr uint32_t Ct      = get_compile_time_arg_val(2);  // 24
    constexpr uint32_t Ht_half = get_compile_time_arg_val(3);  // 7
    constexpr uint32_t Ht_in   = get_compile_time_arg_val(4);  // 8 (or Ht if unsplit)

    constexpr auto x_args  = TensorAccessorArgs<5>();
    constexpr auto w_args  = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args  = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto p_args  = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto tv_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const auto s_x  = TensorAccessor(x_args, x_addr);
    const auto s_w  = TensorAccessor(w_args, w_addr);
    const auto s_b  = TensorAccessor(b_args, b_addr);
    (void)p_addr;
    const auto s_tv = TensorAccessor(tv_args, tv_addr);

    constexpr uint32_t cb_col     = 0;
    constexpr uint32_t cb_w       = 1;
    constexpr uint32_t cb_b       = 2;
    constexpr uint32_t cb_P       = 3;
    constexpr uint32_t cb_scratch = 5;
    constexpr uint32_t bf16_tile  = 2048;
    constexpr uint32_t n_halves   = (Ht > Ht_half) ? 2u : 1u;

    const uint8_t rn = static_cast<uint8_t>(my_y[0] & 1u);
    uint32_t scratch_addr = get_write_ptr(cb_scratch);
    noc_async_read(s_tv.get_noc_addr(0, 0, rn), scratch_addr, B * 4, rn);
    noc_async_read_barrier(rn);
    uint32_t tv_arr[16];
    volatile tt_l1_ptr uint32_t* tv_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr);
    for (uint32_t b = 0; b < B; ++b) {
        tv_arr[b] = tv_ptr[b];
    }

    // cb_P (16 sparse 0/1 shift tiles) is synthesized locally in L1 by BRISC (zero NOC traffic!).

    uint32_t last_c_tile = 0xFFFFFFFFu;
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, rn);
    for (uint32_t i = 0; i < unit_count; ++i) {
        uint32_t u = unit_start + i;
        uint32_t half = (n_halves == 2) ? (u & 1u) : 0u;
        uint32_t bc = (n_halves == 2) ? (u >> 1u) : u;
        uint32_t b = bc / Ct;
        uint32_t c_tile = bc % Ct;
        uint32_t tv = tv_arr[b];
        uint32_t in_t0 = (half == 0) ? 0u : (Ht_half - 1u);
        const bool new_c = (c_tile != last_c_tile);
        last_c_tile = c_tile;

        if (new_c) {
            cb_reserve_back(cb_w, 9);
            uint32_t w_dst = get_write_ptr(cb_w);
            for (uint32_t k = 0; k < 9; ++k) {
                noc_async_read(s_w.get_noc_addr(k * Ct + c_tile, 0, rn), w_dst, bf16_tile, rn);
                w_dst += bf16_tile;
            }
            cb_reserve_back(cb_b, 1);
            noc_async_read(s_b.get_noc_addr(c_tile, 0, rn), get_write_ptr(cb_b), bf16_tile, rn);
        }

        cb_reserve_back(cb_col, Ht_in);
        uint32_t col_base = get_write_ptr(cb_col);
        uint32_t boundary_loc = Ht_in;
        uint32_t boundary_rem = 0;
        for (uint32_t loc = 0; loc < Ht_in; ++loc) {
            uint32_t gt = in_t0 + loc;
            if (gt >= Ht) {
                continue;
            }
            uint32_t t_addr = col_base + loc * bf16_tile;
            if (gt * 32 >= tv) {
                for (uint32_t off = 0; off < bf16_tile; off += MEM_ZEROS_SIZE) {
                    noc_async_read(zeros_noc, t_addr + off, MEM_ZEROS_SIZE, rn);
                }
            } else {
                uint32_t page_id = (b * Ht + gt) * Ct + c_tile;
                noc_async_read(s_x.get_noc_addr(page_id, 0, rn), t_addr, bf16_tile, rn);
                if ((gt + 1) * 32 > tv) {
                    boundary_loc = loc;
                    boundary_rem = tv - gt * 32;
                }
            }
        }
        noc_async_read_barrier(rn);
        if (boundary_loc < Ht_in) {
            mask_bf16_tile_rows(col_base + boundary_loc * bf16_tile, boundary_rem);
        }

        if (new_c) {
            cb_push_back(cb_w, 9);
            cb_push_back(cb_b, 1);
        }
        cb_push_back(cb_col, Ht_in);
    }
}
