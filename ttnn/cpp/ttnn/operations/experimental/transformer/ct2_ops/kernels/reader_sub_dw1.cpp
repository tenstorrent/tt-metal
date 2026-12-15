// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void zero_l1_bytes(uint32_t l1_addr, uint32_t nbytes) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    uint32_t nwords = nbytes >> 2;
    for (uint32_t i = 0; i < nwords; ++i) {
        p[i] = 0;
    }
}

template <typename Acc>
static FORCE_INLINE void load_resident_tiles(uint32_t cb_id, const Acc& acc, uint32_t n_tiles, uint32_t tile_bytes) {
    cb_reserve_back(cb_id, n_tiles);
    uint32_t addr = get_write_ptr(cb_id);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        noc_async_read(acc.get_noc_addr(t), addr, tile_bytes);
        addr += tile_bytes;
    }
    noc_async_read_barrier();
    cb_push_back(cb_id, n_tiles);
}

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_arg_val<uint32_t>(1);
    const uint32_t wd_addr = get_arg_val<uint32_t>(2);
    const uint32_t bd_addr = get_arg_val<uint32_t>(3);
    const uint32_t l1_addr = get_arg_val<uint32_t>(4);
    const uint32_t unit_start = get_arg_val<uint32_t>(5);
    const uint32_t unit_count = get_arg_val<uint32_t>(6);
    const uint32_t wp1_addr   = get_arg_val<uint32_t>(7);
    const uint32_t bp1_addr   = get_arg_val<uint32_t>(8);

    constexpr uint32_t B             = get_compile_time_arg_val(0);
    constexpr uint32_t H1            = get_compile_time_arg_val(1);
    constexpr uint32_t P             = get_compile_time_arg_val(2);   // H1 / 4 = 224
    constexpr uint32_t Ct            = get_compile_time_arg_val(3);   // 8
    constexpr uint32_t in_tile       = get_compile_time_arg_val(4);
    constexpr uint32_t FUSE_PW       = get_compile_time_arg_val(5);
    constexpr uint32_t WP_TILE_BYTES = get_compile_time_arg_val(6);

    constexpr auto y_args   = TensorAccessorArgs<7>();
    constexpr auto s_args   = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto wd_args  = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto bd_args  = TensorAccessorArgs<wd_args.next_compile_time_args_offset()>();
    constexpr auto l1_args  = TensorAccessorArgs<bd_args.next_compile_time_args_offset()>();
    constexpr auto wp1_args = TensorAccessorArgs<l1_args.next_compile_time_args_offset()>();
    constexpr auto bp1_args = TensorAccessorArgs<wp1_args.next_compile_time_args_offset()>();

    const auto s_y   = TensorAccessor(y_args, y_addr);
    const auto s_s   = TensorAccessor(s_args, s_addr);
    const auto s_wd  = TensorAccessor(wd_args, wd_addr);
    const auto s_bd  = TensorAccessor(bd_args, bd_addr);
    const auto s_l1  = TensorAccessor(l1_args, l1_addr);
    const auto s_wp1 = TensorAccessor(wp1_args, wp1_addr);
    const auto s_bp1 = TensorAccessor(bp1_args, bp1_addr);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_S = 1;
    constexpr uint32_t cb_wd1 = 2;
    constexpr uint32_t cb_bd1 = 3;
    constexpr uint32_t cb_scratch = 5;
    constexpr uint32_t cb_wp1 = 7;
    constexpr uint32_t cb_bp1 = 8;
    constexpr uint32_t bf16_tile = 2048;

    const uint8_t rn = static_cast<uint8_t>(my_y[0] & 1u);
    // Single concurrent NOC burst for l1_lens + S + wd1 + bd1!
    uint32_t scratch_addr = get_write_ptr(cb_scratch);
    noc_async_read(s_l1.get_noc_addr(0, 0, rn), scratch_addr, B * 4, rn);

    cb_reserve_back(cb_S, 6);
    uint32_t s_dst = get_write_ptr(cb_S);
    for (uint32_t t = 0; t < 6; ++t) {
        noc_async_read(s_s.get_noc_addr(t, 0, rn), s_dst + t * in_tile, in_tile, rn);
    }
    cb_reserve_back(cb_wd1, 9 * Ct);
    uint32_t wd_dst = get_write_ptr(cb_wd1);
    for (uint32_t t = 0; t < 9 * Ct; ++t) {
        noc_async_read(s_wd.get_noc_addr(t, 0, rn), wd_dst + t * bf16_tile, bf16_tile, rn);
    }
    cb_reserve_back(cb_bd1, Ct);
    uint32_t bd_dst = get_write_ptr(cb_bd1);
    for (uint32_t t = 0; t < Ct; ++t) {
        noc_async_read(s_bd.get_noc_addr(t, 0, rn), bd_dst + t * bf16_tile, bf16_tile, rn);
    }
    if constexpr (FUSE_PW != 0u) {
        cb_reserve_back(cb_wp1, Ct * Ct);
        uint32_t wp_dst = get_write_ptr(cb_wp1);
        for (uint32_t t = 0; t < Ct * Ct; ++t) {
            noc_async_read(s_wp1.get_noc_addr(t, 0, rn), wp_dst + t * WP_TILE_BYTES, WP_TILE_BYTES, rn);
        }
        cb_reserve_back(cb_bp1, Ct);
        uint32_t bp_dst = get_write_ptr(cb_bp1);
        for (uint32_t t = 0; t < Ct; ++t) {
            noc_async_read(s_bp1.get_noc_addr(t, 0, rn), bp_dst + t * bf16_tile, bf16_tile, rn);
        }
    }
    noc_async_read_barrier(rn);

    int32_t l1_arr[16];
    volatile tt_l1_ptr int32_t* l1_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch_addr);
    for (uint32_t b = 0; b < B; ++b) {
        l1_arr[b] = l1_ptr[b];
    }
    cb_push_back(cb_S, 6);
    cb_push_back(cb_wd1, 9 * Ct);
    cb_push_back(cb_bd1, Ct);
    if constexpr (FUSE_PW != 0u) {
        cb_push_back(cb_wp1, Ct * Ct);
        cb_push_back(cb_bp1, Ct);
    }

    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, rn);
    const uint32_t row_bytes = Ct * in_tile;
    uint32_t prev_b = 0xFFFFFFFFu;
    int32_t prev_h4 = -9999;
    uint32_t prev_r4_l1 = 0u;
    for (uint32_t i = 0; i < unit_count; ++i) {
        uint32_t u = unit_start + i;
        uint32_t b = u / P;
        uint32_t pair = u % P;
        int32_t L1_b = l1_arr[b];
        int32_t h_base = 4 * static_cast<int32_t>(pair) - 1;

        cb_reserve_back(cb_in, 5 * Ct);
        uint32_t dst_base = get_write_ptr(cb_in);
        uint32_t dst_addr = dst_base;
        for (int32_t r = 0; r < 5; ++r) {
            int32_t h1 = h_base + r;
            if (r == 0 && b == prev_b && h1 == prev_h4 && h1 >= 0 && h1 < L1_b) {
                // Carry over row 4 from previous unit in local L1 (-20% DRAM reads!)
                noc_async_read(get_noc_addr(prev_r4_l1, rn), dst_addr, row_bytes, rn);
                dst_addr += row_bytes;
            } else if (h1 >= 0 && h1 < L1_b) {
                uint32_t base_tile = (b * H1 + static_cast<uint32_t>(h1)) * Ct;
                for (uint32_t c = 0; c < Ct; ++c) {
                    noc_async_read(s_y.get_noc_addr(base_tile + c, 0, rn), dst_addr, in_tile, rn);
                    dst_addr += in_tile;
                }
            } else {
                uint32_t off = 0u;
                while (off + MEM_ZEROS_SIZE <= row_bytes) {
                    noc_async_read(zeros_noc, dst_addr + off, MEM_ZEROS_SIZE, rn);
                    off += MEM_ZEROS_SIZE;
                }
                if (off < row_bytes) {
                    noc_async_read(zeros_noc, dst_addr + off, row_bytes - off, rn);
                }
                dst_addr += row_bytes;
            }
        }
        noc_async_read_barrier(rn);
        prev_b = b;
        prev_h4 = h_base + 4;
        prev_r4_l1 = dst_base + 4u * row_bytes;
        cb_push_back(cb_in, 5 * Ct);
    }
}
