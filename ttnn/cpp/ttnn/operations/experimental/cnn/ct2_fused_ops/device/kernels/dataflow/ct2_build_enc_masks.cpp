// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

// Pure-dataflow dual-RISC encoder mask generator from sub_lengths_dev (INT32 [3*B]):
//   MODE == 0 (BRISC): builds row_mask_dev [1, 1, B*Tp, 1] BF16 TILE (col 0 = 1.0 if row < L3[b] else 0.0)
//   MODE == 1 (NCRISC): builds attn_mask_small [B, 1, 32, Tp] BF16 TILE (col c = 0.0 if c < L3[b] else -1e9)
void kernel_main() {
    const uint32_t len_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_start = get_arg_val<uint32_t>(2);
    const uint32_t tile_count = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_len_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tile_id = get_compile_time_arg_val(1);
    constexpr uint32_t MODE = get_compile_time_arg_val(2);  // 0 = row_mask, 1 = attn_mask_small
    constexpr uint32_t T_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t len_offset = get_compile_time_arg_val(4);
    constexpr uint32_t len_total_elems = get_compile_time_arg_val(5);
    constexpr uint32_t neg_inf_bf16 = get_compile_time_arg_val(6);  // uint16 bit pattern of bf16(-1e9)

    constexpr auto len_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<len_args.next_compile_time_args_offset()>();

    const auto slen = TensorAccessor(len_args, len_addr);
    const auto sout = TensorAccessor(out_args, out_addr);
    const Noc noc;

    CircularBuffer cb_len(cb_len_id);
    CircularBuffer cb_tile(cb_tile_id);

    // Read all 3*B int32 lengths once
    cb_len.reserve_back(1);
    noc.async_read(slen, cb_len, len_total_elems * 4, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr int32_t* lp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_len.get_write_ptr());
    int32_t L3[16];
    const uint32_t max_b = (len_total_elems > len_offset) ? (len_total_elems - len_offset) : 0;
    for (uint32_t b = 0; b < max_b && b < 16; ++b) {
        L3[b] = lp[len_offset + b];
    }
    cb_len.push_back(1);
    cb_len.wait_front(1);
    cb_len.pop_front(1);

    constexpr uint32_t TILE_BYTES = 2048;
    for (uint32_t i = 0; i < tile_count; ++i) {
        const uint32_t pid = tile_start + i;
        const uint32_t b = pid / T_tiles;
        const uint32_t t = pid % T_tiles;
        const int32_t valid_len = L3[b];
        const int32_t base_idx = static_cast<int32_t>(t * 32);

        cb_tile.reserve_back(1);
        volatile tt_l1_ptr uint32_t* p32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_tile.get_write_ptr());
        if constexpr (MODE == 0) {
            // row_mask_dev [1, 1, B*Tp, 1] BF16 TILE: zero all 512 u32 words, set col 0 of valid rows to 1.0f (0x3F80)
            for (uint32_t k = 0; k < 512; ++k) {
                p32[k] = 0u;
            }
            volatile tt_l1_ptr uint16_t* p16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb_tile.get_write_ptr());
            for (uint32_t r = 0; r < 16; ++r) {
                if (base_idx + static_cast<int32_t>(r) < valid_len) {
                    p16[r * 16] = 0x3F80u;
                }
                if (base_idx + 16 + static_cast<int32_t>(r) < valid_len) {
                    p16[512 + r * 16] = 0x3F80u;
                }
            }
        } else {
            // attn_mask_small [B, 1, 32, Tp] BF16 TILE: every row gets identical 32 column mask values (0.0 or -1e9)
            uint32_t wL[8];
            uint32_t wR[8];
            for (uint32_t c = 0; c < 8; ++c) {
                const uint16_t l0 = (base_idx + static_cast<int32_t>(2 * c + 0) < valid_len) ? 0u : static_cast<uint16_t>(neg_inf_bf16);
                const uint16_t l1 = (base_idx + static_cast<int32_t>(2 * c + 1) < valid_len) ? 0u : static_cast<uint16_t>(neg_inf_bf16);
                wL[c] = static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16);
                const uint16_t r0 = (base_idx + 16 + static_cast<int32_t>(2 * c + 0) < valid_len) ? 0u : static_cast<uint16_t>(neg_inf_bf16);
                const uint16_t r1 = (base_idx + 16 + static_cast<int32_t>(2 * c + 1) < valid_len) ? 0u : static_cast<uint16_t>(neg_inf_bf16);
                wR[c] = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
            }
            // Face 0 (words 0..127) and Face 2 (words 256..383): cols 0..15
            // Face 1 (words 128..255) and Face 3 (words 384..511): cols 16..31
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t off0 = r * 8;
                const uint32_t off1 = 128 + off0;
                const uint32_t off2 = 256 + off0;
                const uint32_t off3 = 384 + off0;
                for (uint32_t c = 0; c < 8; ++c) {
                    p32[off0 + c] = wL[c];
                    p32[off2 + c] = wL[c];
                    p32[off1 + c] = wR[c];
                    p32[off3 + c] = wR[c];
                }
            }
        }
        cb_tile.push_back(1);
        cb_tile.wait_front(1);
        noc.async_write(cb_tile, sout, TILE_BYTES, {.offset_bytes = 0}, {.page_id = pid, .offset_bytes = 0});
        noc.async_writes_flushed();
        cb_tile.pop_front(1);
    }
    noc.async_write_barrier();
}
