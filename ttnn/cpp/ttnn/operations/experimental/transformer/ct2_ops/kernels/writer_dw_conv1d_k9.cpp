// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Batched half-column writer + local cb_P synthesizer for ct2_dw_conv1d_k9_silu:
// - At t=0, BRISC synthesizes all 16 constant 0/1 shift tiles into cb_P locally in L1
//   (zero cross-core NOC traffic, running 100% in parallel with NCRISC reading w/b/col!).
// - Issues all blk (7) NOC writes back-to-back per half-unit.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void set_bf16_tile_one(uint32_t tile_addr, uint32_t r, uint32_t c) {
    const uint32_t face = ((r >> 4) << 1) | (c >> 4);
    const uint32_t idx = (face << 8) | ((r & 15u) << 4) | (c & 15u);
    reinterpret_cast<uint16_t*>(tile_addr)[idx] = 0x3f80u;
}

void kernel_main() {
    const uint32_t out_addr   = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);

    constexpr uint32_t Ht      = get_compile_time_arg_val(0);
    constexpr uint32_t Ct      = get_compile_time_arg_val(1);
    constexpr uint32_t Ht_half = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    const auto dst = TensorAccessor(out_args, out_addr);

    constexpr uint32_t cb_P   = 3;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t bf16_tile = 2048u;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr uint32_t n_halves = (Ht > Ht_half) ? 2u : 1u;
    constexpr uint32_t blk_max  = (Ht_half < 7u) ? Ht_half : 7u;
    const uint8_t wn = static_cast<uint8_t>((my_y[0] & 1u) ^ 1u);

    // Synthesize 16 shift-matrix tiles locally in L1 while NCRISC reads tv/w/b/col!
    cb_reserve_back(cb_P, 16);
    const uint32_t p_base = get_write_ptr(cb_P);
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, wn);
    for (uint32_t off = 0; off < 16u * bf16_tile; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros_noc, p_base + off, MEM_ZEROS_SIZE, wn);
    }
    noc_async_read_barrier(wn);
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t shift_back = 4u - j;  // 4, 3, 2, 1 (s = -4..-1)
        const uint32_t t_same = p_base + (2u * j) * bf16_tile;
        const uint32_t t_prev = p_base + (2u * j + 1u) * bf16_tile;
        for (uint32_t r = 0; r < 32u; ++r) {
            if (r >= shift_back) {
                set_bf16_tile_one(t_same, r, r - shift_back);
            } else {
                set_bf16_tile_one(t_prev, r, 32u + r - shift_back);
            }
        }
    }
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t shift_fwd = j + 1u;  // 1, 2, 3, 4 (s = +1..+4)
        const uint32_t t_same = p_base + (8u + 2u * j) * bf16_tile;
        const uint32_t t_next = p_base + (8u + 2u * j + 1u) * bf16_tile;
        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t src = r + shift_fwd;
            if (src < 32u) {
                set_bf16_tile_one(t_same, r, src);
            } else {
                set_bf16_tile_one(t_next, r, src - 32u);
            }
        }
    }
    cb_push_back(cb_P, 16);

    for (uint32_t i = 0; i < unit_count; ++i) {
        const uint32_t u = unit_start + i;
        const uint32_t half = (n_halves == 2) ? (u & 1u) : 0u;
        const uint32_t bc = (n_halves == 2) ? (u >> 1u) : u;
        const uint32_t b = bc / Ct;
        const uint32_t c_tile = bc % Ct;
        const uint32_t t_start = half * Ht_half;
        const uint32_t h_len = (half == 0) ? Ht_half : (Ht - Ht_half);

        for (uint32_t base = 0; base < h_len; base += 7) {
            const uint32_t blk = (base + 7 <= h_len) ? 7u : (h_len - base);
            cb_wait_front(cb_out, blk_max);
            uint32_t l1_ptr = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < blk; ++k) {
                uint32_t gt = t_start + base + k;
                uint32_t page_id = (b * Ht + gt) * Ct + c_tile;
                noc_async_write(l1_ptr + k * tile_bytes, dst.get_noc_addr(page_id, 0, wn), tile_bytes, wn);
            }
            noc_async_writes_flushed(wn);
            cb_pop_front(cb_out, blk_max);
        }
    }
    noc_async_write_barrier(wn);
}
