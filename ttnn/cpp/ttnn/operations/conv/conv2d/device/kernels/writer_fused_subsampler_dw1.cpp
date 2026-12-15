// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Subsampler Stage 2 Writer:
// Writes [B, 1, 7168, 256] TILE output and applies mask2 (handles both full-masked pairs and odd-L3 half-masked pair!).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t lens_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_pair = get_arg_val<uint32_t>(2);
    const uint32_t num_pairs = get_arg_val<uint32_t>(3);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t P_per_b = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr auto lens_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_id_zero = tt::CBIndex::c_5;

    const uint32_t tile_bytes = get_tile_size(cb_id_out);
    constexpr uint32_t lens_row_bytes = 64;

    const auto s_out = TensorAccessor(out_args, out_addr);
    const auto s_lens = TensorAccessor(lens_args, lens_addr);

    CircularBuffer cb_out(cb_id_out);
    CircularBuffer cb_zero(cb_id_zero);

    cb_zero.reserve_back(2);
    const uint32_t zero_l1 = cb_zero.get_write_ptr();
    for (uint32_t b = 0; b < B; ++b) {
        noc.async_read(s_lens, CoreLocalMem<uint32_t>(zero_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
    }
    noc.async_read_barrier();

    volatile tt_l1_ptr uint32_t* lens_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
    uint32_t L3_arr[64];
    for (uint32_t b = 0; b < B; ++b) {
        L3_arr[b] = lens_ptr[b * 16 + 3];
    }
    for (uint32_t k = 0; k < 512; ++k) {
        lens_ptr[k] = 0;
    }

    bool has_prev = false;
    for (uint32_t i = 0; i < num_pairs; ++i) {
        const uint32_t pair_id = start_pair + i;
        const uint32_t b = pair_id / P_per_b;
        const uint32_t p = pair_id - b * P_per_b;
        const uint32_t h3_a = p << 1;
        const uint32_t L3 = L3_arr[b];
        const bool a_valid = (h3_a < L3);
        const bool b_valid = (h3_a + 1 < L3);
        const uint32_t out_page_base = pair_id * 8;

        cb_out.wait_front(has_prev ? 16 : 8);
        if (has_prev) {
            noc.async_writes_flushed();
            cb_out.pop_front(8);
        }
        const uint32_t l1_addr = cb_out.get_read_ptr();
        if (a_valid && !b_valid) {
            // Odd L3 boundary: zero rows 16..31 (Faces 2 and 3)
            if (tile_bytes == 1088) {
                for (uint32_t j = 0; j < 8; ++j) {
                    const uint32_t tbase = l1_addr + j * tile_bytes;
                    volatile tt_l1_ptr uint32_t* t_exp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tbase + 32);
                    for (uint32_t k = 0; k < 8; ++k) {
                        t_exp[k] = 0;
                    }
                    volatile tt_l1_ptr uint32_t* t_man = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tbase + 576);
                    for (uint32_t k = 0; k < 128; ++k) {
                        t_man[k] = 0;
                    }
                }
            } else {
                for (uint32_t j = 0; j < 8; ++j) {
                    volatile tt_l1_ptr uint32_t* t_bot =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr + j * tile_bytes + 1024);
                    for (uint32_t k = 0; k < 256; ++k) {
                        t_bot[k] = 0;
                    }
                }
            }
        }
        for (uint32_t j = 0; j < 8; ++j) {
            uint32_t src_addr = a_valid ? (l1_addr + j * tile_bytes) : zero_l1;
            noc.async_write(
                CoreLocalMem<uint32_t>(src_addr),
                s_out,
                tile_bytes,
                {},
                {.page_id = out_page_base + j});
        }
        has_prev = true;
    }
    if (has_prev) {
        noc.async_write_barrier();
        cb_out.pop_front(8);
    }
}
