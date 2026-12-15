// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-core FPU-Accelerated 2-Stage Tiled Argmax Reader (NCRISC)
// Reads 18-19 full 2KB tiles into cb_in (pipelined BLK=8) for TRISC FPU reduce_tile<MAX, REDUCE_ROW>,
// then scans rows 0..15 (19 tile-maxes + 1 winning tile = 51 comps/row!) into cb_part[0..127].

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE int32_t bf16_to_key(uint32_t u) {
    return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
}

void kernel_main() {
    const uint32_t x_addr       = get_arg_val<uint32_t>(0);
    const uint32_t tr           = get_arg_val<uint32_t>(1);
    const uint32_t start_nt     = get_arg_val<uint32_t>(2);
    const uint32_t num_nt       = get_arg_val<uint32_t>(3);
    const uint32_t n_valid_rows = get_arg_val<uint32_t>(4);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t V  = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();

    constexpr uint32_t cb_in     = 0;
    constexpr uint32_t cb_scaler = 1;
    constexpr uint32_t cb_max    = 2;
    constexpr uint32_t cb_part   = 3;

    const auto x_acc = TensorAccessor(x_args, x_addr);

    // 1. Prepare 1.0f BF16 scaler tile (ALL 4 faces = 512 u32s = 2048B!) for FPU reduce_tile<MAX, REDUCE_ROW>
    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512u; ++i) {
        sc[i] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);

    // 2. Stream num_nt (<= 19) full 2KB tiles into cb_in in blocks of 8 (overlaps with TRISC FPU!)
    const uint32_t in_base = get_write_ptr(cb_in);
    const uint32_t row_tile_base = tr * Nt + start_nt;
    uint32_t t0 = 0;
    while (t0 < num_nt) {
        uint32_t blk = num_nt - t0;
        if (blk > 8u) blk = 8u;
        cb_reserve_back(cb_in, blk);
        uint32_t wr = get_write_ptr(cb_in);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_read_page(row_tile_base + t0 + i, x_acc, wr + i * 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, blk);
        t0 += blk;
    }

    // 3. Wait for TRISC FPU row-maxes of all num_nt tiles
    cb_wait_front(cb_max, num_nt);
    const uint32_t max_base = get_read_ptr(cb_max);
    invalidate_l1_cache();

    // 4. Scan rows 0 .. min(16, n_valid_rows)-1: check num_nt tile-maxes, then 32 elems of winning tile
    const uint32_t r_end = (n_valid_rows < 16u) ? n_valid_rows : 16u;
    volatile tt_l1_ptr uint32_t* part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_part));

    for (uint32_t r = 0; r < r_end; ++r) {
        const uint32_t f0_off = r * 32u;
        int32_t best_tm = -100000;
        uint32_t best_t = 0;
        for (uint32_t t = 0; t < num_nt; ++t) {
            uint32_t u = *reinterpret_cast<const uint16_t*>(max_base + t * 2048u + f0_off);
            int32_t k = bf16_to_key(u);
            if (k > best_tm) {
                best_tm = k;
                best_t = t;
            }
        }
        const uint32_t tile_ptr = in_base + best_t * 2048u;
        const uint32_t col_base = (start_nt + best_t) * 32u;
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(tile_ptr + f0_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(tile_ptr + 512u + f0_off);
        int32_t best_k = -100000;
        uint32_t best_idx = col_base;
        const uint32_t n_valid_c = (col_base + 32u <= V) ? 32u : (col_base < V ? (V - col_base) : 0u);
        const uint32_t c0_end = (n_valid_c < 16u) ? n_valid_c : 16u;
        for (uint32_t c = 0; c < c0_end; ++c) {
            int32_t k = bf16_to_key(p0[c]);
            if (k > best_k) {
                best_k = k;
                best_idx = col_base + c;
            }
        }
        for (uint32_t c = 16u; c < n_valid_c; ++c) {
            int32_t k = bf16_to_key(p1[c - 16u]);
            if (k > best_k) {
                best_k = k;
                best_idx = col_base + c;
            }
        }
        part[r * 2u + 0u] = static_cast<uint32_t>(best_k);
        part[r * 2u + 1u] = best_idx;
    }

    cb_reserve_back(cb_part, 1);
    cb_push_back(cb_part, 1);
}
