// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Subsampler DW2D+PW+SiLU+Mask Direct-TILE Writer (BRISC)
// Optimizations:
//   1. Exact dynamic valid-only work partitioning across all 110 cores (<=1 unit imbalance for ANY L2[0..B-1]!).
//   2. Precomputed 110-bank NOC base LUT eliminates 128 software mod-110 divisions per row!
//   3. Bulk 2KB tile zeroing for masked tile-rows (64x fewer NOC writes, bit-exact masking!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t L_addr   = get_arg_val<uint32_t>(1);
    const uint32_t core_id  = get_arg_val<uint32_t>(2);
    const uint32_t n_cores  = get_arg_val<uint32_t>(3);

    constexpr uint32_t Ho            = get_compile_time_arg_val(0);
    constexpr uint32_t Wo            = get_compile_time_arg_val(1);
    constexpr uint32_t ROWS_PER_UNIT = get_compile_time_arg_val(2);
    constexpr uint32_t B_VAL         = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto L_args   = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_out  = 16;
    constexpr uint32_t cb_wscr = 17; // 2048B zero tile + 128B L_pair
    constexpr uint32_t PIX_BYTES = 512;
    constexpr uint32_t ZERO_TILE_BYTES = 2048;
    constexpr uint32_t WT = Wo * 8u; // 128 tile columns
    constexpr uint32_t NBANKS = 110u;
    constexpr uint32_t T_TILES = Ho / 32u; // 14

    const auto out_acc = TensorAccessor(out_args, out_addr);
    const auto L_acc   = TensorAccessor(L_args, L_addr);

    uint32_t wscr_l1 = get_write_ptr(cb_wscr);
    uint32_t L_l1 = wscr_l1 + ZERO_TILE_BYTES;
    noc_async_read_page(0, L_acc, L_l1);
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(wscr_l1);
        for (uint32_t i = 0; i < ZERO_TILE_BYTES / 4; ++i) z[i] = 0;
    }
    uint64_t bank_base[NBANKS];
    for (uint32_t bk = 0; bk < NBANKS; ++bk) {
        bank_base[bk] = out_acc.get_noc_addr(bk, 0u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* L_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);

    uint32_t cum[17];
    uint32_t valid_ho_end[16];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L_ptr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho) u_lb = Ho;
        uint32_t vu = (u_lb + ROWS_PER_UNIT - 1u) / ROWS_PER_UNIT;
        valid_ho_end[b] = vu * ROWS_PER_UNIT;
        cum[b + 1] = cum[b] + vu;
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    // 1. Write all assigned valid units (overlapped double-buffered cb_out)
    bool prev_out_pending = false;
    uint32_t b = 0;
    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t ho0 = (v - cum[b]) * ROWS_PER_UNIT;
        int32_t Lb = L_ptr[b];

        if (prev_out_pending) {
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 8);
            prev_out_pending = false;
        }
        cb_wait_front(cb_out, 8);
        uint32_t l1_addr = get_read_ptr(cb_out);
        for (uint32_t dr = 0; dr < ROWS_PER_UNIT; ++dr) {
            uint32_t ho = ho0 + dr;
            bool valid = ((int32_t)ho < Lb);
            uint32_t r = b * Ho + ho;
            uint32_t tr = r >> 5;
            uint32_t ri = r & 31u;
            uint32_t dst_off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
            uint32_t row_tile_base = tr * WT;
            uint32_t q = row_tile_base / NBANKS;
            uint32_t bk = row_tile_base - q * NBANKS;
            uint32_t off = q * 2048u + dst_off0;
            if (valid) {
                uint32_t src_row = l1_addr + dr * Wo * PIX_BYTES;
                for (uint32_t t = 0; t < WT; ++t) {
                    uint64_t a0 = bank_base[bk] + off;
                    uint32_t s = src_row + (t << 6);
                    noc_async_write(s, a0, 32u);
                    noc_async_write(s + 32u, a0 + 512u, 32u);
                    if (++bk == NBANKS) { bk = 0u; off += 2048u; }
                }
            } else {
                for (uint32_t t = 0; t < WT; ++t) {
                    uint64_t a0 = bank_base[bk] + off;
                    noc_async_write(wscr_l1, a0, 32u);
                    noc_async_write(wscr_l1, a0 + 512u, 32u);
                    if (++bk == NBANKS) { bk = 0u; off += 2048u; }
                }
            }
        }
        prev_out_pending = true;
    }
    if (prev_out_pending) {
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 8);
    }

    // 2a. Parallel whole-masked-tile-row bulk zeroing across all 110 cores (128x 2KB writes, <=1 tr/core!)
    constexpr uint32_t TOTAL_TR = B_VAL * T_TILES;
    for (uint32_t idx = core_id; idx < TOTAL_TR; idx += n_cores) {
        uint32_t mb = idx / T_TILES;
        uint32_t tr_loc = idx - mb * T_TILES;
        uint32_t tr_ho0 = tr_loc * 32u;
        if (tr_ho0 >= valid_ho_end[mb]) {
            uint32_t tr = mb * T_TILES + tr_loc;
            uint32_t row_tile_base = tr * WT;
            uint32_t q = row_tile_base / NBANKS;
            uint32_t bk = row_tile_base - q * NBANKS;
            uint32_t off = q * 2048u;
            for (uint32_t t = 0; t < WT; ++t) {
                noc_async_write(wscr_l1, bank_base[bk] + off, 2048u);
                if (++bk == NBANKS) { bk = 0u; off += 2048u; }
            }
        }
    }
    // 2b. Parallel partial-row zeroing (<=31 rows/batch distributed across all 110 cores -> <=2 rows/core!)
    uint32_t pr_mod = 0;
    for (uint32_t mb = 0; mb < B_VAL; ++mb) {
        uint32_t v_end_ho = valid_ho_end[mb];
        if ((v_end_ho & 31u) != 0u) {
            uint32_t tr_loc = v_end_ho >> 5;
            uint32_t tr_end = (tr_loc + 1u) * 32u;
            uint32_t row_tile_base = (mb * T_TILES + tr_loc) * WT;
            uint32_t q_row = row_tile_base / NBANKS;
            uint32_t bk_row = row_tile_base - q_row * NBANKS;
            for (uint32_t ho = v_end_ho; ho < tr_end; ++ho) {
                if (pr_mod == core_id) {
                    uint32_t ri = ho & 31u;
                    uint32_t dst_off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
                    uint32_t bk = bk_row;
                    uint32_t off = q_row * 2048u + dst_off0;
                    for (uint32_t t = 0; t < WT; ++t) {
                        uint64_t a0 = bank_base[bk] + off;
                        noc_async_write(wscr_l1, a0, 32u);
                        noc_async_write(wscr_l1, a0 + 512u, 32u);
                        if (++bk == NBANKS) { bk = 0u; off += 2048u; }
                    }
                }
                if (++pr_mod == n_cores) pr_mod = 0;
            }
        }
    }
    noc_async_write_barrier();
}
