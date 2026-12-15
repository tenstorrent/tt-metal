// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fully Fused Subsampler Stage 0 + Stage 1 + Stage 2 Writer & Dual-Ring Gatherer (BRISC)
// Maintains rolling 3-row Stage-0 L1 ring (96KB) + rolling 5-row Stage-1 L1 ring (80KB) -> ZERO DRAM for Stage 0 & 1!
// Writes final Stage-2 [1, 1, B*Ho2, 4096] directly to L1 TILE using precomputed 110-bank LUT + bulk masked zeroing.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t L1_addr  = get_arg_val<uint32_t>(1);
    const uint32_t L2_addr  = get_arg_val<uint32_t>(2);
    const uint32_t core_id  = get_arg_val<uint32_t>(3);
    const uint32_t n_cores  = get_arg_val<uint32_t>(4);

    constexpr uint32_t Wo0   = get_compile_time_arg_val(0); // 64
    constexpr uint32_t Wo1   = get_compile_time_arg_val(1); // 32
    constexpr uint32_t Ho2   = get_compile_time_arg_val(2); // 448 or 416
    constexpr uint32_t Wo2   = get_compile_time_arg_val(3); // 16
    constexpr uint32_t B_VAL = get_compile_time_arg_val(4); // 10
    constexpr auto out_args = TensorAccessorArgs<5>();
    constexpr auto L1_args  = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto L2_args  = TensorAccessorArgs<L1_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x0   = 4;
    constexpr uint32_t cb_tap2 = 5;  // 8 tiles (Stage 2 RM taps, always starts at 0)
    constexpr uint32_t cb_ring = 10;
    constexpr uint32_t cb_out  = 16;
    constexpr uint32_t cb_tap1 = 22; // 48 tiles (Stage 1 TILE taps: 3 kh x 16 tiles, always starts at 0)

    constexpr uint32_t PIX_BYTES       = 512;
    constexpr uint32_t ROW0_BYTES      = Wo0 * PIX_BYTES; // 32768B
    constexpr uint32_t ROW1_BYTES      = Wo1 * PIX_BYTES; // 16384B
    constexpr uint32_t ZERO_TILE_BYTES = 2048;
    constexpr uint32_t WT              = Wo2 * 8u;        // 128 tile cols
    constexpr uint32_t NBANKS          = 110u;
    constexpr uint32_t T_TILES         = Ho2 / 32u;

    const auto out_acc = TensorAccessor(out_args, out_addr);
    const auto L1_acc  = TensorAccessor(L1_args, L1_addr);
    const auto L2_acc  = TensorAccessor(L2_args, L2_addr);

    const uint32_t ring_base = get_write_ptr(cb_ring);
    const uint32_t ring0_slot[3] = {
        ring_base,
        ring_base + ROW0_BYTES,
        ring_base + 2u * ROW0_BYTES,
    };
    const uint32_t ring1_base = ring_base + 3u * ROW0_BYTES;
    const uint32_t ring1_slot[5] = {
        ring1_base,
        ring1_base + ROW1_BYTES,
        ring1_base + 2u * ROW1_BYTES,
        ring1_base + 3u * ROW1_BYTES,
        ring1_base + 4u * ROW1_BYTES,
    };
    const uint32_t zero_tile_l1 = ring1_base + 5u * ROW1_BYTES;
    const uint32_t L2_l1        = zero_tile_l1 + ZERO_TILE_BYTES;
    const uint32_t L1_l1        = L2_l1 + 128u;

    noc_async_read_page(0, L2_acc, L2_l1);
    noc_async_read_page(0, L1_acc, L1_l1);
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(zero_tile_l1);
        for (uint32_t i = 0; i < ZERO_TILE_BYTES / 4; ++i) z[i] = 0;
    }
    uint64_t bank_base[NBANKS];
    for (uint32_t bk = 0; bk < NBANKS; ++bk) {
        bank_base[bk] = out_acc.get_noc_addr(bk, 0u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr int32_t* L2_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L2_l1);
    volatile tt_l1_ptr int32_t* L1_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L1_l1);
    const uint64_t zero_noc_addr = get_noc_addr(zero_tile_l1);

    uint32_t cum[17];
    uint32_t valid_ho_end[16];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L2_ptr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho2) u_lb = Ho2;
        uint32_t vu = (u_lb + 1u) >> 1;
        valid_ho_end[b] = vu * 2u;
        cum[b + 1] = cum[b] + vu;
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t r0 = 0, r1 = 1, r2 = 2;
    uint32_t r1_idx[5] = {0, 1, 2, 3, 4};
    uint32_t row1_addrs[5] = {0, 0, 0, 0, 0};

    uint32_t b = 0;
    int32_t last_ho0_b = -1;
    int32_t last_ho0   = -999;

    auto pop_x0_to = [&](uint32_t dst_l1) {
        constexpr uint32_t HALF_ROW0 = 16384u;
        cb_wait_front(cb_x0, 8);
        noc_async_read(get_noc_addr(get_read_ptr(cb_x0)), dst_l1, HALF_ROW0);
        noc_async_read_barrier();
        cb_pop_front(cb_x0, 8);
        cb_wait_front(cb_x0, 8);
        noc_async_read(get_noc_addr(get_read_ptr(cb_x0)), dst_l1 + HALF_ROW0, HALF_ROW0);
        noc_async_read_barrier();
        cb_pop_front(cb_x0, 8);
    };

    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t u_loc = v - cum[b];
        uint32_t ho2_0 = u_loc * 2u;
        int32_t L2_b   = L2_ptr[b];
        int32_t L1_b   = L1_ptr[b];

        uint32_t sr_start;
        if (u_loc == 0u) {
            row1_addrs[0] = 0;
            sr_start = 1u;
        } else if (v == v_start) {
            sr_start = 0u;
        } else {
            // Rolling Stage-1 reuse: previous sr=4 (4*(u_loc-1)+3 == 4*u_loc-1) becomes new sr=0!
            uint32_t tmp = r1_idx[0];
            r1_idx[0] = r1_idx[4];
            r1_idx[4] = tmp;
            row1_addrs[0] = row1_addrs[4];
            sr_start = 1u;
        }

        // 1. Produce needed Stage-1 rows into ring1 (zero DRAM!)
        for (uint32_t sr = sr_start; sr < 5u; ++sr) {
            int32_t ho1 = static_cast<int32_t>(4u * u_loc) - 1 + static_cast<int32_t>(sr);
            if (ho1 >= 0 && ho1 < L1_b) {
                uint32_t row0_addrs[3];
                if (ho1 == 0) {
                    r0 = 0; r1 = 1; r2 = 2;
                    row0_addrs[0] = 0;
                    pop_x0_to(ring0_slot[r1]); row0_addrs[1] = ring0_slot[r1];
                    pop_x0_to(ring0_slot[r2]); row0_addrs[2] = ring0_slot[r2];
                } else if ((int32_t)b == last_ho0_b && last_ho0 == 2 * ho1 - 1) {
                    uint32_t o0 = r0, o1 = r1, o2 = r2;
                    r0 = o2; r1 = o0; r2 = o1;
                    row0_addrs[0] = ring0_slot[r0];
                    pop_x0_to(ring0_slot[r1]); row0_addrs[1] = ring0_slot[r1];
                    pop_x0_to(ring0_slot[r2]); row0_addrs[2] = ring0_slot[r2];
                } else {
                    r0 = 0; r1 = 1; r2 = 2;
                    pop_x0_to(ring0_slot[0]); row0_addrs[0] = ring0_slot[0];
                    pop_x0_to(ring0_slot[1]); row0_addrs[1] = ring0_slot[1];
                    pop_x0_to(ring0_slot[2]); row0_addrs[2] = ring0_slot[2];
                }
                last_ho0_b = (int32_t)b;
                last_ho0   = 2 * ho1 + 1;

                // ZERO-TILIZE Stage-1 tap gather into dedicated cb_tap1 (16 tiles = 1 kh row, ALWAYS starts at 0!):
                // ONLY 1 bulk 32KB NOC read per kh (3 reads total per Stage-1 row vs 288, saves 64KB L1!)
                for (uint32_t kh = 0; kh < 3u; ++kh) {
                    cb_reserve_back(cb_tap1, 16);
                    uint32_t dst_kh  = get_write_ptr(cb_tap1);
                    uint32_t src_row = row0_addrs[kh];
                    if (src_row == 0) {
                        for (uint32_t i = 0; i < 16u; ++i) {
                            noc_async_read(zero_noc_addr, dst_kh + i * ZERO_TILE_BYTES, ZERO_TILE_BYTES);
                        }
                    } else {
                        noc_async_read(get_noc_addr(src_row), dst_kh, ROW0_BYTES);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_tap1, 16);
                }

                // Copy Stage-1 output from cb_out into local L1 ring1 (0.2us, ZERO DRAM!)
                uint32_t dst_r1 = ring1_slot[r1_idx[sr]];
                cb_wait_front(cb_out, 8);
                noc_async_read(get_noc_addr(get_read_ptr(cb_out)), dst_r1, ROW1_BYTES);
                noc_async_read_barrier();
                cb_pop_front(cb_out, 8);
                row1_addrs[sr] = dst_r1;
            } else {
                row1_addrs[sr] = 0;
            }
        }

        // 2. Gather 3 kh pairs of TILED Stage-1 rows from ring1 into cb_tap2 (6 bulk 16KB reads vs 288!)
        for (uint32_t kh = 0; kh < 3u; ++kh) {
            uint32_t src_r0 = row1_addrs[kh];
            uint32_t src_r1 = row1_addrs[2u + kh];
            cb_reserve_back(cb_tap2, 16);
            uint32_t tap_l1 = get_write_ptr(cb_tap2);
            if (src_r0 == 0) {
                for (uint32_t i = 0; i < 8u; ++i) {
                    noc_async_read(zero_noc_addr, tap_l1 + i * ZERO_TILE_BYTES, ZERO_TILE_BYTES);
                }
            } else {
                noc_async_read(get_noc_addr(src_r0), tap_l1, ROW1_BYTES);
            }
            uint32_t tap_d1 = tap_l1 + ROW1_BYTES;
            if (src_r1 == 0) {
                for (uint32_t i = 0; i < 8u; ++i) {
                    noc_async_read(zero_noc_addr, tap_d1 + i * ZERO_TILE_BYTES, ZERO_TILE_BYTES);
                }
            } else {
                noc_async_read(get_noc_addr(src_r1), tap_d1, ROW1_BYTES);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tap2, 16);
        }

        // 3. Write Stage-2 output from cb_out directly to L1 TILE out_tt!
        cb_wait_front(cb_out, 8);
        uint32_t l1_addr = get_read_ptr(cb_out);
        for (uint32_t dr = 0; dr < 2u; ++dr) {
            uint32_t ho = ho2_0 + dr;
            bool valid = (static_cast<int32_t>(ho) < L2_b);
            uint32_t r = b * Ho2 + ho;
            uint32_t tr = r >> 5;
            uint32_t ri = r & 31u;
            uint32_t dst_off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
            uint32_t row_tile_base = tr * WT;
            uint32_t q = row_tile_base / NBANKS;
            uint32_t bk = row_tile_base - q * NBANKS;
            uint32_t off = q * 2048u + dst_off0;
            if (valid) {
                uint32_t src_row = l1_addr + dr * Wo2 * PIX_BYTES;
                for (uint32_t t = 0; t < WT; ++t) {
                    uint64_t a0 = bank_base[bk] + off;
                    uint32_t s = src_row + (t << 6);
                    noc_async_write_one_packet(s, a0, 32u);
                    noc_async_write_one_packet(s + 32u, a0 + 512u, 32u);
                    if (++bk == NBANKS) { bk = 0u; off += 2048u; }
                }
            } else {
                for (uint32_t t = 0; t < WT; ++t) {
                    uint64_t a0 = bank_base[bk] + off;
                    noc_async_write_one_packet(zero_tile_l1, a0, 32u);
                    noc_async_write_one_packet(zero_tile_l1, a0 + 512u, 32u);
                    if (++bk == NBANKS) { bk = 0u; off += 2048u; }
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 8);
    }

    // 4a. Parallel whole-masked-tile-row bulk zeroing across all 110 cores (exact mask_err = 0.0!)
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
                noc_async_write(zero_tile_l1, bank_base[bk] + off, 2048u);
                if (++bk == NBANKS) { bk = 0u; off += 2048u; }
            }
        }
    }
    // 4b. Parallel partial-row zeroing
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
                        noc_async_write(zero_tile_l1, a0, 32u);
                        noc_async_write(zero_tile_l1, a0 + 512u, 32u);
                        if (++bk == NBANKS) { bk = 0u; off += 2048u; }
                    }
                }
                if (++pr_mod == n_cores) pr_mod = 0;
            }
        }
    }
    noc_async_write_barrier();
}
