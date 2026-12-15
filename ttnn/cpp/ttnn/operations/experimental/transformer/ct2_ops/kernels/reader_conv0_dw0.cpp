// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Ultra-fast reader for ct2_conv0_dw0:
// - Zeroes cb_in (4 tiles) ONCE at startup (W0_mat[10..31] == 0, so cols 10..31 stay 0 on all valid rows).
// - Even/odd split packing (Tile 0 = even w0 -> kw=1, Tile 1 = odd w0 -> kw=2).
// - Zero-branch 32-bit combined even+odd packing (3x fewer L1 loads, 2x fewer L1 stores).
// - Overlaps DRAM mel row reads for h0_bot while packing h0_mid!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void zero_l1_bytes(uint32_t l1_addr, uint32_t nbytes, uint8_t rn) {
    uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, rn);
    uint32_t off = 0;
    while (off + MEM_ZEROS_SIZE <= nbytes) {
        noc_async_read(zeros_noc, l1_addr + off, MEM_ZEROS_SIZE, rn);
        off += MEM_ZEROS_SIZE;
    }
    if (off < nbytes) {
        noc_async_read(zeros_noc, l1_addr + off, nbytes - off, rn);
    }
    noc_async_read_barrier(rn);
}

static FORCE_INLINE void pack_even_odd_32b(
    uint32_t dst_addr, uint32_t r0_addr, uint32_t r1_addr, uint32_t r2_addr) {
    constexpr uint32_t bf16_tile = 2048;
    const uint32_t* r0_32 = reinterpret_cast<const uint32_t*>(r0_addr);
    const uint32_t* r1_32 = reinterpret_cast<const uint32_t*>(r1_addr);
    const uint32_t* r2_32 = reinterpret_cast<const uint32_t*>(r2_addr);

    uint32_t prev_r0 = 0u, prev_r1 = 0u, prev_r2 = 0u;
    for (uint32_t half = 0; half < 2; ++half) {
        uint32_t* pe = reinterpret_cast<uint32_t*>(dst_addr) + (half << 8);
        uint32_t* po = reinterpret_cast<uint32_t*>(dst_addr + bf16_tile) + (half << 8);
        const uint32_t base_w = half << 5;
        for (uint32_t rr = 0; rr < 16; ++rr) {
            const uint32_t w = base_w + (rr << 1);
            const uint32_t a0 = r0_32[w], a1 = r0_32[w + 1];
            const uint32_t b0 = r1_32[w], b1 = r1_32[w + 1];
            const uint32_t c0 = r2_32[w], c1 = r2_32[w + 1];
            pe[0] = prev_r0 | (a0 << 16);
            pe[1] = (a0 >> 16) | (prev_r1 << 16);
            pe[2] = b0;
            pe[3] = prev_r2 | (c0 << 16);
            pe[4] = (c0 >> 16) | 0x3F800000u;
            po[0] = (a0 >> 16) | (a1 << 16);
            po[1] = (a1 >> 16) | (b0 & 0xFFFF0000u);
            po[2] = b1;
            po[3] = (c0 >> 16) | (c1 << 16);
            po[4] = (c1 >> 16) | 0x3F800000u;
            prev_r0 = a1 >> 16;
            prev_r1 = b1 >> 16;
            prev_r2 = c1 >> 16;
            pe += 8;
            po += 8;
        }
    }
}

void kernel_main() {
    const uint32_t mel_addr   = get_arg_val<uint32_t>(0);
    const uint32_t w0_addr    = get_arg_val<uint32_t>(1);
    const uint32_t wd0_addr   = get_arg_val<uint32_t>(2);
    const uint32_t bd0_addr   = get_arg_val<uint32_t>(3);
    const uint32_t s_addr     = get_arg_val<uint32_t>(4);
    const uint32_t l0_addr    = get_arg_val<uint32_t>(5);
    const uint32_t unit_start = get_arg_val<uint32_t>(6);
    const uint32_t unit_count = get_arg_val<uint32_t>(7);
    const uint32_t wp0_addr   = get_arg_val<uint32_t>(8);
    const uint32_t bp0_addr   = get_arg_val<uint32_t>(9);

    constexpr uint32_t B             = get_compile_time_arg_val(0);
    constexpr uint32_t Hin           = get_compile_time_arg_val(1);
    constexpr uint32_t Win           = get_compile_time_arg_val(2);  // 128
    constexpr uint32_t H1            = get_compile_time_arg_val(3);
    constexpr uint32_t Ct            = get_compile_time_arg_val(4);  // 8
    constexpr uint32_t FUSE_PW       = get_compile_time_arg_val(5);
    constexpr uint32_t WP_TILE_BYTES = get_compile_time_arg_val(6);
    constexpr uint32_t BP_TILE_BYTES = get_compile_time_arg_val(7);

    constexpr auto mel_args = TensorAccessorArgs<8>();
    constexpr auto w0_args  = TensorAccessorArgs<mel_args.next_compile_time_args_offset()>();
    constexpr auto wd0_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr auto bd0_args = TensorAccessorArgs<wd0_args.next_compile_time_args_offset()>();
    constexpr auto s_args   = TensorAccessorArgs<bd0_args.next_compile_time_args_offset()>();
    constexpr auto l0_args  = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto wp0_args = TensorAccessorArgs<l0_args.next_compile_time_args_offset()>();
    constexpr auto bp0_args = TensorAccessorArgs<wp0_args.next_compile_time_args_offset()>();

    const auto s_mel = TensorAccessor(mel_args, mel_addr);
    const auto s_w0  = TensorAccessor(w0_args, w0_addr);
    const auto s_wd0 = TensorAccessor(wd0_args, wd0_addr);
    const auto s_bd0 = TensorAccessor(bd0_args, bd0_addr);
    const auto s_s   = TensorAccessor(s_args, s_addr);
    const auto s_l0  = TensorAccessor(l0_args, l0_addr);
    const auto s_wp0 = TensorAccessor(wp0_args, wp0_addr);
    const auto s_bp0 = TensorAccessor(bp0_args, bp0_addr);

    constexpr uint32_t cb_in      = 0;
    constexpr uint32_t cb_w0      = 1;
    constexpr uint32_t cb_wd0     = 2;
    constexpr uint32_t cb_bd0     = 3;
    constexpr uint32_t cb_S       = 4;
    constexpr uint32_t cb_one     = 5;
    constexpr uint32_t cb_scratch = 9;
    constexpr uint32_t cb_wp0     = 11;
    constexpr uint32_t cb_bp0     = 12;
    constexpr uint32_t bf16_tile  = 2048;
    constexpr uint32_t mel_row_bytes = Win * 2;  // 256

    const uint8_t rn = static_cast<uint8_t>(my_y[0] & 1u);
    zero_l1_bytes(get_write_ptr(cb_in), 12 * bf16_tile, rn);

    // Fill 2-tile BF16 cb_one: tile 0 = all 1.0f (DW0 bias), tile 1 = col 0 1.0f (PW0 bias matmul!)
    cb_reserve_back(cb_one, 2);
    {
        uint32_t one_base = get_write_ptr(cb_one);
        uint32_t* p0 = reinterpret_cast<uint32_t*>(one_base);
        for (uint32_t k = 0; k < 512u; ++k) {
            p0[k] = 0x3F803F80u;
        }
        uint32_t* p1 = reinterpret_cast<uint32_t*>(one_base + bf16_tile);
        for (uint32_t k = 0; k < 512u; ++k) {
            p1[k] = 0u;
        }
        uint16_t* f0 = reinterpret_cast<uint16_t*>(one_base + bf16_tile);
        uint16_t* f2 = f0 + 512u;
        for (uint32_t r = 0; r < 16u; ++r) {
            f0[r * 16u] = 0x3F80u;
            f2[r * 16u] = 0x3F80u;
        }
    }
    cb_push_back(cb_one, 2);

    // Single concurrent NOC burst for l0_lens + w0 + wd0 + bd0 + S + wp0 + bp0
    uint32_t scratch_addr = get_write_ptr(cb_scratch);
    noc_async_read(s_l0.get_noc_addr(0, 0, rn), scratch_addr, B * 4, rn);
    cb_reserve_back(cb_w0, Ct);
    uint32_t w0_dst = get_write_ptr(cb_w0);
    for (uint32_t t = 0; t < Ct; ++t) {
        noc_async_read(s_w0.get_noc_addr(t, 0, rn), w0_dst + t * bf16_tile, bf16_tile, rn);
    }
    cb_reserve_back(cb_wd0, 9 * Ct);
    uint32_t wd0_dst = get_write_ptr(cb_wd0);
    for (uint32_t t = 0; t < 9 * Ct; ++t) {
        noc_async_read(s_wd0.get_noc_addr(t, 0, rn), wd0_dst + t * bf16_tile, bf16_tile, rn);
    }
    cb_reserve_back(cb_bd0, Ct);
    uint32_t bd0_dst = get_write_ptr(cb_bd0);
    for (uint32_t t = 0; t < Ct; ++t) {
        noc_async_read(s_bd0.get_noc_addr(t, 0, rn), bd0_dst + t * bf16_tile, bf16_tile, rn);
    }
    cb_reserve_back(cb_S, 1);
    uint32_t s_dst = get_write_ptr(cb_S);
    noc_async_read(s_s.get_noc_addr(0, 0, rn), s_dst, bf16_tile, rn);
    if constexpr (FUSE_PW != 0u) {
        cb_reserve_back(cb_wp0, Ct * Ct);
        uint32_t wp_dst = get_write_ptr(cb_wp0);
        for (uint32_t t = 0; t < Ct * Ct; ++t) {
            noc_async_read(s_wp0.get_noc_addr(t, 0, rn), wp_dst + t * WP_TILE_BYTES, WP_TILE_BYTES, rn);
        }
        cb_reserve_back(cb_bp0, Ct);
        uint32_t bp_dst = get_write_ptr(cb_bp0);
        for (uint32_t t = 0; t < Ct; ++t) {
            noc_async_read(s_bp0.get_noc_addr(t, 0, rn), bp_dst + t * BP_TILE_BYTES, BP_TILE_BYTES, rn);
        }
    }
    noc_async_read_barrier(rn);

    int32_t l0_arr[16];
    volatile tt_l1_ptr int32_t* l0_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch_addr);
    for (uint32_t b = 0; b < B; ++b) {
        l0_arr[b] = l0_ptr[b];
    }
    cb_push_back(cb_w0, Ct);
    cb_push_back(cb_wd0, 9 * Ct);
    cb_push_back(cb_bd0, Ct);
    cb_push_back(cb_S, 1);
    if constexpr (FUSE_PW != 0u) {
        cb_push_back(cb_wp0, Ct * Ct);
        cb_push_back(cb_bp0, Ct);
    }

    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, rn);
    // 7 mel row buffers (7 * 256 = 1792 B inside 4096 B cb_scratch) for full cross-unit DRAM overlap!
    uint32_t mbuf[7] = {
        scratch_addr,
        scratch_addr + mel_row_bytes,
        scratch_addr + 2 * mel_row_bytes,
        scratch_addr + 3 * mel_row_bytes,
        scratch_addr + 4 * mel_row_bytes,
        scratch_addr + 5 * mel_row_bytes,
        scratch_addr + 6 * mel_row_bytes,
    };
    int32_t cached_b = -1;
    int32_t cached_hm_last = -9999;
    bool prefetched_next = false;

    auto issue_mel_row = [&](uint32_t b_off, int32_t hm, uint32_t dst_l1) {
        if (hm >= 0 && hm < static_cast<int32_t>(Hin)) {
            noc_async_read(s_mel.get_noc_addr(b_off + static_cast<uint32_t>(hm), 0, rn), dst_l1, mel_row_bytes, rn);
        } else {
            noc_async_read(zeros_noc, dst_l1, mel_row_bytes, rn);
        }
    };

    auto push_single_row = [&](uint32_t b, int32_t h0, int32_t L0_b) {
        cb_reserve_back(cb_in, 2);
        uint32_t dst_addr = get_write_ptr(cb_in);
        if (h0 < 0 || h0 >= L0_b) {
            zero_l1_bytes(dst_addr, 2 * bf16_tile, rn);
            cb_push_back(cb_in, 2);
            cached_b = -1;
            return;
        }
        uint32_t b_off = b * Hin;
        int32_t hm0 = 2 * h0 - 1;
        issue_mel_row(b_off, hm0,     mbuf[0]);
        issue_mel_row(b_off, hm0 + 1, mbuf[1]);
        issue_mel_row(b_off, hm0 + 2, mbuf[2]);
        noc_async_read_barrier(rn);
        pack_even_odd_32b(dst_addr, mbuf[0], mbuf[1], mbuf[2]);
        cb_push_back(cb_in, 2);
        // Save mbuf[2] (= hm0 + 2) as carry-over in mbuf[4]
        uint32_t tmp = mbuf[4];
        mbuf[4] = mbuf[2];
        mbuf[2] = tmp;
        cached_b = static_cast<int32_t>(b);
        cached_hm_last = hm0 + 2;
    };

    for (uint32_t i = 0; i < unit_count; ++i) {
        uint32_t u = unit_start + i;
        uint32_t b = u / H1;
        uint32_t h1 = u % H1;
        int32_t L0_b = l0_arr[b];
        int32_t h0_mid = 2 * static_cast<int32_t>(h1);
        int32_t h0_bot = h0_mid + 1;

        if (i == 0 || h1 == 0) {
            push_single_row(b, h0_mid - 1, L0_b);
        }

        // Fast overlapped pair for (h0_mid, h0_bot) + cross-unit DRAM prefetch for next unit!
        if (h0_mid >= 0 && h0_bot < L0_b) {
            uint32_t b_off = b * Hin;
            int32_t hm_mid0 = 2 * h0_mid - 1;  // 4*h1 - 1
            if (prefetched_next) {
                uint32_t t0 = mbuf[0]; mbuf[0] = mbuf[4]; mbuf[4] = t0;
                uint32_t t1 = mbuf[1]; mbuf[1] = mbuf[5]; mbuf[5] = t1;
                uint32_t t2 = mbuf[2]; mbuf[2] = mbuf[6]; mbuf[6] = t2;
                prefetched_next = false;
                noc_async_read_barrier(rn);
            } else {
                bool reuse_0 = (static_cast<int32_t>(b) == cached_b && hm_mid0 == cached_hm_last);
                if (reuse_0) {
                    uint32_t tmp = mbuf[0];
                    mbuf[0] = mbuf[4];
                    mbuf[4] = tmp;
                } else {
                    issue_mel_row(b_off, hm_mid0, mbuf[0]);
                }
                issue_mel_row(b_off, hm_mid0 + 1, mbuf[1]);
                issue_mel_row(b_off, hm_mid0 + 2, mbuf[2]);
                noc_async_read_barrier(rn);
            }

            // Launch DRAM reads for h0_bot (hm_mid0+3, hm_mid0+4) BEFORE packing h0_mid!
            issue_mel_row(b_off, hm_mid0 + 3, mbuf[3]);
            issue_mel_row(b_off, hm_mid0 + 4, mbuf[4]);

            cb_reserve_back(cb_in, 2);
            pack_even_odd_32b(get_write_ptr(cb_in), mbuf[0], mbuf[1], mbuf[2]);
            cb_push_back(cb_in, 2);

            noc_async_read_barrier(rn);

            // Launch DRAM reads for NEXT unit's h0_mid (hm_mid0+5, hm_mid0+6) BEFORE packing h0_bot!
            if (i + 1u < unit_count && h1 + 1u < H1 && (h0_bot + 2) < L0_b) {
                issue_mel_row(b_off, hm_mid0 + 5, mbuf[5]);
                issue_mel_row(b_off, hm_mid0 + 6, mbuf[6]);
                prefetched_next = true;
            }

            cb_reserve_back(cb_in, 2);
            pack_even_odd_32b(get_write_ptr(cb_in), mbuf[2], mbuf[3], mbuf[4]);
            cb_push_back(cb_in, 2);

            cached_b = static_cast<int32_t>(b);
            cached_hm_last = hm_mid0 + 4;
        } else {
            push_single_row(b, h0_mid, L0_b);
            push_single_row(b, h0_bot, L0_b);
        }
    }
}
