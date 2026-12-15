// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fully Fused Subsampler Stage 0 + Stage 1 + Stage 2 Reader (NCRISC)
// Single-burst mel DRAM prefetch per unit v (reads all <=23 consecutive mel rows
// into cb_mscr with ONE barrier instead of 9 separate 3-row barriers -> 9x fewer DRAM stalls and
// 2x fewer DRAM bytes read, zero extra L1!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void build_sub0_patch_from_buf(
    const int32_t ho0,
    const int32_t L0_b,
    const uint32_t Hin,
    const uint32_t Wi0,
    const uint32_t Wo0,
    const int32_t buf_h0,
    const volatile tt_l1_ptr uint16_t* mel_buf,
    const uint16_t* zero_row,
    const uint32_t cb_patch
) {
    constexpr uint16_t BF16_ONE = 0x3F80;
    cb_reserve_back(cb_patch, 2);
    uint32_t patch_l1 = get_write_ptr(cb_patch);

    if (ho0 >= 0 && ho0 < L0_b) {
        int32_t hc = 2 * ho0;
        const volatile tt_l1_ptr uint16_t* row0 = (hc - 1 >= 0 && hc - 1 < (int32_t)Hin) ? (mel_buf + (uint32_t)(hc - 1 - buf_h0) * 128u) : zero_row;
        const volatile tt_l1_ptr uint16_t* row1 = (hc     >= 0 && hc     < (int32_t)Hin) ? (mel_buf + (uint32_t)(hc     - buf_h0) * 128u) : zero_row;
        const volatile tt_l1_ptr uint16_t* row2 = (hc + 1 >= 0 && hc + 1 < (int32_t)Hin) ? (mel_buf + (uint32_t)(hc + 1 - buf_h0) * 128u) : zero_row;

        uint16_t* dst = reinterpret_cast<uint16_t*>(patch_l1);
        {
            dst[0] = 0;       dst[1] = row0[0]; dst[2] = row0[1];
            dst[3] = 0;       dst[4] = row1[0]; dst[5] = row1[1];
            dst[6] = 0;       dst[7] = row2[0]; dst[8] = row2[1];
            dst[9] = BF16_ONE;
        }
        for (uint32_t e = 1; e < 32u; ++e) {
            uint16_t* d = dst + e * 32u;
            uint32_t c0 = 4u * e - 1u;
            d[0] = row0[c0]; d[1] = row0[c0 + 1]; d[2] = row0[c0 + 2];
            d[3] = row1[c0]; d[4] = row1[c0 + 1]; d[5] = row1[c0 + 2];
            d[6] = row2[c0]; d[7] = row2[c0 + 1]; d[8] = row2[c0 + 2];
            d[9] = BF16_ONE;
        }
        for (uint32_t o = 0; o < 31u; ++o) {
            uint16_t* d = dst + (32u + o) * 32u;
            uint32_t c0 = 4u * o + 1u;
            d[0] = row0[c0]; d[1] = row0[c0 + 1]; d[2] = row0[c0 + 2];
            d[3] = row1[c0]; d[4] = row1[c0 + 1]; d[5] = row1[c0 + 2];
            d[6] = row2[c0]; d[7] = row2[c0 + 1]; d[8] = row2[c0 + 2];
            d[9] = BF16_ONE;
        }
        {
            uint16_t* d = dst + 63u * 32u;
            uint32_t c0 = 125u;
            d[0] = row0[c0]; d[1] = row0[c0 + 1]; d[2] = (c0 + 2 < Wi0) ? row0[c0 + 2] : 0;
            d[3] = row1[c0]; d[4] = row1[c0 + 1]; d[5] = (c0 + 2 < Wi0) ? row1[c0 + 2] : 0;
            d[6] = row2[c0]; d[7] = row2[c0 + 1]; d[8] = (c0 + 2 < Wi0) ? row2[c0 + 2] : 0;
            d[9] = BF16_ONE;
        }
    } else {
        uint32_t* p32 = reinterpret_cast<uint32_t*>(patch_l1);
        for (uint32_t wo = 0; wo < Wo0; ++wo) {
            uint32_t* d32 = p32 + wo * 16;
            d32[0] = 0; d32[1] = 0; d32[2] = 0; d32[3] = 0; d32[4] = 0;
        }
    }
    cb_push_back(cb_patch, 2);
}

FORCE_INLINE void scatter_wbp(uint32_t wbp_l1, uint32_t cb_wd, uint32_t cb_bd, uint32_t cb_bp) {
    constexpr uint32_t TILE_BYTES = 2048;
    const uint32_t* wbp_src = reinterpret_cast<const uint32_t*>(wbp_l1);
    cb_reserve_back(cb_wd, 72);
    {
        uint32_t base = get_write_ptr(cb_wd);
        for (uint32_t t = 0; t < 9; ++t) {
            const uint32_t* rsrc = wbp_src + t * 128u;
            for (uint32_t k = 0; k < 8; ++k) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
                uint32_t s = k * 16u;
                for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
                base += TILE_BYTES;
            }
        }
    }
    cb_reserve_back(cb_bd, 8);
    {
        const uint32_t* rsrc = wbp_src + 9u * 128u;
        uint32_t base = get_write_ptr(cb_bd);
        for (uint32_t k = 0; k < 8; ++k) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
            uint32_t s = k * 16u;
            for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
            base += TILE_BYTES;
        }
    }
    cb_reserve_back(cb_bp, 8);
    {
        const uint32_t* rsrc = wbp_src + 10u * 128u;
        uint32_t base = get_write_ptr(cb_bp);
        for (uint32_t k = 0; k < 8; ++k) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
            uint32_t s = k * 16u;
            for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
            base += TILE_BYTES;
        }
    }
    cb_push_back(cb_wd, 72);
    cb_push_back(cb_bd, 8);
    cb_push_back(cb_bp, 8);
}

void kernel_main() {
    const uint32_t mel_addr  = get_arg_val<uint32_t>(0);
    const uint32_t w0_addr   = get_arg_val<uint32_t>(1);
    const uint32_t wbp1_addr = get_arg_val<uint32_t>(2);
    const uint32_t wp1_addr  = get_arg_val<uint32_t>(3);
    const uint32_t wbp2_addr = get_arg_val<uint32_t>(4);
    const uint32_t wp2_addr  = get_arg_val<uint32_t>(5);
    const uint32_t L1_addr   = get_arg_val<uint32_t>(6);
    const uint32_t L2_addr   = get_arg_val<uint32_t>(7);
    const uint32_t core_id   = get_arg_val<uint32_t>(8);
    const uint32_t n_cores   = get_arg_val<uint32_t>(9);

    constexpr uint32_t Hin   = get_compile_time_arg_val(0);
    constexpr uint32_t Wi0   = get_compile_time_arg_val(1);
    constexpr uint32_t Wo0   = get_compile_time_arg_val(2);
    constexpr uint32_t Ho2   = get_compile_time_arg_val(3);
    constexpr uint32_t B_VAL = get_compile_time_arg_val(4);
    constexpr auto mel_args  = TensorAccessorArgs<5>();
    constexpr auto w0_args   = TensorAccessorArgs<mel_args.next_compile_time_args_offset()>();
    constexpr auto wbp1_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr auto wp1_args  = TensorAccessorArgs<wbp1_args.next_compile_time_args_offset()>();
    constexpr auto wbp2_args = TensorAccessorArgs<wp1_args.next_compile_time_args_offset()>();
    constexpr auto wp2_args  = TensorAccessorArgs<wbp2_args.next_compile_time_args_offset()>();
    constexpr auto L1_args   = TensorAccessorArgs<wp2_args.next_compile_time_args_offset()>();
    constexpr auto L2_args   = TensorAccessorArgs<L1_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_patch = 0;
    constexpr uint32_t cb_w0    = 1;
    constexpr uint32_t cb_mscr  = 2;
    constexpr uint32_t cb_wd1   = 6;
    constexpr uint32_t cb_bd1   = 7;
    constexpr uint32_t cb_wp1   = 8;
    constexpr uint32_t cb_bp1   = 9;
    constexpr uint32_t cb_S2    = 13;
    constexpr uint32_t cb_L     = 15;
    constexpr uint32_t cb_wd2   = 17;
    constexpr uint32_t cb_bd2   = 18;
    constexpr uint32_t cb_wp2   = 19;
    constexpr uint32_t cb_bp2   = 20;
    constexpr uint32_t cb_S     = 21;
    constexpr uint32_t cb_ones  = 23;
    constexpr uint32_t TILE_BYTES = 2048;

    const auto mel_acc  = TensorAccessor(mel_args, mel_addr);
    const auto w0_acc   = TensorAccessor(w0_args, w0_addr);
    const auto wbp1_acc = TensorAccessor(wbp1_args, wbp1_addr);
    const auto wp1_acc  = TensorAccessor(wp1_args, wp1_addr);
    const auto wbp2_acc = TensorAccessor(wbp2_args, wbp2_addr);
    const auto wp2_acc  = TensorAccessor(wp2_args, wp2_addr);
    const auto L1_acc   = TensorAccessor(L1_args, L1_addr);
    const auto L2_acc   = TensorAccessor(L2_args, L2_addr);

    cb_reserve_back(cb_w0, 8);
    uint32_t w0_l1 = get_write_ptr(cb_w0);
    for (uint32_t i = 0; i < 8; ++i) noc_async_read_page(i, w0_acc, w0_l1 + i * TILE_BYTES);

    cb_reserve_back(cb_wp1, 64);
    uint32_t wp1_l1 = get_write_ptr(cb_wp1);
    for (uint32_t i = 0; i < 64; ++i) noc_async_read_page(i, wp1_acc, wp1_l1 + i * TILE_BYTES);

    cb_reserve_back(cb_wp2, 64);
    uint32_t wp2_l1 = get_write_ptr(cb_wp2);
    for (uint32_t i = 0; i < 64; ++i) noc_async_read_page(i, wp2_acc, wp2_l1 + i * TILE_BYTES);

    uint32_t scr_l1  = get_write_ptr(cb_mscr);
    uint32_t wbp1_l1 = scr_l1 + 1024;
    uint32_t wbp2_l1 = wbp1_l1 + 5632;
    cb_reserve_back(cb_L, 1);
    uint32_t L_l1 = get_write_ptr(cb_L);
    noc_async_read_page(0, L2_acc, L_l1);
    noc_async_read_page(0, L1_acc, L_l1 + 128);
    noc_async_read_page(0, wbp1_acc, wbp1_l1);
    noc_async_read_page(0, wbp2_acc, wbp2_l1);

    {
        uint32_t* z = reinterpret_cast<uint32_t*>(get_write_ptr(cb_patch));
        for (uint32_t i = 0; i < 4096; ++i) z[i] = 0;
    }
    cb_reserve_back(cb_S, 1);
    {
        uint32_t s_l1 = get_write_ptr(cb_S);
        uint32_t* s32 = reinterpret_cast<uint32_t*>(s_l1);
        for (uint32_t i = 0; i < 512u; ++i) s32[i] = 0;
        volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_l1);
        for (uint32_t r = 1u; r < 32u; ++r) {
            uint32_t c = r - 1u;
            uint32_t face = ((r >= 16u) ? 2u : 0u) + ((c >= 16u) ? 1u : 0u);
            s16[face * 256u + (r & 15u) * 16u + (c & 15u)] = 0x3F80u;
        }
    }
    cb_push_back(cb_S, 1);
    cb_reserve_back(cb_S2, 6);
    {
        uint32_t s2_base = get_write_ptr(cb_S2);
        uint32_t* z32 = reinterpret_cast<uint32_t*>(s2_base);
        for (uint32_t i = 0; i < 6u * 512u; ++i) z32[i] = 0;
        for (uint32_t kw = 0; kw < 3u; ++kw) {
            volatile tt_l1_ptr uint16_t* top16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s2_base + kw * TILE_BYTES);
            volatile tt_l1_ptr uint16_t* bot16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s2_base + (3u + kw) * TILE_BYTES);
            for (uint32_t wo = 0; wo < 16u; ++wo) {
                int32_t c = static_cast<int32_t>(2u * wo) + static_cast<int32_t>(kw) - 1;
                if (c >= 0 && c < 32) {
                    uint32_t uc = static_cast<uint32_t>(c);
                    uint32_t cf = (uc >= 16u) ? 1u : 0u;
                    top16[cf * 256u + wo * 16u + (uc & 15u)] = 0x3F80u;
                    bot16[(2u + cf) * 256u + wo * 16u + (uc & 15u)] = 0x3F80u;
                }
            }
        }
    }
    cb_push_back(cb_S2, 6);
    cb_reserve_back(cb_ones, 1);
    {
        uint32_t* o32 = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512u; ++i) o32[i] = 0x3F803F80u;
    }
    cb_push_back(cb_ones, 1);

    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_L, 1);
    cb_push_back(cb_w0, 8);
    cb_push_back(cb_wp1, 64);
    cb_push_back(cb_wp2, 64);
    scatter_wbp(wbp1_l1, cb_wd1, cb_bd1, cb_bp1);
    scatter_wbp(wbp2_l1, cb_wd2, cb_bd2, cb_bp2);

    // Repurpose entire 12,288B cb_mscr: [0..255] = zero_row, [256..] = up to 47 prefetched mel rows!
    uint32_t* zrow32 = reinterpret_cast<uint32_t*>(scr_l1);
    for (uint32_t i = 0; i < 64u; ++i) zrow32[i] = 0;
    const uint16_t* zero_row = reinterpret_cast<const uint16_t*>(scr_l1);
    const uint32_t mel_buf_l1 = scr_l1 + 256u;
    const volatile tt_l1_ptr uint16_t* mel_buf = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(mel_buf_l1);

    volatile tt_l1_ptr int32_t* L2_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);
    volatile tt_l1_ptr int32_t* L1_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1 + 128);
    volatile tt_l1_ptr int32_t* L0_ptr = L1_ptr + 16;

    uint32_t cum[17];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L2_ptr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho2) u_lb = Ho2;
        cum[b + 1] = cum[b] + ((u_lb + 1u) >> 1);
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t b = 0;
    int32_t last_ho0_b = -1;
    int32_t last_ho0   = -999;

    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t u_loc = v - cum[b];
        int32_t L1_b   = L1_ptr[b];
        int32_t L0_b   = L0_ptr[b];
        uint32_t sr_start = (v == v_start && u_loc > 0u) ? 0u : 1u;

        // Compute exact range [h_lo, h_hi] of mel rows needed for entire unit v (<= 23 rows = 5.8KB!)
        int32_t ho1_min = static_cast<int32_t>(4u * u_loc) - 1 + static_cast<int32_t>(sr_start);
        int32_t ho1_max = static_cast<int32_t>(4u * u_loc) + 3;
        if (ho1_min < 0) ho1_min = 0;
        if (ho1_max >= L1_b) ho1_max = L1_b - 1;
        int32_t h_lo = 0, h_hi = -1;
        if (ho1_min <= ho1_max) {
            int32_t ho0_lo = 2 * ho1_min - 1;
            if (ho0_lo < 0) ho0_lo = 0;
            int32_t ho0_hi = 2 * ho1_max + 1;
            if (ho0_hi >= L0_b) ho0_hi = L0_b - 1;
            h_lo = 2 * ho0_lo - 1;
            if (h_lo < 0) h_lo = 0;
            h_hi = 2 * ho0_hi + 1;
            if (h_hi >= static_cast<int32_t>(Hin)) h_hi = static_cast<int32_t>(Hin) - 1;
            uint32_t base_row = b * Hin;
            for (int32_t h = h_lo; h <= h_hi; ++h) {
                noc_async_read_page(base_row + static_cast<uint32_t>(h), mel_acc, mel_buf_l1 + static_cast<uint32_t>(h - h_lo) * 256u);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        for (uint32_t sr = sr_start; sr < 5u; ++sr) {
            int32_t ho1 = static_cast<int32_t>(4u * u_loc) - 1 + static_cast<int32_t>(sr);
            if (ho1 >= 0 && ho1 < L1_b) {
                bool need_prev = (ho1 > 0) && !((int32_t)b == last_ho0_b && last_ho0 == 2 * ho1 - 1);
                if (need_prev) {
                    build_sub0_patch_from_buf(2 * ho1 - 1, L0_b, Hin, Wi0, Wo0, h_lo, mel_buf, zero_row, cb_patch);
                }
                build_sub0_patch_from_buf(2 * ho1,     L0_b, Hin, Wi0, Wo0, h_lo, mel_buf, zero_row, cb_patch);
                build_sub0_patch_from_buf(2 * ho1 + 1, L0_b, Hin, Wi0, Wo0, h_lo, mel_buf, zero_row, cb_patch);
                last_ho0_b = (int32_t)b;
                last_ho0   = 2 * ho1 + 1;
            }
        }
    }
}
