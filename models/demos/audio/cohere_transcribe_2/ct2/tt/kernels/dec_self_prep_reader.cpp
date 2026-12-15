// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Self-Attn QKV Split + Q/K RMSNorm + Llama RoPE + Direct KV Write Reader (NCRISC)
// Optimizations:
//   1. Issues ALL BPC=5 cossin 512B DRAM reads UPFRONT in one parallel burst (zero DRAM latency inside bi loop!).
//   2. Double-buffered cb_x (16 tiles, both slots pre-zeroed ONCE), cb_vin (8), cb_cos (8), cb_sin (8) -> full reader/TRISC overlap!
//   3. One-packet NOC reads/writes for all 32B L1 gathers and 1B/8B/16B DRAM scatters!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t qkv_addr    = get_arg_val<uint32_t>(0);
    const uint32_t qkn_addr    = get_arg_val<uint32_t>(1);
    const uint32_t cossin_addr = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr    = get_arg_val<uint32_t>(3);
    const uint32_t k_addr      = get_arg_val<uint32_t>(4);
    const uint32_t base_b      = get_arg_val<uint32_t>(5); // 0..N_CORES-1

    constexpr uint32_t scaler_pack = get_compile_time_arg_val(0); // packed 2x bf16(1/128)
    constexpr uint32_t Lmax_t      = get_compile_time_arg_val(1); // 16 (Lmax=512)
    constexpr uint32_t K_FMT       = get_compile_time_arg_val(2); // 0=BF16, 1=BFP8_B, 2=BFP4_B
    constexpr uint32_t V_FMT       = get_compile_time_arg_val(3); // 0=BF16, 1=BFP8_B, 2=BFP4_B
    constexpr uint32_t BPC         = get_compile_time_arg_val(4); // 1..5
    constexpr uint32_t N_CORES     = get_compile_time_arg_val(5); // 110
    constexpr auto qkv_args    = TensorAccessorArgs<6>();
    constexpr auto qkn_args    = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto cossin_args = TensorAccessorArgs<qkn_args.next_compile_time_args_offset()>();
    constexpr auto pos_args    = TensorAccessorArgs<cossin_args.next_compile_time_args_offset()>();
    constexpr auto k_args      = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x      = 0;  // 16 tiles (2x8 double-buffered Q[0..3], K[4..7])
    constexpr uint32_t cb_w      = 1;  // 8 tiles (sqn[0..3], skn[4..7])
    constexpr uint32_t cb_cos    = 2;  // 8 tiles (2x4 double-buffered cos[pos] row 0)
    constexpr uint32_t cb_sin    = 3;  // 8 tiles (2x4 double-buffered sin[pos] row 0)
    constexpr uint32_t cb_tm     = 4;  // 1 tile  (sharded tm_sh already in L1!)
    constexpr uint32_t cb_scaler = 5;  // 1 tile  (1/128)
    constexpr uint32_t cb_rscr   = 12; // [0..511]=qkn, [512..512+512*BPC-1]=cossin[BPC], [+0..4095]=pos, [+4096..]=k_scr
    constexpr uint32_t cb_kout   = 17; // 4*BPC tiles K_rot (shared read by BRISC h=0,1 & NCRISC h=2,3!)
    constexpr uint32_t cb_vout   = 18; // 8 tiles -> BRISC DRAM scatter
    constexpr uint32_t cb_vin    = 19; // 8 tiles BF16 -> TRISC hardware pack to cb_vout
    constexpr uint32_t cb_vdst   = (V_FMT == 0) ? cb_vout : cb_vin;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t K_TB       = (K_FMT == 1) ? 1088u : ((K_FMT == 2) ? 576u : 2048u);

    // Expose already-resident local-L1 sharded tm_sh immediately
    cb_reserve_back(cb_tm, 1);
    cb_push_back(cb_tm, 1);

    const auto qkv_acc    = TensorAccessor(qkv_args, qkv_addr);
    const auto qkn_acc    = TensorAccessor(qkn_args, qkn_addr);
    const auto cossin_acc = TensorAccessor(cossin_args, cossin_addr);
    const auto pos_acc    = TensorAccessor(pos_args, pos_addr);
    const auto k_acc      = TensorAccessor(k_args, k_addr);

    cb_reserve_back(cb_rscr, 1);
    uint32_t scr_l1 = get_write_ptr(cb_rscr);
    uint32_t qkn_l1 = scr_l1;
    uint32_t cs_l1  = scr_l1 + 512u;
    uint32_t pos_l1 = cs_l1 + 512u * BPC;
    uint32_t k_scr  = pos_l1 + 4096u;
    const uint32_t kout_base = get_read_ptr(cb_kout);

    // Kick off pos + compact 512B qkn_rm ONCE
    noc_async_read_page(0, pos_acc, pos_l1);
    noc_async_read_page(0, qkn_acc, qkn_l1);

    // Fill cb_scaler ONCE while pos + qkn_rm reads are in flight!
    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            sp[i] = scaler_pack;
        }
    }
    cb_push_back(cb_scaler, 1);

    // Wait for pos + qkn_rm first so we can kick off ALL BPC cossin DRAM reads BEFORE zeroing cb_x padding!
    noc_async_read_barrier();
    invalidate_l1_cache();

    int32_t pos_arr[BPC];
    bool active_arr[BPC];
    for (uint32_t bi = 0; bi < BPC; ++bi) {
        int32_t p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_l1)[base_b + bi * N_CORES];
        pos_arr[bi] = p;
        bool act = (p >= 0 && static_cast<uint32_t>(p) < Lmax_t * 32u);
        active_arr[bi] = act;
        if (act) {
            noc_async_read_page(static_cast<uint32_t>(p), cossin_acc, cs_l1 + bi * 512u);
        }
    }

    // Zero BOTH double-buffer slots of cb_x padding ONCE while all BPC cossin DRAM reads are in flight!
    {
        uint32_t x_base = get_write_ptr(cb_x);
        for (uint32_t slot = 0; slot < 2u; ++slot) {
            uint32_t q0_l1 = x_base + slot * 8u * TILE_BYTES;
            uint32_t k0_l1 = q0_l1 + 4u * TILE_BYTES;
            for (uint32_t k = 0; k < 4; ++k) {
                uint32_t* q0p = reinterpret_cast<uint32_t*>(q0_l1 + k * TILE_BYTES + 256u);
                uint32_t* q1p = reinterpret_cast<uint32_t*>(q0_l1 + k * TILE_BYTES + 768u);
                uint32_t* q23 = reinterpret_cast<uint32_t*>(q0_l1 + k * TILE_BYTES + 1024u);
                for (uint32_t i = 0; i < 64; ++i) { q0p[i] = 0; q1p[i] = 0; }
                for (uint32_t i = 0; i < 256; ++i) { q23[i] = 0; }

                uint32_t* k0p = reinterpret_cast<uint32_t*>(k0_l1 + k * TILE_BYTES + 128u);
                uint32_t* k1p = reinterpret_cast<uint32_t*>(k0_l1 + k * TILE_BYTES + 640u);
                uint32_t* k23 = reinterpret_cast<uint32_t*>(k0_l1 + k * TILE_BYTES + 1024u);
                for (uint32_t i = 0; i < 96; ++i) { k0p[i] = 0; k1p[i] = 0; }
                for (uint32_t i = 0; i < 256; ++i) { k23[i] = 0; }
            }
        }
    }

    // Scatter qkn_rm -> cb_w ONCE immediately (still overlapping with cossin DRAM reads!)
    cb_reserve_back(cb_w, 8);
    {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qkn_l1);
        uint32_t dst_base = get_write_ptr(cb_w);
        for (uint32_t c = 0; c < 8; ++c) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base);
            uint32_t s = c * 16u;
            for (uint32_t i = 0; i < 8; ++i) {
                dst[i] = src[s + i];
                dst[128 + i] = src[s + 8 + i];
            }
            dst_base += TILE_BYTES;
        }
    }
    cb_push_back(cb_w, 8);

    // Phase 1: Stream all BPC batches of (Q, K, V, cos, sin) with double-buffering (zero cossin DRAM reads here!)
    bool cs_ready = false;
    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        const bool active = active_arr[bi];

        cb_reserve_back(cb_x, 8);
        cb_reserve_back(cb_vdst, 4);
        if (active) {
            uint32_t x_l1 = get_write_ptr(cb_x);
            uint32_t q_l1 = x_l1;
            uint32_t k_l1 = x_l1 + 4 * TILE_BYTES;
            uint32_t v_l1 = get_write_ptr(cb_vdst);

            uint32_t tr = b >> 5;
            uint32_t ri = b & 31u;
            uint32_t in_off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
            uint32_t row_tile_base = tr * 64u;

            // Q: 8 heads (tiles 0..31) -> rows 0..7 of q_l1
            for (uint32_t h = 0; h < 8; ++h) {
                uint32_t d0 = h * 32u;
                uint32_t d1 = 512u + d0;
                uint32_t hb = row_tile_base + h * 4u;
                for (uint32_t k = 0; k < 4; ++k) {
                    uint64_t a0 = qkv_acc.get_noc_addr(hb + k, in_off0);
                    uint32_t dst = q_l1 + k * TILE_BYTES;
                    noc_async_read_one_packet(a0, dst + d0, 32u);
                    noc_async_read_one_packet(a0 + 512u, dst + d1, 32u);
                }
            }
            // K: 4 heads (tiles 32..47) -> rows 0..3 of k_l1
            for (uint32_t h = 0; h < 4; ++h) {
                uint32_t d0 = h * 32u;
                uint32_t d1 = 512u + d0;
                uint32_t hb = row_tile_base + 32u + h * 4u;
                for (uint32_t k = 0; k < 4; ++k) {
                    uint64_t a0 = qkv_acc.get_noc_addr(hb + k, in_off0);
                    uint32_t dst = k_l1 + k * TILE_BYTES;
                    noc_async_read_one_packet(a0, dst + d0, 32u);
                    noc_async_read_one_packet(a0 + 512u, dst + d1, 32u);
                }
            }
            // V: 4 heads (tiles 48..63) -> rows 0..3 in cb_vdst
            for (uint32_t h = 0; h < 4; ++h) {
                uint32_t d0 = h * 32u;
                uint32_t d1 = 512u + d0;
                uint32_t hb = row_tile_base + 48u + h * 4u;
                for (uint32_t k = 0; k < 4; ++k) {
                    uint64_t a0 = qkv_acc.get_noc_addr(hb + k, in_off0);
                    uint32_t dst = v_l1 + k * TILE_BYTES;
                    noc_async_read_one_packet(a0, dst + d0, 32u);
                    noc_async_read_one_packet(a0 + 512u, dst + d1, 32u);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_vdst, 4);
            cb_push_back(cb_x, 8);

            if (!cs_ready) {
                invalidate_l1_cache();
                cs_ready = true;
            }
            cb_reserve_back(cb_cos, 4);
            cb_reserve_back(cb_sin, 4);
            {
                uint32_t cs_bi = cs_l1 + bi * 512u;
                volatile tt_l1_ptr uint32_t* src_c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs_bi);
                volatile tt_l1_ptr uint32_t* src_s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs_bi + 256u);
                uint32_t cos_base = get_write_ptr(cb_cos);
                uint32_t sin_base = get_write_ptr(cb_sin);
                for (uint32_t c = 0; c < 4; ++c) {
                    volatile tt_l1_ptr uint32_t* dc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_base);
                    volatile tt_l1_ptr uint32_t* ds = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_base);
                    uint32_t s = c * 16u;
                    for (uint32_t i = 0; i < 8; ++i) {
                        dc[i] = src_c[s + i];
                        dc[128 + i] = src_c[s + 8 + i];
                        ds[i] = src_s[s + i];
                        ds[128 + i] = src_s[s + 8 + i];
                    }
                    cos_base += TILE_BYTES;
                    sin_base += TILE_BYTES;
                }
            }
            cb_push_back(cb_cos, 4);
            cb_push_back(cb_sin, 4);
        } else {
            cb_push_back(cb_vdst, 4);
            cb_push_back(cb_x, 8);
            cb_reserve_back(cb_cos, 4);
            cb_reserve_back(cb_sin, 4);
            cb_push_back(cb_cos, 4);
            cb_push_back(cb_sin, 4);
        }
    }

    // Phase 2: Blast all K_rot h=2,3 DRAM writes on NOC0
    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        const int32_t pos_i = pos_arr[bi];
        uint32_t pos = static_cast<uint32_t>(pos_i);
        uint32_t row_t = pos >> 5;
        uint32_t r_pos = pos & 31u;
        bool valid = active_arr[bi];
        cb_wait_front(cb_kout, 4u * (bi + 1u));
        if (valid) {
            uint32_t k_l1_out = kout_base + bi * 4u * K_TB;
            uint32_t b_base = b * 4u;
            if constexpr (K_FMT == 0) {
                const uint32_t bf16_off0 = (r_pos < 16u) ? (r_pos * 32u) : (1024u + (r_pos - 16u) * 32u);
                for (uint32_t h = 2; h < 4; ++h) {
                    uint32_t src_off0 = h * 32u;
                    uint32_t src_off1 = 512u + src_off0;
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = k_l1_out + k * TILE_BYTES;
                        uint64_t dst0 = k_acc.get_noc_addr(tile_base + k, bf16_off0);
                        noc_async_write_one_packet(src_tile + src_off0, dst0,        32u);
                        noc_async_write_one_packet(src_tile + src_off1, dst0 + 512u, 32u);
                    }
                }
            } else if constexpr (K_FMT == 1) {
                invalidate_l1_cache();
                const uint32_t exp_off0 = (r_pos < 16u) ? r_pos : (32u + (r_pos - 16u));
                const uint32_t exp_off1 = exp_off0 + 16u;
                const uint32_t bfp8_m0  = (r_pos < 16u) ? (64u + r_pos * 16u) : (576u + (r_pos - 16u) * 16u);
                const uint32_t bfp8_m1  = bfp8_m0 + 256u;
                const uint32_t m0_mod   = bfp8_m0 & 63u;
                const uint32_t m1_mod   = bfp8_m1 & 63u;
                for (uint32_t h = 2; h < 4; ++h) {
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = k_l1_out + k * K_TB;
                        uint32_t slot_l1  = k_scr + (bi * 8u + (h - 2u) * 4u + k) * 192u;
                        uint32_t exp_blk  = slot_l1;
                        uint32_t m0_blk   = slot_l1 + 64u;
                        uint32_t m1_blk   = slot_l1 + 128u;
                        const uint8_t* s_exp = reinterpret_cast<const uint8_t*>(src_tile);
                        *reinterpret_cast<uint8_t*>(exp_blk + exp_off0) = s_exp[h];
                        *reinterpret_cast<uint8_t*>(exp_blk + exp_off1) = s_exp[16u + h];
                        const uint32_t* sm0 = reinterpret_cast<const uint32_t*>(src_tile + 64u + h * 16u);
                        const uint32_t* sm1 = reinterpret_cast<const uint32_t*>(src_tile + 320u + h * 16u);
                        uint32_t* dm0 = reinterpret_cast<uint32_t*>(m0_blk + m0_mod);
                        uint32_t* dm1 = reinterpret_cast<uint32_t*>(m1_blk + m1_mod);
                        dm0[0] = sm0[0]; dm0[1] = sm0[1]; dm0[2] = sm0[2]; dm0[3] = sm0[3];
                        dm1[0] = sm1[0]; dm1[1] = sm1[1]; dm1[2] = sm1[2]; dm1[3] = sm1[3];
                        uint64_t tile_noc = k_acc.get_noc_addr(tile_base + k, 0u);
                        noc_async_write_one_packet(exp_blk + exp_off0, tile_noc + exp_off0, 1u);
                        noc_async_write_one_packet(exp_blk + exp_off1, tile_noc + exp_off1, 1u);
                        noc_async_write_one_packet(m0_blk  + m0_mod,   tile_noc + bfp8_m0,  16u);
                        noc_async_write_one_packet(m1_blk  + m1_mod,   tile_noc + bfp8_m1,  16u);
                    }
                }
            } else {
                invalidate_l1_cache();
                const uint32_t exp_off0 = (r_pos < 16u) ? r_pos : (32u + (r_pos - 16u));
                const uint32_t exp_off1 = exp_off0 + 16u;
                const uint32_t bfp4_m0  = (r_pos < 16u) ? (64u + r_pos * 8u) : (320u + (r_pos - 16u) * 8u);
                const uint32_t bfp4_m1  = bfp4_m0 + 128u;
                const uint32_t m0_mod   = bfp4_m0 & 63u;
                const uint32_t m1_mod   = bfp4_m1 & 63u;
                for (uint32_t h = 2; h < 4; ++h) {
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = k_l1_out + k * K_TB;
                        uint32_t slot_l1  = k_scr + (bi * 8u + (h - 2u) * 4u + k) * 192u;
                        uint32_t exp_blk  = slot_l1;
                        uint32_t m0_blk   = slot_l1 + 64u;
                        uint32_t m1_blk   = slot_l1 + 128u;
                        const uint8_t* s_exp = reinterpret_cast<const uint8_t*>(src_tile);
                        *reinterpret_cast<uint8_t*>(exp_blk + exp_off0) = s_exp[h];
                        *reinterpret_cast<uint8_t*>(exp_blk + exp_off1) = s_exp[16u + h];
                        const uint32_t* sm0 = reinterpret_cast<const uint32_t*>(src_tile + 64u + h * 8u);
                        const uint32_t* sm1 = reinterpret_cast<const uint32_t*>(src_tile + 192u + h * 8u);
                        uint32_t* dm0 = reinterpret_cast<uint32_t*>(m0_blk + m0_mod);
                        uint32_t* dm1 = reinterpret_cast<uint32_t*>(m1_blk + m1_mod);
                        dm0[0] = sm0[0]; dm0[1] = sm0[1];
                        dm1[0] = sm1[0]; dm1[1] = sm1[1];
                        uint64_t tile_noc = k_acc.get_noc_addr(tile_base + k, 0u);
                        noc_async_write_one_packet(exp_blk + exp_off0, tile_noc + exp_off0, 1u);
                        noc_async_write_one_packet(exp_blk + exp_off1, tile_noc + exp_off1, 1u);
                        noc_async_write_one_packet(m0_blk  + m0_mod,   tile_noc + bfp4_m0,  8u);
                        noc_async_write_one_packet(m1_blk  + m1_mod,   tile_noc + bfp4_m1,  8u);
                    }
                }
            }
        }
    }
    noc_async_write_barrier();
}
