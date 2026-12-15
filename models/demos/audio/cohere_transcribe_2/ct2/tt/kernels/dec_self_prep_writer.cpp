// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Self-KV Cache Writer (BRISC)
// Per-bi scratch eliminates ALL mid-loop noc_async_writes_flushed() barriers,
//      interleaved V[bi] then K[bi] overlaps with TRISC streaming!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t k_addr   = get_arg_val<uint32_t>(0);
    const uint32_t v_addr   = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t base_b   = get_arg_val<uint32_t>(3); // 0..N_CORES-1

    constexpr uint32_t Lmax_t  = get_compile_time_arg_val(0); // 16 (Lmax=512)
    constexpr uint32_t K_FMT   = get_compile_time_arg_val(1); // 0=BF16, 1=BFP8_B, 2=BFP4_B
    constexpr uint32_t V_FMT   = get_compile_time_arg_val(2); // 0=BF16, 1=BFP8_B, 2=BFP4_B
    constexpr uint32_t BPC     = get_compile_time_arg_val(3); // 1..5
    constexpr uint32_t N_CORES = get_compile_time_arg_val(4); // 110
    constexpr auto k_args   = TensorAccessorArgs<5>();
    constexpr auto v_args   = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_pos  = 11; // [0..4095]=pos, [4096..]=pack_l1[BPC]
    constexpr uint32_t cb_kout = 17; // 4*BPC tiles: BF16 (2048B) / BFP8_B (1088B) / BFP4_B (576B)
    constexpr uint32_t cb_vout = 18; // 8 tiles (2x4 double-buffered)
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t K_TB = (K_FMT == 1) ? 1088u : ((K_FMT == 2) ? 576u : 2048u);
    constexpr uint32_t V_TB = (V_FMT == 1) ? 1088u : ((V_FMT == 2) ? 576u : 2048u);

    const auto k_acc   = TensorAccessor(k_args, k_addr);
    const auto v_acc   = TensorAccessor(v_args, v_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    uint32_t pos_l1  = get_write_ptr(cb_pos);
    uint32_t pack_l1_base = (pos_l1 + 4096u + 63u) & ~63u;
    const uint32_t kout_base = get_read_ptr(cb_kout);
    noc_async_read_page(0, pos_acc, pos_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        const uint32_t pack_l1 = pack_l1_base + bi * 24u * 192u;
        int32_t pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_l1)[b];
        uint32_t row_t = static_cast<uint32_t>(pos) >> 5;
        uint32_t ri    = static_cast<uint32_t>(pos) & 31u;
        bool valid = (pos >= 0 && row_t < Lmax_t);
        uint32_t b_base = b * 4u;

        const uint32_t bf16_off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
        const uint32_t exp_off0  = (ri < 16u) ? ri : (32u + (ri - 16u));
        const uint32_t exp_off1  = exp_off0 + 16u;
        const uint32_t bfp8_m0   = (ri < 16u) ? (64u + ri * 16u) : (576u + (ri - 16u) * 16u);
        const uint32_t bfp8_m1   = bfp8_m0 + 256u;
        const uint32_t bfp4_m0   = (ri < 16u) ? (64u + ri * 8u) : (320u + (ri - 16u) * 8u);
        const uint32_t bfp4_m1   = bfp4_m0 + 128u;

        // 1. Write V immediately on arrival
        cb_wait_front(cb_vout, 4);
        if (valid) {
            invalidate_l1_cache();
            uint32_t v_l1 = get_read_ptr(cb_vout);
            if constexpr (V_FMT == 0) {
                for (uint32_t h = 0; h < 4; ++h) {
                    uint32_t src_off0 = h * 32u;
                    uint32_t src_off1 = 512u + src_off0;
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = v_l1 + k * TILE_BYTES;
                        uint64_t dst0 = v_acc.get_noc_addr(tile_base + k, bf16_off0);
                        noc_async_write_one_packet(src_tile + src_off0, dst0,        32u);
                        noc_async_write_one_packet(src_tile + src_off1, dst0 + 512u, 32u);
                    }
                }
            } else if constexpr (V_FMT == 1) {
                const uint32_t m0_mod = bfp8_m0 & 63u;
                const uint32_t m1_mod = bfp8_m1 & 63u;
                for (uint32_t h = 0; h < 4; ++h) {
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = v_l1 + k * V_TB;
                        uint32_t slot_l1  = pack_l1 + (h * 4u + k) * 192u;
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
                        uint64_t tile_noc = v_acc.get_noc_addr(tile_base + k, 0u);
                        noc_async_write_one_packet(exp_blk + exp_off0, tile_noc + exp_off0, 1u);
                        noc_async_write_one_packet(exp_blk + exp_off1, tile_noc + exp_off1, 1u);
                        noc_async_write_one_packet(m0_blk  + m0_mod,   tile_noc + bfp8_m0,  16u);
                        noc_async_write_one_packet(m1_blk  + m1_mod,   tile_noc + bfp8_m1,  16u);
                    }
                }
            } else {
                const uint32_t m0_mod = bfp4_m0 & 63u;
                const uint32_t m1_mod = bfp4_m1 & 63u;
                for (uint32_t h = 0; h < 4; ++h) {
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = v_l1 + k * V_TB;
                        uint32_t slot_l1  = pack_l1 + (h * 4u + k) * 192u;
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
                        uint64_t tile_noc = v_acc.get_noc_addr(tile_base + k, 0u);
                        noc_async_write_one_packet(exp_blk + exp_off0, tile_noc + exp_off0, 1u);
                        noc_async_write_one_packet(exp_blk + exp_off1, tile_noc + exp_off1, 1u);
                        noc_async_write_one_packet(m0_blk  + m0_mod,   tile_noc + bfp4_m0,  8u);
                        noc_async_write_one_packet(m1_blk  + m1_mod,   tile_noc + bfp4_m1,  8u);
                    }
                }
            }
        }
        cb_pop_front(cb_vout, 4);

        // 2. Dual-NOC K_rot scatter: BRISC writes h=0,1 on NOC1
        cb_wait_front(cb_kout, 4u * (bi + 1u));
        if (valid) {
            invalidate_l1_cache();
            uint32_t k_l1 = kout_base + bi * 4u * K_TB;
            if constexpr (K_FMT == 0) {
                for (uint32_t h = 0; h < 2; ++h) {
                    uint32_t src_off0 = h * 32u;
                    uint32_t src_off1 = 512u + src_off0;
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = k_l1 + k * TILE_BYTES;
                        uint64_t dst0 = k_acc.get_noc_addr(tile_base + k, bf16_off0);
                        noc_async_write_one_packet(src_tile + src_off0, dst0,        32u);
                        noc_async_write_one_packet(src_tile + src_off1, dst0 + 512u, 32u);
                    }
                }
            } else if constexpr (K_FMT == 1) {
                const uint32_t m0_mod = bfp8_m0 & 63u;
                const uint32_t m1_mod = bfp8_m1 & 63u;
                const uint32_t k_scr  = pack_l1 + 16u * 192u;
                for (uint32_t h = 0; h < 2; ++h) {
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = k_l1 + k * K_TB;
                        uint32_t slot_l1  = k_scr + (h * 4u + k) * 192u;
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
                const uint32_t m0_mod = bfp4_m0 & 63u;
                const uint32_t m1_mod = bfp4_m1 & 63u;
                const uint32_t k_scr  = pack_l1 + 16u * 192u;
                for (uint32_t h = 0; h < 2; ++h) {
                    uint32_t tile_base = ((b_base + h) * Lmax_t + row_t) * 4u;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t src_tile = k_l1 + k * K_TB;
                        uint32_t slot_l1  = k_scr + (h * 4u + k) * 192u;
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
