// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder Self-Attn K/V + RoPE + Direct KV-Cache Update Dual-RISC NCRISC Kernel (v4 - Multi-User U!):
// Runs on NOC1 in 100% parallel with BRISC's Q gather & TRISC's Q RMSNorm across U users per core!
// - Loads kn, trans, pos_i32 ONCE for all U users!
// - Skips KV-pool DRAM writes when int32(pos) < 0 (empty slot)!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);          // 8
    constexpr uint32_t KV = get_compile_time_arg_val(1);         // 4
    constexpr uint32_t hd_t = get_compile_time_arg_val(2);       // 4
    constexpr uint32_t pos_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t k_wt = get_compile_time_arg_val(4);
    constexpr uint32_t k_off = get_compile_time_arg_val(5);
    constexpr uint32_t v_wt = get_compile_time_arg_val(6);
    constexpr uint32_t v_off = get_compile_time_arg_val(7);
    constexpr uint32_t UPDATE_KV_POOL = get_compile_time_arg_val(8);
    constexpr uint32_t blocks_per_user = get_compile_time_arg_val(9);
    constexpr uint32_t blk_tiles = get_compile_time_arg_val(10);  // 2 (blk_sz=64)
    constexpr uint32_t U = get_compile_time_arg_val(11);          // users per core
    constexpr uint32_t KV_IS_BFP8 = get_compile_time_arg_val(12); // 1 if self_k/v_pool is BFP8_B
    constexpr uint32_t HAS_SLOT_IDX = get_compile_time_arg_val(13); // 1 if explicit slot_idx tensor provided

    const uint32_t b_start = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t kn_addr = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_arg_val<uint32_t>(4);
    const uint32_t cos_addr = get_arg_val<uint32_t>(5);
    const uint32_t sin_addr = get_arg_val<uint32_t>(6);
    const uint32_t trans_addr = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_id_kn = tt::CBIndex::c_3;
    constexpr uint32_t cb_id_cos = tt::CBIndex::c_4;
    constexpr uint32_t cb_id_sin = tt::CBIndex::c_5;
    constexpr uint32_t cb_id_trans = tt::CBIndex::c_6;
    constexpr uint32_t cb_id_scr = tt::CBIndex::c_7;
    constexpr uint32_t cb_id_k_in = tt::CBIndex::c_8;
    constexpr uint32_t cb_id_v_in = tt::CBIndex::c_9;
    constexpr uint32_t cb_id_k_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_id_v_out = tt::CBIndex::c_18;

    const uint32_t tile_bytes = get_tile_size(cb_id_k_in);          // 2048 (BF16)
    const uint32_t kv_out_tile_bytes = get_tile_size(cb_id_k_out);  // 1088 (BFP8) or 2048 (BF16)

    constexpr auto k_args = TensorAccessorArgs<14>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto kn_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<kn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto trans_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    const auto s_k = TensorAccessor(k_args, k_addr);
    const auto s_v = TensorAccessor(v_args, v_addr);
    const auto s_kn = TensorAccessor(kn_args, kn_addr);
    const auto s_pos = TensorAccessor(pos_args, pos_addr);
    const auto s_cos = TensorAccessor(cos_args, cos_addr);
    const auto s_sin = TensorAccessor(sin_args, sin_addr);
    const auto s_trans = TensorAccessor(trans_args, trans_addr);

    CircularBuffer cb_kn(cb_id_kn);
    CircularBuffer cb_cos(cb_id_cos);
    CircularBuffer cb_sin(cb_id_sin);
    CircularBuffer cb_trans(cb_id_trans);
    CircularBuffer cb_scr(cb_id_scr);
    CircularBuffer cb_k_in(cb_id_k_in);
    CircularBuffer cb_v_in(cb_id_v_in);
    CircularBuffer cb_k_out(cb_id_k_out);
    CircularBuffer cb_v_out(cb_id_v_out);

    // Load kn, trans, pos[0..B_dec-1] ONCE (overlapped with user 0 K/V gather!)
    cb_kn.reserve_back(hd_t);
    cb_trans.reserve_back(1);
    uint32_t kn_l1 = cb_kn.get_write_ptr();
    for (uint32_t c = 0; c < hd_t; ++c) {
        noc_async_read(s_kn.get_noc_addr(c), kn_l1 + c * tile_bytes, tile_bytes);
    }
    noc_async_read(s_trans.get_noc_addr(0), cb_trans.get_write_ptr(), tile_bytes);

    const uint32_t scr_l1 = cb_scr.get_write_ptr();
    noc_async_read(s_pos.get_noc_addr(0), scr_l1, pos_bytes);

    constexpr uint32_t pos_stride = (pos_bytes + 63u) & ~63u;
    const uint32_t slot_scr_l1 = scr_l1 + pos_stride;
    if constexpr (UPDATE_KV_POOL == 1 && HAS_SLOT_IDX == 1) {
        constexpr auto kpool_args_s = TensorAccessorArgs<trans_args.next_compile_time_args_offset()>();
        constexpr auto vpool_args_s = TensorAccessorArgs<kpool_args_s.next_compile_time_args_offset()>();
        constexpr uint32_t slot_cta =
            (UPDATE_KV_POOL == 1 && HAS_SLOT_IDX == 1) ? vpool_args_s.next_compile_time_args_offset() : 14u;
        constexpr auto slot_args_s = TensorAccessorArgs<slot_cta>();
        const uint32_t slot_addr = get_arg_val<uint32_t>(10);
        const auto s_slot = TensorAccessor(slot_args_s, slot_addr);
        noc_async_read(s_slot.get_noc_addr(0), slot_scr_l1, pos_bytes);
    }
    constexpr uint32_t cs_row_bytes = hd_t * 64u;  // 256B
    const uint32_t cos_tmp = scr_l1 + ((HAS_SLOT_IDX == 1) ? (2u * pos_stride) : pos_stride);
    const uint32_t sin_tmp = cos_tmp + cs_row_bytes;
    const uint32_t kexp_buf = sin_tmp + cs_row_bytes;                 // KV * hd_t * 64B (64B aligned)
    const uint32_t vexp_buf = kexp_buf + (KV * hd_t * 64u);           // KV * hd_t * 64B (64B aligned)
    const uint32_t kman_buf = vexp_buf + (KV * hd_t * 64u);           // KV * hd_t * 32B (16B aligned for BFP4 8B writes)
    const uint32_t vman_buf = kman_buf + (KV * hd_t * 32u);           // KV * hd_t * 32B (16B aligned for BFP4 8B writes)

    const uint32_t kpool_addr = (UPDATE_KV_POOL == 1) ? get_arg_val<uint32_t>(8) : 0u;
    const uint32_t vpool_addr = (UPDATE_KV_POOL == 1) ? get_arg_val<uint32_t>(9) : 0u;

    // Pre-fill 64B BFP8/BFP4 exponent templates with 0x7F (scale ~1.0 so stale rows stay in [-1, 1] for row==0)
    if constexpr (UPDATE_KV_POOL == 1 && KV_IS_BFP8 >= 1) {
        volatile tt_l1_ptr uint32_t* kz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kexp_buf);
        volatile tt_l1_ptr uint32_t* vz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vexp_buf);
        for (uint32_t i = 0; i < KV * hd_t * 16u; ++i) {
            kz[i] = 0x7F7F7F7Fu;
            vz[i] = 0x7F7F7F7Fu;
        }
    }

    bool prev_kv_unpopped = false;
    bool prev_row0_dirty = false;

    for (uint32_t lu = 0; lu < U; ++lu) {
        const uint32_t b = b_start + lu;
        const uint32_t mt = b >> 5;
        const uint32_t r = b & 31;
        const uint32_t f_off = (r >= 16) ? 1024 : 0;
        const uint32_t f_row_off = f_off + (r & 15) * 32;

        // For lu >= 1, pos_i32 is ALREADY in L1 -> overlap cos/sin reads with K/V gather!
        // (ZERO BFP8 exp-header DRAM reads needed: row>0 uses aligned 1-byte exponent writes!)
        bool is_valid = false;
        uint32_t pos = 0u;
        uint32_t blk_idx = 0u, ti = 0u, row = 0u;
        if (lu > 0) {
            const int32_t raw_pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr_l1)[b];
            is_valid = (raw_pos >= 0);
            pos = is_valid ? static_cast<uint32_t>(raw_pos) : 0u;
            if (is_valid) {
                noc_async_read(s_cos.get_noc_addr(pos), cos_tmp, cs_row_bytes);
                noc_async_read(s_sin.get_noc_addr(pos), sin_tmp, cs_row_bytes);
                if constexpr (UPDATE_KV_POOL == 1) {
                    const uint32_t blk_sz = blk_tiles << 5;
                    const uint32_t blk = pos / blk_sz;
                    const uint32_t in_blk = pos - blk * blk_sz;
                    ti = in_blk >> 5;
                    row = in_blk & 31u;
                    const uint32_t kv_slot_lu =
                        (HAS_SLOT_IDX == 1) ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_scr_l1)[b] : b;
                    blk_idx = kv_slot_lu * blocks_per_user + blk;
                }
            }
        }

        cb_k_in.reserve_back(hd_t);
        uint32_t v_dst_l1 = 0u;
        if constexpr (UPDATE_KV_POOL == 1 && KV_IS_BFP8 >= 1) {
            cb_v_in.reserve_back(hd_t);
            v_dst_l1 = cb_v_in.get_write_ptr();
        } else {
            v_dst_l1 =
                (UPDATE_KV_POOL == 1) ? cb_v_out.get_write_ptr() : (cb_v_out.get_write_ptr() + lu * hd_t * tile_bytes);
        }
        const uint32_t v_row_base = mt * v_wt + v_off;
        const uint32_t k_dst_l1 = cb_k_in.get_write_ptr();
        const uint32_t k_row_base = mt * k_wt + k_off;
        for (uint32_t h = 0; h < KV; ++h) {
            const uint32_t h_off = h * 32;
            for (uint32_t c = 0; c < hd_t; ++c) {
                const uint32_t v_page = v_row_base + h * hd_t + c;
                const uint32_t v_td = v_dst_l1 + c * tile_bytes;
                noc_async_read(s_v.get_noc_addr(v_page, f_row_off), v_td + h_off, 32);
                noc_async_read(s_v.get_noc_addr(v_page, f_row_off + 512), v_td + 512 + h_off, 32);

                const uint32_t k_page = k_row_base + h * hd_t + c;
                const uint32_t k_td = k_dst_l1 + c * tile_bytes;
                noc_async_read(s_k.get_noc_addr(k_page, f_row_off), k_td + h_off, 32);
                noc_async_read(s_k.get_noc_addr(k_page, f_row_off + 512), k_td + 512 + h_off, 32);
            }
        }

        noc_async_read_barrier();
        if (lu == 0) {
            cb_kn.push_back(hd_t);
            cb_trans.push_back(1);
        }
        cb_k_in.push_back(hd_t);
        if constexpr (UPDATE_KV_POOL == 1 && KV_IS_BFP8 >= 1) {
            cb_v_in.push_back(hd_t);
        }

        if (lu == 0) {
            const int32_t raw_pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr_l1)[b];
            is_valid = (raw_pos >= 0);
            pos = is_valid ? static_cast<uint32_t>(raw_pos) : 0u;
            if (is_valid) {
                noc_async_read(s_cos.get_noc_addr(pos), cos_tmp, cs_row_bytes);
                noc_async_read(s_sin.get_noc_addr(pos), sin_tmp, cs_row_bytes);
                if constexpr (UPDATE_KV_POOL == 1) {
                    const uint32_t blk_sz = blk_tiles << 5;
                    const uint32_t blk = pos / blk_sz;
                    const uint32_t in_blk = pos - blk * blk_sz;
                    ti = in_blk >> 5;
                    row = in_blk & 31u;
                    const uint32_t kv_slot_lu =
                        (HAS_SLOT_IDX == 1) ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_scr_l1)[b] : b;
                    blk_idx = kv_slot_lu * blocks_per_user + blk;
                }
                noc_async_read_barrier();
            }
        }

        // Broadcast ONLY rows 0..H-1 (skip completely on empty slots!)
        cb_cos.reserve_back(hd_t);
        cb_sin.reserve_back(hd_t);
        if (is_valid) {
            const uint32_t cos_l1 = cb_cos.get_write_ptr();
            const uint32_t sin_l1 = cb_sin.get_write_ptr();
            const uint32_t* cos_src = reinterpret_cast<const uint32_t*>(cos_tmp);
            const uint32_t* sin_src = reinterpret_cast<const uint32_t*>(sin_tmp);
            for (uint32_t c = 0; c < hd_t; ++c) {
                volatile tt_l1_ptr uint32_t* cd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_l1 + c * tile_bytes);
                volatile tt_l1_ptr uint32_t* sd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_l1 + c * tile_bytes);
                const uint32_t base = c * 16;
                for (uint32_t w = 0; w < 8; ++w) {
                    const uint32_t cv0 = cos_src[base + w];
                    const uint32_t cv1 = cos_src[base + 8 + w];
                    const uint32_t sv0 = sin_src[base + w];
                    const uint32_t sv1 = sin_src[base + 8 + w];
#pragma GCC unroll 8
                    for (uint32_t h = 0; h < H; ++h) {
                        cd[h * 8 + w] = cv0;
                        cd[128 + h * 8 + w] = cv1;
                        sd[h * 8 + w] = sv0;
                        sd[128 + h * 8 + w] = sv1;
                    }
                }
            }
        }
        cb_cos.push_back(hd_t);
        cb_sin.push_back(hd_t);

        if constexpr (UPDATE_KV_POOL == 1) {
            constexpr auto kpool_args = TensorAccessorArgs<trans_args.next_compile_time_args_offset()>();
            constexpr auto vpool_args = TensorAccessorArgs<kpool_args.next_compile_time_args_offset()>();
            const auto s_kpool = TensorAccessor(kpool_args, kpool_addr);
            const auto s_vpool = TensorAccessor(vpool_args, vpool_addr);

            if constexpr (KV_IS_BFP8 >= 1) {
                // Flush & pop previous user's double-buffered KV outputs AFTER lu's K/V/cos/sin reads overlapped!
                if (prev_kv_unpopped) {
                    noc_async_writes_flushed();
                    cb_v_out.pop_front(hd_t);
                    cb_k_out.pop_front(hd_t);
                    prev_kv_unpopped = false;
                }
                if (is_valid) {
                    if (row == 0u && prev_row0_dirty) {
                        volatile tt_l1_ptr uint32_t* kz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kexp_buf);
                        volatile tt_l1_ptr uint32_t* vz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vexp_buf);
                        for (uint32_t i = 0; i < KV * hd_t * 16u; ++i) {
                            kz[i] = 0x7F7F7F7Fu;
                            vz[i] = 0x7F7F7F7Fu;
                        }
                        prev_row0_dirty = false;
                    }
                    constexpr uint32_t man_shift = (KV_IS_BFP8 == 2u) ? 3u : 4u;
                    constexpr uint32_t face_man = (KV_IS_BFP8 == 2u) ? 128u : 256u;
                    const uint32_t exp_off0 = (row < 16u) ? row : (32u + (row - 16u));
                    const uint32_t exp_off1 = exp_off0 + 16u;
                    const uint32_t man_off0 =
                        (row < 16u) ? (64u + (row << man_shift)) : (64u + 2u * face_man + ((row - 16u) << man_shift));
                    const uint32_t man_off1 = man_off0 + face_man;

                    // Wait for TRISC hardware BFP8/BFP4-packed V -> write exp (64B if row==0, else 2x1B aligned!) + 2x mantissa!
                    cb_v_out.wait_front(hd_t);
                    const uint32_t v_out_l1 = cb_v_out.get_read_ptr();
                    for (uint32_t h = 0; h < KV; ++h) {
                        const uint32_t page_base = ((blk_idx * KV + h) * blk_tiles + ti) * hd_t;
                        for (uint32_t c = 0; c < hd_t; ++c) {
                            const uint32_t v_tile = v_out_l1 + c * kv_out_tile_bytes;
                            const uint32_t eaddr = vexp_buf + (h * hd_t + c) * 64u;
                            volatile tt_l1_ptr uint8_t* ve = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(eaddr);
                            const volatile tt_l1_ptr uint8_t* vs =
                                reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(v_tile);
                            ve[exp_off0] = vs[h];
                            ve[exp_off1] = vs[16u + h];
                            const uint32_t page = page_base + c;
                            if (row == 0u) {
                                noc_async_write(eaddr, s_vpool.get_noc_addr(page, 0), 64);
                            } else {
                                noc_async_write(eaddr + exp_off0, s_vpool.get_noc_addr(page, exp_off0), 1);
                                noc_async_write(eaddr + exp_off1, s_vpool.get_noc_addr(page, exp_off1), 1);
                            }
                            if constexpr (KV_IS_BFP8 == 2u) {
                                const uint32_t maddr = vman_buf + (h * hd_t + c) * 32u;
                                const uint32_t a0 = man_off0 & 15u;
                                const volatile tt_l1_ptr uint32_t* s0 =
                                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(v_tile + 64u + (h << 3));
                                const volatile tt_l1_ptr uint32_t* s1 =
                                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(v_tile + 192u + (h << 3));
                                volatile tt_l1_ptr uint32_t* d0 =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(maddr + a0);
                                volatile tt_l1_ptr uint32_t* d1 =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(maddr + 16u + a0);
                                d0[0] = s0[0];
                                d0[1] = s0[1];
                                d1[0] = s1[0];
                                d1[1] = s1[1];
                                noc_async_write(maddr + a0, s_vpool.get_noc_addr(page, man_off0), 8);
                                noc_async_write(maddr + 16u + a0, s_vpool.get_noc_addr(page, man_off1), 8);
                            } else {
                                noc_async_write(v_tile + 64u + (h << 4), s_vpool.get_noc_addr(page, man_off0), 16);
                                noc_async_write(v_tile + 320u + (h << 4), s_vpool.get_noc_addr(page, man_off1), 16);
                            }
                        }
                    }

                    // Wait for TRISC hardware BFP8/BFP4-packed post-RoPE K -> write exp + 2x mantissa!
                    cb_k_out.wait_front(hd_t);
                    const uint32_t k_out_l1 = cb_k_out.get_read_ptr();
                    for (uint32_t h = 0; h < KV; ++h) {
                        const uint32_t page_base = ((blk_idx * KV + h) * blk_tiles + ti) * hd_t;
                        for (uint32_t c = 0; c < hd_t; ++c) {
                            const uint32_t k_tile = k_out_l1 + c * kv_out_tile_bytes;
                            const uint32_t eaddr = kexp_buf + (h * hd_t + c) * 64u;
                            volatile tt_l1_ptr uint8_t* ke = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(eaddr);
                            const volatile tt_l1_ptr uint8_t* ks =
                                reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(k_tile);
                            ke[exp_off0] = ks[h];
                            ke[exp_off1] = ks[16u + h];
                            const uint32_t page = page_base + c;
                            if (row == 0u) {
                                noc_async_write(eaddr, s_kpool.get_noc_addr(page, 0), 64);
                            } else {
                                noc_async_write(eaddr + exp_off0, s_kpool.get_noc_addr(page, exp_off0), 1);
                                noc_async_write(eaddr + exp_off1, s_kpool.get_noc_addr(page, exp_off1), 1);
                            }
                            if constexpr (KV_IS_BFP8 == 2u) {
                                const uint32_t maddr = kman_buf + (h * hd_t + c) * 32u;
                                const uint32_t a0 = man_off0 & 15u;
                                const volatile tt_l1_ptr uint32_t* s0 =
                                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(k_tile + 64u + (h << 3));
                                const volatile tt_l1_ptr uint32_t* s1 =
                                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(k_tile + 192u + (h << 3));
                                volatile tt_l1_ptr uint32_t* d0 =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(maddr + a0);
                                volatile tt_l1_ptr uint32_t* d1 =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(maddr + 16u + a0);
                                d0[0] = s0[0];
                                d0[1] = s0[1];
                                d1[0] = s1[0];
                                d1[1] = s1[1];
                                noc_async_write(maddr + a0, s_kpool.get_noc_addr(page, man_off0), 8);
                                noc_async_write(maddr + 16u + a0, s_kpool.get_noc_addr(page, man_off1), 8);
                            } else {
                                noc_async_write(k_tile + 64u + (h << 4), s_kpool.get_noc_addr(page, man_off0), 16);
                                noc_async_write(k_tile + 320u + (h << 4), s_kpool.get_noc_addr(page, man_off1), 16);
                            }
                        }
                    }
                    prev_row0_dirty = true;
                    prev_kv_unpopped = true;
                } else {
                    cb_v_out.wait_front(hd_t);
                    cb_v_out.pop_front(hd_t);
                    cb_k_out.wait_front(hd_t);
                    cb_k_out.pop_front(hd_t);
                }
            } else {
                if (prev_kv_unpopped) {
                    noc_async_writes_flushed();
                    cb_k_out.pop_front(hd_t);
                    prev_kv_unpopped = false;
                }
                if (is_valid) {
                    const uint32_t dst_f0 = (row < 16u) ? (row << 5) : (1024u + ((row - 16u) << 5));
                    const uint32_t dst_f1 = dst_f0 + 512u;

                    // Write V immediately while TRISC finishes Q+K RoPE!
                    for (uint32_t h = 0; h < KV; ++h) {
                        const uint32_t h_off = h << 5;
                        const uint32_t page_base = ((blk_idx * KV + h) * blk_tiles + ti) * hd_t;
                        for (uint32_t c = 0; c < hd_t; ++c) {
                            const uint32_t v_tile = v_dst_l1 + c * tile_bytes;
                            const uint32_t page = page_base + c;
                            noc_async_write(v_tile + h_off, s_vpool.get_noc_addr(page, dst_f0), 32);
                            noc_async_write(v_tile + 512u + h_off, s_vpool.get_noc_addr(page, dst_f1), 32);
                        }
                    }

                    // Wait for TRISC to finish K RMSNorm + RoPE -> write K directly into k_pool!
                    cb_k_out.wait_front(hd_t);
                    const uint32_t k_out_l1 = cb_k_out.get_read_ptr();
                    for (uint32_t h = 0; h < KV; ++h) {
                        const uint32_t h_off = h << 5;
                        const uint32_t page_base = ((blk_idx * KV + h) * blk_tiles + ti) * hd_t;
                        for (uint32_t c = 0; c < hd_t; ++c) {
                            const uint32_t k_tile = k_out_l1 + c * tile_bytes;
                            const uint32_t page = page_base + c;
                            noc_async_write(k_tile + h_off, s_kpool.get_noc_addr(page, dst_f0), 32);
                            noc_async_write(k_tile + 512u + h_off, s_kpool.get_noc_addr(page, dst_f1), 32);
                        }
                    }
                    prev_kv_unpopped = true;
                } else {
                    // Empty slot: still drain cb_k_out from TRISC, zero DRAM writes!
                    cb_k_out.wait_front(hd_t);
                    cb_k_out.pop_front(hd_t);
                }
            }
        }
    }
    if constexpr (UPDATE_KV_POOL == 1) {
        if (prev_kv_unpopped) {
            noc_async_writes_flushed();
            if constexpr (KV_IS_BFP8 >= 1) {
                cb_v_out.pop_front(hd_t);
            }
            cb_k_out.pop_front(hd_t);
        }
        noc_async_write_barrier();
    }
}
