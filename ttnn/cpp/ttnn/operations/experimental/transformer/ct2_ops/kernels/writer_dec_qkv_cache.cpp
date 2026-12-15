// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Ultra-fast dual-NOC pipelined BRISC writer for ct2_dec_qkv_rope_cache_update (SEQS_PER_CORE >= 1):
// - Dual-NOC load balance: wn = (my_y[0] & 1u) splits 50/50 across NOC0 and NOC1 (2x DRAM write BW!).
// - 1-seq ping-pong pipelined prefetch of ONLY 32-byte half-exponent headers (overlaps s+1 reads with s writes!).
// - noc_async_writes_flushed(wn) per tensor + ONE noc_async_write_barrier(wn) at the end!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KV               = get_compile_time_arg_val(0);
    constexpr uint32_t POS_PAGE_BYTES   = get_compile_time_arg_val(1);
    constexpr uint32_t PT_PAGE_BYTES    = get_compile_time_arg_val(2);
    constexpr uint32_t SEQS_PER_CORE    = get_compile_time_arg_val(3);
    constexpr uint32_t IS_BFP4          = get_compile_time_arg_val(4);
    constexpr uint32_t CACHE_TILE_BYTES = get_compile_time_arg_val(5);
    constexpr uint32_t NUM_CORES        = get_compile_time_arg_val(6);

    constexpr auto kc_args  = TensorAccessorArgs<7>();
    constexpr auto vc_args  = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();

    const uint32_t kc_addr  = get_arg_val<uint32_t>(0);
    const uint32_t vc_addr  = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_arg_val<uint32_t>(3);
    const uint32_t core_id  = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_wscratch = tt::CBIndex::c_10;
    constexpr uint32_t cb_k_bfp8   = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_bfp8   = tt::CBIndex::c_18;
    constexpr uint32_t cb_sv_buf   = tt::CBIndex::c_19;
    constexpr uint32_t cb_sk_buf   = tt::CBIndex::c_20;
    constexpr uint32_t tile_bytes  = CACHE_TILE_BYTES;
    constexpr uint32_t pos_aligned = (POS_PAGE_BYTES + 63u) & ~63u;
    constexpr uint32_t pt_aligned  = (PT_PAGE_BYTES + 63u) & ~63u;
    constexpr uint32_t exp_stride  = KV * 4u * 64u;  // 64B-aligned per tile x 16 tiles = 1024B per ping-pong slot

    const uint8_t wn = static_cast<uint8_t>(my_y[0] & 1u);

    const auto kc_acc  = TensorAccessor(kc_args,  kc_addr,  tile_bytes);
    const auto vc_acc  = TensorAccessor(vc_args,  vc_addr,  tile_bytes);
    const auto pt_acc  = TensorAccessor(pt_args,  pt_addr,  PT_PAGE_BYTES);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr, POS_PAGE_BYTES);

    // 1. Read pos_dev and all SEQS_PER_CORE self_pt rows in ONE burst
    cb_reserve_back(cb_wscratch, 1);
    const uint32_t scratch_l1 = get_write_ptr(cb_wscratch);
    const uint32_t pt_base_l1 = scratch_l1 + pos_aligned;
    noc_async_read(pos_acc.get_noc_addr(0, 0, wn), scratch_l1, POS_PAGE_BYTES, wn);
    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        noc_async_read(pt_acc.get_noc_addr(s * NUM_CORES + core_id, 0, wn), pt_base_l1 + s * pt_aligned, PT_PAGE_BYTES, wn);
    }
    noc_async_read_barrier(wn);

    const uint32_t sv_exp_base = get_write_ptr(cb_sv_buf);
    const uint32_t sk_exp_base = get_write_ptr(cb_sk_buf);

    int32_t pos_arr[SEQS_PER_CORE];
    uint32_t blk_base_arr[SEQS_PER_CORE];
    uint32_t exp_off_arr[SEQS_PER_CORE];
    const volatile tt_l1_ptr int32_t* pos_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(scratch_l1);
    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        const int32_t pv = pos_ptr[s * NUM_CORES + core_id];
        pos_arr[s] = pv;
        if (pv < 0) {
            blk_base_arr[s] = 0u;
            exp_off_arr[s] = 0u;
            continue;
        }
        const uint32_t pos = static_cast<uint32_t>(pv);
        const uint32_t vblock = pos >> 6;
        const uint32_t row_tile = (pos >> 5) & 1u;
        const uint32_t r = pos & 31u;
        const uint32_t pt_l1 = pt_base_l1 + s * pt_aligned;
        const uint32_t pblock = static_cast<uint32_t>(reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_l1)[vblock]);
        blk_base_arr[s] = pblock * KV * 8u + row_tile * 4u;
        exp_off_arr[s] = (r >= 16u) ? 32u : 0u;
    }

    auto issue_exp_prefetch = [&](uint32_t s) {
        if (pos_arr[s] < 0) {
            return;
        }
        const uint32_t slot = s & 1u;
        const uint32_t sv_exp_l1 = sv_exp_base + slot * exp_stride;
        const uint32_t sk_exp_l1 = sk_exp_base + slot * exp_stride;
        const uint32_t block_base = blk_base_arr[s];
        for (uint32_t h = 0; h < KV; ++h) {
            const uint32_t tid_base = block_base + h * 8u;
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t idx = h * 4u + c;
                noc_async_read(vc_acc.get_noc_addr(tid_base + c, 0, wn), sv_exp_l1 + idx * 64u, 64u, wn);
                noc_async_read(kc_acc.get_noc_addr(tid_base + c, 0, wn), sk_exp_l1 + idx * 64u, 64u, wn);
            }
        }
    };

    // Kick off s=0 32-byte exponent header prefetch immediately (overlaps with TRISC V pack!)
    issue_exp_prefetch(0u);

    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        if (pos_arr[s] >= 0) {
            noc_async_read_barrier(wn);
        }
        // Pipelined prefetch of s+1 while we write s's V and K!
        if (s + 1u < SEQS_PER_CORE) {
            issue_exp_prefetch(s + 1u);
        }

        const int32_t pos_val = pos_arr[s];
        if (pos_val < 0) {
            continue;
        }

        const uint32_t pos = static_cast<uint32_t>(pos_val);
        const uint32_t r = pos & 31u;
        const uint32_t f_top = (r >= 16u) ? 2u : 0u;
        const uint32_t rf = r & 15u;
        const uint32_t exp_half_off = exp_off_arr[s];
        constexpr uint32_t FACE_BYTES = (IS_BFP4 != 0u) ? 128u : 256u;
        constexpr uint32_t ROW_BYTES  = (IS_BFP4 != 0u) ? 8u   : 16u;
        const uint32_t dst_man0 = 64u + f_top * FACE_BYTES + rf * ROW_BYTES;
        const uint32_t dst_man1 = 64u + (f_top + 1u) * FACE_BYTES + rf * ROW_BYTES;
        const uint32_t block_base = blk_base_arr[s];
        const uint32_t slot = s & 1u;
        const uint32_t sv_exp_l1 = sv_exp_base + slot * exp_stride;
        const uint32_t sk_exp_l1 = sk_exp_base + slot * exp_stride;
        const uint32_t sv_man_stage = sv_exp_base + 2u * exp_stride;
        const uint32_t sk_man_stage = sk_exp_base + 2u * exp_stride;
        const uint32_t rf_odd_off = (rf & 1u) * 8u;

        // 3. Wait for V from TRISC, patch 2 exponent bytes, write 32B exp + ROW_BYTES man0 + ROW_BYTES man1!
        cb_wait_front(cb_v_bfp8, 4);
        const uint32_t v_src_l1 = get_read_ptr(cb_v_bfp8);
        for (uint32_t h = 0; h < KV; ++h) {
            const uint32_t tid_base = block_base + h * 8u;
            const uint32_t src_man0_off = 64u + h * ROW_BYTES;
            const uint32_t src_man1_off = 64u + FACE_BYTES + h * ROW_BYTES;
            const bool need_realign = (IS_BFP4 != 0u) && (((h ^ rf) & 1u) != 0u);
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t idx = h * 4u + c;
                const uint32_t src_t = v_src_l1 + c * tile_bytes;
                const uint32_t exp_t = sv_exp_l1 + idx * 64u + exp_half_off;
                volatile tt_l1_ptr uint8_t* sb = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src_t);
                volatile tt_l1_ptr uint8_t* db = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(exp_t);
                db[rf] = sb[h];
                db[16u + rf] = sb[16u + h];

                const uint64_t dst_noc = vc_acc.get_noc_addr(tid_base + c, 0, wn);
                noc_async_write(exp_t, dst_noc + exp_half_off, 32u, wn);
                if constexpr (IS_BFP4 != 0u) {
                    if (need_realign) {
                        const uint32_t m0 = sv_man_stage + idx * 32u + rf_odd_off;
                        const uint32_t m1 = m0 + 16u;
                        const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_t + src_man0_off);
                        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_t + src_man1_off);
                        uint32_t* d0 = reinterpret_cast<uint32_t*>(m0);
                        uint32_t* d1 = reinterpret_cast<uint32_t*>(m1);
                        d0[0] = s0[0]; d0[1] = s0[1];
                        d1[0] = s1[0]; d1[1] = s1[1];
                        noc_async_write(m0, dst_noc + dst_man0, 8u, wn);
                        noc_async_write(m1, dst_noc + dst_man1, 8u, wn);
                    } else {
                        noc_async_write(src_t + src_man0_off, dst_noc + dst_man0, 8u, wn);
                        noc_async_write(src_t + src_man1_off, dst_noc + dst_man1, 8u, wn);
                    }
                } else {
                    noc_async_write(src_t + src_man0_off, dst_noc + dst_man0, 16u, wn);
                    noc_async_write(src_t + src_man1_off, dst_noc + dst_man1, 16u, wn);
                }
            }
        }
        noc_async_writes_flushed(wn);
        cb_pop_front(cb_v_bfp8, 4);

        // 4. Wait for K from TRISC, patch 2 exponent bytes, write 32B exp + ROW_BYTES man0 + ROW_BYTES man1!
        cb_wait_front(cb_k_bfp8, 4);
        const uint32_t k_src_l1 = get_read_ptr(cb_k_bfp8);
        for (uint32_t h = 0; h < KV; ++h) {
            const uint32_t tid_base = block_base + h * 8u;
            const uint32_t src_man0_off = 64u + h * ROW_BYTES;
            const uint32_t src_man1_off = 64u + FACE_BYTES + h * ROW_BYTES;
            const bool need_realign = (IS_BFP4 != 0u) && (((h ^ rf) & 1u) != 0u);
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t idx = h * 4u + c;
                const uint32_t src_t = k_src_l1 + c * tile_bytes;
                const uint32_t exp_t = sk_exp_l1 + idx * 64u + exp_half_off;
                volatile tt_l1_ptr uint8_t* sb = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src_t);
                volatile tt_l1_ptr uint8_t* db = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(exp_t);
                db[rf] = sb[h];
                db[16u + rf] = sb[16u + h];

                const uint64_t dst_noc = kc_acc.get_noc_addr(tid_base + c, 0, wn);
                noc_async_write(exp_t, dst_noc + exp_half_off, 32u, wn);
                if constexpr (IS_BFP4 != 0u) {
                    if (need_realign) {
                        const uint32_t m0 = sk_man_stage + idx * 32u + rf_odd_off;
                        const uint32_t m1 = m0 + 16u;
                        const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src_t + src_man0_off);
                        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_t + src_man1_off);
                        uint32_t* d0 = reinterpret_cast<uint32_t*>(m0);
                        uint32_t* d1 = reinterpret_cast<uint32_t*>(m1);
                        d0[0] = s0[0]; d0[1] = s0[1];
                        d1[0] = s1[0]; d1[1] = s1[1];
                        noc_async_write(m0, dst_noc + dst_man0, 8u, wn);
                        noc_async_write(m1, dst_noc + dst_man1, 8u, wn);
                    } else {
                        noc_async_write(src_t + src_man0_off, dst_noc + dst_man0, 8u, wn);
                        noc_async_write(src_t + src_man1_off, dst_noc + dst_man1, 8u, wn);
                    }
                } else {
                    noc_async_write(src_t + src_man0_off, dst_noc + dst_man0, 16u, wn);
                    noc_async_write(src_t + src_man1_off, dst_noc + dst_man1, 16u, wn);
                }
            }
        }
        noc_async_writes_flushed(wn);
        cb_pop_front(cb_k_bfp8, 4);
    }
    noc_async_write_barrier(wn);
}
