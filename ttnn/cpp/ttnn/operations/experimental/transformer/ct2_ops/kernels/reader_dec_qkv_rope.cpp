// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused decoder self-attention reader:
// Reads Q, K, V rows for sequence b from interleaved L1 TILE qkv [1,1,B_pad,(H+2*KV)*128],
// packs Q (H heads -> rows 0..H-1) into cb_q_in (4 tiles),
// packs K (KV heads -> rows 0..KV-1) into cb_k_in (4 tiles),
// writes V (KV heads -> rows 0..KV-1) directly into sharded cb_out_v (4 tiles),
// and loads sqn, skn, tm_one, cos[pos[b]], sin[pos[b]], scaler (1/128), eps.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void zero_4tiles_noc(uint32_t addr) {
    uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < 8192; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros_noc, addr + off, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
}

FORCE_INLINE void fill_words(uint32_t addr, uint32_t n_u32, uint32_t val) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t KV = get_compile_time_arg_val(1);
    constexpr uint32_t WT_QKV = get_compile_time_arg_val(2);  // (H + 2*KV) * 4 = 64
    constexpr uint32_t POS_PAGE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t COS_PAGE_BYTES = get_compile_time_arg_val(4);  // 256
    constexpr uint32_t EPS_PAIR = get_compile_time_arg_val(5);
    constexpr uint32_t SCALER_PAIR = get_compile_time_arg_val(6);  // 0x3c003c00 = 1/128

    constexpr auto qkv_args = TensorAccessorArgs<7>();
    constexpr auto sqn_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto skn_args = TensorAccessorArgs<sqn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<skn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tm_args  = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<tm_args.next_compile_time_args_offset()>();

    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t sqn_addr = get_arg_val<uint32_t>(1);
    const uint32_t skn_addr = get_arg_val<uint32_t>(2);
    const uint32_t cos_addr = get_arg_val<uint32_t>(3);
    const uint32_t sin_addr = get_arg_val<uint32_t>(4);
    const uint32_t tm_addr  = get_arg_val<uint32_t>(5);
    const uint32_t pos_addr = get_arg_val<uint32_t>(6);
    const uint32_t b        = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_q_in    = tt::CBIndex::c_0;   // 4 tiles
    constexpr uint32_t cb_k_in    = tt::CBIndex::c_1;   // 4 tiles
    constexpr uint32_t cb_qn      = tt::CBIndex::c_2;   // 4 tiles
    constexpr uint32_t cb_kn      = tt::CBIndex::c_3;   // 4 tiles
    constexpr uint32_t cb_cos     = tt::CBIndex::c_4;   // 4 tiles
    constexpr uint32_t cb_sin     = tt::CBIndex::c_5;   // 4 tiles
    constexpr uint32_t cb_tm      = tt::CBIndex::c_6;   // 1 tile
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_7;   // 1 tile
    constexpr uint32_t cb_eps     = tt::CBIndex::c_8;   // 1 tile
    constexpr uint32_t cb_scratch = tt::CBIndex::c_9;   // 1 tile (2048 B scratch for pos, cos, sin RM rows)
    constexpr uint32_t cb_out_v   = tt::CBIndex::c_18;  // 4 tiles sharded output V

    constexpr uint32_t tile_bytes = 2048;

    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr, tile_bytes);
    const auto sqn_acc = TensorAccessor(sqn_args, sqn_addr, tile_bytes);
    const auto skn_acc = TensorAccessor(skn_args, skn_addr, tile_bytes);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, COS_PAGE_BYTES);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, COS_PAGE_BYTES);
    const auto tm_acc  = TensorAccessor(tm_args,  tm_addr,  tile_bytes);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr, POS_PAGE_BYTES);

    // 1. Issue small DRAM reads for pos, tm_one, sqn, skn concurrently
    cb_reserve_back(cb_scratch, 1);
    uint32_t scratch_l1 = get_write_ptr(cb_scratch);
    noc_async_read(pos_acc.get_noc_addr(0), scratch_l1, POS_PAGE_BYTES);

    cb_reserve_back(cb_tm, 1);
    uint32_t tm_l1 = get_write_ptr(cb_tm);
    noc_async_read_page(0, tm_acc, tm_l1);

    cb_reserve_back(cb_qn, 4);
    uint32_t qn_l1 = get_write_ptr(cb_qn);
    for (uint32_t k = 0; k < 4; ++k) {
        noc_async_read_page(k, sqn_acc, qn_l1 + k * tile_bytes);
    }

    cb_reserve_back(cb_kn, 4);
    uint32_t kn_l1 = get_write_ptr(cb_kn);
    for (uint32_t k = 0; k < 4; ++k) {
        noc_async_read_page(k, skn_acc, kn_l1 + k * tile_bytes);
    }

    // While DRAM reads are in flight, fill scaler and eps tiles
    cb_reserve_back(cb_scaler, 1);
    fill_words(get_write_ptr(cb_scaler), 512, SCALER_PAIR);
    cb_push_back(cb_scaler, 1);

    cb_reserve_back(cb_eps, 1);
    fill_words(get_write_ptr(cb_eps), 512, EPS_PAIR);
    cb_push_back(cb_eps, 1);

    // Also prepare Q input buffer and zero it while DRAM reads finish
    cb_reserve_back(cb_q_in, 4);
    uint32_t q_l1 = get_write_ptr(cb_q_in);
    {
        uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t off = 0; off < 8192; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros_noc, q_l1 + off, MEM_ZEROS_SIZE);
        }
    }

    noc_async_read_barrier();
    cb_push_back(cb_tm, 1);
    cb_push_back(cb_qn, 4);
    cb_push_back(cb_kn, 4);

    // 2. Extract pos[b] and issue cos[p], sin[p] DRAM reads + Q reads from L1 qkv
    int32_t pos_val = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch_l1)[b];
    uint32_t p = (pos_val < 0) ? 0u : static_cast<uint32_t>(pos_val);

    uint32_t cos_rm_l1 = scratch_l1;
    uint32_t sin_rm_l1 = scratch_l1 + 256;
    noc_async_read(cos_acc.get_noc_addr(p), cos_rm_l1, COS_PAGE_BYTES);
    noc_async_read(sin_acc.get_noc_addr(p), sin_rm_l1, COS_PAGE_BYTES);

    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31;
    const uint32_t src_off0 = (r < 16) ? (r * 32) : (1024 + (r - 16) * 32);
    const uint32_t src_off1 = src_off0 + 512;
    const uint32_t row_base = tr * WT_QKV;

    // Issue Q reads (H=8 heads x 4 tiles x 2 face-halves)
    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t dst_r0 = h * 32;
        const uint32_t dst_r1 = 512 + h * 32;
        const uint32_t t_base = row_base + h * 4;
        for (uint32_t k = 0; k < 4; ++k) {
            uint64_t src_noc = qkv_acc.get_noc_addr(t_base + k);
            uint32_t dst_t = q_l1 + k * tile_bytes;
            noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32);
            noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32);
        }
    }

    // Reserve cos/sin tile CBs while reads are in flight
    cb_reserve_back(cb_cos, 4);
    cb_reserve_back(cb_sin, 4);
    uint32_t cos_l1 = get_write_ptr(cb_cos);
    uint32_t sin_l1 = get_write_ptr(cb_sin);

    noc_async_read_barrier();
    // Push Q right away so TRISC can start Q RMSNorm while we pack cos/sin!
    cb_push_back(cb_q_in, 4);

    // Pack cos_rm_l1 & sin_rm_l1 into row 0 of Face 0 & Face 1 of 4 tiles each
    volatile tt_l1_ptr uint32_t* cos_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_rm_l1);
    volatile tt_l1_ptr uint32_t* sin_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_rm_l1);
    for (uint32_t k = 0; k < 4; ++k) {
        volatile tt_l1_ptr uint32_t* c_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_l1 + k * tile_bytes);
        volatile tt_l1_ptr uint32_t* c_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_l1 + k * tile_bytes + 512);
        volatile tt_l1_ptr uint32_t* s_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_l1 + k * tile_bytes);
        volatile tt_l1_ptr uint32_t* s_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_l1 + k * tile_bytes + 512);
        uint32_t base = k * 16;  // 16 uint32 = 32 bf16
        for (uint32_t i = 0; i < 8; ++i) {
            c_f0[i] = cos_src[base + i];
            c_f1[i] = cos_src[base + 8 + i];
            s_f0[i] = sin_src[base + i];
            s_f1[i] = sin_src[base + 8 + i];
        }
    }
    cb_push_back(cb_cos, 4);
    cb_push_back(cb_sin, 4);

    // 3. Read K (KV=4 heads x 4 tiles) into cb_k_in
    cb_reserve_back(cb_k_in, 4);
    uint32_t k_l1 = get_write_ptr(cb_k_in);
    zero_4tiles_noc(k_l1);
    for (uint32_t h = 0; h < KV; ++h) {
        const uint32_t dst_r0 = h * 32;
        const uint32_t dst_r1 = 512 + h * 32;
        const uint32_t t_base = row_base + (H + h) * 4;
        for (uint32_t k = 0; k < 4; ++k) {
            uint64_t src_noc = qkv_acc.get_noc_addr(t_base + k);
            uint32_t dst_t = k_l1 + k * tile_bytes;
            noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32);
            noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_k_in, 4);

    // 4. Read V (KV=4 heads x 4 tiles) directly into sharded cb_out_v
    cb_reserve_back(cb_out_v, 4);
    uint32_t v_l1 = get_write_ptr(cb_out_v);
    zero_4tiles_noc(v_l1);
    for (uint32_t h = 0; h < KV; ++h) {
        const uint32_t dst_r0 = h * 32;
        const uint32_t dst_r1 = 512 + h * 32;
        const uint32_t t_base = row_base + (H + KV + h) * 4;
        for (uint32_t k = 0; k < 4; ++k) {
            uint64_t src_noc = qkv_acc.get_noc_addr(t_base + k);
            uint32_t dst_t = v_l1 + k * tile_bytes;
            noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32);
            noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_out_v, 4);
}
