// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NOC1) reader for ct2_dec_cross_sdpa (supports SEQS_PER_CORE >= 1, unified cross-attn & GQA self-attn):
// - Reads pos_dev, all SEQS_PER_CORE pt_dev rows, and (if FUSE_QNORM) cqn_scaled ONCE per core!
// - 50/50 NOC0/NOC1 load balance across cores: even core_id streams K -> cb_k, odd core_id streams V -> cb_v
//   (fixed CB ownership per core across all s -> zero cross-RISC CB contention!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words_fast(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

FORCE_INLINE void build_tail_mask_tile(uint32_t addr, uint32_t rem) {
    uint16_t* p = reinterpret_cast<uint16_t*>(addr);
    constexpr uint16_t NEG_MASK = 0xC61Cu;
    for (uint32_t r = 0; r < 8; ++r) {
        uint16_t* row = p + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            row[c] = (c <= rem) ? 0u : NEG_MASK;
        }
    }
    uint16_t* f1 = p + 256;
    for (uint32_t r = 0; r < 8; ++r) {
        uint16_t* row = f1 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            row[c] = ((16u + c) <= rem) ? 0u : NEG_MASK;
        }
    }
}

template <uint32_t H, typename Acc>
FORCE_INLINE void read_q_row_async(const Acc& q_acc, uint32_t q_l1, uint32_t b) {
    constexpr uint32_t bf16_bytes = 2048u;
    constexpr uint32_t WT_Q = H * 4u;
    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31u;
    const uint32_t src_off0 = (r < 16u) ? (r * 32u) : (1024u + (r - 16u) * 32u);
    const uint32_t src_off1 = src_off0 + 512u;
    const uint32_t row_base = tr * WT_Q;
    const uint32_t h_off = (b >> 2);
    const uint32_t k_off = (b & 3u);
    for (uint32_t hi = 0; hi < H; ++hi) {
        const uint32_t h = (hi + h_off) % H;
        const uint32_t dst_r0 = h * 32u;
        const uint32_t dst_r1 = 512u + h * 32u;
        const uint32_t t_base = row_base + h * 4u;
        for (uint32_t ki = 0; ki < 4u; ++ki) {
            const uint32_t k = (ki + k_off) & 3u;
            const uint64_t src_noc = q_acc.get_noc_addr(t_base + k);
            const uint32_t dst_t = q_l1 + k * bf16_bytes;
            noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32u);
            noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32u);
        }
    }
}

template <uint32_t KV, uint32_t TILE_BYTES, uint32_t CB_ID, typename Acc>
FORCE_INLINE void stream_kv_cache(
    const Acc& acc,
    const volatile tt_l1_ptr int32_t* pt_row,
    uint32_t b,
    uint32_t n_tiles,
    uint32_t n_blocks,
    uint32_t& cb_blk_pos,
    bool wakeup_first,
    bool push_q_first) {
    // cb_k / cb_v hold 64 tiles = 8 blocks of 8 tiles. Batch up to 4 blocks (32 tiles) per
    // DRAM barrier without ever wrapping past the 64-tile CB boundary (want <= 8 - cb_blk_pos).
    for (uint32_t ki = 0; ki < KV; ++ki) {
        const uint32_t kh = (ki + b) % KV;
        uint32_t blk = 0u;
        while (blk < n_blocks) {
            const uint32_t rem = n_blocks - blk;
            const uint32_t contig = 8u - cb_blk_pos;
            uint32_t want = 1u;
            if (want > rem) want = rem;
            if (want > contig) want = contig;
            const uint32_t n_push = want * 8u;
            cb_reserve_back(CB_ID, n_push);
            const uint32_t base_l1 = get_write_ptr(CB_ID);
            for (uint32_t j = 0; j < want; ++j) {
                const uint32_t cur_blk = blk + j;
                const uint32_t pblock = static_cast<uint32_t>(pt_row[cur_blk]);
                const uint32_t base_tid = (pblock * KV + kh) * 8u;
                const uint32_t rt_cnt = ((cur_blk * 2u + 2u) <= n_tiles) ? 2u : 1u;
                const uint32_t n_read = rt_cnt * 4u;
                const uint32_t dst_l1 = base_l1 + j * (8u * TILE_BYTES);
                for (uint32_t i = 0; i < n_read; ++i) {
                    noc_async_read_page(base_tid + i, acc, dst_l1 + i * TILE_BYTES);
                }
            }
            noc_async_read_barrier();
            if (push_q_first) {
                cb_push_back(tt::CBIndex::c_0, 4);
                push_q_first = false;
            }
            cb_push_back(CB_ID, n_push);
            cb_blk_pos = (cb_blk_pos + want) & 7u;
            blk += want;
        }
    }
}

void kernel_main() {
    constexpr uint32_t KV             = get_compile_time_arg_val(0);
    constexpr uint32_t POS_PAGE_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t PT_PAGE_BYTES  = get_compile_time_arg_val(2);
    constexpr uint32_t K_TILE_BYTES   = get_compile_time_arg_val(3);
    constexpr uint32_t V_TILE_BYTES   = get_compile_time_arg_val(4);
    constexpr uint32_t ONE_PAIR       = get_compile_time_arg_val(5);  // 0x3f803f80
    constexpr uint32_t FUSE_QNORM     = get_compile_time_arg_val(6);
    constexpr uint32_t H              = get_compile_time_arg_val(7);
    constexpr uint32_t SEQS_PER_CORE  = get_compile_time_arg_val(8);
    constexpr uint32_t NUM_CORES      = get_compile_time_arg_val(9);

    constexpr auto k_args   = TensorAccessorArgs<10>();
    constexpr auto v_args   = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();

    const uint32_t k_addr   = get_arg_val<uint32_t>(0);
    const uint32_t v_addr   = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_arg_val<uint32_t>(3);
    const uint32_t core_id  = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_q_in    = tt::CBIndex::c_0;
    constexpr uint32_t cb_k       = tt::CBIndex::c_1;
    constexpr uint32_t cb_v       = tt::CBIndex::c_2;
    constexpr uint32_t cb_cur_pos = tt::CBIndex::c_3;
    constexpr uint32_t cb_mask    = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_5;
    constexpr uint32_t cb_pt      = tt::CBIndex::c_6;
    constexpr uint32_t cb_qn      = tt::CBIndex::c_8;
    constexpr uint32_t pt_aligned = (PT_PAGE_BYTES + 63u) & ~63u;

    const auto k_acc   = TensorAccessor(k_args,   k_addr,   K_TILE_BYTES);
    const auto v_acc   = TensorAccessor(v_args,   v_addr,   V_TILE_BYTES);
    const auto pt_acc  = TensorAccessor(pt_args,  pt_addr,  PT_PAGE_BYTES);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr, POS_PAGE_BYTES);

    // 1. Read pos_dev and all SEQS_PER_CORE pt_dev rows concurrently ONCE!
    cb_reserve_back(cb_cur_pos, 1);
    const uint32_t pos_l1 = get_write_ptr(cb_cur_pos);
    noc_async_read(pos_acc.get_noc_addr(0), pos_l1, POS_PAGE_BYTES);

    cb_reserve_back(cb_pt, 1);
    const uint32_t pt_base_l1 = get_write_ptr(cb_pt);
    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        noc_async_read(pt_acc.get_noc_addr(s * NUM_CORES + core_id), pt_base_l1 + s * pt_aligned, PT_PAGE_BYTES);
    }

    constexpr uint32_t Q_OFF  = (FUSE_QNORM == 1u) ? pos_args.next_compile_time_args_offset() : 10u;
    constexpr auto q_args     = TensorAccessorArgs<Q_OFF>();
    constexpr uint32_t QN_OFF = (FUSE_QNORM == 1u) ? q_args.next_compile_time_args_offset() : 10u;
    constexpr auto qn_args    = TensorAccessorArgs<QN_OFF>();
    constexpr uint32_t bf16_bytes = 2048u;

    const uint32_t q_addr  = (FUSE_QNORM == 1u) ? get_arg_val<uint32_t>(5) : 0u;
    const uint32_t qn_addr = (FUSE_QNORM == 1u) ? get_arg_val<uint32_t>(6) : 0u;
    const auto q_acc  = TensorAccessor(q_args,  q_addr,  bf16_bytes);
    const auto qn_acc = TensorAccessor(qn_args, qn_addr, bf16_bytes);

    if constexpr (FUSE_QNORM == 1u) {
        // Read cqn_scaled (4 tiles) ONCE + s=0 cq_lin row b_base in the EXACT SAME burst!
        cb_reserve_back(cb_qn, 4);
        const uint32_t qn_l1 = get_write_ptr(cb_qn);
        for (uint32_t ki = 0; ki < 4u; ++ki) {
            const uint32_t k = (ki + core_id) & 3u;
            noc_async_read_page(k, qn_acc, qn_l1 + k * bf16_bytes);
        }

        cb_reserve_back(cb_q_in, 4);
        read_q_row_async<H>(q_acc, get_write_ptr(cb_q_in), core_id);
    }

    // Fill scaler=1.0f ONCE while startup reads are in flight
    cb_reserve_back(cb_scaler, 1);
    fill_words_fast(get_write_ptr(cb_scaler), 512, ONE_PAIR);
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier();
    cb_push_back(cb_cur_pos, 1);
    if constexpr (FUSE_QNORM == 1u) {
        cb_push_back(cb_qn, 4);
        cb_push_back(cb_q_in, 4);
    }

    const volatile tt_l1_ptr int32_t* pos_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pos_l1);
    const bool stream_k = ((core_id & 1u) == 0u);
    uint32_t cb_blk_pos = 0u;
    bool first_active = true;

    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        const uint32_t b = s * NUM_CORES + core_id;
        const int32_t pos_val = pos_ptr[b];

        if constexpr (FUSE_QNORM == 0u) {
            // Always advance sharded cb_q_in by 4 tiles so TRISC stays aligned across s
            cb_reserve_back(cb_q_in, 4);
            cb_push_back(cb_q_in, 4);
        }

        if (pos_val < 0) {
            continue;
        }

        bool push_q_first = false;
        if constexpr (FUSE_QNORM == 1u) {
            if (s > 0u) {
                // Issue q_in read concurrently with the first K/V DRAM burst (zero separate barrier!)
                cb_reserve_back(cb_q_in, 4);
                read_q_row_async<H>(q_acc, get_write_ptr(cb_q_in), b);
                push_q_first = true;
            }
        }

        const uint32_t cpos = static_cast<uint32_t>(pos_val);
        const uint32_t n_tiles = (cpos >> 5) + 1u;
        const uint32_t n_blocks = (n_tiles + 1u) >> 1;
        const uint32_t rem = cpos & 31u;

        if (rem != 31u) {
            cb_reserve_back(cb_mask, 1);
            build_tail_mask_tile(get_write_ptr(cb_mask), rem);
            cb_push_back(cb_mask, 1);
        }

        const volatile tt_l1_ptr int32_t* pt_row =
            reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_base_l1 + s * pt_aligned);

        if (stream_k) {
            stream_kv_cache<KV, K_TILE_BYTES, cb_k>(
                k_acc, pt_row, b, n_tiles, n_blocks, cb_blk_pos, first_active, push_q_first);
        } else {
            stream_kv_cache<KV, V_TILE_BYTES, cb_v>(
                v_acc, pt_row, b, n_tiles, n_blocks, cb_blk_pos, first_active, push_q_first);
        }
        first_active = false;
    }
}
