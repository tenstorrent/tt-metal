// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NOC0) companion reader + output writer for ct2_dec_cross_sdpa (supports SEQS_PER_CORE >= 1):
// - Reads pos_dev + all SEQS_PER_CORE pt_dev rows ONCE in startup burst.
// - Fixed CB ownership per core across all s: even core_id streams V -> cb_v, odd core_id streams K -> cb_k.
// - Drains KV heads from cb_out_h and writes directly into out [1, 1, B_pad, H*128] L1 TILE.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

template <typename Acc>
FORCE_INLINE void zero_output_row(
    uint32_t row_idx,
    uint32_t wt_out,
    const Acc& out_acc) {
    const uint32_t tr = row_idx >> 5;
    const uint32_t r = row_idx & 31u;
    const uint32_t dst_off0 = (r < 16u) ? (r * 32u) : (1024u + (r - 16u) * 32u);
    const uint32_t dst_off1 = dst_off0 + 512u;
    const uint32_t row_base = tr * wt_out;
    for (uint32_t tc = 0; tc < wt_out; ++tc) {
        const uint64_t dst_noc = out_acc.get_noc_addr(row_base + tc);
        noc_async_write(MEM_ZEROS_BASE, dst_noc + dst_off0, 32u);
        noc_async_write(MEM_ZEROS_BASE, dst_noc + dst_off1, 32u);
    }
}

template <uint32_t KV, uint32_t TILE_BYTES, uint32_t CB_ID, typename Acc, typename DrainFn>
FORCE_INLINE void stream_kv_head(
    const Acc& acc,
    const volatile tt_l1_ptr int32_t* pt_row,
    uint32_t kh,
    uint32_t n_tiles,
    uint32_t n_blocks,
    uint32_t& cb_blk_pos,
    bool wakeup_first,
    DrainFn&& maybe_drain_prev) {
    // Batch up to 4 blocks (32 tiles) per DRAM barrier inside 64-tile CB without wraparound.
    // On the first burst of a new sequence, drain the previous sequence's cb_out_h WHILE the
    // new sequence's DRAM reads are in flight (100% overlapped, deadlock-free!).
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
        if (blk == 0u) {
            maybe_drain_prev();
        }
        noc_async_read_barrier();
        cb_push_back(CB_ID, n_push);
        cb_blk_pos = (cb_blk_pos + want) & 7u;
        blk += want;
    }
}

void kernel_main() {
    constexpr uint32_t B_DEC          = get_compile_time_arg_val(0);
    constexpr uint32_t B_PAD          = get_compile_time_arg_val(1);
    constexpr uint32_t H              = get_compile_time_arg_val(2);
    constexpr uint32_t KV             = get_compile_time_arg_val(3);
    constexpr uint32_t POS_PAGE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t PT_PAGE_BYTES  = get_compile_time_arg_val(5);
    constexpr uint32_t K_TILE_BYTES   = get_compile_time_arg_val(6);
    constexpr uint32_t V_TILE_BYTES   = get_compile_time_arg_val(7);
    constexpr uint32_t SEQS_PER_CORE  = get_compile_time_arg_val(8);

    constexpr auto k_args   = TensorAccessorArgs<9>();
    constexpr auto v_args   = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

    const uint32_t k_addr   = get_arg_val<uint32_t>(0);
    const uint32_t v_addr   = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t core_id  = get_arg_val<uint32_t>(5);
    constexpr uint32_t NUM_CORES = B_DEC / SEQS_PER_CORE;

    constexpr uint32_t cb_k        = tt::CBIndex::c_1;
    constexpr uint32_t cb_v        = tt::CBIndex::c_2;
    constexpr uint32_t cb_wscratch = tt::CBIndex::c_7;
    constexpr uint32_t cb_out_h    = tt::CBIndex::c_16;
    constexpr uint32_t bf16_bytes  = 2048u;
    constexpr uint32_t WT_OUT      = H * 4u;
    constexpr uint32_t G           = H / KV;
    constexpr uint32_t pos_aligned = (POS_PAGE_BYTES + 63u) & ~63u;
    constexpr uint32_t pt_aligned  = (PT_PAGE_BYTES + 63u) & ~63u;

    const auto k_acc   = TensorAccessor(k_args,   k_addr,   K_TILE_BYTES);
    const auto v_acc   = TensorAccessor(v_args,   v_addr,   V_TILE_BYTES);
    const auto pt_acc  = TensorAccessor(pt_args,  pt_addr,  PT_PAGE_BYTES);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr, POS_PAGE_BYTES);
    const auto out_acc = TensorAccessor(out_args, out_addr, bf16_bytes);

    // 1. Read pos_dev and all SEQS_PER_CORE pt_dev rows in ONE burst
    cb_reserve_back(cb_wscratch, 1);
    const uint32_t scratch_l1 = get_write_ptr(cb_wscratch);
    const uint32_t pt_base_l1 = scratch_l1 + pos_aligned;
    noc_async_read(pos_acc.get_noc_addr(0), scratch_l1, POS_PAGE_BYTES);
    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        noc_async_read(pt_acc.get_noc_addr(s * NUM_CORES + core_id), pt_base_l1 + s * pt_aligned, PT_PAGE_BYTES);
    }

    // Zero one padding row [B_DEC..B_PAD-1] on the first (B_PAD - B_DEC) cores while pos/pt load
    if (core_id < (B_PAD - B_DEC)) {
        zero_output_row(B_DEC + core_id, WT_OUT, out_acc);
    }

    noc_async_read_barrier();

    const volatile tt_l1_ptr int32_t* pos_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(scratch_l1);
    const bool stream_v = ((core_id & 1u) == 0u);

    auto drain_seq_out = [&](uint32_t b_out) {
        const uint32_t tr = b_out >> 5;
        const uint32_t r = b_out & 31u;
        const uint32_t dst_off0 = (r < 16u) ? (r * 32u) : (1024u + (r - 16u) * 32u);
        const uint32_t dst_off1 = dst_off0 + 512u;
        const uint32_t row_base = tr * WT_OUT;
        for (uint32_t ki = 0; ki < KV; ++ki) {
            const uint32_t kh = (ki + b_out) % KV;
            cb_wait_front(cb_out_h, 4);
            const uint32_t src_l1 = get_read_ptr(cb_out_h);
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t h = kh * G + g;
                const uint32_t src_r0 = h * 32u;
                const uint32_t src_r1 = 512u + h * 32u;
                const uint32_t t_base = row_base + h * 4u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    const uint32_t st = src_l1 + c * bf16_bytes;
                    const uint64_t dst_noc = out_acc.get_noc_addr(t_base + c);
                    noc_async_write(st + src_r0, dst_noc + dst_off0, 32u);
                    noc_async_write(st + src_r1, dst_noc + dst_off1, 32u);
                }
            }
            cb_pop_front(cb_out_h, 4);
        }
        noc_async_writes_flushed();
    };

    uint32_t cb_blk_pos = 0u;
    int32_t pending_b = -1;
    bool first_active = true;

    auto drain_pending = [&]() {
        if (pending_b >= 0) {
            drain_seq_out(static_cast<uint32_t>(pending_b));
            pending_b = -1;
        }
    };
    auto noop_drain = []() {};

    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        const uint32_t b = s * NUM_CORES + core_id;
        const int32_t pos_val = pos_ptr[b];
        if (pos_val < 0) {
            drain_pending();
            zero_output_row(b, WT_OUT, out_acc);
            continue;
        }

        const uint32_t cpos = static_cast<uint32_t>(pos_val);
        const uint32_t n_tiles = (cpos >> 5) + 1u;
        const uint32_t n_blocks = (n_tiles + 1u) >> 1;
        const volatile tt_l1_ptr int32_t* pt_row =
            reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_base_l1 + s * pt_aligned);

        for (uint32_t ki = 0; ki < KV; ++ki) {
            const uint32_t kh = (ki + b) % KV;
            const bool wake = (first_active && ki == 0u);
            if (ki == 0u) {
                if (stream_v) {
                    stream_kv_head<KV, V_TILE_BYTES, cb_v>(
                        v_acc, pt_row, kh, n_tiles, n_blocks, cb_blk_pos, wake, drain_pending);
                } else {
                    stream_kv_head<KV, K_TILE_BYTES, cb_k>(
                        k_acc, pt_row, kh, n_tiles, n_blocks, cb_blk_pos, wake, drain_pending);
                }
            } else {
                if (stream_v) {
                    stream_kv_head<KV, V_TILE_BYTES, cb_v>(
                        v_acc, pt_row, kh, n_tiles, n_blocks, cb_blk_pos, false, noop_drain);
                } else {
                    stream_kv_head<KV, K_TILE_BYTES, cb_k>(
                        k_acc, pt_row, kh, n_tiles, n_blocks, cb_blk_pos, false, noop_drain);
                }
            }
        }
        pending_b = static_cast<int32_t>(b);
        first_active = false;
    }
    drain_pending();

    noc_async_write_barrier();
}
