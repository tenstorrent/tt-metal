// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gathers the phase-1 row on every core: each of this core's 1x32 results is multicast (64 B, loopback) into slot c
// of every core's `row` buffer -- q_a's columns also into q_a's output row -- then every core's `arrived` semaphore
// is incremented by this core's column count. Then writes the finished q / kv tiles' row 0 (32 B from each of the
// tile's two upper faces) into the q output row and into row cache_pos of the kv cache. q_heads_tiled: into row 0 of
// each head's q_nope / q_rope tile; the indexer query's tiles into the q_idx row; the indexer key's into row cache_pos
// of the paged TILE key cache.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_P1_OUT = 2, CB_ROW = 3, CB_Q_OUT = 14, CB_KV_OUT = 18, CB_POS = 19, CB_IK_OUT = 26;
constexpr uint32_t kRowTileBytes = 64;
constexpr uint32_t kHalfRowBytes = 32;
constexpr uint32_t kFaceBytes = 16 * 16 * 2;  // a bf16 face; face 1's row 0 starts here

// Row 0 of a bf16 32x32 tile at `src` -> 64 B at `dst_noc`.
template <typename Accessor>
FORCE_INLINE void write_row0(uint32_t src, const Accessor& out, uint32_t page, uint32_t byte_offset) {
    noc_async_write(src, out.get_noc_addr(page, byte_offset), kHalfRowBytes);
    noc_async_write(src + kFaceBytes, out.get_noc_addr(page, byte_offset + kHalfRowBytes), kHalfRowBytes);
}

// Row 0 of a bf16 32x32 tile at `src` -> row `r` of the bf16 32x32 tile `page` (faces 2 * (r / 16) and +1, row r % 16).
template <typename Accessor>
FORCE_INLINE void write_tile_row(uint32_t src, const Accessor& out, uint32_t page, uint32_t r) {
    const uint32_t off = (r / 16) * 2 * kFaceBytes + (r % 16) * kHalfRowBytes;
    noc_async_write(src, out.get_noc_addr(page, off), kHalfRowBytes);
    noc_async_write(src + kFaceBytes, out.get_noc_addr(page, off + kFaceBytes), kHalfRowBytes);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t q_lora_t = get_named_compile_time_arg_val("q_lora_t");
    constexpr uint32_t max_p1 = get_named_compile_time_arg_val("max_p1");
    constexpr uint32_t max_kv = get_named_compile_time_arg_val("max_kv");
    constexpr uint32_t n_cores = get_named_compile_time_arg_val("n_cores");
    constexpr uint32_t arrived_sem = get_named_compile_time_arg_val("arrived_sem");
    constexpr uint32_t q_tiles = get_named_compile_time_arg_val("q_tiles");
    constexpr uint32_t head_t = get_named_compile_time_arg_val("head_t");
    constexpr uint32_t nope_t = get_named_compile_time_arg_val("nope_t");
    constexpr uint32_t rope_t = get_named_compile_time_arg_val("rope_t");
    constexpr uint32_t q_tiled = get_named_compile_time_arg_val("q_tiled");
    constexpr uint32_t ik_t = get_named_compile_time_arg_val("ik_t");
    constexpr uint32_t max_ik = get_named_compile_time_arg_val("max_ik");
    constexpr uint32_t ik_block_t = get_named_compile_time_arg_val("ik_block_t");

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w1_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wqb_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<wqb_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto trans_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<trans_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto qa_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto iwq_args = TensorAccessorArgs<qa_args.next_compile_time_args_offset()>();
    constexpr auto ikn_args = TensorAccessorArgs<iwq_args.next_compile_time_args_offset()>();
    constexpr auto ikc_args = TensorAccessorArgs<ikn_args.next_compile_time_args_offset()>();
    constexpr auto ipt_args = TensorAccessorArgs<ikc_args.next_compile_time_args_offset()>();
    constexpr auto iwo_args = TensorAccessorArgs<ipt_args.next_compile_time_args_offset()>();
    constexpr auto qr_args = TensorAccessorArgs<iwo_args.next_compile_time_args_offset()>();
    constexpr auto qi_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t num_p1 = get_arg_val<uint32_t>(arg++);
    uint32_t p1[max_p1];
    for (uint32_t s = 0; s < max_p1; ++s) {
        p1[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_q = get_arg_val<uint32_t>(arg++);
    const uint32_t q_first = get_arg_val<uint32_t>(arg++);
    const uint32_t num_kv = get_arg_val<uint32_t>(arg++);
    uint32_t kv[max_kv];
    for (uint32_t s = 0; s < max_kv; ++s) {
        kv[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_ik = get_arg_val<uint32_t>(arg++);
    uint32_t ik[max_ik];
    for (uint32_t s = 0; s < max_ik; ++s) {
        ik[s] = get_arg_val<uint32_t>(arg++);
    }
    arg += 7;  // x, w_qkv_a, w_q_b, kv_gamma, cos, sin, trans_mat: the reader's
    const uint32_t cache_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t q_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t qa_addr = get_arg_val<uint32_t>(arg++);
    arg += 2;  // idx_wq_b, idx_k_norm: the reader's
    const uint32_t ikc_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ipt_addr = get_arg_val<uint32_t>(arg++);
    arg += 1;  // idx_w_out: the reader's
    const uint32_t qr_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t qi_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_start_x = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_start_y = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_end_x = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_end_y = get_arg_val<uint32_t>(arg++);
    const uint32_t core_xy_arg = arg;

    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto pos_t = TensorAccessor(pos_args, pos_addr);
    const auto q_out = TensorAccessor(q_args, q_addr);
    const auto qa_out = TensorAccessor(qa_args, qa_addr);
    const auto ik_cache = TensorAccessor(ikc_args, ikc_addr);
    const auto ik_pt = TensorAccessor(ipt_args, ipt_addr);
    const auto qr_out = TensorAccessor(qr_args, qr_addr);
    const auto qi_out = TensorAccessor(qi_args, qi_addr);

    CircularBuffer cb_p1(CB_P1_OUT), cb_row(CB_ROW), cb_q(CB_Q_OUT), cb_kv(CB_KV_OUT), cb_pos(CB_POS), cb_ik(CB_IK_OUT);

    // ---- gather the phase-1 row on every core ----
    const uint32_t row = cb_row.get_write_ptr();
    // A multicast rectangle is given start-to-end in the direction the NoC routes.
    const uint64_t mc_base = noc_index == 0 ? get_noc_multicast_addr(mc_start_x, mc_start_y, mc_end_x, mc_end_y, 0)
                                            : get_noc_multicast_addr(mc_end_x, mc_end_y, mc_start_x, mc_start_y, 0);
    for (uint32_t s = 0; s < num_p1; ++s) {
        const uint32_t c = p1[s];
        cb_p1.wait_front(1);
        const uint32_t src = cb_p1.get_read_ptr();
        noc_async_write_multicast_loopback_src(src, mc_base | (row + c * kRowTileBytes), kRowTileBytes, n_cores);
        if (c < q_lora_t) {
            noc_async_write(src, qa_out.get_noc_addr(0, c * kRowTileBytes), kRowTileBytes);
        }
        noc_async_write_barrier();
        cb_p1.pop_front(1);
    }
    if (num_p1 > 0) {
        const uint32_t sem_addr = get_semaphore(arrived_sem);
        for (uint32_t i = 0; i < n_cores; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(core_xy_arg + 2 * i);
            const uint32_t y = get_arg_val<uint32_t>(core_xy_arg + 2 * i + 1);
            noc_semaphore_inc(get_noc_addr(x, y, sem_addr), num_p1);
        }
        noc_async_atomic_barrier();
    }

    // ---- q: row 0 of each finished tile into the q row ----
    for (uint32_t j = 0; j < num_q; ++j) {
        cb_q.wait_front(1);
        const uint32_t g = q_first + j;
        if (g >= q_tiles) {  // the indexer query's
            write_row0(cb_q.get_read_ptr(), qi_out, 0, (g - q_tiles) * kRowTileBytes);
        } else if constexpr (q_tiled) {
            const uint32_t head = g / head_t, t = g % head_t;
            if (t < nope_t) {
                write_tile_row(cb_q.get_read_ptr(), q_out, head * nope_t + t, 0);
            } else {
                write_tile_row(cb_q.get_read_ptr(), qr_out, head * rope_t + (t - nope_t), 0);
            }
        } else {
            write_row0(cb_q.get_read_ptr(), q_out, 0, g * kRowTileBytes);
        }
        noc_async_write_barrier();
        cb_q.pop_front(1);
    }

    // ---- kv: row 0 of each finished tile into row cache_pos of the cache ----
    if (num_kv == 0 && num_ik == 0) {
        return;
    }
    cb_pos.reserve_back(2);
    const uint32_t pos_l1 = cb_pos.get_write_ptr();
    noc_async_read(pos_t.get_noc_addr(0), pos_l1, sizeof(uint32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_l1);
    if (num_kv > 0) {
        for (uint32_t s = 0; s < num_kv; ++s) {
            cb_kv.wait_front(1);
            write_row0(cb_kv.get_read_ptr(), cache, pos, kv[s] * kRowTileBytes);
            noc_async_write_barrier();
            cb_kv.pop_front(1);
        }
    }

    // ---- the indexer key: row 0 of each finished tile into row pos of the paged TILE key cache ----
    if constexpr (ik_t > 0) {
        if (num_ik > 0) {
            constexpr uint32_t kBlockRows = ik_block_t * 32;
            // the page-table entry: a 32 B-aligned chunk of its row, then the word
            const uint32_t entry_off = (pos / kBlockRows) * sizeof(uint32_t);
            const uint32_t chunk_l1 = pos_l1 + 128;  // CB_POS tile 1
            noc_async_read(ik_pt.get_noc_addr(0, entry_off & ~31u), chunk_l1, 32);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t page =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1)[(entry_off & 31u) / sizeof(uint32_t)];
            const uint32_t in_block = pos % kBlockRows;
            const uint32_t tile_row = page * ik_block_t + in_block / 32;
            for (uint32_t s = 0; s < num_ik; ++s) {
                cb_ik.wait_front(1);
                write_tile_row(cb_ik.get_read_ptr(), ik_cache, tile_row * ik_t + ik[s], in_block % 32);
                noc_async_write_barrier();
                cb_ik.pop_front(1);
            }
        }
    }
}
