// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split writer (BRISC, NoC1) — block operation `store_block`.
//
// Drains cb_page_stage block by block and sends every page to the piece that owns it.
// The destination (k, q) of each input page p = (o*A_d + i)*inner + r is tracked by a
// carry cursor (o, i, j, k, r) initialised once from p_begin — no per-page division:
//   k = i div T, j = i mod T, q = (o*Lt_k + j)*inner + r,
//   Lt_k = T (k < K-1), Lt_{K-1} = lt_last.
//
// Raw dataflow API: kernel_lib has no DRAM page-stream helper (op_design.md).
//
// CT args:  [0] cb_page_stage, [1] block_tiles, [2] A_d, [3] inner, [4] T, [5] K,
//           [6] lt_last, [7] bank_stride, [8] P, [9] write_trids, [10] cb_depth_blocks,
//           [11..] TensorAccessorArgs(out_0) (shared by every piece)
//
// Retire policy (host knob WRITE_TRIDS): 0 = one noc_async_writes_flushed() per block;
// >= 2 = write-trid sliding window (each slot is popped when its own writes have left L1).
//
// Page walk: identical to the reader's (p += bank_stride, wrap to the next bank class
// past P). Consecutive pages whose destination NoC addresses are contiguous are
// coalesced into one wider noc_async_write.
// Common RT: [0..K-1] piece base addresses
// Per-core RT: [0] p_begin, [1] num_pages

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t A_d = get_compile_time_arg_val(2);
    constexpr uint32_t inner = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t K = get_compile_time_arg_val(5);
    constexpr uint32_t lt_last = get_compile_time_arg_val(6);
    constexpr uint32_t bank_stride = get_compile_time_arg_val(7);
    constexpr uint32_t total_pages = get_compile_time_arg_val(8);
    constexpr uint32_t write_trids = get_compile_time_arg_val(9);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(10);
    constexpr auto out_args = TensorAccessorArgs<11>();

    static_assert(write_trids == 0 || write_trids >= 2, "write_trids: 0 (flush-all) or >= 2 (sliding window)");
    static_assert(write_trids <= NOC_MAX_TRANSACTION_ID, "write_trids exceeds the NoC transaction id range");
    static_assert(write_trids <= cb_depth_blocks, "trid window must fit in the CB ring");

    const uint32_t p_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    const uint32_t page_size = get_tile_size(cb_page_stage);

    // Carry cursor over input page p: p = (o*A_d + i)*inner + r, i = k*T + j.
    constexpr uint32_t slab = A_d * inner;
    uint32_t p, o, i, r, k, j, lt_k, piece_addr;
    auto decode = [&](uint32_t page) {  // full decode: once per kernel and per bank-class wrap
        p = page;
        o = page / slab;
        const uint32_t rem = page - o * slab;
        i = rem / inner;
        r = rem - i * inner;
        k = i / T;
        j = i - k * T;
        lt_k = (k < K - 1) ? T : lt_last;
        piece_addr = get_common_arg_val<uint32_t>(k);
    };
    auto step = [&]() {  // p -> p + 1 without division
        ++p;
        if (++r == inner) {
            r = 0;
            ++j;
            if (++i == A_d) {
                i = 0;
                j = 0;
                k = 0;
                ++o;
                lt_k = (K > 1) ? T : lt_last;
                piece_addr = get_common_arg_val<uint32_t>(0);
            } else if (j == T) {
                j = 0;
                ++k;
                lt_k = (k < K - 1) ? T : lt_last;
                piece_addr = get_common_arg_val<uint32_t>(k);
            }
        }
    };
    // Walk p -> p + bank_stride, wrapping to the next bank class (same walk as the reader).
    auto advance = [&]() {
        if (p + bank_stride >= total_pages) {
            decode((p % bank_stride) + 1);
        } else {
            for (uint32_t s = 0; s < bank_stride; ++s) {
                step();
            }
        }
    };
    decode(p_begin);

    const uint32_t num_blocks = (num_pages + block_tiles - 1) / block_tiles;

    // Write block k's pages (ragged last block: fewer) from l1_addr. Pages whose
    // destination NoC addresses are contiguous (same bank, adjacent bank offsets) are
    // coalesced into one write. Blocks are written in order, so the cursor carries over.
    auto write_block = [&](uint32_t k_blk, uint32_t l1_addr) {
        const uint32_t left = num_pages - k_blk * block_tiles;
        const uint32_t n_pages = left < block_tiles ? left : block_tiles;
        if constexpr (bank_stride == 1) {
            // Contiguous walk: consecutive pages sit in different banks — nothing to coalesce.
            for (uint32_t n = 0; n < n_pages; ++n) {
                {
                    const auto piece_accessor = TensorAccessor(out_args, piece_addr, page_size);
                    const uint32_t q = (o * lt_k + j) * inner + r;
                    noc_async_write_page(q, piece_accessor, l1_addr);
                }
                l1_addr += page_size;
                step();
            }
        } else {
            uint64_t run_dst = 0;
            uint32_t run_bytes = 0;
            for (uint32_t n = 0; n < n_pages; ++n) {
                const auto piece_accessor = TensorAccessor(out_args, piece_addr, page_size);
                const uint32_t q = (o * lt_k + j) * inner + r;
                const uint64_t dst = piece_accessor.get_noc_addr(q);
                if (run_bytes != 0 && dst != run_dst + run_bytes) {
                    noc_async_write(l1_addr, run_dst, run_bytes);
                    l1_addr += run_bytes;
                    run_bytes = 0;
                }
                if (run_bytes == 0) {
                    run_dst = dst;
                }
                run_bytes += page_size;
                advance();
            }
            noc_async_write(l1_addr, run_dst, run_bytes);
        }
    };

    if constexpr (write_trids == 0) {
        for (uint32_t kb = 0; kb < num_blocks; ++kb) {
            cb_wait_front(cb_page_stage, block_tiles);
            write_block(kb, get_read_ptr(cb_page_stage));
            // Source L1 must be read out before the slot is handed back to the reader.
            noc_async_writes_flushed();
            cb_pop_front(cb_page_stage, block_tiles);
        }
    } else {
        // Sliding window (writer twin of the reader's trid ring): block kb is tagged
        // write id (kb % write_trids) + 1; a slot is popped only once ITS writes have
        // left L1, while younger blocks' writes stay queued. The CB read pointer only
        // advances on pop, so block kb sits at get_read_ptr() + in_flight slots.
        const uint32_t block_bytes = block_tiles * page_size;
        const uint32_t cb_bytes = cb_depth_blocks * block_bytes;
        const uint32_t cb_base = get_read_ptr(cb_page_stage);  // before any pop = ring start
        const uint32_t cb_end = cb_base + cb_bytes;
        for (uint32_t kb = 0; kb < num_blocks; ++kb) {
            const uint32_t trid = (kb % write_trids) + 1;
            if (kb >= write_trids) {
                noc_async_write_flushed_with_trid(trid);
                cb_pop_front(cb_page_stage, block_tiles);
            }
            const uint32_t in_flight = (kb < write_trids) ? kb : (write_trids - 1);
            cb_wait_front(cb_page_stage, (in_flight + 1) * block_tiles);
            uint32_t slot = get_read_ptr(cb_page_stage) + in_flight * block_bytes;
            if (slot >= cb_end) {
                slot -= cb_bytes;
            }
            noc_async_write_set_trid(trid);
            write_block(kb, slot);
        }
        const uint32_t to_drain = num_blocks < write_trids ? num_blocks : write_trids;
        for (uint32_t d = 0; d < to_drain; ++d) {
            noc_async_write_flushed_with_trid(((num_blocks - to_drain + d) % write_trids) + 1);
            cb_pop_front(cb_page_stage, block_tiles);
        }
        noc_async_write_set_trid(0);  // restore untagged
    }
    noc_async_write_barrier();
}
