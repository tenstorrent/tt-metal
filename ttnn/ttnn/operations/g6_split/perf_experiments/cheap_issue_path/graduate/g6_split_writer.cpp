// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split writer (BRISC, NoC1) — block operation `store_block`.
//
// Drains cb_page_stage block by block and sends every page to the piece that owns it.
// The destination (k, q) of each input page p = (o*A_d + i)*inner + r is tracked by a
// carry cursor (o, i, j, k, r) initialised once from p_begin — no per-page division:
//   piece k covers i in [S_k, S_k + Lt_k), j = i - S_k, q = (o*Lt_k + j)*inner + r.
// Piece lengths Lt_k (pages along the split dim), base addresses, accessor groups and
// aligned page sizes come from the shared piece table (g6_split_pieces.hpp), so int and
// list split sizes and pieces with different memory specs take the same path.
//
// Issue path (perf idea C): the host decodes every core's start page into the cursor
// (o, i, j, k) (per-core RT args [2..5]) — no on-device divisions / piece search at start;
// when all pieces share one accessor group and aligned page size (compile-time facts) a single
// base-0 TensorAccessor is built once and the piece base rides as the address offset; pages go
// out as ONE-PACKET writes (noc_async_write<page_bytes>, page_bytes <= NOC_MAX_BURST_SIZE); the
// last block skips writes_flushed + cb_pop_front (the final barrier retires it).
//
// Raw dataflow API: kernel_lib has no DRAM page-stream helper (op_design.md).
//
// CT args:  [0] cb_page_stage, [1] block_tiles, [2] A_d, [3] inner, [4] page_bytes,
//           [5] bank_stride, [6] P, [7] write_trids, [8] cb_depth_blocks, [9] num_acc_groups,
//           [10] stage page stride (x aligned page size = cb_page_stage page size),
//           [11..18] piece table CT block (g6_split_pieces.hpp),
//           [19..] PIECE_ACC_GROUPS x TensorAccessorArgs (one per accessor group)
//
// Retire policy (host knob WRITE_TRIDS): 0 = one noc_async_writes_flushed() per block;
// >= 2 = write-trid sliding window (each slot is popped when its own writes have left L1).
//
// Page walk: identical to the reader's (p += bank_stride, wrap to the next bank class
// past P). Consecutive pages whose destination NoC addresses are contiguous are
// coalesced into one wider noc_async_write.
// Common RT: piece table (base addresses first)
// Per-core RT: [0] p_begin, [1] num_pages, [2] o, [3] i, [4] j, [5] k (host-decoded cursor of p_begin)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_split_pieces.hpp"
#include "g6_split_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t A_d = get_compile_time_arg_val(2);
    constexpr uint32_t inner = get_compile_time_arg_val(3);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t bank_stride = get_compile_time_arg_val(5);
    constexpr uint32_t total_pages = get_compile_time_arg_val(6);
    constexpr uint32_t write_trids = get_compile_time_arg_val(7);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t num_groups = get_compile_time_arg_val(9);
    constexpr uint32_t stage_page_bytes = get_compile_time_arg_val(10);
    using Pieces = PieceTable<11, 0>;
    constexpr uint32_t K = Pieces::K;
    constexpr auto acc0 = TensorAccessorArgs<11 + PIECE_TABLE_CT_ARGS>();
    constexpr auto acc1 = TensorAccessorArgs<acc0.next_compile_time_args_offset()>();
    constexpr auto acc2 = TensorAccessorArgs<acc1.next_compile_time_args_offset()>();
    constexpr auto acc3 = TensorAccessorArgs<acc2.next_compile_time_args_offset()>();

    static_assert(write_trids == 0 || write_trids >= 2, "write_trids: 0 (flush-all) or >= 2 (sliding window)");
    static_assert(write_trids <= NOC_MAX_TRANSACTION_ID, "write_trids exceeds the NoC transaction id range");
    static_assert(write_trids <= cb_depth_blocks, "trid window must fit in the CB ring");

    const uint32_t p_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    constexpr uint32_t page_size = stage_page_bytes;  // CB page = x aligned page (not a tile for ROW_MAJOR)

    // One accessor for every piece: same group and aligned page size (base 0, piece base = offset).
    constexpr bool one_acc = (num_groups == 1) && (Pieces::mode == 0) && (Pieces::apsz_reg == Pieces::apsz_last);
    const auto acc_one = TensorAccessor(acc0, 0, Pieces::apsz_reg);  // dead unless one_acc

    // Carry cursor over input page p: p = (o*A_d + i)*inner + r, i = S_k + j.
    constexpr uint32_t slab = A_d * inner;
    uint32_t p, o, i, r, k, j, lt_k, piece_addr, piece_grp, piece_apsz;
    auto enter_piece = [&](uint32_t kk) {
        k = kk;
        lt_k = Pieces::len(kk);
        piece_addr = Pieces::addr(kk);
        if constexpr (!one_acc) {
            piece_grp = Pieces::group(kk);
            piece_apsz = Pieces::apsz(kk);
        }
    };
    auto decode = [&](uint32_t page) {  // full decode: once per kernel and per bank-class wrap
        p = page;
        o = page / slab;
        const uint32_t rem = page - o * slab;
        i = rem / inner;
        r = rem - i * inner;
        uint32_t kk = 0;
        uint32_t start = 0;
        while (kk + 1 < K && i >= start + Pieces::len(kk)) {
            start += Pieces::len(kk);
            ++kk;
        }
        j = i - start;
        enter_piece(kk);
    };
    auto step = [&]() {  // p -> p + 1 without division
        ++p;
        if (++r == inner) {
            r = 0;
            ++j;
            if (++i == A_d) {
                i = 0;
                j = 0;
                ++o;
                if (k != 0) {
                    enter_piece(0);
                }
            } else if (j == lt_k) {
                j = 0;
                enter_piece(k + 1);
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
    // Host-decoded cursor of p_begin (decode() is kept for the bank-class wrap of bank_stride > 1).
    p = p_begin;
    o = get_arg_val<uint32_t>(2);
    i = get_arg_val<uint32_t>(3);
    j = get_arg_val<uint32_t>(4);
    r = p_begin - (o * A_d + i) * inner;
    enter_piece(get_arg_val<uint32_t>(5));

    auto dst_addr = [&](uint32_t q) -> uint64_t {
        if constexpr (one_acc) {
            return acc_one.get_noc_addr(q, piece_addr);
        } else {
            uint64_t dst = 0;
            with_piece_accessor<num_groups>(
                acc0, acc1, acc2, acc3, piece_grp, piece_addr, piece_apsz, [&](const auto& piece_accessor) {
                    dst = piece_accessor.get_noc_addr(q);
                });
            return dst;
        }
    };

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
                const uint64_t dst = dst_addr((o * lt_k + j) * inner + r);
                if constexpr (page_bytes <= NOC_MAX_BURST_SIZE) {
                    noc_async_write<page_bytes>(l1_addr, dst, page_bytes);  // one packet
                } else {
                    noc_async_write(l1_addr, dst, page_bytes);
                }
                l1_addr += page_size;
                step();
            }
        } else {
            uint64_t run_dst = 0;
            uint32_t run_bytes = 0;
            for (uint32_t n = 0; n < n_pages; ++n) {
                const uint64_t dst = dst_addr((o * lt_k + j) * inner + r);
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
            {
                G6_ZONE("writer_wait");
                cb_wait_front(cb_page_stage, block_tiles);
            }
            {
                G6_ZONE("writer_issue");
                write_block(kb, get_read_ptr(cb_page_stage));
            }
            if (kb + 1 == num_blocks) {
                break;  // last block: the final write barrier retires it; nobody refills the CB
            }
            {
                G6_ZONE("writer_flush");
                // Source L1 must be read out before the slot is handed back to the reader.
                noc_async_writes_flushed();
            }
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
    G6_ZONE("writer_barrier");
    noc_async_write_barrier();
}
