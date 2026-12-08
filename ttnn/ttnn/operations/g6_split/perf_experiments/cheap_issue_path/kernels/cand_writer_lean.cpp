// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split permute writer (BRISC, NoC1) — LEAN issue path (perf idea C candidate, experiment).
//
// Same dataflow as kernels/g6_split_writer.cpp: drains cb_page_stage block by block and sends
// input page p to page q of the piece that owns it. What changes is only how q is produced:
//
//   Run cursor. Along the contiguous input walk, q advances by exactly 1 per page until the
//   current piece's slab ends: for p = (o*A_d + i)*inner + r with i = S_k + j,
//   q = (o*Lt_k + j)*inner + r, and (j, r) -> (j, r+1) or (j+1, 0) is q -> q+1. So the cursor
//   is (q, run_left, k, o): per page `q++` and `--run_left`; only when run_left hits 0 does the
//   piece change (k+1, or k = 0 and o+1) with q = o*Lt_k*inner, run_left = Lt_k*inner.
//   The host computes the starting (q, run_left, k, o) of every core (no on-device divisions,
//   no piece search).
//   One accessor. When every piece shares accessor group + aligned page size (compile-time
//   facts), one base-0 TensorAccessor is built once and the piece base rides as the address
//   offset; otherwise the group's accessor is built per page (as the op does today).
//   One-packet issue. page_bytes is a compile-time constant <= NOC_MAX_BURST_SIZE for every
//   permute page, so noc_async_write<page_bytes> (one-packet path) replaces the any-length loop.
//   No flush after the last block (the final write barrier retires it; the CB is not reused).
//
// Raw dataflow API: kernel_lib has no page-permutation stream helper (op_design.md).
//
// CT args: identical to kernels/g6_split_writer.cpp ([0..10], piece table [11..18],
//          4 x TensorAccessorArgs). bank_stride must be 1 (contiguous walk).
// Common RT: piece table (base addresses first)
// Per-core RT: [0] num_pages, [1] q0, [2] run_left0, [3] k0, [4] o0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "cand_pieces.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t inner = get_compile_time_arg_val(3);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t bank_stride = get_compile_time_arg_val(5);
    constexpr uint32_t write_trids = get_compile_time_arg_val(7);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t num_groups = get_compile_time_arg_val(9);
    constexpr uint32_t page_size = get_compile_time_arg_val(10);  // CB page stride (x aligned page)
    using Pieces = PieceTable<11, 0>;
    constexpr uint32_t K = Pieces::K;
    constexpr auto acc0 = TensorAccessorArgs<11 + PIECE_TABLE_CT_ARGS>();
    constexpr auto acc1 = TensorAccessorArgs<acc0.next_compile_time_args_offset()>();
    constexpr auto acc2 = TensorAccessorArgs<acc1.next_compile_time_args_offset()>();
    constexpr auto acc3 = TensorAccessorArgs<acc2.next_compile_time_args_offset()>();

    static_assert(bank_stride == 1, "lean writer: contiguous walk only");
    static_assert(write_trids == 0 || write_trids >= 2, "write_trids: 0 (flush-all) or >= 2 (sliding window)");
    static_assert(write_trids <= NOC_MAX_TRANSACTION_ID, "write_trids exceeds the NoC transaction id range");
    static_assert(write_trids <= cb_depth_blocks, "trid window must fit in the CB ring");

    constexpr bool one_acc = (num_groups == 1) && (Pieces::mode == 0) && (Pieces::apsz_reg == Pieces::apsz_last);
    const auto acc_one = TensorAccessor(acc0, 0, Pieces::apsz_reg);  // used only when one_acc

    const uint32_t num_pages = get_arg_val<uint32_t>(0);
    if (num_pages == 0) {
        return;
    }
    uint32_t q = get_arg_val<uint32_t>(1);
    uint32_t run_left = get_arg_val<uint32_t>(2);
    uint32_t k = get_arg_val<uint32_t>(3);
    uint32_t o = get_arg_val<uint32_t>(4);
    uint32_t piece_addr = Pieces::addr(k);
    uint32_t piece_grp = 0;
    uint32_t piece_apsz = 0;
    if constexpr (!one_acc) {
        piece_grp = Pieces::group(k);
        piece_apsz = Pieces::apsz(k);
    }

    auto write_pages = [&](uint32_t l1_addr, uint32_t n_pages) __attribute__((always_inline)) {
        for (uint32_t n = 0; n < n_pages; ++n) {
            uint64_t dst;
            if constexpr (one_acc) {
                dst = acc_one.get_noc_addr(q, piece_addr);
            } else {
                with_piece_accessor<num_groups>(
                    acc0, acc1, acc2, acc3, piece_grp, piece_addr, piece_apsz, [&](const auto& a) {
                        dst = a.get_noc_addr(q);
                    });
            }
            if constexpr (page_bytes <= NOC_MAX_BURST_SIZE) {
                noc_async_write<page_bytes>(l1_addr, dst, page_bytes);
            } else {
                noc_async_write(l1_addr, dst, page_bytes);
            }
            l1_addr += page_size;
            ++q;
            if (--run_left == 0) {
                // Piece slab done: next piece of the same outer slab, or piece 0 of the next one.
                do {
                    if (++k == K) {
                        k = 0;
                        ++o;
                    }
                    const uint32_t lt = Pieces::len(k);
                    q = o * lt * inner;
                    run_left = lt * inner;
                } while (run_left == 0);
                piece_addr = Pieces::addr(k);
                if constexpr (!one_acc) {
                    piece_grp = Pieces::group(k);
                    piece_apsz = Pieces::apsz(k);
                }
            }
        }
    };

    const uint32_t num_blocks = (num_pages + block_tiles - 1) / block_tiles;
    const uint32_t last_pages = num_pages - (num_blocks - 1) * block_tiles;

    if constexpr (write_trids == 0) {
        for (uint32_t kb = 0; kb + 1 < num_blocks; ++kb) {
            cb_wait_front(cb_page_stage, block_tiles);
            write_pages(get_read_ptr(cb_page_stage), block_tiles);
            noc_async_writes_flushed();  // source L1 read out before the slot goes back to the reader
            cb_pop_front(cb_page_stage, block_tiles);
        }
        // Last block: the final barrier retires it and nobody refills the CB — no flush, no pop.
        cb_wait_front(cb_page_stage, block_tiles);
        write_pages(get_read_ptr(cb_page_stage), last_pages);
    } else {
        // Write-trid sliding window (unchanged from the op).
        const uint32_t block_bytes = block_tiles * page_size;
        const uint32_t cb_bytes = cb_depth_blocks * block_bytes;
        const uint32_t cb_base = get_read_ptr(cb_page_stage);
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
            write_pages(slot, kb + 1 < num_blocks ? block_tiles : last_pages);
        }
        const uint32_t to_drain = num_blocks < write_trids ? num_blocks : write_trids;
        for (uint32_t d = 0; d < to_drain; ++d) {
            noc_async_write_flushed_with_trid(((num_blocks - to_drain + d) % write_trids) + 1);
            cb_pop_front(cb_page_stage, block_tiles);
        }
        noc_async_write_set_trid(0);
    }
#if defined(CAND_NBAR)
    // EXPERIMENT ONLY (ordering risk): end once the writes have LEFT L1, without waiting for acks.
    noc_async_writes_flushed();
#else
    noc_async_write_barrier();
#endif
}
