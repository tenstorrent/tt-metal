// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split perf experiment B — self-contained per-RISC page copy (permute regime).
//
// One instance per RISC (NCRISC/NoC0 and/or BRISC/NoC1), each with its OWN L1 scratch
// (a CB used as raw memory, no cb_push/cb_wait handoff) and its own disjoint flat page
// range [p_begin, p_begin + num_pages) of x. Per block: NoC-read the pages into a slot,
// read barrier, NoC-write every page to the piece that owns it (carry cursor identical
// to the op's writer), and (before the slot is reused) writes_flushed.
//
// pipe == 0: one slot; read -> barrier -> write -> flush -> next block.
// pipe == 1: two slots (ping-pong). Block k+1's reads are issued BEFORE block k's
//            writes, so the reads of k+1 are on the wire while k is being written.
//
// Raw dataflow API: kernel_lib has no "copy interleaved pages to a permuted destination"
// helper; the mechanism exploited is removing the cross-RISC CB handoff (cb_push_back ->
// the other RISC's cb_wait_front poll), which costs a full read-barrier + CB-handoff
// latency on the critical path of every 1-page core.
//
// CT args:  [0] cb_scratch, [1] block_pages, [2] pipe, [3] A_d, [4] inner, [5] page_bytes,
//           [6] stage page stride (x aligned page size), [7] num_acc_groups,
//           [8..15] piece table CT block (g6_split_pieces.hpp),
//           [16..] TensorAccessorArgs(x), then PIECE_ACC_GROUPS x TensorAccessorArgs
// Common RT: [0] x address, [1..] piece table (addresses first)
// Per-core RT: [0] p_begin, [1] num_pages

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_split_pieces.hpp"

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t pipe = get_compile_time_arg_val(2);
    constexpr uint32_t A_d = get_compile_time_arg_val(3);
    constexpr uint32_t inner = get_compile_time_arg_val(4);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t page_size = get_compile_time_arg_val(6);
    constexpr uint32_t num_groups = get_compile_time_arg_val(7);
    using Pieces = PieceTable<8, 1>;
    constexpr uint32_t K = Pieces::K;
    constexpr auto x_args = TensorAccessorArgs<8 + PIECE_TABLE_CT_ARGS>();
    constexpr auto acc0 = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto acc1 = TensorAccessorArgs<acc0.next_compile_time_args_offset()>();
    constexpr auto acc2 = TensorAccessorArgs<acc1.next_compile_time_args_offset()>();
    constexpr auto acc3 = TensorAccessorArgs<acc2.next_compile_time_args_offset()>();

    const uint32_t num_pages = get_arg_val<uint32_t>(1);
    if (num_pages == 0) {
        return;
    }
    const uint32_t p_begin = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const auto x_accessor = TensorAccessor(x_args, x_addr, page_size);

    // Carry cursor over input page p = (o*A_d + i)*inner + r, i = S_k + j (same as the op's writer).
    constexpr uint32_t slab = A_d * inner;
    uint32_t o, i, r, k, j, lt_k, piece_addr, piece_grp, piece_apsz;
    auto enter_piece = [&](uint32_t kk) {
        k = kk;
        lt_k = Pieces::len(kk);
        piece_addr = Pieces::addr(kk);
        piece_grp = Pieces::group(kk);
        piece_apsz = Pieces::apsz(kk);
    };
    {
        o = p_begin / slab;
        const uint32_t rem = p_begin - o * slab;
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
    }
    auto step = [&]() {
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

    const uint32_t slot0 = get_write_ptr(cb_scratch);
    constexpr uint32_t slot_bytes = block_pages * page_size;
    const uint32_t num_blocks = (num_pages + block_pages - 1) / block_pages;

    uint32_t rd_page = p_begin;
    auto read_block = [&](uint32_t kb, uint32_t l1) {
        const uint32_t left = num_pages - kb * block_pages;
        const uint32_t n = left < block_pages ? left : block_pages;
        for (uint32_t t = 0; t < n; ++t) {
            noc_async_read_page(rd_page, x_accessor, l1);
            l1 += page_size;
            ++rd_page;
        }
    };
    auto write_block = [&](uint32_t kb, uint32_t l1) {
        const uint32_t left = num_pages - kb * block_pages;
        const uint32_t n = left < block_pages ? left : block_pages;
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t q = (o * lt_k + j) * inner + r;
            with_piece_accessor<num_groups>(
                acc0, acc1, acc2, acc3, piece_grp, piece_addr, piece_apsz, [&](const auto& piece_accessor) {
                    noc_async_write_page(q, piece_accessor, l1, page_bytes);
                });
            l1 += page_size;
            step();
        }
    };

    if constexpr (pipe == 0) {
        for (uint32_t kb = 0; kb < num_blocks; ++kb) {
            if (kb > 0) {
                noc_async_writes_flushed();  // slot's previous contents have left L1
            }
            read_block(kb, slot0);
            noc_async_read_barrier();
            write_block(kb, slot0);
        }
    } else {
        const uint32_t slot1 = slot0 + slot_bytes;
        read_block(0, slot0);
        noc_async_read_barrier();
        for (uint32_t kb = 0; kb < num_blocks; ++kb) {
            const uint32_t cur = (kb & 1) ? slot1 : slot0;
            const uint32_t nxt = (kb & 1) ? slot0 : slot1;
            if (kb + 1 < num_blocks) {
                noc_async_writes_flushed();  // block kb-1's writes (from `nxt`) have left L1
                read_block(kb + 1, nxt);
            }
            write_block(kb, cur);
            noc_async_read_barrier();
        }
    }
    noc_async_write_barrier();
}
