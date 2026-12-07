// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk writer (BRISC, NoC1) — block operation `store_block`.
//
// Drains cb_page_stage block by block and routes every page to the piece that owns it.
// Input page p = (o*A_d + i)*inner + c goes to piece k = i div T at output page
//   q = (o*Lt_k + (i - k*T))*inner + c,   Lt_k = T (k < P-1), Lt_{P-1} = lt_last.
// The cursor (o, i, j = i - k*T, c, k) is decoded from start_page (and again at the
// bank-stagger wrap point) and otherwise advanced by carry per page — no per-page division.
//
// Knobs (host):
//   walk_rot (per-core RT, BANK_STAGGER): the walk starts walk_rot pages into the range and
//     wraps at the range end — identical order to the reader, so slot contents line up.
//   write_rot (CT, WRITE_BLOCK_ROTATE): inside each block, pages are written starting at
//     slot offset min(write_rot, extent) and wrapping, which de-correlates the writer's DRAM
//     bank from the reader's on shapes where q == p (mod #banks). 0 = in-order.
// Per block: one wait, block_extent page writes, ONE writes_flushed before the pop; one
// final write barrier per kernel (BB-03). Wait/pop use the nominal block_tiles quantum.
//
// Raw dataflow API: kernel_lib has no DRAM page-stream helper (op_design.md).
//
// CT args:     [0] cb_page_stage, [1] block_tiles, [2] inner, [3] A_d, [4] T, [5] P,
//              [6] lt_last, [7] write_rot, [8] page_size (aligned page size, shared by x and
//              every piece), [9..] TensorAccessorArgs(piece_0) (shared by pieces 0..P-2),
//              then TensorAccessorArgs(piece_{P-1}) (differs only for a sharded, shorter last piece)
// Common RT:   [0..P-1] piece base addresses
// Per-core RT: [0] start_page, [1] core_pages, [2] walk_rot

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

template <uint32_t inner, uint32_t A_d, uint32_t T, uint32_t P, uint32_t lt_last>
struct PageCursor {
    uint32_t page, o, i, j, c, k, lt_k, piece_addr;
    uint32_t range_start, range_end;

    void decode(uint32_t p) {
        constexpr uint32_t slab = A_d * inner;
        page = p;
        o = p / slab;
        const uint32_t rem = p - o * slab;
        i = rem / inner;
        c = rem - i * inner;
        k = i / T;
        j = i - k * T;
        lt_k = (k < P - 1) ? T : lt_last;
        piece_addr = get_common_arg_val<uint32_t>(k);
    }

    uint32_t out_page() const { return (o * lt_k + j) * inner + c; }

    // advance by one input page (wrapping at the range end)
    void advance() {
        if (++page == range_end) {
            decode(range_start);
            return;
        }
        if (++c == inner) {
            c = 0;
            ++j;
            if (++i == A_d) {
                i = 0;
                j = 0;
                k = 0;
                ++o;
                lt_k = (P > 1) ? T : lt_last;
                piece_addr = get_common_arg_val<uint32_t>(0);
            } else if (j == T && k < P - 1) {
                j = 0;
                ++k;
                lt_k = (k < P - 1) ? T : lt_last;
                piece_addr = get_common_arg_val<uint32_t>(k);
            }
        }
    }
};

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t inner = get_compile_time_arg_val(2);
    constexpr uint32_t A_d = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t P = get_compile_time_arg_val(5);
    constexpr uint32_t lt_last = get_compile_time_arg_val(6);
    constexpr uint32_t write_rot = get_compile_time_arg_val(7);
    constexpr uint32_t page_size = get_compile_time_arg_val(8);
    constexpr auto out_args = TensorAccessorArgs<9>();
    constexpr auto last_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t walk_rot = get_arg_val<uint32_t>(2);

    PageCursor<inner, A_d, T, P, lt_last> cur;
    cur.range_start = start_page;
    cur.range_end = start_page + core_pages;
    cur.decode(start_page + walk_rot);

    auto write_run = [&](PageCursor<inner, A_d, T, P, lt_last>& cr, uint32_t l1_addr, uint32_t count) {
        for (uint32_t n = 0; n < count; ++n) {
            if (cr.k + 1 < P) {
                const auto piece_accessor = TensorAccessor(out_args, cr.piece_addr, page_size);
                noc_async_write_page(cr.out_page(), piece_accessor, l1_addr);
            } else {
                const auto piece_accessor = TensorAccessor(last_args, cr.piece_addr, page_size);
                noc_async_write_page(cr.out_page(), piece_accessor, l1_addr);
            }
            l1_addr += page_size;
            cr.advance();
        }
    };

    const uint32_t num_blocks = (core_pages + block_tiles - 1) / block_tiles;
    uint32_t left = core_pages;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = left < block_tiles ? left : block_tiles;
        cb_wait_front(cb_page_stage, block_tiles);
        const uint32_t l1_base = get_read_ptr(cb_page_stage);
        if constexpr (write_rot == 0) {
            write_run(cur, l1_base, block_extent);
        } else {
            // slots [rot, extent) first, then [0, rot); `cur` ends at the next block's start.
            const uint32_t rot = write_rot < block_extent ? write_rot : 0;
            auto mid = cur;
            for (uint32_t n = 0; n < rot; ++n) {
                mid.advance();
            }
            write_run(mid, l1_base + rot * page_size, block_extent - rot);
            write_run(cur, l1_base, rot);
            cur = mid;
        }
        // Source L1 must be read out before the slot is handed back to the reader.
        noc_async_writes_flushed();
        cb_pop_front(cb_page_stage, block_tiles);
        left -= block_extent;
    }
    noc_async_write_barrier();
}
