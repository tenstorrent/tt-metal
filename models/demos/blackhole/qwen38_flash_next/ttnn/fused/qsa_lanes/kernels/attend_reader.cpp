// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes attention, reader (NCRISC): the union's chunks of this core as KV rows and masks, the query rows, then the
// lane's maxima tile; on a merge core the gate rows and the landed partial tiles.
// Compile-time args: 0 rows, 1 N, 2 tile rows of the query tensor, 3 KV rows per lane, 4 lists per lane, 5 first gate
// tile,
//   6 lanes, then TensorAccessorArgs query, kv, lists, qg.
// Runtime args: 0 query, 1 kv, 2 lists, 3 qg addresses, 4 lane, 5 p, 6.. the last MERGES / 2 merges' NoC (x, y).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "attend.h"
#if defined(ATTEND_STAGE)
#include "../../gdn_rows_solve/kernels/out_column.h"
#endif

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), parts = get_compile_time_arg_val(1);
    constexpr uint32_t query_rows = get_compile_time_arg_val(2), lane_rows = get_compile_time_arg_val(3);
    constexpr uint32_t lists = get_compile_time_arg_val(4), gate_first = get_compile_time_arg_val(5);
    constexpr uint32_t lanes = get_compile_time_arg_val(6);
    constexpr auto query_args = TensorAccessorArgs<7>();
    constexpr auto kv_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto lists_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto qg_args = TensorAccessorArgs<lists_args.next_compile_time_args_offset()>();
    const auto query = TensorAccessor(query_args, get_arg_val<uint32_t>(0));
    const auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(1));
    const auto list_pages = TensorAccessor(lists_args, get_arg_val<uint32_t>(2));
    const auto qg = TensorAccessor(qg_args, get_arg_val<uint32_t>(3));
    const uint32_t lane = get_arg_val<uint32_t>(4), p = get_arg_val<uint32_t>(5);

    // the lists' counts, then the pieces of the lists that are this core's chunks
    const uint32_t lists_l1 = get_write_ptr(CB_LISTS);
    noc_async_read(list_pages.get_noc_addr(lanes * lists + lane), lists_l1, COUNTS_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t* counts = reinterpret_cast<const uint32_t*>(lists_l1);
    uint32_t total = 0;
    for (uint32_t q = 0; q < lists; ++q) {
        total += counts[q];
    }
    const uint32_t chunks = (total + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS;
    const uint32_t live = chunks < parts ? chunks : parts;
    const uint32_t mine = chunks > p ? (chunks - p + parts - 1) / parts : 0;
    for (uint32_t cb : {CB_FLAGC, CB_FLAGW}) {
        cb_reserve_back(cb, 1);
        words_at(get_write_ptr(cb))[0] = mine;
        words_at(get_write_ptr(cb))[1] = live;
        cb_push_back(cb, 1);
    }

    if (mine != 0) {
        const uint32_t pieces = lists_l1 + COUNTS_BYTES + mine * CHUNK_BYTES;
        uint32_t piece = 0;
        each_piece<lists>(counts, p, parts, mine, [&](uint32_t, uint32_t, uint32_t q, uint32_t index, uint32_t n) {
            const uint32_t at = (LIST_HEADER + index) * 4, from = at & ~15u, bytes = (at + n * 4 - from + 15) & ~15u;
            noc_async_read(list_pages.get_noc_addr(lane * lists + q, from), pieces + piece++ * PIECE_BYTES, bytes);
        });
        // the lane's query rows: row h * rows + j of the tilize block (the sparse query's second half)
        cb_reserve_back(CB_QROWS, V_TILES);
        for (uint32_t h = 0; h < HEADS; ++h) {
            for (uint32_t j = 0; j < rows; ++j) {
                noc_async_read(
                    query.get_noc_addr(h * query_rows + lane * rows + j, ROW_BYTES / 2),
                    get_write_ptr(CB_QROWS) + (h * rows + j) * (ROW_BYTES / 2),
                    ROW_BYTES / 2);
            }
        }
        // zeroed masks for all of this core's chunks and one zero KV row
        cb_reserve_back(CB_MASK, mine);
        const uint32_t masks = get_write_ptr(CB_MASK);
        for (uint32_t done = 0; done < mine * TILE_BF16; done += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), masks + done, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_push_back(CB_QROWS, V_TILES);
        uint32_t* own = const_cast<uint32_t*>(chunk_entries(lists_l1, 0));
        for (uint32_t e = 0; e < mine * CHUNK_BLOCKS; ++e) {
            own[e] = NONE;
        }
        piece = 0;
        each_piece<lists>(counts, p, parts, mine, [&](uint32_t c, uint32_t e, uint32_t, uint32_t index, uint32_t n) {
            const uint32_t* from = reinterpret_cast<const uint32_t*>(pieces + piece++ * PIECE_BYTES) + (index & 3);
            for (uint32_t i = 0; i < n; ++i) {
                own[c * CHUNK_BLOCKS + e + i] = from[i];
            }
        });
        asm volatile("" ::: "memory");
        invalidate_l1_cache();
        dataflow_kernel_lib::prepare_reduce_scaler<CB_SCALER, ckernel::PoolType::MAX, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);

        volatile tt_l1_ptr uint32_t* slots_free = words_at(get_semaphore(SEM_SLOT));
        volatile tt_l1_ptr uint32_t* halves = words_at(get_semaphore(SEM_HALF));
        const uint32_t kv_l1 = get_write_ptr(CB_KVROWS);
        for (uint32_t c = 0; c < mine; ++c) {
            cb_reserve_back(CB_KVROWS, ROW_TILES);
            *slots_free = c + 1;  // the writer reads the chunk's second half
            const uint32_t* entries = chunk_entries(lists_l1, c);
            read_blocks(
                kv, lane * lane_rows, entries, 0, CHUNK_BLOCKS / 2, kv_l1 + (c % KV_SLOTS) * ROW_TILES * TILE_BF16);
            // -inf at the row's columns 4 e .. 4 e + 3 it does not see, for every head
            volatile tt_l1_ptr uint32_t* mask = words_at(masks + c * TILE_BF16);
            for (uint32_t e = 0; e < CHUNK_BLOCKS; ++e) {
                for (uint32_t j = 0; j < rows; ++j) {
                    const uint32_t sees = (entries[e] >> (4 * j)) & 0xF;
                    if (sees == 0xF) {
                        continue;
                    }
                    const uint32_t low = (sees & 1 ? 0 : 0xFF80u) | (sees & 2 ? 0 : 0xFF800000u);
                    const uint32_t high = (sees & 4 ? 0 : 0xFF80u) | (sees & 8 ? 0 : 0xFF800000u);
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        volatile tt_l1_ptr uint32_t* at =
                            mask + half_row(h * rows + j, e >> 2) / 4 + (e & 3) * (BLOCK_TOKENS / 2);
                        at[0] = low;
                        at[1] = high;
                    }
                }
            }
            noc_async_read_barrier();
            noc_semaphore_wait_min(halves, c + 1);
            cb_push_back(CB_KVROWS, ROW_TILES);
            invalidate_l1_cache();  // a fence: the mask's stores are in L1 before the compute may read it
            cb_push_back(CB_MASK, 1);
        }
    }
#if defined(ATTEND_STAGE)
    const auto last = [](uint32_t i) { return get_arg_val<uint32_t>(6 + MERGES + i); };
    out_column::own_reads_done(last);
#endif
    if (p < MERGES) {
        cb_reserve_back(CB_GATE, 1);
        const uint32_t gate = get_write_ptr(CB_GATE);
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint32_t page = gate_first + (2 * h + 1) * V_TILES + p;
            for (uint32_t j = 0; j < rows; ++j) {
                for (uint32_t half = 0; half < 2; ++half) {
                    noc_async_read(
                        qg.get_noc_addr(page, half_row(lane * rows + j, half)),
                        gate + half_row(h * rows + j, half),
                        32);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_GATE, 1);
    }
#if defined(ATTEND_STAGE)
    out_column::request(last);
#endif
    if (mine != 0) {
        cb_reserve_back(CB_MSTAR, 1);
        noc_semaphore_wait_min(words_at(get_semaphore(SEM_MSTAR)), 1);
        cb_push_back(CB_MSTAR, 1);
    }

    if (mine != 0) {  // half of the partial tiles; the writer sends the others on the other NoC
        noc_semaphore_wait_min(words_at(get_semaphore(SEM_O)), 1);
        send_partials<HEADS * rows>(
            get_read_ptr(CB_O),
            get_write_ptr(CB_LAND) + 2 * p * TILE_BF16,
            MERGES / 2,
            MERGES,
            [](uint32_t t, uint32_t to) {
                const uint32_t merge = 6 + 2 * (t - MERGES / 2);
                return get_noc_addr(get_arg_val<uint32_t>(merge), get_arg_val<uint32_t>(merge + 1), to);
            });
    }
    if (p < MERGES) {
        cb_reserve_back(CB_LAND, 2 * parts);
        noc_semaphore_wait_min(words_at(get_semaphore(SEM_LAND)), live);
        cb_push_back(CB_LAND, 2 * parts);
    }
#if defined(ATTEND_STAGE)
    out_column::arrive(last(1));
#endif
    noc_async_atomic_barrier();
}
