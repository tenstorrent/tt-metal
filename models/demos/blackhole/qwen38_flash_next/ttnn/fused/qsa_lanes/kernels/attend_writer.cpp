// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes attention, writer (BRISC): the second half of the core's KV chunks, the part's maxima and
// partial tiles to the lane's lead and merges, the lead's
// start barrier and maxima, the merges' output rows.
// Compile-time args: 0 rows, 1 N, 2 KV rows per lane, then TensorAccessorArgs output, kv; named started_count /
// started_calls. Runtime args: 0 output address, 1 lane, 2 p, 3.. the lane's N cores' NoC (x, y), then the kv address.
// Define ATTEND_STAGE = the rows of a gated tile there: the merges' rows go to the hub that hands all of them to the
// out-projection workers of this program (gdn_rows_solve/kernels/hub.cpp), as short tiles, tile 8 h + p of head h; then
// behind the kv address: the hub's NoC (x, y), its stage and landed count addresses.
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "attend.h"
#include "../../kernels/settle.h"
#if defined(ATTEND_STAGE)
#include "../../gdn_rows_solve/kernels/out_column.h"
#endif

FORCE_INLINE uint64_t at_core(uint32_t core, uint32_t addr) {
    return get_noc_addr(get_arg_val<uint32_t>(3 + 2 * core), get_arg_val<uint32_t>(4 + 2 * core), addr);
}

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), parts = get_compile_time_arg_val(1);
    constexpr uint32_t tile_rows = HEADS * rows;
    constexpr uint32_t lane_rows = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    constexpr auto kv_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const uint32_t lane = get_arg_val<uint32_t>(1), p = get_arg_val<uint32_t>(2);
    const fused_started::Started started{
        get_named_compile_time_arg_val("started_count"), get_named_compile_time_arg_val("started_calls")};
    const uint32_t go = get_semaphore(SEM_GO), max_sem = get_semaphore(SEM_MAX), mstar_sem = get_semaphore(SEM_MSTAR);
    // maxima slots: a merge core's for the parts p, p + MERGES, .., then the lead's for the merge cores
    constexpr uint32_t group = (parts + MERGES - 1) / MERGES;
    const uint32_t scratch = get_write_ptr(CB_SCRATCH), slots = get_write_ptr(CB_MLAND);
    const uint32_t lead_slots = slots + group * MAX_SLOT_BYTES;

    if (p <= LEAD) {
        for (uint32_t i = 0; i < group + MERGES; ++i) {
            words_at(slots + i * MAX_SLOT_BYTES)[MAX_SLOT_BYTES / 4 - 1] = 0;
        }
        settle(slots + (group + MERGES) * MAX_SLOT_BYTES - 4);
    }
    started.raise(get_arg_val<uint32_t>(3 + 2 * LEAD), get_arg_val<uint32_t>(4 + 2 * LEAD));
    // the ones tile (the row sums as a matmul)
    cb_reserve_back(CB_ONES, 1);
    volatile tt_l1_ptr uint32_t* ones = words_at(get_write_ptr(CB_ONES));
    for (uint32_t w = 0; w < TILE_BF16 / 4; ++w) {
        ones[w] = 0x3F803F80u;
    }
    invalidate_l1_cache();
    cb_push_back(CB_ONES, 1);
    if (p == LEAD) {
        started.begin_and_wait(parts);
        for (uint32_t i = 0; i < parts; ++i) {
            noc_semaphore_inc(at_core(i, go), 1);
        }
    }
    noc_semaphore_wait_min(words_at(go), 1);

    cb_wait_front(CB_FLAGW, 1);
    invalidate_l1_cache();
    const uint32_t chunks = words_at(get_read_ptr(CB_FLAGW))[0], live = words_at(get_read_ptr(CB_FLAGW))[1];
    if (chunks != 0) {
        const auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(3 + 2 * parts));
        const uint32_t kv_l1 = get_write_ptr(CB_KVROWS);  // this RISC never moves the buffer: its base
        for (uint32_t c = 0; c < chunks; ++c) {  // the second half of every chunk, in the slot the reader took for it
            noc_semaphore_wait_min(words_at(get_semaphore(SEM_SLOT)), c + 1);
            invalidate_l1_cache();
            read_blocks(
                kv,
                lane * lane_rows,
                chunk_entries(get_write_ptr(CB_LISTS), c),
                CHUNK_BLOCKS / 2,
                CHUNK_BLOCKS,
                kv_l1 + (c % KV_SLOTS) * ROW_TILES * TILE_BF16);
            noc_async_read_barrier();
            *words_at(get_semaphore(SEM_HALF)) = c + 1;
        }
        cb_wait_front(CB_MAX, 1);
        invalidate_l1_cache();
        const uint32_t maxima = get_read_ptr(CB_MAX);
        uint16_t* keys = reinterpret_cast<uint16_t*>(scratch);
        for (uint32_t r = 0; r < tile_rows; ++r) {
            keys[r] = order_key(*reinterpret_cast<volatile tt_l1_ptr uint16_t*>(maxima + half_row(r, 0)));
        }
        reinterpret_cast<uint32_t*>(scratch)[MAX_SLOT_BYTES / 4 - 1] = MARK;
        asm volatile("" ::: "memory");
        settle(scratch + MAX_SLOT_BYTES - 4);
        noc_async_write(scratch, at_core(p % MERGES, slots + p / MERGES * MAX_SLOT_BYTES), MAX_SLOT_BYTES);
        noc_async_write_barrier();
    }
    uint32_t best[tile_rows];
    // the largest keys of `n` slots at `from`, each as its mark lands
    const auto fold = [&](uint32_t from, uint32_t n) {
        for (uint32_t r = 0; r < tile_rows; ++r) {
            best[r] = 0;
        }
        for (uint32_t i = 0; i < n; ++i) {
            volatile tt_l1_ptr uint32_t* slot = words_at(from + i * MAX_SLOT_BYTES);
            do {
                invalidate_l1_cache();
            } while (slot[MAX_SLOT_BYTES / 4 - 1] != MARK);
            for (uint32_t r = 0; r < tile_rows; r += 2) {
                const uint32_t pair = slot[r / 2], low = pair & 0xFFFF, high = pair >> 16;
                if (low > best[r]) {
                    best[r] = low;
                }
                if (high > best[r + 1]) {
                    best[r + 1] = high;
                }
            }
        }
    };
    if (p < MERGES && p < live) {
        fold(slots, (live - p + MERGES - 1) / MERGES);
        volatile tt_l1_ptr uint32_t* folded = words_at(scratch + MAX_SLOT_BYTES);
        for (uint32_t r = 0; r < tile_rows; r += 2) {
            folded[r / 2] = (best[r + 1] << 16) | best[r];
        }
        folded[MAX_SLOT_BYTES / 4 - 1] = MARK;
        settle(scratch + 2 * MAX_SLOT_BYTES - 4);
        noc_async_write(scratch + MAX_SLOT_BYTES, at_core(LEAD, lead_slots + p * MAX_SLOT_BYTES), MAX_SLOT_BYTES);
        noc_async_write_barrier();
    }
    if (p == LEAD) {
        fold(lead_slots, live < MERGES ? live : MERGES);
        const uint32_t tile = scratch + 2 * MAX_SLOT_BYTES;
        for (uint32_t r = 0; r < tile_rows; ++r) {
            const uint32_t bits = key_bits(best[r]), pair = (bits << 16) | bits;
            for (uint32_t half = 0; half < 2; ++half) {
                volatile tt_l1_ptr uint32_t* row = words_at(tile + half_row(r, half));
                for (uint32_t w = 0; w < 8; ++w) {
                    row[w] = pair;
                }
            }
        }
        settle(tile + half_row(tile_rows - 1, 1) + 7 * 4);
        for (uint32_t i = 0; i < live; ++i) {
            noc_async_write(tile, at_core(i, get_write_ptr(CB_MSTAR)), TILE_BF16);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < live; ++i) {
            noc_semaphore_inc(at_core(i, mstar_sem), 1);
        }
    }
    if (chunks != 0) {
        cb_wait_front(CB_O, O_TILES);
        *words_at(get_semaphore(SEM_O)) = 1;  // the reader sends the last half
        send_partials<tile_rows>(
            get_read_ptr(CB_O), get_write_ptr(CB_LAND) + 2 * p * TILE_BF16, 0, MERGES / 2, at_core);
    }
    if (p < MERGES) {
        cb_wait_front(CB_OUT, 1);
        const uint32_t tile = get_read_ptr(CB_OUT);
#if defined(ATTEND_STAGE)
        constexpr uint32_t behind = 4 + 2 * parts, face = ATTEND_STAGE * 32;
        const uint32_t hub_x = get_arg_val<uint32_t>(behind), hub_y = get_arg_val<uint32_t>(behind + 1);
        const uint32_t stage = get_arg_val<uint32_t>(behind + 2), landed = get_arg_val<uint32_t>(behind + 3);
        for (uint32_t h = 0; h < HEADS; ++h) {
            for (uint32_t j = 0; j < rows; ++j) {
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t to = stage + (h * V_TILES + p) * 2 * face + half * face + (lane * rows + j) * 32;
                    noc_async_write(tile + half_row(h * rows + j, half), get_noc_addr(hub_x, hub_y, to), 32);
                }
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, landed), HEADS);  // a tile's rows each: the solve's items' count
#else
        for (uint32_t h = 0; h < HEADS; ++h) {
            for (uint32_t j = 0; j < rows; ++j) {
                for (uint32_t half = 0; half < 2; ++half) {
                    noc_async_write(
                        tile + half_row(h * rows + j, half),
                        out.get_noc_addr(h * V_TILES + p, half_row(lane * rows + j, half)),
                        32);
                }
            }
        }
        noc_async_write_barrier();
#endif
    }
#if defined(ATTEND_STAGE)
    const auto last = [](uint32_t i) { return get_arg_val<uint32_t>(8 + 2 * parts + i); };
    out_column::write(out, last(1), last(2), last(3));
#endif
    noc_async_atomic_barrier();
}
