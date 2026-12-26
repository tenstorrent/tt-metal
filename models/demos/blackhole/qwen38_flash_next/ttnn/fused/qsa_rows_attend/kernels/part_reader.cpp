// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend part reader: the selection, then this part's cache rows with their mask, unit and ones tiles.
//
// Row r (position P + r) attends the TOPK best of its complete blocks (the ids, best first; all of them when there are
// fewer) and the tokens past them, up to its own.  The rows select many blocks in common, and a bank serves small
// random reads one after another, so every selected block is read once: each part tells the owners of its share of the
// ids which row selects them, the owners list their blocks, the hub gathers and multicasts the list, and every part
// takes an equal run of it.  One row alone needs no union: part i takes ids 8 i ..; the last part the tokens past the
// complete blocks. Compile-time args: 0 rows R, 1 parts, 2 table bytes, accessors (ids, position, cache). Runtime args:
// 0-2 their addresses, 3 part, 4-5 hub NoC, then the OWNERS parts (NoC x, y).

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"
#include "attend.h"

using namespace attend;

constexpr uint32_t rows = get_compile_time_arg_val(0), parts = get_compile_time_arg_val(1);
constexpr uint32_t table_bytes = get_compile_time_arg_val(2);
constexpr auto ids_args = TensorAccessorArgs<3>();
constexpr auto position_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
constexpr auto cache_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
constexpr uint32_t SETUP_TRID = 1, CHUNK_TRID = 2;  // chunk i: CHUNK_TRID + i
constexpr uint32_t OWN_IDS = CHUNK_BLOCKS, ID_BYTES = OWN_IDS * 4;
constexpr uint32_t owner_arg = 6;
constexpr uint32_t BOTH = MASKED | (MASKED << 16);

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

FORCE_INLINE void push_count(uint32_t cb, uint32_t count) {
    cb_reserve_back(cb, 1);
    words(get_write_ptr(cb))[0] = count;
    settle(get_write_ptr(cb));
    cb_push_back(cb, 1);
}

FORCE_INLINE void wait_stage(uint32_t stage) {
    noc_semaphore_wait_min(words(get_semaphore(SEM_STAGE)), stage);
    invalidate_l1_cache();
}

struct Selection {
    uint32_t complete[rows], position;  // row r's complete blocks

    FORCE_INLINE explicit Selection(uint32_t p) : position(p) {
        for (uint32_t r = 0; r < rows; ++r) {
            complete[r] = (p + r + 1) / BLOCK;
        }
    }
    FORCE_INLINE bool has_tail(uint32_t r) const { return complete[r] * BLOCK <= position + r; }

    // The rows that select token `at` of a block which the rows `whole` select.
    FORCE_INLINE uint32_t token_rows(uint32_t block, uint32_t whole, uint32_t at) const {
        for (uint32_t r = 0; r < rows; ++r) {
            if (block == complete[r] && block * BLOCK + at <= position + r) {
                whole |= 1u << r;
            }
        }
        return whole;
    }
};

// This part's run of the union's list; returns its length, `list` its address.
FORCE_INLINE uint32_t select_union(const Selection& selection, uint32_t part, uint32_t ids, uint32_t& list) {
    const uint32_t hub_x = get_arg_val<uint32_t>(4), hub_y = get_arg_val<uint32_t>(5);
    const auto arrive = [&]() { noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(SEM_SELECT)), 1); };
    const uint32_t table = get_write_ptr(CB_TABLE), counts = get_write_ptr(CB_COUNTS);
    wait_stage(RUNNING);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t selected = selection.complete[r] < TOPK ? selection.complete[r] : TOPK;
        volatile tt_l1_ptr uint32_t* row = words(ids + r * 64 + ((part * ID_BYTES) & 63));
        for (uint32_t i = 0; i < OWN_IDS && part * OWN_IDS + i < selected; ++i) {
            const uint32_t block = row[i], owner = owner_arg + 2 * (block % OWNERS);
            noc_semaphore_inc(
                get_noc_addr(
                    get_arg_val<uint32_t>(owner), get_arg_val<uint32_t>(owner + 1), table + block / OWNERS * 4),
                1u << r);
        }
    }
    noc_async_atomic_barrier();
    arrive();

    wait_stage(MARKED);
    // the owned blocks, kept 16 bytes into the scratch so that they can move to the list's alignment
    const uint32_t own = ids + MAX_ROWS * 64 + 16;
    uint32_t count = 0;
    if (part < OWNERS) {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t block = selection.complete[r];
            if (selection.has_tail(r) && block % OWNERS == part) {
                words(table)[block / OWNERS] |= 1u << MAX_ROWS;  // listed, whichever rows select it whole
            }
        }
        const uint32_t used = (selection.position + rows - 1) / BLOCK / OWNERS + 1;  // up to the last row's own block
        for (uint32_t i = 0; i < used; ++i) {
            const uint32_t marks = words(table)[i];
            if (marks != 0) {
                words(own)[count++] = entry(i * OWNERS + part, marks & ((1u << MAX_ROWS) - 1));
            }
        }
    }
    const uint32_t count_at = ids + MAX_ROWS * 64 + (part & 3) * 4;
    words(count_at)[0] = count;
    settle(count_at);
    noc_async_write(count_at, get_noc_addr(hub_x, hub_y, counts + part * 4), 4);
    noc_async_write_barrier();  // landed before the hub counts it
    arrive();

    wait_stage(COUNTED);
    list = get_write_ptr(CB_LIST);
    if (count != 0) {
        const uint32_t to = list + words(counts)[part] * 4, shift = to & 15;
        uint32_t from = own;
        if (shift != 0) {
            from = own - 16 + shift;
            for (uint32_t i = 0; i < count; ++i) {
                words(from)[i] = words(own)[i];
            }
        }
        settle(from + (count - 1) * 4);
        noc_async_write(from, get_noc_addr(hub_x, hub_y, to), count * 4);
        noc_async_write_barrier();
    }
    arrive();
    const uint32_t total = words(counts)[parts];
    const uint32_t first = part * total / parts, last = (part + 1) * total / parts;
    noc_async_writes_flushed();
    wait_stage(LISTED);
    list += first * 4;
    return last - first;
}

// One row's run: its ids 8 part .., and on the last part the block of the tokens past the complete ones.
FORCE_INLINE uint32_t select_row(const Selection& selection, uint32_t part, uint32_t ids, uint32_t& list) {
    list = ids + ((part * ID_BYTES) & 63);
    volatile tt_l1_ptr uint32_t* own = words(list);
    if (part == parts - 1) {
        own[0] = entry(selection.complete[0], 0);
        return selection.has_tail(0);
    }
    const uint32_t selected = selection.complete[0] < TOPK ? selection.complete[0] : TOPK;
    uint32_t count = 0;
    for (; count < OWN_IDS && part * OWN_IDS + count < selected; ++count) {
        own[count] = entry(own[count], 1);
    }
    return count;
}

void kernel_main() {
    const auto ids_rows = TensorAccessor(ids_args, get_arg_val<uint32_t>(0));
    const auto position = TensorAccessor(position_args, get_arg_val<uint32_t>(1));
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(2));
    const uint32_t part = get_arg_val<uint32_t>(3);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t ids = get_write_ptr(CB_IDS), masks = get_write_ptr(CB_MASK);
    const uint32_t unit = get_write_ptr(CB_UNIT), ones = get_write_ptr(CB_ONES), landing = get_write_ptr(CB_KVROWS);
    static_assert(MEM_ZEROS_SIZE == HALF_BYTES);

    noc_async_read_set_trid(SETUP_TRID);
    noc_async_read(position.get_noc_addr(0), ids + rows * 64, 4);
    if (part < TOPK / OWN_IDS) {
        const uint32_t at = part * ID_BYTES;
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_read(ids_rows.get_noc_addr(r, at), ids + r * 64 + (at & 63), ID_BYTES);
        }
    }
    for (uint32_t done = 0; done < T16; done += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, unit + done, MEM_ZEROS_SIZE);
        noc_async_read(zeros, ones + done, MEM_ZEROS_SIZE);
        for (uint32_t i = 0; i < MAX_CHUNKS; ++i) {
            noc_async_read(zeros, masks + i * T16 + done, MEM_ZEROS_SIZE);
        }
    }
    noc_async_read_barrier_with_trid(SETUP_TRID);
    invalidate_l1_cache();
    const Selection selection(words(ids + rows * 64)[0]);

    uint32_t list;
    uint32_t blocks;
    if constexpr (rows == 1) {
        blocks = select_row(selection, part, ids, list);
    } else {
        blocks = select_union(selection, part, ids, list);
    }
    const uint32_t live = (blocks + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS;
    push_count(CB_COUNT, live);
    push_count(CB_COUNT_W, live);
    if (live == 0) {
        noc_async_read_set_trid(0);
        noc_async_full_barrier();
        return;
    }

    for (uint32_t i = 0; i < live; ++i) {
        noc_async_read_set_trid(CHUNK_TRID + i);
        for (uint32_t k = 0; k < CHUNK_BLOCKS; ++k) {
            const uint32_t at = i * CHUNK_BLOCKS + k;
            uint32_t to = landing + at * BLOCK * KV_BYTES;
            const uint32_t first = at < blocks ? (words(list)[at] & ((1u << ROW_BITS) - 1)) * BLOCK : 0;
            for (uint32_t e = 0; e < BLOCK; ++e, to += KV_BYTES) {
                if (at < blocks) {
                    noc_async_read<KV_BYTES>(cache.get_noc_addr(first + e), to, KV_BYTES);
                } else {
                    noc_async_read(zeros, to, HALF_BYTES);
                    noc_async_read(zeros, to + HALF_BYTES, HALF_BYTES);
                }
            }
        }
    }

    volatile tt_l1_ptr uint16_t* unit16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(unit);
    volatile tt_l1_ptr uint16_t* ones16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ones);
    for (uint32_t h = 0; h < HEADS; ++h) {
        for (uint32_t r = 0; r < rows; ++r) {
            unit16[element(h * MAX_ROWS + r, r)] = 0x3F80;
        }
    }
    for (uint32_t e = 0; e < CHUNK; ++e) {
        ones16[element(e, 0)] = 0x3F80;
    }
    // the masks' row e, columns 0 .. 3: 0 for the rows that select the entry
    const auto pair = [](uint32_t two) { return ((two & 1) ? 0 : MASKED) | ((two & 2) ? 0 : MASKED << 16); };
    for (uint32_t at = 0; at < live * CHUNK_BLOCKS; ++at) {
        const uint32_t word = at < blocks ? words(list)[at] : 0;
        const uint32_t block = word & ((1u << ROW_BITS) - 1), whole = word >> ROW_BITS;
        for (uint32_t e = 0; e < BLOCK; ++e) {
            const uint32_t row = (at % CHUNK_BLOCKS) * BLOCK + e;
            volatile tt_l1_ptr uint32_t* mask = words(masks + at / CHUNK_BLOCKS * T16 + element(row, 0) * 2);
            const uint32_t selected = at < blocks ? selection.token_rows(block, whole, e) : 0;
            mask[0] = pair(selected);
            mask[1] = pair(selected >> 2);
        }
    }
    invalidate_l1_cache();
    cb_reserve_back(CB_UNIT, 1);
    cb_push_back(CB_UNIT, 1);
    cb_reserve_back(CB_ONES, 1);
    cb_push_back(CB_ONES, 1);
    cb_reserve_back(CB_MASK, live);
    cb_push_back(CB_MASK, live);
    for (uint32_t i = 0; i < live; ++i) {
        noc_async_read_barrier_with_trid(CHUNK_TRID + i);
        cb_reserve_back(CB_KVROWS, KV_TILES);
        cb_push_back(CB_KVROWS, KV_TILES);
    }
    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
