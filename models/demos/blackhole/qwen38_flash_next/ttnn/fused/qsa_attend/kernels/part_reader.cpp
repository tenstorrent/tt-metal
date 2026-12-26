// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend part reader (NCRISC): the ones tile, the six query rows, this part's selection entries and their KV rows
// (zeros and a -inf mask column for masked entries), then the m* tile once the max core cast it.
// Selection: `select` 0 reads the entries from the sparse index row; 1 builds them as selection_row does,
// entry e = ((ids[e >> 2] << 2) + offsets[e]) & keep[e] | fill[e] below 2048 and (sentinel[e - 2048] & keep[e]) |
// fill[e] after, from the top-k block ids, the shared offsets row, the sentinel row and the position's keep / fill
// rows. Compile-time args: 0 chunks, 1 parts per row of the rectangle, 2 rectangle x0, 3 rectangle y0, 4 KV cache rows,
//   5 selection entries, 6 select, 7 blocks (select 2), 8 score slice per part (select 2), 9..
//   TensorAccessorArgs(query), (kv cache), then (selection) or (ids | block scores), (offsets), (sentinel), (keep),
//   (fill).
// `select` 2: as 1, but the ids come from the in-program top-512 of the block scores (select_topk.h) in CB_LIST.
// Common runtime args: 0 query address, 1 kv cache address, 2.. the selection's address or the five rows' addresses,
//   then (select 2) the max core's NoC (x, y).

#include "api/dataflow/dataflow_api.h"
#include "../../halfprog/kernels/halfprog.h"
#include "qsa_attend.h"
#include "stamps.h"
#include "select_topk.h"
#include "common_rect.h"

using namespace qsa_attend;

constexpr uint32_t chunks = get_compile_time_arg_val(0);
constexpr bool noc_fill = get_named_compile_time_arg_val("noc_fill") != 0;
constexpr uint32_t parts_x = get_compile_time_arg_val(1);
constexpr uint32_t x0 = get_compile_time_arg_val(2);
constexpr uint32_t y0 = get_compile_time_arg_val(3);
constexpr uint32_t cache_rows = get_compile_time_arg_val(4);
constexpr uint32_t entries = get_compile_time_arg_val(5);
constexpr uint32_t select = get_compile_time_arg_val(6);
constexpr uint32_t blocks = get_compile_time_arg_val(7);
constexpr uint32_t score_slice = get_compile_time_arg_val(8);
constexpr uint32_t expanded = 2048;
constexpr uint32_t part_entries = chunks * 32;

// The part's selection entries into `idx` (select 0 / 1 / 2, see the header); a template, so the forms not built
// are not instantiated (their accessor arguments do not exist).
template <uint32_t sel, uint32_t unused, uint32_t a2_offset>
FORCE_INLINE void read_selection(uint32_t part, uint32_t first, uint32_t valid, uint32_t idx) {
    constexpr auto a2_args = TensorAccessorArgs<a2_offset>();
    if constexpr (sel == 0) {
        const auto selection = TensorAccessor(a2_args, get_common_arg_val<uint32_t>(2));
        if (valid != 0) {
            noc_async_read(selection.get_noc_addr(0, first * 4), idx, valid * 4);
        }
    } else {
        constexpr auto offsets_args = TensorAccessorArgs<a2_args.next_compile_time_args_offset()>();
        constexpr auto sentinel_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
        constexpr auto keep_args = TensorAccessorArgs<sentinel_args.next_compile_time_args_offset()>();
        constexpr auto fill_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
        const auto a2 = TensorAccessor(a2_args, get_common_arg_val<uint32_t>(2));
        const auto offsets = TensorAccessor(offsets_args, get_common_arg_val<uint32_t>(3));
        const auto sentinel = TensorAccessor(sentinel_args, get_common_arg_val<uint32_t>(4));
        const auto keep = TensorAccessor(keep_args, get_common_arg_val<uint32_t>(5));
        const auto fill = TensorAccessor(fill_args, get_common_arg_val<uint32_t>(6));
        // the part's rows at 64 B aligned offsets of CB_SEL: ids (16 words), offsets, keep, fill, sentinel (64 each)
        const uint32_t sel_l1 = get_write_ptr(CB_SEL);
        const uint32_t ids_l1 = sel_l1, offsets_l1 = sel_l1 + 64, keep_l1 = sel_l1 + 320, fill_l1 = sel_l1 + 576,
                       sentinel_l1 = sel_l1 + 832;
        const uint32_t expanded_valid = first >= expanded ? 0 : (expanded - first < valid ? expanded - first : valid);
        uint32_t id_src = ids_l1;
        if constexpr (sel == 2) {
            // the top-512 of the block scores, every part a selector (select_topk.h); ids land in CB_LIST
            const uint32_t score_first = part * score_slice;
            const uint32_t count =
                score_first >= blocks ? 0 : (blocks - score_first < score_slice ? blocks - score_first : score_slice);
            const uint32_t scores = get_write_ptr(CB_SCORES);
            if (count != 0) {
                noc_async_read(a2.get_noc_addr(0, score_first * 2), scores, ((count * 2 + 63) / 64) * 64);
                noc_async_read_barrier();
            }
            halfprog::Flag(SEM_READY).wait(1);  // the writer's READY wait passed
            select_part(
                scores,
                count,
                score_first,
                part,
                get_write_ptr(CB_SEL),
                get_common_arg_val<uint32_t>(7),
                get_common_arg_val<uint32_t>(8));
            id_src = get_write_ptr(CB_LIST) + (first >> 2) * 4;
        } else if (expanded_valid != 0) {
            noc_async_read(a2.get_noc_addr(0, (first >> 2) * 4), ids_l1, ((expanded_valid + 3) >> 2) * 4);
        }
        if (expanded_valid != 0) {
            noc_async_read(offsets.get_noc_addr(0, first * 4), offsets_l1, expanded_valid * 4);
        }
        if (valid != 0) {
            noc_async_read(keep.get_noc_addr(0, first * 4), keep_l1, valid * 4);
            noc_async_read(fill.get_noc_addr(0, first * 4), fill_l1, valid * 4);
        }
        if (first + valid > expanded) {
            noc_async_read(sentinel.get_noc_addr(0, 0), sentinel_l1, (entries - expanded) * 4);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* id_w = halfprog::word(id_src);
        const volatile tt_l1_ptr uint32_t* off_w = halfprog::word(offsets_l1);
        const volatile tt_l1_ptr uint32_t* keep_w = halfprog::word(keep_l1);
        const volatile tt_l1_ptr uint32_t* fill_w = halfprog::word(fill_l1);
        const volatile tt_l1_ptr uint32_t* sentinel_w = halfprog::word(sentinel_l1);
        volatile tt_l1_ptr uint32_t* out_w = halfprog::word(idx);
        for (uint32_t e = 0; e < valid; ++e) {
            const uint32_t column = first + e;
            const uint32_t value = column < expanded ? (id_w[e >> 2] << 2) + off_w[e] : sentinel_w[column - expanded];
            out_w[e] = (value & keep_w[e]) | fill_w[e];
        }
    }
}

void kernel_main() {
    StageStamps st(0);
    st.mark();
    const uint32_t part = (get_absolute_logical_y() - y0) * parts_x + (get_absolute_logical_x() - x0);
    constexpr auto query_args = TensorAccessorArgs<9>();
    constexpr auto kv_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    const auto query = TensorAccessor(query_args, get_common_arg_val<uint32_t>(0));
    const auto kv = TensorAccessor(kv_args, get_common_arg_val<uint32_t>(1));

    // this part's entries: one 64 B aligned read from the selection row
    const uint32_t first = part * part_entries;
    const uint32_t valid = first >= entries ? 0 : (entries - first < part_entries ? entries - first : part_entries);
    const uint32_t idx = get_write_ptr(CB_IDX);
    read_selection<select, 0, kv_args.next_compile_time_args_offset()>(part, first, valid, idx);
    noc_async_read_barrier();
    invalidate_l1_cache();
    st.mark();  // selection entries built

    // this part's valid entries: 0 makes it an empty part (no reads, no compute, no output; CB_FLAG tells the
    // compute and the writer)
    const volatile tt_l1_ptr uint32_t* ids = halfprog::word(idx);
    uint32_t live = 0;
    for (uint32_t e = 0; e < valid; ++e) {
        live += ids[e] < cache_rows;
    }
    cb_reserve_back(CB_FLAG, 1);
    cb_reserve_back(CB_FLAGW, 1);
    *halfprog::word(get_write_ptr(CB_FLAG)) = live;
    *halfprog::word(get_write_ptr(CB_FLAGW)) = live;
    cb_push_back(CB_FLAG, 1);
    cb_push_back(CB_FLAGW, 1);
    if (live == 0) {
        st.flush();
        noc_quiesce();
        return;
    }

    // the six local heads' query rows (rows 6-31 of the tilize block are never read back)
    cb_reserve_back(CB_QROWS, ROW_TILES);
    const uint32_t qrows = get_write_ptr(CB_QROWS);
    for (uint32_t h = 0; h < HEADS; ++h) {
        noc_async_read(query.get_noc_addr(h, 0), qrows + h * ROW_BYTES, ROW_BYTES);
    }

    cb_reserve_back(CB_ONES, 1);
    volatile tt_l1_ptr uint32_t* ones = halfprog::word(get_write_ptr(CB_ONES));
    const uint32_t zero = get_write_ptr(CB_ZERO);
    if constexpr (noc_fill) {
        // the zero row from the core's zero region, the ones tile as one 512 B store run copied three times
        for (uint32_t done = 0; done < ROW_BYTES; done += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zero + done, MEM_ZEROS_SIZE);
        }
        for (uint32_t w = 0; w < MEM_ZEROS_SIZE / 4; ++w) {
            ones[w] = 0x3F803F80u;
        }
        // the stores reach L1 before the NoC reads them: the fence drains the store queue and drops the L0 lines, the
        // load of the last store's address then goes to L1 behind the stores, and the copies' source depends on it
        invalidate_l1_cache();
        uint32_t last = ones[MEM_ZEROS_SIZE / 4 - 1];
        asm volatile("" : "+r"(last));
        const uint32_t source = get_write_ptr(CB_ONES) + (last - 0x3F803F80u);
        for (uint32_t done = MEM_ZEROS_SIZE; done < TILE_BF16; done += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(source), get_write_ptr(CB_ONES) + done, MEM_ZEROS_SIZE);
        }
    } else {
        for (uint32_t w = 0; w < TILE_BF16 / 4; ++w) {
            ones[w] = 0x3F803F80u;
        }
        halfprog::zero_l1(zero, ROW_BYTES);
    }
    noc_async_read_barrier();
    st.mark();  // query rows landed
    cb_push_back(CB_QROWS, ROW_TILES);
    cb_push_back(CB_ONES, 1);

    cb_reserve_back(CB_KVROWS, chunks * ROW_TILES);
    cb_reserve_back(CB_MASK, chunks);
    const uint32_t rows = get_write_ptr(CB_KVROWS);
    const uint32_t masks = get_write_ptr(CB_MASK);
    if constexpr (noc_fill) {
        for (uint32_t done = 0; done < chunks * TILE_BF16; done += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), masks + done, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();  // the masks are zero before the masked columns are set
    } else {
        halfprog::zero_l1(masks, chunks * TILE_BF16);
    }
    volatile tt_l1_ptr uint16_t* mask = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(masks);
    for (uint32_t e = 0; e < part_entries; ++e) {
        const uint32_t id = e < valid ? ids[e] : MASKED;
        const uint32_t dst = rows + e * ROW_BYTES;
        if (id < cache_rows) {
            noc_async_read(kv.get_noc_addr(id, 0), dst, ROW_BYTES);
        } else {
            noc_async_read(get_noc_addr(zero), dst, ROW_BYTES);
            const uint32_t chunk = e >> 5, column = e & 31;
            for (uint32_t h = 0; h < HEADS; ++h) {
                mask[chunk * (TILE_BF16 / 2) + tile_index(h, column)] = BF16_NEG_INF;
            }
        }
    }
    noc_async_read_barrier();
    st.mark();  // KV rows landed
    cb_push_back(CB_KVROWS, chunks * ROW_TILES);
    cb_push_back(CB_MASK, chunks);

    // the m* tile lands in CB_MSTAR by the max core's multicast
    cb_reserve_back(CB_MSTAR, 1);
    halfprog::Flag(SEM_MSTAR).wait(1);
    st.mark();  // m* landed
    cb_push_back(CB_MSTAR, 1);
    st.flush();
    noc_quiesce();
}
