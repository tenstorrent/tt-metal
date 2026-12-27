// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows rectangle core, writer (BRISC): the hidden rows, the row weights and
// down tiles of this core's experts, its partial tiles to the reducers and, as reducer, the landed tiles and the output
// column.  Compile-time args: 0 rows, 1 outputs (bit 0 the tile row, bit 1 the packed rows), 2 down bank rows per
// expert, then TensorAccessorArgs hidden, output,
//   packed, guess.
// Common runtime args: 0 hidden, 1 output, 2 packed addresses, 3 started (rectangle) count, 4 down weight
//   address, 5 guess page, 6.. the scan cores' NoC (x, y), then the rectangle's. Runtime args: expert_rows.h.
#include "expert_rows.h"

constexpr uint32_t rows = get_compile_time_arg_val(0);
static_assert(get_compile_time_arg_val(2) == DOWN_CHUNKS * DOWN_PAIR, "the split weight layout of eight banks");

// The score tile of one expert: row r = row r's softmax weight for it, 0 when the row did not select it.
FORCE_INLINE void push_scores(volatile tt_l1_ptr uint32_t* rec, uint32_t expert) {
    cb_reserve_back(CB_SCORE, 1);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t* ids = const_cast<const uint32_t*>(rec + REC_IDS + r * REC_STRIDE);
        const uint32_t* weights = const_cast<const uint32_t*>(rec + REC_WEIGHTS + r * REC_WEIGHT_STRIDE);
        uint32_t weight = 0;
        for (uint32_t k = 0; k < TOP_K; ++k) {
            if (ids[k] == expert) {
                weight = weights[k];
                break;
            }
        }
        fill_row(get_write_ptr(CB_SCORE), r, bf16_rne(weight));
    }
    fence();
    cb_push_back(CB_SCORE, 1);
}

// K tiles j0 .. j0 + width - 1 of the expert's 80 down columns, chunk by chunk.
FORCE_INLINE void stream_down(uint32_t address, uint32_t expert, uint32_t j0, uint32_t width) {
    cb_reserve_back(CB_WD, DOWN_CHUNKS * DOWN_CHUNK);  // the buffer once per expert: a chunk's place is fixed
    const uint32_t base = get_write_ptr(CB_WD);
    for (uint32_t c = 0; c < DOWN_CHUNKS; ++c) {
        noc_async_read_set_trid(1 + c);
        read_down(address, expert, j0, width, c, base);
    }
    for (uint32_t c = 0; c < DOWN_CHUNKS; ++c) {
        noc_async_read_barrier_with_trid(1 + c);
        cb_push_back(CB_WD, DOWN_CHUNK);
    }
    noc_async_read_set_trid(0);
}

void kernel_main() {
    constexpr bool tile_out = get_compile_time_arg_val(1) & 1, packed_out = get_compile_time_arg_val(1) & 2;
    constexpr auto hidden_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    constexpr auto packed_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto guess_args = TensorAccessorArgs<packed_args.next_compile_time_args_offset()>();
    constexpr uint32_t scan_first = 6, rect_first = scan_first + 2 * SCAN_CORES;
    const uint32_t x = get_absolute_logical_x(), y = get_absolute_logical_y(), core = y * RECT_X + x;
    const uint32_t land = get_write_ptr(CB_LAND);
    const auto hidden = TensorAccessor(hidden_args, get_common_arg_val<uint32_t>(0));

    uint32_t guess = 0;
    const uint32_t guess_units = get_arg_val<uint32_t>(ARG_UNITS);
    const bool loaded = get_arg_val<uint32_t>(ARG_LOADED);
    if (guess_units != 0) {  // before the leader can learn that this core runs and rewrite the page
        const uint32_t page = get_write_ptr(CB_GUESS);
        const auto guesses = TensorAccessor(guess_args, get_common_arg_val<uint32_t>(5));
        noc_async_read(guesses.get_noc_addr(0), page, GUESS_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        guess = words(page)[get_arg_val<uint32_t>(ARG_ENTRY)];
    }

    cb_reserve_back(CB_X, K_TILES);
    const uint32_t x_l1 = get_write_ptr(CB_X);
    const uint32_t quarter = (8 * y + x) / SCAN_CORES;
    if constexpr (staged) {  // the rows are there
        cb_push_back(CB_X, K_TILES);
    } else if (x < 8) {  // the router quarter first (pushed as the first 20 pages; compute reads the tiles at their
                         // places)
        read_hidden(hidden, rows, x_l1, quarter * RUN_TILES, RUN_TILES, core);
    } else {
        read_hidden(hidden, rows, x_l1, 0, K_TILES, core);
    }
    // meanwhile clear the marks of the landing slots (a previous program's stay in L1) and tell the leader this core
    // runs
    for (uint32_t s = 0; s < SHARED_CORES + RECT_CORES; ++s) {
        words(land + s * SLOT + TILE_BF16)[0] = 0;
    }
    volatile tt_l1_ptr uint32_t* rec = words(get_write_ptr(CB_REC));
    rec[REC_COUNT] = rec[rec_weighed(rows)] = rec[REC_SLOTTED] = 0;
    settle(land + (SHARED_CORES + RECT_CORES - 1) * SLOT + TILE_BF16);
    settle(get_write_ptr(CB_REC) + REC_SLOTTED * 4);
    *flag(SEM_ROUTE) = 1;  // the reader may look at them
    noc_semaphore_inc(core_addr(scan_first, 0, get_common_arg_val<uint32_t>(3)), 1);
    Partials partials;
    partials.prepare(rect_first);
    noc_async_read_barrier();
    if constexpr (staged) {
    } else if (x < 8) {
        cb_push_back(CB_X, RUN_TILES);
        // the other quarters after this core's router product: the last helpers' quarters come first
        noc_semaphore_wait_min(flag(SEM_REST), 1);
        read_hidden(hidden, rows, x_l1, 0, quarter * RUN_TILES, core);
        read_hidden(hidden, rows, x_l1, (quarter + 1) * RUN_TILES, K_TILES - (quarter + 1) * RUN_TILES, core);
        noc_async_read_barrier();
        cb_push_back(CB_X, K_TILES - RUN_TILES);
    } else {
        cb_push_back(CB_X, K_TILES);
    }
    if (loaded) {
        cb_reserve_back(CB_WD, DOWN_CHUNKS * DOWN_CHUNK);
        cb_push_back(CB_WD, DOWN_CHUNKS * DOWN_CHUNK);
    } else if (guess_units != 0) {
        *flag(SEM_GUESS) = guess + 1;
        stream_down(get_common_arg_val<uint32_t>(4), guess, get_arg_val<uint32_t>(ARG_FIRST), guess_units);
    }

    const uint32_t units = (marked(rec + REC_COUNT) - 1) * INTER_TILES,
                   first = unit_at(get_arg_val<uint32_t>(ARG_SHARE), units);
    const uint32_t last = unit_at(get_arg_val<uint32_t>(ARG_SHARE + 1), units);
    cb_reserve_back(CB_CTL, 1);
    words(get_write_ptr(CB_CTL))[0] = first;
    words(get_write_ptr(CB_CTL))[1] = last;
    fence();
    cb_push_back(CB_CTL, 1);
    if (last != first || guess_units != 0) {
        const auto each_expert = [&](auto&& f) {
            for (uint32_t u = first; u < last;) {
                const uint32_t j0 = u % INTER_TILES, width = piece_at(u, last);
                f(rec[REC_UNION + u / INTER_TILES], j0, width);
                u += width;
            }
        };
        marked(rec + rec_weighed(rows));
        if (guess_units != 0) {
            push_scores(rec, guess);
        }
        each_expert([&](uint32_t expert, uint32_t, uint32_t) { push_scores(rec, expert); });
        // compute needs an expert's down tiles after its gate/up chunks: asked for together, they hold those up
        uint32_t before = 0;
        each_expert([&](uint32_t expert, uint32_t j0, uint32_t width) {
            noc_semaphore_wait_min(flag(SEM_LANDED), before + 1);
            before += width;
            stream_down(get_common_arg_val<uint32_t>(4), expert, j0, width);
        });
#if defined(EXPERT_AHEAD)
        noc_semaphore_inc(core_addr(scan_first, 0, get_semaphore(SEM_READ)), 1);
#endif
        cb_wait_front(CB_DONE, 1);  // the partial tiles are back at the buffer's base
        marked(rec + REC_SLOTTED);
        const uint32_t part = get_read_ptr(CB_PART), to = land + (SHARED_CORES + rec[REC_SLOT + core]) * SLOT;
        for (uint32_t c = 0; c < DOWN_CHUNKS; ++c) {  // compute announces each chunk that has every expert's part
            cb_wait_front(CB_DONE, c + 1);
            partials.send(part, c * DOWN_COLUMNS, DOWN_COLUMNS, core % DOWN_COLUMNS, to);
        }
    }
#if defined(EXPERT_AHEAD)
    else {
        noc_semaphore_inc(core_addr(scan_first, 0, get_semaphore(SEM_READ)), 1);
    }
#endif

    // reducer: the senders' tiles in slot order
    marked(rec + REC_SLOTTED);
    const uint32_t senders = SHARED_CORES + rec[REC_SLOT + RECT_CORES];
    cb_reserve_back(CB_CTL, 1);
    words(get_write_ptr(CB_CTL))[0] = senders;
    fence();
    cb_push_back(CB_CTL, 1);
    for (uint32_t s = 0; s < senders; ++s) {
        volatile tt_l1_ptr uint32_t* mark = words(land + s * SLOT + TILE_BF16);
        do {
            invalidate_l1_cache();
        } while (*mark != MARK);
        cb_push_back(CB_LAND, 1);
    }
#if defined(EXPERT_AHEAD)
    stop_ahead();
#endif
    cb_wait_front(CB_OUT, 1);
    const uint32_t tile = get_read_ptr(CB_OUT);
    if constexpr (tile_out) {
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1));
        if constexpr (TILE_ROWS == 16) {
            noc_async_write(tile, out.get_noc_addr(core), 2 * FACE_BF16);
        } else {
            noc_async_write(tile, out.get_noc_addr(core), FACE_BF16);
            noc_async_write(tile + FACE_BF16, out.get_noc_addr(core, PAGE_FACE_BF16), FACE_BF16);
        }
    }
    if constexpr (packed_out) {
        // row_ccl.h's packed row: slice core / 20's page, the rows of face 0 then of face 1 per tile
        constexpr uint32_t slice = 20, piece = (rows * ROW_BF16 + 63) / 64 * 64;
        const auto packed = TensorAccessor(packed_args, get_common_arg_val<uint32_t>(2));
        const uint32_t at = (core % slice) * 2 * piece;
        noc_async_write(tile, packed.get_noc_addr(core / slice, at), rows * ROW_BF16);
        noc_async_write(tile + FACE_BF16, packed.get_noc_addr(core / slice, at + piece), rows * ROW_BF16);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
