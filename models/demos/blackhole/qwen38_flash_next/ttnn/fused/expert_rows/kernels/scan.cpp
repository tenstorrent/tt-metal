// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows scan core c (both data-movement RISCs): NCRISC hands compute the four K quarters of router column c and
// sends the summed logits, 32 per row, to the rows' cores: PARTS cores a row, core r PARTS + p with the p-th part of row
// r's 512 experts, NCRISC and BRISC half of it each.  Both send their top 10 to the row's first core, whose BRISC merges
// the lists and writes the row's experts, logits and largest logit into the leader's record and softmax inputs.  NCRISC
// on core 0 leads: it opens the program, builds the union once every row is in and multicasts the record (expert_rows.h)
// to the rectangle; last it writes the next pass's guess.  Compile-time args: 0 rows, 1 multicast rectangles, then
// TensorAccessorArgs guess.  Runtime args: 0 scan core index, with EXPERT_AHEAD 1-3 the region (0: none), bank
// and address of the weight BRISC reads ahead. Common runtime args: 0 started (helpers) count, 1-2 started (front) count / calls, 3-4
// started (rectangle) count / calls addresses, 5 guess page, 6.. the scan cores', the shared cores' and the rectangle's
// NoC (x, y), then the multicast rectangles over it, then the cores' shares (expert_rows.h).
#include "expert_rows.h"
#include "../../split_routed/kernels/router_select.h"

constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t rects = get_compile_time_arg_val(1), scan_first = 6, shared_first = scan_first + 2 * SCAN_CORES,
                   rect_first = shared_first + 2 * SHARED_CORES;

// a row's cores, the router columns of each, the experts of each of its RISCs, the row's lists
constexpr uint32_t PARTS = rows <= 4 ? 4 : rows <= 8 ? 2 : 1, PART_COLUMNS = SCAN_CORES / PARTS;
constexpr uint32_t HALF = EXPERTS / PARTS / 2, LISTS = 2 * PARTS;
// CB_SCRATCH: the row's lists (10 logits, 10 experts), the merged row, on the leader the guess page
constexpr uint32_t LIST_BYTES = 8 * TOP_K, ROW_AT = 8 * LIST_BYTES;
constexpr uint32_t GUESS_AT = ROW_AT + 192, VOTES_AT = GUESS_AT + GUESS_BYTES;
static_assert(GUESS_AT == EXPERT_SCRATCH, "the host sizes the buffer");
constexpr uint32_t shares_first = rect_first + 2 * RECT_CORES + 5 * rects;  // two 16-bit shares a word
#if defined(EXPERT_AHEAD)
constexpr uint32_t AHEAD_CORES = EXPERT_AHEAD;  // idle cores that read ahead: they start with the rectangle
constexpr uint32_t others_first = shares_first + RECT_CORES / 2 + 1;  // NoC (x, y) of all outside the rectangle that do
#else
constexpr uint32_t AHEAD_CORES = 0;
#endif
constexpr uint32_t ROW_BYTES = 2 * ROW_FP32;  // one row's 32 logits of a column (faces 0 and 1)

// The router's results go from core to core without waiting for acknowledgements, which would queue behind the weights
// that other cores read: an increment follows the writes before it to the same core, on the same virtual channel.

// The top 10 of this RISC's half of the core's part of a row, best first, to the row's first core.
FORCE_INLINE void send_half(uint32_t core, uint32_t half) {
    const uint32_t part = core % PARTS, list = 2 * part + half, at = get_write_ptr(CB_SCRATCH) + list * LIST_BYTES;
    const uint32_t* logits = reinterpret_cast<const uint32_t*>(get_write_ptr(CB_ROW)) + half * HALF;
    const auto load = [&](uint32_t e) -> uint32_t { return logits[e]; };
    const auto expert = [&](uint32_t e) -> uint32_t { return list * HALF + e; };
    uint32_t bits[TOP_K];
    uint16_t experts[TOP_K];
    router_select::top_k_screened<TOP_K>(load, expert, HALF, bits, experts);
    volatile tt_l1_ptr uint32_t* out = words(at);
    for (uint32_t k = 0; k < TOP_K; ++k) {
        out[k] = bits[k];
        out[TOP_K + k] = experts[k];
    }
    settle(at + LIST_BYTES - 4);
    if (part != 0) {
        noc_async_write(at, core_addr(scan_first, core - part, at), LIST_BYTES);
    }
    noc_semaphore_inc(core_addr(scan_first, core - part, get_semaphore(SEM_HALF)), 1);
}

#if defined(COMPILE_FOR_BRISC)
// Row r's lists, merged and sent to the leader.
FORCE_INLINE void merge_row(uint32_t r, uint32_t scratch) {
    noc_semaphore_wait_min(flag(SEM_HALF), LISTS);
    invalidate_l1_cache();
    const uint32_t* lists = reinterpret_cast<const uint32_t*>(scratch);
    const auto bits_of = [&](uint32_t s, uint32_t k) -> uint32_t { return lists[s * 2 * TOP_K + k]; };
    const auto expert_of = [&](uint32_t s, uint32_t k) -> uint32_t { return lists[s * 2 * TOP_K + TOP_K + k]; };
    uint32_t bits[TOP_K];
    uint16_t experts[TOP_K];
    if constexpr (LISTS == 8) {
        router_select::merge_ranked8<TOP_K>(bits_of, expert_of, bits, experts);
    } else {
        router_select::merge_ranked<TOP_K, LISTS>(bits_of, expert_of, bits, experts);
    }
    const uint32_t at = scratch + ROW_AT;
    volatile tt_l1_ptr uint32_t* out = words(at);
    for (uint32_t k = 0; k < TOP_K; ++k) {
        out[k] = experts[k];
        out[16 + k] = bits[k];
        out[32 + k] = bits[0];
    }
    settle(at + (32 + TOP_K - 1) * 4);
    noc_async_write(at, core_addr(scan_first, 0, get_write_ptr(CB_REC) + (REC_IDS + r * REC_STRIDE) * 4), TOP_K * 4);
    noc_async_write(at + 64, core_addr(scan_first, 0, get_write_ptr(CB_TOP) + r * ROW_FP32), TOP_K * 4);
    noc_async_write(at + 128, core_addr(scan_first, 0, get_write_ptr(CB_SHIFT) + r * ROW_FP32), TOP_K * 4);
    noc_semaphore_inc(core_addr(scan_first, 0, get_semaphore(SEM_ROWS)), 1);
}
#else
// Words [first, last) at `from` to the record's.
FORCE_INLINE void cast_record(uint32_t from, uint32_t first, uint32_t last) {
    settle(from + (last - first - 1) * 4);
    cast_to(
        rect_first + 2 * RECT_CORES, rects, from, get_write_ptr(CB_REC) + first * 4, (last - first) * 4);
}
#if defined(EXPERT_AHEAD)
FORCE_INLINE void cast_flag(uint32_t semaphore) {
    *flag(semaphore) = 1;
    settle(get_semaphore(semaphore));
    cast_to(rect_first + 2 * RECT_CORES, rects, get_semaphore(semaphore), get_semaphore(semaphore), 4);
}
#endif

FORCE_INLINE uint64_t guess_page() {
    constexpr auto args = TensorAccessorArgs<2>();
    return TensorAccessor(args, get_common_arg_val<uint32_t>(5)).get_noc_addr(0);
}

// Before any core may write here: the guess, and the columns beside the logits that the softmax reads (exp of -1e30 is 0).
FORCE_INLINE void lead_prepare() {
    noc_async_read(guess_page(), get_write_ptr(CB_SCRATCH) + GUESS_AT, PAGE_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* top = words(get_write_ptr(CB_TOP));
    volatile tt_l1_ptr uint32_t* shift = words(get_write_ptr(CB_SHIFT));
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = TOP_K; c < 16; ++c) {
            const uint32_t at = router_select::face_offset(r, c);
            top[at] = PADDING;
            shift[at] = 0;
        }
    }
    settle(get_write_ptr(CB_SHIFT) + router_select::face_offset(rows - 1, 15) * 4);
}

// The active cores' landing slots.
FORCE_INLINE void lead_slots(uint32_t* rec, uint32_t units) {
    const auto share = [](uint32_t i) {
        return get_common_arg_val<uint32_t>(shares_first + i / 2) >> (i % 2 * 16) & 0xFFFF;
    };
    uint32_t slot = 0, first = 0;
    for (uint32_t i = 0; i < RECT_CORES; ++i) {
        rec[REC_SLOT + i] = slot;
        const uint32_t next = unit_at(share(i + 1) & ~HOLDS_GUESS, units);
        slot += next != first || share(i) & HOLDS_GUESS;
        first = next;
    }
    rec[REC_SLOT + RECT_CORES] = slot;
}

// The next pass's guess: the experts with the most votes, distinct ones.  Every selecting row gives VOTE, and a quarter
// of an expert's votes lapses each pass.
FORCE_INLINE void lead_guess(const uint32_t* rec, uint32_t scratch, uint64_t page) {
    constexpr uint32_t VOTE = rows > 8 ? 2 : 4, MOST = 160;
    uint8_t* votes = reinterpret_cast<uint8_t*>(scratch + VOTES_AT);
    uint8_t given[EXPERTS] = {};
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < TOP_K; ++k) {
            given[rec[REC_IDS + r * REC_STRIDE + k]] += VOTE;
        }
    }
    uint16_t holders[MOST] = {};
    for (uint32_t e = 0; e < EXPERTS; ++e) {
        const uint32_t old = votes[e], now = old - (old + 3) / 4 + given[e];
        votes[e] = now;
        ++holders[now];
    }
    choose<MOST>(votes, holders, reinterpret_cast<uint32_t*>(scratch + GUESS_AT));
    fence();
    settle(scratch + GUESS_AT + (GUESSES - 1) * 4);
    noc_async_write(scratch + GUESS_AT, page, PAGE_BYTES);
    noc_async_write_barrier();
}

FORCE_INLINE void lead_record() {
    noc_semaphore_wait_min(flag(SEM_ROWS), rows);
    invalidate_l1_cache();
    cb_push_back(CB_TOP, 1);
    cb_push_back(CB_SHIFT, 1);
    uint32_t* rec = reinterpret_cast<uint32_t*>(get_write_ptr(CB_REC));
    uint32_t* guess = reinterpret_cast<uint32_t*>(get_write_ptr(CB_SCRATCH) + GUESS_AT);  // lead_prepare read it
    uint32_t bitmap[SCAN_CORES] = {};
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < TOP_K; ++k) {
            const uint32_t e = rec[REC_IDS + r * REC_STRIDE + k];
            bitmap[e >> 5] |= 1u << (e & 31);
        }
    }
    for (uint32_t g = 0; g < GUESSES; ++g) {  // the guess cores have these
        bitmap[guess[g] >> 5] &= ~(1u << (guess[g] & 31));
    }
    // the lowest set bit's position by a de Bruijn multiply (no count-trailing-zeros instruction)
    constexpr uint8_t de_bruijn[32] = {0,  1,  28, 2,  29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4,  8,
                                       31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6,  11, 5,  10, 9};
    uint32_t count = 0;
    for (uint32_t w = 0; w < SCAN_CORES; ++w) {
        for (uint32_t word = bitmap[w]; word != 0; word &= word - 1) {
            rec[REC_UNION + count++] = 32 * w + de_bruijn[((word & (0u - word)) * 0x077CB531u) >> 27];
        }
    }
    rec[REC_COUNT] = count + 1;
    fence();
    const fused_started::Started rectangle{get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4)};
    rectangle.begin_and_wait(RECT_CORES + AHEAD_CORES);
    const uint32_t record = get_write_ptr(CB_REC);
    cast_record(record, 0, REC_COUNT + 1);
    for (uint32_t j = 0; j < SHARED_CORES; ++j) {
        noc_semaphore_inc(core_addr(shared_first, j, get_semaphore(SEM_ROUTE)), 1);
    }
    cb_wait_front(CB_WTS, 1);
    const uint32_t weights = get_read_ptr(CB_WTS);  // face 0: a row's weights in 16 words
    words(weights)[rows * REC_WEIGHT_STRIDE] = 1;
    cast_record(weights, REC_WEIGHTS, rec_weighed(rows) + 1);
    lead_slots(rec, count * INTER_TILES);
    rec[REC_SLOTTED] = 1;
    fence();
    cast_record(record + REC_SLOT * 4, REC_SLOT, REC_SLOTTED + 1);
    lead_guess(rec, get_write_ptr(CB_SCRATCH), guess_page());
}
#endif

void kernel_main() {
    const uint32_t column = get_arg_val<uint32_t>(0);
#if defined(COMPILE_FOR_NCRISC)
    const bool leader = column == 0;
    if (leader) {
        lead_prepare();
    }
    for (uint32_t q = 0; q < K_QUARTERS; ++q) {
        const uint32_t h = column + SCAN_CORES * q;
        noc_semaphore_inc(core_addr(rect_first, h / 8 * RECT_X + h % 8, get_common_arg_val<uint32_t>(0)), 1);
    }
    noc_semaphore_inc(core_addr(scan_first, 0, get_common_arg_val<uint32_t>(1)), 1);
    if (leader) {
        const fused_started::Started front{get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2)};
        front.begin_and_wait(SCAN_CORES + SHARED_CORES);
        for (uint32_t c = 0; c < SCAN_CORES; ++c) {
            noc_semaphore_inc(core_addr(scan_first, c, get_semaphore(SEM_OPEN)), 1);
        }
    }
    noc_semaphore_wait_min(flag(SEM_PARTIALS), K_QUARTERS);
    cb_push_back(CB_KSUM, K_QUARTERS);
    if (leader) {
        for (uint32_t j = 0; j < SHARED_CORES; ++j) {
            noc_semaphore_inc(core_addr(shared_first, j, get_semaphore(SEM_SHARED)), 1);
        }
    }
    cb_wait_front(CB_LOG, 1);
    noc_semaphore_wait_min(flag(SEM_OPEN), 1);  // every scan core has started
    const uint32_t logits = get_read_ptr(CB_LOG), part = column / PART_COLUMNS;
    const uint32_t into = get_write_ptr(CB_ROW) + column % PART_COLUMNS * ROW_BYTES;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t to = r * PARTS + part;
        noc_async_write(logits + r * ROW_FP32, core_addr(scan_first, to, into), ROW_FP32);
        noc_async_write(logits + FACE_FP32 + r * ROW_FP32, core_addr(scan_first, to, into + ROW_FP32), ROW_FP32);
        noc_semaphore_inc(core_addr(scan_first, to, get_semaphore(SEM_LOGITS)), 1);
    }
    if (column < rows * PARTS) {
        noc_semaphore_wait_min(flag(SEM_LOGITS), PART_COLUMNS);
        invalidate_l1_cache();
        *flag(SEM_GO) = 1;
        send_half(column, 0);
    }
    if (leader) {
        lead_record();
#if defined(EXPERT_AHEAD)
        noc_semaphore_wait_min(flag(SEM_READ), AHEAD_AFTER);
        cast_flag(SEM_AHEAD);
        for (uint32_t k = 0; k < AHEAD_OTHERS; ++k) {
            noc_semaphore_inc(core_addr(others_first, k, get_semaphore(SEM_AHEAD)), 1);
        }
        noc_semaphore_wait_min(flag(SEM_READ), RECT_CORES);
#endif
    }
#else
#if defined(EXPERT_AHEAD)
    start_ahead(1);
#endif
    if (column < rows * PARTS) {
        noc_semaphore_wait_min(flag(SEM_GO), 1);
        invalidate_l1_cache();
        send_half(column, 1);
        if (column % PARTS == 0) {
            merge_row(column / PARTS, get_write_ptr(CB_SCRATCH));
        }
    }
#if defined(EXPERT_AHEAD)
    read_ahead(1);
#endif
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
