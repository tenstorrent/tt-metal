// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Router phase: the scan cores' top-10 lists and the leader's merge of them, on L1 addresses only, so that a scan
// core's data-movement and compute RISCs run them alike (router_phase.h has the roles).

#pragma once

#include <cstdint>

#include "internal/tt-1xx/cache.h"
#include "router_select.h"

namespace router_phase {

constexpr uint32_t TOP_K = 10;
constexpr uint32_t ROWS_MAX = 8;
constexpr uint32_t K_QUARTERS = 4;
constexpr uint32_t K_TILES = 20;            // per helper: 80 hidden tiles / 4 quarters
constexpr uint32_t COLUMNS = 16;            // 512 experts / 32
constexpr uint32_t EXPERT_WORDS = COLUMNS;  // one bit per expert
constexpr uint32_t COLS_PER_SCAN = 2;
constexpr uint32_t SCAN_CORES = 8;
constexpr uint32_t PARTIALS = COLS_PER_SCAN * K_QUARTERS;   // partial sets per scan core (each helper: all rows, +1)
constexpr uint32_t LIST_WORDS = 2 * TOP_K;                  // one row's list: 10 value bits, then 10 experts
constexpr uint32_t SLOT_WORDS = ROWS_MAX * LIST_WORDS + 4;  // a cb_cand slot: the rows' lists, the flag word, pad
constexpr uint32_t LIST_FLAG = 0xA5A50000u;                 // flag word = LIST_FLAG | slot
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t FP32_FACE = 1024;
constexpr uint32_t ROW_HALF = 64;  // 16 fp32 values: one row of one face
constexpr uint32_t UNION_MAX = ROWS_MAX * TOP_K;
constexpr uint32_t REC_UNION_COUNT = 0, REC_UNION = 1, REC_ROWS = REC_UNION + UNION_MAX, REC_ROW_WORDS = 2 * TOP_K;
constexpr uint32_t REC_BYTES = ((REC_ROWS + ROWS_MAX * REC_ROW_WORDS) * 4 + 15) / 16 * 16;  // 976
constexpr uint32_t PADDING = 0xF149F2CAu;  // -1e30f: exp 0 in the softmax
// split scan (program semaphores, local flags of a scan core): the reader's logits landed / the writer's lists are in
constexpr uint32_t SEM_SCAN_OPEN = 12, SEM_SCAN_DONE = 13;
static_assert(REC_BYTES <= 1024, "the record fits its 1 KB CB page");
static_assert((SLOT_WORDS * 4) % 16 == 0, "cb_cand slots keep the NoC's 16-byte L1 alignment");

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// scan core, row split: rows r0..r1-1's top-10 of both logit columns (row 0 of compute's fp32 tiles 2r and 2r + 1 at
// `logits`, experts first_expert + e) into bits / experts [row * TOP_K + k], the order of scan_top; the caller has
// waited for the logits and invalidated the cache
template <bool plain_loads = false, bool unrolled = false>
inline void scan_rows(
    uint32_t logits, uint32_t first_expert, uint32_t* bits, uint16_t* experts, uint32_t r0, uint32_t r1) {
    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t base = logits + COLS_PER_SCAN * r * FP32_TILE;
        const auto load = [&](uint32_t e) -> uint32_t {
            const uint32_t at = (e >> 5) * (FP32_TILE / 4) + router_select::face_offset(0, e & 31);
            if constexpr (plain_loads) {
                return reinterpret_cast<const uint32_t*>(base)[at];
            } else {
                return words(base)[at];
            }
        };
        const auto expert = [&](uint32_t e) -> uint32_t { return first_expert + e; };
        if constexpr (unrolled) {
            router_select::top_k_unrolled<TOP_K>(
                load, expert, COLS_PER_SCAN * 32, bits + r * TOP_K, experts + r * TOP_K);
        } else {
            router_select::top_k<TOP_K>(load, expert, COLS_PER_SCAN * 32, bits + r * TOP_K, experts + r * TOP_K);
        }
    }
}

// rows r0..r1-1's lists (at L1 `lists`, row r at r * LIST_WORDS words) into bits / experts
inline void load_lists(uint32_t lists, uint32_t* bits, uint16_t* experts, uint32_t r0, uint32_t r1) {
    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t list = lists + r * LIST_WORDS * 4;
        for (uint32_t k = 0; k < TOP_K; ++k) {
            bits[r * TOP_K + k] = words(list)[k];
            experts[r * TOP_K + k] = static_cast<uint16_t>(words(list)[TOP_K + k]);
        }
    }
}

inline void store_list(uint32_t at, const uint32_t* bits, const uint16_t* experts) {
    for (uint32_t k = 0; k < TOP_K; ++k) {
        words(at)[k] = bits[k];
        words(at)[TOP_K + k] = experts[k];
    }
}

// leader, row split: wait until every other scan core's lists are in in the slots at `base` (every RISC may poll; none
// clears)
inline void lead_wait_lists(uint32_t base) {
    for (uint32_t slot = 1; slot < SCAN_CORES; ++slot) {
        const uint32_t flag_at = base + slot * SLOT_WORDS * 4 + ROWS_MAX * LIST_WORDS * 4;
        while (true) {
            invalidate_l1_cache();
            if (words(flag_at)[0] == (LIST_FLAG | slot)) {
                break;
            }
        }
    }
    invalidate_l1_cache();
}

// leader, row split: lead_merge_kway's merge for rows r0..r1-1 once lead_wait_lists returned (bits / experts hold this
// core's lists of those rows on entry and the merged lists on return)
template <bool heads_in_registers = false>
inline void lead_merge_rows(uint32_t base, uint32_t* bits, uint16_t* experts, uint32_t r0, uint32_t r1) {
    for (uint32_t r = r0; r < r1; ++r) {
        uint32_t own_bits[TOP_K];
        uint16_t own_experts[TOP_K];
        for (uint32_t k = 0; k < TOP_K; ++k) {
            own_bits[k] = bits[r * TOP_K + k];
            own_experts[k] = experts[r * TOP_K + k];
        }
        const auto list = [&](uint32_t slot) { return base + slot * SLOT_WORDS * 4 + r * LIST_WORDS * 4; };
        const auto bits_of = [&](uint32_t s, uint32_t j) -> uint32_t {
            return s == 0 ? own_bits[j] : words(list(s))[j];
        };
        const auto expert_of = [&](uint32_t s, uint32_t j) -> uint32_t {
            return s == 0 ? own_experts[j] : words(list(s))[TOP_K + j];
        };
        if constexpr (heads_in_registers) {
            static_assert(SCAN_CORES == 8, "merge_ranked8 takes eight lists");
            router_select::merge_ranked8<TOP_K>(bits_of, expert_of, bits + r * TOP_K, experts + r * TOP_K);
        } else {
            router_select::merge_ranked<TOP_K, SCAN_CORES>(bits_of, expert_of, bits + r * TOP_K, experts + r * TOP_K);
        }
    }
}

// Four rows on a scan core: NCRISC, BRISC and the unpack and pack RISCs (idle once the logits are packed) take one row
// each; the leader's merge theirs too. The compute RISCs leave their lists in cb_scan beside the others and raise one
// word each behind the lists there, which NCRISC clears before the logits can exist.
constexpr uint32_t SPLIT_RISCS = 4, UNPACK_ROW = 2, PACK_ROW = 3;
constexpr uint32_t SCAN_FLAGS = ROWS_MAX * LIST_WORDS;  // words of cb_scan in front of them
constexpr uint32_t SCAN_BYTES = (SCAN_FLAGS + 16) * 4;

template <bool heads_in_registers, bool unrolled>
inline void compute_scan_row(uint32_t logits, uint32_t lists, uint32_t cand, uint32_t scan_core, uint32_t row) {
    invalidate_l1_cache();
    uint32_t bits[SPLIT_RISCS * TOP_K];
    uint16_t experts[SPLIT_RISCS * TOP_K];
    scan_rows<true, unrolled>(logits, scan_core * COLS_PER_SCAN * 32, bits, experts, row, row + 1);
    if (scan_core == 0) {
        lead_wait_lists(cand);
        lead_merge_rows<heads_in_registers>(cand, bits, experts, row, row + 1);
    }
    store_list(lists + row * LIST_WORDS * 4, bits + row * TOP_K, experts + row * TOP_K);
    invalidate_l1_cache();  // a fence: the list is in L1 before the flag
    words(lists)[SCAN_FLAGS + row] = 1;
}

}  // namespace router_phase
