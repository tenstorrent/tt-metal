// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// blocks_rm_gather / blocks_rm_bank_coalesced: the core's last block is gathered by both data-movement
// RISCs. After the reader's last push NCRISC is idle while BRISC still gathers the whole last block before
// the core's last writes. The writer posts the last block's tail (the units that close no group) in
// cb_tail_go, gathers the first half of its (unit, i) items and waits on cb_tail_done; the reader gathers
// the second half into the same output rows. Both kernels include this header; the host passes the
// writer's geometry to both as G6_TAIL_* defines (the writer static_asserts they match its CT args).
// Concurrent RISC gathers share the L1 port: each half takes ~70 % of the whole (FLUX_73: 1850 -> 1350
// cycles), so the gain is in tail-heavy cases (large last blocks).
// Raw dataflow: no kernel_lib helper splits a RISC-V halfword gather across the two data-movement RISCs.

#include <cstdint>

#include "g6_permute_rm_transpose.hpp"

namespace g6_permute::tail {

constexpr uint32_t W = G6_TAIL_W, I = G6_TAIL_I, J = G6_TAIL_J, H = G6_TAIL_H;
constexpr uint32_t NB = G6_TAIL_NUM_BANKS;
constexpr uint32_t PAGE_STRIDE = G6_TAIL_PAGE_STRIDE;
constexpr uint32_t STAGE_REGION_BYTES = G6_TAIL_STAGE_REGION_BYTES;
constexpr uint32_t PAIR_BATCH = G6_TAIL_PAIR_BATCH;
constexpr bool DIRECT = G6_TAIL_DIRECT != 0;
constexpr bool GROUPED = G6_TAIL_GROUPED != 0;
constexpr uint32_t OUT_ROW_BYTES = G6_TAIL_OUT_ROW_BYTES;
constexpr uint32_t OUT_SLOT_BYTES = G6_TAIL_OUT_SLOT_BYTES;
constexpr uint32_t GROUP_SLOTS = G6_TAIL_GROUP_SLOTS;
constexpr uint32_t CB_GO = G6_TAIL_CB_GO;
constexpr uint32_t CB_DONE = G6_TAIL_CB_DONE;

constexpr uint32_t gcd(uint32_t a, uint32_t b) { return b == 0 ? a : gcd(b, a % b); }
constexpr uint32_t UNIT_PAGES = W * I;
constexpr uint32_t PHASE_W = DIRECT ? NB / gcd(I, NB) : 1;
constexpr uint32_t PHASE_SRC_STRIDE = I * PHASE_W / (DIRECT ? NB : 1) * PAGE_STRIDE;
constexpr uint32_t UNIT_SLOT_BYTES = DIRECT ? UNIT_PAGES / NB * PAGE_STRIDE : UNIT_PAGES * PAGE_STRIDE;
constexpr uint32_t UNIT_ROW_BYTES = I * J * OUT_ROW_BYTES;
constexpr uint32_t I_PAGE_STRIDE = H * J;
constexpr uint32_t REGION_BYTES = GROUP_SLOTS * OUT_SLOT_BYTES;
constexpr uint32_t RUN_BYTES = NB * REGION_BYTES;
constexpr uint32_t DST_ROW_STRIDE = GROUPED ? REGION_BYTES : OUT_ROW_BYTES;

// The tail: units [0, m) at src in cb_input_slots. Grouped, unit t sits at group unit units0 + t of the
// group (base, first_page); ungrouped, unit t's rows start at base + t * UNIT_ROW_BYTES. NCRISC gathers
// items k in [k0, m * I): unit k / I, i = k % I.
struct Desc {
    uint32_t src, base, first_page, units0, m, k0;
};

FORCE_INLINE constexpr uint32_t staged_page_offset(uint32_t k) {
    return (k % NB) * STAGE_REGION_BYTES + (k / NB) * PAGE_STRIDE;
}

// The writer's gather_rows, on the same geometry.
FORCE_INLINE void gather_rows(uint32_t src_unit, uint32_t i, uint32_t dst) {
    if constexpr (!DIRECT) {
        g6_permute::transpose_pages<W, J, I * PAGE_STRIDE, DST_ROW_STRIDE, PAIR_BATCH>(src_unit + i * PAGE_STRIDE, dst);
    } else {
        for (uint32_t r = 0; r < PHASE_W; r += 2) {
            g6_permute::transpose_page_pairs<
                W / PHASE_W,
                J,
                PHASE_SRC_STRIDE,
                PHASE_W * sizeof(uint16_t),
                DST_ROW_STRIDE,
                PAIR_BATCH>(
                src_unit + staged_page_offset(r * I + i),
                src_unit + staged_page_offset((r + 1) * I + i),
                dst + r * sizeof(uint16_t));
        }
    }
}

// Row (unit t of the tail, i, j = 0): the writer's group_row, or its per-block row layout.
FORCE_INLINE uint32_t item_dst(const Desc& d, uint32_t t, uint32_t i) {
    if constexpr (GROUPED) {
        const uint32_t q = (d.first_page + i * I_PAGE_STRIDE) % NB + (d.units0 + t) * J;
        return d.base + i * RUN_BYTES + (q % NB) * REGION_BYTES + (q / NB) * OUT_SLOT_BYTES;
    } else {
        return d.base + t * UNIT_ROW_BYTES + i * J * OUT_ROW_BYTES;
    }
}

FORCE_INLINE void gather_items(const Desc& d, uint32_t k_begin, uint32_t k_end) {
    uint32_t t = k_begin / I;
    uint32_t i = k_begin % I;
    // Plain loads and stores: after the CB handshake that made the slots current, before the done push
    // or the NoC writes that read the rows.
    asm volatile("" ::: "memory");
    for (uint32_t k = k_begin; k < k_end; ++k) {
        gather_rows(d.src + t * UNIT_SLOT_BYTES, i, item_dst(d, t, i));
        if (++i == I) {
            i = 0;
            ++t;
        }
    }
    asm volatile("" ::: "memory");
}

// NCRISC takes the second half of m * I items (BRISC the larger one when odd).
FORCE_INLINE uint32_t split_point(uint32_t m) { return m * I - m * I / 2; }

// Writer: post the tail, gather [0, k0), wait for NCRISC's [k0, m * I).
FORCE_INLINE void writer_split(const Desc& d) {
    cb_reserve_back(CB_GO, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_GO));
    p[0] = d.src;
    p[1] = d.base;
    p[2] = d.first_page;
    p[3] = d.units0;
    p[4] = d.m;
    p[5] = d.k0;
    cb_push_back(CB_GO, 1);
    gather_items(d, 0, d.k0);
    cb_wait_front(CB_DONE, 1);
    cb_pop_front(CB_DONE, 1);
}

// Reader, after its last push (cores with work only: the writer posts once per such core).
FORCE_INLINE void reader_tail() {
    cb_wait_front(CB_GO, 1);
    // Drops stale data-cache lines of the descriptor and of the slots.
    invalidate_l1_cache();
    const auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_GO));
    const Desc d{p[0], p[1], p[2], p[3], p[4], p[5]};
    cb_pop_front(CB_GO, 1);
    gather_items(d, d.k0, d.m * I);
    cb_reserve_back(CB_DONE, 1);
    cb_push_back(CB_DONE, 1);
}

}  // namespace g6_permute::tail
