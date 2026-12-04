// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// perf experiment gather_tail: the last block's gather split between BRISC (writer) and NCRISC (reader).
// After the reader's last read lands NCRISC is idle, while BRISC still gathers the whole last block before
// it can issue the last write group. With GT_SPLIT_TAIL the writer hands NCRISC the second half of the last
// block's (unit, i) gather items through cb_tail_go (a TailDesc in its one page), gathers the first half
// itself, and waits on cb_tail_done before it writes. Both kernels include this header; the host passes the
// geometry as GT_* defines to both, so the NCRISC side computes exactly the writer's destinations.
// Raw dataflow: no kernel_lib helper splits a RISC-V halfword gather across the two data-movement RISCs.

#pragma once

#include <cstdint>

#include "g6_permute_rm_transpose.hpp"

namespace gt {

constexpr uint32_t W = GT_W, I = GT_I, J = GT_J, H = GT_H;
constexpr uint32_t NB = GT_NUM_BANKS;
constexpr uint32_t PAGE_STRIDE = GT_PAGE_STRIDE;
constexpr uint32_t STAGE_REGION_BYTES = GT_STAGE_REGION_BYTES;
constexpr uint32_t PAIR_BATCH = GT_PAIR_BATCH;
constexpr bool DIRECT = GT_DIRECT != 0;
constexpr bool GROUPED = GT_GROUPED != 0;
constexpr uint32_t OUT_ROW_BYTES = GT_OUT_ROW_BYTES;
constexpr uint32_t OUT_SLOT_BYTES = GT_OUT_SLOT_BYTES;
constexpr uint32_t GROUP_SLOTS = GT_GROUP_SLOTS;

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

// The handoff: units [0, m) of the tail start at src (cb_input_slots) and, grouped, sit at group units
// units0 + t of the group (base, first_page); ungrouped, unit t's rows start at base + t * UNIT_ROW_BYTES.
// NCRISC gathers items k in [k0, m * I): unit k / I, i = k % I.
struct TailDesc {
    uint32_t src, base, first_page, units0, m, k0;
};

FORCE_INLINE constexpr uint32_t staged_page_offset(uint32_t k) {
    return (k % NB) * STAGE_REGION_BYTES + (k / NB) * PAGE_STRIDE;
}

// The writer's gather_rows (same code, same constants).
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

// Rows (unit t of the tail, i, j = 0).
FORCE_INLINE uint32_t item_dst(const TailDesc& d, uint32_t t, uint32_t i) {
    if constexpr (GROUPED) {
        const uint32_t q = (d.first_page + i * I_PAGE_STRIDE) % NB + (d.units0 + t) * J;
        return d.base + i * RUN_BYTES + (q % NB) * REGION_BYTES + (q / NB) * OUT_SLOT_BYTES;
    } else {
        return d.base + t * UNIT_ROW_BYTES + i * J * OUT_ROW_BYTES;
    }
}

FORCE_INLINE void gather_items(const TailDesc& d, uint32_t k_begin, uint32_t k_end) {
    uint32_t t = k_begin / I;
    uint32_t i = k_begin % I;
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

// NCRISC share of m * I items: the second half (GT_NC_SHARE_PCT percent, rounded down).
#ifndef GT_NC_SHARE_PCT
#define GT_NC_SHARE_PCT 50
#endif
FORCE_INLINE uint32_t split_point(uint32_t m) {
    const uint32_t items = m * I;
    return items - items * GT_NC_SHARE_PCT / 100;
}

// Writer side: hand items [k0, m * I) to NCRISC, gather [0, k0), wait for NCRISC.
template <uint32_t cb_go, uint32_t cb_done>
FORCE_INLINE void writer_split(const TailDesc& d) {
    cb_reserve_back(cb_go, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_go));
    p[0] = d.src;
    p[1] = d.base;
    p[2] = d.first_page;
    p[3] = d.units0;
    p[4] = d.m;
    p[5] = d.k0;
    cb_push_back(cb_go, 1);
    {
        DeviceZoneScopedN("GT-BR-GATHER");
        gather_items(d, 0, d.k0);
    }
    {
        DeviceZoneScopedN("GT-BR-WAIT-DONE");
        cb_wait_front(cb_done, 1);
    }
    cb_pop_front(cb_done, 1);
}

// Reader side, after its last push: one handoff per core with work.
template <uint32_t cb_go, uint32_t cb_done>
FORCE_INLINE void reader_tail() {
    {
        DeviceZoneScopedN("GT-NC-WAIT-GO");
        cb_wait_front(cb_go, 1);
    }
    invalidate_l1_cache();
    const auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_go));
    const TailDesc d{p[0], p[1], p[2], p[3], p[4], p[5]};
    cb_pop_front(cb_go, 1);
    {
        DeviceZoneScopedN("GT-NC-GATHER");
        gather_items(d, d.k0, d.m * I);
    }
    cb_reserve_back(cb_done, 1);
    cb_push_back(cb_done, 1);
}

// ---- GT_SPLIT_I: split by i. NCRISC gathers AND writes i in [I_SPLIT, I) of the last block's tail units;
// BRISC gathers and writes i in [0, I_SPLIT). No done handshake: each RISC barriers its own writes.
constexpr uint32_t I_SPLIT = I - I / 2;
// GT_NC_OTHER_NOC (dynamic NoC mode only): NCRISC writes on the writer's NoC (1 - noc_index) instead of its own.
#ifdef GT_NC_OTHER_NOC
#define NC_WRITE_NOC static_cast<uint8_t>(1 - noc_index)
#else
#define NC_WRITE_NOC noc_index
#endif
constexpr uint32_t OUT_PAGE_BYTES = W * sizeof(uint16_t);

// Gathers i in [i0, i1) of units [0, m) of the tail.
FORCE_INLINE void gather_i_range(const TailDesc& d, uint32_t i0, uint32_t i1) {
    asm volatile("" ::: "memory");
    for (uint32_t t = 0; t < d.m; ++t) {
        for (uint32_t i = i0; i < i1; ++i) {
            gather_rows(d.src + t * UNIT_SLOT_BYTES, i, item_dst(d, t, i));
        }
    }
    asm volatile("" ::: "memory");
}

// Grouped: the writer's write_group for runs i in [i0, i1) of a group of `units` units (plain writes).
template <typename Accessor>
FORCE_INLINE void group_writes(
    const Accessor& output, uint32_t base, uint32_t first_page, uint32_t units, uint32_t i0, uint32_t i1) {
    const uint32_t run_pages = units * J;
    const uint32_t banks = run_pages < NB ? run_pages : NB;
    asm volatile("" ::: "memory");
    for (uint32_t i = i0; i < i1; ++i) {
        const uint32_t first = first_page + i * I_PAGE_STRIDE;
        const uint32_t b0 = first % NB;
        const uint32_t run = base + i * RUN_BYTES;
        for (uint32_t k = 0; k < banks; ++k) {
            const uint32_t q = b0 + k;
            const uint32_t count = (run_pages - k + NB - 1) / NB;
            noc_async_write(
                run + (q % NB) * REGION_BYTES + (q / NB) * OUT_SLOT_BYTES,
                output.get_noc_addr(first + k, 0, NC_WRITE_NOC),
                count * OUT_SLOT_BYTES,
                NC_WRITE_NOC);
        }
    }
}

// Ungrouped: one write per row (t, i, j) for i in [i0, i1); page = p_out(unit 0, i = 0, j = 0), h its h.
template <typename Accessor>
FORCE_INLINE void row_writes(
    const Accessor& output,
    uint32_t base,
    uint32_t page,
    uint32_t h,
    uint32_t m,
    uint32_t i0,
    uint32_t i1,
    uint8_t noc) {
    asm volatile("" ::: "memory");
    for (uint32_t t = 0; t < m; ++t) {
        for (uint32_t i = i0; i < i1; ++i) {
            uint32_t row = base + t * UNIT_ROW_BYTES + i * J * OUT_ROW_BYTES;
            for (uint32_t j = 0; j < J; ++j) {
                noc_async_write<OUT_PAGE_BYTES>(
                    row, output.get_noc_addr(page + i * I_PAGE_STRIDE + j, 0, noc), OUT_PAGE_BYTES, noc);
                row += OUT_ROW_BYTES;
            }
        }
        page += J;
        if (++h == H) {
            h = 0;
            page += (I - 1) * I_PAGE_STRIDE;
        }
    }
}

// Writer side: hand NCRISC its i range, gather [0, I_SPLIT) (the caller writes them).
template <uint32_t cb_go>
FORCE_INLINE void writer_split_i(const TailDesc& d) {
    cb_reserve_back(cb_go, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_go));
    p[0] = d.src;
    p[1] = d.base;
    p[2] = d.first_page;
    p[3] = d.units0;
    p[4] = d.m;
    p[5] = d.k0;
    cb_push_back(cb_go, 1);
    DeviceZoneScopedN("GT-BR-GATHER");
    gather_i_range(d, 0, I_SPLIT);
}

// Reader side, after its last push.
template <uint32_t cb_go, typename Accessor>
FORCE_INLINE void reader_tail_i(const Accessor& output) {
    {
        DeviceZoneScopedN("GT-NC-WAIT-GO");
        cb_wait_front(cb_go, 1);
    }
    invalidate_l1_cache();
    const auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_go));
    const TailDesc d{p[0], p[1], p[2], p[3], p[4], p[5]};
    cb_pop_front(cb_go, 1);
    {
        DeviceZoneScopedN("GT-NC-GATHER");
        gather_i_range(d, I_SPLIT, I);
    }
    {
        DeviceZoneScopedN("GT-NC-WRITE");
        if constexpr (GROUPED) {
            group_writes(output, d.base, d.first_page, d.units0 + d.m, I_SPLIT, I);
        } else {
            row_writes(output, d.base, d.first_page, d.units0, d.m, I_SPLIT, I, NC_WRITE_NOC);
        }
    }
    DeviceZoneScopedN("GT-NC-BARRIER");
    noc_async_write_barrier(NC_WRITE_NOC);
}

// ---- GT_STEAL: two-ended work sharing over the (unit, i) items still in cb_input_slots at the end.
// BRISC gathers in order as today; once it opens the core's final write group it posts that group in
// cb_tail_go's page (GO). After its last push, NCRISC gathers items from the core's last item downwards.
// Each side claims an item before gathering it (BRISC: B = e + 1; NCRISC: N = e) and stops once the
// other's claim covers its next item. An item both claim concurrently is gathered twice: same bytes to
// the same rows, harmless. No item is lost: BRISC skips e only after seeing N <= e, i.e. after NCRISC
// claimed e, and NCRISC gathers every item it claims. The stealable units are those of the final group
// still in the CB: [L, count) with L = max(final group start, first unit of the CB's oldest live block).
// Ungrouped writes reuse the rows per block, so there the stealable range is the last block only.
#ifdef GT_STEAL
constexpr uint32_t BLOCK_H = GT_BLOCK_H;
constexpr uint32_t INPUT_DEPTH = GT_INPUT_DEPTH;
constexpr uint32_t GO_BASE = 0, GO_FIRST_PAGE = 1, GO_GS = 2, GO_L = 3, GO_B = 4, GO_N = 8;

FORCE_INLINE uint32_t steal_low_unit(uint32_t count) {
    const uint32_t blocks = (count + BLOCK_H - 1) / BLOCK_H;
    return blocks > INPUT_DEPTH ? (blocks - INPUT_DEPTH) * BLOCK_H : 0;
}

// A CB block of cb_input_slots: block_h CB pages of W * I * page_stride bytes (direct gather: one stage).
constexpr uint32_t CB_BLOCK_BYTES = BLOCK_H * UNIT_PAGES * PAGE_STRIDE;

// Slot of unit g of the core: block g / BLOCK_H sits in CB block (g / BLOCK_H) mod INPUT_DEPTH.
FORCE_INLINE uint32_t unit_src(uint32_t slots_base, uint32_t g) {
    return slots_base + ((g / BLOCK_H) % INPUT_DEPTH) * CB_BLOCK_BYTES + (g % BLOCK_H) * UNIT_SLOT_BYTES;
}

template <uint32_t cb_go>
FORCE_INLINE volatile tt_l1_ptr uint32_t* writer_post_go(
    uint32_t base, uint32_t first_page, uint32_t gs, uint32_t L, uint32_t count) {
    cb_reserve_back(cb_go, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_go));
    p[GO_BASE] = base;
    p[GO_FIRST_PAGE] = first_page;
    p[GO_GS] = gs;
    p[GO_L] = L;
    p[GO_B] = L * I;
    p[GO_N] = count * I;
    cb_push_back(cb_go, 1);
    return p;
}

// BRISC: claim item e; true when BRISC gathers it.
FORCE_INLINE bool writer_claim(volatile tt_l1_ptr uint32_t* p, uint32_t e) {
    p[GO_B] = e + 1;
    invalidate_l1_cache();
    return e < p[GO_N];
}

template <uint32_t cb_go, uint32_t cb_done>
FORCE_INLINE void reader_steal(uint32_t slots_base, uint32_t count) {
    {
        DeviceZoneScopedN("GT-NC-WAIT-GO");
        cb_wait_front(cb_go, 1);
    }
    invalidate_l1_cache();
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_go));
    const TailDesc d{0, p[GO_BASE], p[GO_FIRST_PAGE], 0, 0, 0};
    const uint32_t gs = p[GO_GS];
    const uint32_t low = p[GO_L] * I;
    {
        DeviceZoneScopedN("GT-NC-STEAL");
        uint32_t e = count * I;
        while (e > low) {
            --e;
            invalidate_l1_cache();
            if (e < p[GO_B]) {
                break;
            }
            p[GO_N] = e;
            const uint32_t g = e / I;
            const uint32_t i = e % I;
            asm volatile("" ::: "memory");
            gather_rows(unit_src(slots_base, g), i, item_dst(d, g - gs, i));
            asm volatile("" ::: "memory");
        }
    }
    cb_reserve_back(cb_done, 1);
    cb_push_back(cb_done, 1);
}
#endif  // GT_STEAL

}  // namespace gt
