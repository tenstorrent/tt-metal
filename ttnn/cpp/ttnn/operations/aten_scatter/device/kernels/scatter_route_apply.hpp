// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route): applying pulled records to the owner image, and (R8) the TRISCs
// as extra appliers of the dense owners' flushes. Pure scalar code on L1, included by the owner
// (scatter_route_owner.hpp, both data-movement RISCs) and by the router kernel (scatter_route_router.cpp, the TRISCs).
//
// Apply helpers (CT ct::appliers TRISCs, dense regime with both data-movement RISCs owning): each owner RISC r
// (0 NCRISC, 1 BRISC) publishes every flush of its pulled pieces (once they and both image shares have landed) as an
// item {FLUSH, pieces, records} in its descriptor slot, then posts its phase semaphore (SEM_PHASE + r) = PHASE_PLACED +
// items published so far. A flush's records split by weight: the owner RISC applies the first apply_dm_parts / parts
// of them, TRISC helper h the next 1 / parts (parts = apply_dm_parts + appliers). Each helper acks every item of r in
// its own L1 word (ack[h][r] = items of r it has finished); r waits for every ack before it reuses its receive buffer,
// before it writes its descriptor again and before the "applied" meeting. A round ends with an item {ROUND_END}.
// A helper takes whichever owner RISC's next item is ready (it polls both), so it never waits on one owner RISC while
// the other waits on it; a round ends for it once both ROUND_ENDs are consumed.

#pragma once

#include <cstdint>
#include <type_traits>

#include "dest_rmw.hpp"
#include "scatter_route_args.hpp"
#include "scatter_route_route.hpp"

namespace scatter_route {

// apply_records for one pulled piece: one RISC-V store of the value bits per record into the image (bits only).
// noinline: its own register allocation keeps the loop out of the stack (L1).
template <typename elem_t, bool compact>
__attribute__((noinline)) void apply_piece(const tt_l1_ptr uint32_t* __restrict__ r, uint32_t n, uint32_t image_l1) {
    constexpr uint32_t elem_bytes = sizeof(elem_t);
    auto store = [&](uint32_t offset, uint32_t value) __attribute__((always_inline)) {
        *reinterpret_cast<tt_l1_ptr elem_t*>(image_l1 + offset * elem_bytes) = static_cast<elem_t>(value);
    };
    uint32_t i = 0;
    if constexpr (compact) {  // one word per record: offset << 16 | value
        if (n >= 8) {         // software-pipelined: the next four records' loads ride under this step's stores
            uint32_t a = r[0], b = r[1], c = r[2], d = r[3];
#pragma GCC unroll 1
            for (i = 4; i + 4 <= n; i += 4) {
                const uint32_t na = r[i], nb = r[i + 1], nc = r[i + 2], nd = r[i + 3];
                dest_rmw::compiler_barrier();  // the next loads issue before this step's stores
                store(a >> COMPACT_OFFSET_BITS, a);
                store(b >> COMPACT_OFFSET_BITS, b);
                store(c >> COMPACT_OFFSET_BITS, c);
                store(d >> COMPACT_OFFSET_BITS, d);
                a = na;
                b = nb;
                c = nc;
                d = nd;
            }
            store(a >> COMPACT_OFFSET_BITS, a);
            store(b >> COMPACT_OFFSET_BITS, b);
            store(c >> COMPACT_OFFSET_BITS, c);
            store(d >> COMPACT_OFFSET_BITS, d);
        }
        for (; i < n; ++i) {
            store(r[i] >> COMPACT_OFFSET_BITS, r[i]);
        }
    } else {                          // {offset, value}
        for (; i + 2 <= n; i += 2) {  // two records' loads in flight before the stores
            const uint32_t a0 = r[2 * i], a1 = r[2 * i + 1], b0 = r[2 * i + 2], b1 = r[2 * i + 3];
            store(a0, a1);
            store(b0, b1);
        }
        if (i < n) {
            store(r[2 * i], r[2 * i + 1]);
        }
    }
}

// Records [lo, hi) of a flush's pieces (pending: {first record in the receive part, count} per piece, in order).
template <typename elem_t, bool compact>
inline void apply_records_range(
    const tt_l1_ptr uint32_t* recv,
    const tt_l1_ptr uint32_t* pending,
    uint32_t pieces,
    uint32_t lo,
    uint32_t hi,
    uint32_t image_l1) {
    using Rec = RecordFormat<compact>;
    uint32_t pos = 0;
    for (uint32_t pc = 0; pc < pieces && pos < hi; ++pc) {
        const uint32_t n = pending[2 * pc + 1];
        const uint32_t a = lo > pos ? lo : pos;
        const uint32_t b = hi < pos + n ? hi : pos + n;
        if (a < b) {
            apply_piece<elem_t, compact>(recv + Rec::words * (pending[2 * pc] + (a - pos)), b - a, image_l1);
        }
        pos += n;
    }
}

// Fixed regions (ct::fixed): apply_records for regions [r0, r1) of a receive part, `rw_words` apart, each its header's
// count of records after the 16-B header; a spilled region (SPILL_BIT) is skipped (its bucket is pulled separately).
template <typename elem_t, bool compact>
inline void apply_regions(uint32_t part_l1, uint32_t r0, uint32_t r1, uint32_t rw_words, uint32_t image_l1) {
    const tt_l1_ptr uint32_t* h = reinterpret_cast<const tt_l1_ptr uint32_t*>(part_l1) + r0 * rw_words;
    for (uint32_t r = r0; r < r1; ++r, h += rw_words) {
        const uint32_t n = h[0];
        if (n != 0 && (n & SPILL_BIT) == 0) {
            apply_piece<elem_t, compact>(h + TABLE_ENTRY_WORDS, n, image_l1);
        }
    }
}

constexpr uint32_t APPLY_FLUSH = 1;
constexpr uint32_t APPLY_ROUND_END = 2;
constexpr uint32_t APPLY_REGIONS = 3;  // fixed regions: {REGIONS, regions in the owner RISC's part, stride in words}

// cb_owner_hdr: S table entries (16 B), each owner RISC's pending pieces (S x 8 B), then the descriptor slots (16 B
// per owner RISC) and the helpers' ack words (one per (helper, owner RISC)): APPLY_SLOT_BYTES
// (scatter_route_layout.hpp) after the pending pieces, OWNER_RISCS owner RISCs and at most MAX_APPLIERS helpers.
struct ApplyLayout {
    uint32_t hdr_l1;
    uint32_t S;
    tt_l1_ptr uint32_t* pending(uint32_t r) const {
        return reinterpret_cast<tt_l1_ptr uint32_t*>(hdr_l1 + S * TABLE_ENTRY_BYTES + r * S * 8);
    }
    volatile tt_l1_ptr uint32_t* desc(uint32_t r) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            hdr_l1 + S * TABLE_ENTRY_BYTES + OWNER_RISCS * S * 8 + r * TABLE_ENTRY_BYTES);
    }
    volatile tt_l1_ptr uint32_t* ack(uint32_t h, uint32_t r) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                   hdr_l1 + S * TABLE_ENTRY_BYTES + OWNER_RISCS * S * 8 + OWNER_RISCS * TABLE_ENTRY_BYTES) +
               h * OWNER_RISCS + r;
    }
};

// The records of a flush of `total` taken by applier a: a = 0 the owner RISC (dm_parts parts), a = 1 + h helper h.
struct Range {
    uint32_t lo;
    uint32_t hi;
};
inline Range applier_range(uint32_t total, uint32_t a, uint32_t dm_parts, uint32_t parts) {
    const uint32_t p0 = a == 0 ? 0 : dm_parts + a - 1;
    const uint32_t p1 = a == 0 ? dm_parts : dm_parts + a;
    return {total * p0 / parts, total * p1 / parts};
}

// Helper h's L1 ack words start at 0 on every launch: zeroed before its router posts "counted" (the owner RISCs read
// them only after the global barrier, which every router's "placed" precedes).
template <uint32_t appliers>
inline void zero_acks(uint32_t h) {
    if constexpr (appliers > 0) {
        if (h < appliers) {
            const ApplyLayout L{
                cb_l1(get_compile_time_arg_val(ct::cb_owner_hdr)),
                get_common_arg_val<uint32_t>(common_arg::num_senders)};
            for (uint32_t r = 0; r < OWNER_RISCS; ++r) {
                *L.ack(h, r) = 0;
            }
        }
    }
}

// TRISC helper h: every round's items of both owner RISCs, in the order they are published.
template <uint32_t h>
inline void run_trisc_applier() {
    constexpr bool compact = get_compile_time_arg_val(ct::compact) != 0;
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::face_bytes);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::face_row_bytes);
    constexpr uint32_t elem_bytes = face_row_bytes / (face_bytes / face_row_bytes);
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    using Rec = RecordFormat<compact>;
    constexpr uint32_t appliers = get_compile_time_arg_val(ct::appliers);
    constexpr uint32_t dm_parts = get_compile_time_arg_val(ct::apply_dm_parts);
    constexpr uint32_t parts = dm_parts + appliers;
    const uint32_t core_index = get_arg_val<uint32_t>(core_arg::core_index);
    const uint32_t M = get_common_arg_val<uint32_t>(common_arg::num_owners);
    const uint32_t R = get_common_arg_val<uint32_t>(common_arg::rounds);
    const uint32_t N = get_common_arg_val<uint32_t>(common_arg::num_cores);
    const uint32_t recv_records = get_common_arg_val<uint32_t>(common_arg::recv_records);
    const ApplyLayout L{
        cb_l1(get_compile_time_arg_val(ct::cb_owner_hdr)), get_common_arg_val<uint32_t>(common_arg::num_senders)};
    const uint32_t image_l1 = cb_l1(get_compile_time_arg_val(ct::cb_owner_image));
    const uint32_t recv_l1 = cb_l1(get_compile_time_arg_val(ct::cb_owner_recv));

    uint32_t items[OWNER_RISCS] = {0, 0};
    for (uint32_t round = 0; round < R && round * N + core_index < M; ++round) {
        // whichever owner RISC has an item ready: never wait on one while the other has work
        uint32_t ended = 0;  // bit r: owner RISC r's ROUND_END of this round is consumed
        while (ended != (1u << OWNER_RISCS) - 1) {
            for (uint32_t r = 0; r < OWNER_RISCS; ++r) {
                if ((ended >> r) & 1u) {
                    continue;
                }
                invalidate_l1_cache();
                if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1(SEM_PHASE + r)) <
                    PHASE_PLACED + items[r] + 1) {
                    continue;
                }
                fence();
                invalidate_l1_cache();
                const uint32_t kind = L.desc(r)[0];
                if (kind == APPLY_FLUSH) {
                    SCATTER_ZONE("a_apply");
                    const tt_l1_ptr uint32_t* recv =
                        reinterpret_cast<const tt_l1_ptr uint32_t*>(recv_l1 + r * recv_records * Rec::bytes);
                    const Range rg = applier_range(L.desc(r)[2], 1 + h, dm_parts, parts);
                    apply_records_range<elem_t, compact>(recv, L.pending(r), L.desc(r)[1], rg.lo, rg.hi, image_l1);
                } else if (get_compile_time_arg_val(ct::fixed) != 0 && kind == APPLY_REGIONS) {
                    SCATTER_ZONE("a_apply");
                    const Range rg = applier_range(L.desc(r)[1], 1 + h, dm_parts, parts);
                    apply_regions<elem_t, compact>(
                        recv_l1 + r * recv_records * Rec::bytes, rg.lo, rg.hi, L.desc(r)[2], image_l1);
                } else {
                    ended |= 1u << r;
                }
                ++items[r];
                fence();  // this helper's stores reach L1 before its ack
                *L.ack(h, r) = items[r];
                fence();
            }
        }
    }
}

}  // namespace scatter_route
