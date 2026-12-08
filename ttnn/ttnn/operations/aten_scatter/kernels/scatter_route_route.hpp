// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route): the routers — the per-element counting sort of a sender core,
// shared by every RISC-V of the core that routes (R8). Pure scalar code on L1 (loads, stores, program semaphores):
// no NoC call, so the compute kernel (scatter_route_router.cpp, the three TRISCs) includes it as well as the two
// data-movement kernels (through scatter_route_sender.hpp, which adds the reads).
//
// Routers p = 0 .. P - 1 of a core (P = ct::routers): 0 NCRISC (the reader kernel), 1 BRISC (the writer kernel),
// 2 + i TRISC i (the router kernel, P = 2 + 3 with routers on the TRISCs). The core's index tiles split into P
// contiguous slices in router order (slice_of): whole tiles, or (common arg slice_unit_rows != 0) tile rows when the
// core holds fewer tiles than routers. Every router counts its slice per owner (count pass), the routers exchange the
// counts through L1 (router_cursors: bucket vo of the core holds router 0's records of vo, then router 1's, ...; the
// last router writes the table {bucket address, count} per owner; fixed regions: region_cursors, the last router
// writes the region headers), and
// each places its slice's records straight into the buckets (place pass). The order of records in a bucket is the
// index order, as one sequential walk would give.
//
// Synchronization: program semaphores (reset by the runtime on every launch, so a stale value is never a signal):
//   SEM_PHASE + p       router p's phase: 1 = its counts are final (a data-movement router: every read it issued, for
//                       itself and for the TRISC slices it reads, has landed), 2 = its records are placed.
//   SEM_LANDED + i      the groups of TRISC i's slice whose index rows have landed (in order; common arg
//                       trisc_land_groups groups): set by the data-movement router that reads it.
// The writer (BRISC) waits for every router's phase 2 before the global barrier.

#pragma once

#include <cstdint>
#include <type_traits>

#include "dest_rmw.hpp"
#include "scatter_route_args.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "hostdev/dev_msgs.h"
#endif

namespace scatter_route {

// The compile-time layout every kernel of the variant shares (aten_scatter_program_descriptor.py::_scatter_descriptor).
namespace ct {
constexpr uint32_t dim_kind = 0;
constexpr uint32_t src_is_value = 1;
constexpr uint32_t tile_bytes = 2;
constexpr uint32_t face_bytes = 3;
constexpr uint32_t face_row_bytes = 4;
constexpr uint32_t index_tile_bytes = 5;
constexpr uint32_t index_face_bytes = 6;
constexpr uint32_t index_face_row_bytes = 7;
constexpr uint32_t half = 8;   // the data-movement router: 0 the reader kernel (NCRISC), 1 the writer kernel (BRISC)
constexpr uint32_t dense = 9;  // owner regime: 1 dense (x pre-read), 0 touched-only
constexpr uint32_t cb_index_block = 10;
constexpr uint32_t cb_src_block = 11;
constexpr uint32_t compact = 12;  // record format: 1 compact (one word), 0 wide (two words) — RecordFormat
constexpr uint32_t cb_buckets = 13;
constexpr uint32_t cb_table = 14;
constexpr uint32_t cb_counts = 15;          // [cnt_0 | .. | cnt_{P-1} | cur_0 | .. | cur_{P-1}], num_owners words each
constexpr uint32_t cb_sync_to_writer = 16;  // reader -> writer: the owner meetings
constexpr uint32_t cb_sync_to_reader = 17;  // writer -> reader: go; then the owner meetings
constexpr uint32_t cb_owner_image = 18;
constexpr uint32_t cb_owner_hdr = 19;
constexpr uint32_t cb_owner_recv = 20;
constexpr uint32_t cb_owner_bitmap = 21;
constexpr uint32_t reduce_op = 22;  // reduce_math::Op (R4): NONE plain writes; else the owner combines (touched-only)
constexpr uint32_t include_self = 23;     // reduce: x's own value is a term
constexpr uint32_t elem = 24;             // reduce_math::Elem of x
constexpr uint32_t cb_owner_reduce = 25;  // reduce: the owner's accumulator words, then its term counts (per element)
constexpr uint32_t owner_unit_log2 = 26;  // owners own units of 2^this element ids (10: whole tiles; >= 4)
constexpr uint32_t partial_cols = 27;     // partial_tiles (R5): the index's last tile column ends mid-tile
constexpr uint32_t routers = 28;          // P (R8): 2 (the data-movement RISCs) + the TRISCs that route (0..3)
constexpr uint32_t appliers = 29;         // R8: TRISCs that apply part of the dense owners' flushes (<= P - 2)
constexpr uint32_t apply_dm_parts = 30;   // R8: an owner RISC's weight in its flush's split (each helper: 1)
constexpr uint32_t fixed = 31;            // 1: fixed regions in cb_buckets, no table (scatter_route_args.hpp)
constexpr uint32_t accessors = 32;        // TensorAccessorArgs of the index, src (x's for a number src), x
}  // namespace ct

constexpr uint32_t DM_ROUTERS = 2;  // routers 0 (NCRISC) and 1 (BRISC) also issue every read of the core's slices
constexpr uint32_t MAX_ROUTERS = 5;
constexpr uint32_t SEM_PHASE = 0;                         // + p: router p's phase (1 counted, 2 placed)
constexpr uint32_t SEM_LANDED = SEM_PHASE + MAX_ROUTERS;  // + i: TRISC i's slice landed
constexpr uint32_t ROUTER_SEMS =
    SEM_LANDED + MAX_ROUTERS - DM_ROUTERS;  // program semaphores 0 .. 7 (host: SC_ROUTER_SEMS)
constexpr uint32_t PHASE_COUNTED = 1;
constexpr uint32_t PHASE_PLACED = 2;

// The data-movement router that reads TRISC router q's slice (q >= 2): alternating, NCRISC first (flip = 1: BRISC
// first; a per-core choice: each data-movement router reads on its own NoC).
constexpr uint32_t issuer_of(uint32_t q, uint32_t flip) { return (q + flip) % DM_ROUTERS; }
// Landing group g of a TRISC slice of `tiles` tiles in G groups: slice tiles [land_group_begin(g), land_group_begin(g +
// 1)).
inline uint32_t land_group_begin(uint32_t g, uint32_t tiles, uint32_t G) { return g * tiles / G; }

// --- L1 addresses and program semaphores, on either kind of RISC -------------------------------------------------
#if defined(COMPILE_FOR_TRISC)
// TRISC firmware sets up no CB interface on the math thread and exposes no semaphore base: both come from this
// launch's kernel config (BRISC advances launch_msg_rd_ptr only after every RISC of the core is done).
inline const volatile tt_l1_ptr kernel_config_msg_t* launch_config() {
    const uint32_t rd = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
    return &GET_MAILBOX_ADDRESS_DEV(launch[rd])->kernel_config;
}
// A local CB's L1 base (config words {address, size, pages, page size} per CB, in bytes).
inline uint32_t cb_l1(uint32_t cb) {
    const volatile tt_l1_ptr kernel_config_msg_t* cfg = launch_config();
    constexpr uint32_t words_per_cb = 4;
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
        cfg->kernel_config_base[ProgrammableCoreType::TENSIX] + cfg->local_cb_offset)[cb * words_per_cb];
}
inline uint32_t sem_l1(uint32_t id) {
    const volatile tt_l1_ptr kernel_config_msg_t* cfg = launch_config();
    return cfg->kernel_config_base[ProgrammableCoreType::TENSIX] + cfg->sem_offset[ProgrammableCoreType::TENSIX] +
           id * L1_ALIGNMENT;
}
#else
// The sender's scratch CBs are never pushed or popped: the write pointer is the base.
inline uint32_t cb_l1(uint32_t cb) { return get_write_ptr(cb); }
inline uint32_t sem_l1(uint32_t id) { return get_semaphore(id); }
#endif

inline void fence() { asm volatile("fence" ::: "memory"); }
// The fences keep this RISC's earlier stores ahead of the semaphore and its later accesses behind it.
inline void sem_post(uint32_t id, uint32_t value) {
    invalidate_l1_cache();
    fence();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1(id)) = value;
    fence();
}
inline void sem_wait_ge(uint32_t id, uint32_t value) {
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(sem_l1(id));
    while (true) {
        invalidate_l1_cache();
        if (*s >= value) {
            break;
        }
    }
    fence();
    invalidate_l1_cache();
    dest_rmw::compiler_barrier();
}

// --- slices -------------------------------------------------------------------------------------------------------
// Router p's slice of a core's s_count index tiles: core-relative tiles [first, first + tiles), rows [r0, 32) of the
// first and [0, r1) of the last (every other tile: all rows). Units are tiles (unit_rows 0) or tile rows (unit_rows
// = rows per tile unit, the index's valid rows of a full tile row); unit u of the core's U goes to the router p with
// ceil(p U / P) <= u < ceil((p + 1) U / P), so the earlier routers take the larger slices.
struct Slice {
    uint32_t first;
    uint32_t tiles;
    uint32_t r0;
    uint32_t r1;
    uint32_t row_lo(uint32_t k) const { return k == 0 ? r0 : 0u; }
    uint32_t row_hi(uint32_t k) const { return k + 1 == tiles ? r1 : 32u; }
};
template <uint32_t P>
inline Slice slice_of(uint32_t p, uint32_t s_count, uint32_t unit_rows) {
    const uint32_t U = unit_rows == 0 ? s_count : s_count * unit_rows;
    const uint32_t b = (p * U + P - 1) / P;
    const uint32_t e = ((p + 1) * U + P - 1) / P;
    if (e <= b) {
        return {0, 0, 0, 0};
    }
    if (unit_rows == 0) {
        return {b, e - b, 0, 32};
    }
    const uint32_t first = b / unit_rows;
    const uint32_t last = (e - 1) / unit_rows;
    return {first, last - first + 1, b - first * unit_rows, e - last * unit_rows};
}

// --- per-element routing --------------------------------------------------------------------------------------------
// The per-call routing constants of the element walks (copied once per tile call into registers).
struct RouteGeom {
    uint32_t Wt_x;     // x tile columns (rows: one tile row down is Wt_x pages)
    uint32_t dstride;  // outer: x tiles per unit step along d
    int32_t d_last;    // D - 1: entries clamp to [0, d_last]
    uint32_t magic;    // ceil(2^32 / Q)
    uint32_t Q;        // x tiles per virtual owner
    uint32_t value;    // value_src: the number's bits
};

// x's tile page of an element whose clamped entry is p (by dim kind), from the tile's base page.
template <uint32_t dim_kind>
inline __attribute__((always_inline)) uint32_t x_page(uint32_t base, uint32_t p, const RouteGeom& rg) {
    if constexpr (dim_kind == COLS) {  // x[.., h, p]: column p of the same row
        return base + (p >> 5);
    } else if constexpr (dim_kind == ROWS) {  // x[.., p, w]: row p of the same column
        return base + (p >> 5) * rg.Wt_x;
    } else {  // x[.., p, .., h, w]: the same (h, w) of matrix p along d
        return base + p * rg.dstride;
    }
}

// The in-tile position of an element whose clamped entry is p: pos0 is its entry-independent part (by face row), cc
// its column in the face row.
template <uint32_t dim_kind>
inline __attribute__((always_inline)) uint32_t x_pos(uint32_t pos0, uint32_t p, uint32_t cc) {
    if constexpr (dim_kind == COLS) {
        return pos0 + ((p & 16) << 4) + (p & 15);
    } else if constexpr (dim_kind == ROWS) {
        return pos0 + ((p & 16) << 5) + ((p & 15) << 4) + cc;
    } else {
        return pos0 + cc;
    }
}

// Clamp an entry (signed) to [0, d_last] before it forms any address.
inline __attribute__((always_inline)) uint32_t clamp_entry(int32_t e, int32_t d_last) {
    const int32_t c = e > d_last ? d_last : e;
    return static_cast<uint32_t>(c < 0 ? 0 : c);
}

// The valid elements of rows [r0, r1) of a tile with v valid rows and vc valid columns, face row by face row:
// f(q0, pos0, cols) per face row of `cols` (16 unless the tile's columns end mid-face) consecutive elements starting at
// in-tile element q0 (pos0: its x position's entry-independent part, by dim kind). A face with no valid column is
// skipped. CT !partial: every tile is 32 columns wide (vc is ignored, cols is the constant 16).
template <uint32_t dim_kind, bool partial, typename F>
inline __attribute__((always_inline)) void for_each_face_row(uint32_t v, uint32_t vc, uint32_t r0, uint32_t r1, F&& f) {
    if constexpr (!partial) {
        vc = 32;
    }
    constexpr uint32_t face_rows = 16;
    constexpr uint32_t face_elems = face_rows * face_rows;
    const uint32_t r_end = r1 < v ? r1 : v;
    for (uint32_t hf = r0 / face_rows; hf < 2 && hf * face_rows < r_end; ++hf) {
        const uint32_t lo = r0 > hf * face_rows ? r0 - hf * face_rows : 0u;
        const uint32_t hi = r_end - hf * face_rows < face_rows ? r_end - hf * face_rows : face_rows;
        for (uint32_t fc = 0; fc < 2 && vc > fc * face_rows; ++fc) {
            const uint32_t cols = vc - fc * face_rows < face_rows ? vc - fc * face_rows : face_rows;
            for (uint32_t rr = lo; rr < hi; ++rr) {
                const uint32_t q0 = (2 * hf + fc) * face_elems + rr * face_rows;
                uint32_t pos0;
                if constexpr (dim_kind == COLS) {
                    pos0 = hf * 2 * face_elems + rr * face_rows;
                } else if constexpr (dim_kind == ROWS) {
                    pos0 = fc * face_elems;
                } else {
                    pos0 = q0;
                }
                f(q0, pos0, cols);
            }
        }
    }
}

// The element loops below are software-pipelined: Blackhole's RISC-V waits out each L1 load at its first use (~8
// cycles; the data cache is off) but keeps several loads in flight. So each step of two elements first routes the
// entries loaded by the previous step, then loads the next step's entries (and values), then does its counter
// read-modify-write: the next loads ride under the counter loads' latency. A compiler barrier pins the next loads
// ahead of the read-modify-write (GCC otherwise sinks them to the loop end, right before their first use).

// count pass for rows [r0, r1) of one index tile with v valid rows (entries at natural in-tile offsets). Two elements
// per step: both counters are loaded before either is stored (their latencies overlap), and a shared owner takes the
// first one's increment. noinline: its own register allocation keeps every scalar of the loop in a register (inlined
// into kernel_main a hot loop spills to the stack, i.e. to L1).
template <uint32_t dim_kind, uint32_t unit_log2, bool partial>
__attribute__((noinline)) void count_tile(
    const tt_l1_ptr int32_t* __restrict__ idx,
    uint32_t v,
    uint32_t vc,
    uint32_t r0,
    uint32_t r1,
    uint32_t base,
    const RouteGeom& geom,
    tt_l1_ptr uint32_t* __restrict__ counts) {
    const RouteGeom rg = geom;
    uint32_t pos0 = 0;  // the current face row's (for sub-tile owner units)
    auto owner = [&](int32_t e, uint32_t cc) __attribute__((always_inline)) {
        const uint32_t p = clamp_entry(e, rg.d_last);
        const uint32_t g = x_page<dim_kind>(base, p, rg);
        if constexpr (unit_log2 == TILE_ELEMS_LOG2) {
            return owner_of(g, rg.magic);
        } else {
            return owner_of(((g << TILE_ELEMS_LOG2) | x_pos<dim_kind>(pos0, p, cc)) >> unit_log2, rg.magic);
        }
    };
    auto bump = [&](uint32_t o0, uint32_t o1) __attribute__((always_inline)) {
        const uint32_t c0 = counts[o0];
        const uint32_t c1 = counts[o1] + (o0 == o1 ? 1u : 0u);
        counts[o0] = c0 + 1;
        counts[o1] = c1 + 1;
    };
    for_each_face_row<dim_kind, partial>(
        v, vc, r0, r1, [&](uint32_t q0, uint32_t p0, uint32_t cols) __attribute__((always_inline)) {
            pos0 = p0;
            const tt_l1_ptr int32_t* __restrict__ ip = idx + q0;
            if (partial && cols != 16) {  // partial_tiles: a face row ending mid-face (the index's last tile column)
#pragma GCC unroll 1
                for (uint32_t cc = 0; cc < cols; ++cc) {
                    ++counts[owner(ip[cc], cc)];
                }
                return;
            }
            int32_t e0 = ip[0], e1 = ip[1];
#pragma GCC unroll 1
            for (uint32_t cc = 2; cc < 16; cc += 2) {
                const uint32_t o0 = owner(e0, cc - 2), o1 = owner(e1, cc - 1);
                e0 = ip[cc];
                e1 = ip[cc + 1];
                dest_rmw::compiler_barrier();  // the next loads issue before the counters' (GCC would sink them)
                bump(o0, o1);
            }
            bump(owner(e0, 14), owner(e1, 15));
        });
}

// place pass for rows [r0, r1) of one index tile: per element the route of count_tile, the element offset in its
// owner's image and the record into its bucket at the owner's cursor (two elements per step, pipelined as in
// count_tile).
template <uint32_t dim_kind, bool src_is_value, typename elem_t, bool compact, uint32_t unit_log2, bool partial>
__attribute__((noinline)) void place_tile(
    const tt_l1_ptr int32_t* __restrict__ idx,
    const tt_l1_ptr elem_t* __restrict__ sv,
    uint32_t v,
    uint32_t vc,
    uint32_t r0,
    uint32_t r1,
    uint32_t base,
    const RouteGeom& geom,
    tt_l1_ptr uint32_t* __restrict__ cur,
    tt_l1_ptr uint32_t* __restrict__ buckets) {
    using Rec = RecordFormat<compact>;
    const RouteGeom rg = geom;
    // the owner and the element offset in its image of an element (column cc of its face row)
    auto route = [&](int32_t e, uint32_t pos0, uint32_t cc, uint32_t& o, uint32_t& l) __attribute__((always_inline)) {
        const uint32_t p = clamp_entry(e, rg.d_last);
        const uint32_t g = x_page<dim_kind>(base, p, rg);
        if constexpr (unit_log2 == TILE_ELEMS_LOG2) {
            o = owner_of(g, rg.magic);
            l = ((g - o * rg.Q) << TILE_ELEMS_LOG2) | x_pos<dim_kind>(pos0, p, cc);
        } else {
            const uint32_t id = (g << TILE_ELEMS_LOG2) | x_pos<dim_kind>(pos0, p, cc);
            o = owner_of(id >> unit_log2, rg.magic);
            l = id - ((o * rg.Q) << unit_log2);
        }
    };
    auto put = [&](uint32_t o0, uint32_t l0, uint32_t v0, uint32_t o1, uint32_t l1, uint32_t v1)
                   __attribute__((always_inline)) {
                       const uint32_t a0 = cur[o0];
                       const uint32_t a1 = cur[o1] + (o0 == o1 ? 1u : 0u);
                       cur[o0] = a0 + 1;
                       cur[o1] = a1 + 1;
                       Rec::put(buckets, a0, l0, v0);
                       Rec::put(buckets, a1, l1, v1);
                   };
    for_each_face_row<dim_kind, partial>(
        v, vc, r0, r1, [&](uint32_t q0, uint32_t pos0, uint32_t cols) __attribute__((always_inline)) {
            const tt_l1_ptr int32_t* __restrict__ ip = idx + q0;
            const tt_l1_ptr elem_t* __restrict__ vp = sv + q0;
            if (partial && cols != 16) {  // partial_tiles: a face row ending mid-face (the index's last tile column)
#pragma GCC unroll 1
                for (uint32_t cc = 0; cc < cols; ++cc) {
                    uint32_t o, l;
                    route(ip[cc], pos0, cc, o, l);
                    Rec::put(buckets, cur[o]++, l, src_is_value ? rg.value : static_cast<uint32_t>(vp[cc]));
                }
                return;
            }
            int32_t e0 = ip[0], e1 = ip[1];
            uint32_t v0 = rg.value, v1 = rg.value;
            if constexpr (!src_is_value) {
                v0 = vp[0];
                v1 = vp[1];
            }
            uint32_t o0, l0, o1, l1;
#pragma GCC unroll 1
            for (uint32_t cc = 2; cc < 16; cc += 2) {
                route(e0, pos0, cc - 2, o0, l0);
                route(e1, pos0, cc - 1, o1, l1);
                const uint32_t w0 = v0, w1 = v1;
                e0 = ip[cc];
                e1 = ip[cc + 1];
                if constexpr (!src_is_value) {
                    v0 = vp[cc];
                    v1 = vp[cc + 1];
                }
                dest_rmw::compiler_barrier();  // the next loads issue before the cursors' (GCC would sink them)
                put(o0, l0, w0, o1, l1, w1);
            }
            route(e0, pos0, 14, o0, l0);
            route(e1, pos0, 15, o1, l1);
            put(o0, l0, v0, o1, l1, v1);
        });
}

// Router p's bucket cursors from every router's counts (cnt + q * M): bucket vo starts at the exclusive prefix of the
// counts summed over the routers, padded to whole granules; router p's records follow those of routers < p. The last
// router (TABLE_ROUTER: a TRISC when there are any, off the read-issuing RISCs) also writes the table entry {bucket
// address, count}. p is compile-time: per owner P independent loads and adds, no selects. noinline: its own register
// allocation (see count_tile). Measured on topp_mask (~41 cycles per owner): pipelining the next owner's loads was
// slower (register pressure), and so was building every router's cursors for 1 / P of the owners plus a round for the
// range totals (stores to distinct 16-B lines cost ~10 cycles each), and so was splitting the table by owner range.
template <uint32_t P>
constexpr uint32_t table_router() {
    return P - 1;
}
template <bool compact, uint32_t P, uint32_t p>
__attribute__((noinline)) void router_cursors(
    const tt_l1_ptr uint32_t* __restrict__ cnt,
    tt_l1_ptr uint32_t* __restrict__ cur,
    tt_l1_ptr uint32_t* __restrict__ table,  // used by the table router only
    uint32_t buckets_l1,
    uint32_t M) {
    using Rec = RecordFormat<compact>;
    uint32_t base = 0;
#pragma GCC unroll 1
    for (uint32_t vo = 0; vo < M; ++vo) {
        uint32_t c[P];
#pragma GCC unroll 5
        for (uint32_t q = 0; q < P; ++q) {
            c[q] = cnt[q * M + vo];
        }
        uint32_t before = 0;
#pragma GCC unroll 5
        for (uint32_t q = 0; q < p; ++q) {
            before += c[q];
        }
        uint32_t total = before;
#pragma GCC unroll 5
        for (uint32_t q = p; q < P; ++q) {
            total += c[q];
        }
        cur[vo] = base + before;
        if constexpr (p == table_router<P>()) {
            table[TABLE_ENTRY_WORDS * vo] = buckets_l1 + base * Rec::bytes;
            table[TABLE_ENTRY_WORDS * vo + 1] = total;
        }
        base += Rec::round_up(total);  // the next bucket starts on a 16-B granule
    }
}

// router_cursors for fixed regions (ct::fixed): owner vo's records go to its region (record slots vo * rw + header,
// then those of routers < p) when their total fits the region's C slots; else to a variable bucket in the spill area
// after the M regions (granule-padded, in owner order: the same prefix on every router). The table router writes every
// region header, {total} or {SPILL_BIT | total, bucket address}. Only an owner over capacity pays a second read.
template <bool compact, uint32_t P, uint32_t p>
__attribute__((noinline)) void region_cursors(
    const tt_l1_ptr uint32_t* __restrict__ cnt,
    tt_l1_ptr uint32_t* __restrict__ cur,
    tt_l1_ptr uint32_t* __restrict__ regions,  // cb_buckets; headers written by the table router only
    uint32_t regions_l1,
    uint32_t C,
    uint32_t M) {
    using Rec = RecordFormat<compact>;
    constexpr uint32_t hdr_recs = REGION_HDR_BYTES / Rec::bytes;
    const uint32_t rw = hdr_recs + C;  // region stride in records
    uint32_t spill = M * rw;           // the spill area, after the regions
    uint32_t base = hdr_recs;          // region vo's first record slot
#pragma GCC unroll 1
    for (uint32_t vo = 0; vo < M; ++vo) {
        uint32_t c[P];
#pragma GCC unroll 5
        for (uint32_t q = 0; q < P; ++q) {
            c[q] = cnt[q * M + vo];
        }
        uint32_t before = 0;
#pragma GCC unroll 5
        for (uint32_t q = 0; q < p; ++q) {
            before += c[q];
        }
        uint32_t total = before;
#pragma GCC unroll 5
        for (uint32_t q = p; q < P; ++q) {
            total += c[q];
        }
        tt_l1_ptr uint32_t* h = regions + (base - hdr_recs) * Rec::words;
        if (total <= C) {
            cur[vo] = base + before;
            if constexpr (p == table_router<P>()) {
                h[0] = total;
            }
        } else {
            cur[vo] = spill + before;
            if constexpr (p == table_router<P>()) {
                h[0] = SPILL_BIT | total;
                h[1] = regions_l1 + spill * Rec::bytes;
            }
            spill += Rec::round_up(total);
        }
        base += rw;
    }
}

// --- one router's shared state ----------------------------------------------------------------------------------
// Everything a router needs to walk its slice: the geometry from the args, the slice, its slots and the count /
// cursor arrays. `p` is this router; slot regions are per router (router q's tiles land in region q, k-th tile of its
// slice in slot k of the current block).
template <uint32_t P, uint32_t p>
struct Router {
    static constexpr uint32_t dim_kind = get_compile_time_arg_val(ct::dim_kind);
    static constexpr bool src_is_value = get_compile_time_arg_val(ct::src_is_value) != 0;
    static constexpr bool compact = get_compile_time_arg_val(ct::compact) != 0;
    static constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::face_bytes);
    static constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::face_row_bytes);
    static constexpr uint32_t face_rows = face_bytes / face_row_bytes;  // 16
    static constexpr uint32_t elem_bytes = face_row_bytes / face_rows;  // 2 (bf16)
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    static_assert(!compact || elem_bytes == 2, "compact records carry 16-bit values");
    static constexpr uint32_t unit_log2 = get_compile_time_arg_val(ct::owner_unit_log2);
    static constexpr bool partial_cols = get_compile_time_arg_val(ct::partial_cols) != 0;

    uint32_t s_begin;
    uint32_t s_count;
    uint32_t unit_rows;
    uint32_t H_i;
    uint32_t Wv_i;
    uint32_t Ht_x;
    uint32_t M;
    uint32_t block_tiles;
    uint32_t idx_slot_bytes;
    uint32_t src_slot_bytes;
    RouteGeom geom;
    TileWalk walk;
    Slice slice;
    tt_l1_ptr uint32_t* cnt;  // every router's counts (M words each), then every router's cursors
    tt_l1_ptr uint32_t* buckets;

    void init() {
        s_begin = get_arg_val<uint32_t>(core_arg::s_begin);
        s_count = get_arg_val<uint32_t>(core_arg::s_count);
        unit_rows = get_common_arg_val<uint32_t>(common_arg::slice_unit_rows);
        H_i = get_common_arg_val<uint32_t>(common_arg::H_i);
        Wv_i = get_common_arg_val<uint32_t>(common_arg::Wv_i);
        Ht_x = get_common_arg_val<uint32_t>(common_arg::Ht_x);
        M = get_common_arg_val<uint32_t>(common_arg::num_owners);
        block_tiles = get_common_arg_val<uint32_t>(common_arg::block_tiles);
        idx_slot_bytes = get_common_arg_val<uint32_t>(common_arg::idx_slot_bytes);
        src_slot_bytes = get_common_arg_val<uint32_t>(common_arg::src_slot_bytes);
        geom = RouteGeom{
            get_common_arg_val<uint32_t>(common_arg::Wt_x),
            get_common_arg_val<uint32_t>(common_arg::dstride_tiles),
            static_cast<int32_t>(get_common_arg_val<uint32_t>(common_arg::D)) - 1,
            get_common_arg_val<uint32_t>(common_arg::owner_magic),
            get_common_arg_val<uint32_t>(common_arg::owner_tiles),
            get_common_arg_val<uint32_t>(common_arg::value_bits)};
        walk.Ht_i = get_common_arg_val<uint32_t>(common_arg::Ht_i);
        walk.Wt_i = get_common_arg_val<uint32_t>(common_arg::Wt_i);
        walk.lead.load();
        slice = slice_of<P>(p, s_count, unit_rows);
        cnt = reinterpret_cast<tt_l1_ptr uint32_t*>(cb_l1(get_compile_time_arg_val(ct::cb_counts)));
        buckets = reinterpret_cast<tt_l1_ptr uint32_t*>(cb_l1(get_compile_time_arg_val(ct::cb_buckets)));
    }
    Slice slice_of_router(uint32_t q) const { return slice_of<P>(q, s_count, unit_rows); }
    // router q's slot regions
    uint32_t idx_l1(uint32_t q) const {
        return cb_l1(get_compile_time_arg_val(ct::cb_index_block)) + q * block_tiles * idx_slot_bytes;
    }
    uint32_t src_l1(uint32_t q) const {
        return cb_l1(get_compile_time_arg_val(ct::cb_src_block)) + q * block_tiles * src_slot_bytes;
    }
    tt_l1_ptr uint32_t* my_cnt() const { return cnt + p * M; }
    tt_l1_ptr uint32_t* my_cur() const { return cnt + (P + p) * M; }

    // x's tile page of the element with entry 0 of the walk's current tile (by dim kind)
    uint32_t tile_base() const {
        const uint32_t lb_x = walk.lead.lb_x;
        if constexpr (dim_kind == COLS) {
            return (lb_x * Ht_x + walk.ht) * geom.Wt_x;
        } else if constexpr (dim_kind == ROWS) {
            return lb_x * Ht_x * geom.Wt_x + walk.wt;
        } else {
            return (lb_x * Ht_x + walk.ht) * geom.Wt_x + walk.wt;
        }
    }
    // valid columns of the walk's current index tile (its last tile column may end mid-tile)
    uint32_t tile_cols() const { return partial_cols && walk.wt + 1 == walk.Wt_i ? Wv_i : 32u; }

    // count / place the walk's current tile, k-th of this router's slice, from slot t of its region
    void count_one(uint32_t t, uint32_t k) {
        count_tile<dim_kind, unit_log2, partial_cols>(
            reinterpret_cast<const tt_l1_ptr int32_t*>(idx_l1(p) + t * idx_slot_bytes),
            tile_valid_rows(H_i, walk.ht),
            tile_cols(),
            slice.row_lo(k),
            slice.row_hi(k),
            tile_base(),
            geom,
            my_cnt());
    }
    void place_one(uint32_t t, uint32_t k) {
        place_tile<dim_kind, src_is_value, elem_t, compact, unit_log2, partial_cols>(
            reinterpret_cast<const tt_l1_ptr int32_t*>(idx_l1(p) + t * idx_slot_bytes),
            reinterpret_cast<const tt_l1_ptr elem_t*>(src_l1(p) + t * src_slot_bytes),
            tile_valid_rows(H_i, walk.ht),
            tile_cols(),
            slice.row_lo(k),
            slice.row_hi(k),
            tile_base(),
            geom,
            my_cur(),
            buckets);
    }
    // the whole slice from its slots (one block: every tile of the slice is in L1)
    template <bool place>
    void walk_slice() {
        walk.seek(s_begin + slice.first);
        for (uint32_t k = 0; k < slice.tiles; ++k) {
            if constexpr (place) {
                place_one(k, k);
            } else {
                count_one(k, k);
            }
            walk.step();
        }
    }
    void zero_counts() {
        tt_l1_ptr uint32_t* c = my_cnt();
        for (uint32_t vo = 0; vo < M; ++vo) {
            c[vo] = 0;
        }
    }
    // this router's counts are final: wait for every router's, then derive the cursors (the last: also the table)
    void exchange_counts() {
        {
            SCATTER_ZONE("s_xchg");
            sem_post(SEM_PHASE + p, PHASE_COUNTED);
            for (uint32_t q = 0; q < P; ++q) {
                sem_wait_ge(SEM_PHASE + q, PHASE_COUNTED);
            }
        }
        SCATTER_ZONE("s_cursors");
        if constexpr (get_compile_time_arg_val(ct::fixed) != 0) {
            region_cursors<compact, P, p>(
                cnt,
                my_cur(),
                buckets,
                cb_l1(get_compile_time_arg_val(ct::cb_buckets)),
                get_common_arg_val<uint32_t>(common_arg::region_records),
                M);
        } else {
            router_cursors<compact, P, p>(
                cnt,
                my_cur(),
                reinterpret_cast<tt_l1_ptr uint32_t*>(cb_l1(get_compile_time_arg_val(ct::cb_table))),
                cb_l1(get_compile_time_arg_val(ct::cb_buckets)),
                M);
        }
        dest_rmw::compiler_barrier();
    }
};

// A TRISC router (p >= 2): no NoC. Its slice's index rows were read by router issuer_of(p) (SEM_LANDED); its src rows
// have landed once that router posted "counted" (it waits for every read it issued first), which the count exchange
// waits for.
template <uint32_t P, uint32_t p>
inline void run_trisc_router() {
    Router<P, p> R;
    R.init();
    R.zero_counts();
    {
        // group by group as each lands (the issuer posts the landed groups in order)
        const uint32_t G = get_common_arg_val<uint32_t>(common_arg::trisc_land_groups);
        R.walk.seek(R.s_begin + R.slice.first);
        for (uint32_t g = 0; g < G; ++g) {
            {
                SCATTER_ZONE("s_landwait");
                sem_wait_ge(SEM_LANDED + p - DM_ROUTERS, g + 1);
            }
            SCATTER_ZONE("s_count");
            const uint32_t k1 = land_group_begin(g + 1, R.slice.tiles, G);
            for (uint32_t k = land_group_begin(g, R.slice.tiles, G); k < k1; ++k) {
                R.count_one(k, k);
                R.walk.step();
            }
        }
    }
    R.exchange_counts();
    {
        SCATTER_ZONE("s_place");
        R.template walk_slice<true>();
    }
    dest_rmw::compiler_barrier();
    sem_post(SEM_PHASE + p, PHASE_PLACED);
}

}  // namespace scatter_route
