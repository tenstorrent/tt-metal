// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route): the owner role, shared by both data-movement RISCs of a core
// (R3). See scatter_route_args.hpp for the record format and the argument layout.
//
// Per virtual owner vo = round * num_cores + core_index (x tiles [vo * Q, vo * Q + Q), an image of tile_bytes per tile
// at natural offsets in cb_owner_image), each of the `riscs` owner RISCs (role 0: NCRISC / NoC0, role 1: BRISC /
// NoC1) takes a contiguous share of the senders and of the round's x tiles:
//   load_owner_image (dense regime) — one valid-row span read per x tile of its tile share. Round 0: NCRISC issues
//                       its share right after its sender half is placed (in the global barrier's shadow); BRISC (and
//                       every later round) right after its table pulls, so the reads land under its bucket pulls. The
//                       touched-only regime reads nothing up front.
//   pull_records      — the table entry {bucket address, count} of vo from each sender of its share (one 16-B read
//                       each, under their own transaction id: one wait that skips the image reads), then the buckets,
//                       chunked through its part of cb_owner_recv (each sender adds at most one piece per flush;
//                       whole 16-B granules, RecordFormat). Fixed regions (ct::fixed): region vo of each sender
//                       instead, header and records in one read, recv_regions per flush (dense: applied from the
//                       headers, by region with the helpers; touched-only: each region one piece); a spilled region's
//                       bucket is pulled as above (dense: after every region; touched-only: in sender order, through
//                       the spill chunk before the regions).
//   apply_records     — per flush: (touched-only) a bitmap of touched face rows, each newly touched face row read from
//                       x into its natural place in the image (one barrier); then one RISC-V store per record into
//                       the image (bits only, never the unpacker / packer; a duplicate leaves one of its values). Two
//                       RISCs store into one image concurrently: halfword / word stores of distinct elements never
//                       mix, and a duplicate still leaves one whole colliding value.
//   write_back        — dense: the exact face-row runs of each tile's valid rows (a partial tile: 2 writes, 3 past 16
//                       rows; a full tile: one), whatever the read moved — DRAM writes are byte-bound while reads are
//                       request-bound (perf experiment sc_tight_dram), so the image read stays one span and the
//                       write-back goes tight; the padding rows the span read are never written back, so x's padding
//                       keeps its bits. Touched-only: the runs of touched face rows of each tile. Every x byte belongs
//                       to exactly one (core, RISC), so no two write the same face row.
// Two owner RISCs meet twice per round over the core's two signal CBs: "x landed" (both shares of the image are in L1
// before any record is applied: a record may land in either share) and "applied" (every record is in the image before
// either share is written back). Round 0 also opens with the writer's "go" to the reader (the global barrier passed).
// The touched-only regime keeps one owner RISC (BRISC): its first-touch reads key on one bitmap, which two RISCs
// would race on (a second read of a face row could land after a record was applied).
//
// Reductions (R4, CT reduce_op != NONE; regime dest_rmw_reduce, records routed as for a plain write): always the
// touched-only regime, so one RISC applies every record of an element (no read-modify-write race). A newly touched
// face row also zeroes its 16 term counts; each record combines into its element's float32 accumulator word
// (reduce_piece; the first term starts from x's value with include_self, else the identity — reduce_math.hpp); before
// the write-back every touched face row rounds its counted elements once into the image (reduce_finish_face_row).
// Elements no record hit keep their bits: only counted elements are rewritten.

#pragma once

#include <cstdint>
#include <type_traits>

#include "dest_rmw.hpp"
#include "reduce_math.hpp"
#include "scatter_route_apply.hpp"
#include "scatter_route_args.hpp"
#include "scatter_route_sender.hpp"

namespace scatter_route {

// apply_records under a reduce: per record, its element's accumulator word combines the record's value (the first
// term starts from x's bits in the image with include_self, else the identity) and its term count grows.
template <typename elem_t, uint32_t elem, uint32_t op, bool include_self, bool compact>
__attribute__((noinline)) void reduce_piece(
    const tt_l1_ptr uint32_t* __restrict__ r,
    uint32_t n,
    uint32_t image_l1,
    tt_l1_ptr uint32_t* __restrict__ acc,
    tt_l1_ptr uint32_t* __restrict__ cnt) {
    using R = reduce_math::Reducer<elem, op>;
    const tt_l1_ptr elem_t* __restrict__ img = reinterpret_cast<const tt_l1_ptr elem_t*>(image_l1);
#pragma GCC unroll 1
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t o, v;
        if constexpr (compact) {
            const uint32_t w = r[i];
            o = w >> COMPACT_OFFSET_BITS;
            v = w & ((1u << COMPACT_OFFSET_BITS) - 1u);
        } else {
            o = r[2 * i];
            v = r[2 * i + 1];
        }
        const uint32_t c = cnt[o];
        const uint32_t a = c != 0 ? acc[o] : (include_self ? R::widen(img[o]) : R::identity());
        acc[o] = R::combine(a, R::widen(v));
        cnt[o] = c + 1;
    }
}

// A touched face row's counted elements, rounded once into the image (terms: the records, plus x's own value).
template <typename elem_t, uint32_t elem, uint32_t op, bool include_self>
__attribute__((noinline)) void reduce_finish_face_row(
    uint32_t fr,
    uint32_t image_l1,
    const tt_l1_ptr uint32_t* __restrict__ acc,
    const tt_l1_ptr uint32_t* __restrict__ cnt) {
    using R = reduce_math::Reducer<elem, op>;
    tt_l1_ptr elem_t* __restrict__ img = reinterpret_cast<tt_l1_ptr elem_t*>(image_l1);
    const uint32_t o0 = fr << FACE_ROW_ELEMS_LOG2;
    for (uint32_t j = 0; j < (1u << FACE_ROW_ELEMS_LOG2); ++j) {
        const uint32_t c = cnt[o0 + j];
        if (c != 0) {
            img[o0 + j] = static_cast<elem_t>(R::finish(acc[o0 + j], c + (include_self ? 1u : 0u)));
        }
    }
}

// The rectangle's cores in row-major order from core s, walked without a division: NoC coordinates of core s.
struct CoreCursor {
    uint32_t rect_w;
    uint32_t col;
    uint32_t row;
    uint32_t x;
    uint32_t y;
    void start(uint32_t w, uint32_t s) {
        rect_w = w;
        col = s % w;
        row = s / w;
        load();
    }
    void load() {
        x = get_common_arg_val<uint32_t>(common_arg::core_xy + col);
        y = get_common_arg_val<uint32_t>(common_arg::core_xy + rect_w + row);
    }
    void next() {
        if (++col == rect_w) {
            col = 0;
            ++row;
        }
        load();
    }
};

// x's tiles walked from tile g without a division: the valid-row span of each (its tile row's valid rows).
struct SpanWalk {
    uint32_t Wt_x;
    uint32_t Ht_x;
    uint32_t H_x;
    uint32_t wt;
    uint32_t ht;
    void seek(uint32_t g) {
        wt = g % Wt_x;
        ht = (g / Wt_x) % Ht_x;
    }
    uint32_t rows() const { return tile_valid_rows(H_x, ht); }
    void next() {
        if (++wt == Wt_x) {
            wt = 0;
            if (++ht == Ht_x) {
                ht = 0;
            }
        }
    }
};

constexpr uint32_t TABLE_TRID = 1;  // NoC read transaction id of the table pulls (the sender's ids are all retired)

// The contiguous share [begin, end) of `total` items taken by `role` of `parts` (the first part takes the larger half).
struct Share {
    uint32_t begin;
    uint32_t end;
};
inline Share share_of(uint32_t total, uint32_t role, uint32_t parts) {
    if (parts == 1) {
        return {0, total};
    }
    const uint32_t first = (total + 1) / 2;
    return role == 0 ? Share{0, first} : Share{first, total};
}

// A read of any length as single-packet reads (the single-packet path skips the generic read's burst loop: R8; every
// other read of the variant is one packet already). A bucket piece may exceed a packet (a large receive part).
inline void read_packets(uint64_t src, uint32_t dst, uint32_t bytes) {
    while (bytes > NOC_MAX_BURST_SIZE) {
        noc_async_read<NOC_MAX_BURST_SIZE>(src, dst, NOC_MAX_BURST_SIZE);
        src += NOC_MAX_BURST_SIZE;
        dst += NOC_MAX_BURST_SIZE;
        bytes -= NOC_MAX_BURST_SIZE;
    }
    noc_async_read<NOC_MAX_BURST_SIZE>(src, dst, bytes);
}

// The owner role of this RISC: `role` 0 (NCRISC, the reader kernel) or 1 (BRISC, the writer kernel), `riscs` owner
// RISCs per core (2: dense, both; 1: touched-only, BRISC alone). Called after this RISC's sender half (and, on BRISC,
// after the global barrier and the "go" to the reader).
template <uint32_t role, uint32_t riscs>
inline void run_owner() {
    static_assert(riscs == 1 || riscs == 2, "one or two owner RISCs");
    static_assert(riscs == 2 || role == 1, "a single owner RISC is the writer (BRISC)");
    constexpr bool dense = get_compile_time_arg_val(ct::dense) != 0;
    constexpr bool compact = get_compile_time_arg_val(ct::compact) != 0;
    using Rec = RecordFormat<compact>;
    static_assert(dense || riscs == 1, "touched-only owners are single-RISC (one first-touch bitmap)");
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::tile_bytes);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::face_bytes);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::face_row_bytes);
    constexpr uint32_t cb_owner_image = get_compile_time_arg_val(ct::cb_owner_image);
    constexpr uint32_t cb_owner_hdr = get_compile_time_arg_val(ct::cb_owner_hdr);
    constexpr uint32_t cb_owner_recv = get_compile_time_arg_val(ct::cb_owner_recv);
    constexpr uint32_t cb_owner_bitmap = get_compile_time_arg_val(ct::cb_owner_bitmap);
    constexpr uint32_t cb_owner_reduce = get_compile_time_arg_val(ct::cb_owner_reduce);
    constexpr uint32_t reduce_op = get_compile_time_arg_val(ct::reduce_op);
    constexpr bool include_self = get_compile_time_arg_val(ct::include_self) != 0;
    constexpr uint32_t elem_kind = get_compile_time_arg_val(ct::elem);
    constexpr bool reduce = reduce_op != reduce_math::NONE;
    static_assert(!reduce || (!dense && riscs == 1), "reductions run touched-only, one owner RISC per element");
    constexpr uint32_t cb_table = get_compile_time_arg_val(ct::cb_table);
    constexpr bool fixed = get_compile_time_arg_val(ct::fixed) != 0;  // fixed regions (scatter_route_args.hpp)
    constexpr uint32_t cb_to_other =
        get_compile_time_arg_val(role == 0 ? ct::cb_sync_to_writer : ct::cb_sync_to_reader);
    constexpr uint32_t cb_from_other =
        get_compile_time_arg_val(role == 0 ? ct::cb_sync_to_reader : ct::cb_sync_to_writer);
    constexpr auto index_args = TensorAccessorArgs<ct::accessors>();
    constexpr auto src_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    constexpr uint32_t face_rows = face_bytes / face_row_bytes;  // 16
    constexpr uint32_t elem_bytes = face_row_bytes / face_rows;  // 2 (bf16)
    constexpr uint32_t tile_face_rows = 4 * face_rows;           // 64 face rows per tile
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    // owners own units of 2^unit_log2 element ids (whole tiles, or face-row groups under a reduce: touched-only)
    constexpr uint32_t unit_log2 = get_compile_time_arg_val(ct::owner_unit_log2);
    // >= two face rows: an owner's first face row is even, so every first-touch face-row read lands at its DRAM
    // offset mod 64 (32-B bf16 face rows)
    static_assert(unit_log2 > FACE_ROW_ELEMS_LOG2 && unit_log2 <= TILE_ELEMS_LOG2, "a unit is >= two face rows");
    static_assert(!dense || unit_log2 == TILE_ELEMS_LOG2, "dense owners own whole tiles");
    constexpr uint32_t unit_face_rows_log2 = unit_log2 - FACE_ROW_ELEMS_LOG2;

    const uint32_t core_index = get_arg_val<uint32_t>(core_arg::core_index);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common_arg::x_addr);
    const uint32_t H_x = get_common_arg_val<uint32_t>(common_arg::H_x);
    const uint32_t Ht_x = get_common_arg_val<uint32_t>(common_arg::Ht_x);
    const uint32_t Wt_x = get_common_arg_val<uint32_t>(common_arg::Wt_x);
    const uint32_t x_units = get_common_arg_val<uint32_t>(common_arg::x_units);
    const uint32_t Q = get_common_arg_val<uint32_t>(common_arg::owner_tiles);
    const uint32_t M = get_common_arg_val<uint32_t>(common_arg::num_owners);
    const uint32_t R = get_common_arg_val<uint32_t>(common_arg::rounds);
    const uint32_t N = get_common_arg_val<uint32_t>(common_arg::num_cores);
    const uint32_t S = get_common_arg_val<uint32_t>(common_arg::num_senders);
    const uint32_t recv_records = get_common_arg_val<uint32_t>(common_arg::recv_records);  // per owner RISC (granules)
    const uint32_t rect_w = get_common_arg_val<uint32_t>(common_arg::rect_w);
    const uint32_t tight_rows = get_common_arg_val<uint32_t>(common_arg::tight_rows);

    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);

    const uint32_t image_l1 = get_write_ptr(cb_owner_image);
    // cb_owner_hdr: S table entries (16 B each, each RISC fills its senders' slots), then each RISC's pending pieces
    // (fixed regions, dense: the entries of the spilled buckets, written from the region headers)
    const uint32_t hdr_l1 = get_write_ptr(cb_owner_hdr);
    tt_l1_ptr uint32_t* hdr = reinterpret_cast<tt_l1_ptr uint32_t*>(hdr_l1);
    tt_l1_ptr uint32_t* pending =
        reinterpret_cast<tt_l1_ptr uint32_t*>(hdr_l1 + S * TABLE_ENTRY_BYTES + (riscs == 2 ? role : 0) * S * 8);
    const uint32_t recv_l1 =
        get_write_ptr(cb_owner_recv) + (riscs == 2 ? role : 0) * recv_records * Rec::bytes;  // this RISC's part
    const tt_l1_ptr uint32_t* recv = reinterpret_cast<const tt_l1_ptr uint32_t*>(recv_l1);
    tt_l1_ptr uint32_t* bitmap = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(cb_owner_bitmap));
    // reduce: one accumulator word per image element, then one term count per element (Q units of 2^unit_log2
    // elements: the host sizes cb_owner_reduce for exactly that; Perf 2 fixed an offset of whole tiles here, which put
    // the counts past the CB with sub-tile units)
    tt_l1_ptr uint32_t* red_acc = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(cb_owner_reduce));
    tt_l1_ptr uint32_t* red_cnt = red_acc + (Q << unit_log2);
    const uint32_t table_l1 = get_write_ptr(cb_table);  // the same address on every core of the rectangle

    const Share senders = share_of(S, role, riscs);
    // fixed regions: a region's stride in records; the bucket pulls' room in the receive part (touched-only: the spill
    // chunk, then the regions; dense: the regions, then the spilled buckets through the whole part)
    const uint32_t rw =
        fixed ? REGION_HDR_BYTES / Rec::bytes + get_common_arg_val<uint32_t>(common_arg::region_records) : 0u;
    const uint32_t pull_cap = fixed && !dense ? get_common_arg_val<uint32_t>(common_arg::spill_records) : recv_records;

    // R8 apply helpers (dense, both owner RISCs): the TRISCs apply part of every flush (scatter_route_apply.hpp)
    constexpr uint32_t appliers = (dense && riscs == 2) ? get_compile_time_arg_val(ct::appliers) : 0u;
    constexpr uint32_t dm_parts = get_compile_time_arg_val(ct::apply_dm_parts);
    constexpr uint32_t parts = dm_parts + appliers;
    const ApplyLayout apply_layout{hdr_l1, S};
    uint32_t published = 0;  // items this RISC has published to the helpers
    // every helper has finished this RISC's items so far (its receive part and descriptor slot are free again)
    auto helpers_done = [&]() {
        if constexpr (appliers > 0) {
            SCATTER_ZONE("o_helpwait");
            for (uint32_t h = 0; h < appliers; ++h) {
                volatile tt_l1_ptr uint32_t* a = apply_layout.ack(h, role);
                while (true) {
                    invalidate_l1_cache();
                    if (*a >= published) {
                        break;
                    }
                }
            }
            fence();
            invalidate_l1_cache();
            dest_rmw::compiler_barrier();
        }
    };
    auto publish = [&](uint32_t kind, uint32_t n, uint32_t total) {
        if constexpr (appliers > 0) {
            helpers_done();
            volatile tt_l1_ptr uint32_t* d = apply_layout.desc(role);
            d[0] = kind;
            d[1] = n;
            d[2] = total;
            ++published;
            sem_post(SEM_PHASE + role, PHASE_PLACED + published);
        }
    };
    SpanWalk span_walk{Wt_x, Ht_x, H_x, 0, 0};

    // the valid-row spans of x tiles [t0, t1) into their image slots (image tile 0 = x tile `base`)
    auto load_image = [&](uint32_t base, uint32_t t0, uint32_t t1) {
        span_walk.seek(t0);
        for (uint32_t g = t0; g < t1; ++g) {
            const uint32_t slot = image_l1 + (g - base) * tile_bytes;
            for_each_rows_transfer<face_bytes, face_row_bytes>(
                span_walk.rows(), tight_rows, [&](uint32_t offset, uint32_t bytes) {
                    noc_async_read<NOC_MAX_BURST_SIZE>(x.get_noc_addr(g, offset), slot + offset, bytes);
                });
            span_walk.next();
        }
    };
    // both owner RISCs meet: this one's step is done (its stores / reads are in L1), then the other's
    auto meet = [&]() {
        if constexpr (riscs == 2) {
            invalidate_l1_cache();  // this RISC's stores reach L1 before the signal
            signal(cb_to_other);
            await(cb_from_other);
            invalidate_l1_cache();
            dest_rmw::compiler_barrier();
        }
    };

    // this RISC's x units [m0, m1) of virtual owner vo's units [t0, t1): read (dense: tiles) and written back
    auto owner_tiles = [&](uint32_t vo, uint32_t& t0, uint32_t& t1, uint32_t& m0, uint32_t& m1) {
        t0 = vo * Q;
        t1 = t0 + Q < x_units ? t0 + Q : x_units;
        const Share tiles = share_of(t1 - t0, role, riscs);
        m0 = t0 + tiles.begin;
        m1 = t0 + tiles.end;
    };
    uint32_t t0, t1, m0, m1;

    // the reader (with two owner RISCs) loads its round-0 image share in the global barrier's shadow, then waits for
    // the writer's "go" (pushed once per core, owner or not)
    constexpr bool early_reader = riscs == 2 && role == 0;
    if constexpr (early_reader) {
        if (dense && core_index < M) {
            SCATTER_ZONE("o_xissue");
            owner_tiles(core_index, t0, t1, m0, m1);
            load_image(t0, m0, m1);
        }
        SCATTER_ZONE("o_go");
        await(cb_from_other);
    }

    for (uint32_t round = 0; round < R; ++round) {
        const uint32_t vo = round * N + core_index;
        if (vo >= M) {
            break;
        }
        owner_tiles(vo, t0, t1, m0, m1);
        // touched-only: one bitmap bit per face row of the owner's units; global face row of local fr = base_fr + fr
        const uint32_t base_fr = t0 << unit_face_rows_log2;
        const uint32_t owner_fr = (t1 - t0) << unit_face_rows_log2;
        const uint32_t bitmap_words = (owner_fr + 31) >> 5;
        if constexpr (!dense) {
            for (uint32_t w = 0; w < bitmap_words; ++w) {
                bitmap[w] = 0;
            }
        }

        // pull_records: the table entries of this RISC's senders, tagged with their own transaction id so their wait
        // does not also wait for the reader's round-0 image reads (those land by the first flush). Fixed regions: no
        // table (the region headers carry the counts), so the image share below goes out first
        CoreCursor core;
        if constexpr (!fixed) {
            SCATTER_ZONE("o_table");
            set_read_trid(Noc(), TABLE_TRID);
            core.start(rect_w, senders.begin);
            for (uint32_t s = senders.begin; s < senders.end; ++s, core.next()) {
                noc_async_read<NOC_MAX_BURST_SIZE>(
                    get_noc_addr(core.x, core.y, table_l1 + vo * TABLE_ENTRY_BYTES),
                    hdr_l1 + s * TABLE_ENTRY_BYTES,
                    TABLE_ENTRY_BYTES);
            }
            set_read_trid(Noc(), 0);
            async_read_barrier_with_trid(Noc(), TABLE_TRID);
        }
        invalidate_l1_cache();
        dest_rmw::compiler_barrier();
        // this RISC's image share after its table (issued first, its DRAM reads would queue ahead of the table's);
        // the reader's round 0 is already in flight. Fixed regions: first, its reads land under the region reads
        if constexpr (dense) {
            if (!early_reader || round > 0) {
                SCATTER_ZONE("o_xissue");
                load_image(t0, m0, m1);
            }
        }

        uint32_t cursor = 0;     // records in this RISC's part of cb_owner_recv (whole granules)
        uint32_t pieces = 0;     // pending pieces {first record, count}
        bool image_met = false;  // both image shares are in L1 (the "x landed" meeting)
        auto image_ready = [&]() {
            if (!image_met) {
                noc_async_read_barrier();  // this RISC's share has landed
                meet();
                image_met = true;
            }
        };

        // apply_records for the pending pieces
        auto flush = [&]() {
            if (pieces == 0) {
                return;
            }
            {
                SCATTER_ZONE("o_pullwait");
                noc_async_read_barrier();
                invalidate_l1_cache();
                dest_rmw::compiler_barrier();
                image_ready();
            }
            if constexpr (!dense) {  // touched-only: read each newly touched face row first
                for (uint32_t pc = 0; pc < pieces; ++pc) {
                    const tt_l1_ptr uint32_t* r = recv + Rec::words * pending[2 * pc];
                    const uint32_t n = pending[2 * pc + 1];
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t fr = Rec::offset(r, i) >> FACE_ROW_ELEMS_LOG2;
                        const uint32_t bit = 1u << (fr & 31);
                        if ((bitmap[fr >> 5] & bit) == 0) {
                            bitmap[fr >> 5] |= bit;
                            if constexpr (reduce) {
                                for (uint32_t j = 0; j < (1u << FACE_ROW_ELEMS_LOG2); ++j) {
                                    red_cnt[(fr << FACE_ROW_ELEMS_LOG2) + j] = 0;
                                }
                            }
                            const uint32_t gfr = base_fr + fr;
                            noc_async_read<NOC_MAX_BURST_SIZE>(
                                x.get_noc_addr(gfr / tile_face_rows, (gfr % tile_face_rows) * face_row_bytes),
                                image_l1 + fr * face_row_bytes,
                                face_row_bytes);
                        }
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                dest_rmw::compiler_barrier();
            }
            if constexpr (appliers > 0) {  // this RISC's share; the helpers apply the rest
                uint32_t total = 0;
                for (uint32_t pc = 0; pc < pieces; ++pc) {
                    total += pending[2 * pc + 1];
                }
                publish(APPLY_FLUSH, pieces, total);
                {
                    SCATTER_ZONE("o_apply");
                    const Range rg = applier_range(total, 0, dm_parts, parts);
                    apply_records_range<elem_t, compact>(recv, pending, pieces, rg.lo, rg.hi, image_l1);
                }
                helpers_done();  // the receive part may be refilled
            } else {
                SCATTER_ZONE("o_apply");
                for (uint32_t pc = 0; pc < pieces; ++pc) {
                    if constexpr (reduce) {
                        reduce_piece<elem_t, elem_kind, reduce_op, include_self, compact>(
                            recv + Rec::words * pending[2 * pc], pending[2 * pc + 1], image_l1, red_acc, red_cnt);
                    } else {
                        apply_piece<elem_t, compact>(
                            recv + Rec::words * pending[2 * pc], pending[2 * pc + 1], image_l1);
                    }
                }
            }
            dest_rmw::compiler_barrier();
            pieces = 0;
            cursor = 0;
        };

        // pull_records, one bucket {address, count} of the sender at NoC (x, y): chunked through this RISC's receive
        // part from its start, pull_cap records (each chunk one pending piece; whole 16-B granules)
        auto pull_bucket = [&](uint32_t x, uint32_t y, uint32_t addr, uint32_t count) {
            while (count != 0) {
                const uint32_t room = pull_cap - cursor;  // whole granules
                if (room == 0) {
                    flush();
                    continue;
                }
                const uint32_t chunk = count < room ? count : room;
                const uint32_t slots = Rec::round_up(chunk);  // whole 16-B granules (a padded bucket's spare)
                read_packets(get_noc_addr(x, y, addr), recv_l1 + cursor * Rec::bytes, slots * Rec::bytes);
                pending[2 * pieces] = cursor;
                pending[2 * pieces + 1] = chunk;
                ++pieces;
                cursor += slots;
                addr += chunk * Rec::bytes;
                count -= chunk;
            }
        };

        // fixed regions: region vo of each sender of this RISC's share, recv_regions per flush, header and records in
        // one read. Dense: applied straight from the headers, split by region with the helpers (APPLY_REGIONS); a
        // spilled region's bucket is recorded {address, count, sender} in this RISC's table entries and pulled after
        // every region (plain writes: any order). Touched-only: each region one piece, a spilled bucket pulled in its
        // place through the spill chunk before the regions (a reduce combines in index order).
        uint32_t spills = 0;
        if constexpr (fixed) {
            const uint32_t region_bytes = rw * Rec::bytes;
            const uint32_t region_l1 = get_write_ptr(get_compile_time_arg_val(ct::cb_buckets)) + vo * region_bytes;
            const uint32_t recv_regions = get_common_arg_val<uint32_t>(common_arg::recv_regions);
            const uint32_t part_l1 = recv_l1 + (dense ? 0u : pull_cap * Rec::bytes);  // the regions' place
            const tt_l1_ptr uint32_t* part = reinterpret_cast<const tt_l1_ptr uint32_t*>(part_l1);
            core.start(rect_w, senders.begin);
            for (uint32_t s = senders.begin; s < senders.end;) {
                const uint32_t s_first = s;
                uint32_t n = 0;
                {
                    SCATTER_ZONE("o_regions");
                    for (; n < recv_regions && s < senders.end; ++n, ++s, core.next()) {
                        read_packets(get_noc_addr(core.x, core.y, region_l1), part_l1 + n * region_bytes, region_bytes);
                    }
                }
                {
                    SCATTER_ZONE("o_pullwait");
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    dest_rmw::compiler_barrier();
                    if constexpr (dense) {
                        image_ready();
                    }
                }
                if constexpr (dense) {
                    const uint32_t rw_words = rw * Rec::words;
                    if constexpr (appliers > 0) {
                        publish(APPLY_REGIONS, n, rw_words);
                    }
                    {
                        SCATTER_ZONE("o_apply");
                        const Range rg = applier_range(n, 0, dm_parts, parts);
                        apply_regions<elem_t, compact>(part_l1, rg.lo, rg.hi, rw_words, image_l1);
                    }
                    for (uint32_t r = 0; r < n; ++r) {  // in the helpers' shadow
                        const tt_l1_ptr uint32_t* h = part + r * rw_words;
                        if ((h[0] & SPILL_BIT) != 0) {
                            tt_l1_ptr uint32_t* e = hdr + TABLE_ENTRY_WORDS * (senders.begin + spills++);
                            e[0] = h[1];
                            e[1] = h[0] & ~SPILL_BIT;
                            e[2] = s_first + r;
                        }
                    }
                    helpers_done();  // the receive part may be refilled
                } else {
                    for (uint32_t r = 0; r < n; ++r) {
                        const tt_l1_ptr uint32_t* h = part + r * rw * Rec::words;
                        const uint32_t w0 = h[0];
                        if ((w0 & SPILL_BIT) == 0) {
                            if (w0 != 0) {
                                pending[2 * pieces] = pull_cap + r * rw + REGION_HDR_BYTES / Rec::bytes;
                                pending[2 * pieces + 1] = w0;
                                ++pieces;
                            }
                            continue;
                        }
                        const uint32_t addr = h[1];
                        flush();  // the regions before it first
                        SCATTER_ZONE("o_pullissue");
                        CoreCursor sender;
                        sender.start(rect_w, s_first + r);
                        pull_bucket(sender.x, sender.y, addr, w0 & ~SPILL_BIT);
                        flush();
                    }
                    flush();
                }
            }
        }

        // pull_records: the buckets of this RISC's senders (fixed regions, dense: the spilled ones)
        if constexpr (!fixed) {
            SCATTER_ZONE("o_pullissue");
            core.start(rect_w, senders.begin);
            for (uint32_t s = senders.begin; s < senders.end; ++s, core.next()) {
                pull_bucket(core.x, core.y, hdr[TABLE_ENTRY_WORDS * s], hdr[TABLE_ENTRY_WORDS * s + 1]);
            }
        } else if (spills != 0) {
            SCATTER_ZONE("o_pullissue");
            for (uint32_t k = 0; k < spills; ++k) {
                const tt_l1_ptr uint32_t* e = hdr + TABLE_ENTRY_WORDS * (senders.begin + k);
                CoreCursor sender;
                sender.start(rect_w, e[2]);
                pull_bucket(sender.x, sender.y, e[0], e[1]);
            }
        }
        flush();
        publish(APPLY_ROUND_END, 0, 0);  // the helpers move on (before the meeting the other owner RISC may wait in)
        {
            SCATTER_ZONE("o_meet");
            image_ready();  // a RISC with no records still meets (the other may have applied into its share)
            meet();         // "applied": every record of the round is in the image
        }

        // reduce: every touched face row rounds its counted elements into the image
        if constexpr (reduce) {
            SCATTER_ZONE("o_finish");
            for (uint32_t w = 0; w < bitmap_words; ++w) {
                uint32_t word = bitmap[w];
                while (word != 0) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctz(word));
                    word &= word - 1;
                    reduce_finish_face_row<elem_t, elem_kind, reduce_op, include_self>(
                        32 * w + b, image_l1, red_acc, red_cnt);
                }
            }
            dest_rmw::compiler_barrier();
        }

        // write_back
        invalidate_l1_cache();  // the stores reach L1 before the NoC reads the image
        {
            SCATTER_ZONE("o_wb");
            if constexpr (dense) {
                constexpr uint32_t wb_tight_rows = 2 * face_rows - 1;  // every partial tile writes its exact face rows
                span_walk.seek(m0);
                for (uint32_t g = m0; g < m1; ++g) {
                    const uint32_t slot = image_l1 + (g - t0) * tile_bytes;
                    for_each_rows_transfer<face_bytes, face_row_bytes>(
                        span_walk.rows(), wb_tight_rows, [&](uint32_t offset, uint32_t bytes) {
                            noc_async_write(slot + offset, x.get_noc_addr(g, offset), bytes);
                        });
                    span_walk.next();
                }
            } else {
                // runs of touched face rows, broken at x tile boundaries
                uint32_t b = 0;
                while (b < owner_fr) {
                    const uint32_t word = bitmap[b >> 5] >> (b & 31);
                    if (word == 0) {  // nothing touched in the rest of this word
                        b = (b | 31u) + 1;
                        continue;
                    }
                    if ((word & 1u) == 0) {
                        ++b;
                        continue;
                    }
                    uint32_t e = b + 1;
                    while (e < owner_fr && ((base_fr + e) % tile_face_rows) != 0 &&
                           ((bitmap[e >> 5] >> (e & 31)) & 1u) != 0) {
                        ++e;
                    }
                    const uint32_t gfr = base_fr + b;
                    noc_async_write(
                        image_l1 + b * face_row_bytes,
                        x.get_noc_addr(gfr / tile_face_rows, (gfr % tile_face_rows) * face_row_bytes),
                        (e - b) * face_row_bytes);
                    b = e;
                }
            }
            noc_async_writes_flushed();  // this RISC's share of the image is refilled next round
        }
    }
    noc_async_write_barrier();
}

}  // namespace scatter_route
