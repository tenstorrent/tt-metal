// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Data movement side of the GGUF weight pipeline, shared by the GGUF matmul kernels and other ops that take GGUF
// weights: a kernel's records, read in order, into its page CB as the decoder's pages (gguf_decode_pipeline.hpp). The
// kernel supplies the reads of its records; these loops keep them in flight and place them.

#pragma once

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "experimental/gguf_page.h"

namespace gguf_reader {

// A record (one K group of one N tile) in the weights and as the decoder's pages. Expanded: per K tile the page's
// first `head` bytes (level codes, sign words), then `tail` bytes of the decoder's that follow the index words (IQ1_S,
// IQ1_M, IQ2_S).
template <experimental::gguf::Format FMT, bool expanded = false>
struct Record {
    static constexpr experimental::gguf::PageLayout L = experimental::gguf::page_layout<FMT>();
    static constexpr uint32_t pages = L.group_tiles / L.page_tiles;
    static constexpr uint32_t page_bytes = L.rows * 64;
    static constexpr uint32_t scale_bytes = L.scale_rows * 64;
    static constexpr uint32_t index_bytes = 4 * experimental::gguf::index_words<FMT>();
    static constexpr uint32_t head = experimental::gguf::index_offset<FMT>();
    static constexpr uint32_t tail = expanded ? experimental::gguf::expanded_tail<FMT>() : 0;
    static constexpr uint32_t tile_bytes = expanded ? head + tail : L.code_bytes;
    static constexpr uint32_t bytes = scale_bytes + pages * tile_bytes;
    static constexpr bool shared_scales = L.fp16_rows > 0;  // one fp16 scale row, prepared once for all pages
    static_assert(pages > 1 || (L.code_offset == 0 && L.fp16_rows == 0 && L.scale_offset == L.code_bytes));
};

// Index-word parts [begin, end) of GGUF_LOOKUP_PARTS-style `parts` of each of a record's `pages` pages, the first at
// L1 address first, `page` bytes apart.
template <experimental::gguf::Format FMT, uint32_t pages>
FORCE_INLINE void lookup_pages(
    const uint32_t first,
    const uint32_t page,
    const std::uint16_t* table,
    const uint32_t begin,
    const uint32_t parts,
    const uint32_t end) {
    for (uint32_t p = 0; p < pages; p++) {
        experimental::gguf::lookup_grid<FMT>(
            reinterpret_cast<const uint32_t*>(first + p * page + experimental::gguf::index_offset<FMT>()),
            table,
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first + p * page),
            begin,
            parts,
            end);
    }
}

// One-page records into `pages`, a ring of `ring` pages of `page` bytes: units of up to `unit` records, up to in_flight
// units in flight (transaction ids 1 .. in_flight); a unit is pushed once it landed.
//   limit(n, at): the unit's records (n at most), its first at ring position `at`;
//   to_writer(unit): another kernel reads unit `unit`; grant(issued): hands it over, its first record the issued-th;
//     wait_writer(): the next such unit has landed;
//   read(j, n, offset, trid, to_writer): record j of the n of the unit, to pages' write pointer + offset (wrapping in
//     the ring), with transaction id trid; with to_writer the reads are the other kernel's (read only moves on).
template <
    uint32_t ring,
    uint32_t unit,
    uint32_t in_flight,
    uint32_t page,
    class Limit,
    class ToWriter,
    class Grant,
    class WaitWriter,
    class Read>
FORCE_INLINE void single_page_records(
    const Noc& noc,
    CircularBuffer& pages,
    const uint32_t total,
    Limit&& limit,
    ToWriter&& to_writer_of,
    Grant&& grant,
    WaitWriter&& wait_writer,
    Read&& read,
    const uint32_t start = 0) {
    // idx pages past the write pointer, in the ring; start: the write pointer's page in the ring when called
    uint32_t pushed = start;
    auto offset = [&](uint32_t idx) { return (((pushed + idx) % ring) - (pushed % ring)) * page; };
    uint32_t issued = 0, pending = 0, units_issued = 0, units_done = 0, sizes[in_flight];
    bool by_writer[in_flight];
    auto issue = [&]() {
        uint32_t n = total - issued < unit ? total - issued : unit;
        n = limit(n, pushed + pending);
        pages.reserve_back(pending + n);
        const bool to_writer = to_writer_of(units_issued);
        by_writer[units_issued % in_flight] = to_writer;
        for (uint32_t j = 0; j < n; j++) {
            read(j, n, offset(pending + j), 1 + units_issued % in_flight, to_writer);
        }
        if (to_writer) {
            grant(issued);
        }
        sizes[units_issued % in_flight] = n;
        pending += n;
        issued += n;
        units_issued++;
    };
    while (units_issued < in_flight && issued < total) {
        issue();
    }
    while (units_done < units_issued) {
        if (by_writer[units_done % in_flight]) {
            wait_writer();
        } else {
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + units_done % in_flight});
        }
        const uint32_t n = sizes[units_done % in_flight];
        pages.push_back(n);
        pushed += n;
        pending -= n;
        units_done++;
        if (issued < total) {
            issue();
        }
    }
}

// single_page_records of a kernel that reads every record itself: read(offset, trid) the next record.
template <uint32_t ring, uint32_t unit, uint32_t in_flight, uint32_t page, class Read>
FORCE_INLINE void single_page_records(
    const Noc& noc, CircularBuffer& pages, const uint32_t total, Read&& read, const uint32_t start = 0) {
    single_page_records<ring, unit, in_flight, page>(
        noc,
        pages,
        total,
        [](uint32_t n, uint32_t) { return n; },
        [](uint32_t) { return false; },
        [](uint32_t) {},
        []() {},
        [&](uint32_t, uint32_t, uint32_t offset, uint32_t trid, bool) { read(offset, trid); },
        start);
}

// MXFP4: a record is [codes of K tile 2g][the group's scale row][codes of K tile 2g + 1] (gguf_host_packing.cpp), read
// whole into two pages of `page` = 576 bytes in a ring of `ring` pages: the first is the decoder's page of K tile 2g,
// the second holds K tile 2g + 1's codes, whose scale row the compute kernel unpacks from the first
// (paired_words_shift). Up to in_flight records in flight (transaction ids 1 .. in_flight). read(offset, trid): the
// next record to pages' write pointer + offset (wrapping in the ring). FMT: MXFP4 (a kernel that names this call for
// every format gets its checks only for MXFP4). start: the write pointer's page in the ring when called.
template <experimental::gguf::Format FMT, uint32_t ring, uint32_t in_flight, uint32_t page, class Read>
FORCE_INLINE void paired_page_records(
    const Noc& noc, CircularBuffer& pages, const uint32_t total, Read&& read, const uint32_t start = 0) {
    using namespace experimental::gguf;
    constexpr PageLayout L = page_layout<FMT>();
    static_assert(
        FMT != Format::MXFP4 ||
        (L.group_tiles / L.page_tiles == 2 && L.code_offset == 0 && L.scale_offset == L.code_bytes &&
         page == L.scale_offset + L.scale_rows * 64 && 2 * page >= Record<FMT>::bytes));
    uint32_t pushed = start, issued = 0, done = 0;
    auto offset = [&](uint32_t idx) { return (((pushed + idx) % ring) - (pushed % ring)) * page; };
    auto issue = [&]() {
        const uint32_t at = 2 * (issued - done);
        pages.reserve_back(at + 2);
        read(offset(at), 1 + issued % in_flight);
        issued++;
    };
    while (issued < in_flight && issued < total) {
        issue();
    }
    while (done < issued) {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + done % in_flight});
        pages.push_back(2);
        pushed += 2;
        done++;
        if (issued < total) {
            issue();
        }
    }
}

// Records of several pages: each staged whole in one of `slots` slots of slot_bytes at stage (in_flight of them in
// flight, transaction ids 1 .. slots), then copied within L1 into its pages of `page` bytes (transaction id
// slots + 1): codes parts to
// code_offset, the scale rows to scale_offset of the first page (every page's without shared scales). Hooks:
//   read(slot, trid): the next record into slot `slot` of the stage;
//   start(): once the first reads are out;
//   done(first, spread): the record's pages at L1 address first are in place, not yet pushed; spread() turns the fp16
//     scale rows into the decoder's (prepare_scales) and copies them to the other pages (shared scales only).
template <
    experimental::gguf::Format FMT,
    bool expanded,
    uint32_t page,
    uint32_t slots,
    uint32_t in_flight,
    class Read,
    class Start,
    class Done>
FORCE_INLINE void staged_records(
    const Noc& noc,
    CircularBuffer& pages,
    const uint32_t stage,
    const uint32_t slot_bytes,
    const uint32_t total,
    Read&& read,
    Start&& start,
    Done&& done) {
    using R = Record<FMT, expanded>;
    constexpr experimental::gguf::PageLayout L = R::L;
    constexpr uint32_t P = R::pages;
    static_assert(slots > in_flight);
    constexpr uint32_t local = slots + 1;  // transaction id of the copies within L1
    const UnicastEndpoint self;
    const uint32_t me_x = my_x[noc.get_noc_id()], me_y = my_y[noc.get_noc_id()];
    auto copy = [&](uint32_t from, uint32_t bytes, uint32_t to) __attribute__((always_inline)) {
        noc.async_read<NocOptions::TXN_ID>(
            self, pages, bytes, {.noc_x = me_x, .noc_y = me_y, .addr = from}, {.offset_bytes = to}, {.trid = local});
    };
    for (uint32_t i = 0; i < in_flight && i < total; i++) {
        read(i % slots, 1 + i % slots);
    }
    start();
    for (uint32_t i = 0; i < total; i++) {
        if (i + in_flight < total) {
            const uint32_t j = i + in_flight;
            read(j % slots, 1 + j % slots);  // its slot held record i - 1, whose copies are done
        }
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + i % slots});
        pages.reserve_back(P);
        const uint32_t from = stage + (i % slots) * slot_bytes;
        for (uint32_t p = 0; p < P; p++) {
            if constexpr (expanded) {
                copy(from + R::scale_bytes + p * R::tile_bytes, R::head, p * page);
                if constexpr (R::tail > 0) {
                    copy(
                        from + R::scale_bytes + p * R::tile_bytes + R::head,
                        R::tail,
                        p * page + R::head + R::index_bytes);
                }
            } else {
                copy(from + R::scale_bytes + p * L.code_bytes, L.code_bytes, p * page + L.code_offset);
            }
            if (p == 0 || !R::shared_scales) {
                copy(from, R::scale_bytes, p * page + L.scale_offset);
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = local});
        invalidate_l1_cache();
        const uint32_t first = pages.get_write_ptr();
        done(first, [&]() __attribute__((always_inline)) {
            if constexpr (R::shared_scales) {
                experimental::gguf::prepare_scales<FMT>(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first + L.scale_offset));
                asm volatile("fence" ::: "memory");
                for (uint32_t p = 1; p < P; p++) {
                    copy(first + L.scale_offset, L.scale_bytes, p * page + L.scale_offset);
                }
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = local});
            }
        });
        pages.push_back(P);
    }
}

}  // namespace gguf_reader
