// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Weight reader of the GGUF matmul: this core's records into c_0 as the decoder's pages (one-page groups and MXFP4
// directly, larger groups through c_2), plus its share of grid lookups. Args: gguf_matmul_program_common.hpp.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/gguf_page.h"
#include "gguf_record_reader.hpp"

alignas(4) std::uint16_t table_copy[1024 / 2];  // local_level_table

void kernel_main() {
    using namespace experimental::gguf;
    constexpr auto FMT = static_cast<Format>(get_compile_time_arg_val(0));
    // IQ2_S's 2 KiB level table is copied to the stack: a static copy would be zeroed at every launch. The 4 KiB tables
    // (IQ1_S, IQ1_M) stay in L1, as the stack has no room for them.
    alignas(4) std::uint16_t stack_copy[table_entries<FMT>() == 1024 ? 1024 : 2];
    constexpr uint32_t ring = get_compile_time_arg_val(1);
    constexpr uint32_t unit = get_compile_time_arg_val(2);
    constexpr uint32_t slots = get_compile_time_arg_val(3);
    constexpr uint32_t request_sem = get_compile_time_arg_val(4), answer_sem = get_compile_time_arg_val(5);
    constexpr uint32_t address_sem = get_compile_time_arg_val(6);
    constexpr uint32_t in_flight = get_compile_time_arg_val(7);
    constexpr uint32_t writer_parts = GGUF_WRITER_PARTS;
    constexpr uint32_t rpp = get_compile_time_arg_val(8);   // records per DRAM page
    constexpr uint32_t page = get_compile_time_arg_val(9);  // bytes per c_0 page
    constexpr auto weight_args = TensorAccessorArgs<10>();
    constexpr bool expanded = GGUF_EXPANDED;
    using R = gguf_reader::Record<FMT, expanded>;
    constexpr uint32_t P = R::pages;  // pages per group
    constexpr uint32_t record = R::bytes;
    constexpr bool packed = page == record && rpp > 1;  // c_0 pages hold records back to back

    const auto weights = TensorAccessor(weight_args, get_arg_val<uint32_t>(0));
    const uint32_t n_tiles = get_arg_val<uint32_t>(1);
    struct Rec {
        uint32_t g, n;  // K group, N tile
    };
    auto page_of = [&](Rec r) { return r.g / rpp * n_tiles + r.n; };
    constexpr auto offset_of = [](Rec r) { return r.g % rpp * record; };
#ifdef GGUF_PREFILL
    // Prefill (gguf_matmul_prefill_program_factory.cpp): N tiles [n0, n0 + nc) in passes of up to np; per pass, per M
    // chunk, per K group, the pass's records.
    const uint32_t n0 = get_arg_val<uint32_t>(2), nc = get_arg_val<uint32_t>(3);
    const uint32_t groups = get_arg_val<uint32_t>(4), mchunks = get_arg_val<uint32_t>(5);
    const uint32_t g0 = get_arg_val<uint32_t>(6), np = get_arg_val<uint32_t>(7);
    const uint32_t total = mchunks * groups * nc;
    uint32_t first = n0, width = nc < np ? nc : np, chunk = 0, group = 0, column = 0;  // first: the pass's first N tile
    auto next_record = [&]() {
        const Rec id{g0 + group, first + column};
        if (++column == width) {
            column = 0;
            if (++group == groups) {
                group = 0;
                if (++chunk == mchunks) {
                    chunk = 0;
                    first += np;
                    width = n0 + nc - first < np ? n0 + nc - first : np;
                }
            }
        }
        return id;
    };
#else
    const uint32_t runs = get_arg_val<uint32_t>(2);
    uint32_t total = 0;
    for (uint32_t r = 0; r < runs; r++) {
        total += get_arg_val<uint32_t>(5 + 3 * r) - get_arg_val<uint32_t>(4 + 3 * r);
    }
    // The next record to read: records are read in order.
    uint32_t run = 0, group = get_arg_val<uint32_t>(4);
    // Records left in the current run's DRAM page, from the next one on.
    auto page_left = [&]() {
        const uint32_t end = get_arg_val<uint32_t>(5 + 3 * run), page_end = (group / rpp + 1) * rpp;
        return (end < page_end ? end : page_end) - group;
    };
    auto next_record = [&]() {
        const Rec id{group, get_arg_val<uint32_t>(3 + 3 * run)};
        if (++group == get_arg_val<uint32_t>(5 + 3 * run) && ++run < runs) {
            group = get_arg_val<uint32_t>(4 + 3 * run);
        }
        return id;
    };
#endif

    Noc noc;
    CircularBuffer pages(tt::CBIndex::c_0);
    if constexpr (P == 1) {
#ifdef GGUF_PREFILL
        constexpr bool stream = false;
#else
        constexpr bool stream = !packed;  // the factory does not stream packed weights
#endif
        // Units that the writer reads (GGUF_STREAM): every other one while it is free, granted by unit count and first
        // record; it counts 1 + units landed in answer_sem.
        Semaphore grants(request_sem), first(address_sem), landed(answer_sem);
        uint32_t granted = 0, writer_units = 0;
        gguf_reader::single_page_records<ring, unit, in_flight, page>(
            noc,
            pages,
            total,
            [&](uint32_t n, [[maybe_unused]] uint32_t at) {
#ifndef GGUF_PREFILL
                if constexpr (packed) {
                    // One DRAM page's records, not across the end of the ring.
                    const uint32_t left = page_left(), to_end = ring - at % ring;
                    n = n < left ? n : left;
                    n = n < to_end ? n : to_end;
                }
#endif
                return n;
            },
            [&](uint32_t unit_index) { return stream && unit_index % 2 == 1 && landed.value() > 0; },
            [&](uint32_t issued) {
                first.set(issued);
                asm volatile("fence" ::: "memory");  // the first record before the grant
                grants.set(++granted);
            },
            [&]() { landed.wait_min(1 + ++writer_units); },
            [&](uint32_t j, uint32_t n, uint32_t offset, uint32_t trid, bool to_writer) {
                const Rec r = next_record();
                if (!to_writer && (!packed || j == 0)) {
                    noc.async_read<NocOptions::TXN_ID>(
                        weights,
                        pages,
                        packed ? n * record : record,
                        {.page_id = page_of(r), .offset_bytes = offset_of(r)},
                        {.offset_bytes = offset},
                        {.trid = trid});
                }
            });
    } else if constexpr (FMT == Format::MXFP4) {
        gguf_reader::paired_page_records<FMT, ring, in_flight, page>(
            noc, pages, total, [&](uint32_t offset, uint32_t trid) {
                noc.async_read<NocOptions::TXN_ID>(
                    weights,
                    pages,
                    record,
                    {.page_id = page_of(next_record())},
                    {.offset_bytes = offset},
                    {.trid = trid});
            });
    } else {
        CircularBuffer stage(tt::CBIndex::c_2);
        stage.reserve_back(1);  // private: never pushed
        [[maybe_unused]] const std::uint16_t* table = nullptr;
        Semaphore requests(request_sem), answers(answer_sem), address(address_sem);
        uint32_t asked = 0;
        gguf_reader::staged_records<FMT, expanded, page, slots, in_flight>(
            noc,
            pages,
            stage.get_write_ptr(),
            record,
            total,
            [&](uint32_t slot, uint32_t trid) __attribute__((always_inline)) {
                noc.async_read<NocOptions::TXN_ID>(
                    weights,
                    stage,
                    record,
                    {.page_id = page_of(next_record())},
                    {.offset_bytes = slot * record},
                    {.trid = trid});
            },
            [&]() __attribute__((always_inline)) {
                if constexpr (is_codebook<FMT>() && !expanded) {
                    if constexpr (table_entries<FMT>() * 2 <= 1024) {
                        table = local_level_table<FMT>(table_copy);
                    } else if (total >= 3) {  // the copy pays off over a few records
                        table = local_level_table<FMT, sizeof(stack_copy)>(stack_copy);
                    } else {
                        table = level_table<FMT>();
                    }
                }
            },
            [&](const uint32_t first, auto&& spread_scales) __attribute__((always_inline)) {
                // A writer with the larger share of the lookups gets the record before the scale work, which it then
                // overlaps.
                [[maybe_unused]] constexpr bool early = writer_parts > GGUF_READER_PARTS;
                [[maybe_unused]] auto request = [&]() __attribute__((always_inline)) {
                    address.set(first);
                    asm volatile("fence" ::: "memory");  // the address is in L1 before the request
                    requests.set(++asked);
                };
                if constexpr (is_codebook<FMT>() && !expanded && writer_parts > 0 && early) {
                    request();
                }
                spread_scales();
                if constexpr (is_codebook<FMT>() && !expanded) {
                    if constexpr (writer_parts > 0 && !early) {
                        request();
                    }
                    if constexpr (GGUF_READER_PARTS > 0) {
                        gguf_reader::lookup_pages<FMT, P>(first, page, table, 0, GGUF_LOOKUP_PARTS, GGUF_READER_PARTS);
                    }
                    asm volatile("fence" ::: "memory");
                    if constexpr (writer_parts > 0) {
                        answers.wait_min(asked);
                    }
                }
            });
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}
