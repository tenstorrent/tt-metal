// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: This is the Metal 2.0 fork of reader_unary_interleaved_start_id.cpp, which lives beside it.
// Ops ported to Metal 2.0 bind this file; the original serves the consumers still on the legacy API.
// Until the last of them migrates and the original is retired, changes here likely belong there too.
//
// The binding names below (dfb::in, tensor::src) and the named argument set are this fork's
// interface: every later consumer inherits them, so they are taken from the kernel's own vocabulary
// rather than any one op's locals, and are not renamed once a consumer exists.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const auto num_pages = get_arg(args::num_pages);
    const auto start_id = get_arg(args::start_id);

    Noc noc;
    DataflowBuffer dfb(dfb::in);

#ifdef ENTRIES_PER_PAGE
    // The op sets these when a page spans several DFB entries, or is shorter than one.
    constexpr uint32_t onepage = ENTRIES_PER_PAGE;
    constexpr uint32_t page_bytes = PAGE_BYTES;
#else
    // One page per DFB entry (works for both TILE and ROW_MAJOR layouts)
    constexpr uint32_t onepage = 1;
    const uint32_t entry_bytes = dfb.get_entry_size();
#endif

    const auto s = TensorAccessor(tensor::src);
#ifndef ENTRIES_PER_PAGE
    // A tile smaller than 32x32 has a page shorter than the entry; read only the page, so the read
    // stays inside the source buffer.
    const uint32_t page_bytes = std::min(s.get_aligned_page_size(), entry_bytes);
#endif

// read a ublock of pages from src to CB, and then push the ublock to unpacker
#ifdef BACKWARDS
    uint32_t end_id = start_id - num_pages;
    for (uint32_t i = start_id; i != end_id; --i) {
#else
    uint32_t end_id = start_id + num_pages;
    for (uint32_t i = start_id; i < end_id; ++i) {
#endif
        dfb.reserve_back(onepage);
        noc.async_read(s, dfb, page_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb.push_back(onepage);
    }
}
