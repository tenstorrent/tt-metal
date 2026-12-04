// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast — one page per NoC packet, shared by the reader and the writer (Perf 2, latency_chain).
//
// read_page / write_page do exactly what noc_async_read_page / noc_async_write_page do: the same NoC-event trace
// record, the same op-to-op R/W note (tt_buf_rw::note_if_bound, section data only) and the same accessor address
// (tensor_accessor::detail::transfer_noc_addr). The difference is that they issue the page as ONE packet
// (noc_async_{read,write}_one_packet_impl) instead of through the any-length path (noc_async_{read,write}_impl
// <NOC_MAX_BURST_SIZE + 1>, which loops over burst-sized packets). A page is one tile (2 or 4 KB here). The public
// noc_async_{read,write}_one_packet would record the kernel's accesses as OPAQUE, which is why the _impl is called.
// A page that does not fit one packet (page_bytes > NOC_MAX_BURST_SIZE) takes the any-length path unchanged.
//
// Measured with the rest of Perf 2's latency_chain bundle (BH p150b, perf_experiments/latency_chain): the one-packet
// path plus issuing the first page before the rest of the setup lands the first read 84-98 ns earlier on
// 1-tile-per-core cells.

#pragma once

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"

namespace aten_typecast {

template <uint32_t page_bytes>
inline constexpr bool one_packet_page = page_bytes <= NOC_MAX_BURST_SIZE;

// The NoC address of `page` (what noc_async_{read,write}_page target).
template <typename Accessor>
FORCE_INLINE uint64_t page_noc_addr(const Accessor& accessor, uint32_t page) {
    return tensor_accessor::detail::transfer_noc_addr(accessor, page, 0, noc_index);
}

// noc_async_read_page(page, accessor, l1_addr), as one packet.
template <uint32_t page_bytes, typename Accessor>
FORCE_INLINE void read_page(const Accessor& accessor, uint32_t page, uint32_t l1_addr) {
    if constexpr (one_packet_page<page_bytes>) {
        RECORD_NOC_EVENT_WITH_ID(NocEventType::READ, l1_addr, page, accessor, 0, page_bytes, -1, false, noc_index);
        tt_buf_rw::note_if_bound<tt_buf_rw::kRead, Accessor>();
        noc_async_read_one_packet_impl<false>(page_noc_addr(accessor, page), l1_addr, page_bytes);
    } else {
        noc_async_read_page(page, accessor, l1_addr);
    }
}

// noc_async_write_page(page, accessor, l1_addr), as one packet, to a NoC address already computed for `page`
// (page_noc_addr) — so the writer can compute its first page's address before compute publishes anything.
template <uint32_t page_bytes, typename Accessor>
FORCE_INLINE void write_page(const Accessor& accessor, uint32_t page, uint64_t dst_noc_addr, uint32_t l1_addr) {
    if constexpr (one_packet_page<page_bytes>) {
        RECORD_NOC_EVENT_WITH_ID(
            NocEventType::WRITE_, l1_addr, page, accessor, 0, page_bytes, NOC_UNICAST_WRITE_VC, false, noc_index);
        tt_buf_rw::note_if_bound<tt_buf_rw::kWrite, Accessor>();
        noc_async_write_one_packet_impl<false, false>(l1_addr, dst_noc_addr, page_bytes);
    } else {
        (void)dst_noc_addr;
        noc_async_write_page(page, accessor, l1_addr);
    }
}

}  // namespace aten_typecast
