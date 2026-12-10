// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_to_memory_config general path, reader (gen_to_memory_config_general.hpp): fills one cb_read slot per item.
//   equal page widths  one NoC read of the whole source page into the slot, block_pages reads per barrier;
//   differing widths   (ROW_MAJOR only; also pages too large for one slot, moved in pieces) the output page piece is
//                      gathered segment by segment from the source pages it overlaps: a segment whose source and slot addresses are congruent mod align lands in place,
//                      any other is read aligned into cb_scratch and copied to its offset in the slot.
// No kernel_lib helper applies: pages and page segments are moved as bytes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_to_memory_config_general.hpp"

namespace {

constexpr uint32_t read_slot_bytes =
    ((g6g::segmented ? g6g::piece_units * g6g::unit_bytes : g6g::in_page_bytes) + g6g::align - 1) / g6g::align *
    g6g::align;

// Copy len bytes in L1; both pointers and len are multiples of the element size (1, 2 or 4 bytes).
FORCE_INLINE void l1_copy(uint32_t dst, uint32_t src, uint32_t len) {
    if (((dst | src | len) & 3) == 0) {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        const auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        for (uint32_t i = 0; i < len / 4; ++i) {
            d[i] = s[i];
        }
    } else if (((dst | src | len) & 1) == 0) {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        const auto* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        for (uint32_t i = 0; i < len / 2; ++i) {
            d[i] = s[i];
        }
    } else {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
        const auto* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
        for (uint32_t i = 0; i < len; ++i) {
            d[i] = s[i];
        }
    }
}

// The piece's logical columns [begin, min(end, w_units)) into the slot; columns past w_units (output padding) are
// left as they are.
template <typename Src>
FORCE_INLINE void gather_piece(
    const Src& src, uint32_t in_row_page, const g6g::ItemCursor& item, uint32_t slot, uint32_t scratch) {
    const uint32_t c0 = item.begin();
    const uint32_t c1 = item.end() < g6g::w_units ? item.end() : g6g::w_units;
    uint32_t c = c0;
    while (c < c1) {
        const uint32_t j = c / g6g::in_page_units;
        const uint32_t page_end = (j + 1) * g6g::in_page_units;
        const uint32_t seg_end = page_end < c1 ? page_end : c1;
        const uint32_t len = (seg_end - c) * g6g::unit_bytes;
        const uint64_t src_addr = src.get_noc_addr(in_row_page + j, (c - j * g6g::in_page_units) * g6g::unit_bytes);
        const uint32_t dst = slot + (c - c0) * g6g::unit_bytes;
        const uint32_t lead = static_cast<uint32_t>(src_addr) % g6g::align;
        if (lead == dst % g6g::align) {
            noc_async_read(src_addr, dst, len);
        } else {
            noc_async_read(src_addr - lead, scratch, lead + len);
            noc_async_read_barrier();
            l1_copy(dst, scratch + lead, len);
        }
        c = seg_end;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t run_len = get_arg_val<uint32_t>(2);
    const uint32_t run_stride = get_arg_val<uint32_t>(3);
    const uint32_t src_base = get_common_arg_val<uint32_t>(0);
    const uint32_t src_page_stride = get_common_arg_val<uint32_t>(2);
    const auto src = TensorAccessor(g6g::src_args, src_base, src_page_stride);

    [[maybe_unused]] uint32_t scratch = 0;
    if constexpr (g6g::segmented) {
        scratch = get_write_ptr(g6g::cb_scratch);
    }

    g6g::RunCursor cursor(first, run_len, run_stride);
    uint32_t mapped_row = 0xFFFFFFFF;
    uint32_t in_row_page = 0;
    for (uint32_t done = 0; done < count;) {
        const uint32_t n = count - done < g6g::block_pages ? count - done : g6g::block_pages;
        cb_reserve_back(g6g::cb_read, n);
        uint32_t slot = get_write_ptr(g6g::cb_read);
        for (uint32_t i = 0; i < n; ++i) {
            if (cursor.row != mapped_row) {
                mapped_row = cursor.row;
                in_row_page = g6g::in_row_of(cursor.row) * g6g::in_pages_per_row;
            }
            if constexpr (g6g::segmented) {
                gather_piece(src, in_row_page, cursor, slot, scratch);
            } else {
                noc_async_read(src.get_noc_addr(in_row_page + cursor.col), slot, g6g::in_page_bytes);
            }
            slot += read_slot_bytes;
            cursor.step();
        }
        noc_async_read_barrier();
        cb_push_back(g6g::cb_read, n);
        done += n;
    }
}
