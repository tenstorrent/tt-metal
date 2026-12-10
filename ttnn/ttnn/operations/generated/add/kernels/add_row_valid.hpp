// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime broadcast_resident_operand, a ROW b read as its valid row (ADD_B_ROW_VALID, kernel reader_b).
// A row broadcast reads row 0 of each b tile alone: the FPU's BroadcastDim::Row and the vector unit's
// AddRowBroadcast both take row 0 of faces 0 and 1 for every row of the tile. So reader_b reads only that row of each
// page of its slice: two pieces, row 0 of face 0 (page bytes 0 .. piece) and row 0 of face 1 (bytes face .. face +
// piece), `piece` the face row rounded up to the buffer's alignment (64 B in DRAM: rows 0-1 of a bfloat16 face, row 0
// of a float32 one), each into the same offset of the tile's ring entry. The entry's other bytes are stale L1 from an
// earlier block or program. Nothing that reaches the result reads them: an operand list on b (B_ACT_ONCE's pre-pass,
// or the list in DEST) runs elementwise over the whole tile, and only its row 0 is broadcast. The host takes this path
// only for a tile layout whose row 0 is two byte runs (bfloat16, float32; a block format keeps the whole page).
//
// Explicit sync (the host lists cb_b_tiles in reader_b's disable_dfb_implicit_sync_for): hart r of R serves the tile
// counters of NEOs r, r + R, ... (TCS = C / R of them, round-robin in that order, as the implicit protocol deals the
// hart's entries r, r + R, ... of a slice). Per block, for each counter m: wait for room for the slice's n = wc / C
// entries of that NEO, issue the pieces of its tiles r + m R + i C (i < n) on user transaction id r TCS + m; then, in
// the same order, wait on each id's barrier and post its n entries. The sticky id is handed back by the kernel's end.
//
// Raw NoC and tile-counter calls instead of the library's helpers: the kernel library has no dataflow
// helper for a gather of sub-page pieces into a ring entry, and the DataflowBuffer API posts and reserves only the
// counter its round-robin points at, so a hart of two NEOs could not issue the second NEO's reads before the first's
// landed. The counters are read and posted as add_stream_dm.hpp does (overlay free space / inc_posted). Each piece is
// a one-packet with-state read, the command buffer set once per page (as add_valid_rows.hpp does): the Noc API's
// accessor read has an issue cost per piece, which shows where the slice is on the NEOs' critical path.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace add_rv {

inline uint32_t noc_l1(uint32_t addr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    if (addr >= MEM_L1_UNCACHED_BASE) {
        addr -= MEM_L1_UNCACHED_BASE;  // the NoC addresses the cached view of L1
    }
#endif
    return addr;
}

// One tile counter of the hart (a NEO's sub-ring of cb_b_tiles): its slot cursor, free space and post.
struct Counter {
    uint32_t cur = 0;
    uint32_t base = 0;
    uint32_t lim = 0;
    uint8_t tensix = 0;
    uint8_t tc = 0;

    void load(const LocalDFBInterface& ring, uint32_t m) {
        const DFBTCSlot& s = ring.tc_slots[m];
        base = noc_l1(s.base_addr);
        cur = noc_l1(s.ptr);
        lim = base + (s.limit - s.base_addr);
        tensix = dfb::get_tensix_id(s.packed_tile_counter);
        tc = dfb::get_counter_id(s.packed_tile_counter);
    }
    uint32_t next(uint32_t stride) {
        const uint32_t slot = cur;
        cur += stride;
        if (cur >= lim) {
            cur = base;
        }
        return slot;
    }
    uint32_t free_space() const { return static_cast<uint32_t>(overlay::fast_llk_intf_get_free_space(tensix, tc)); }
    void post(uint32_t n) const { overlay::fast_llk_intf_inc_posted(tensix, tc, n); }
};

template <uint32_t R, uint32_t C>
struct RowSlice {
    static_assert(C % R == 0, "R divides C");
    static constexpr uint32_t TCS = C / R;
    static_assert(R * TCS <= 8, "user transaction ids 0 .. 7");
    Counter counters[TCS];
    uint32_t stride;   // bytes between a NEO's consecutive entries (entry size x C)
    uint32_t piece;    // bytes of a piece (a face row rounded up to the buffer's alignment)
    uint32_t face;     // byte offset of face 1 in a page
    uint32_t r;        // this hart
    uint8_t noc_id;

    RowSlice(uint32_t ring, uint32_t piece_bytes, uint32_t face_bytes, uint32_t hart, uint8_t noc) :
        piece(piece_bytes), face(face_bytes), r(hart), noc_id(noc) {
        const LocalDFBInterface& ib = g_dfb_interface[ring];
        stride = ib.stride_size << cb_addr_shift;
        for (uint32_t m = 0; m < TCS; ++m) {
            counters[m].load(ib, m);
        }
#if defined(ARCH_QUASAR)
        // the response VC the generic read path writes per read (the with-state path only asserts it)
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8, NOC_OVERLAY_RD_RESP_VC);
#endif
    }

    // The slice of chunk_tiles pages from `page0`: this hart's tiles r, r + R, ..., n = chunk_tiles / C per counter.
    template <class Acc>
    void read(const Noc& noc, const Acc& acc, uint32_t page0, uint32_t chunk_tiles) {
        const uint32_t n = chunk_tiles / C;
        for (uint32_t m = 0; m < TCS; ++m) {
            Counter& c = counters[m];
            while (c.free_space() < n) {
            }
            const uint32_t trid = r * TCS + m;
            noc_async_read_set_trid(trid, noc_id);
            uint32_t page = page0 + r + m * R;
            for (uint32_t i = 0; i < n; ++i, page += C) {
                const uint32_t dst = c.next(stride);
                const uint64_t src = acc.get_noc_addr(page, 0, noc_id);
                noc_async_read_one_packet_set_state<true>(src, piece, NOC_UNICAST_WRITE_VC, noc_id);
                const uint32_t lo = static_cast<uint32_t>(src);
                noc_async_read_one_packet_with_state<true>(lo, dst, 0, noc_id);
                noc_async_read_one_packet_with_state<true>(lo + face, dst + face, 0, noc_id);
            }
        }
        for (uint32_t m = 0; m < TCS; ++m) {
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = r * TCS + m});
            counters[m].post(n);
        }
    }
};

}  // namespace add_rv
