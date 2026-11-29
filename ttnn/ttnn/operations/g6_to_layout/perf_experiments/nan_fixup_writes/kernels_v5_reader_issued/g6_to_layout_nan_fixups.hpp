// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"
#include "g6_to_layout_row_issue.hpp"

// NaN fix-up writes of a bfloat8_b input (packer_untilize, sharded_in_place), writer side
// (perf_experiments/nan_fixup_writes).
//
// A tile-row's rows go out unpatched (the packer's +-inf in place of each NaN datum), tagged with the
// tile-row's own transaction id. Each NaN datum its marks page lists becomes one fix-up once (a) the page
// has published it and (b) every row write of that transaction id has been acked (rows_landed: the
// condition noc_async_write_barrier_with_trid waits for, read once): a 2-B NoC write of 0xFFFF from a 16-B
// 0xFF buffer (CB_NAN_FILL) at the source offset congruent with the destination mod 16
// (NOC_L1_WRITE_ALIGNMENT_BYTES = NOC_DRAM_WRITE_ALIGNMENT_BYTES = 16 on Blackhole) to the datum's output
// address (rows past the tile-row's live rows and bytes past the block's live row segment are dropped:
// padding). The NoC writes those 2 B with byte enables: the datum's neighbours in the same 16-B word are
// untouched (the NaN-dense exactness tests write fix-ups next to live data on L1 and DRAM outputs).
// The stage is never read again (no hold, no stage patch, no row rewrite); the cost is one small packet
// per NaN datum instead of one row per NaN-holding row.
//
// Raw NoC (helper bypass): the fix-ups are issued with noc_async_write_one_packet_set_state once (2 B,
// static unicast write VC, non-posted) and per fix-up only the destination coordinate register, the two
// local addresses and CMD_CTRL (ncrisc_noc_write_with_state<one_packet, skip_cmdbuf_chk>, as
// row_issue::write_rows does for rows), with the issued / acked counters bumped once per batch. An inline
// dword write is not used: on Blackhole noc_inline_dw_write to L1 is emulated as a 4-B write from a local
// scratch (the byte-enable is ignored, so it would clobber the datum's neighbour), real inline writes to
// L1 can hang the target (all 4 memory ports must accept at once), and inline writes to DRAM are not
// supported.

namespace g6_to_layout {

// A tile-row written unpatched whose marks page is not taken yet.
struct FixTileRow {
    uint32_t first_page;  // output page of the tile-row's row 0
    uint32_t seg_off;     // byte offset of the block's row segment in the page
    uint32_t seg_bytes;   // live bytes of the row segment
    uint32_t live_cols;   // live rows | (block cols << 16)
    uint32_t trid;        // transaction id of its row writes (1..NFW_TRIDS)
};

// Transaction ids of the pending tile-rows' row writes: 1..15 (0: untagged).
constexpr uint32_t NFW_TRIDS = 15;

// Tags the write command buffer's next writes with `trid` (0: untagged).
FORCE_INLINE void tag_writes(uint32_t trid) { ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, trid); }

// Every row write tagged `trid` has been acked: its bytes are in place (the condition
// noc_async_write_barrier_with_trid waits for, read once).
FORCE_INLINE bool rows_landed(uint32_t trid) {
    return ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, trid);
}

// Output address of row `row` (< 32) of a tile-row, byte `byte` of its segment: interleaved, the bank and
// bank slot are stepped from row 0's (no divide per datum); otherwise the accessor's.
template <typename Accessor>
struct RowAddr {
    static constexpr bool interleaved = Accessor::DSpec::is_interleaved;
    const Accessor& out;
    uint32_t first_page, seg_off, bank0, slot0, aligned;

    FORCE_INLINE RowAddr(const Accessor& acc, uint32_t page, uint32_t offset) :
        out(acc), first_page(page), seg_off(offset) {
        if constexpr (interleaved) {
            const auto c = row_issue::cursor_at(acc, page, offset);
            bank0 = c.bank;
            slot0 = c.slot;
            aligned = c.aligned_page;
        }
    }
    // (coordinate, local address) of the datum.
    FORCE_INLINE void at(uint32_t row, uint32_t byte, uint32_t& xy, uint32_t& addr) const {
        if constexpr (interleaved) {
            constexpr bool DRAM = Accessor::is_dram;
            constexpr uint32_t NB = DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
            uint32_t b = bank0 + row;
            uint32_t slot = slot0;
            if constexpr (NB >= TILE_HW) {
                if (b >= NB) {
                    b -= NB;
                    slot += aligned;
                }
            } else {
                slot += (b / NB) * aligned;
                b %= NB;
            }
            xy = interleaved_addr_gen::get_noc_xy<DRAM>(b, noc_index);
            addr = slot + interleaved_addr_gen::get_bank_offset<DRAM>(b) + byte;
        } else {
            const uint64_t a = out.get_noc_addr(first_page + row, seg_off + byte);
            xy = static_cast<uint32_t>(a >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
            addr = static_cast<uint32_t>(a);
        }
    }
};

// Every non-posted write this RISC issued so far has been acked (the condition noc_async_write_barrier
// waits for, read once).
FORCE_INLINE bool writes_landed() {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        invalidate_l1_cache();
        return ncrisc_dynamic_noc_nonposted_writes_flushed(noc_index);
    } else {
        return ncrisc_noc_nonposted_writes_flushed(noc_index);
    }
}

// 2-B writes of 0xFFFF, issued as soon as they are found (the caller guarantees that the rows they
// overwrite have landed).
struct NanFixups {
    uint32_t fill;    // 16 B of 0xFF
    uint32_t issued;  // fix-ups issued since begin(), counters not yet bumped

    FORCE_INLINE void init(uint32_t fill_addr) {
        fill = fill_addr;
        auto w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fill_addr);
        w[0] = 0xFFFFFFFFu;
        w[1] = 0xFFFFFFFFu;
        w[2] = 0xFFFFFFFFu;
        w[3] = 0xFFFFFFFFu;
        // The NoC reads the buffer: drain the stores first.
        invalidate_l1_cache();
    }

    // A batch: the command buffer gets the 2-B one-packet state (row writes in between change it).
    FORCE_INLINE void begin() {
        noc_async_write_one_packet_set_state(get_noc_addr(fill), 2, noc_index);
        issued = 0;
    }
    // The batch's counters, before any barrier or landed check reads them.
    FORCE_INLINE void end() const {
        if constexpr (!row_issue::per_row_counter) {
            noc_nonposted_writes_num_issued[noc_index] += issued;
            noc_nonposted_writes_acked[noc_index] += issued;
        }
    }

    // One 2-B write of 0xFFFF to (c, a).
    FORCE_INLINE void put(uint32_t c, uint32_t a) {
        const uint8_t noc = noc_index;
        while (!noc_cmd_buf_ready(noc, write_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc, write_cmd_buf, NOC_RET_ADDR_COORDINATE, c);
        ncrisc_noc_write_with_state<noc_mode, false, row_issue::per_row_counter, true, true>(
            noc, write_cmd_buf, fill + (a & 15u), a);
        ++issued;
    }

    // One fix-up of tile-row t: row `row`, byte `byte` of its segment.
    template <typename Accessor>
    FORCE_INLINE void add(const RowAddr<Accessor>& ra, uint32_t live, uint32_t seg_bytes, uint32_t row, uint32_t byte) {
        if (row >= live || byte >= seg_bytes) {
            return;  // tile padding (rows past H, columns past W)
        }
        uint32_t c, a;
        ra.at(row, byte, c, a);
        put(c, a);
    }

    // List entries [from, to) of a marks page (the caller has fenced after reading the progress / done word).
    template <typename Accessor>
    FORCE_INLINE void take_list(
        const RowAddr<Accessor>& ra, const FixTileRow& t, uint32_t marks_page, uint32_t from, uint32_t to) {
        const uint32_t live = t.live_cols & 0xFFFFu;
        const uint32_t seg_bytes = t.seg_bytes;
        // Plain loads (the entries are final), kept after the caller's fence.
        asm volatile("" ::: "memory");
        const auto list = reinterpret_cast<const tt_l1_ptr uint16_t*>(page_list(marks_page));
        if constexpr (RowAddr<Accessor>::interleaved) {
            // Everything in registers: per datum one entry load, the bank step, two bank-table loads and the
            // four command-buffer registers of a stateful one-packet write.
            constexpr bool DRAM = Accessor::is_dram;
            constexpr uint32_t NB = DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
            const uint32_t bank0 = ra.bank0;
            const uint32_t slot0 = ra.slot0;
            const uint32_t aligned = ra.aligned;
            const uint32_t src = fill;
            const uint8_t noc = noc_index;
            uint32_t count = 0;
            for (uint32_t k = from; k < to; ++k) {
                const uint32_t e = list[k];
                const uint32_t row = e >> NAN_ENTRY_ROW_SHIFT;
                const uint32_t byte = e & NAN_ENTRY_BYTE_MASK;
                if (row >= live || byte >= seg_bytes) {
                    continue;  // tile padding
                }
                uint32_t b = bank0 + row;
                uint32_t slot = slot0 + byte;
                if constexpr (NB >= TILE_HW) {
                    if (b >= NB) {
                        b -= NB;
                        slot += aligned;
                    }
                } else {
                    slot += (b / NB) * aligned;
                    b %= NB;
                }
                const uint32_t xy = interleaved_addr_gen::get_noc_xy<DRAM>(b, noc);
                const uint32_t a = slot + interleaved_addr_gen::get_bank_offset<DRAM>(b);
                constexpr uint32_t buf = write_cmd_buf;
                while (!noc_cmd_buf_ready(noc, buf));
                NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_COORDINATE, xy);
                ncrisc_noc_write_with_state<noc_mode, false, row_issue::per_row_counter, true, true>(
                    noc, buf, src + (a & 15u), a);
                ++count;
            }
            issued += count;
        } else {
            for (uint32_t k = from; k < to; ++k) {
                const uint32_t e = list[k];
                add(ra, live, seg_bytes, e >> NAN_ENTRY_ROW_SHIFT, e & NAN_ENTRY_BYTE_MASK);
            }
        }
    }

    // Every NaN datum of the records of a marks page whose list overflowed.
    template <typename Accessor>
    FORCE_INLINE void take_records(const RowAddr<Accessor>& ra, const FixTileRow& t, uint32_t marks_page) {
        const uint32_t live = t.live_cols & 0xFFFFu;
        const uint32_t seg_bytes = t.seg_bytes;
        NanMarksPtr records = row_records(marks_page);
        const uint32_t cols = t.live_cols >> 16;
        for (uint32_t j = 0; j < cols; ++j) {
            NanMarksPtr marks = records + j;
            for (uint32_t half = 0; half < 2; ++half) {
                uint32_t groups = marks->groups[half];
                while (groups != 0) {
                    const uint32_t group = 32 * half + __builtin_ctz(groups);
                    groups &= groups - 1;
                    const uint32_t row = group_row(group);
                    const uint32_t base = j * TILE_ROW_BYTES + ((group / FACE_HW) & 1) * FACE_ROW_BYTES;
                    uint32_t datums = marks->datums[group];
                    while (datums != 0) {
                        const uint32_t c = mask_bit_datum(__builtin_ctz(datums));
                        datums &= datums - 1;
                        add(ra, live, seg_bytes, row, base + c * DATUM_BYTES);
                    }
                }
            }
        }
    }
};

}  // namespace g6_to_layout

namespace g6_to_layout {

// Reader-issued fix-ups (nan_fixup_writes v5): the reader, which finds the NaN datums, also writes their
// 0xFFFF over the unpatched rows, once the writer's rows of that tile-row have landed:
//   - the writer tags tile-row k's row writes (k: the core's live tile-rows in walk order) with transaction
//     id trid_of(k) and, once they have left the core, publishes k + 1 in word NAN_FILL_ROWS_OUT of the
//     fill CB;
//   - the reader sees published > k and NIU_MST_REQS_OUTSTANDING_ID(trid_of(k)) == 0 on the writer's NoC
//     (the condition noc_async_write_barrier_with_trid waits for): every row write of tile-row k has been
//     acked, so its bytes are in place; only then does it issue tile-row k's fix-ups (on its own NoC).
// A reused id (more than 15 tile-rows in flight) only makes the check wait for both tile-rows: still safe.
constexpr uint32_t NAN_FILL_ROWS_OUT = 4;  // word index in the fill CB (bytes 0..15 are the 0xFF fill)
FORCE_INLINE uint32_t trid_of(uint32_t k) { return k % NFW_TRIDS + 1; }

// The marks pages are the reader's scratch ring here (no CB traffic: the writer never reads them).
constexpr uint32_t NFW_RING_MAX = 16;

template <typename Accessor>
struct ReaderFixer {
    struct Entry {
        uint32_t page;
        FixTileRow t;
        uint32_t k;
        uint32_t taken;  // list entries already fixed
        uint32_t count;  // closed: list count or NAN_LIST_OVERFLOW; open: unused
    };
    const Accessor& out;
    NanFixups fx;
    volatile tt_l1_ptr uint32_t* rows_out;
    uint32_t ring_base, page_bytes, ring;
    uint32_t wnoc;
    Entry q[NFW_RING_MAX];
    uint32_t head = 0, n = 0, slot = 0, next_k = 0;
    bool open = false;  // q's last entry is being scanned

    FORCE_INLINE explicit ReaderFixer(const Accessor& acc) : out(acc) {}

    // bfloat8_b only (the fill and marks CBs exist): the fill, the published count, the ring.
    FORCE_INLINE void init(uint32_t fill_addr, uint32_t marks_base, uint32_t marks_page_bytes, uint32_t marks_pages) {
        fx.init(fill_addr);
        rows_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fill_addr) + NAN_FILL_ROWS_OUT;
        // Before the first tile push: the writer publishes only after untilizing what this RISC pushed.
        *rows_out = 0;
        asm volatile("fence" ::: "memory");
        ring_base = marks_base;
        page_bytes = marks_page_bytes;
        ring = marks_pages < NFW_RING_MAX ? marks_pages : NFW_RING_MAX;
        // The writer uses the other NoC.
        wnoc = 1 - noc_index;
    }

    FORCE_INLINE bool full() const { return n == ring; }

    // A tile-row about to be scanned: its page.
    FORCE_INLINE uint32_t open_tile_row(const Block& blk, uint32_t i) {
        const uint32_t g = blk.tile_row + i;
        Entry& e = q[(head + n) % NFW_RING_MAX];
        e.page = ring_base + slot * page_bytes;
        slot = slot + 1 == ring ? 0 : slot + 1;
        e.t = FixTileRow{
            first_row_page_of(g),
            blk.col * TILE_ROW_BYTES,
            row_segment_bytes(blk),
            live_rows_of(g) | (blk.cols << 16),
            trid_of(next_k)};
        e.k = next_k++;
        e.taken = 0;
        ++n;
        open = true;
        return e.page;
    }
    FORCE_INLINE void close_tile_row(uint32_t count) {
        q[(head + n - 1) % NFW_RING_MAX].count = count;
        open = false;
    }

    // Every fix-up that may go out now; `cur` / `cur_overflow`: the open tile-row's entries so far. Never waits.
    void __attribute__((noinline)) service(uint32_t cur, bool cur_overflow) {
        bool begun = false;
        while (n != 0) {
            Entry& e = q[head];
            if (*rows_out <= e.k || !ncrisc_noc_nonposted_write_with_transaction_id_flushed(wnoc, e.t.trid)) {
                break;
            }
            const bool is_open = open && n == 1;
            if (is_open && (cur_overflow || cur == e.taken)) {
                break;
            }
            if (!begun) {
                fx.begin();
                begun = true;
            }
            const RowAddr<Accessor> ra(out, e.t.first_page, e.t.seg_off);
            if (is_open) {
                fx.take_list(ra, e.t, e.page, e.taken, cur);
                e.taken = cur;
                break;
            }
            if (e.count == NAN_LIST_OVERFLOW) {
                // Every record (fix-ups already made from its first entries are made again: same bytes).
                fx.take_records(ra, e.t, e.page);
            } else if (e.count != e.taken) {
                fx.take_list(ra, e.t, e.page, e.taken, e.count);
            }
            head = head + 1 == NFW_RING_MAX ? 0 : head + 1;
            --n;
        }
        if (begun) {
            fx.end();
        }
    }
};

}  // namespace g6_to_layout
