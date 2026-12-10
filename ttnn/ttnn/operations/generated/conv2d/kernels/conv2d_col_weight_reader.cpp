// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, split PADGRID, regime COL: the weight slice of an N group, read from DRAM in the order of use.
//
// The slice is N_b channel tiles of every K tile-row of the prepared weight (interleaved in DRAM, a page a tile). Every
// cluster of the group needs all of it in its ring cb_weight, in the order the NEOs use it (conv2d_col_compute.cpp):
// K tile-row s = 3 g + a of the ring is tap row a of group g = (b, c), the prepared weight's K tile-row
// (a * kW + b) * C_in_t + c. The prepared weight in DRAM is what it was.
//
// INJECTORS: every cluster of the group, numbered by the host (the nearest to the rectangle's middle first). Injector
// i reads groups i, i + INJ, ... from DRAM into its own ring and sends each on to the rest of the group. One hart a
// cluster does it, so nothing here goes through a call that costs more than its register writes:
//   - per DRAM bank ONE read a K tile-row: the row's pages in a bank lie back to back there (pages p and p +
//     NUM_DRAM_BANKS are one aligned page apart), so N_b / NUM_DRAM_BANKS tiles come as one packet on the stateful
//     read path: a read is its two addresses and the issue, the bank's node and transaction id are written when the
//     bank changes. They land back to back in the ring, so within a K tile-row the ring holds bank 0's tiles first:
//     channel tile c of the row is at slot (c % banks) * (N_b / banks) + c / banks (the compute kernel's wt_col);
//   - a bank's reads carry a transaction id of their own (6 + bank). A bank answers in the order asked, so the rows
//     landed from it are the rows asked for less the NIU's count of that id's requests outstanding: the injector
//     knows row by row what has landed without a word of the data;
//   - the asks are paced by the clock: the slice's first HEAD_GROUPS groups at once, group g after them not before
//     PACE_A + (g - HEAD_GROUPS) PACE_P cycles from the hart's start (the host's). The banks serve requests in arrival
//     order, so the groups come in the order of use as long as the clusters start within a group's time of each
//     other; and nobody asks faster than the clusters' L1 ports can land the group's multicasts;
//   - a group goes on when it has landed: ONE multicast packet into the group's rectangle (the write command
//     buffer's packet limit raised from the library's 8 KiB meanwhile: a path-reserving multicast pays its
//     reservation's round trip per packet; the buffer's multicast state is set once), and behind it the group's
//     LANDING FLAG: word g of the flags (the ring's spare entry, behind the slice; zeroed by the NEOs at their
//     start). The NEOs read the flags themselves, as plain memory (conv2d_col_compute.cpp), so no hart posts tiles
//     to the NEOs' tile counters while the slice streams. A flag a group, not a count: groups of different injectors
//     may land in any order. The injector's own flag is set when the rows are in its ring, and that word is the flag
//     multicast's source;
//   - data on multicast VC 8 + g % 2, flags on 10 + g % 2. A flag must not go on its data's VC: the NIU accepts a
//     packet on a VC only when its last one there has left, and a multicast books its destinations' L1s when it is
//     accepted, so such a flag would be booked behind the later groups' data and land long after its own. On a VC of
//     its own it is booked right behind its data;
//   - a send waits for its tree: group g - 2 went on the same VC from another cluster, and a multicast that finds
//     its tree taken backs off before it tries again. So group g is sent when group g - 2's flag is in THIS cluster's
//     ring and TREE_FREE cycles have passed. No multicast of the wave meets a taken tree;
//   - a group goes row by row as its rows land if the group before it has landed here already (the clusters' L1s
//     are idle then), and the head's groups always do: the chain of the groups' landings, which the clusters' L1
//     ports pace, ends the call, and it starts with the first row.
// Every cluster injects (not one or two roots): a root's L1 port would land the whole slice (or half) as unicast data
// beside its own band and carry every multicast's data out, so its band would come late and the root would end the
// call. With every cluster injecting, each port carries its band, the slice once, and its share of the slice out.
//
// What the first injectors run before their first DRAM read is on the call's critical path, and a data-movement hart
// pays for each uncached word and each first touch of a cache line. So an injector issues its reads before it
// constructs its ring (the DataflowBuffer constructor waits for the ring's launch handshake): the ring's address is
// read from the hart's own interface table, as get_write_ptr() would give it (checked once the ring is constructed).
//
// The ring's tiles are posted ONCE, for the ring's protocol alone: the NEOs do not wait on the ring's tile counters
// but on the landing flags the wave leaves behind the data.
//
// The bias is not this kernel's: the band reader lands its row in the band ring (conv2d_col_band_reader.cpp).
//
// RAW NoC for the reads (bypassed: noc.async_read through the accessor, a page a call; Noc::set_async_read_state and
// async_read_with_state, which rewrite more of the buffer's state a call): the stateful one-packet read path. RAW ring
// address (bypassed: DataflowBuffer::get_write_ptr before the first read). RAW multicast (bypassed:
// Noc::async_write_multicast, whose packet count assumes 8 KiB packets and which writes the buffer's whole state a
// call; Semaphore::set_multicast / inc_multicast: a count, which groups landing out of order cannot keep).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

constexpr uint32_t TAP_ROWS = 3;    // K tile-rows a group (the three tap rows of a window column)
constexpr uint32_t WINDOW = 6;      // an injector's groups in flight, at most
constexpr uint32_t ACK_WINDOW = 4;  // sends whose acknowledgements may be outstanding when the next goes
constexpr uint32_t DATA_VCS = 2;    // multicast VCs the groups' data go on, in turn
// The cycles from a group's flag landing here to its multicast tree being free again: a reservation outlasts its data
// by its round trip to the rectangle's farthest corner.
constexpr uint32_t TREE_FREE = 140;
constexpr uint32_t MCAST_PACKET = 65536;  // the write command buffer's packet limit while this kernel runs
constexpr uint32_t MCAST_TRID = 5;        // the wave's multicasts' transaction id

#define COL_CMD(buf, reg, value) \
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_##reg##_REG_OFFSET / 8, value)

void kernel_main() {
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);  // tiles per weight tile-row (page stride)
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t k_tiles = get_arg(args::k_tiles);
    constexpr uint32_t kp_kw = get_arg(args::kperm_kw);
    constexpr uint32_t kp_c = get_arg(args::kperm_c);
    constexpr uint32_t banks = get_arg(args::dram_banks);
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t INJ = get_arg(args::injectors);  // the group's clusters: injector i sends groups i, i + INJ, ...
    constexpr uint32_t HEAD_GROUPS = get_arg(args::head_groups);  // the slice's first groups, asked for at the start
    constexpr uint32_t PACE_A = get_arg(args::pace_first);        // the cycles to group HEAD_GROUPS's ask
    constexpr uint32_t PACE_P = get_arg(args::pace);              // the cycles a group after it
    static_assert(banks == NUM_DRAM_BANKS && banks == 2, "the host's count of DRAM banks is the part's (ids 6 and 7)");
    static_assert(
        N_b % banks == 0 && n_tiles % banks == 0, "a K tile-row's tiles of a bank are whole and back to back");
    static_assert(k_tiles % TAP_ROWS == 0 && k_tiles == TAP_ROWS * kp_kw * kp_c, "whole groups of three tap rows");
    static_assert(TAP_ROWS * N_b * tile_bytes <= MCAST_PACKET, "a group's multicast is one packet");
    constexpr uint32_t per_bank = N_b / banks;  // tiles a read
    constexpr uint32_t row_bytes = N_b * tile_bytes;
    constexpr uint32_t t_all = k_tiles * N_b;
    constexpr uint32_t groups = k_tiles / TAP_ROWS;
    static_assert(groups * sizeof(uint32_t) <= tile_bytes, "a flag a group in the ring's spare entry");
    // Two words: bits 0-9 this cluster's first channel tile, bits 11-30 the group's rectangle; and which injector it
    // is.
    const uint32_t arg = get_arg(args::col_root);
    constexpr uint32_t noc = 0;
    const uint32_t col_start = arg & 0x3ff;
    const uint32_t me = get_arg(args::col_me);  // this injector's groups: me, me + INJ, ...
    const uint32_t own_groups = me < groups ? (groups - me + INJ - 1) / INJ : 0;
    // The ring's address (the NIU's view of L1), as DataflowBuffer::get_write_ptr() gives it for a fresh ring.
    const LocalDFBInterface& intf = get_local_dfb_interface(dfb::cb_weight);
    const uint32_t ring = intf.tc_slots[intf.tc_idx].ptr;
    const auto acc_weight = TensorAccessor(tensor::weight);
    uint64_t bank_src[banks];  // the group's first page of each bank, K tile-row 0
    for (uint32_t k = 0; k < banks; ++k) {
        bank_src[k] = acc_weight.get_noc_addr(col_start + k);
    }
    constexpr uint32_t row_pitch = (n_tiles / banks) * tile_bytes;  // a bank's pages of a K tile-row to the next row's
    // Ring K tile-row s = 3 g + a is the prepared weight's K tile-row a * (kW * C_in_t) + g (see the head comment).
    constexpr uint32_t tap_pitch = kp_kw * kp_c * row_pitch;
    constexpr uint32_t read_bytes = per_bank * tile_bytes;
    const uint32_t bank_node[banks] = {
        static_cast<uint32_t>(bank_src[0] >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK,
        static_cast<uint32_t>(bank_src[1] >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK};
    // This injector's group k (group g of the slice): its three rows from both banks: the read buffer's node and
    // transaction id a bank, three reads each.
    auto ask = [&](uint32_t own) __attribute__((always_inline)) {
        const uint32_t g = me + own * INJ;
        for (uint32_t k = 0; k < banks; ++k) {
            COL_CMD(OVERLAY_RD_CMD_BUF, SRC_COORD, bank_node[k]);
            COL_CMD(OVERLAY_RD_CMD_BUF, TR_ID, 6 + k);
            const uint32_t src = static_cast<uint32_t>(bank_src[k]) + g * row_pitch;
            const uint32_t at = ring + g * TAP_ROWS * row_bytes + k * read_bytes;
            for (uint32_t a = 0; a < TAP_ROWS; ++a) {
                COL_CMD(OVERLAY_RD_CMD_BUF, SRC_ADDR, src + a * tap_pitch);
                COL_CMD(OVERLAY_RD_CMD_BUF, DEST_ADDR, at + a * row_bytes);
                __builtin_riscv_ttrocc_cmdbuf_issue_trans(OVERLAY_RD_CMD_BUF);
            }
        }
    };
    COL_CMD(OVERLAY_RD_CMD_BUF, LEN_BYTES, read_bytes);
    // The asks by the clock: the slice's group g not before due(g) cycles from this hart's start.
    auto now = []() __attribute__((always_inline)) {
        uint64_t c;
        asm volatile("rdcycle %0" : "=r"(c));
        return static_cast<uint32_t>(c);
    };
    auto due = [](uint32_t g) __attribute__((always_inline)) {
        return g < HEAD_GROUPS ? 0u : PACE_A + (g - HEAD_GROUPS) * PACE_P;
    };
    const uint32_t t_start = now();
    // (all count this injector's own groups)
    uint32_t issued = 0;                        // asked for
    uint32_t rows_in = 0;                       // (their K tile-rows in this cluster's ring)
    uint32_t landed = 0;                        // in this cluster's ring
    uint32_t flagged = 0;                       // this cluster's own flag set
    uint32_t sent = 0;                          // sent on
    uint32_t row = 0;                           // (K tile-rows sent of the group being sent)
    bool tree_seen = false, tree_free = false;  // (the group being sent: its VC's last user has landed here; and left)
    uint32_t t_seen = 0;
    uint32_t t_next = due(me);
    if (own_groups && t_next == 0) {
        ask(0);  // a group of the head: before anything else
        issued = 1;
        t_next = due(me + INJ);
    }
    asm volatile("" ::: "memory");  // (nothing of what follows before it)

    // The write buffer's state for the wave, set once (what ncrisc_noc_fast_write writes a call): a non-posted
    // multicast into the rectangle, on a transaction id of its own.
    const uint32_t sx = (arg >> 11) & 0x1f, sy = (arg >> 16) & 0x1f, ex = (arg >> 21) & 0x1f, ey = (arg >> 26) & 0x1f;
    const uint32_t dests = (ex - sx + 1) * (ey - sy + 1) - 1;
    COL_CMD(OVERLAY_WR_CMD_BUF, MISC, CMD_BUF_MISC_WRITE_TRANS | CMD_BUF_MISC_MULTICAST);
    COL_CMD(OVERLAY_WR_CMD_BUF, RESP_VC, NOC_OVERLAY_MCAST_RESP_VC);
    COL_CMD(OVERLAY_WR_CMD_BUF, TR_ID, MCAST_TRID);
    COL_CMD(
        OVERLAY_WR_CMD_BUF,
        DEST_COORD,
        static_cast<uint32_t>(get_noc_multicast_addr(sx, sy, ex, ey, 0, noc) >> NOC_ADDR_COORD_SHIFT) &
            NOC_COORDINATE_MASK);
    COL_CMD(OVERLAY_WR_CMD_BUF, MCAST_DESTS, dests);
    COL_CMD(OVERLAY_WR_CMD_BUF, MAX_BYTES_IN_PACKET, MCAST_PACKET);
    auto send = [](uint32_t src, uint32_t dst, uint32_t bytes) __attribute__((always_inline)) {
        COL_CMD(OVERLAY_WR_CMD_BUF, SRC_ADDR, src);
        COL_CMD(OVERLAY_WR_CMD_BUF, DEST_ADDR, dst);
        COL_CMD(OVERLAY_WR_CMD_BUF, LEN_BYTES, bytes);
        __builtin_riscv_ttrocc_cmdbuf_issue_trans(OVERLAY_WR_CMD_BUF);
    };
    const uint32_t flags = ring + t_all * tile_bytes;  // the landing flags: the ring's spare entry, a word a group

    while (sent < own_groups) {
        // 1. Ask, when the group is due; WINDOW groups in flight at most.
        if (issued < own_groups && issued - landed < WINDOW && now() - t_start >= t_next) {
            ask(issued);
            ++issued;
            t_next = due(me + issued * INJ);
        }
        // 2. What has landed: this hart asked, so its count is exact (the rows asked for less a bank's requests
        // outstanding). Bank 1 is looked at only where bank 0 has a row more.
        if (rows_in < issued * TAP_ROWS) {
            uint32_t rows = issued * TAP_ROWS - static_cast<uint32_t>(__builtin_riscv_ttrocc_scmdbuf_tr_ack_trid(6));
            if (rows > rows_in) {
                const uint32_t rows1 =
                    issued * TAP_ROWS - static_cast<uint32_t>(__builtin_riscv_ttrocc_scmdbuf_tr_ack_trid(7));
                rows = rows < rows1 ? rows : rows1;
                rows_in = rows > rows_in ? rows : rows_in;
                while (rows_in >= (landed + 1) * TAP_ROWS) {
                    ++landed;
                }
            }
        }
        // 3. This cluster's own flag: the rows are in its ring. (The word is the flag multicast's source too.)
        while (flagged != landed) {
            const uint32_t g = me + flagged * INJ;
            *reinterpret_cast<volatile uint32_t*>(
                static_cast<uintptr_t>(flags + g * sizeof(uint32_t) + MEM_L1_UNCACHED_BASE)) = 1;
            ++flagged;
        }
        // 4. Send on, data on multicast VC 8 + g % 2, the group's flag behind its last row on VC 10 + g % 2: a group
        // in one packet once it has landed; a group of the HEAD row by row as its rows land. The clusters' L1s take
        // the slice's multicasts one after the other, and that chain ends the call: it starts with the head's first
        // row, well before the head's first whole group. No more than ACK_WINDOW groups' acknowledgements outstanding
        // (the NIU counts them a transaction id).
        if (sent < own_groups) {
            const uint32_t g = me + sent * INJ;
            uint32_t avail = rows_in - sent * TAP_ROWS;  // rows landed of the group being sent
            avail = avail < TAP_ROWS ? avail : TAP_ROWS;
            // The tree: group g - DATA_VCS went on this VC, from another cluster. Its flag in THIS cluster's ring
            // says its data are all here; its reservation is gone TREE_FREE cycles later.
            if (!tree_free && avail && dests) {
                if (g < DATA_VCS) {
                    tree_free = true;
                } else if (!tree_seen) {
                    if (*reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(
                            flags + (g - DATA_VCS) * sizeof(uint32_t) + MEM_L1_UNCACHED_BASE)) != 0) {
                        tree_seen = true;
                        t_seen = now();
                    }
                } else {
                    tree_free = now() - t_seen >= TREE_FREE;
                }
            }
            // Whole, or by rows: a group of the head, and any group whose predecessor has landed here already (its
            // flag): the clusters' L1s are idle then, and a row that is here can go at once.
            bool go = avail == TAP_ROWS;
            if (!go && avail > row && tree_free) {
                go = g < HEAD_GROUPS || *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(
                                            flags + (g - 1) * sizeof(uint32_t) + MEM_L1_UNCACHED_BASE)) != 0;
            }
            if (!dests) {
                sent = flagged;
            } else if (
                tree_free && go && avail > row &&
                __builtin_riscv_ttrocc_scmdbuf_tr_ack_trid(MCAST_TRID) <= ACK_WINDOW * 2 * dests) {
                const uint32_t slot = ring + (g * TAP_ROWS + row) * row_bytes;
                COL_CMD(OVERLAY_WR_CMD_BUF, REQ_VC, NOC_MULTICAST_WRITE_VC + g % DATA_VCS);
                send(slot, slot, (avail - row) * row_bytes);
                row = avail;
                uint32_t packets = 1;
                if (row == TAP_ROWS) {
                    // (the group is whole here, so step 3 has set this cluster's own flag: the flag's source)
                    const uint32_t flag = flags + g * sizeof(uint32_t);
                    COL_CMD(OVERLAY_WR_CMD_BUF, REQ_VC, NOC_MULTICAST_WRITE_VC + DATA_VCS + g % 2);
                    send(flag, flag, sizeof(uint32_t));
                    ++sent;
                    row = 0;
                    packets = 2;
                    tree_free = tree_seen = false;
                }
                noc_nonposted_writes_num_issued[noc] += packets;  // (the library's counts)
                noc_nonposted_writes_acked[noc] += packets * dests;
            }
        }
    }
    while (__builtin_riscv_ttrocc_scmdbuf_tr_ack_trid(MCAST_TRID) != 0) {
    }
    noc_reads_num_issued[noc] += own_groups * TAP_ROWS * banks;  // (the library's count of this hart's reads)
    const uint64_t my_xy = noc_local_xy();
    init_wr_cmd_buf(my_xy);  // the command buffers as the library leaves them
    init_rd_cmd_buf(my_xy);

    DataflowBuffer weight(dfb::cb_weight);
    weight.reserve_back(t_all);
    ASSERT(weight.get_write_ptr() == ring + MEM_L1_UNCACHED_BASE && weight.get_stride_size() == tile_bytes);
    ASSERT(acc_weight.get_aligned_page_size() == tile_bytes);
    weight.push_back(t_all);  // for the ring's protocol alone
    // Hand the hart back with id 0 in its tag registers.
    noc_async_read_set_trid(0, noc);
    noc_async_write_set_trid(0, noc);
}
