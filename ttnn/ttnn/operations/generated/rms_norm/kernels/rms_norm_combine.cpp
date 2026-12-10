// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm combine (sharded_width and width_split_combine): the cross-core combine of a row's statistic. One thread on
// every core of a combine group (the G cores that share the rows: the shard grid, in shard order; or, split, the G
// cores of one tile-row). Core 0 of the group is the combiner. Several groups may run side by side (split: one per
// tile-row): group `group_id` owns entries [group_id * G, +G) of the group_noc arrays and [group_id * mcast_rects,
// +mcast_rects) of the rectangle arrays; its rings and semaphores are its own cores'.
//
// One ring from this kernel to the compute, `gather` (a ring bound to the compute costs its unpack and pack threads'
// firmware a walk at start-up and a drain at exit, and this kernel a set-up). It holds D slots of GT + 1 entries; row r
// uses slot r mod D: the row's GT partials (filled and read on the combiner only), then the row's rinv tile, in the
// order the combiner's compute takes them.
//
// Per tile-row r of the shard:
//   send_partial    every core: the compute's partial Σx² tile of r (its column slice) -> the combiner's
//                   `gather` ring, entry (r mod D) * (GT + 1) + group_index; then the combiner's gather semaphore
//                   of slot r mod D up by one. GT = `gather_tiles` = G rounded up to even: an odd group's slot has
//                   one pad tile at index G, which no core writes and the combiner zeroes once at the start.
//   gather_row      combiner: once that semaphore reads G, the G partials of r are in place: credit them to
//                   the compute (push GT), which sums them pairwise, reduces the sum along the row and computes
//                   rinv into `rinv_out`.
//   broadcast_rinv  combiner: the rinv tile of r -> every core's `gather` ring, entry (r mod D) * (GT + 1) + GT;
//                   then every core's rinv semaphore up by one. The data goes by NoC multicast, one per rectangle
//                   of the shard grid (`rinv_multicast`; a multicast does not write its sender, so the combiner
//                   writes itself by unicast), or by one unicast write per core. A multicast takes no transaction
//                   id: it goes out under the hart's sticky tag, which this kernel set to the user id 0 at its start.
//   receive_rinv    every core: once its rinv semaphore reads r + 1, rinv of r is in place: credit it. The
//                   combiner pushes 1 (behind the row's GT partials); any other core pushes the whole slot, GT + 1,
//                   and its compute reads rinv at index GT of the front (it holds no partials: those GT entries are
//                   never written there).
//
// Lookahead D (`rows_in_flight`): the partials of rows 0 .. D-1 are sent first; the partial of r + D after rinv of
// r has been received. The compute squares row r + D only after it has normalized row r with rinv of r, so a core
// is at most D rows ahead of the combiner, and every remote slot it writes has been consumed:
//   - gather slot of r + D: the combiner credited (and its compute reduced) the partials of r before it sent
//     rinv of r, which this core needed before it could square r + D;
//   - rinv entry of r + D on a core: the combiner sends it only after that core's partial of r + D, which the core
//     sent after its compute popped rinv of r (the slot's last entry).
// The gather semaphores are one per in-flight slot, because a core may send r + 1 before another core sent r:
// one counter over all rows would complete row r with the wrong partials. A slot's semaphore is set back to 0
// before rinv of its row is sent, so no increment of the next row on that slot can race the reset. The rinv
// semaphore counts up over the rows (the combiner sends the rows in order, each write landed before its
// increment) and is set back to 0 at the end, when every increment of this run has arrived.
//
// Remote ring slots: every core of the group has the same ring layout (one program, one allocation), and no
// entry of `gather` has been reserved when the kernel starts, so the ring's write pointer then is its base on
// every core. The NoC calls take the uncached alias get_write_ptr() returns and map it back. A row's pushes add up
// to one slot on every core (GT then 1, or GT + 1), so row r's entries are slot r mod D of the ring everywhere.
//
// Order of the first statements (the reasons are at the statements).
// A core's partial goes out as soon as its compute has made it: before the wait for it the kernel has read one
// argument word (`send_word`: the core's index in its group, the combiner's coordinates, whether it is the combiner),
// set its tags, constructed both rings and programmed the destination into the write command buffer
// (noc_async_write_one_packet_with_trid_set_state; the writes are ..._with_state, under the user id 0), and the
// combiner has reserved row 0's gather slot. Row 0's send stands outside the rows' loop and row 0's gather is written
// out around it on the combiner: the wait for the G increments and the credit follow its own send directly, and the
// slot's semaphore is set back to 0 after the credit (still before rinv of the row goes out). The row count, the rinv
// semaphores and the rectangles are read after that, the rectangles per row on the combiner alone. The combiner
// therefore sends its partials of rows 1 .. D-1 after row 0's credit; the other cores keep the order above.
//
// Protocol (any ring a NoC transfer from another core fills): every ring is explicit sync, listed in this kernel's
// disable_dfb_implicit_sync_for; every NoC transfer carries the user transaction id 0, and the read and write tags are
// set to the user id first and handed back last.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "experimental/kernel_args.h"

namespace {

constexpr uint32_t D = RMS_NORM_ROWS_IN_FLIGHT;
static_assert(D >= 1 && D <= 4, "COMBINE_ROWS_IN_FLIGHT_MAX: four gather semaphores at most");

}  // namespace

void kernel_main() {
    constexpr uint32_t G = get_arg(args::group_cores);
    constexpr uint32_t GT = get_arg(args::gather_tiles);  // partials per gather slot: G, or G + 1 zero pad
#ifdef RMS_NORM_STAT_ROWS
    // Row-form statistic: a row's partials are ONE gather tile, and a partial is ONE write. Every core's partial is two
    // face rows of 16 values, one after the other in its sq_acc tile (its row sums 0-15, then 16-31: rows 7 and 8 of
    // face 0), written as 32 contiguous values to face-rows 2 * group_index and 2 * group_index + 1 of that tile: eight
    // cores a face, the even face-rows holding sums 0-15 and the odd ones sums 16-31. The combiner's compute sums the
    // even and the odd rows of the tile down its columns.
    // The face-rows after the last core's, up to the end of its face (a group that is not a multiple of 8), must be
    // zero for that sum: one NoC zero write per slot at the combiner's start, ahead of its own first send (its
    // compute's partial is still being made then). Faces past the last core's are not read.
    static_assert(GT == 1 && G <= 32, "row partials: one gather tile holds the group's 32 pairs of face-rows");
    static_assert(get_arg(args::partial_reduced) != 0, "row partials are reduced partials");
#else
    static_assert(GT == G || GT == G + 1, "a gather slot is the G partials and at most one pad tile");
#endif
    constexpr uint32_t SLOT = GT + 1;  // entries of a row's slot of `gather`: its GT partials, then its rinv tile
    static_assert(get_arg(args::rows_in_flight) == D, "one lookahead for the host, the define and the kernel");
    // One group (a sharded input): the arrays are that group's, indexed from 0.
    constexpr bool one_group = get_arg(args::groups) == 1;
    constexpr bool rinv_multicast = get_arg(args::rinv_multicast) != 0;
    constexpr uint32_t mcast_rects = get_arg(args::mcast_rects);
    // The rinv count goes out as a semaphore multicast per rectangle (set to row + 1) instead of G unicast
    // increments; it rides the rinv data's rectangles, so it needs rinv_multicast.
    constexpr bool rinv_sem_multicast = get_arg(args::rinv_sem_multicast) != 0;
    // Each core's partial is a column (the compute reduced its slice in-tile): faces 0 and 2 only are sent.
    constexpr bool partial_reduced = get_arg(args::partial_reduced) != 0;
    // The partials, likewise: the gather increment follows the partial's write without waiting for its ack.
    constexpr bool gather_ordered = get_arg(args::gather_ordered) != 0;
    // The ordered form of the broadcast (broadcast_rinv_ordered): needs both multicasts.
    constexpr bool rinv_ordered = get_arg(args::rinv_ordered) != 0;
    static_assert(!rinv_ordered || rinv_sem_multicast, "the ordered broadcast sends the count by multicast");
    static_assert(!rinv_sem_multicast || rinv_multicast, "the count's multicast uses the rinv data's rectangles");
    constexpr NocOptVals user_txn = {.trid = 0};

    // Critical first. The call's critical chain on a combine call runs through this kernel's first statements: every
    // core's partial, their convergence on the combiner, the combiner's credit of the gathered partials, and from there
    // its compute's statistic and that core's own normalize (the other cores finish earlier). On this hart a runtime
    // argument's load and an uncached load each cost as much as many instructions. So everything a core can do before
    // its compute's partial exists is done before the wait for it (the tags, both rings, the count's semaphore, the
    // destination's state in the command buffer; on the combiner the reserve of row 0's gather slot), from one argument
    // word; the first send stands outside the rows' loop, so that none of the loop's invariants (the row count, the
    // rinv semaphores, the rectangles) is hoisted ahead of it; on the combiner the credit of row 0's partials follows
    // its own send with nothing in between; and every block operation is inlined, because a closure that escapes into a
    // function out of line is built on the stack, field by field, ahead of the send. What the first send reads, in one
    // word of the core's own arguments (the host's `send_word`).
    const uint32_t send_word = get_arg(args::send_word);
    const uint32_t group_index = send_word & 0xff;
    const uint32_t combiner_x = (send_word >> 8) & 0xff;  // core 0 of the group
    const uint32_t combiner_y = (send_word >> 16) & 0xff;
    const bool is_combiner = (send_word >> 24) != 0;
    Noc noc;
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());

    DataflowBuffer sq_acc(dfb::sq_acc);
    DataflowBuffer gather(dfb::gather);
    const uint32_t gather_base = gather.get_write_ptr();
    Semaphore<> partials_arrived[D] = {
        Semaphore<>(sem::partials_arrived_0),
#if RMS_NORM_ROWS_IN_FLIGHT > 1
        Semaphore<>(sem::partials_arrived_1),
#endif
#if RMS_NORM_ROWS_IN_FLIGHT > 2
        Semaphore<>(sem::partials_arrived_2),
#endif
#if RMS_NORM_ROWS_IN_FLIGHT > 3
        Semaphore<>(sem::partials_arrived_3),
#endif
    };
    const uint32_t tile_bytes = sq_acc.get_entry_size();
    const uint32_t face_bytes = tile_bytes / 4;  // a 16 x 16 face of a 32 x 32 tile

    auto send_partial = [&](uint32_t row) __attribute__((always_inline)) {
#ifdef RMS_NORM_STAT_ROWS
        const uint32_t row_bytes = face_bytes / 16;  // one face row: 16 values
        const uint32_t to = gather_base + (row % D) * SLOT * tile_bytes + group_index * 2 * row_bytes;
#else
        const uint32_t to = gather_base + ((row % D) * SLOT + group_index) * tile_bytes;
#endif
        // The partial's writes with the destination's state set once, ahead of the wait for the partial (the
        // plain calls of dataflow_api.h under the user id 0; Noc::async_write programs every register of the
        // command buffer for each write, after the wait). The addresses are the rings' cached views, as the Noc
        // wrapper maps them. Nothing else uses the write command buffer between the state and the writes.
        const uint32_t to_l1 = to - MEM_L1_UNCACHED_BASE;
        noc_async_write_one_packet_with_trid_set_state(
            get_noc_addr(combiner_x, combiner_y, 0, noc.get_noc_id()), write_cmd_buf, noc.get_noc_id());
        sq_acc.wait_front(1);
        const uint32_t from = sq_acc.get_read_ptr() - MEM_L1_UNCACHED_BASE;
#ifdef RMS_NORM_STAT_ROWS
        // A row-form partial: rows 7 and 8 of face 0 (sums 0-15, then 16-31), one write of 32 values.
        (void)partial_reduced;
        noc_async_write_one_packet_with_trid_with_state(from + 7 * row_bytes, to_l1, 2 * row_bytes, user_txn.trid);
#else
        if constexpr (partial_reduced) {
            // A column partial: column 0 lives in faces 0 and 2 (rows 0-15 and 16-31); only they travel, at the
            // same offsets in the slot. Faces 1 and 3 of the slot are never written (nor read for the result).
            noc_async_write_one_packet_with_trid_with_state(from, to_l1, face_bytes, user_txn.trid);
            noc_async_write_one_packet_with_trid_with_state(
                from + 2 * face_bytes, to_l1 + 2 * face_bytes, face_bytes, user_txn.trid);
        } else {
            noc_async_write_one_packet_with_trid_with_state(from, to_l1, tile_bytes, user_txn.trid);
        }
#endif
        if constexpr (gather_ordered) {
            // Departed before it is counted: the increment follows the write to the same core on the same NoC
            // and virtual channel, so it lands behind it.
            noc.async_writes_flushed<NocOptions::TXN_ID>(user_txn);
        } else {
            noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);  // landed before it is counted
        }
        partials_arrived[row % D].up(noc, combiner_x, combiner_y, 1);
        sq_acc.pop_front(1);
    };

#ifdef RMS_NORM_STAT_ROWS
    // The face-rows after the last core's in its face: zero for the whole run (the column sum's identity). No core
    // writes them, so zeroing them here cannot race a partial; the compute reads the tile only after the first push.
    if (is_combiner && G % 8 != 0) {
        const uint32_t row_bytes = face_bytes / 16;
        for (uint32_t slot = 0; slot < D; ++slot) {
            noc.async_write_zeros(
                gather, (8 - G % 8) * 2 * row_bytes, {.offset_bytes = slot * SLOT * tile_bytes + G * 2 * row_bytes});
        }
        noc.write_zeros_l1_barrier();
    }
#else
    // The pad tile of every gather slot is zero for the whole run (the pairwise sum's identity). No core writes it,
    // so zeroing it here cannot race a partial; the compute reads it only after the first push.
    if (is_combiner && GT > G) {
        for (uint32_t slot = 0; slot < D; ++slot) {
            noc.async_write_zeros(gather, tile_bytes, {.offset_bytes = (slot * SLOT + G) * tile_bytes});
        }
        noc.write_zeros_l1_barrier();
    }
#endif
    // A core of a combine group holds at least one tile-row (the host engages no other), so row 0's partial goes
    // out before the row count is read; and row 0's gather (gather_row, below) is written out around it on the
    // combiner: the reserve ahead of its own partial, the wait and the credit right behind its own send. The
    // combiner's partials of rows 1 .. D-1 follow that credit instead of preceding it: each row slot has its own
    // semaphore, and the compute makes those partials before its statistic either way.
    if (is_combiner) {
        gather.reserve_back(GT);
    }
    send_partial(0);
    if (is_combiner) {
        partials_arrived[0].wait(G);
        gather.push_back(GT);  // the statistic's start: nothing stands between the last partial and this credit
        partials_arrived[0].set(0);  // before rinv of row 0 goes out: no increment of row D can race it
    }

    // Everything after the first send.
    {
        const uint32_t rows = get_arg(args::num_rows);
#ifdef RMS_NORM_RINV_IN_SQ_ACC
        // The combiner's rinv rides sq_acc (one ring from the compute, in the order this kernel takes them: the
        // partials of rows 0..D-1, then per row rinv(row) and the partial of row + D).
        auto& rinv_out = sq_acc;
#else
        DataflowBuffer rinv_out(dfb::rinv_out);
#endif
        Semaphore<> rinv_arrived(sem::rinv_arrived);
        // The rinv entry of a row's slot: the same address on every core of the group (a multicast's one address).
        auto rinv_entry = [&](uint32_t row) { return gather_base + ((row % D) * SLOT + GT) * tile_bytes; };

        auto gather_row = [&](uint32_t row) __attribute__((always_inline)) {
            gather.reserve_back(GT);
            partials_arrived[row % D].wait(G);
            gather.push_back(GT);
            partials_arrived[row % D].set(0);  // before rinv of `row` goes out: no increment of row + D races it
        };

        // broadcast_rinv, ordered form (`rinv_ordered`): no write barrier between the data and its count. Per
        // rectangle the rinv tile goes by multicast and the count (row + 1, from the combiner's local `rinv_count`
        // word) by a semaphore multicast right behind it, on the same NoC and the same virtual channel: each
        // destination sees the data before the count. The combiner's own rectangle is a loopback multicast (the
        // sender counted among the destinations), so the combiner's own count also lands behind its own data. A
        // combiner alone in its rectangle writes itself by unicast and sets its count after a barrier. The source words
        // (the rinv_out entry, rinv_count) are only flushed (read by the NoC) before they change. Set-up ahead of the
        // wait (read per row here, on the combiner alone and in the shadow of its compute's statistic): the slot, the
        // count's source word and every rectangle's arguments are ready before the rinv_out wait, so only the NoC
        // commands follow the statistic. rinv_count may change here: the previous row's broadcast flushed it
        // (async_writes_flushed) before it returned.
        auto broadcast_rinv_ordered = [&](uint32_t row) __attribute__((always_inline)) {
            const uint32_t rect_base = one_group ? 0u : get_arg(args::group_id) * mcast_rects;
            const uint32_t slot = rinv_entry(row);
            Semaphore<> rinv_count(sem::rinv_count);  // the combiner's source word of the ordered count multicast
            rinv_count.set(row + 1);
            // Per rectangle: the destinations of its multicasts, the combiner among them (0: none, a range holding
            // only the combiner or a group's padding entry), and whether the combiner is inside (loopback).
            uint32_t rect_n[mcast_rects];
            bool rect_in[mcast_rects];
            uint32_t rect_a[mcast_rects], rect_b[mcast_rects], rect_c[mcast_rects], rect_e[mcast_rects];
            bool self_written = false;
            for (uint32_t r = 0; r < mcast_rects; ++r) {
                const uint32_t i = rect_base + r;
                const uint32_t dests = get_arg(args::rect_dests)[i];
                rect_a[r] = get_arg(args::rect_x0)[i];
                rect_b[r] = get_arg(args::rect_y0)[i];
                rect_c[r] = get_arg(args::rect_x1)[i];
                rect_e[r] = get_arg(args::rect_y1)[i];
                rect_in[r] = dests != 0 && rect_a[r] <= combiner_x && combiner_x <= rect_c[r] &&
                             rect_b[r] <= combiner_y && combiner_y <= rect_e[r];
                rect_n[r] = dests + (rect_in[r] ? 1u : 0u);
                self_written = self_written || rect_in[r];
            }
            rinv_out.wait_front(1);
            for (uint32_t r = 0; r < mcast_rects; ++r) {
                const uint32_t n = rect_n[r];
                if (n == 0) {
                    continue;  // a range holding only the combiner, or a group's padding entry
                }
                const noc_dst_args_mcast_t<MulticastEndpoint> to = {
                    .noc_x_start = rect_a[r],
                    .noc_y_start = rect_b[r],
                    .noc_x_end = rect_c[r],
                    .noc_y_end = rect_e[r],
                    .addr = slot};
                if (rect_in[r]) {
                    noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                        rinv_out, MulticastEndpoint{}, tile_bytes, n, {}, to);
                } else {
                    noc.async_write_multicast(rinv_out, MulticastEndpoint{}, tile_bytes, n, {}, to);
                }
                if (rect_in[r]) {
                    rinv_count.relay_multicast<NocOptions::MCAST_INCL_SRC>(
                        noc, rinv_arrived, rect_a[r], rect_b[r], rect_c[r], rect_e[r], n);
                } else {
                    rinv_count.relay_multicast(noc, rinv_arrived, rect_a[r], rect_b[r], rect_c[r], rect_e[r], n);
                }
            }
            if (!self_written) {  // the combiner alone in its rectangle (or the group is the combiner)
                noc.async_write<NocOptions::TXN_ID>(
                    rinv_out,
                    UnicastEndpoint{},
                    tile_bytes,
                    {},
                    {.noc_x = combiner_x, .noc_y = combiner_y, .addr = slot},
                    user_txn);
                noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
                rinv_arrived.set(row + 1);
            }
            noc.async_writes_flushed();  // the rinv_out entry and rinv_count read by the NoC before either changes
            rinv_out.pop_front(1);
        };

        auto broadcast_rinv = [&](uint32_t row) __attribute__((always_inline)) {
            const uint32_t rect_base = one_group ? 0u : get_arg(args::group_id) * mcast_rects;
            const uint32_t group_base = one_group ? 0u : get_arg(args::group_id) * G;
            rinv_out.wait_front(1);
            const uint32_t slot = rinv_entry(row);
            if constexpr (rinv_multicast) {
                for (uint32_t r = 0; r < mcast_rects; ++r) {
                    const uint32_t i = rect_base + r;
                    const uint32_t dests = get_arg(args::rect_dests)[i];
                    if (dests == 0) {
                        continue;  // a range holding only the combiner, or a group's padding entry
                    }
                    noc.async_write_multicast(
                        rinv_out,
                        MulticastEndpoint{},
                        tile_bytes,
                        dests,
                        {},
                        {.noc_x_start = get_arg(args::rect_x0)[i],
                         .noc_y_start = get_arg(args::rect_y0)[i],
                         .noc_x_end = get_arg(args::rect_x1)[i],
                         .noc_y_end = get_arg(args::rect_y1)[i],
                         .addr = slot});
                }
                noc.async_write<NocOptions::TXN_ID>(
                    rinv_out,
                    UnicastEndpoint{},
                    tile_bytes,
                    {},
                    {.noc_x = combiner_x, .noc_y = combiner_y, .addr = slot},
                    user_txn);
                noc.async_write_barrier();
            } else {
                for (uint32_t j = 0; j < G; ++j) {
                    noc.async_write<NocOptions::TXN_ID>(
                        rinv_out,
                        UnicastEndpoint{},
                        tile_bytes,
                        {},
                        {.noc_x = get_arg(args::group_noc_x)[group_base + j],
                         .noc_y = get_arg(args::group_noc_y)[group_base + j],
                         .addr = slot},
                        user_txn);
                }
            }
            noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);  // every copy landed before any is counted
            if constexpr (rinv_sem_multicast) {
                // The count itself, by multicast: the combiner's own word is set to row + 1 (its receive), then
                // written to every other core of the group, one semaphore multicast per rectangle (the rinv data's).
                // The next row's barrier above, or the one before the reset, retires each before the word changes.
                rinv_arrived.set(row + 1);
                for (uint32_t r = 0; r < mcast_rects; ++r) {
                    const uint32_t i = rect_base + r;
                    const uint32_t dests = get_arg(args::rect_dests)[i];
                    if (dests == 0) {
                        continue;
                    }
                    rinv_arrived.set_multicast(
                        noc,
                        get_arg(args::rect_x0)[i],
                        get_arg(args::rect_y0)[i],
                        get_arg(args::rect_x1)[i],
                        get_arg(args::rect_y1)[i],
                        dests);
                }
            } else {
                for (uint32_t j = 0; j < G; ++j) {
                    rinv_arrived.up(
                        noc,
                        get_arg(args::group_noc_x)[group_base + j],
                        get_arg(args::group_noc_y)[group_base + j],
                        1);
                }
            }
            rinv_out.pop_front(1);
        };

        // The combiner credited the row's GT partials in gather_row; any other core credits the whole slot here.
        const uint32_t rinv_credit = is_combiner ? 1u : SLOT;
        auto receive_rinv = [&](uint32_t row) __attribute__((always_inline)) {
            gather.reserve_back(rinv_credit);
            rinv_arrived.wait_min(row + 1);
            gather.push_back(rinv_credit);
        };

        // One more call site of the send: before row `row` is gathered and received, the partials of every row up
        // to row + D - 1 are sent, which is rows 1 .. D-1 ahead of row 0 (row 0's went first) and row r + D right
        // after rinv of r was received.
        uint32_t sent = 1;
        for (uint32_t row = 0; row < rows; ++row) {
            for (; sent < rows && sent < row + D; ++sent) {
                send_partial(sent);
            }
            if (is_combiner) {
                if (row != 0) {
                    gather_row(row);  // row 0's is written out around the first send
                }
                if constexpr (rinv_ordered) {
                    broadcast_rinv_ordered(row);
                } else {
                    broadcast_rinv(row);
                }
            }
            receive_rinv(row);
        }
        // Every increment of this run has arrived (each was waited for): leave the semaphore at 0 for the next
        // run. The combiner's word is the source of its last count multicast: that multicast has read it once it
        // landed.
        if constexpr (rinv_sem_multicast && !rinv_ordered) {
            noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
        }
        rinv_arrived.set(0);
        Semaphore<>(sem::rinv_count).set(0);
    }

    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
