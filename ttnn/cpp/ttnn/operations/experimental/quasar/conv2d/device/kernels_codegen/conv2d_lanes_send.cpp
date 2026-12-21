// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES: an injector's sender. The hart owns one rectangle of cores and one multicast
// channel for the whole call (`rect`: the rectangle's NoC corners, its destinations and its channel) and sends
// stream `stream`'s slots there in order, out of the core's own store into the same place of every destination's
// (conv2d_lanes.hpp): slot s once it is whole in this core's store, as ONE packet of the slot's mark and tiles. A
// core has a sender, a kernel of its own with its own transaction id (`send_trid`), for each rectangle and stream
// it sends.
//
// Who fills this core's store with the stream (`proof_lag`): the core's own reader, which stores a slot's mark once
// its reads are acknowledged; or the sender of another core (the feeder of a one-sender plan), whose packets bring a
// slot's mark with its tiles, so the next slot's mark proves it whole here, as at every destination.
//
// What the sender keeps to:
//   - one sender and one channel a rectangle, so its packets arrive in the order they were sent, and the mark of slot
//     s + 1 proves slot s at every destination;
//   - every packet of the channel has one size (the mark rides in the packet; no word follows a packet), but the
//     end mark, which nothing follows, and with the bias rows (conv2d_lanes.hpp) the packet of a group's last slot,
//     which is longer by the next group's rows;
//   - at most `send_window` packets of the hart are unacknowledged, however fast the store fills.
//
// LANES_SEND_UNICAST (a column's sender, conv2d_lanes.hpp): each packet goes to every core of the rectangle as a
// unicast write on the runtime's unicast write channel, instead of one multicast. A core's packets then follow one
// another on one channel, so its marks arrive in the slots' order as a multicast's do; the window counts packets,
// each acknowledged by every core.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"

void kernel_main() {
    constexpr uint32_t window = get_arg(args::send_window);
    static_assert(window >= 1, "at least one packet on its way");
    constexpr uint32_t trid = get_arg(args::send_trid);  // the ids are a core's: conv2d_lanes.hpp names a stream's
    static_assert(lanes::is_send_trid(trid), "a sender's transaction id");
    // 0: the core's own reader fills the store, and a slot carries its mark once it is whole here.
    // 1: another core's sender fills it: a slot's mark comes with its packet, and the NEXT slot's mark proves it
    //    whole.
    constexpr uint32_t lag = get_arg(args::proof_lag);
    static_assert(lag <= 1, "a slot is proven by its own mark or by the next one's");

    const uint32_t rect = get_arg(args::rect);
    const uint32_t sx = rect & 0x3f, sy = (rect >> 6) & 0x3f, ex = (rect >> 12) & 0x3f, ey = (rect >> 18) & 0x3f;
    const uint32_t dests = (rect >> 24) & 0x3f;
    const uint32_t vc = NOC_MULTICAST_WRITE_VC + (rect >> 30);
    const uint32_t stream = get_arg(args::stream);
    const uint32_t nonce = get_arg(args::nonce);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);

    // A slot's mark and tiles go out as one packet: this hart's write buffer cuts its transactions at twice the
    // default packet. The kernel leaves it so: the firmware writes the default back into both command buffers of a
    // hart before every launch on it (overlay_cmd_buff_restore_launch_state in dm.cc: DM0 at the top of its launch
    // loop, every other hart when it is woken for a launch), so no later kernel finds it. The runtime's own count of
    // this hart's packets is two a slot where one is sent (ncrisc_noc_fast_write divides a write by the default
    // packet); under the overlay's NoC API no barrier reads that count: each reads the overlay's count of what is
    // outstanding.
    // Runtime direct: no kernel API sets a command buffer's packet size.
    static_assert(
        lanes::packet_bytes + (lanes::bias_rows ? lanes::rows_bytes : 0) <= 2 * NOC_OVERLAY_MAX_BYTES_IN_PACKET,
        "a slot is one packet");
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf,
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MAX_BYTES_IN_PACKET_REG_OFFSET / 8,
        2 * NOC_OVERLAY_MAX_BYTES_IN_PACKET);

    // One packet of `bytes` from the store's `from` into `to` of the store of every core of the rectangle. Not
    // inlined: every packet of the hart runs this one copy.
#ifdef LANES_SEND_UNICAST
    // The store of each core of the rectangle (the sender itself is no destination): worked out once, a packet's
    // place is an offset from it. The host counts a rectangle's cores as this loop does (`dests` of `rect`) and
    // names the most of any rectangle of the kernel's senders, `send_most_dests`.
    constexpr uint32_t kMostCores = 31;
    static_assert(get_arg(args::send_most_dests) <= kMostCores, "a store's address for each core of a rectangle");
    uint64_t core_store[kMostCores];
    uint32_t cores = 0;
    for (uint32_t y = sy; y <= ey; ++y) {
        for (uint32_t x = sx; x <= ex; ++x) {
            if (x != my_x[noc_index] || y != my_y[noc_index]) {
                core_store[cores++] = get_noc_addr(x, y, store, noc_index);
            }
        }
    }
    // Runtime direct: Noc::async_write takes a channel only as an option of its own and no transaction id to count.
    auto send = [&](uint32_t from, uint32_t to, uint32_t bytes) __attribute__((noinline)) {
        for (uint32_t i = 0; i < cores; ++i) {
            ncrisc_noc_fast_write<noc_mode, true>(
                noc_index,
                write_cmd_buf,
                store + from,
                core_store[i] + to,
                bytes,
                NOC_UNICAST_WRITE_VC,
                false,  // one core
                false,  // not linked
                1,
                true,
                false,  // acknowledged
                trid);
        }
    };
#else
    // The rectangle's address of the store's start: a packet's place is an offset from it (the place in a core's L1
    // is the low part of the address). The send holds what it needs by value: between two marks it is the hart's
    // whole round.
    const uint64_t rect_store = get_noc_multicast_addr(sx, sy, ex, ey, store, noc_index);
    // Runtime direct: Noc::async_write_multicast takes neither a channel nor a transaction id.
    auto send = [=](uint32_t from, uint32_t to, uint32_t bytes) __attribute__((noinline)) {
        ncrisc_noc_fast_write<noc_mode, true>(
            noc_index,
            write_cmd_buf,
            store + from,
            rect_store + to,
            bytes,
            vc,
            true,   // multicast
            false,  // not linked
            dests,
            true,   // the path is reserved
            false,  // acknowledged
            trid);
    };
#endif
    const uint32_t most_unacknowledged = (window - 1) * dests;
    for (uint32_t slot = 0; slot < lanes::slots; ++slot) {
        const uint32_t mark = lanes::mark_at(stream, slot);
        // The window ahead of the proof: the count only falls while the hart sends nothing, and what the hart does
        // between a slot's proof and its packet is what every core waits for.
        while (lanes::outstanding(trid) > most_unacknowledged) {
        }
        // The slot is whole here once the mark `lag` slots on is here (the end mark at the stream's end).
        const uint32_t proof = slot + lag < lanes::end_slot ? slot + lag : lanes::end_slot;
        while (*lanes::shared_word(store + lanes::mark_at(stream, proof)) != lanes::mark_word(nonce, proof)) {
        }
        // The slot's packet: its mark and tiles, and with the bias rows (conv2d_lanes.hpp), ahead of the mark, the
        // next group's rows where the slot carries them. (Under the switch whole: a build without the rows has
        // none of their instructions.)
        if constexpr (lanes::bias_rows) {
            const uint32_t rows = lanes::carries_rows(slot) ? lanes::rows_bytes : 0;
            send(mark - rows, mark - rows, slot == lanes::end_slot ? lanes::mark_bytes : lanes::packet_bytes + rows);
        } else {
            send(mark, mark, slot == lanes::end_slot ? lanes::mark_bytes : lanes::packet_bytes);
        }
    }
    while (lanes::outstanding(trid) != 0) {
    }
}
