// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul core reader (NCRISC, NoC0): the W feed.
//
// Grid column g computes the col-pairs i = g, g + C, g + 2C, ... (< n_items_total), each a 2-column stripe of the
// output over the full K. Every col-pair streams its W columns in K-rounds of kb x cw tiles. The column's cores take
// turns as the round's sender (rotating Mcast channel "w"): the sender reads the round's W tiles from DRAM into its
// own cb_w_block slot and multicasts them to the same slot of the other cores of the column.
//
// Chunked stream (perf round 2, w_chunked_rounds): EVERY round goes out in chunks of wkc K tiles (the start-up
// pattern of round 1, now for all items). The column's rounds form one stream of chunks J = 0, 1, ...; round
// R = J / (kb / wkc). Per chunk:
//   - its reads go under the chunk's own transaction id and are waited alone (async_read_barrier_with_trid), so a
//     round's first chunk is multicast while its later chunks are still being read;
//   - w_lead chunks are kept issued ahead ACROSS rounds: once this core is done with chunk J, the sender of chunk
//     J + w_lead issues it, so the next round's sender (a different core) reads its round while the current round is
//     still being multicast. The landing slot of a chunk ahead of the write pointer is reserved first, without
//     blocking (cb_pages_reservable_at_back): if compute still holds it, the issue waits for a later step (the
//     sender's own chunk is reserved blocking right before its send);
//   - split receive: right after a receiver has cleared chunk J's data-ready flag it acks chunk J + 1 to that
//     chunk's sender (its slot reserved first), and only then issues its own reads and pushes chunk J. So a
//     receiver's DRAM read issue (~41 cycles per tile) never sits between a flag and the next ack.
// The lead ramps up from START_LEAD at start-up (one more chunk every w_ramp steps), where A is loading too.
//
// Raw receive (bypasses ReceiverPipe::receive, ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/mcast_pipe.inl):
// receive(round) fuses the ack and the wait with no hook between them; the split ack above needs the two halves
// apart, so they are inlined on the channel's own semaphores and sender table (consumer-ready up on the chunk's
// sender; data-ready Flag wait + clear). The sender side stays the helper's SenderPipe::send.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

// Stage zones: compiled in only for a per-stage breakdown (host define MRS_STAGE_ZONES, env TT_MRS_STAGE_ZONES=1).
// Always on, the per-round zones overflow the device profiler's buffer under eval/ccl_perf.py's 600-call protocol.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_w_block = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);           // K tiles per round
    constexpr uint32_t num_kb = get_compile_time_arg_val(2);       // rounds per col-pair
    constexpr uint32_t Nt = get_compile_time_arg_val(3);           // W width in tiles (row stride of W pages)
    constexpr uint32_t cw = get_compile_time_arg_val(4);           // col-pair width in tiles
    constexpr uint32_t C = get_compile_time_arg_val(5);            // matmul grid columns
    constexpr uint32_t Q = get_compile_time_arg_val(6);            // col-pairs per ring step
    constexpr uint32_t n_items_total = get_compile_time_arg_val(7);  // col-pairs over all steps
    constexpr uint32_t G = get_compile_time_arg_val(8);            // ring size
    constexpr uint32_t Bw = get_compile_time_arg_val(9);           // a chip's block width in tiles (Nt / G)
    constexpr uint32_t half_w = get_compile_time_arg_val(10);      // East half width (West = Bw - half_w)
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t wkc = get_compile_time_arg_val(12);      // K tiles per W chunk (divides kb)
    constexpr uint32_t w_lead = get_compile_time_arg_val(13);   // chunks a sender's DRAM reads run ahead
    constexpr uint32_t w_lead0 = get_compile_time_arg_val(14);  // start-up lead (<= w_lead)
    constexpr uint32_t w_rot = get_compile_time_arg_val(15);    // West col-pair rotation (host west_rotation)
    constexpr uint32_t w_ramp = get_compile_time_arg_val(16);   // steps per extra chunk of lead at start-up
    constexpr auto w_args = TensorAccessorArgs<17>();
    constexpr uint32_t W_CT = get_named_compile_time_arg_val("w_ct_offset");
    constexpr uint32_t W_RT = get_named_compile_time_arg_val("w_rt_offset");
    using Mc = McastArgs<W_CT, W_RT>;
    constexpr auto mc = Mc();
    static_assert(kb % wkc == 0, "W chunks must tile the K-round");
    static_assert(w_lead0 >= 1 && w_lead0 <= w_lead && w_ramp >= 1, "lead must cover at least the chunk in flight");
    static_assert(
        Mc::pre_handshake && Mc::signal == DataReadySignal::Flag && Mc::transfer_mode == TransferMode::Multicast,
        "the raw receive below inlines a handshaked Flag hardware-multicast receive");
    constexpr uint32_t cpr = kb / wkc;  // chunks per round
    constexpr uint32_t chunk_tiles = wkc * cw;
    constexpr uint32_t chunk_bytes = chunk_tiles * w_tile_bytes;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t s = get_arg_val<uint32_t>(1);  // ring position of this chip
    const uint32_t g = get_arg_val<uint32_t>(2);  // grid column

    const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
    Noc noc;
    auto sender = mc.sender(noc);
    // the receive's two halves on the channel's own resources (see the head comment)
    auto data_ready = detail::make_mcast_semaphore<McastSemaphoreBinding{
        detail::positional_mcast_semaphore<W_CT, mcast_wire::DATA_READY>()}>();
    auto consumer_ready = detail::make_mcast_semaphore<McastSemaphoreBinding{
        detail::positional_mcast_semaphore<W_CT, mcast_wire::CONSUMER_READY>()}>();
    const typename Mc::SenderCoordinates sender_coords(
        detail::PositionalMcastRuntime<W_RT>::coordinates(Mc::runtime_layout.sender_coordinates));

    auto item_n0 = [&](uint32_t i) {
        // Item i: ring step t, direction d (0 = East, 1 = West), col-pair c in the half block of its owner.
        const uint32_t t = i / Q;
        const uint32_t q = i - t * Q;
        const uint32_t d = q & 1;
        // West: rotated by w_rot col-pairs so the columns read at the same time spread over the DRAM banks
        const uint32_t c = d == 0 ? (q >> 1) : ((q >> 1) + w_rot) % (half_w / cw);
        const uint32_t owner = d == 0 ? (s + 4 * G - 1 - t) % G : (s + 1 + t) % G;
        return owner * Bw + d * half_w + c * cw;
    };

    const uint32_t n_items = g < n_items_total ? (n_items_total - 1 - g) / C + 1 : 0;
    const uint32_t n_chunks = n_items * num_kb * cpr;
    const uint32_t fifo_limit = get_local_cb_interface(cb_w_block).fifo_limit;
    const uint32_t fifo_size = get_local_cb_interface(cb_w_block).fifo_size;

    uint32_t pushed = 0;    // chunks pushed to compute
    uint32_t reserved = 0;  // chunks [0, reserved) have a landing slot
    // L1 address of chunk K's slot (pushed <= K < reserved): the write pointer + (K - pushed) chunks, wrapped by hand
    // (the CB write pointer only advances on push).
    auto slot = [&](uint32_t K) {
        const uint32_t a = get_write_ptr(cb_w_block) + (K - pushed) * chunk_bytes;
        return a >= fifo_limit ? a - fifo_size : a;
    };
    auto reserve = [&](uint32_t K) {  // blocking: chunk K's slot is ours on return
        if (K >= reserved) {
            MaybeDeviceZoneScope("w_reserve");
            cb_reserve_back(cb_w_block, (K + 1 - pushed) * chunk_tiles);
            reserved = K + 1;
        }
    };
    auto try_reserve = [&](uint32_t K) {  // non-blocking
        if (K >= reserved) {
            invalidate_l1_cache();
            if (!cb_pages_reservable_at_back(cb_w_block, (K + 1 - pushed) * chunk_tiles)) {
                return false;
            }
            reserved = K + 1;
        }
        return true;
    };
    auto trid = [](uint32_t K) { return 1 + K % 15; };  // a reused id only widens a barrier (still correct)
    auto issue = [&](uint32_t K) {
        MaybeDeviceZoneScope("w_issue");
#ifndef MRS_ABL_WDRAM
        const uint32_t R = K / cpr;
        const uint32_t m = R / num_kb;  // this column's m-th col-pair
        const uint32_t b = R - m * num_kb;
        const uint32_t n0 = item_n0(g + m * C);
        const uint32_t k0 = b * kb + (K - R * cpr) * wkc;
        const uint32_t dst = slot(K);
        set_read_trid(noc, trid(K));
        uint32_t row = k0 * Nt + n0;
        for (uint32_t kk = 0; kk < wkc; ++kk, row += Nt) {
            for (uint32_t cc = 0; cc < cw; ++cc) {
                noc_async_read(w.get_noc_addr(row + cc), dst + (kk * cw + cc) * w_tile_bytes, w_tile_bytes);
            }
        }
#endif
    };
    uint32_t next_issue = 0;  // chunks below it were issued (or another core sends them)
    // Issue this core's chunks up to `last` whose slots can be reserved now (stop at the first that cannot: order).
    auto issue_upto = [&](uint32_t last) {
        for (; next_issue <= last && next_issue < n_chunks; ++next_issue) {
            const uint32_t K = next_issue;
            if (!mc.should_send(K / cpr)) {
                continue;
            }
            if (!try_reserve(K)) {
                return;
            }
            issue(K);
        }
    };
    auto ack = [&](uint32_t K) {  // receiver: chunk K's slot is free here (consumer-ready up on K's sender)
        const uint32_t idx = Mc::sender_index(K / cpr);
        consumer_ready.up(
            noc,
            sender_coords[mcast_wire::SENDER_COORD_WORDS * idx + mcast_wire::SENDER_X],
            sender_coords[mcast_wire::SENDER_COORD_WORDS * idx + mcast_wire::SENDER_Y],
            1);
    };

    issue_upto(w_lead0 - 1);
    if (n_chunks > 0 && !mc.should_send(0)) {
        reserve(0);
        ack(0);
    }
    for (uint32_t J = 0; J < n_chunks; ++J) {
        if (mc.should_send(J / cpr)) {
            if (next_issue <= J) {  // not issued ahead (its slot was busy): issue it now
                reserve(J);
                issue(J);
                next_issue = J + 1;
            }
            {
                MaybeDeviceZoneScope("w_dram");
#ifndef MRS_ABL_WDRAM
                async_read_barrier_with_trid(noc, trid(J));
#endif
            }
            MaybeDeviceZoneScope("w_mcast");
            const uint32_t wp = slot(J);
#ifdef MRS_ABL_WMC
            sender.send(wp, wp, w_tile_bytes);  // ablation: keep the handshake, move one tile
#else
            sender.send(wp, wp, chunk_bytes);
#endif
        } else {
            MaybeDeviceZoneScope("w_recv");
            data_ready.wait_min(VALID);
            data_ready.set(INVALID);
        }
        cb_push_back(cb_w_block, chunk_tiles);
        ++pushed;
        if (J + 1 < n_chunks && !mc.should_send((J + 1) / cpr)) {
            reserve(J + 1);
            ack(J + 1);
        }
        // the lead ramps from w_lead0 by one chunk every w_ramp steps up to w_lead
        const uint32_t ramp = w_lead0 + (J + 1) / w_ramp;
        issue_upto(J + (ramp < w_lead ? ramp : w_lead));
    }
    set_read_trid(noc, 0);  // the read command buffer's id outlives this kernel's chunks: back to the default
}
