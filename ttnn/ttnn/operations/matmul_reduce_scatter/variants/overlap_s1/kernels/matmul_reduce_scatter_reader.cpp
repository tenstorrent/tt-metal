// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): the streamed operand and the arrivals.
//
// The streamed operand (exactly one on this kernel: W for scatter -1 or with neither operand resident — then A streams
// on the writer —, A for -2 with W resident) is fed window by window (K-block) over the whole call; the first core of
// each multicast line is its sender (kernel_lib Mcast channel, fixed sender), the others receive (w_feed_stream):
//   - Reads: the sender issues each of its windows' DRAM reads into the window's CB slot (base + (w % depth) * window
//     bytes: the CB is exactly `depth` windows) as soon as the slot is free on this core and at most `maxq` windows are
//     issued and not yet multicast. A W window's column is one DRAM bank (Nt % banks == 0, checked at start), so each
//     column's address is computed once and stepped (the per-tile TensorAccessor path was ~35 ns per tile on NCRISC,
//     ~65% of the feed's per-window period, measured); otherwise the per-tile path. Every window's reads carry their
//     own NoC transaction id (1 + w % 7), so waiting for window w never waits for later windows' reads or an arrival
//     read.
//   - The multicast of window w waits only for its own reads, the line's acks (Mcast helper handshake) and the lead cap
//     (w goes out once this core's compute popped window w - 3: depth - 2 free slots); never for the next window's
//     slot. Its source is caller-managed: a slot this core multicast from is refilled only after the NoC reports those
//     writes sent (the helper's guarded source waits for them right after each send: 3.4 us per call on kimi_k31,
//     measured).
//   - Every wait of the feed issues read-ahead as slots free, one window per poll (after completing a landed arrival,
//     below).
//   - A receiver's handshake is the helper's receive() split in two (arrival_ackfirst): the ack (a remote increment
//     of the sender's consumer-ready word) and the data-flag wait (polling this core's data-ready word, then clearing
//     it), the same semaphores and order as ReceiverPipe::receive (fixed sender, Flag signal, handshake, hardware
//     multicast; any other channel keeps receive()). At an entry's end a receiver whose next slot is free reserves it
//     and acks the next window BEFORE its arrival service, so the line's sender can multicast it meanwhile (a
//     receiver in its arrival service used to hold the whole line's next multicast).
// entry0_a_interleave (head = 2): compute runs the first two entries' K-blocks interleaved in the host's order (CT
// bits, 0 = entry 0's next block, 1 = entry 1's), so the feed's first 2 * nkb windows come in that order (one cursor
// per use: the read issue and the multicast); an entry's arrivals are serviced after its last window as before. When
// entry 1's fp32 slot shares memory with the arrival CBs (Ring, no arrival in the head), the first arrival read waits
// until compute popped that slot (its acked count reached P). Arrivals (transport_pack7): an item (one piece of one
// half over one link) lands as one tile stream of its cores' valid tiles in the landing region of (piece, direction,
// link); the landed-tile counter of this half, hosted by this chip's port facing the sender (host_xy[d]: port (W, l)
// for E arrivals, (E, l) for W arrivals), grows by the tiles landed every few packets. An arrival: poll that counter by
// 4-byte NoC reads (own transaction id, into this core's arrival semaphore word, a scratch here) until it covers this
// core's tiles (the tiles of the earlier items of its flow
// + its offset in this item, counted on the host, + its own), then read this core's valid tiles (split at the pkt-tile
// landing pages) into their rows of cb_arrival_{e,w} (garbage positions stay stale: their sums are never sent or
// stored). Arrivals are polled at the end of each entry's windows only (blocking: no remote poll sits on the feed's
// loop; polling them from the feed's waits too measured kimi_k31 +2.6%, glm53 packed4 +2.2%; non-blocking spaced polls
// from the waits after the entry's end, arrival_ackfirst: +1..+2% vs blocking), right after the entry's last window
// is pushed and before the next window's read-ahead (on a line's sender the landing reads then queue ahead of that
// window's DRAM reads). The landing reads (a transaction id per direction) are NOT waited for there: the feed goes on
// and pushes cb_arrival_{e,w} from its waits once the id flushed (under the W stream a landing read takes 2-5 us, and
// the line's sender used to stop its multicast for it: arrival_ackfirst). Every arrival still landing is waited for
// (and pushed) before the reader can block: at the start of each arrival service and before a line sender's
// multicast (whose ack wait may depend on compute anywhere in the chain), and after the last window. At the end tell
// every host this core polled that it stopped (done); the host re-arms its counters.
// The last entry's output (output_tail): idle after its last arrival, this kernel shares the last entry's output writes
// with the writer on NoC0 (protocol at the writer's head): it claims valid tiles from the SEM_OUT_CLAIM word, only with
// fewer than 2 of its writes unacked, waits until each is packed (the finish pushes cb_finished one tile at a time;
// this kernel never pops it, so it waits for the absolute count of tiles pushed in this call: the stream register is
// reset at launch and every earlier entry pushed P), writes it, and after its write barrier sets SEM_OUT_DONE.
//
// Raw-API note: the arrival poll and the landing reads have no helper (a counter-gated read of pages the fabric
// wrote; their non-blocking completion checks the NIU's per-transaction-id count, as the feed's window waits); the
// receiver's split handshake raises and waits the multicast channel's own semaphores (Semaphore on the channel's
// semaphore ids: the helper's receive() has no ack-only / wait-only form); the per-window transaction ids are raw NoC
// calls on the reader's own DRAM reads (no helper reads with transaction ids; the feed's non-blocking wait on a
// window's id is ncrisc_noc_read_with_transaction_id_flushed, an internal noc_nonblocking_api call, so the feed issues
// read-ahead while it waits); the stepped-address reads are noc_async_read_one_packet, or for a full band (the common
// case) a raw four-register issue on the read command buffer (read_wgt_window_lean: per read only the destination,
// source offset, source bank coordinate and the issue; the helper call writes five registers and counts each read, and
// its per-read state in memory is reloaded after every register store: ~29 cycles per read, the bound of the feed's
// read issue); the slot-reuse guard of the caller-managed multicast source reads the NIU's non-posted-write-sent
// counter. The operand multicast stays on the kernel_lib Mcast helper (its CallerManaged source option).

#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/overlap_s1/kernels/matmul_reduce_scatter_common.hpp"

namespace wfs {

// Whether `rows` pages p0, p0 + step, p0 + 2 step, ... sit in one DRAM bank at a constant address stride (interleaved
// pages land in bank page % banks, so this holds when step is a multiple of the bank count); the stride, else 0.
template <typename Accessor>
uint32_t bank_stride(const Accessor& acc, uint32_t step, uint32_t rows) {
    const uint64_t a0 = acc.get_noc_addr(0);
    if (rows < 2) {
        return 0;
    }
    const uint64_t a1 = acc.get_noc_addr(step);
    const uint32_t stride = (uint32_t)a1 - (uint32_t)a0;
    const uint32_t check[2] = {rows > 2 ? 2u : 1u, rows - 1};  // modulo bank mapping: three points decide it
    if ((a1 >> 32) != (a0 >> 32)) {
        return 0;
    }
    for (uint32_t r : check) {
        const uint64_t ar = acc.get_noc_addr(r * step);
        if ((ar >> 32) != (a0 >> 32) || (uint32_t)ar != (uint32_t)a0 + r * stride) {
            return 0;
        }
    }
    return stride;
}

constexpr uint32_t MAX_COLS = 16;  // the stepped W path keeps one address per window column

// The W window of K-block blk (slot layout k * bn + c, as mrs::read_wgt_window) in the same k-major order (consecutive
// reads rotate over the window's banks), each column's address computed once and stepped by `kstride`.
template <typename Accessor>
FORCE_INLINE void read_wgt_window_stepped(
    const Accessor& wgt,
    uint32_t col0,
    uint32_t ncols,
    uint32_t blk,
    uint32_t kb,
    uint32_t Nt,
    uint32_t bn,
    uint32_t l1,
    uint32_t tile_bytes,
    uint32_t kstride) {
    uint64_t addr[MAX_COLS];
    const uint32_t page0 = blk * kb * Nt + col0;
    for (uint32_t c = 0; c < ncols; ++c) {
        addr[c] = wgt.get_noc_addr(page0 + c);
    }
    uint32_t dst = l1;
    for (uint32_t k = 0; k < kb; ++k) {
        for (uint32_t c = 0; c < ncols; ++c) {
            noc_async_read_one_packet(addr[c], dst + c * tile_bytes, tile_bytes);
            addr[c] += kstride;
        }
        dst += bn * tile_bytes;
    }
}

// read_wgt_window_stepped for a full band (BN columns, compile time) with a lean issue (w_feed_overlap): the window's
// tile length is programmed once, each read writes only the four command-buffer registers that change (destination,
// source offset, source bank coordinate: the bank rotates every read, issue), the column addresses stay in registers
// (the column loop unrolled: per-read state kept in memory is reloaded after every volatile register store), and the
// reads are counted once. The feed's read issue is bound by this loop's instructions: noc_async_read_one_packet took
// ~29 cycles per read; measured with the matmul and the fabric stubbed, kimi_k31 123.9 -> 116.1 us, the line senders
// whose reads share a NoC row with the others' gaining most.
template <uint32_t BN, typename Accessor>
FORCE_INLINE void read_wgt_window_lean(
    const Accessor& wgt,
    uint32_t col0,
    uint32_t blk,
    uint32_t kb,
    uint32_t Nt,
    uint32_t l1,
    uint32_t tile_bytes,
    uint32_t kstride) {
    uint32_t coord[BN], lo[BN];
    const uint32_t page0 = blk * kb * Nt + col0;
#pragma GCC unroll 16
    for (uint32_t c = 0; c < BN; ++c) {
        const uint64_t a = wgt.get_noc_addr(page0 + c);
        coord[c] = (uint32_t)(a >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
        lo[c] = (uint32_t)a;
    }
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, tile_bytes);
    uint32_t dst = l1;
    for (uint32_t k = 0; k < kb; ++k) {
#pragma GCC unroll 16
        for (uint32_t c = 0; c < BN; ++c) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst + c * tile_bytes);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, lo[c]);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, coord[c]);
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
            lo[c] += kstride;
        }
        dst += BN * tile_bytes;
    }
    noc_reads_num_issued[noc_index] += kb * BN;
}

// The A window (slot layout r * kb + k, as mrs::read_act_window) with one read state per K column: the column's rows
// are one bank at `rstride` apart.
template <typename Accessor>
FORCE_INLINE void read_act_window_stepped(
    const Accessor& act,
    uint32_t row0,
    uint32_t nrows,
    uint32_t blk,
    uint32_t kb,
    uint32_t Kt,
    uint32_t l1,
    uint32_t tile_bytes,
    uint32_t rstride) {
    const uint32_t page0 = row0 * Kt + blk * kb;
    for (uint32_t k = 0; k < kb; ++k) {
        const uint64_t a = act.get_noc_addr(page0 + k);
        noc_async_read_one_packet_set_state(a, tile_bytes);
        uint32_t src = (uint32_t)a;
        uint32_t dst = l1 + k * tile_bytes;
        for (uint32_t r = 0; r < nrows; ++r) {
            noc_async_read_one_packet_with_state(src, dst);
            src += rstride;
            dst += kb * tile_bytes;
        }
    }
}

// Every non-posted write this RISC issued up to `mark` (noc_nonposted_writes_num_issued then) has left L1.
FORCE_INLINE void wait_writes_sent(uint32_t mark) {
    while ((int32_t)(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - mark) < 0) {
    }
}

// Whether a receiver's handshake can be split into its ack and its data-flag wait: ReceiverPipe::receive's protocol
// for a fixed sender, Flag signal, handshake and hardware multicast. An absent channel (no McastArgs members): no.
template <typename MC, typename = void>
struct split_rx_ok : std::false_type {};
template <typename MC>
struct split_rx_ok<MC, std::enable_if_t<MC::active>>
    : std::bool_constant<
          MC::receiver_available && MC::pre_handshake && !MC::rotating &&
          MC::signal == dataflow_kernel_lib::DataReadySignal::Flag &&
          MC::transfer_mode == dataflow_kernel_lib::TransferMode::Multicast> {};

}  // namespace wfs

using namespace dataflow_kernel_lib;

// Fine feed zones (MRS_PERF_ZONES only, on entries 2-4: the profiler holds ~125 zones per RISC).
#if defined(MRS_PERF_ZONES) && !defined(MRS_LEAN_ZONES)  // output_tail: MRS_LEAN_ZONES drops the feed zones
#define FINE_ZONE(cond, name, ...) \
    if (cond) {                    \
        DeviceZoneScopedN(name);   \
        __VA_ARGS__                \
    } else {                       \
        __VA_ARGS__                \
    }
#else
#define FINE_ZONE(cond, name, ...) __VA_ARGS__
#endif

void kernel_main() {
    constexpr uint32_t cb_act_window = get_compile_time_arg_val(0);
    constexpr uint32_t cb_weight_window = get_compile_time_arg_val(1);
    constexpr uint32_t cb_arrival_e = get_compile_time_arg_val(2);
    constexpr uint32_t cb_arrival_w = get_compile_time_arg_val(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(4);
    constexpr uint32_t Nt = get_compile_time_arg_val(5);
    constexpr uint32_t kb = get_compile_time_arg_val(6);
    constexpr uint32_t nkb = get_compile_time_arg_val(7);
    constexpr uint32_t bm = get_compile_time_arg_val(8);
    constexpr uint32_t bn = get_compile_time_arg_val(9);
    constexpr uint32_t P = get_compile_time_arg_val(10);
    constexpr uint32_t num_entries = get_compile_time_arg_val(11);
    constexpr bool act_here = get_compile_time_arg_val(12) != 0;  // A streamed (this kernel's)
    constexpr bool wgt_here = get_compile_time_arg_val(13) != 0;  // W streamed (this kernel's)
    constexpr uint32_t act_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t wgt_tile_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t cores_per_half = get_compile_time_arg_val(16);
    constexpr uint32_t act_depth = get_compile_time_arg_val(17);  // windows in cb_act_window
    constexpr uint32_t wgt_depth = get_compile_time_arg_val(18);
    constexpr uint32_t gn = get_compile_time_arg_val(19);
    constexpr uint32_t L = get_compile_time_arg_val(20);
    constexpr uint32_t pkt = get_compile_time_arg_val(21);
    constexpr uint32_t ppr = get_compile_time_arg_val(22);  // landing pages per (piece, direction, link) region
    constexpr uint32_t head = get_compile_time_arg_val(23);         // entries interleaved at the start (1: none)
    constexpr bool head_alias = get_compile_time_arg_val(24) != 0;  // entry 1's slot shares the arrival CBs' memory
    constexpr uint32_t cb_partial2 = get_compile_time_arg_val(25);
    constexpr uint32_t head_words[8] = {
        get_compile_time_arg_val(26),
        get_compile_time_arg_val(27),
        get_compile_time_arg_val(28),
        get_compile_time_arg_val(29),
        get_compile_time_arg_val(30),
        get_compile_time_arg_val(31),
        get_compile_time_arg_val(32),
        get_compile_time_arg_val(33)};
    constexpr uint32_t head_last0 = get_compile_time_arg_val(34);  // the window of entry 0's last block
    constexpr auto act_args = TensorAccessorArgs<35>();
    constexpr auto wgt_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto landing_args = TensorAccessorArgs<wgt_args.next_compile_time_args_offset()>();
    constexpr auto out_lo_args = TensorAccessorArgs<landing_args.next_compile_time_args_offset()>();
    constexpr auto out_hi_args = TensorAccessorArgs<out_lo_args.next_compile_time_args_offset()>();
    constexpr uint32_t out_ct = out_hi_args.next_compile_time_args_offset();
    constexpr uint32_t cb_finished = get_compile_time_arg_val(out_ct);
    constexpr uint32_t handoff_depth = get_compile_time_arg_val(out_ct + 1);
    constexpr uint32_t out_width = get_compile_time_arg_val(out_ct + 2);    // output width in tiles (both parts)
    constexpr uint32_t split_width = get_compile_time_arg_val(out_ct + 3);  // first output's width (= out_width: none)
    constexpr uint32_t sem_out_claim = get_compile_time_arg_val(out_ct + 4);
    constexpr uint32_t sem_out_done = get_compile_time_arg_val(out_ct + 5);
    constexpr auto mc_act =
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();
    constexpr auto mc_wgt =
        McastArgs<get_named_compile_time_arg_val("wgt_ct_offset"), get_named_compile_time_arg_val("wgt_rt_offset")>();
    static_assert(!(act_here && wgt_here), "the reader streams at most one operand (host: A stays on the writer)");

    constexpr uint32_t act_win = bm * kb, wgt_win = kb * bn;
    constexpr uint32_t act_win_bytes = act_win * act_tile_bytes, wgt_win_bytes = wgt_win * wgt_tile_bytes;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t landing_page_bytes = pkt * tile_bytes;
    constexpr uint32_t table_base = 6;
    constexpr uint32_t maxq = 2;               // own windows issued and not yet multicast
    constexpr uint32_t ARR_TRID[2] = {8, 10};  // landing reads per direction; windows use 1 + (w % 7)
    constexpr uint32_t POLL_TRID = 9;          // counter polls

    const uint32_t act_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wgt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t landing_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t arrival_sem_addr[2] = {get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4)};
    const uint32_t done_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t half = get_arg_val<uint32_t>(0);
    const uint32_t band_i = get_arg_val<uint32_t>(1);
    const uint32_t band_j = get_arg_val<uint32_t>(2);
    const uint32_t core_in_half = get_arg_val<uint32_t>(3);
    const uint32_t host_xy[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};

    const auto act = TensorAccessor(act_args, act_addr, act_tile_bytes);
    const auto wgt = TensorAccessor(wgt_args, wgt_addr, wgt_tile_bytes);
    const auto landing = TensorAccessor(landing_args, landing_addr, landing_page_bytes);
    const uint32_t cb_arrival[2] = {cb_arrival_e, cb_arrival_w};

    Noc noc;

    // ---- read_arrival (transport_pack7 protocol) ----
    const uint32_t my_link = core_in_half * L / cores_per_half;
    (void)gn;  // the stream offsets are counted on the host
    uint32_t arrivals[2] = {0, 0};
    uint32_t seen[2] = {0, 0};   // last polled value of each direction's landed-tile counter
    uint32_t prior[2] = {0, 0};  // tiles of the earlier items of each direction's flow (this half, this link)
    uint32_t need[2] = {0, 0};   // the counter value that covers the pending arrival's tiles
    uint32_t item_t[2] = {0, 0}, off_t[2] = {0, 0};
    // the item counter of this half on the host of direction d, polled into this core's arrival word of d
    uint64_t host_cnt[2];
    volatile tt_l1_ptr uint32_t* poll_word[2];
    for (uint32_t d = 0; d < 2; ++d) {
        host_cnt[d] = get_noc_addr(host_xy[d] & 0xFFFF, host_xy[d] >> 16, arrival_sem_addr[half]);
        poll_word[d] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_sem_addr[d]);
    }
    // one poll of the counter (its own transaction id: waiting for it never waits on the feed's window reads)
    auto poll_blocking = [&](uint32_t d) {
        noc_async_read_set_trid(POLL_TRID);
        noc_async_read(host_cnt[d], arrival_sem_addr[d], 4);
        noc_async_read_barrier_with_trid(POLL_TRID);
        invalidate_l1_cache();
        seen[d] = *poll_word[d];
    };
    // the pending arrival of direction d: its item's tiles, this core's offset in it (counted on the host: one runtime
    // word per entry, offset | item tiles << 16), the counter value that covers it
    auto locate = [&](const mrs::Entry& en, uint32_t e, uint32_t d) {
        const uint32_t w = get_arg_val<uint32_t>(6 + e);
        const uint32_t off = w & 0xFFFF;
        item_t[d] = w >> 16;
        off_t[d] = off;
        need[d] = prior[d] + off + mrs::band_valid(en.rows, band_i, bm) * mrs::band_valid(en.cols, band_j, bn);
    };
    // this core's valid tiles of a rows x cols piece land at stream offset off_t[d] of the (piece, d, link) region
    auto read_landed = [&](const mrs::Entry& en, uint32_t d) {
        const uint32_t off = off_t[d];
        const uint32_t vr = mrs::band_valid(en.rows, band_i, bm), vc = mrs::band_valid(en.cols, band_j, bn);
        const uint32_t runs = vc == bn ? 1 : vr, run = vc == bn ? vr * bn : vc;
        const uint32_t page0 = ((en.gid * 2 + d) * L + my_link) * ppr;
        const uint32_t dst0 = get_write_ptr(cb_arrival[d]);
        noc_async_read_set_trid(ARR_TRID[d]);
        for (uint32_t r = 0; r < runs; ++r) {
            uint32_t t = off + r * run, rem = run, dst = dst0 + r * bn * tile_bytes;
            while (rem) {
                const uint32_t o = t % pkt;
                const uint32_t k = (pkt - o) < rem ? (pkt - o) : rem;
                noc_async_read(landing.get_noc_addr(page0 + t / pkt, o * tile_bytes), dst, k * tile_bytes);
                t += k;
                dst += k * tile_bytes;
                rem -= k;
            }
        }
    };
    uint32_t next_arr = 0;
    uint32_t done_mask = 0;
    bool head_slot_free = !head_alias;
    // the arrival CBs' memory holds entry 1's fp32 slot until compute popped it (head_alias)
    auto wait_head_slot = [&]() {
        if (!head_slot_free) {
            MaybeDeviceZoneScope("RD-HEAD-SLOT");
            while ((uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb_partial2)) < P) {
            }
            head_slot_free = true;
        }
    };
    // the arrivals whose landing reads are in flight (bit d), pushed once their transaction id flushed
    uint32_t in_flight = 0;
    auto land_steps = [&]() {
        for (uint32_t d = 0; d < 2; ++d) {
            if (((in_flight >> d) & 1) && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, ARR_TRID[d])) {
                cb_push_back(cb_arrival[d], P);
                in_flight &= ~(1u << d);
            }
        }
    };
    auto land_wait = [&](uint32_t d) {
        if ((in_flight >> d) & 1) {
            noc_async_read_barrier_with_trid(ARR_TRID[d]);
            cb_push_back(cb_arrival[d], P);
            in_flight &= ~(1u << d);
        }
    };
    // Poll for every arrival of entries < limit until it landed, issue its landing reads (pushed later: land_steps).
    auto service_arrivals = [&](uint32_t limit) {
        while (next_arr < limit) {
            const mrs::Entry en = mrs::entry(table_base, half, num_entries, next_arr);
            for (uint32_t d = 0; d < 2; ++d) {
                if (!((en.arr_mask >> d) & 1) || ((done_mask >> d) & 1)) {
                    continue;
                }
                // every arrival read earlier is pushed before this service can block (a poll of the counter or the
                // arrival slot's reserve): compute may be waiting on one of either direction, and a blocked reader
                // never steps land_steps (Linear's middle chips alternate E and W arrivals: a W arrival landed but
                // unpushed while the reader waited for compute to free the E slot hung the golden suite)
                land_wait(0);
                land_wait(1);
                if (need[d] <= prior[d]) {  // not located yet (need covers at least one tile of this item)
                    locate(en, next_arr, d);
                }
                {
                    MaybeDeviceZoneScope("RD-ARR-WAIT");
                    while (seen[d] < need[d]) {
                        poll_blocking(d);
                        if (seen[d] < need[d]) {
                            riscv_wait(64);
                        }
                    }
                }
                ++arrivals[d];
                wait_head_slot();
                cb_reserve_back(cb_arrival[d], P);
                read_landed(en, d);
                prior[d] += item_t[d];
                in_flight |= 1u << d;
                done_mask |= 1u << d;
            }
            done_mask = 0;
            ++next_arr;
        }
    };

    // ---- the streamed operand (w_feed_stream) ----
    // ct: the channel's compile-time argument offset as a type (its semaphore ids, for the receiver's split handshake)
    auto stream = [&](const auto& mc,
                      auto ct,
                      uint32_t cb,
                      uint32_t win,
                      uint32_t win_bytes,
                      uint32_t depth,
                      auto issue_reads) {
        auto sender = mc.optional_sender(noc);
        auto receiver = mc.optional_receiver(noc);
        const bool send = mc.can_send();
        constexpr bool split = wfs::split_rx_ok<std::decay_t<decltype(mc)>>::value;
        constexpr uint32_t CT = decltype(ct)::value;
        uint32_t rx_x = 0, rx_y = 0;  // the line's sender
        if constexpr (split) {
            if (!send) {
                rx_x = mc.sender_x();
                rx_y = mc.sender_y();
            }
        }
        constexpr uint32_t total = num_entries * nkb;
        const uint32_t base = get_write_ptr(cb);  // nothing pushed yet: window w's slot is base + (w % depth) * bytes
        auto slot = [&](uint32_t w) { return base + (w % depth) * win_bytes; };
        auto trid = [](uint32_t w) { return 1 + (w % 7); };
        // the feed's loop keeps no head state (a per-window cursor there measured +2.8% on
        // kimi_k3_dense_ffn_down_ring: the waits' polling got slower): only the read issue maps a head window to its
        // (entry, block), and the arrival trigger compares against the host's position of entry 0's last block
        uint32_t pushed = 0;            // windows pushed (the CB write pointer is slot(pushed))
        uint32_t issued = 0, sent = 0;  // own windows issued / multicast
        // the multicast source is caller-managed: a slot this core multicast from is refilled only after that
        // multicast's writes left L1 (the NoC's sent count reached the issue count recorded after it)
        uint32_t sent_mark[8];
        for (uint32_t i = 0; i < 8; ++i) {
            sent_mark[i] = noc_nonposted_writes_num_issued[noc_index];
        }
        // issue the next own window if its slot is free and the queue allows (never blocks). One window per call
        // (head_entry0): every wait calls this in its loop, so a window whose reads landed is multicast after at most
        // one window's issue, never after the whole queue's (at the start, under the A load's DRAM traffic, issuing two
        // windows of glm53_o_proj took 4.3 us before window 0 could go out)
        auto ahead = [&]() {
            if (send && issued < total && issued - sent < maxq &&
                cb_pages_reservable_at_back(cb, (issued - pushed + 1) * win)) {
                wfs::wait_writes_sent(sent_mark[issued % depth]);
                noc_async_read_set_trid(trid(issued));
                issue_reads(issued, slot(issued));
                ++issued;
            }
        };
        // inside the feed's waits and after each window: push a landed arrival (local checks), then read-ahead (polling
        // the arrivals there too measured kimi_k31 +2.6%, glm53 packed4 +2.2%: the remote polls sit on the feed's loop)
        auto poll = [&](uint32_t) {
            if (in_flight) {
                land_steps();
            }
            ahead();
        };
        // the receiver's handshake in two (ReceiverPipe::receive: ack, then wait for the data flag and clear it)
        auto rx_ack = [&]() {
            if constexpr (split) {
                constexpr uint32_t id = detail::positional_mcast_semaphore<CT, mcast_wire::CONSUMER_READY>();
                Semaphore<>(id).up(noc, rx_x, rx_y, 1);
            }
        };
        auto rx_wait = [&](uint32_t w, uint32_t e) {
            if constexpr (split) {
                Semaphore<> ready(detail::positional_mcast_semaphore<CT, mcast_wire::DATA_READY>());
                while (ready.value() < VALID) {
                    poll(e);
                }
                ready.set(INVALID);
            } else {
                receiver->receive(w);
            }
        };
        bool acked = false;  // receiver: the next window's slot is reserved and acked (before an arrival service)
        for (uint32_t w = 0; w < total; ++w) {
            const uint32_t e = w / nkb;  // the head's windows count as entries 0 / 1 here (zones only)
            {
#if !defined(MRS_LEAN_ZONES)  // output_tail: the per-window zones overflow the profiler before the tail
                MaybeDeviceZoneScope("RD-STREAM");
#endif
                const bool fz = e >= 2 && e <= 4;  // fine zones on three entries only (profiler buffer)
                if (send) {
                    FINE_ZONE(fz, "RD-F-ISSUE", while (issued <= w) { poll(e); })  // w's slot not yet free
                    FINE_ZONE(
                        fz, "RD-F-FLUSH", while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid(w))) {
                            poll(e);
                        } noc_async_read_barrier_with_trid(trid(w));)
                    // lead cap: w goes out only once this core's compute popped window w - 3 (with 3 slots: no wait)
                    while (depth > 3 && !cb_pages_reservable_at_back(cb, (depth - 2) * win)) {
                        poll(e);
                    }
                    ahead();
                    // the multicast's send blocks for the line's acks, which may need compute progress on the
                    // receivers that transitively waits for this core's output: its landed arrivals go first
                    if (in_flight) {
                        land_wait(0);
                        land_wait(1);
                    }
                    cb_reserve_back(cb, win);  // free (w's reads landed in it)
#if defined(MRS_ABL_NOMCAST)
                    const uint32_t bytes = 64;  // ablation: the handshake, no payload
#else
                    const uint32_t bytes = win_bytes;
#endif
                    FINE_ZONE(
                        fz, "RD-F-SEND", sender->template send<SourceL1Guard::CallerManaged>(slot(w), slot(w), bytes);)
                    sent_mark[w % depth] = noc_nonposted_writes_num_issued[noc_index];
                    ++sent;
                } else {
                    if (!acked) {
                        FINE_ZONE(fz, "RD-F-SLOT", while (!cb_pages_reservable_at_back(cb, win)) { poll(e); })
                        cb_reserve_back(cb, win);
                        rx_ack();
                    }
                    acked = false;
                    FINE_ZONE(fz, "RD-F-RECV", rx_wait(w, e);)
                }
                cb_push_back(cb, win);
                ++pushed;
            }
            // an entry's arrivals: after its last window (entry 0's: nkb - 1 without the head), before the read-ahead
            const uint32_t lim = w == head_last0 ? 1 : ((w >= nkb && (w + 1) % nkb == 0) ? (w + 1) / nkb : 0);
            if (lim) {
                if constexpr (split) {
                    if (!send && lim > next_arr && w + 1 < total && cb_pages_reservable_at_back(cb, win)) {
                        cb_reserve_back(cb, win);  // free: the next window's ack goes out first
                        rx_ack();
                        acked = true;
                    }
                }
                service_arrivals(lim);
            }
            poll(e);
        }
    };

    // window w's (entry, block): the head's first 2 * nkb windows in the host's order (bit w: 0 = entry 0's next block,
    // 1 = entry 1's; the block is the count of earlier windows of the same entry), then entry-major
    auto window_of = [&](uint32_t w, uint32_t& e, uint32_t& blk) {
        if (head == 2 && w < 2 * nkb) {
            uint32_t ones = 0;
            for (uint32_t i = 0; i < (w >> 5); ++i) {
                ones += mrs::popcount32(head_words[i]);
            }
            if (w & 31) {
                ones += mrs::popcount32(head_words[w >> 5] & ((1u << (w & 31)) - 1));
            }
            e = (head_words[w >> 5] >> (w & 31)) & 1;
            blk = e ? ones : w - ones;
        } else {
            e = w / nkb;
            blk = w % nkb;
        }
    };

    // the bank strides of the stepped issue (0: not one bank per column / row: the per-tile path)
    const uint32_t w_kstride = (wgt_here && bn <= wfs::MAX_COLS) ? wfs::bank_stride(wgt, Nt, kb) : 0;
    const uint32_t a_rstride = act_here ? wfs::bank_stride(act, Kt, bm) : 0;

    // the channels' compile-time argument offsets as types (their semaphore ids, for the receiver's split handshake)
    constexpr std::integral_constant<uint32_t, get_named_compile_time_arg_val("act_ct_offset")> act_ct{};
    constexpr std::integral_constant<uint32_t, get_named_compile_time_arg_val("wgt_ct_offset")> wgt_ct{};
    if constexpr (wgt_here) {
        stream(mc_wgt, wgt_ct, cb_weight_window, wgt_win, wgt_win_bytes, wgt_depth, [&](uint32_t w, uint32_t l1) {
#if !defined(MRS_ABL_NOSTREAM)
            uint32_t e, blk;
            window_of(w, e, blk);
            const mrs::Entry en = mrs::entry(table_base, half, num_entries, e);
            const uint32_t col0 = en.col_off + band_j * bn, ncols = mrs::band_valid(en.cols, band_j, bn);
            if (w_kstride && ncols == bn) {
                wfs::read_wgt_window_lean<bn>(wgt, col0, blk, kb, Nt, l1, wgt_tile_bytes, w_kstride);
            } else if (w_kstride) {
                wfs::read_wgt_window_stepped(wgt, col0, ncols, blk, kb, Nt, bn, l1, wgt_tile_bytes, w_kstride);
            } else {
                mrs::read_wgt_window(wgt, col0, ncols, blk, kb, Nt, bn, l1, wgt_tile_bytes);
            }
#endif
        });
    } else if constexpr (act_here) {
        stream(mc_act, act_ct, cb_act_window, act_win, act_win_bytes, act_depth, [&](uint32_t w, uint32_t l1) {
#if !defined(MRS_ABL_NOSTREAM)
            uint32_t e, blk;
            window_of(w, e, blk);
            const mrs::Entry en = mrs::entry(table_base, half, num_entries, e);
            const uint32_t row0 = en.row_off + band_i * bm, nrows = mrs::band_valid(en.rows, band_i, bm);
            if (a_rstride) {
                wfs::read_act_window_stepped(act, row0, nrows, blk, kb, Kt, l1, act_tile_bytes, a_rstride);
            } else {
                mrs::read_act_window(act, row0, nrows, blk, kb, Kt, l1, act_tile_bytes);
            }
#endif
        });
    }
    service_arrivals(num_entries);  // every arrival read (a no-op once the feed's entry ends read them)
    land_wait(0);                   // and landed
    land_wait(1);

    noc_async_read_barrier();    // no poll or read left in flight
    noc_async_read_set_trid(0);  // the read command buffer's id outlives the kernel: leave it at the default
    // tell each host this core polled that it stopped (the host re-arms its counters)
    for (uint32_t d = 0; d < 2; ++d) {
        if (arrivals[d]) {
            noc_semaphore_inc(get_noc_addr(host_xy[d] & 0xFFFF, host_xy[d] >> 16, done_addr), 1);
        }
    }

    // ---- the last entry's output share (output_tail) ----
    const mrs::Entry last = mrs::entry(table_base, half, num_entries, num_entries - 1);
    if (last.role == mrs::ROLE_FINAL) {
        MaybeDeviceZoneScope("RD-OUTPUT");
        constexpr uint32_t hi_width = out_width - split_width;
        const uint32_t xb = table_base + 6 * num_entries;
        const auto out_lo = TensorAccessor(out_lo_args, get_common_arg_val<uint32_t>(xb), tile_bytes);
        const auto out_hi = TensorAccessor(out_hi_args, get_common_arg_val<uint32_t>(xb + 1), tile_bytes);
        const uint32_t block_row0 = get_common_arg_val<uint32_t>(xb + 2);
        const uint32_t block_col0 = get_common_arg_val<uint32_t>(xb + 3);
        constexpr uint32_t e = num_entries - 1;
        const uint32_t r_lo = band_i * bm, c_lo = band_j * bn;
        const uint32_t vr = mrs::band_valid(last.rows, band_i, bm), vc = mrs::band_valid(last.cols, band_j, bn);
        const uint32_t slot = get_read_ptr(cb_finished) + (e % handoff_depth) * P * tile_bytes;
        constexpr uint32_t before = e * P;  // tiles the earlier entries pushed
        const uintptr_t pushed = (uintptr_t)get_cb_tiles_received_ptr(cb_finished);
        volatile tt_l1_ptr uint32_t* claim =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_out_claim));
        constexpr uint32_t max_unacked = 2;
        const uint32_t n = vr * vc;
        while (true) {
            while (noc_nonposted_writes_acked[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED) >=
                   max_unacked) {
            }
            invalidate_l1_cache();
            const uint32_t t = *claim;
            if (t >= n) {
                break;
            }
            *claim = t + 1;
            const uint32_t r = t / vc, c = t - r * vc;
            while ((uint32_t)(uint16_t)reg_read(pushed) < before + r * bn + c + 1) {
            }
            const uint32_t orow = last.row_off + r_lo + r - block_row0;
            const uint32_t ocol = last.col_off + c_lo + c - block_col0;
            const uint32_t src = slot + (r * bn + c) * tile_bytes;
            if (ocol < split_width) {
                noc_async_write_page(orow * split_width + ocol, out_lo, src);
            } else {
                noc_async_write_page(orow * hi_width + (ocol - split_width), out_hi, src);
            }
        }
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_out_done)) = 1;
    }
    noc_async_atomic_barrier();
}
