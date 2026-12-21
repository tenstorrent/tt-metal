// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer kernel (RISCV_0). Two roles, picked by the MRS_PORT define. NoC: the E group's
// matmul writers run on NoC0, the W group's on NoC1 (their W lines share core rows; see the program descriptor's
// module doc); the ports on NoC1.
//
// matmul core (default):
//   1. the identity tile (cb_ident) the compute uses to fold arrivals into DEST: zeroed over the NoC, then the 32
//      diagonal entries set;
//   2. the W feed: this core's resident W strip (Kt x nb tiles, bf8b) into cb_wgt; the row-part line's sender reads
//      it from DRAM in rounds of w_rows K rows, each round tagged with its own transaction id, W_DEPTH rounds in
//      flight, and multicasts each round along the line the moment its own reads have landed (ttnn.Mcast channel "w",
//      a handshake-free stream: the flag carries the round count); every core counts its resident rounds in the
//      w_done semaphore (the reader holds A step 1's DRAM reads until the whole strip is resident);
//   3. per piece (step t, chunk c): for t > 0 wait until the upstream chip's piece has landed in this core's landing
//      slot (global semaphore, incremented once per piece by this link's signal core as soon as this core's packet
//      of the piece has landed) and hand the slot to compute
//      (cb_arrival is backed by the landing shard: no copy); then take the packed piece: t < G-1 -> push it into this
//      core's slot (piece, core) of its port's stage buffer and bump this core's readiness counter there (no port
//      gather, no wait for the other cores); t = G-1 -> write the owner's tiles to the output;
//   4. re-arm the arrival semaphore (decrement by what arrived).
//
// port core (MRS_PORT): the fabric sender of one (direction, link). At start it zeroes the served cores' readiness
//   counters in its stage buffer (a port-only CB) and publishes the stage address to them (program-local semaphore),
//   opens the connection and does the ready fence with the downstream chip. Per piece it sends the pieces in
//   readiness order, cpk adjacent served cores' pieces per packet (packet pk = served cores cpk pk .. +cpk-1: a fabric
//   scatter write straight into each core's landing slot on the downstream chip).
//   Arrival signals, per packet group (perf_experiments/hop_pipeline_signals): a piece's packets are numbered into
//   mask words of 16 (word pk / 16, bit pk % 16) on the downstream signal core of this (direction, link). Per word,
//   every sig_group-th packet sent (and the word's last) carries a FLUSHED increment of the word whose value is the
//   bitmask of the word's packets sent since its previous increment (each bit added exactly once per call: no
//   carries). cpk 1: fused write + increment (NOC_FUSED_UNICAST_ATOMIC_INC); cpk 2: fused scatter write + increment
//   (NOC_UNICAST_SCATTER_WRITE, chunk_count 3: two writes + CHUNK_ENCODING_SEMINC_FLUSH); cpk 3, 4 (no free chunk):
//   the scatter write, then a header-only flushed increment (the host then sets sig_group 16: one per word, i.e. the
//   per-piece signal for <= 16 packets). Flushed (fabric_edm_packet_transmission.hpp flush_write_to_noc_pipeline):
//   the receiving router issues the increment only after every earlier write of its channel, this packet's
//   included, is acknowledged, so the bits' data has landed. The signal core (mrs_signal.cpp) fans each newly set
//   bit out to that packet's cores at once: the downstream cores whose pieces landed first add and push first, and
//   the 3 ring hops pipeline at packet-group granularity instead of whole-piece granularity (measured: ~7 us per hop
//   instead of ~10 us; the ports then stream pieces back to back, link-bound).
//   Measured (perf_experiments/transport_scatter_signal, overlap_push_outbox): 20 fused write + increment packets
//   per piece cost ~475 ns each (~10 us per hop); 10 scatter pairs + one signal ~5 us per hop.
//   FABRIC API (no kernel_lib helper covers fabric sends): NocUnicastScatterAtomicIncFusedCommandHeader carries
//   exactly two writes and a 16-bit increment value, hence the 16-packet mask words and the separate increment
//   packet for 3-4 chunk scatters; the increment is flushed because a pair's two cores (or a group's packets) are
//   different NoC destinations from the signal core, so only the router's flush orders their writes before it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mrs_zones.hpp"

#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"  // set_read_trid / async_read_barrier_with_trid
#include "hostdevcommon/common_values.hpp"
using namespace dataflow_kernel_lib;

// W rounds of DRAM reads in flight on a W sender (transaction ids 1 .. w_rounds, one per round). 3 measured best:
// 2 leaves the read pipe draining between rounds, 8 front-loads ~5 us of read issue before the first multicast.
constexpr uint32_t W_DEPTH = 3;
#else
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;

// One hop: 2D fabrics route by destination fabric node, 1D fabrics by hop count (ROUTING_MODE from the build).
inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}
#endif

void kernel_main() {
#ifndef MRS_PORT
    constexpr uint32_t cb_wgt = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ident = get_compile_time_arg_val(1);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(2);
    constexpr uint32_t cb_outbox = get_compile_time_arg_val(3);
    constexpr uint32_t cb_final = get_compile_time_arg_val(4);
    constexpr uint32_t Kt = get_compile_time_arg_val(5);
    constexpr uint32_t nb = get_compile_time_arg_val(6);         // W columns per core
    constexpr uint32_t Nt = get_compile_time_arg_val(7);         // W / output width in tiles
    constexpr uint32_t w_rows = get_compile_time_arg_val(8);     // K rows per W multicast round
    constexpr uint32_t G = get_compile_time_arg_val(9);
    constexpr uint32_t C = get_compile_time_arg_val(10);
    constexpr uint32_t mb = get_compile_time_arg_val(11);
    constexpr uint32_t nc = get_compile_time_arg_val(12);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t port_ready_sem = get_compile_time_arg_val(15);  // my port's stage address lands here
    constexpr uint32_t w_done_sem = get_compile_time_arg_val(16);      // W rounds resident here (read by the reader)
    constexpr auto w_args = TensorAccessorArgs<17>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t P = mb * nc;
    constexpr uint32_t w_rounds = (Kt + w_rows - 1) / w_rows;

    size_t a = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_col0 = get_arg_val<uint32_t>(a++);    // first W tile column of this core
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_row0 = get_arg_val<uint32_t>(a++);  // first output tile row (within this chip's block)
    const uint32_t out_col0 = get_arg_val<uint32_t>(a++);  // first output tile column
    const uint32_t port_x = get_arg_val<uint32_t>(a++);    // NoC (x, y) of this core's port
    const uint32_t port_y = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // global semaphore (same address on every chip)
    uint32_t flag_addr = get_arg_val<uint32_t>(a++);       // my readiness counter: offset in the port's stage
    uint32_t slot0_addr = get_arg_val<uint32_t>(a++);      // my stage slot of piece 0: offset in the port's stage
    const uint32_t slot_stride = get_arg_val<uint32_t>(a++);  // bytes between my slots of consecutive pieces

    Noc noc;

    // 1. identity tile: zero over the NoC (no CPU fill), then the diagonal (bf16 1.0 = 0x3F80).
    {
        MaybeDeviceZoneScope("IDENT");
        CircularBuffer ident_buf(cb_ident);
        cb_reserve_back(cb_ident, 1);
        noc.async_write_zeros(ident_buf, out_tile_bytes);
        noc.write_zeros_l1_barrier();
        volatile tt_l1_ptr uint16_t* e = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_ident));
        for (uint32_t i = 0; i < 16; ++i) {
            e[i * 17] = 0x3F80;              // face 0: rows 0-15, cols 0-15
            e[3 * 256 + i * 17] = 0x3F80;    // face 3: rows 16-31, cols 16-31
        }
        cb_push_back(cb_ident, 1);
    }

    // 2. W strip, resident for the call, in w_rounds rounds of w_rows K rows, multicast along the row-part line by
    //    its fixed (diagonal) sender. The stream needs no receiver handshake: cb_wgt is written exactly once per call
    //    (the program boundary orders it against the previous call's readers), so the sender multicasts every round
    //    with the flag set to VALID + r and the receivers wait for flag >= VALID + r (observe_signal: the flag is
    //    never cleared). Each round's reads carry their own transaction id and W_DEPTH rounds stay in flight, so a
    //    round is multicast as soon as its own reads land (a plain read barrier would drain the later rounds too).
    //    The multicast does not wait for the NoC to read its source (SourceL1Guard::CallerManaged: the strip is
    //    never rewritten); only the flag cell, rewritten by the next send, must have been read, so that wait runs
    //    just before the next send, after the next round's reads were issued, and the multicast drains meanwhile.
    //    (A rotating sender over the line, each core reading its own rounds, gave wrong W on the first call of a
    //    process and was dropped; see changelog.md.)
    {
        cb_reserve_back(cb_wgt, Kt * nb);
        const uint32_t base = get_write_ptr(cb_wgt);
        const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
        volatile tt_l1_ptr uint32_t* w_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_done_sem));
        auto rows_of = [&](uint32_t r) { return (Kt - r * w_rows) < w_rows ? (Kt - r * w_rows) : w_rows; };
        // cb_wgt is pushed once per round, as soon as the round is in this core's L1 (the compute's step 0 consumes
        // the strip round by round; the total pushed is Kt x nb, the one reserve above).
        auto push_round = [&](uint32_t r) {
            cb_push_back(cb_wgt, rows_of(r) * nb);
            *w_done = r + 1;
        };
        if (mc_w.can_send()) {
            auto sender = mc_w.sender(noc);
            constexpr uint32_t D = W_DEPTH < w_rounds ? W_DEPTH : w_rounds;
            static_assert(w_rounds <= NOC_MAX_TRANSACTION_ID, "one transaction id per W round");
            auto issue = [&](uint32_t r) {
                set_read_trid(noc, r + 1);
                const uint32_t k0 = r * w_rows;
#ifndef MRS_ABL_DRAM
                for (uint32_t k = 0; k < rows_of(r); ++k) {
                    for (uint32_t n = 0; n < nb; ++n) {
                        noc_async_read(w.get_noc_addr((k0 + k) * Nt + w_col0 + n),
                                       base + ((k0 + k) * nb + n) * w_tile_bytes, w_tile_bytes);
                    }
                }
#else
                (void)k0;
#endif
            };
            {
                MaybeDeviceZoneScope("W-FIRST-READ");
                for (uint32_t r = 0; r < D; ++r) {
                    issue(r);
                }
                async_read_barrier_with_trid(noc, 1);
            }
            MaybeDeviceZoneScope("W-SEND");
            for (uint32_t r = 0; r < w_rounds; ++r) {
                async_read_barrier_with_trid(noc, r + 1);  // round r's own reads (other rounds stay on the wire)
                push_round(r);
                const uint32_t src = base + r * w_rows * nb * w_tile_bytes;
#ifndef MRS_ABL_MCAST
                const uint32_t bytes = rows_of(r) * nb * w_tile_bytes;
#else
                const uint32_t bytes = w_tile_bytes;
#endif
                if (r > 0) {
                    dataflow_kernel_lib::detail::wait_write_sources_read(noc);  // the previous flag has been read: the cell may change
                }
                sender.template send<SourceL1Guard::CallerManaged>(src, src, bytes, VALID + r);
                if (r + D < w_rounds) {
                    issue(r + D);
                }
            }
            set_read_trid(noc, 0);  // untagged again
        } else {
            MaybeDeviceZoneScope("W-RECV");
            for (uint32_t r = 0; r < w_rounds; ++r) {
                mc_w.observe_signal(VALID + r);
                push_round(r);
            }
        }
    }

    // The port's stage address (the port publishes it at its kernel start; the semaphore is 0 at every launch). No
    // push or counter increment happens before this: the port zeroes the counters before it publishes.
    {
        MaybeDeviceZoneScope("STAGE-ADDR-WAIT");
        volatile tt_l1_ptr uint32_t* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(port_ready_sem));
        noc_semaphore_wait_min(stage, 1);
        flag_addr += *stage;
        slot0_addr += *stage;
    }

    // 3. per piece: arrivals in, pieces out.
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    const auto out = TensorAccessor(out_args, out_addr, out_tile_bytes);
    uint32_t landed = 0, sent = 0;
    for (uint32_t t = 0; t < G; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            if (t > 0) {
                {
                    MaybeDeviceZoneScope("ARRIVAL-WAIT");
                    noc_semaphore_wait_min(arrived, ++landed);
                }
                cb_reserve_back(cb_arrival, P);  // the slot at the write pointer is where the packet landed
                cb_push_back(cb_arrival, P);
            }
            if (t + 1 < G) {
                {
                    MaybeDeviceZoneScope("OUTBOX-WAIT");
                    cb_wait_front(cb_outbox, P);
                }
                {
                    MaybeDeviceZoneScope("PUSH");
                    // slot (piece, me) of the port's stage: written once per call, so no credit is needed
#ifndef MRS_ABL_GATHER
                    noc_async_write(get_read_ptr(cb_outbox), get_noc_addr(port_x, port_y, slot0_addr + sent * slot_stride),
                                    P * out_tile_bytes);
                    noc_async_write_barrier();  // the slot has landed before the counter says so
#endif
                    noc_semaphore_inc(get_noc_addr(port_x, port_y, flag_addr), 1);
                }
                ++sent;
                cb_pop_front(cb_outbox, P);
            } else {
                {
                    MaybeDeviceZoneScope("FINAL-WAIT");
                    cb_wait_front(cb_final, P);
                }
                const uint32_t src = get_read_ptr(cb_final);
                // pack order: subblock-major with subblock height 1 = row-major over (mb rows, nc columns)
                for (uint32_t r = 0; r < mb; ++r) {
                    for (uint32_t x = 0; x < nc; ++x) {
                        const uint32_t page = (out_row0 + r) * Nt + out_col0 + c * nc + x;
#ifndef MRS_ABL_OUT
                        noc_async_write(src + (r * nc + x) * out_tile_bytes, out.get_noc_addr(page), out_tile_bytes);
#else
                        (void)page;
#endif
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_final, P);
            }
        }
    }

    // 4. every arrival of this call has been consumed: re-arm for the next call.
    noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - landed);
    noc_async_atomic_barrier();
#else
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);   // counters tile + (piece, core) slots
    constexpr uint32_t P = get_compile_time_arg_val(1);          // tiles per piece per served core
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t n_hdrs = get_compile_time_arg_val(3);     // data packet headers in the ring (flush on wrap)
    constexpr uint32_t n_pieces = get_compile_time_arg_val(4);
    constexpr uint32_t ncores = get_compile_time_arg_val(5);     // served matmul cores
    constexpr uint32_t cpk = get_compile_time_arg_val(6);        // served cores' pieces per packet (scatter chunks)
    constexpr uint32_t flag_bytes = get_compile_time_arg_val(7);   // the counters' tile at the start of the stage
    constexpr uint32_t flag_stride = get_compile_time_arg_val(8);  // bytes between two cores' counters
    constexpr uint32_t port_ready_sem = get_compile_time_arg_val(9);   // served cores' semaphore: my stage address
    constexpr uint32_t publish_offset = get_compile_time_arg_val(10);  // a word of the counters' tile past them
    constexpr uint32_t sig_group = get_compile_time_arg_val(11);  // packets per arrival increment, per mask word
    constexpr uint32_t piece_bytes = P * tile_bytes;
    constexpr uint32_t pkt_bytes = cpk * piece_bytes;
    constexpr uint32_t npkts = ncores / cpk;  // data packets per piece
    static_assert(cpk >= 1 && cpk <= 4 && ncores % cpk == 0, "whole scatter packets (2..4 chunks) per piece");
    static_assert(n_hdrs >= 1 && n_hdrs + 1 <= 12, "packet headers per RISC");
    static_assert(npkts <= 32, "readiness mask");
    static_assert(cpk == 1 || pkt_bytes <= 0xFFFF, "scatter chunk sizes are 16-bit");
    static_assert(sig_group >= 1, "packets per arrival increment");
    constexpr uint32_t wpp = (npkts + 15) / 16;  // mask words per piece (16 packets each: the scatter value is 16-bit)

    size_t a = 0;
    const uint32_t landing_addr = get_arg_val<uint32_t>(a++);  // landing slots (same address on every core, chip)
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // arrival semaphore (global; unused by the port)
    const uint32_t fence_addr = get_arg_val<uint32_t>(a++);    // ports' ready semaphore (global)
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);        // downstream chip's opposite-direction port
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t sig_x = get_arg_val<uint32_t>(a++);         // downstream chip's signal core of this (dir, link)
    const uint32_t sig_y = get_arg_val<uint32_t>(a++);
    const uint32_t mask_idx = a;  // n_pieces wpp args: mask word (q, w) on the downstream signal core (global sems)
    a += n_pieces * wpp;
    const uint32_t cores_idx = a;  // 2 ncores args: NoC (x, y) of each served core (same on the downstream chip)
    a += 2 * ncores;

    // Stage: counters (one word per served core, flag_stride apart), then slot (q, k) at
    // flag_bytes + (q ncores + k) piece_bytes: a piece's slots are contiguous, adjacent cores' slots adjacent.
    const uint32_t stage_addr = get_write_ptr(cb_stage);
    ASSERT(stage_addr != 0);  // a missing cb_stage reads as 0: the counters would overwrite the mailboxes
    const uint32_t slots_addr = stage_addr + flag_bytes;
    // Zero the counters (the CB holds whatever the last program left there), then tell every served core where the
    // stage is: none of them pushes (or increments its counter) before it has read this.
    for (uint32_t k = 0; k < ncores; ++k) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_addr + k * flag_stride) = 0;
    }
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_addr + publish_offset) = stage_addr;
    {
        const uint32_t sem = get_semaphore(port_ready_sem);
        for (uint32_t k = 0; k < ncores; ++k) {
            const uint32_t x = get_arg_val<uint32_t>(cores_idx + 2 * k);
            const uint32_t y = get_arg_val<uint32_t>(cores_idx + 2 * k + 1);
            noc_async_write(stage_addr + publish_offset, get_noc_addr(x, y, sem), sizeof(uint32_t));
        }
        noc_async_write_barrier();
    }

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[n_hdrs];
    for (uint32_t h = 0; h < n_hdrs; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    (void)arrival_addr;
    conn.open();

    // Ready fence: this program running here means everything before it on this chip is done, so the downstream
    // chip's opposite port may write into my landing slots: tell it. Then send nothing before the downstream chip
    // has told me the same (one ready per port per call; the counter returns to 0).
    MaybeDeviceZoneScope("PORT-SEND-ALL");
    hdrs[0]->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, fence_addr), 1, true});
    conn.wait_for_empty_write_slot();
    conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
    {
        MaybeDeviceZoneScope("PORT-FENCE-WAIT");
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fence_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(fence_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    auto core_noc = [&](uint32_t k, uint32_t l1) {
        return get_noc_addr(get_arg_val<uint32_t>(cores_idx + 2 * k), get_arg_val<uint32_t>(cores_idx + 2 * k + 1), l1);
    };
    auto ready = [&](uint32_t k, uint32_t q) {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_addr + k * flag_stride) > q;
    };
    uint32_t h = 0;
    for (uint32_t q = 0; q < n_pieces; ++q) {
        const uint32_t dst_off = landing_addr + q * piece_bytes;
        uint32_t pending = npkts == 32 ? 0xFFFFFFFFu : ((1u << npkts) - 1u);
        uint32_t grp_bits[wpp], grp_n[wpp];  // per mask word: packets sent since its last increment
        for (uint32_t w = 0; w < wpp; ++w) {
            grp_bits[w] = 0;
            grp_n[w] = 0;
        }
        {
            MaybeDeviceZoneScope("PORT-PIECE");  // first counter wait .. last packet of the piece issued
            while (pending != 0) {
                invalidate_l1_cache();  // counters only grow: a stale value only delays a send to the next scan
                for (uint32_t pk = 0; pk < npkts; ++pk) {
                    if (!((pending >> pk) & 1u)) {
                        continue;
                    }
                    const uint32_t c0 = pk * cpk;
                    bool all = true;
                    for (uint32_t c = 0; c < cpk; ++c) {
                        all = all && ready(c0 + c, q);
                    }
                    if (!all) {
                        continue;
                    }
                    pending &= ~(1u << pk);
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                    const uint32_t src = slots_addr + (q * ncores + c0) * piece_bytes;
                    // does this packet close its mask word's group (carry the group's increment)?
                    const uint32_t w = pk / 16;
                    const uint32_t word_pkts = (w + 1) * 16 <= npkts ? 0xFFFFu : ((1u << (npkts - w * 16)) - 1u);
                    grp_bits[w] |= 1u << (pk % 16);
                    const bool sig_here = ++grp_n[w] == sig_group || ((pending >> (w * 16)) & word_pkts) == 0;
                    uint32_t bits = 0;
                    uint64_t mask_noc = 0;
                    if (sig_here) {
                        bits = grp_bits[w];
                        grp_bits[w] = 0;
                        grp_n[w] = 0;
                        mask_noc = get_noc_addr(sig_x, sig_y, get_arg_val<uint32_t>(mask_idx + q * wpp + w));
                    }
#ifndef MRS_ABL_FABRIC
                    if (sig_here && cpk <= 2) {
                        if constexpr (cpk == 1) {
                            hdr->to_noc_fused_unicast_write_atomic_inc(
                                NocUnicastAtomicIncFusedCommandHeader{core_noc(c0, dst_off), mask_noc, bits, true},
                                piece_bytes);
                        } else {
                            hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                                NocUnicastScatterAtomicIncFusedCommandHeader(
                                    {core_noc(c0, dst_off), core_noc(c0 + 1, dst_off)}, mask_noc,
                                    {static_cast<uint16_t>(piece_bytes)}, static_cast<uint16_t>(bits), true),
                                pkt_bytes);
                        }
                    } else if constexpr (cpk == 1) {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{core_noc(c0, dst_off)}, piece_bytes);
                    } else {
                        uint64_t addrs[cpk];
                        uint16_t sizes[cpk];
                        for (uint32_t c = 0; c < cpk; ++c) {
                            addrs[c] = core_noc(c0 + c, dst_off);
                            sizes[c] = static_cast<uint16_t>(piece_bytes);
                        }
                        hdr->to_noc_unicast_scatter_write(
                            NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(cpk)), pkt_bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src, pkt_bytes, reinterpret_cast<uint32_t>(hdr));
                    if (++h == n_hdrs) {
                        noc_async_writes_flushed();  // the ring's headers (and sources) have left L1: reusable
                        h = 0;
                    }
                    if (sig_here && cpk > 2) {
                        // no free scatter chunk: the group's increment as a header-only flushed packet right after
                        volatile tt_l1_ptr PACKET_HEADER_TYPE* ihdr = hdrs[h];
                        ihdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{mask_noc, bits, true});
                        conn.wait_for_empty_write_slot();
                        conn.send_payload_flush_non_blocking_from_address(
                            reinterpret_cast<uint32_t>(ihdr), sizeof(PACKET_HEADER_TYPE));
                        if (++h == n_hdrs) {
                            noc_async_writes_flushed();
                            h = 0;
                        }
                    }
#else
                    (void)src;  // ablation: no data packets, the arrival increments stay (header-only)
                    if (sig_here) {
                        hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{mask_noc, bits, true});
                        conn.wait_for_empty_write_slot();
                        conn.send_payload_flush_non_blocking_from_address(
                            reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
                        if (++h == n_hdrs) {
                            noc_async_writes_flushed();
                            h = 0;
                        }
                    }
#endif
                }
            }
        }
    }
    noc_async_writes_flushed();
    conn.close();
#endif
}
