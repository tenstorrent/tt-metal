// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer kernel (RISCV_0). Two roles, picked by the MRS_PORT define:
//
// matmul core (default):
//   1. the identity tile (cb_ident) the compute uses to fold arrivals into DEST: zeroed over the NoC, then the 32
//      diagonal entries set;
//   2. the W feed: this core's resident W strip (Kt x nb tiles, bf8b) into cb_wgt, chunk-major (chunk c's nc columns
//      for every K row, then chunk c+1's): the row-part line's sender reads it from DRAM in rounds of w_rows K rows
//      of one chunk (the next round's reads overlapping this round's multicast) and multicasts each round along the
//      line (ttnn.Mcast channel "w"). Chunk c of the strip is its column block (c + rot) % C (rot per strip, from the
//      host: the strips' first chunks spread over every DRAM bank). Between rounds the writer hands step 0's packed
//      pieces to the port (so chunk 0's piece leaves while chunk 1's W is still landing), and after round a1_round
//      it lets this core's A sender (reader) read step 1's rows;
//   3. per piece (step t, chunk c): for t > 0 wait until this chip's landing core of this core's (direction, link)
//      signals that it has written this core's bytes of the upstream chip's piece into this core's landing slot
//      (cb_arrival, backed by the scratch shard; arrival global semaphore, one increment per piece from the landing
//      core's forwarder) and hand the slot to compute; then take the packed piece: t < G-1 -> write it into this
//      core's slot of the port's stage (the port core's own landing shard) and, once the write has left, add this
//      core's bit to the port's program-local ready mask of piece q; t = G-1 -> write the owner's tiles to the output;
//   4. re-arm the arrival semaphore (decrement by what arrived).
//   The ready bit follows the stage write from this core to the port core on the same NoC and virtual channel
//   (NOC_UNICAST_WRITE_VC for both), issued once the write has left (noc_async_writes_flushed): the routes are
//   deterministic, so the bit arrives behind the bytes. Pushing instead of the port gathering (reading each core's
//   outbox in runs) takes the port's read round trip and run barrier out of every hop (perf_experiments/
//   hop_chain_latency: cores 0 and 1 packed -> the piece's first packet ready 1.1-1.4 us -> 0.7-0.9 us).
//
// port core (MRS_PORT): the fabric sender of one (direction, link): opens the connection, does the ready fence
//   with the downstream chip, then sends every staged piece (all served cores' tiles, contiguous in the stage = its
//   own landing shard, in served order, each packet once the ready bits of the cores it covers are set) in full
//   packets of pkt_tiles tiles into ONE landing buffer on the downstream chip's landing core of this (direction,
//   link); every inc_every-th packet and the last carry a fused increment (flush) of that core's counter, and its
//   forwarder (matmul_reduce_scatter_forwarder.cpp) writes the served cores whose bytes are complete into their slots
//   and signals them. Per-core packets with one increment each cost ~580 ns per packet on this fabric whatever their
//   size (perf_experiments/transport_contiguous_landing): full 14 KB packets instead of one per core.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mrs_zones.hpp"

#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
using namespace dataflow_kernel_lib;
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
    constexpr uint32_t port_sem_base = get_compile_time_arg_val(15);  // port semaphore port_sem_base + q: piece q
    constexpr uint32_t a1_sem = get_compile_time_arg_val(16);   // program-local flag: this core's A sender may read step 1
    constexpr uint32_t a1_round = get_compile_time_arg_val(17); //   once W round a1_round has landed here
    constexpr auto w_args = TensorAccessorArgs<18>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t P = mb * nc;
    constexpr uint32_t w_rounds_per_chunk = (Kt + w_rows - 1) / w_rows;
    constexpr uint32_t w_rounds = C * w_rounds_per_chunk;  // round r: chunk r / w_rounds_per_chunk

    size_t a = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_col0 = get_arg_val<uint32_t>(a++);    // first W tile column of this core
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_row0 = get_arg_val<uint32_t>(a++);  // first output tile row (within this chip's block)
    const uint32_t out_col0 = get_arg_val<uint32_t>(a++);  // first output tile column
    const uint32_t port_x = get_arg_val<uint32_t>(a++);    // NoC (x, y) of this core's port
    const uint32_t port_y = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // global semaphore (same address on every chip)
    const uint32_t port_bit = get_arg_val<uint32_t>(a++);      // 1 << this core's index among its port's served cores
    const uint32_t stage_slot = get_arg_val<uint32_t>(a++);    // this core's piece-0 slot in its port's stage
    const uint32_t stage_piece_bytes = get_arg_val<uint32_t>(a++);  // one port's piece in the stage
    const uint32_t rot = get_arg_val<uint32_t>(a++);             // chunk c of this strip = column block (c + rot) % C

    Noc noc;

    // Step-0 pieces handed to the port during the W feed: after every W round the writer checks (without blocking)
    // whether compute has packed the next step-0 piece, so chunk 0's piece goes out while chunk 1's W still lands.
    // Piece q (packed in cb_outbox) into this core's slot of the port's stage, then this core's bit in the piece's
    // ready mask (added exactly once per piece, so the port sees WHICH cores have staged, not how many).
    auto stage_piece = [&](uint32_t q) {
        {
            MaybeDeviceZoneScope("STAGE-PUSH");
#ifndef MRS_ABLATE_GATHER
            noc_async_write(get_read_ptr(cb_outbox), get_noc_addr(port_x, port_y, stage_slot + q * stage_piece_bytes),
                            P * out_tile_bytes);
            noc_async_writes_flushed();  // the bit below follows the bytes
#endif
        }
        noc_semaphore_inc(get_noc_addr(port_x, port_y, get_semaphore(port_sem_base + q)), port_bit);
        cb_pop_front(cb_outbox, P);
    };
    uint32_t s0_sent = 0;
    auto poll_step0 = [&]() {
        while (s0_sent < C && cb_pages_available_at_front(cb_outbox, P)) {
            stage_piece(s0_sent++);
        }
    };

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

    // 2. W strip, resident for the call, in w_rounds rounds of w_rows K rows of one chunk (chunk-major), multicast
    //    along the row-part line by its fixed (diagonal) sender. The sender software-pipelines the rounds: round
    //    r+1's DRAM reads are issued before round r is multicast, so reads and multicast overlap (each read barrier
    //    then waits only for the next round's reads). (A rotating sender over the line, each core reading its own
    //    rounds, gave wrong W on the first call of a process and was dropped; see changelog.md.) cb_wgt is pushed
    //    round by round as each round lands (one reserve of the whole strip), so step 0's matmul consumes K rows as
    //    they arrive.
    {
        cb_reserve_back(cb_wgt, Kt * nb);
        const uint32_t base = get_write_ptr(cb_wgt);
        const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
        // round r: chunk r / w_rounds_per_chunk, K rows k0 .. k0 + rows; tiles c Kt nc + k nc + x in cb_wgt
        auto r_k0 = [&](uint32_t r) -> uint32_t { return (r % w_rounds_per_chunk) * w_rows; };
        auto r_rows = [&](uint32_t r) -> uint32_t {
            const uint32_t k0 = r_k0(r);
            return (Kt - k0) < w_rows ? (Kt - k0) : w_rows;
        };
        auto r_tile0 = [&](uint32_t r) -> uint32_t { return (r / w_rounds_per_chunk) * Kt * nc + r_k0(r) * nc; };
        auto w_landed = [&](uint32_t r) {  // round r is in this core's cb_wgt
            cb_push_back(cb_wgt, r_rows(r) * nc);
            if (r == a1_round) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(a1_sem)) = 1;
            }
            poll_step0();
        };
        auto read_round = [&](uint32_t r) {
            const uint32_t k0 = r_k0(r);
            const uint32_t rows = r_rows(r);
            const uint32_t col0 = w_col0 + (((r / w_rounds_per_chunk) + rot) % C) * nc;
            const uint32_t dst0 = base + r_tile0(r) * w_tile_bytes;
#ifndef MRS_ABLATE_DRAM
            for (uint32_t k = 0; k < rows; ++k) {
                for (uint32_t n = 0; n < nc; ++n) {
                    noc_async_read(w.get_noc_addr((k0 + k) * Nt + col0 + n), dst0 + (k * nc + n) * w_tile_bytes, w_tile_bytes);
                }
            }
#else
            (void)rows; (void)k0; (void)col0; (void)dst0;
#endif
        };
        if (mc_w.can_send()) {
            auto sender = mc_w.sender(noc);
            {
                MaybeDeviceZoneScope("W-FIRST-READ");
                read_round(0);
                noc_async_read_barrier();
            }
            w_landed(0);
            MaybeDeviceZoneScope("W-SEND");  // remaining rounds: multicast r overlapping the reads of r + 1
            for (uint32_t r = 0; r < w_rounds; ++r) {
                if (r + 1 < w_rounds) {
                    read_round(r + 1);  // in flight while round r is multicast
                }
                const uint32_t off = base + r_tile0(r) * w_tile_bytes;
                sender.send(off, off, r_rows(r) * nc * w_tile_bytes);
                if (r + 1 < w_rounds) {
                    noc_async_read_barrier();
                    w_landed(r + 1);
                }
            }
        } else {
            auto receiver = mc_w.receiver(noc);
            MaybeDeviceZoneScope("W-RECV");
            for (uint32_t r = 0; r < w_rounds; ++r) {
                receiver.receive(r);
                w_landed(r);
            }
        }
    }

    // 3. per piece: arrivals in, pieces out.
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    const auto out = TensorAccessor(out_args, out_addr, out_tile_bytes);
    uint32_t landed = 0, sent = s0_sent;
    for (uint32_t t = 0; t < G; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            if (t == 0 && c < s0_sent) {
                continue;  // handed to the port during the W feed
            }
            if (t > 0) {
                {
                    MaybeDeviceZoneScope("ARRIVAL-WAIT");
                    noc_semaphore_wait_min(arrived, ++landed);
                }
                cb_reserve_back(cb_arrival, P);  // slot landed - 1: already written by the forwarder
                cb_push_back(cb_arrival, P);
            }
            if (t + 1 < G) {
                {
                    MaybeDeviceZoneScope("OUTBOX-WAIT");
                    cb_wait_front(cb_outbox, P);
                }
                stage_piece(sent++);
            } else {
                {
                    MaybeDeviceZoneScope("FINAL-WAIT");
                    cb_wait_front(cb_final, P);
                }
                const uint32_t src = get_read_ptr(cb_final);
                // pack order: subblock-major with subblock height 1 = row-major over (mb rows, nc columns)
                for (uint32_t r = 0; r < mb; ++r) {
                    for (uint32_t x = 0; x < nc; ++x) {
                        const uint32_t page = (out_row0 + r) * Nt + out_col0 + ((c + rot) % C) * nc + x;
#ifndef MRS_ABLATE_OUT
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

    // 4. every arrival of this call has been consumed: re-arm for the next call. (The stage writes were waited for by
    //    the last step's write barrier.)
    noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - landed);
    noc_async_atomic_barrier();
#else
    constexpr uint32_t P = get_compile_time_arg_val(0);           // tiles per piece per served core
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t batch = get_compile_time_arg_val(2);       // packets per flush = headers in the ring
    constexpr uint32_t n_pieces = get_compile_time_arg_val(3);
    constexpr uint32_t ncores = get_compile_time_arg_val(4);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(5);   // tiles per fabric packet (fits the max payload)
    constexpr uint32_t inc_every = get_compile_time_arg_val(6);   // packets per landing-core counter increment
    constexpr uint32_t ready_sem_base = get_compile_time_arg_val(7);  // semaphore ready_sem_base + q: piece q's mask
    static_assert(ncores <= 32, "one bit per served core in the 32-bit ready mask");
    constexpr uint32_t piece_tiles = ncores * P;                 // one piece: every served core's tiles, in order
    constexpr uint32_t piece_bytes = piece_tiles * tile_bytes;
    constexpr uint32_t n_pkt = (piece_tiles + pkt_tiles - 1) / pkt_tiles;
    static_assert(batch <= 8, "packet header pool: 12 per RISC");

    size_t a = 0;
    const uint32_t fence_addr = get_arg_val<uint32_t>(a++);    // ports' ready semaphore (global)
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);        // downstream chip's opposite-direction port
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t lc_x = get_arg_val<uint32_t>(a++);          // downstream chip's landing core of this (direction, link)
    const uint32_t lc_y = get_arg_val<uint32_t>(a++);
    const uint32_t lc_landing = get_arg_val<uint32_t>(a++);    // its landing buffer ((G-1) C pieces; same address on
                                                               //   every chip and core: this core's own landing shard
                                                               //   is its stage, which its served cores write into)
    const uint32_t lc_sem = get_arg_val<uint32_t>(a++);        // its counter (global semaphore)

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[batch];
    for (uint32_t h = 0; h < batch; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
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

    const uint64_t lc_sem_noc = get_noc_addr(lc_x, lc_y, lc_sem);
    // served cores 0 .. c have written piece q into the stage (their bits in the piece's ready mask)
    auto wait_staged = [&](volatile tt_l1_ptr uint32_t* ready, uint32_t c) {
        const uint32_t need = c >= 31 ? 0xFFFFFFFFu : ((1u << (c + 1)) - 1u);
        do {
            invalidate_l1_cache();
        } while ((*ready & need) != need);
    };
    for (uint32_t q = 0; q < n_pieces; ++q) {
        const uint32_t dst0 = lc_landing + q * piece_bytes;  // the piece's place in the stage and downstream
        volatile tt_l1_ptr uint32_t* ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ready_sem_base + q));
        {
            MaybeDeviceZoneScope("PORT-STAGE-WAIT");  // the piece's first packet staged
            wait_staged(ready, ((pkt_tiles < piece_tiles ? pkt_tiles : piece_tiles) - 1) / P);
        }
        MaybeDeviceZoneScope("PORT-SEND");  // the whole piece (later packets' stage waits included)
        for (uint32_t i = 0; i < n_pkt; ++i) {
            const uint32_t t0 = i * pkt_tiles;
            const uint32_t t1 = (t0 + pkt_tiles) < piece_tiles ? (t0 + pkt_tiles) : piece_tiles;
            const uint32_t bytes = (t1 - t0) * tile_bytes;
            const uint32_t h = i % batch;
            if (i > 0 && h == 0) {
                noc_async_writes_flushed();  // the header ring (and the sources behind it) has left L1
            }
            // packet by packet, as the cores it covers have staged their tiles
            wait_staged(ready, (t1 - 1) / P);
            const uint32_t src = dst0 + t0 * tile_bytes;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
            const uint64_t dst = get_noc_addr(lc_x, lc_y, dst0 + t0 * tile_bytes);
            const bool inc = (i + 1) % inc_every == 0 || i + 1 == n_pkt;
#ifndef MRS_ABLATE_SEND
            if (inc) {
                hdr->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{dst, lc_sem_noc, 1, true}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
#else
            // payload stubbed (perf breakdown only): the increments alone, as header-only packets
            (void)src; (void)dst; (void)bytes;
            if (inc) {
                hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{lc_sem_noc, 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            }
#endif
        }
        noc_async_writes_flushed();
    }
    conn.close();
#endif
}
