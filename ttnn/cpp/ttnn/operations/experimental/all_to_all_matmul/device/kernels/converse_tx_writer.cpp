// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// all_to_all_matmul converse (in_dim=2 -> out_dim=1) fabric_tx writer (BRISC) — send_block + handshakes for one stream,
// with the destination addresses pre-encoded in the address table. A stream goes over one fabric connection to one
// destination (ring) or to several (a line end, where more destinations than links share a direction): each destination
// has its own route, headers and peer, and every handshake below happens once per destination (up to MAX_DESTS).
//
//   zero_done      : this call's done counter (a cb_sync slot) set to 0 before the ready goes out
//   announce_ready : fabric atomic inc of the peer fabric_tx core's word of the caller's ready_semaphore on the
//                    destination, in this chip's field (1 << (kReadyFieldBits * my_pos))
//   await_ready    : per destination, local wait for its field of ready_semaphore >= 1, then take it back
//                    (destination has started this program)
//   send_block     : per packet, one scatter write of up to tiles_per_packet tiles straight into
//                    the destination's L1-interleaved output tiles (no receiver kernel). Packets are
//                    consumed in the tx reader's batches (up to tx_batch packets, one whole batch
//                    region of cb_tx_stage + one cb_tx_meta page naming the batch's packets): issue
//                    every packet, one flush, one pop per batch. Destination addresses come from
//                    addr_table, filled once before the first send, ALREADY ENCODED for
//                    the receiving router's NoC (see "Raw fabric send" below).
//   announce_done  : fabric atomic inc with flush -> peer done counter (after the last data packet; the peer zeroed it
//                    before its ready, which this core awaited before its first packet)
//   await_done     : local wait done >= number of destinations (every peer's data has landed here)
//
// Raw fabric send (helper bypass): the connection is a direct FabricConnectionManager (forward or backward block from
// append_fabric_connection_rt_args), headers are armed and packets issued with the tt_fabric linear set_state / adapter
// calls instead of FabricStream::arm_* / ScatterWriteChannel::write_scatter. write_scatter runs
// populate_unicast_scatter_write_fields on every packet, which re-encodes each chunk address for the EDM-local NoC
// (get_noc_address_components + safe_get_noc_addr) and re-stores the chunk sizes, which is most of a packet's send cost
// on the tx path. Here the table holds the encoded addresses (computed once, off the send loop), and a send copies
// 2 * tiles_per_packet words + the chunk count + payload size into the header — the same header bytes write_scatter
// produces. The helper has no entry point for pre-encoded addresses.
//
// Packet headers: a fabric send writes the payload, then the header, from L1 with non-blocking NoC
// writes, so a header must not be re-programmed until the previous packet that used it has left L1.
// Packets of a batch therefore rotate over a ring of independently armed scatter headers (ring_len, from the per-RISC
// header pool, shared by a core's destinations); the ring is only reused after a flush (per batch, or mid-batch when a
// batch is longer than the ring). Re-arming one header per packet without a flush would
// send packet i's payload with packet i+1's addresses.
//
// A destination's peer is the destination's tx core that sends back to this chip; it sends exactly one ready (in its
// own field) and one done per call to this core. The ready_semaphore is the op's only state across calls: a peer's
// ready can land before this chip's program has started, so its word stays reserved between calls; every field is
// taken back right after its wait, so the next call (or a trace replay) starts from 0. The done counter is this call's
// own (cb_sync).

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/zones.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/converse_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/all_to_all_matmul_args.hpp"

namespace args = all_to_all_matmul_converse;
namespace lf = tt::tt_fabric::linear::experimental;
using tt::tt_fabric::common::experimental::UnicastAtomicIncUpdateMask;
using tt::tt_fabric::common::experimental::UnicastScatterWriteUpdateMask;
using tt::tt_fabric::common::experimental::UnicastWriteUpdateMask;

void kernel_main() {
    constexpr uint32_t cb_tx_stage = get_compile_time_arg_val(args::tx_writer_ct::CB_TX_STAGE);
    constexpr uint32_t Mt = get_compile_time_arg_val(args::tx_writer_ct::MT);
    constexpr uint32_t Nt = get_compile_time_arg_val(args::tx_writer_ct::NT);
    constexpr uint32_t mt_block = get_compile_time_arg_val(args::tx_writer_ct::MT_BLOCK);
    constexpr uint32_t tiles_per_packet = get_compile_time_arg_val(args::tx_writer_ct::TILES_PER_PACKET);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(args::tx_writer_ct::TILE_BYTES);
    constexpr uint32_t ring_size = get_compile_time_arg_val(args::tx_writer_ct::RING_SIZE);
    constexpr uint32_t l1_alignment = get_compile_time_arg_val(args::tx_writer_ct::L1_ALIGN_BYTES);
    constexpr uint32_t tx_batch = get_compile_time_arg_val(args::tx_writer_ct::TX_BATCH);
    constexpr uint32_t cb_tx_addrs = get_compile_time_arg_val(args::tx_writer_ct::CB_TX_ADDRS);
    constexpr uint32_t cb_tx_meta = get_compile_time_arg_val(args::tx_writer_ct::CB_TX_META);
    // Most destinations on one tx core anywhere in the plan: 1 on a ring, so its program carries no multi-destination
    // code (that path alone costs a ring GLM converse ~1.6 us).
    constexpr uint32_t max_dests = get_compile_time_arg_val(args::tx_writer_ct::MAX_DESTS);
    constexpr auto out_args = TensorAccessorArgs<args::tx_writer_ct::COUNT>();

    // tiles_per_packet is clamped on the host to the scatter cap (and the fabric payload); restated
    // here only as a guard, never as a second source of the packet size.
    static_assert(tiles_per_packet >= 1 && tiles_per_packet <= NOC_SCATTER_WRITE_MAX_CHUNKS);

    constexpr uint32_t num_mt_blocks = (Mt + mt_block - 1) / mt_block;
    // Output tile (h_local, token tile row R, column c) = h_local * head_stride + R * row_stride + c (as the writer).
    constexpr uint32_t head_stride = get_compile_time_arg_val(args::tx_writer_ct::HEAD_STRIDE);
    constexpr uint32_t row_stride = get_compile_time_arg_val(args::tx_writer_ct::ROW_STRIDE);
    constexpr uint32_t packet_bytes = tiles_per_packet * tile_bytes;
    constexpr uint32_t batch_pages = tx_batch * tiles_per_packet;
    // Header pool: one inc header per destination and one unicast header; the rest (up to tx_batch) form the scatter
    // header ring.
    static_assert(max_dests >= 1 && max_dests < ring_size, "destinations per tx core out of range");
    constexpr uint32_t headers_per_risc = NUM_PACKET_HEADERS / MaxDMProcessorsPerCoreType;
    static_assert(headers_per_risc >= max_dests + 2, "no packet header left for a scatter ring");

    // Connection block first: [has_forward][forward connection][has_backward][backward connection], exactly one of
    // the two present (built on the host with append_fabric_connection_rt_args); the cursor ends after it. The open
    // handshake starts here and finishes at conn.open_finish() below.
    size_t arg_idx = 0;
    auto conn = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);

    // Per-core slots after the connection block (relative to its end): destination blocks, then one head word per head.
    const size_t op_args = arg_idx;
    const uint32_t dests_arg = get_arg_val<uint32_t>(op_args + args::tx_writer_rt::NUM_DESTS);
    const uint32_t num_heads = get_arg_val<uint32_t>(op_args + args::tx_writer_rt::NUM_HEADS);
    if (dests_arg == 0) {
        return;  // idle tx core (no connection was opened)
    }
    const uint32_t num_dests = max_dests == 1 ? 1u : dests_arg;  // a constant on a ring: its per-destination loops fold
    const uint32_t dests_base = op_args + args::tx_writer_rt::DESTS;
    const uint32_t heads_base = dests_base + num_dests * args::tx_writer_dest::COUNT;  // head words
    auto dest_arg = [&](uint32_t d, uint32_t field) {
        return get_arg_val<uint32_t>(dests_base + d * args::tx_writer_dest::COUNT + field);
    };
    auto head_word = [&](uint32_t s) { return get_arg_val<uint32_t>(heads_base + s); };
    // The same on every tx core of the chip: common args.
    const uint32_t out_addr = get_common_arg_val<uint32_t>(args::tx_writer_common::OUT_ADDR);
    // source index j on the destination
    const uint32_t my_pos = get_common_arg_val<uint32_t>(args::tx_writer_common::MY_POS);
    // the caller's ready_semaphore (the same address on every tx core of every chip) and this chip's field in it
    const uint32_t sem_ready_addr = get_common_arg_val<uint32_t>(args::tx_writer_common::READY_ADDR);
    const uint32_t my_ready = 1u << (all_to_all_matmul::kReadyFieldBits * my_pos);
    // this call's done counter: cb_sync's first slot, at the same address on every tx core of every chip; zeroed
    // before this core's ready goes out (a peer's done follows its data, which follows that ready)
    const uint32_t sem_done_addr = get_write_ptr(get_compile_time_arg_val(args::tx_writer_ct::CB_SYNC));
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr)[0] = 0;

    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);

    ccl_routing_utils::line_unicast_route_info_t route[max_dests]{};
    uint64_t peer_ready_noc[max_dests];
    uint64_t peer_done_noc[max_dests];
    uint32_t ready_shift[max_dests];  // the destination's field of ready_semaphore (its peer announces in it)
    for (uint32_t d = 0; d < num_dests; ++d) {
        ready_shift[d] = all_to_all_matmul::kReadyFieldBits * dest_arg(d, args::tx_writer_dest::DST_POS);
        route[d].dst_mesh_id = static_cast<uint16_t>(dest_arg(d, args::tx_writer_dest::DST_MESH_ID));
        route[d].dst_chip_id = static_cast<uint16_t>(dest_arg(d, args::tx_writer_dest::DST_CHIP_ID));
        // Fabric NoC addresses are noc0-encoded.
        const uint32_t px = dest_arg(d, args::tx_writer_dest::PEER_NOC_X);
        const uint32_t py = dest_arg(d, args::tx_writer_dest::PEER_NOC_Y);
        peer_ready_noc[d] = safe_get_noc_addr(px, py, sem_ready_addr, 0);
        peer_done_noc[d] = safe_get_noc_addr(px, py, sem_done_addr, 0);
    }
    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);

    conn.open_finish();
    auto* snd = conn.has_forward_connection() ? &conn.get_forward_connection() : &conn.get_backward_connection();

    // inc header per destination, armed once (= FabricStream::arm_inc(1): Val|Flush)
    volatile tt_l1_ptr PACKET_HEADER_TYPE* inc_hdr[max_dests];
    for (uint32_t d = 0; d < num_dests; ++d) {
        inc_hdr[d] = PacketHeaderPool::allocate_header();
        lf::fabric_unicast_noc_unicast_atomic_inc_set_state<
            UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
            inc_hdr[d],
            static_cast<uint8_t>(route[d].distance_in_hops),
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, 1});
        ccl_routing_utils::fabric_set_line_unicast_route(inc_hdr[d], route[d]);
    }
    auto send_inc = [&](uint32_t d, uint64_t sem_noc_addr, uint32_t val) {
        lf::fabric_unicast_noc_unicast_atomic_inc_with_state<
            UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(
            snd, inc_hdr[d], tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_noc_addr, val});
    };

    // Packets arrive in the tx reader's order (as blocks become ready, see the tx reader); each batch's meta
    // page names its packets as (mt block, head, packet) codes, which index addr_table: entry
    // (mb, s, pp) sits at mb * num_heads * full_block_packets + s * packets_per_block(mb) + pp (only the
    // last mt block can be ragged, so every earlier block has full_block_packets per head).
    constexpr uint32_t full_block_packets = (mt_block * Nt + tiles_per_packet - 1) / tiles_per_packet;
    constexpr uint32_t last_block_tiles = (Mt - (num_mt_blocks - 1) * mt_block) * Nt;
    constexpr uint32_t packets_per_head =
        (num_mt_blocks - 1) * full_block_packets + (last_block_tiles + tiles_per_packet - 1) / tiles_per_packet;
    const uint32_t stream_packets = num_heads * packets_per_head;

    // Destination address table: every packet's tile NoC addresses (tiles_per_packet entries per packet),
    // in table order (mt block, head, packet), filled once right after announce_ready. Scatter packets
    // (>= 2 tiles) hold the address ENCODED for the receiving router's NoC (exactly what
    // populate_unicast_scatter_write_fields would compute per packet), zero-padded to tiles_per_packet;
    // a single-tile tail holds the plain address (its unicast with_state call encodes it itself).
    tt_l1_ptr uint64_t* addr_table = reinterpret_cast<tt_l1_ptr uint64_t*>(get_write_ptr(cb_tx_addrs));
    uint32_t filled = 0;                   // packets whose entries are written, in table order
    uint32_t f_mb = 0, f_s = 0, f_pp = 0;  // table position of entry `filled`
    auto fill_next = [&]() {
        const uint32_t block_tiles = f_mb + 1 == num_mt_blocks ? last_block_tiles : mt_block * Nt;
        const uint32_t h_local = head_word(f_s) & args::head_word::H_LOCAL_MASK;
        const uint32_t row0 = h_local * head_stride + (my_pos * Mt + f_mb * mt_block) * row_stride;
        const uint32_t chunks = (block_tiles - f_pp * tiles_per_packet) < tiles_per_packet
                                    ? (block_tiles - f_pp * tiles_per_packet)
                                    : tiles_per_packet;
        tt_l1_ptr uint64_t* e = addr_table + filled * tiles_per_packet;
        for (uint32_t c = 0; c < tiles_per_packet; ++c) {
            uint64_t v = 0;
            if (c < chunks) {
                const uint32_t t = f_pp * tiles_per_packet + c;  // tile of the block, row-major (rows of Nt)
                const uint32_t tile = row0 + (t / Nt) * row_stride + t % Nt;
                v = tt::tt_fabric::linear::addrgen_detail::get_noc_address(out, tile, 0);
                if (chunks > 1) {
                    const auto comps = get_noc_address_components(v);
                    v = safe_get_noc_addr(comps.first.x, comps.first.y, comps.second, edm_to_local_chip_noc);
                }
            }
            e[c] = v;
        }
        ++filled;
        if (++f_pp * tiles_per_packet >= block_tiles) {
            f_pp = 0;
            if (++f_s == num_heads) {
                f_s = 0;
                ++f_mb;
            }
        }
    };

    // announce_ready / await_ready
    for (uint32_t d = 0; d < num_dests; ++d) {
        send_inc(d, peer_ready_noc[d], my_ready);
    }

    {
        MaybeDeviceZoneScope("tx_writer_addr_table");
        while (filled < stream_packets) {
            fill_next();  // the whole address table, before the first batch can arrive
        }
    }
    {
        MaybeDeviceZoneScope("tx_writer_await_ready");
        for (uint32_t d = 0; d < num_dests; ++d) {
            do {
                invalidate_l1_cache();
            } while (((*sem_ready >> ready_shift[d]) & all_to_all_matmul::kReadyFieldMask) == 0);
            noc_semaphore_inc(get_noc_addr(sem_ready_addr), 0u - (1u << ready_shift[d]));
        }
        noc_async_atomic_barrier();
    }

    // One single-tile tail header (= FabricStream::arm_unicast_write(tile_bytes)) and one scatter header ring
    // (= FabricStream::arm_scatter_write(tile_bytes, tiles_per_packet) x ring_len: send type, route, chunk sizes, chunk
    // count, payload size; addresses zero), armed with destination 0's route. With several destinations they are
    // shared: a header is re-routed (route_words copied in) when its next packet goes elsewhere.
    const uint32_t ring_len = headers_per_risc - num_dests - 1 < tx_batch ? headers_per_risc - num_dests - 1 : tx_batch;
    constexpr uint32_t arm_chunks = tiles_per_packet > 1 ? tiles_per_packet : 2;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* uni_hdr = PacketHeaderPool::allocate_header();
    lf::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
        uni_hdr,
        static_cast<uint8_t>(route[0].distance_in_hops),
        nullptr,
        static_cast<uint16_t>(align(tile_bytes, l1_alignment)));
    ccl_routing_utils::fabric_set_line_unicast_route(uni_hdr, route[0]);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* scatter_ring[tx_batch];
    for (uint32_t r = 0; r < ring_len; ++r) {
        scatter_ring[r] = PacketHeaderPool::allocate_header();
        uint64_t zero_addrs[NOC_SCATTER_WRITE_MAX_CHUNKS] = {0, 0, 0, 0};
        uint16_t chunk_sizes[NOC_SCATTER_WRITE_MAX_CHUNKS - 1] = {tile_bytes, tile_bytes, tile_bytes};
        lf::fabric_unicast_noc_scatter_write_set_state<
            UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::ChunkSizes |
            UnicastScatterWriteUpdateMask::PayloadSize>(
            scatter_ring[r],
            static_cast<uint8_t>(route[0].distance_in_hops),
            tt::tt_fabric::NocUnicastScatterCommandHeader(zero_addrs, chunk_sizes, static_cast<uint8_t>(arm_chunks)),
            static_cast<uint16_t>(tile_bytes * arm_chunks));
        ccl_routing_utils::fabric_set_line_unicast_route(scatter_ring[r], route[0]);
    }

    // Several destinations: each one's route, built once in local memory, as the header words [routing_fields, end)
    // (everything a route writes; the command fields before it are set per packet or by the arming above), and the
    // destination each shared header is routed to now.
    constexpr uint32_t hdr_words = (sizeof(PACKET_HEADER_TYPE) + 3) / 4;
    alignas(16) uint32_t route_img[max_dests > 1 ? max_dests : 1][hdr_words];
    uint32_t route_w0 = hdr_words;
    uint8_t ring_dest[tx_batch];
    uint8_t uni_dest = 0;
    for (uint32_t r = 0; r < tx_batch; ++r) {
        ring_dest[r] = 0;
    }
    if constexpr (max_dests > 1) {
        for (uint32_t d = 0; d < num_dests; ++d) {
            auto* img_hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(route_img[d]);
            ccl_routing_utils::fabric_set_line_unicast_route(img_hdr, route[d]);
            // offsetof is rejected on the (non-standard-layout) header type: take the member's address
            route_w0 =
                static_cast<uint32_t>(
                    reinterpret_cast<uintptr_t>(&img_hdr->routing_fields) - reinterpret_cast<uintptr_t>(route_img[d])) /
                4;
        }
    }
    auto reroute = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint32_t d) {
        volatile tt_l1_ptr uint32_t* hw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr);
        for (uint32_t w = route_w0; w < hdr_words; ++w) {
            hw[w] = route_img[d][w];
        }
    };

    // One scatter packet (= ScatterWriteChannel::write_scatter with pre-encoded addresses): per-packet
    // header fields, wait for an EDM slot, payload then header NoC writes into the slot + credit.
    auto send_scatter = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr,
                            const tt_l1_ptr uint64_t* enc_addrs,
                            uint32_t chunks,
                            uint32_t src_l1) {
        volatile tt_l1_ptr uint32_t* hw =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&hdr->command_fields.unicast_scatter_write.noc_address[0]);
        const tt_l1_ptr uint32_t* tw = reinterpret_cast<const tt_l1_ptr uint32_t*>(enc_addrs);
        for (uint32_t w = 0; w < 2 * tiles_per_packet; ++w) {
            hw[w] = tw[w];
        }
        hdr->command_fields.unicast_scatter_write.chunk_count = static_cast<uint8_t>(chunks);
        hdr->payload_size_bytes = static_cast<uint16_t>(tile_bytes * chunks);
        snd->wait_for_empty_write_slot();
        snd->send_payload_without_header_non_blocking_from_address(src_l1, tile_bytes * chunks);
        snd->send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
    };

    // The send loop, specialised on the destination count: one destination (every ring core) runs with a fixed
    // header ring and no per-packet destination lookup; several (a line end) pick each packet's headers by its head's
    // destination. Headers are re-armed only after a flush (their previous packet has left L1).
    auto stream = [&](auto multi_tag) {
        constexpr bool multi = decltype(multi_tag)::value;
        for (uint32_t sent = 0; sent < stream_packets;) {
            cb_wait_front(cb_tx_meta, 1);
            cb_wait_front(cb_tx_stage, batch_pages);
            const uint32_t base = get_read_ptr(cb_tx_stage);
            volatile tt_l1_ptr uint32_t* meta =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_tx_meta));
            const uint32_t k = meta[0];
            bool unicast_used = false;
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t code = meta[1 + i];
                const uint32_t mb = code >> 16;
                const uint32_t s = (code >> 8) & 0xFF;
                const uint32_t pp = code & 0xFF;
                const uint32_t block_tiles = mb + 1 == num_mt_blocks ? last_block_tiles : mt_block * Nt;
                const uint32_t packets_per_block = (block_tiles + tiles_per_packet - 1) / tiles_per_packet;
                const uint32_t p = pp * tiles_per_packet;
                const uint32_t chunks = (block_tiles - p) < tiles_per_packet ? (block_tiles - p) : tiles_per_packet;
                const uint32_t l1 = base + i * packet_bytes;
                const uint32_t entry = mb * num_heads * full_block_packets + s * packets_per_block + pp;
                const tt_l1_ptr uint64_t* dst_addrs = addr_table + entry * tiles_per_packet;
                if (chunks == 1) {
                    if (unicast_used) {
                        noc_async_writes_flushed();  // the unicast header is still being read by the previous tail
                    }
                    if constexpr (multi) {
                        const uint32_t d = head_word(s) >> args::head_word::DEST_SHIFT;
                        if (uni_dest != d) {
                            if (!unicast_used) {
                                noc_async_writes_flushed();  // its last packet (an earlier batch) has left L1
                            }
                            reroute(uni_hdr, d);
                            uni_dest = static_cast<uint8_t>(d);
                        }
                    }
                    lf::fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        snd, uni_hdr, l1, tt::tt_fabric::NocUnicastCommandHeader{dst_addrs[0]});
                    unicast_used = true;
                } else {
                    const uint32_t r = i % ring_len;
                    if (r == 0 && i != 0) {
                        noc_async_writes_flushed();  // ring wraps inside the batch: its headers must have left L1
                    }
                    if constexpr (multi) {
                        // re-routing is safe: this header's previous packet left L1 at the last flush (end of the
                        // previous batch or the wrap above)
                        const uint32_t d = head_word(s) >> args::head_word::DEST_SHIFT;
                        if (ring_dest[r] != d) {
                            reroute(scatter_ring[r], d);
                            ring_dest[r] = static_cast<uint8_t>(d);
                        }
                    }
                    send_scatter(scatter_ring[r], dst_addrs, chunks, l1);
                }
            }
            sent += k;
            noc_async_writes_flushed();  // every payload of the batch has left its L1 slot before the reader reuses it
            cb_pop_front(cb_tx_stage, batch_pages);
            cb_pop_front(cb_tx_meta, 1);
        }
    };
    // No per-batch zone (batches can be one packet: the marker budget would run out silently).
    {
        MaybeDeviceZoneScope("tx_writer_stream");  // waits on the tx reader + fabric sends + flushes
        if constexpr (max_dests == 1) {
            stream(std::false_type{});
        } else if (num_dests == 1) {
            stream(std::false_type{});
        } else {
            stream(std::true_type{});
        }
    }

    // announce_done (flush: lands after every data packet of this stream), then close (= FabricStream::close:
    // drain writes + atomics, then the connection)
    {
        MaybeDeviceZoneScope("tx_writer_close");
        for (uint32_t d = 0; d < num_dests; ++d) {
            send_inc(d, peer_done_noc[d], 1);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        conn.close();
    }

    // await_done
    MaybeDeviceZoneScope("tx_writer_await_done");
    noc_semaphore_wait_min(sem_done, num_dests);
}
