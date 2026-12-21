// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer (BRISC, NoC1). Two roles, selected by the MRS_PORT define:
//
// Matmul core (default). W of step 0 before the first round (cb_weight holds two steps), then per round r (step t,
// chunk c), in this order:
//   1. finish(r - 1): a piece of steps 0..G-2 is handed to this core's port (mailbox increment; the port pulls it and
//      acks through `consumed`); a piece of the last step is this chip's own block and is written to the output row by
//      row as the compute finishes each row. Pieces of steps >= 1 are finished in place in their land slot, so their
//      cb_finished slot carries no data and is released at hand-off without waiting for the port's ack.
//   2. t > 0: wait_arrival — the upstream chip's port writes its sum of the piece into this core's cb_land slot and
//      increments `arrival`; push the slot to the compute.
//   3. t + 1 < G, c >= 1 (c == 0 when C == 1): load a near-equal portion of step t + 1's W K-blocks (column multicast,
//      kernel_lib Mcast channel "w"; staggered sender) into the free half of cb_weight; step t - 1's half was popped
//      by the compute at the end of round tC - 1, which finish() has already waited for.
//   Finishing r - 1 before waiting for r's arrival keeps every wait on strictly earlier work of the ring (with one
//   round per step the opposite order closes a cycle around the ring).
//
// Port core (MRS_PORT): forward. One fabric connection (this port's link, toward this port's direction). Ready fence:
//   tell the peer port that writes into this chip that this call started, then wait for the same from the chip this
//   port writes into. Then pop cb_port_chunks in the reader's chunk order and write each chunk into the same matmul
//   core's cb_land slot (round q) on the next chip; the last chunk of each piece carries the core's `arrival`
//   increment (a fused write + atomic increment). Headers form a ring of `group`, flushed once per batch.
//   Raw-API note: one fabric producer per (link, direction) streaming L1 pieces to per-core L1 slots; no kernel_lib
//   helper expresses it (the CCL dataflow helpers move DRAM pages per bank).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

// Stage zones: permanent, compiled in only for a stage breakdown (host env MRS_STAGE_ZONES=1 adds the define), so a
// whole-op timing run keeps the profiler's per-program marker budget.
// Ablation (host env MRS_ABLATE, perf breakdown only): MRS_ABL_WDRAM stubs W's DRAM reads, MRS_ABL_WMC shrinks W's
// multicast payload to one NoC word, MRS_ABL_STORE stubs the own-block DRAM writes, MRS_ABL_XPAY shrinks every fabric
// packet's payload to one NoC word (packets, headers and increments stay), MRS_ABL_NOPEER removes the cross-chip
// exchange (no ready fence, no sends, no arrival waits); every local handshake stays.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_weight = get_compile_time_arg_val(0);
    constexpr uint32_t cb_land = get_compile_time_arg_val(1);
    constexpr uint32_t cb_finished = get_compile_time_arg_val(2);
    constexpr uint32_t mb = get_compile_time_arg_val(3);
    constexpr uint32_t nb = get_compile_time_arg_val(4);
    constexpr uint32_t kb = get_compile_time_arg_val(5);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(6);
    constexpr uint32_t rounds_per_step = get_compile_time_arg_val(7);
    constexpr uint32_t num_steps = get_compile_time_arg_val(8);
    constexpr uint32_t depth_finished = get_compile_time_arg_val(9);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t w_width_tiles = get_compile_time_arg_val(12);    // Nt
    constexpr uint32_t out_width_tiles = get_compile_time_arg_val(13);  // Nt / G
    constexpr uint32_t consumed_id = get_compile_time_arg_val(14);
    constexpr auto w_args = TensorAccessorArgs<15>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t piece_tiles = mb * nb;
    constexpr uint32_t w_block_tiles = kb * nb;
    constexpr uint32_t num_rounds = num_steps * rounds_per_step;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t band_start = get_arg_val<uint32_t>(2);
    const uint32_t band_rows = get_arg_val<uint32_t>(3);
    const uint32_t out_col0 = get_arg_val<uint32_t>(4);  // first output column (tiles) of this core
    const uint32_t arrival_addr = get_arg_val<uint32_t>(5);
    const uint32_t port_xy = get_arg_val<uint32_t>(6);
    const uint32_t mailbox_addr = get_arg_val<uint32_t>(7);  // my word in the port's mailbox
    const uint32_t w_cols_idx = 8;                           // per step: first W column (tiles) of this core

    // a piece of a step >= 1 is finished in place in its land slot r - C (the compute's packer fold)
    const uint32_t land_base = get_write_ptr(cb_land);  // before any push: slot 0
    const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
    const auto out = TensorAccessor(out_args, out_addr, out_tile_bytes);
    volatile tt_l1_ptr uint32_t* consumed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(consumed_id));
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    const uint64_t mailbox_noc = get_noc_addr(port_xy & 0xFF, (port_xy >> 8) & 0xFF, mailbox_addr);

    uint32_t sent = 0;    // pieces handed to the port
    uint32_t popped = 0;  // pieces released from cb_finished
    uint32_t arrivals = 0;

    // a piece of a step >= 1 holds no data in cb_finished (its rows were finished in the land slot), so its
    // slot is released as soon as it is handed to the port, without waiting for the port's ack: the compute never
    // waits on the port for a cb_finished slot. Pieces of step 0 keep their data there until acked.
    auto ack_free = [&](uint32_t idx) { return idx >= rounds_per_step; };
    auto release_acked = [&](bool block_for_one) {
        if (block_for_one && !ack_free(popped)) {
            noc_semaphore_wait_min(consumed, popped + 1);
        }
        invalidate_l1_cache();
        const uint32_t acked = *consumed;
        while (popped < sent && (ack_free(popped) || popped < acked)) {
            cb_pop_front(cb_finished, piece_tiles);
            ++popped;
        }
    };

    auto finish = [&](uint32_t q) {
        MaybeDeviceZoneScope("finish_round");
        // The compute can push piece q only into a free slot: free one if every slot is held.
        {
            MaybeDeviceZoneScope("fin_free_slot");
            while (sent - popped >= depth_finished) {
                release_acked(true);
            }
        }
        const uint32_t tq = q / rounds_per_step;
        if (tq + 1 < num_steps) {
            {
                MaybeDeviceZoneScope("fin_wait_piece");
                cb_wait_front(cb_finished, (sent - popped + 1) * piece_tiles);
            }
            noc_semaphore_inc(mailbox_noc, 1);
            ++sent;
            release_acked(false);
            return;
        }
        {
            MaybeDeviceZoneScope("fin_drain_port");
            while (popped < sent) {  // own block: the older pieces go first (FIFO)
                release_acked(true);
            }
        }
        {
            // own block: each row goes to DRAM as soon as the compute pushed it (rows arrive nb tiles at a time)
            MaybeDeviceZoneScope("store");
            const uint32_t done = (q % rounds_per_step) * mb;
            const uint32_t valid = band_rows > done ? (band_rows - done < mb ? band_rows - done : mb) : 0;
            for (uint32_t i = 0; i < valid; ++i) {
                {
                    MaybeDeviceZoneScope("fin_wait_piece");
                    cb_wait_front(cb_finished, (i + 1) * nb);
                }
#ifndef MRS_ABL_STORE
                const uint32_t src = (q >= rounds_per_step)
                                         ? land_base + (q - rounds_per_step) * piece_tiles * out_tile_bytes
                                         : get_read_ptr(cb_finished);
                const uint32_t page0 = (band_start + done + i) * out_width_tiles + out_col0;
                for (uint32_t j = 0; j < nb; ++j) {
                    noc_async_write(src + (i * nb + j) * out_tile_bytes, out.get_noc_addr(page0 + j), out_tile_bytes);
                }
#endif
            }
            cb_wait_front(cb_finished, piece_tiles);  // padding rows too, before the slot is released
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_finished, piece_tiles);
    };

    // W: step 0 before the first round; step t + 1 streams during step t (cb_weight holds two steps), in near-equal
    // portions after the finish and the arrival of the step's rounds 1..C-1 (round 0 when C == 1). Loading step t + 1
    // needs step t - 1's pages, which the compute popped at the end of round tC - 1: already finished here.
    constexpr uint32_t w_c0 = rounds_per_step > 1 ? 1 : 0;
    constexpr uint32_t w_rounds = rounds_per_step - w_c0;
    auto run = [&](auto&& load_weight_block) {
        auto load_blocks = [&](uint32_t t, uint32_t kk0, uint32_t kk1) {
            MaybeDeviceZoneScope("w_step");
            const uint32_t col0 = get_arg_val<uint32_t>(w_cols_idx + t);
            for (uint32_t kk = kk0; kk < kk1; ++kk) {
                {
                    MaybeDeviceZoneScope("w_reserve");
                    cb_reserve_back(cb_weight, w_block_tiles);
                }
                {
                    MaybeDeviceZoneScope("w_load");
                    load_weight_block(col0, kk, get_write_ptr(cb_weight));
                }
                cb_push_back(cb_weight, w_block_tiles);
            }
        };
        load_blocks(0, 0, num_k_blocks);
        for (uint32_t r = 0; r < num_rounds; ++r) {
            const uint32_t t = r / rounds_per_step;
            const uint32_t c = r % rounds_per_step;
            if (r > 0) {
                finish(r - 1);
            }
            if (t > 0) {
                MaybeDeviceZoneScope("arrival_wait");
#ifndef MRS_ABL_NOPEER
                noc_semaphore_wait_min(arrived, ++arrivals);
#endif
                cb_reserve_back(cb_land, piece_tiles);
                cb_push_back(cb_land, piece_tiles);
            }
            if (t + 1 < num_steps && c >= w_c0) {
                const uint32_t p = c - w_c0;
                load_blocks(t + 1, p * num_k_blocks / w_rounds, (p + 1) * num_k_blocks / w_rounds);
            }
        }
        finish(num_rounds - 1);
    };

    Noc noc;
    if (mc_w.can_send()) {
        auto pipe = mc_w.sender(noc);
        run([&](uint32_t col0, uint32_t kk, uint32_t dst) {
#ifndef MRS_ABL_WDRAM
            for (uint32_t k = 0; k < kb; ++k) {
                const uint32_t page0 = (kk * kb + k) * w_width_tiles + col0;
                for (uint32_t j = 0; j < nb; ++j) {
                    noc_async_read(w.get_noc_addr(page0 + j), dst + (k * nb + j) * w_tile_bytes, w_tile_bytes);
                }
            }
#else
            (void)col0;
            (void)kk;
#endif
            noc_async_read_barrier();
#ifdef MRS_ABL_WMC
            pipe.send(dst, dst, 64);
#else
            pipe.send(dst, dst, w_block_tiles * w_tile_bytes);
#endif
        });
    } else {
        auto pipe = mc_w.receiver(noc);
        run([&](uint32_t, uint32_t, uint32_t) { pipe.receive(); });
    }

    noc_async_write_barrier();
    // Re-arm for the next call: every arrival of this call has been waited for.
    if (arrivals > 0) {
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - arrivals);
        noc_async_atomic_barrier();
    }
}

#else  // MRS_PORT

#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace tt::tt_fabric;

namespace {
// One hop: 2D fabrics route by destination fabric node, 1D fabrics by hop count (ROUTING_MODE from the build).
inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t cb_land = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t chunk_max = get_compile_time_arg_val(4);
    constexpr uint32_t group = get_compile_time_arg_val(5);
    constexpr uint32_t max_cores = get_compile_time_arg_val(6);
    constexpr uint32_t rounds_per_step = get_compile_time_arg_val(7);
    constexpr uint32_t num_steps = get_compile_time_arg_val(8);
    constexpr uint32_t mb = get_compile_time_arg_val(9);
    constexpr uint32_t nb = get_compile_time_arg_val(10);
    constexpr uint32_t chunk_bytes = chunk_max * tile_bytes;
    constexpr uint32_t send_rounds = (num_steps - 1) * rounds_per_step;
    static_assert(group + 1 <= 12, "packet header pool: <= 12 headers per RISC");

    size_t a = 0;
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);  // the port on the destination chip that writes into my chip
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t num_cores = get_arg_val<uint32_t>(a++);
    const uint32_t cores_idx = a;  // per core: (x | y << 8 | k << 16), band_rows
    a += 2 * num_cores;
    ASSERT(num_cores <= max_cores);

    const uint32_t land_base = get_write_ptr(cb_land);  // slot 0 of every core's cb_land, on every chip

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[group];
    for (uint32_t h = 0; h < group; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr_signal = PacketHeaderPool::allocate_header();
    route_one_hop(hdr_signal, dst_chip_id, dst_mesh_id);
    conn.open();

#ifndef MRS_ABL_NOPEER
    {
        MaybeDeviceZoneScope("port_ready_fence");
        // This program running means every earlier command on this chip is done, including whatever read my chip's
        // landing slots in the previous call: the peer may write into them now. Then wait for the same from the chip
        // I write into (each call sends and consumes exactly one ready per port).
        hdr_signal->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(
            reinterpret_cast<uint32_t>(hdr_signal), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }
#endif

    uint32_t sent_chunks = 0;  // chunks sent so far (batch alignment, same walk as the reader)
    uint32_t unflushed = 0;
    for (uint32_t q = 0; q < send_rounds; ++q) {
        MaybeDeviceZoneScope("port_send_round");
        const uint32_t rc = q % rounds_per_step;
        const uint32_t slot = land_base + q * piece_tiles * tile_bytes;  // downstream's arrival q lands in slot q
        for (uint32_t i = 0; i < num_cores; ++i) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * i);
            const uint32_t band_rows = get_arg_val<uint32_t>(cores_idx + 2 * i + 1);
            const uint32_t done = rc * mb;
            const uint32_t valid_rows = band_rows > done ? (band_rows - done < mb ? band_rows - done : mb) : 0;
            const uint32_t tiles = valid_rows * nb;
            const uint32_t nch = (tiles + chunk_max - 1) / chunk_max;
            const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
            const uint64_t dst_arrival = get_noc_addr(x, y, arrival_addr);
#ifdef MRS_ABL_NOPEER
            for (uint32_t j = 0; j < nch; ++j) {
                cb_wait_front(cb_chunks, unflushed + 1);
                ++unflushed;
                if (++sent_chunks % group == 0) {
                    cb_pop_front(cb_chunks, unflushed);
                    unflushed = 0;
                }
            }
            (void)dst_arrival;
            continue;
#endif
            if (nch == 0) {  // nothing valid: the core still counts one arrival for this round
                noc_async_writes_flushed();
                hdr_signal->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{dst_arrival, 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(hdr_signal), sizeof(PACKET_HEADER_TYPE));
                continue;
            }
            uint32_t off = 0;
            for (uint32_t j = 0; j < nch; ++j) {
                const uint32_t n = (tiles - off + (nch - j) - 1) / (nch - j);
#ifdef MRS_ABL_XPAY
                const uint32_t bytes = 64;
#else
                const uint32_t bytes = n * tile_bytes;
#endif
                cb_wait_front(cb_chunks, unflushed + 1);
                const uint32_t src = get_read_ptr(cb_chunks) + unflushed * chunk_bytes;
                const uint64_t dst = get_noc_addr(x, y, slot + off * tile_bytes);
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[sent_chunks % group];
                if (j + 1 == nch) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, dst_arrival, 1, true}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
                off += n;
                ++unflushed;
                if (++sent_chunks % group == 0) {
                    noc_async_writes_flushed();  // sources and headers of the batch have left L1
                    cb_pop_front(cb_chunks, unflushed);
                    unflushed = 0;
                }
            }
        }
    }
    if (unflushed > 0) {
        noc_async_writes_flushed();
        cb_pop_front(cb_chunks, unflushed);
    }
    noc_async_writes_flushed();
    conn.close();
}

#endif  // MRS_PORT
