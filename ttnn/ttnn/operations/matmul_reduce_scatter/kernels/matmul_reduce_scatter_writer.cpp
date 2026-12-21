// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter writer (BRISC, NoC1). Two roles, picked by the MRS_PORT define:
//
// Matmul core: the A feed, step 0's column-0 push and the own block's output write.
//   The row sender (one per grid row, on the diagonal so the senders sit in distinct columns) reads the A block of
//   the A row this step needs (the step's owner block) into a 2-slot staging buffer, one block ahead, and multicasts
//   it across its row into every core's cb_act through the kernel_lib Mcast pipe; the other cores receive it through
//   the pipe. cb_act holds three whole steps; the reads of step W_GATE_STEP on wait for W.
//   Step 0's column 0 is packed while NCRISC still feeds W, so this RISC pushes it (NoC1) once the A of steps 0 and 1
//   is in: write into the port's step-0 slot at position `feeder`, wait for the ack, bump this feeder's BRISC flag on
//   the port. Every later chunk is NCRISC's, on NoC0 (matmul_reduce_scatter_reader.cpp).
//
// Port core (one per ring direction and link): the fabric sender and the output writer.
//   Ready fence: one atomic increment to the neighbour's opposite port, then wait for our own ready (the downstream
//   chip has started this call) before writing into its L1. Steps 0..G-2: every packet of pkt tiles of this port's
//   share goes into the same slot of the downstream port's cb_land; every inc_every-th packet and the last of a step
//   is a fused write + increment of the downstream arrival counter. Step G-1 (this chip's own block) is not touched
//   here: the matmul cores add their own tiles of it and write the outputs themselves .
//
// Raw fabric sender (no kernel_lib helper): kernel_lib/ccl/ccl_helpers_dataflow.hpp builds on FabricConnectionManager
// and the 1-D route API, whose runtime-arg block differs from the WorkerToFabricEdmSender block
// ttnn.setup_fabric_connection appends; this follows the measured generic-op examples (fabric_reduce_scatter's port
// sender, 2D routing). The column-0 push is a plain NoC write + semaphore increment: no kernel_lib helper writes a CB
// block into another core's L1 at a given offset with a completion signal.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/mrs_common.hpp"
#ifdef MRS_PORT
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#else
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#endif

#ifdef MRS_PORT
using namespace tt::tt_fabric;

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

void kernel_main() {
    constexpr uint32_t cb_start = get_compile_time_arg_val(0);
    constexpr uint32_t cb_land = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(2);
    constexpr uint32_t steps = get_compile_time_arg_val(3);
    constexpr uint32_t pkt = get_compile_time_arg_val(4);
    constexpr uint32_t inc_every = get_compile_time_arg_val(5);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t num_headers = 2;

    size_t a = 0;
    const uint32_t T = get_arg_val<uint32_t>(a++);
    const uint32_t arrived_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);   // downstream port (same role on the next chip)
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);  // the neighbour's opposite port, which writes into us
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();

    {
        MaybeDeviceZoneScope("port-ready-fence");
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(
            reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    // The downstream port's cb_land sits at the same L1 address as ours (same CB layout on every port core).
    const uint32_t land_base = get_write_ptr(cb_land);
    const uint64_t arrived_noc = get_noc_addr(peer_x, peer_y, arrived_addr);
    const uint32_t packets = (T + pkt - 1) / pkt;
    uint32_t h = 0;
    for (uint32_t t = 0; t + 1 < steps; ++t) {
        MaybeDeviceZoneScope("port-send");
        const uint32_t cb = t == 0 ? cb_start : cb_sum;
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t n = (T - p * pkt) < pkt ? (T - p * pkt) : pkt;  // valid tiles in this packet
            const uint32_t bytes = n * tile_bytes;
            cb_wait_front(cb, pkt);  // whole packets in the CB (the piece is padded): never straddles the CB end
            const uint64_t dst = get_noc_addr(peer_x, peer_y, land_base + (t * T + p * pkt) * tile_bytes);
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
            h = (h + 1 == num_headers) ? 0 : h + 1;
#ifdef MRS_ABL_NO_ETH
            // Ablation: no payload crosses the link; only the arrival increments (header-only packets).
            (void)dst;
            if ((p + 1) % inc_every == 0 || p + 1 == packets) {
                hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{arrived_noc, 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr),
                                                              sizeof(PACKET_HEADER_TYPE));
            }
#else
            if ((p + 1) % inc_every == 0 || p + 1 == packets) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, arrived_noc, 1, true}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(get_read_ptr(cb), bytes, reinterpret_cast<uint32_t>(hdr));
            noc_async_writes_flushed();
#endif
            cb_pop_front(cb, pkt);
        }
    }
    conn.close();
}
#else
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);
    constexpr uint32_t nkb = get_compile_time_arg_val(2);
    constexpr uint32_t steps = get_compile_time_arg_val(3);
    constexpr uint32_t a_sends = get_compile_time_arg_val(4);
    constexpr uint32_t a_page = get_compile_time_arg_val(5);
    constexpr uint32_t Kt = get_compile_time_arg_val(6);
    constexpr uint32_t cb_a_stage = get_compile_time_arg_val(7);  // sender only: 2 K blocks of DRAM read-ahead
    constexpr uint32_t cb_part = get_compile_time_arg_val(8);  // step 0's column 0 (one tile)
    constexpr uint32_t nw = get_compile_time_arg_val(9);
    constexpr uint32_t part_page = get_compile_time_arg_val(10);
    constexpr uint32_t mbx_start_id = get_compile_time_arg_val(11);  // the port's cb_start base address
    constexpr uint32_t cb_out = get_compile_time_arg_val(12);  // own block: the summed tiles to write out
    constexpr uint32_t split_t = get_compile_time_arg_val(13);  // output columns (tiles) in the first output
    constexpr uint32_t hi_w = get_compile_time_arg_val(14);     // columns (tiles) of the second output
    constexpr auto a_args = TensorAccessorArgs<15>();
    constexpr auto lo_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto hi_args = TensorAccessorArgs<lo_args.next_compile_time_args_offset()>();
    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t extra = hi_args.next_compile_time_args_offset();
    constexpr uint32_t cb_wgt = get_compile_time_arg_val(extra);           // this core's resident W slice
    constexpr uint32_t w_tiles = get_compile_time_arg_val(extra + 1);      // tiles of the whole slice
    constexpr uint32_t w_gate_step = get_compile_time_arg_val(extra + 2);  // A reads of this step on wait for W

    uint32_t a = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row = get_arg_val<uint32_t>(a++);  // tile row within a block (this core's grid row in its half)
    const uint32_t mtb = get_arg_val<uint32_t>(a++);  // tile rows per block
    const uint32_t port_x = get_arg_val<uint32_t>(a++);
    const uint32_t port_y = get_arg_val<uint32_t>(a++);
    const uint32_t feeder = get_arg_val<uint32_t>(a++);  // this core's position in its port's column
    const uint32_t lo_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hi_addr = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);      // first output column (tile) of this core
    const uint32_t flag_off = get_arg_val<uint32_t>(a++);  // the port's per-feeder landing flags, from cb_start
    const uint32_t owners_idx = a;                         // `steps` owner blocks, in transport order

    Noc noc;
    // Step 0's column 0 (its own 1-tile CB): pushed once the A of steps 0 and 1 is in (the A of later steps waits for
    // W, i.e. comes after the column is packed anyway).
    constexpr uint32_t total = steps * nkb;
    constexpr uint32_t push_after = (steps > 1 ? 2 : 1) * nkb;  // A blocks in before the column-0 push
    auto push_col0 = [&]() {
        cb_wait_front(cb_part, 1);
        MaybeDeviceZoneScope("mm-push-issue");
        volatile tt_l1_ptr uint32_t* mbx_start =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mbx_start_id));
        noc_semaphore_wait_min(mbx_start, 1);
        const uint32_t start_addr = *mbx_start;
#ifndef MRS_ABL_NO_PUSH
        noc_async_write(
            get_read_ptr(cb_part), get_noc_addr(port_x, port_y, start_addr + feeder * part_page), part_page);
        noc_async_write_barrier();
#endif
        noc_semaphore_inc(get_noc_addr(port_x, port_y, start_addr + flag_off + feeder * 16), 1);
        cb_pop_front(cb_part, 1);
    };

    if constexpr (a_sends) {
        // The DRAM read of A block i+1 (into the other staging slot) overlaps the multicast of block i.
        const auto aacc = TensorAccessor(a_args, a_addr, a_page);
        auto pipe = mc_a.sender(noc);
        const uint32_t stage = get_write_ptr(cb_a_stage);
        constexpr uint32_t block_bytes = kb * a_page;
#ifdef MRS_ABL_NO_MCAST
        constexpr uint32_t mcast_bytes = 32;  // ablation: the handshake and one 32 B write, no block payload
#else
        constexpr uint32_t mcast_bytes = block_bytes;
#endif
        auto read_block = [&](uint32_t idx) {
            const uint32_t t = idx / nkb, b = idx % nkb;
            const uint32_t page0 = (get_arg_val<uint32_t>(owners_idx + t) * mtb + row) * Kt + b * kb;
            const uint32_t dst = stage + (idx & 1) * block_bytes;
#ifndef MRS_ABL_NO_FEED
            for (uint32_t i = 0; i < kb; ++i) {
                noc_async_read(aacc.get_noc_addr(page0 + i), dst + i * a_page, a_page);
            }
#else
            (void)page0;
            (void)dst;
#endif
        };
        // The DRAM reads of step w_gate_step on wait until this core's W slice is resident (the W fill keeps the DRAM
        // bandwidth); the gate sits after the send of the last ungated block, so it never delays an earlier step.
        constexpr uint32_t gate_idx = w_gate_step * nkb;
        read_block(0);
        for (uint32_t idx = 0; idx < total; ++idx) {
            {
                MaybeDeviceZoneScope("mm-a-feed");
                noc_async_read_barrier();  // block idx is staged (the only reads in flight)
                if (idx + 1 < total && idx + 1 != gate_idx) {
                    read_block(idx + 1);
                }
            }
            cb_reserve_back(cb_act, kb);
            {
                MaybeDeviceZoneScope("mm-a-feed");
                pipe.send(stage + (idx & 1) * block_bytes, get_write_ptr(cb_act), mcast_bytes);
                cb_push_back(cb_act, kb);
            }
            if (idx + 1 == push_after) {
                push_col0();
            }
            if (idx + 1 < total && idx + 1 == gate_idx) {
                cb_wait_front(cb_wgt, w_tiles);  // the gate: this core's W slice is resident
                read_block(idx + 1);
            }
        }
    } else {
        auto pipe = mc_a.receiver(noc);
        for (uint32_t idx = 0; idx < total; ++idx) {
            {
                MaybeDeviceZoneScope("mm-a-feed");
                cb_reserve_back(cb_act, kb);
                pipe.receive();
                cb_push_back(cb_act, kb);
            }
            if (idx + 1 == push_after) {
                push_col0();
            }
        }
    }
    // Own block (step steps-1): no push. Compute adds the landed 3-chip sum to this core's partial; write the nw summed
    // tiles straight to the outputs, split by column (output tile row = this core's block row).
    {
        MaybeDeviceZoneScope("mm-write-out");
        const auto lo = TensorAccessor(lo_args, lo_addr, part_page);
        const auto hi = TensorAccessor(hi_args, hi_addr, part_page);
        cb_wait_front(cb_out, nw);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < nw; ++j) {
            const uint32_t col = col0 + j;
            const uint64_t dst =
                col < split_t ? lo.get_noc_addr(row * split_t + col) : hi.get_noc_addr(row * hi_w + col - split_t);
#ifndef MRS_ABL_NO_OUT
            noc_async_write(src + j * part_page, dst, part_page);
#else
            (void)dst;
#endif
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, nw);
    }
    noc_async_atomic_barrier();
}
#endif
