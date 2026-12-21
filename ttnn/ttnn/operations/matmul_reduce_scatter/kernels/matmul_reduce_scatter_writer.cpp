// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — BRISC (NoC1). Two roles, chosen by define:
//
// MRS_MATMUL (matmul core of half h, grid row i, column group g; n_c valid columns of NW):
//   1. the zero tile (cb_zero) for compute's fp32 arrival add (DEST += arrival + 0);
//   2. the weight feed: W[:, col0 .. col0 + n_c) in K-blocks of kbw rows into the resident cb_w ([k][NW] layout),
//      the half-column's cores taking turns as the multicast sender (kernel_lib mcast, rotating senders);
//   3. per step t (transport order): t >= 1: once my port says step t's arrival landed in my cb_arrival slot t-1,
//      push it to compute; t < G-1: hand the finished bf16 piece (cb_stage) to my port: write it into my slot
//      (t mod 2) of the port's gather buffer and raise the slot's flag to t+1 (the port's base address comes by
//      handshake, which also says the port has cleared the flags); t = G-1: write the final tiles to lo / hi.
//
// MRS_PORT (port of direction d, link l): the fabric sender. Clears its cores' flags and hands them the gather base,
//   opens its fabric connection, fences with the peer (one ready each way per call), then for steps 0 .. G-2 sends
//   the step's pieces as a host-cut table of full packets (up to the fabric's max payload): the gather buffer is
//   slot-major, so a packet is one contiguous run over one or more cores' pieces, landing in each core's cb_arrival
//   slot t on the next chip as a scatter write; every inc_every-th packet and the step's last fuse an increment of
//   that chip's port arrival counter. A core's gather slot is handed back (credit) once its whole piece has left L1
//   and the slot is needed again.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "mrs_zones.hpp"

#ifdef MRS_MATMUL
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(1);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(2);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t Kt = get_compile_time_arg_val(5);
    constexpr uint32_t kbw = get_compile_time_arg_val(6);    // W K-block (rows of K per multicast round)
    constexpr uint32_t NW = get_compile_time_arg_val(7);     // compute width (tiles); a slot holds NW tiles
    constexpr uint32_t steps = get_compile_time_arg_val(8);  // G
    constexpr uint32_t w_page = get_compile_time_arg_val(9);
    constexpr uint32_t o_page = get_compile_time_arg_val(10);
    constexpr uint32_t Nt = get_compile_time_arg_val(11);    // W row length in tiles
    constexpr uint32_t lo_w = get_compile_time_arg_val(12);  // lo output width in tiles (split_width / 32)
    constexpr uint32_t hi_w = get_compile_time_arg_val(13);  // hi output width in tiles
    constexpr uint32_t sem_base_id = get_compile_time_arg_val(14);
    constexpr uint32_t sem_arrival_id = get_compile_time_arg_val(15);
    constexpr uint32_t sem_credit_id = get_compile_time_arg_val(16);
    constexpr uint32_t w_ahead = get_compile_time_arg_val(17);  // rounds a W sender starts its reads early
    constexpr auto w_args = TensorAccessorArgs<18>();
    constexpr auto lo_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto hi_args = TensorAccessorArgs<lo_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("w_ct_offset"),
        get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t nkbw = Kt / kbw;
    constexpr uint32_t w_block_tiles = kbw * NW;

    size_t a = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t lo_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hi_addr = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);  // first global output / W column of my group
    const uint32_t n_c = get_arg_val<uint32_t>(a++);   // valid columns (<= NW)
    const uint32_t port_x = get_arg_val<uint32_t>(a++);
    const uint32_t port_y = get_arg_val<uint32_t>(a++);
    const uint32_t region_off = get_arg_val<uint32_t>(a++);  // my piece in slot 0 of the port's gather buffer (bytes)
    const uint32_t flag_off = get_arg_val<uint32_t>(a++);    // my 2 flag words there (bytes)
    const uint32_t out_row = get_arg_val<uint32_t>(a++);     // my tile row of the owned block
    const uint32_t slot_stride = get_arg_val<uint32_t>(a++); // bytes per slot of the port's slot-major gather buffer
    const uint32_t w_delay = get_arg_val<uint32_t>(a++);     // cycles my half column's W feed starts late (its wave)
    const auto w = TensorAccessor(w_args, w_addr, w_page);
    const auto lo = TensorAccessor(lo_args, lo_addr, o_page);
    const auto hi = TensorAccessor(hi_args, hi_addr, o_page);

    // 1. zero tile, from this core's zeros region
    {
        cb_reserve_back(cb_zero, 1);
        const uint32_t wp = get_write_ptr(cb_zero);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t off = 0; off < o_page; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, wp + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        cb_push_back(cb_zero, 1);
    }

    // 2a. The W feed of my half column starts `w_delay` cycles late: its wave in its port's send order x the stagger,
    //     so the DRAM serves the groups the ports send first and step-0 pieces finish in send order (Perf 1).
    if (w_delay != 0) {
        riscv_wait(w_delay);
    }

    // 2. weight feed: resident, every K-block multicast down the half-column once. The whole of cb_w is reserved up
    //    front, so a core reads its round's W into its final slot while earlier rounds go by: rounds cost their
    //    multicast, not DRAM latency + multicast.
    {
        MaybeDeviceZoneScope("mrs_feed_w");
        Noc noc;
        CircularBuffer w_buf(cb_w);
        auto sender = mc.sender(noc);
        auto receiver = mc.receiver(noc);
        w_buf.reserve_back(nkbw * w_block_tiles);
        const uint32_t w_base = w_buf.get_write_ptr();
        auto read_round = [&](uint32_t j) {
            const uint32_t dst = w_base + j * w_block_tiles * w_page;
            for (uint32_t kk = 0; kk < kbw; ++kk) {
                const uint32_t page0 = (j * kbw + kk) * Nt + col0;
                for (uint32_t q = 0; q < n_c; ++q) {
                    noc_async_read(w.get_noc_addr(page0 + q), dst + (kk * NW + q) * w_page, w_page);
                }
            }
        };
        // Issue my rounds' reads `w_ahead` rounds early (not all at once: the DRAM then serves the K-blocks roughly
        // in round order, and the step-0 matmul can follow the feed instead of waiting for the last read).
        uint32_t issued = 0;  // rounds below this were checked
        for (uint32_t j = 0; j < nkbw; ++j) {
            const uint32_t horizon = j + w_ahead < nkbw ? j + w_ahead : nkbw - 1;
            for (; issued <= horizon; ++issued) {
                if (mc.should_send(issued)) {
                    read_round(issued);
                }
            }
            const uint32_t dst = w_base + j * w_block_tiles * w_page;
            if (mc.should_send(j)) {
                noc_async_read_barrier();
                sender.send(dst, dst, w_block_tiles * w_page);
            } else {
                receiver.receive(j);
            }
            w_buf.push_back(w_block_tiles);
        }
    }

    // 3. hand-offs: the port's gather base (also: its flags are clear)
    volatile tt_l1_ptr uint32_t* base_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_base_id));
    volatile tt_l1_ptr uint32_t* arrival_sem =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_arrival_id));
    volatile tt_l1_ptr uint32_t* credit_sem =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_credit_id));
    MaybeDeviceZoneScope("mrs_handoffs");
    noc_semaphore_wait_min(base_sem, 1);
    const uint32_t gather_base = *base_sem;
    const uint32_t piece_bytes = n_c * o_page;

    for (uint32_t t = 0; t < steps; ++t) {
        if (t >= 1) {
            noc_semaphore_wait_min(arrival_sem, t);  // landed by the upstream chip's router in slot t-1
            cb_reserve_back(cb_arrival, NW);
            cb_push_back(cb_arrival, NW);
        }
        if (t + 1 < steps) {
            const uint32_t slot = t & 1;
            cb_wait_front(cb_stage, NW);
            if (t >= 2) {
                noc_semaphore_wait_min(credit_sem, t - 1);  // the port sent step t-2 out of this slot
            }
            noc_async_write(
                get_read_ptr(cb_stage), get_noc_addr(port_x, port_y, gather_base + region_off + slot * slot_stride),
                piece_bytes);
            noc_async_write_barrier();
            noc_inline_dw_write(get_noc_addr(port_x, port_y, gather_base + flag_off + 4 * slot), t + 1);
            cb_pop_front(cb_stage, NW);
        } else {
            cb_wait_front(cb_out, NW);
            const uint32_t rp = get_read_ptr(cb_out);
            for (uint32_t q = 0; q < n_c; ++q) {
                const uint32_t col = col0 + q;
                const uint64_t dst = col < lo_w ? lo.get_noc_addr(out_row * lo_w + col)
                                                : hi.get_noc_addr(out_row * hi_w + (col - lo_w));
                noc_async_write(rp + q * o_page, dst, o_page);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, NW);
        }
    }
    noc_async_write_barrier();
}
#endif

#ifdef MRS_PORT
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace tt::tt_fabric;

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

// The packet table: the router pays per packet (~0.2 us each on this ring), so each step's stream of pieces is cut
// into full packets on the host (Perf 1: 30 / 25 one-core packets per step -> 16 / 14, -7.7 us). Raw fabric API: no
// kernel_lib helper covers a 2D-routed scatter-write sender (op_design.md, API Mapping "send").
void kernel_main() {
    constexpr uint32_t steps = get_compile_time_arg_val(0);
    constexpr uint32_t NW = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gather = get_compile_time_arg_val(3);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(4);
    constexpr uint32_t ring = get_compile_time_arg_val(5);  // packet headers in flight (<= 12 per RISC)
    constexpr uint32_t sem_base_id = get_compile_time_arg_val(6);
    constexpr uint32_t sem_credit_id = get_compile_time_arg_val(7);
    constexpr uint32_t CORE_WORDS = 4;  // per core: noc x, noc y, n_c, flag offset

    size_t a = 0;
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);   // global semaphore (same address on every chip)
    const uint32_t arrive_addr = get_arg_val<uint32_t>(a++);  // global semaphore: the downstream port's counter
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);      // peer port that sends to my chip (ready target)
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint32_t recv_x = get_arg_val<uint32_t>(a++);  // downstream port that counts my packets
    const uint32_t recv_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t n = get_arg_val<uint32_t>(a++);            // my cores, in stream order
    const uint32_t n_pkts = get_arg_val<uint32_t>(a++);       // packets per step
    const uint32_t slot_stride = get_arg_val<uint32_t>(a++);  // bytes per gather slot (every core's piece)
    const uint32_t cores_idx = a;
    a += CORE_WORDS * n;
    // packets: head word (chunks | inc << 4 | tiles << 8 | first stream tile << 16), then per chunk
    // (core j | tile offset in its piece << 8 | tiles << 16)
    const uint32_t pkts_idx = a;
    for (uint32_t k = 0; k < n_pkts; ++k) {
        a += 1 + (get_arg_val<uint32_t>(a) & 0xF);
    }

    const uint32_t gather_base = get_write_ptr(cb_gather);
    const uint32_t land_base = get_write_ptr(cb_arrival);  // same address on every core of every chip
    const uint32_t base_sem_addr = get_semaphore(sem_base_id);
    const uint32_t credit_sem_addr = get_semaphore(sem_credit_id);
    auto core_arg = [&](uint32_t j, uint32_t w) { return get_arg_val<uint32_t>(cores_idx + CORE_WORDS * j + w); };

    // Clear my cores' flags, then hand each core the gather base: no core writes a flag before it has the base.
    for (uint32_t j = 0; j < n; ++j) {
        volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_base + core_arg(j, 3));
        flags[0] = 0;
        flags[1] = 0;
    }
    for (uint32_t j = 0; j < n; ++j) {
        noc_inline_dw_write(get_noc_addr(core_arg(j, 0), core_arg(j, 1), base_sem_addr), gather_base);
    }

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[ring];
    for (uint32_t h = 0; h < ring; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();

    // Fence between calls: this program running means my chip finished everything before it, so the peer that
    // writes into my chip may start; send nothing until my own downstream peer has said the same.
    {
        MaybeDeviceZoneScope("mrs_port_fence");
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    const uint64_t arrival_noc = get_noc_addr(recv_x, recv_y, arrive_addr);
    uint32_t h = 0, unflushed = 0;
    MaybeDeviceZoneScope("mrs_port_send");
    for (uint32_t t = 0; t + 1 < steps; ++t) {
        const uint32_t slot = t & 1;
        const bool credit = t + 2 <= steps - 2;  // this slot is written again at step t + 2
        const uint32_t slot_base = gather_base + slot * slot_stride;
        const uint32_t land_t = land_base + t * NW * tile_bytes;
        uint32_t waited = 0;  // cores whose flag for this step was seen
        uint32_t done = 0;    // cores whose whole piece is in an issued packet
        uint32_t jc = 0;      // cores credited
        uint32_t p = pkts_idx;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t head = get_arg_val<uint32_t>(p++);
            const uint32_t nch = head & 0xF;
            const bool inc = (head >> 4) & 1;
            const uint32_t bytes = ((head >> 8) & 0xFF) * tile_bytes;
            const uint32_t src = slot_base + (head >> 16) * tile_bytes;
            uint64_t addrs[NOC_SCATTER_WRITE_MAX_CHUNKS];
            uint16_t sizes[NOC_SCATTER_WRITE_MAX_CHUNKS];
            for (uint32_t c = 0; c < nch; ++c) {
                const uint32_t wd = get_arg_val<uint32_t>(p++);
                const uint32_t j = wd & 0xFF, toff = (wd >> 8) & 0xFF, nt = wd >> 16;
                for (; waited <= j; ++waited) {  // the cores of the stream up to j have flagged this step's piece
                    volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        gather_base + core_arg(waited, 3) + 4 * slot);
                    noc_semaphore_wait_min(flag, t + 1);
                }
                addrs[c] = get_noc_addr(core_arg(j, 0), core_arg(j, 1), land_t + toff * tile_bytes);
                sizes[c] = static_cast<uint16_t>(nt * tile_bytes);
                if (toff + nt == core_arg(j, 2)) {
                    done = j + 1;
                }
            }
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
            h = (h + 1 == ring) ? 0 : h + 1;
            if (inc) {
                if (nch == 1) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{addrs[0], arrival_noc, 1, true}, bytes);
                } else {
                    hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                        NocUnicastScatterAtomicIncFusedCommandHeader({addrs[0], addrs[1]}, arrival_noc, {sizes[0]}, 1, true),
                        bytes);
                }
            } else {
                if (nch == 1) {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{addrs[0]}, bytes);
                } else {
                    hdr->to_noc_unicast_scatter_write(
                        NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(nch)), bytes);
                }
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
            if (++unflushed == ring || k + 1 == n_pkts) {
                noc_async_writes_flushed();  // payloads and headers have left L1
                unflushed = 0;
                if (credit) {
                    for (; jc < done; ++jc) {
                        noc_semaphore_inc(get_noc_addr(core_arg(jc, 0), core_arg(jc, 1), credit_sem_addr), 1);
                    }
                }
            }
        }
    }
    conn.close();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
#endif
