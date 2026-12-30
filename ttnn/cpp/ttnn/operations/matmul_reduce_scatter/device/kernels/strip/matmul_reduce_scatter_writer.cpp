// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer (RISCV_0, NoC1). Two roles, selected by the MRS_PORT define.
//
// Matmul core (grid row i, grid column j):
//   load_w_block  per round: the round's W column (Kt x COL_UNIT tiles, bf8_b, consumed in K blocks of KB). Two cores
//                 of the column (staggered: rows j and j + rows / 2, mod rows) each read half of its K positions from
//                 DRAM and multicast it down the column (kernel_lib Mcast, fixed senders; the first channel with a
//                 handshake: cb_weight_block slots are reused; the second follows the first half). A column is one
//                 DRAM bank (pages k Nt + n), read one page per tile; the second sender reads on NoC0 once its A band
//                 is resident; round r + 1 is read while round r is multicast; rounds >= 2 wait for the band.
//                 Column unit r*MM_COLS + j of the transport list -> (step t, half column c, direction d) -> global
//                 column of block (s - sign_d (1 + t)) mod G.
//
// Port core (direction d, link l), chip s:
//   ready_fence   one header-only increment to the port that writes into this chip over my link (port (-d, l) of chip
//                 s + d), then wait for mine (the next chip has started this call) before the first data packet.
//   send_strip    steps 0 .. G-2: each 20-tile strip as packets of `packet_tiles` into the downstream chip's landing
//                 (same address on every chip); the last packet of every `inc_every`-th strip (and of the last
//                 strip) is a fused write + increment of the downstream port's arrival counter. L1 landing
//                 (MRS_L1_LAND): strip gs of a stream goes to slot gs of the downstream core's
//                 cb_landed_strip; DRAM landing: to the stream's landing pages.
//   (the own block, step G-1, is the downstream final cores' work: the sender counts its strips on their counters,
//   per packet with the L1 landing)
// Final core (direction d, link l) — MRS_FINAL:
//   store_strip   step G-1 (own block): the 20 summed tiles into the output (rows of my link, column of the unit).
//                 Each tile is stored as soon as compute has pushed it (compute pushes per DEST window), so the store
//                 follows the add instead of waiting for the whole strip.
// The rearm of the arrival counters and progress flags is the reader's (after its last wait), on both core kinds.
//
// Raw fabric sender (WorkerToFabricEdmSender, packet headers) copied from ttnn/ttnn/operations/examples/
// fabric_reduce_scatter (_PORT_SENDER): kernel_lib/ccl has no sender with this landing layout and fused increments
// every N strips; the Mcast helper covers on-chip multicast only.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_args.hpp"

namespace mrs_args = matmul_reduce_scatter;
#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#else
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#endif

// Stage zones: opt-in (MRS_STAGE_ZONES=1 in the host environment adds the define). Always on, the per-round and
// per-strip zones overflow the device profiler's buffer and the whole-op measurement loses programs.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

#ifndef MRS_PORT

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_weight_block = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t Nt = get_compile_time_arg_val(3);
    constexpr uint32_t Ht = get_compile_time_arg_val(4);
    constexpr uint32_t Bt = get_compile_time_arg_val(5);
    constexpr uint32_t G = get_compile_time_arg_val(6);
    constexpr uint32_t mm_cols = get_compile_time_arg_val(7);
    constexpr uint32_t num_banks = get_compile_time_arg_val(8);
    constexpr uint32_t w_half = get_compile_time_arg_val(9);    // K positions of the first W sender (Kt: one sender)
    constexpr uint32_t w_depth = get_compile_time_arg_val(10);  // rounds cb_weight_block holds
    constexpr uint32_t cb_act_band = get_compile_time_arg_val(11);  // this core's A band ...
    constexpr uint32_t band_tiles = get_compile_time_arg_val(12);   // ... is resident once this many tiles were pushed
    constexpr auto w_args = TensorAccessorArgs<13>();
    // Same K permutation as the A band (reader): inside each K block, bank run s (KB / B tiles, +1 for s < KB % B)
    // lands at position prefix(s) + q and holds k = s + B q.
    constexpr uint32_t run_full = KB / num_banks;
    constexpr uint32_t run_rem = KB % num_banks;
    static_assert(Kt % KB == 0, "K blocks tile K");
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("wgt_ct_offset"), get_named_compile_time_arg_val("wgt_rt_offset")>();
#ifdef MRS_W_SPLIT
    constexpr auto mc2 =
        McastArgs<get_named_compile_time_arg_val("wgt2_ct_offset"), get_named_compile_time_arg_val("wgt2_rt_offset")>();
#endif
    const uint32_t w_addr = get_common_arg_val<uint32_t>(mrs_args::strip_mm_writer_common::W_ADDR);
    const uint32_t s = get_common_arg_val<uint32_t>(mrs_args::strip_mm_writer_common::S);  // my position on the ring
    const uint32_t col_word = get_arg_val<uint32_t>(mrs_args::strip_mm_writer_rt::COL);
    const uint32_t col_j = col_word & 0xFFFF;
    const uint32_t rounds = col_word >> 16;

    const uint32_t w_tile_bytes = get_tile_size(cb_weight_block);
    const uint32_t slot_bytes = Kt * w_tile_bytes;
    const auto wgt = TensorAccessor(w_args, w_addr, w_tile_bytes);
    Noc noc;
    // Every push is one round (Kt tiles) and the CB holds exactly w_depth rounds: round r's slot is fixed.
    const uint32_t slot0 = get_write_ptr(cb_weight_block);
    auto slot = [&](uint32_t r) { return slot0 + (r % w_depth) * slot_bytes; };
    auto band_resident = [&]() -> bool {
        return static_cast<uint16_t>(get_cb_tiles_received_ptr(cb_act_band)[0]) >= band_tiles;
    };

    auto column_of = [&](uint32_t r) {
        const uint32_t idx = r * mm_cols + col_j;
        const uint32_t t = idx / (2 * Ht);
        const uint32_t rem = idx - t * 2 * Ht;
        const uint32_t c = rem >> 1;
        const uint32_t d = rem & 1;
        // East half (d = 0) of block (s - 1 - t), West half (d = 1) of block (s + 1 + t), mod G. The East half walks
        // its columns left to right, the West half right to left: output column c and Bt - 1 - c sit in different
        // DRAM banks (Bt is a multiple of the bank count), so the two halves' reads and stores never share a bank.
        const uint32_t blk = d == 0 ? (s + 2 * G - 1 - t) % G : (s + 1 + t) % G;
        return blk * Bt + (d == 0 ? c : Bt - 1 - c);
    };

    // Read K positions [p0, p1) of column n into the slot at l1 (position p at l1 + p * tile) on NoC rnoc, tagged with
    // transaction id 1 (dynamic NoC mode: a plain barrier would also wait for the other RISC's reads on that NoC).
    // One TensorAccessor page read per tile. A raw stateful strided read of the column's one bank (Perf 2) measured
    // flat against it in the op (33.76 / 38.15 vs 33.94 / 37.59 us, fastest / slowest): not kept.
    auto read_column = [&](uint32_t n, uint32_t l1, uint32_t p0, uint32_t p1, uint8_t rnoc) {
        noc_async_read_set_trid(1, rnoc);
#ifdef ABL_NO_W_READ
        return;
#endif
        for (uint32_t pos = p0; pos < p1; ++pos) {
            const uint32_t kl = pos % KB;
            uint32_t k = pos;
            if constexpr (run_full > 0) {
                constexpr uint32_t big = run_rem * (run_full + 1);  // positions of the longer runs s < KB % B
                const uint32_t sr = kl < big ? kl / (run_full + 1) : run_rem + (kl - big) / run_full;
                const uint32_t q = kl < big ? kl % (run_full + 1) : (kl - big) % run_full;
                k = pos - kl + sr + num_banks * q;
            }
            noc_async_read_page(k * Nt + n, wgt, l1 + pos * w_tile_bytes, 0, rnoc);
        }
    };

    const bool send1 = mc.can_send();
#ifdef MRS_W_SPLIT
    const bool send2 = mc2.can_send();
#else
    constexpr bool send2 = false;
#endif

    if (send1 || send2) {
        // One or two W senders per grid column: the first reads and multicasts K positions [0, w_half) on NoC1; the
        // second (rows / 2 further down, never an A row sender) reads [w_half, Kt) and multicasts it on its own channel
        // once the first half landed on it. Its reads go on NoC0 once this core's A band is resident (the band's
        // reads and row multicasts are on NoC0; NoC1 alone carries ~200 GB/s of DRAM read responses per chip, NoC0
        // ~290), on NoC1 before. Rounds >= 2 are read only after the band is resident: the band's DRAM reads first.
        const uint32_t p0 = send1 ? 0 : w_half;
        const uint32_t p1 = send1 ? w_half : Kt;
        uint8_t pending_noc = 1;
        auto issue = [&](uint32_t q) {
            if (q >= 2) {
                while (!band_resident()) {
                }
            }
            pending_noc = (!send1 && band_resident()) ? 0 : 1;
            read_column(column_of(q), slot(q), p0, p1, pending_noc);
        };
        // Pipeline: round r is multicast without waiting for its source to be read out (CallerManaged), round r + 1
        // is read meanwhile; the writes are flushed before the next multicast, so a slot is refilled only after the
        // multicast out of it (w_depth >= 2 rounds earlier) read its source.
        auto run_sender = [&](auto& sender, auto&& before_send, auto&& after_send) {
            cb_reserve_back(cb_weight_block, Kt);
            issue(0);
            for (uint32_t r = 0; r < rounds; ++r) {
                MaybeDeviceZoneScope("MM-WR-W-SEND");
                const uint32_t pushed = before_send();  // tiles of slot r pushed before my send (second sender)
                noc_async_read_barrier_with_trid(1, pending_noc);
                const uint32_t src = slot(r) + p0 * w_tile_bytes;
#ifdef ABL_NO_W_MCAST
                const uint32_t bytes = 32;
#else
                const uint32_t bytes = (p1 - p0) * w_tile_bytes;
#endif
                noc_async_writes_flushed();
                sender.template send<SourceL1Guard::CallerManaged>(src, src, bytes);
                if (r + 1 < rounds) {
                    cb_reserve_back(cb_weight_block, 2 * Kt - pushed);  // the rest of slot r and slot r + 1
                    issue(r + 1);
                }
                after_send();
            }
            noc_async_write_barrier();
            noc_async_read_set_trid(0, 0);
            noc_async_read_set_trid(0, 1);
        };
        if (send1) {
            auto sender = mc.sender(noc);
#ifdef MRS_W_SPLIT
            auto receiver2 = mc2.receiver(noc);
            run_sender(
                sender,
                [] { return 0u; },
                [&] {
                    cb_push_back(cb_weight_block, w_half);
                    receiver2.receive();
                    cb_push_back(cb_weight_block, Kt - w_half);
                });
#else
            run_sender(sender, [] { return 0u; }, [&] { cb_push_back(cb_weight_block, Kt); });
#endif
        }
#ifdef MRS_W_SPLIT
        else {
            // Ack the first sender's round r (my slot r is reserved) before waiting on my own reads; my multicast
            // follows its half (no handshake on this channel: every core of the column acked round r's slot to the
            // first sender, and acks round r + 1 only after it consumed this round's flag).
            auto receiver1 = mc.receiver(noc);
            auto sender2 = mc2.sender(noc);
            run_sender(
                sender2,
                [&] {
                    receiver1.receive();
                    cb_push_back(cb_weight_block, w_half);
                    return w_half;
                },
                [&] { cb_push_back(cb_weight_block, Kt - w_half); });
        }
#endif
    } else {
        auto receiver = mc.receiver(noc);
#ifdef MRS_W_SPLIT
        auto receiver2 = mc2.receiver(noc);
#endif
        for (uint32_t r = 0; r < rounds; ++r) {
            MaybeDeviceZoneScope("MM-WR-W-RECV");
            cb_reserve_back(cb_weight_block, Kt);
            receiver.receive();
#ifdef MRS_W_SPLIT
            cb_push_back(cb_weight_block, w_half);
            receiver2.receive();
            cb_push_back(cb_weight_block, Kt - w_half);
#else
            cb_push_back(cb_weight_block, Kt);
#endif
        }
    }
    (void)send2;
}
#else  // MRS_PORT

#ifndef MRS_FINAL

using namespace tt::tt_fabric;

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

void kernel_main() {
    constexpr uint32_t cb_pass_strip = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sum_strip = get_compile_time_arg_val(1);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t Ht = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t packets_per_strip = get_compile_time_arg_val(5);
    constexpr uint32_t packet_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t inc_every = get_compile_time_arg_val(7);
    constexpr uint32_t land_page_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t num_flags = get_compile_time_arg_val(9);
    constexpr uint32_t num_links = get_compile_time_arg_val(10);
    constexpr uint32_t strips_per_step = Ht / num_links;
    constexpr uint32_t sent_strips = (G - 1) * strips_per_step;  // strips this port sends per call
    constexpr uint32_t relay_strips =
        (G - 2) * strips_per_step;  // ... the downstream port relays (the rest: its final)
    constexpr uint32_t num_headers = packets_per_strip;
    (void)num_flags;

    size_t a = 0;
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t land_base = get_arg_val<uint32_t>(a++);
    const uint32_t down_x = get_arg_val<uint32_t>(a++);  // downstream port (d, l): its arrival counter
    const uint32_t down_y = get_arg_val<uint32_t>(a++);
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);  // downstream port (-d, l): writes into this chip
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint32_t fin_x = get_arg_val<uint32_t>(a++);  // downstream final core (d, l): the own-block strips
    const uint32_t fin_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));

    const uint32_t tile_bytes = get_tile_size(cb_sum_strip);
#ifndef MRS_L1_LAND
    constexpr auto land_args = TensorAccessorArgs<11>();
    const uint32_t landing_addr = get_common_arg_val<uint32_t>(mrs_args::strip_port_writer_common::LANDING_ADDR);
    const auto landing = TensorAccessor(land_args, landing_addr, land_page_bytes);
#else
    const uint32_t strip_bytes = strip_tiles * tile_bytes;
    // cb_landed_strip is the first circular buffer of every port and final core, on every chip: the downstream core's
    // starts where this core's does (this RISC never pushes it, so its write pointer stays at the start).
    const uint32_t landing_addr = get_write_ptr(mrs_args::strip_cb::LANDED_STRIP);
    (void)land_base;
#endif

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
#ifndef ABL_NO_FABRIC
    conn.open();

    // ---- ready_fence ----
    {
        MaybeDeviceZoneScope("PORT-WR-FENCE");
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }
#endif

    // ---- send_strip: steps 0 .. G-2 ----
    const uint64_t down_arrival = get_noc_addr(down_x, down_y, arrival_addr);
    const uint64_t fin_arrival = get_noc_addr(fin_x, fin_y, arrival_addr);
    for (uint32_t g = 0; g < sent_strips; ++g) {
        const uint32_t cb = g < strips_per_step ? cb_pass_strip : cb_sum_strip;
        {
            MaybeDeviceZoneScope("PORT-WR-WAIT-STRIP");
            cb_wait_front(cb, strip_tiles);
        }
        MaybeDeviceZoneScope("PORT-WR-SEND");
        const uint32_t src = get_read_ptr(cb);
        // Two increment streams, each on its own counter: the downstream port's relays, then its final core's strips.
        const bool to_final = g >= relay_strips;
        const uint32_t gs = to_final ? g - relay_strips : g;
        const uint32_t stream_len = to_final ? sent_strips - relay_strips : relay_strips;
        const bool inc_strip = ((gs + 1) % inc_every) == 0 || gs + 1 == stream_len;
        const uint64_t ctr = to_final ? fin_arrival : down_arrival;
#ifdef ABL_NO_FABRIC
        if (false)
#endif
            for (uint32_t q = 0; q < packets_per_strip; ++q) {
                const uint32_t first = q * packet_tiles;
                const uint32_t n = strip_tiles - first < packet_tiles ? strip_tiles - first : packet_tiles;
                const uint32_t bytes = n * tile_bytes;
#ifdef MRS_L1_LAND
                const uint64_t dst = get_noc_addr(
                    to_final ? fin_x : down_x,
                    to_final ? fin_y : down_y,
                    landing_addr + gs * strip_bytes + first * tile_bytes);
#else
            const uint64_t dst = landing.get_noc_addr(land_base + g * packets_per_strip + q, 0, 0);
#endif
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[q];
#ifdef MRS_L1_LAND
                const bool inc_pkt =
                    to_final || (inc_strip && q + 1 == packets_per_strip);  // own-block stream: per packet
#else
            const bool inc_pkt = inc_strip && q + 1 == packets_per_strip;
#endif
                if (inc_pkt) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, ctr, 1, true}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src + first * tile_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
            }
        noc_async_writes_flushed();  // headers and the strip have left L1
        cb_pop_front(cb, strip_tiles);
    }

    noc_async_write_barrier();
#ifndef ABL_NO_FABRIC
    conn.close();
#endif
    (void)flag_addr;
}

#else  // MRS_FINAL

// Final core (d, l): store_strip for the own block (the reader rearms). No fabric connection.
void kernel_main() {
    constexpr uint32_t cb_sum_strip = get_compile_time_arg_val(0);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Ht = get_compile_time_arg_val(2);
    constexpr uint32_t inc_every = get_compile_time_arg_val(3);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t num_flags = get_compile_time_arg_val(5);
    constexpr uint32_t num_links = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<7>();
    constexpr uint32_t strips_per_step = Ht / num_links;
    (void)inc_every;
    (void)num_flags;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(mrs_args::strip_final_writer_common::OUT_ADDR);
    const uint32_t arrival_addr = get_common_arg_val<uint32_t>(mrs_args::strip_final_writer_common::ARRIVAL_ADDR);
    const uint32_t flag_addr = get_common_arg_val<uint32_t>(mrs_args::strip_final_writer_common::FLAG_ADDR);
    const uint32_t out_row0 = get_arg_val<uint32_t>(mrs_args::strip_final_writer_rt::OUT_ROW0);
    const uint32_t out_col0 = get_arg_val<uint32_t>(mrs_args::strip_final_writer_rt::OUT_COL0);
    // West half: columns right to left
    const uint32_t col_reversed = get_arg_val<uint32_t>(mrs_args::strip_final_writer_rt::COL_REVERSED);
    const uint32_t l = get_arg_val<uint32_t>(mrs_args::strip_final_writer_rt::L);
    const uint32_t tile_bytes = get_tile_size(cb_sum_strip);
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);

    for (uint32_t cc = 0; cc < strips_per_step; ++cc) {
        const uint32_t c = cc * num_links + l;
        {
            MaybeDeviceZoneScope("FIN-WR-WAIT-STRIP");
            cb_wait_front(cb_sum_strip, 1);
        }
        MaybeDeviceZoneScope("FIN-WR-STORE");
        const uint32_t src = get_read_ptr(cb_sum_strip);
        const uint32_t col = col_reversed ? out_col0 - c : out_col0 + c;
        for (uint32_t k = 0; k < strip_tiles; ++k) {
            cb_wait_front(cb_sum_strip, k + 1);  // cumulative: the strip is popped whole below
#ifdef ABL_NO_STORE
            continue;
#endif
            noc_async_write_page((out_row0 + k) * out_row_tiles + col, out, src + k * tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_sum_strip, strip_tiles);
    }
    noc_async_write_barrier();
    (void)arrival_addr;
    (void)flag_addr;
}

#endif  // MRS_FINAL

#endif  // MRS_PORT
