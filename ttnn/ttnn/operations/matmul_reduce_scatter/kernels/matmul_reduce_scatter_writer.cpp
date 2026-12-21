// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer (BRISC, NoC1). Two roles, chosen by the MRS_PORT define:
//
// Matmul core (default), per ring step t = 0 .. G-1:
//   t >= 1: wait until the upstream port's packets for this step landed in cb_arrival (global counter `arrival`
//           reaches pkts t: one fused +1 per packet), then push the slot to compute (the bytes are already there).
//   wait for compute's step block in cb_send;
//   t <  G-1: tell this core's port (SEM_SRC_READY +1), wait until the port has read it (SEM_CONSUMED), pop;
//   t == G-1: the block is final: write its mr x w_c real tiles (+ its strip tiles, block column w_c of rows
//             er0 .. er0+erh-1, to output column ecol) into the output, pop. Output tail (Perf 2,
//             perf_experiments/output_tail_v2, matmul_reduce_scatter_tail.hpp): each row is written as soon as it is
//             packed (the compute packs the last block in two row parts), the rows in nc_rows by the reader (NCRISC,
//             NoC0), the others here. Measured (fastest chip): 1085.7 -> 1071.4 us; the tail after the last compute
//             20.5-22.4 -> 7.4-9.2 us (zones). NoC0 takes one of the final part's four rows: two (odd rows) 1073.4.
//   Finally re-arm the global arrival counter (every increment of this call has landed).
//   Perf 2 (perf_experiments/w_feed_brisc): this RISC also runs the weight feed (the column sender's DRAM reads + the
//   NoC1 column multicast; receivers' reserve / receive / push of cb_w_kwin) with the duties above polled between the
//   W rounds, so the reader (NCRISC, NoC0) carries only the activation feed and the row (A) and column (W) multicast
//   chains no longer serialize on one RISC. Measured (fastest chip): 1127.0 -> 1114.5 us; compute's W waits ~29 us per
//   step -> ~0.4; data movement alone 1090.5 -> 889.1 us.
//
// Port core (MRS_PORT): fabric sender, adapted from fabric_reduce_scatter's / matmul_reduce_scatter_prefill's port
//   sender. Ready fence (one header-only +1 to the downstream port that writes into this chip, then wait for and
//   consume its +1), then per step t = 0 .. G-2 and source core: one packet per block row, written into the same core
//   of the downstream chip at its cb_arrival slot t (same address on every core and chip), fused with +1 on that
//   core's arrival counter. A row is w_c tiles, + 1 on the source core's strip rows (the strip tile follows the
//   row's main tiles), so it stays one packet. Headers rotate over NUM_HEADERS pre-routed headers; flush before
//   reuse and before pop.
//   Raw fabric API: the kernel_lib CCL helper routes 1D by hop count and has no fused per-core-destination write
//   (blackhole-ccl-kernels.md §3; the measured raw sender of fabric_reduce_scatter is the reference).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#ifdef MRS_PORT
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#endif

// Stage zones (permanent): compiled in when the host sets MRS_STAGE_ZONES (env TT_MRS_ZONES=1). Off by default:
// with them every call logs ~10 zones per RISC and the 600-call perf protocol overflows the profiler buffer.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

#ifdef MRS_PORT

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

void kernel_main() {
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(1);
    constexpr uint32_t m_c = get_compile_time_arg_val(2);
    constexpr uint32_t n_c = get_compile_time_arg_val(3);
    constexpr uint32_t steps = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t num_headers = get_compile_time_arg_val(6);
    constexpr uint32_t block = m_c * n_c;
    constexpr uint32_t row_bytes = n_c * tile_bytes;

    const uint32_t arrival_addr = get_arg_val<uint32_t>(0);  // global counter on every matmul core
    const uint32_t ready_addr = get_arg_val<uint32_t>(1);    // global ready counter on every port
    const uint32_t ready_x = get_arg_val<uint32_t>(2);
    const uint32_t ready_y = get_arg_val<uint32_t>(3);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(4));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(5));
    const uint32_t n_src = get_arg_val<uint32_t>(6);
    constexpr uint32_t words_idx = 7;
    size_t arg = words_idx + 2 * n_src;  // fabric connection args follow (two words per source core)

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();

    {
        MaybeDeviceZoneScope("PS-FENCE");
        // ready fence: the downstream chip has started this call before anything lands in its L1
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    const uint32_t arrival_base = get_write_ptr(cb_arrival);  // cb_arrival of every core of every chip sits here
    uint32_t h = 0;
    for (uint32_t t = 0; t + 1 < steps; ++t) {
        MaybeDeviceZoneScope("PS-STEP");
        const uint32_t slot = arrival_base + t * block * tile_bytes;
        for (uint32_t i = 0; i < n_src; ++i) {
            const uint32_t word = get_arg_val<uint32_t>(words_idx + 2 * i);
            const uint32_t x = word & 0xFF, y = (word >> 8) & 0xFF;
            const uint32_t mr = (word >> 16) & 0xFF, wc = word >> 24;
            const uint32_t sword = get_arg_val<uint32_t>(words_idx + 2 * i + 1);
            const uint32_t er0 = sword & 0xFF, er1 = er0 + (sword >> 8);
            const uint64_t ctr = get_noc_addr(x, y, arrival_addr);
            cb_wait_front(cb_port_chunks, block);
            const uint32_t src = get_read_ptr(cb_port_chunks);
            for (uint32_t r = 0; r < mr; ++r) {
                const uint32_t tiles = wc + (r >= er0 && r < er1 ? 1 : 0);
                if (tiles == 0) {
                    continue;
                }
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
#ifdef MRS_ABL_FABRIC
                constexpr uint32_t pkt_bytes_abl = 16;
                const uint32_t pkt_bytes = pkt_bytes_abl;
#else
                const uint32_t pkt_bytes = tiles * tile_bytes;
#endif
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{get_noc_addr(x, y, slot + r * row_bytes), ctr, 1, true},
                    pkt_bytes);
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src + r * row_bytes, pkt_bytes, reinterpret_cast<uint32_t>(hdr));
                if (++h == num_headers) {
                    noc_async_writes_flushed();  // headers are about to be rewritten
                    h = 0;
                }
            }
            noc_async_writes_flushed();  // the sources have left L1
            cb_pop_front(cb_port_chunks, block);
        }
    }
    conn.close();
}

#else

#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "matmul_reduce_scatter_tail.hpp"
using namespace dataflow_kernel_lib;

// One W multicast round; templates so only the role's branch is instantiated (sender and receiver pipes differ).
template <bool SENDS, typename Pipe>
FORCE_INLINE void w_send(Pipe& pipe, uint32_t l1, uint32_t bytes) {
    if constexpr (SENDS) {
#ifdef MRS_ABL_MCAST
        bytes = 16;
#endif
        pipe.send(l1, l1, bytes);  // in place: exclude-source multicast down the grid column
    }
}
template <bool SENDS, typename Pipe>
FORCE_INLINE void w_recv(Pipe& pipe) {
    if constexpr (!SENDS) {
        pipe.receive();
    }
}

// Per-step accounting of the weight feed (Perf 2), summed in cycles over a step and emitted
// once per step as timestamped data (per-K-block zones would exhaust the 250-marker budget):
// WR-RSV-W  waiting for a free cb_w_kwin slot (compute back-pressure; the step bookkeeping is polled meanwhile)
// WR-ISS-W  DRAM read issue (column senders), WR-BAR-W the read barrier (senders)
// WR-MC-W   the multicast round: sender = receivers' ready handshake + multicast; receiver = waiting for the data
// WR-HANDOFF / WR-ARRIVAL  (value = step) the moment the block was handed to the port / the arrival slot was pushed
#if defined(MRS_STAGE_ZONES)
#define MRS_CLK() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
#define MRS_TIMED(acc, stmt)               \
    {                                      \
        const uint32_t mrs_t0_ = MRS_CLK(); \
        stmt;                              \
        acc += MRS_CLK() - mrs_t0_;        \
    }
#define MRS_EMIT(name, value) DeviceTimestampedData(name, static_cast<uint64_t>(value))
#else
#define MRS_TIMED(acc, stmt) stmt
#define MRS_EMIT(name, value)
#endif

void kernel_main() {
    constexpr uint32_t cb_send = get_compile_time_arg_val(0);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(1);
    constexpr uint32_t m_c = get_compile_time_arg_val(2);
    constexpr uint32_t n_c = get_compile_time_arg_val(3);
    constexpr uint32_t steps = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t sem_src_ready = get_compile_time_arg_val(6);
    constexpr uint32_t sem_consumed = get_compile_time_arg_val(7);
    constexpr auto out_args = TensorAccessorArgs<8>();
    constexpr uint32_t block = m_c * n_c;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(1);
    const uint32_t port_x = get_arg_val<uint32_t>(2);
    const uint32_t port_y = get_arg_val<uint32_t>(3);
    const uint32_t m0 = get_arg_val<uint32_t>(4);
    const uint32_t mr = get_arg_val<uint32_t>(5);
    const uint32_t wc = get_arg_val<uint32_t>(6);
    const uint32_t col0 = get_arg_val<uint32_t>(7);
    const uint32_t out_nt = get_arg_val<uint32_t>(8);
    const uint32_t pkts = get_arg_val<uint32_t>(9);  // packets landing per step (one per real row)
    [[maybe_unused]] const uint32_t er0 = get_arg_val<uint32_t>(10);   // strip: first block row
    [[maybe_unused]] const uint32_t erh = get_arg_val<uint32_t>(11);   // strip: real rows (0: none)
    [[maybe_unused]] const uint32_t ecol = get_arg_val<uint32_t>(12);  // strip: output column
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);

    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    volatile tt_l1_ptr uint32_t* consumed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_consumed));
    const uint64_t port_ready = get_noc_addr(port_x, port_y, get_semaphore(sem_src_ready));

    // ---- the weight feed on this RISC (BRISC, NoC1) ----
    // Per K-window round R (= t nkb + b) of the call: the column sender reads W[b kb .. +kb, n0_t ..] (wc main
    // columns + the grid column's strip column at window column wc) from DRAM into its cb_w_kwin slot and multicasts
    // it in place down its grid column (ttnn.Mcast column-major channel "w" on NoC1, handshake); a receiver reserves
    // the slot, receives, pushes. (A sender read-ahead of window R+1 before multicasting R measured flat: +0.3 us.)
    // Step bookkeeping (the writer's duties: hand the finished step block to the port, pop it once the port consumed
    // it, push each arrival slot once its packets landed) is polled after every round and inside every slot wait, so
    // it never blocks the feed and the feed never blocks it. Deadlock freedom: the only waits of this RISC that depend
    // on this core's compute are the W slot waits, and those poll the bookkeeping compute's add needs; the multicast
    // handshake / receive waits depend on other cores' slot waits, which poll too. After the last round nothing else
    // drives the bookkeeping: it is waited out there. Raw part: the polled counters and CB states (no kernel_lib
    // helper polls a semaphore or a CB without blocking).
    constexpr uint32_t WB = out_args.next_compile_time_args_offset();
    constexpr uint32_t W_SENDS = get_compile_time_arg_val(WB + 0);
    constexpr uint32_t cb_w_kwin = get_compile_time_arg_val(WB + 1);
    constexpr uint32_t kb = get_compile_time_arg_val(WB + 2);
    constexpr uint32_t nkb = get_compile_time_arg_val(WB + 3);
    constexpr uint32_t Nt = get_compile_time_arg_val(WB + 4);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(WB + 5);
    constexpr uint32_t W_DEPTH = get_compile_time_arg_val(WB + 6);
    constexpr auto w_args = TensorAccessorArgs<WB + 7>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t w_block = kb * n_c;
    constexpr uint32_t w_bytes = w_block * w_tile_bytes;
    [[maybe_unused]] const uint32_t w_addr = get_arg_val<uint32_t>(13);
    [[maybe_unused]] const uint32_t sw = get_arg_val<uint32_t>(14);      // 1: read the strip column too
    [[maybe_unused]] const uint32_t sdelta = get_arg_val<uint32_t>(15);  // strip column - first main column
    constexpr uint32_t n0_idx = 16;                                      // n0 per step follow
    const uint32_t nc_rows = get_arg_val<uint32_t>(n0_idx + steps);      // final-block rows the reader writes
    [[maybe_unused]] const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
    // nothing is pushed at kernel start and the CB holds W_DEPTH windows: round R sits in slot R mod W_DEPTH
    const uint32_t w_base = get_write_ptr(cb_w_kwin);

    [[maybe_unused]] auto issue_w = [&](uint32_t t, uint32_t b, uint32_t slot) {
#ifndef MRS_ABL_READ
        const uint32_t dst = w_base + slot * w_bytes;
        uint32_t page = b * kb * Nt + get_arg_val<uint32_t>(n0_idx + t);
        for (uint32_t k = 0; k < kb; ++k, page += Nt) {
            for (uint32_t j = 0; j < wc; ++j) {
                noc_async_read(w.get_noc_addr(page + j), dst + (k * n_c + j) * w_tile_bytes, w_tile_bytes);
            }
            if (sw) {
                noc_async_read(w.get_noc_addr(page + sdelta), dst + (k * n_c + wc) * w_tile_bytes, w_tile_bytes);
            }
        }
#endif
    };

    Noc noc;
    auto w_pipe = [&]() {
        if constexpr (W_SENDS) {
            return mc_w.sender(noc);
        } else {
            return mc_w.receiver(noc);
        }
    }();

    constexpr uint32_t NONE = 0xFFFFFFFFu;
    uint32_t awaiting = NONE;   // step whose finished block (cb_send) is still to be handed to the port
    bool pop_pending = false;   // handed off, popped once the port's consumed count reaches pop_step + 1
    uint32_t pop_step = 0;
    uint32_t arrival_next = 1;  // next step whose arrival slot is still to be pushed
    auto poll = [&]() {         // non-blocking step bookkeeping
        invalidate_l1_cache();  // the counters are written by the NoC (a stale count would read as landed)
        if (pop_pending && *consumed >= pop_step + 1) {
            cb_pop_front(cb_send, block);
            pop_pending = false;
        }
        // cb_send holds one block: while the previous one is unpopped its front is that block, not the awaited one
        if (!pop_pending && awaiting != NONE && cb_pages_available_at_front(cb_send, block)) {
            if (pkts > 0) {
                noc_semaphore_inc(port_ready, 1);
                pop_pending = true;
                pop_step = awaiting;
            } else {  // a core with no real tiles (ragged split) is in no port's source list
                cb_pop_front(cb_send, block);
            }
            MRS_EMIT("WR-HANDOFF", awaiting);
            awaiting = NONE;
        }
        // the arrival CB holds all G-1 slots (unique per step): a landed slot can always be pushed
        if (arrival_next < steps && *arrived >= pkts * arrival_next) {
            cb_reserve_back(cb_arrival, block);
            cb_push_back(cb_arrival, block);
            MRS_EMIT("WR-ARRIVAL", arrival_next);
            ++arrival_next;
        }
    };
    auto reserve_w = [&](uint32_t pages) {
        while (!cb_pages_reservable_at_back(cb_w_kwin, pages)) {
            poll();
        }
        cb_reserve_back(cb_w_kwin, pages);
    };

    uint32_t slot = 0;
    for (uint32_t t = 0; t < steps; ++t) {
        {
            MaybeDeviceZoneScope("WR-W-STEP");
            [[maybe_unused]] uint32_t rsv = 0, iss = 0, bar = 0, mcw = 0;
            for (uint32_t b = 0; b < nkb; ++b) {
                const uint32_t nslot = slot + 1 == W_DEPTH ? 0 : slot + 1;
                if constexpr (W_SENDS) {
                    MRS_TIMED(rsv, reserve_w(w_block));
                    MRS_TIMED(iss, issue_w(t, b, slot));
                    MRS_TIMED(bar, noc_async_read_barrier());
                    MRS_TIMED(mcw, w_send<W_SENDS>(w_pipe, w_base + slot * w_bytes, w_bytes));
                    cb_push_back(cb_w_kwin, w_block);
                } else {
                    MRS_TIMED(rsv, reserve_w(w_block));
                    MRS_TIMED(mcw, w_recv<W_SENDS>(w_pipe));
                    cb_push_back(cb_w_kwin, w_block);
                }
                poll();
                slot = nslot;
            }
            MRS_EMIT("WR-RSV-W", rsv);
            MRS_EMIT("WR-ISS-W", iss);
            MRS_EMIT("WR-BAR-W", bar);
            MRS_EMIT("WR-MC-W", mcw);
        }
        if (t + 1 < steps) {
            // block t-1 is normally handed off by now (this RISC's last slot wait needed compute past that add); if
            // not, finish it by polling (never a blocking wait on compute here). Block t is handed off by polling
            // during the next step's rounds.
            while (awaiting != NONE) {
                poll();
            }
            awaiting = t;
        }
    }
    {
        // after the last round nothing else drives the bookkeeping: the last add needs block G-2 handed off and
        // popped and arrival G-1 pushed
        MaybeDeviceZoneScope("WR-WAIT-ARRIVAL");
        while (awaiting != NONE || pop_pending || arrival_next < steps) {
            poll();
        }
    }
    // The final block, streamed: each of this RISC's rows (those not in nc_rows; the reader writes the others over
    // NoC0) is written as soon as its tiles are in cb_send. The compute packs the last block in two parts, so part 1's
    // rows go out while part 2 still runs its trailing K-windows. Deadlock freedom holds: these waits depend only on
    // the compute's last adds, which need the arrival slot pushed and block G-2 popped above, and the trailing windows
    // already fed (every W round of the call is done).
    const TailGeo geo{m0, mr, wc, col0, out_nt, er0, erh, ecol, nc_rows};
    const uint32_t first = tail_first_row(geo, false);
    {
        MaybeDeviceZoneScope("WR-WAIT-BLOCK");  // until this RISC's first row is packed
        if (first < mr) {
            cb_wait_front(cb_send, (first + 1) * n_c);
        }
    }
    {
        MaybeDeviceZoneScope("WR-OUTPUT");
        [[maybe_unused]] uint32_t wait_cyc = 0, iss_cyc = 0;
        // the last step's block starts at the CB front (cb_send holds exactly one block)
        tail_write<n_c>(
            out, get_read_ptr(cb_send), tile_bytes, geo, false, [](uint32_t n) { cb_wait_front(cb_send, n); },
            wait_cyc, iss_cyc);
        {
            MaybeDeviceZoneScope("WR-OUT-BAR");
            noc_async_write_barrier();
        }
        MRS_EMIT("WR-OUT-WAIT", wait_cyc);
        MRS_EMIT("WR-OUT-ISS", iss_cyc);
    }
    cb_wait_front(cb_send, block);  // the whole block packed (the reader's rows too) before the pop
    cb_pop_front(cb_send, block);
    if (pkts > 0) {  // re-arm: every increment of this call has landed (polled to pkts (steps - 1) above)
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - pkts * (steps - 1));
    }
    noc_async_atomic_barrier();
}

#endif
