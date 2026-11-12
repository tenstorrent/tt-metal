// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Coalescing fabric forwarder for the fused distributed norm stats all-gather.
 *
 * Consumers (both must be updated together if the args or bindings below change):
 *   - ttnn::experimental::prim::DitFusedDistributedRmsnormMeshWorkloadFactory
 *   - ttnn::experimental::prim::DitFusedDistributedGroupnormMeshWorkloadFactory
 *
 * The description below is written in terms of the RMSNorm caller (128 B
 * sticks, one forwarder per link); GroupNorm uses the same protocol with its
 * own stick_bytes and one forwarder per exchanged mesh axis. Each GroupNorm
 * forwarder is set up as a lone forwarder (num_forwarders = 1, max_rounds = 1,
 * num_chunks_per_device = 1) and passes the first DRAM page of its axis as
 * forwarder_index, 0 for the first axis and ring_size of the first axis for the
 * second. A check that forwarder_index < num_forwarders, or
 * DIT_NORM_RUNTIME_ROWS on the GroupNorm side (its present counts scale with
 * forwarder_index), would break that.
 *
 * One forwarder core per fabric link (num_forwarders = min(num_links,
 * num_workers)). It owns a contiguous GROUP of worker cores on this chip and
 * holds the fwd+bwd fabric connections for its link. Its job: coalesce the
 * group's tiny 128 B stat "sticks" into one large fabric packet per row-round
 * and ring-multicast it, instead of each worker sending its own tiny 128 B
 * (≈3% utilization) fabric packet.
 *
 * Per row-round r (r in [0, max_rounds)):
 *   1. Wait for present_count(r) arrivals on fwd_arrival_sem — each present
 *      worker NoC-writes its 128 B stick into packet_buf[r%2] + slot*128 B and
 *      increments the sem. (present_count shrinks on the last, remainder round;
 *      the present set is always a contiguous slot prefix [0, present_count).)
 *   2. Ring-multicast packet_buf[r%2][0 : present_count(r)*128 B] to the DRAM
 *      scratch page (my_device, forwarder, r) on every chip (local write + fwd
 *      + bwd fabric), fusing an atomic_inc on every PEER forwarder's
 *      out_ready_sem (flush=true: payload committed before the inc is seen).
 *   3. Wait out_ready_sem >= cumulative (ring_size-1) incs for this round —
 *      i.e. all peer forwarders' packets have landed in THIS chip's DRAM.
 *   4. On-chip: increment each group worker's go-sem so they read their
 *      gathered sticks from DRAM and run POST for row r.
 *
 * Symmetric across devices (TP shards features, so every chip has identical
 * num_tile_rows / partition), so the per-round present set + inc counts match
 * on both ends — no deadlock, no orphaned waits. Remote packets land in DRAM
 * (workers read them), so the forwarder holds only its outbound packet_buf.
 *
 * DIT_NORM_RUNTIME_ROWS (RMSNorm caller): the live tile-row count is the common arg num_tile_rows and
 * the round count, pages per device and per-round present counts are derived from it on device
 * (runtime_length.hpp) with num_workers and workers_per_forwarder.
 * Without the define the host supplies max_rounds / num_chunks_per_device and present_count[r].
 *
 * DIT_NORM_FABRIC_RUNTIME_ARGS (RMSNorm caller): the fabric connections are the runtime array fabric_connections, whose
 * values may differ per chip, so one program serves every chip. Without the define they are fabric bindings.
 */

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/global_semaphore.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "api/debug/kernel_profiler.hpp"
#ifdef DIT_NORM_RUNTIME_ROWS
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#endif

// ---------- compile-time args ----------
// The same on every chip: what differs per chip (its device index and fabric routes) is in common runtime args, so
// every chip compiles the same binary (except where a line end binds only one fabric side: see
// DIT_NORM_FABRIC_RUNTIME_ARGS).
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t num_forwarders = get_arg(args::num_forwarders);
constexpr uint32_t stick_bytes = get_arg(args::stick_bytes);    // 128 (32 fp32)
constexpr uint32_t packet_bytes = get_arg(args::packet_bytes);  // one of the two packet buffers
#ifdef DIT_NORM_RUNTIME_ROWS
constexpr uint32_t num_workers = get_arg(args::num_workers);
constexpr uint32_t workers_per_forwarder = get_arg(args::workers_per_forwarder);
#else
constexpr uint32_t max_rounds = get_arg(args::max_rounds);                        // ceil(num_tile_rows / num_workers)
constexpr uint32_t num_chunks_per_device = get_arg(args::num_chunks_per_device);  // = num_forwarders * max_rounds
#endif

// A line-multicast route from the six words ttnn::ccl::get_forward_backward_line_mcast_configuration writes.
template <typename RouteArgs>
inline ccl_routing_utils::line_multicast_route_info_t line_multicast_route_from_args(const RouteArgs& route_args) {
    ccl_routing_utils::line_multicast_route_info_t route{};
    route.dst_mesh_id = static_cast<uint16_t>(route_args[0]);
    route.dst_chip_id = static_cast<uint16_t>(route_args[1]);
    route.e_num_hops = static_cast<uint16_t>(route_args[2]);
    route.w_num_hops = static_cast<uint16_t>(route_args[3]);
    route.n_num_hops = static_cast<uint16_t>(route_args[4]);
    route.s_num_hops = static_cast<uint16_t>(route_args[5]);
    return route;
}

// Builds the fwd+bwd connections of this forwarder's link and starts opening them; a line end has only one side.
inline FabricConnectionManager start_fabric_connection() {
    constexpr auto mode = FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY;
#ifdef DIT_NORM_FABRIC_RUNTIME_ARGS
    // Per side: whether it is connected and, if so, the Ethernet channel and the teardown and cursor semaphore ids. The
    // host does not know this program's semaphore ids: fill them in.
    size_t arg_index = args::fabric_connections.byte_offset / sizeof(uint32_t);
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_addr(arg_index));
    const uint32_t semaphores[2][2] = {
        {sem::forward_teardown.id, sem::forward_cursor.id}, {sem::backward_teardown.id, sem::backward_cursor.id}};
    for (const auto& [teardown, cursor] : semaphores) {
        if (*words++ != 0) {
            words[1] = teardown;
            words[2] = cursor;
            words += 3;
        }
    }
    return FabricConnectionManager::build_from_args<mode>(arg_index);
#else
    return FabricConnectionManager::build_from_optional_bindings<mode>(
        fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">());
#endif
}

void kernel_main() {
    const uint32_t forwarder_index = get_arg(args::forwarder_index);  // which link/group on this chip
    const uint32_t group_size = get_arg(args::group_size);            // workers in this forwarder's group
    // out_ready_sem: a GlobalSemaphore — PEER forwarders fuse-inc it over fabric
    // (same L1 addr on every chip). Local pointer for the wait + reset.
    GlobalSemaphore out_ready_sem(global_sem::out_ready);
    // This chip's position on the ring and its forward / backward line-multicast routes.
    const uint32_t my_device_index = get_arg(args::my_device_index);
    const auto forward_route = line_multicast_route_from_args(get_arg(args::forward_route));
    const auto backward_route = line_multicast_route_from_args(get_arg(args::backward_route));
    // NoC coords of the group's workers, in slot order.
    const auto worker_x = get_arg(args::worker_noc_x);
    const auto worker_y = get_arg(args::worker_noc_y);
#ifdef DIT_NORM_RUNTIME_ROWS
    const uint32_t num_tile_rows = get_arg(args::num_tile_rows);
    const uint32_t rows_per_worker = ttnn::runtime_length::div_up(num_tile_rows, num_workers);
    const uint32_t max_rounds = rows_per_worker;
    const uint32_t num_chunks_per_device = num_forwarders * max_rounds;
    // Group workers that still own a tile row in round r: a prefix of the group, since the
    // contiguous split gives earlier workers at least as many rows as later ones.
    auto present_count = [&](uint32_t r) {
        uint32_t pc = 0;
        for (uint32_t i = 0; i < group_size; i++) {
            const uint32_t w = forwarder_index * workers_per_forwarder + i;
            const uint32_t rows = ttnn::runtime_length::core_end(w, rows_per_worker, num_tile_rows) -
                                  ttnn::runtime_length::core_start(w, rows_per_worker, num_tile_rows);
            pc += (rows > r) ? 1u : 0u;
        }
        return pc;
    };
#else
    const auto present_count_args = get_arg(args::present_count);
    auto present_count = [&](uint32_t r) { return present_count_args[r]; };
#endif
    Noc noc;
    Scratchpad<uint32_t> packet_buf(scratch::packet);
    Semaphore<> fwd_arrival_sem(sem::arrival);
    Semaphore<> group_go_sem(sem::go);

    auto fabric_connection = start_fabric_connection();

    volatile PACKET_HEADER_TYPE* pkt_hdr_fwd = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* pkt_hdr_bwd = PacketHeaderPool::allocate_header();
    // The hop-only header initializer is a no-op for 2D fabric headers.
    // Use the shared CCL helper to initialize the correct route for either fabric.
    ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_fwd, forward_route);
    ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_bwd, backward_route);
    // Guard open_finish on is_logically_connected(), matching the canonical CCL writers
    // (all_reduce_async / all_to_all_async): a forwarder with no live fabric connection
    // (e.g. a line-topology edge or a degenerate ring) must not run the open handshake.
    if (fabric_connection.is_logically_connected()) {
        fabric_connection.open_finish();
    }

    const auto stats_dram = TensorAccessor(tensor::stats_dram);
    // Two packet buffers, indexed by r%2.
    const uint32_t packet_base =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(packet_buf.local_mem()));

    const uint64_t out_ready_sem_noc = safe_get_noc_addr(my_x[0], my_y[0], out_ready_sem.address(), 0);

    uint32_t cumulative_arrivals = 0;
    uint32_t cumulative_incs = 0;
    for (uint32_t r = 0; r < max_rounds; r++) {
        const uint32_t pc = present_count(r);
        // Zero-present round (uneven num_tile_rows / num_workers split, e.g. 38
        // tile-rows over 32 workers -> later forwarders have no worker on the
        // remainder round). Symmetric across devices, so every peer forwarder_index
        // also has pc==0 and skips: no arrivals, no fabric packet, no peer incs, no
        // workers to release. A 0-byte fused fabric write would NOT transmit its
        // atomic inc, so peers would wait forever -> must skip the round entirely.
        if (pc == 0) {
            continue;
        }
        const uint32_t packet_addr = packet_base + (r & 1u) * packet_bytes;

        {
            DeviceZoneScopedN("F_COLLECT");
            // Workers write their stick into packet_addr + slot*stick_bytes and inc.
            cumulative_arrivals += pc;
            fwd_arrival_sem.wait_min(cumulative_arrivals);
        }

        // Page (my_device, forwarder, r) — same DRAM address on every chip.
        const uint32_t page_idx = my_device_index * num_chunks_per_device + forwarder_index * max_rounds + r;
        const uint64_t dram_dest = tt::tt_fabric::linear::addrgen_detail::get_noc_address(stats_dram, page_idx, 0);
        {
            DeviceZoneScopedN("F_FABRIC");
            size_t l1_read_addr = packet_addr;
            fused_write_atomic_and_advance_local_read_address_for_fabric_write(
                noc,
                dram_dest,
                pkt_hdr_fwd,
                pkt_hdr_bwd,
                fabric_connection,
                l1_read_addr,
                pc * stick_bytes,
                out_ready_sem_noc,
                /*val=*/1,
                /*flush=*/true);
            cumulative_incs += (ring_size - 1);
            if (cumulative_incs > 0) {
                out_ready_sem.wait_min(cumulative_incs);
            }
            noc.async_write_barrier();
            noc.async_atomic_barrier();
        }

        // Release this round's POST: inc each PRESENT group worker's go-sem. The
        // present set is the contiguous slot prefix [0, pc) (earlier workers get
        // the ceil row count), so only the first pc workers loop this round.
        for (uint32_t i = 0; i < pc; i++) {
            group_go_sem.up(noc, worker_x[i], worker_y[i], 1);
        }
        noc.async_atomic_barrier();
    }

    // Reset BOTH op-managed semaphores this core owns to 0 so a traced replay
    // starts clean. Trace capture/replay does NOT re-run the host-side semaphore
    // init that eager launches get, so any sem left non-zero accumulates across
    // replays. out_ready (peers fuse-inc it) and fwd_arrival (workers inc it) both
    // live on this forwarder core; the workers reset their own go-sem. Without the
    // arrival reset the forwarder's fwd_arrival_sem.wait_min(cumulative) passes
    // instantly on replay (sem already high) -> it stops waiting for the workers'
    // sticks -> races (fast-but-wrong) or desyncs into a hang. (go/out_ready already
    // reset.)
    //
    out_ready_sem.set(0);
    fwd_arrival_sem.set(0);
    // Guard close on is_logically_connected(), matching the canonical CCL writers.
    if (fabric_connection.is_logically_connected()) {
        fabric_connection.close_start();
        fabric_connection.close_finish();
    }
}
