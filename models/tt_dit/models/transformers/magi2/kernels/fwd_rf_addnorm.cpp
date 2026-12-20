// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner residual add + RMS norm over TP (rf_kernels.add_norm), forwarder core f (one per fabric link). It
// serves the worker group f * G ... (the column-major worker deal, G per group).
//   0. hello: an increment of every other TP device's forwarder f hello semaphore, then wait for theirs. A device
//      writes into a peer's receive slots only once the peer runs this launch (its L1 then holds this program).
// Per round j (row-tile j of each group worker; a prefix of the group is present in the last round):
//   1. wait until the present workers' sticks are in this core's receive slot j % K, part `me` (that slot's arrival
//      semaphore, counting from 0 in each launch; per slot, since a worker may send round j + 1 before another sends
//      round j);
//   2. send that part to the same slot and part of the forwarder f of every other TP device (fabric unicast
//      write + atomic increment of its data semaphore of that slot, CH sticks per packet);
//   3. wait until the other P - 1 devices' parts of this round have arrived;
//   4. go to the present workers (their go semaphore + 1).
// The hello and data semaphores are global semaphores (they persist over launches; a generic_op's cached program
// takes no new runtime values but buffer addresses, so no per-launch bases): each launch takes its own counts off
// them, by a NoC atomic add of minus the count once its waits are done. Hellos and data count apart: a peer's
// next-launch hello may arrive before this launch's end (it stays counted for the next launch); a peer's next-launch
// data cannot (it waits for this device's next hello).
// Common args: `me` (this device's TP index). Per-core runtime args:
// forwarder index, the hello semaphore's address, the K data semaphores' addresses, per peer (TP index order, `me` skipped) its forwarder's
// NoC x / y, direction (1: forward) and hops, then the forward / backward fabric connections.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"

namespace {
constexpr uint32_t STICK = 128;
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_recv = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t W = get_compile_time_arg_val(5);   // workers
    constexpr uint32_t RT = get_compile_time_arg_val(6);  // row-tiles dealt over the workers
    constexpr uint32_t CH = get_compile_time_arg_val(7);  // sticks per fabric packet
    constexpr uint32_t SEM_ARR = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_GO = get_compile_time_arg_val(9);
    constexpr uint32_t GRID_Y = get_compile_time_arg_val(10);
    constexpr uint32_t BASE = RT / W, REM = RT % W;
    constexpr uint32_t ROUNDS = BASE + (REM > 0 ? 1 : 0);

    const uint32_t me = get_common_arg_val<uint32_t>(0);

    size_t arg_idx = 0;
    const uint32_t f = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t hello_addr = get_arg_val<uint32_t>(arg_idx++);
    uint32_t data_addr[K];  // one data semaphore per receive slot: a peer may send round j + 1 before another sends j
    for (uint32_t k = 0; k < K; ++k) {
        data_addr[k] = get_arg_val<uint32_t>(arg_idx++);
    }
    uint32_t peer_x[P - 1], peer_y[P - 1], peer_dir[P - 1], peer_hops[P - 1];
    for (uint32_t i = 0; i < P - 1; ++i) {
        peer_x[i] = get_arg_val<uint32_t>(arg_idx++);
        peer_y[i] = get_arg_val<uint32_t>(arg_idx++);
        peer_dir[i] = get_arg_val<uint32_t>(arg_idx++);
        peer_hops[i] = get_arg_val<uint32_t>(arg_idx++);
    }
    auto fabric = FabricConnectionManager::build_from_args<FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
        arg_idx);

    CircularBuffer cbhdr(cb_hdr);
    cbhdr.reserve_back(2);
    volatile PACKET_HEADER_TYPE* hdr_fwd = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(get_write_ptr(cb_hdr));
    volatile PACKET_HEADER_TYPE* hdr_bwd =
        reinterpret_cast<volatile PACKET_HEADER_TYPE*>(get_write_ptr(cb_hdr) + sizeof(PACKET_HEADER_TYPE));
    if (fabric.is_logically_connected()) {
        fabric.open_finish();
    }

    // the group's workers: global indices g0 .. g0 + gn - 1, NoC coordinates from the column-major deal
    const uint32_t g0 = f * G;
    const uint32_t gn = g0 + G <= W ? G : W - g0;
    uint8_t wx[G], wy[G];
    for (uint32_t i = 0; i < gn; ++i) {
        const auto v = get_virtual_coord_from_worker_logical_coord((g0 + i) / GRID_Y, (g0 + i) % GRID_Y);
        wx[i] = v.x;
        wy[i] = v.y;
    }
    // present workers of round j: those with more than j row-tiles (the first REM workers have BASE + 1)
    auto present = [&](uint32_t j) -> uint32_t {
        if (j < BASE) {
            return gn;
        }
        return REM > g0 ? (REM - g0 < gn ? REM - g0 : gn) : 0;
    };

    const uint32_t recv = get_write_ptr(cb_recv);
    const uint32_t go_addr = get_semaphore(SEM_GO);

    // 0. hello
    for (uint32_t i = 0; i < P - 1; ++i) {
        volatile PACKET_HEADER_TYPE* hdr = peer_dir[i] ? hdr_fwd : hdr_bwd;
        auto& conn = peer_dir[i] ? fabric.get_forward_connection() : fabric.get_backward_connection();
        ccl_routing_utils::fabric_set_line_unicast_route(
            hdr, ccl_routing_utils::line_unicast_route_info_t{.dst_mesh_id = 0, .dst_chip_id = (uint16_t)peer_hops[i]});
        hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            safe_get_noc_addr(peer_x[i], peer_y[i], hello_addr, 0), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hello_addr), P - 1);
    // this launch's hellos taken off (atomically: a peer's next hello may be arriving)
    noc_semaphore_inc(get_noc_addr(my_x[0], my_y[0], hello_addr), 0u - (P - 1));
    noc_async_atomic_barrier();

    uint32_t arrived[K] = {0}, received[K] = {0};
    for (uint32_t j = 0; j < ROUNDS; ++j) {
        const uint32_t pc = present(j);
        if (pc == 0) {
            continue;  // the same on every device: nothing sent, nothing awaited
        }
        const uint32_t slot = j % K;
        arrived[slot] += pc;
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR + slot)), arrived[slot]);
        const uint32_t src = recv + (slot * P + me) * G * STICK;
        const uint32_t chunks = (pc + CH - 1) / CH;
        for (uint32_t i = 0; i < P - 1; ++i) {
            volatile PACKET_HEADER_TYPE* hdr = peer_dir[i] ? hdr_fwd : hdr_bwd;
            auto& conn = peer_dir[i] ? fabric.get_forward_connection() : fabric.get_backward_connection();
            ccl_routing_utils::fabric_set_line_unicast_route(
                hdr, ccl_routing_utils::line_unicast_route_info_t{.dst_mesh_id = 0, .dst_chip_id = (uint16_t)peer_hops[i]});
            const uint64_t sem_noc = safe_get_noc_addr(peer_x[i], peer_y[i], data_addr[slot], 0);
            for (uint32_t c = 0; c < chunks; ++c) {
                const uint32_t n = (pc - c * CH) < CH ? (pc - c * CH) : CH;
                const uint32_t addr = src + c * CH * STICK;
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(peer_x[i], peer_y[i], addr, 0), sem_noc, 1, true},
                    n * STICK);
                perform_payload_send<true, true>(conn, addr, n * STICK, hdr);
            }
        }
        received[slot] += (P - 1) * chunks;
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr[slot]), received[slot]);
        noc_async_writes_flushed();  // the sent payloads have left this slot before its workers may refill it
        for (uint32_t i = 0; i < pc; ++i) {
            noc_semaphore_inc(get_noc_addr(wx[i], wy[i], go_addr), 1);
        }
        noc_async_atomic_barrier();
    }
    noc_async_write_barrier();
    // this launch's data counts taken off (all of them arrived; the next launch's wait for this device's hello)
    for (uint32_t k = 0; k < K; ++k) {
        if (received[k] != 0) {
            noc_semaphore_inc(get_noc_addr(my_x[0], my_y[0], data_addr[k]), 0u - received[k]);
        }
    }
    noc_async_atomic_barrier();
    if (fabric.is_logically_connected()) {
        fabric.close_start();
        fabric.close_finish();
    }
}
